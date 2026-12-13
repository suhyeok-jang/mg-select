from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy

# Confidence references for Best-of-N (see `Policy.infer`).
#   "none":    no confidence score (greedy decoding, random sampling, likelihood Best-of-N via "log_probs")
#   "uniform": KL(U || P) over the action vocabulary (uniform-KL Best-of-N baseline)
#   "text" / "state" / "text+state": MG-Select, KL(Q || P) with Q the condition-masking distribution
MG_SELECT_MASK_MODES = ("text", "state", "text+state")
REFERENCES = ("none", "uniform", *MG_SELECT_MASK_MODES)


def _to_numpy(x):
    # (B, ...) with B == 1 is unbatched for N == 1 to match the single-environment clients; (N, B, ...) is kept.
    x = np.asarray(x)
    if x.ndim == 2 and x.shape[0] == 1:
        return x[0]
    return x


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: int | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self._model_type = model.config.model_type
        self._action_horizon = model.config.action_horizon
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._rng = jax.random.key(rng) if rng is not None else jax.random.key(0)
        self._sample_kwargs = dict(sample_kwargs or {})
        self._metadata = metadata or {}

        if self._model_type == _model.ModelType.PI0_FAST:
            reference = self._sample_kwargs.get("reference", "none")
            if reference not in REFERENCES:
                raise ValueError(f"reference must be one of {REFERENCES}, got {reference!r}")
            self._sample_actions = nnx_utils.module_jit(
                model.sample_actions, static_argnames=["best_of_n", "temperature", "top_p", "compute_uniform_kl"]
            )
            self._sample_actions_mg_select = nnx_utils.module_jit(
                model.sample_actions_mg_select, static_argnames=["best_of_n", "temperature", "top_p", "ref_temperature"]
            )
        else:
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        if self._model_type == _model.ModelType.PI0_FAST:
            return self._infer_fast(inputs)

        inputs = self._input_transform(inputs)
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        self._rng, sample_rng = jax.random.split(self._rng)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng, _model.Observation.from_dict(inputs), **self._sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {"infer_ms": model_time * 1000}
        return outputs

    def _batch_inputs(self, inputs: dict) -> tuple[dict, np.ndarray | None]:
        """Applies the input transforms. A single observation gets a batch dim; an observation whose values are
        already batched over B environments (e.g. RoboCasa with parallel envs, state of shape (B, D)) is transformed
        per environment and stacked."""
        episode_seeds = inputs.pop("episode_seeds", None)
        state_key = next(
            k for k in ("state", "observation/state", "state.state", "observation/joint_position") if k in inputs
        )
        if np.ndim(inputs[state_key]) == 1:
            inputs = self._input_transform(inputs)
            return jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs), episode_seeds

        n_envs = np.shape(inputs[state_key])[0]
        per_env = [self._input_transform({k: v[i] for k, v in inputs.items()}) for i in range(n_envs)]
        batched = jax.tree.map(lambda *xs: np.stack(xs, axis=0), *per_env)
        return jax.tree.map(jnp.asarray, batched), episode_seeds

    def _infer_fast(self, inputs: dict) -> dict:
        inputs, episode_seeds = self._batch_inputs(inputs)
        kwargs = dict(self._sample_kwargs)
        best_of_n = kwargs.pop("best_of_n", 1)
        temperature = kwargs.pop("temperature", 0.0)
        top_p = kwargs.pop("top_p", 1.0)
        reference = kwargs.pop("reference", "none")
        ref_temperature = kwargs.pop("ref_temperature", None)

        # Per-episode RNG: clients can send `episode_seeds` (one per environment) to make the sampled candidates
        # reproducible per episode; otherwise one key per batch element is split from the policy seed. As in the
        # original evaluation, the key does not advance between calls: candidates differ across steps only through the
        # observations.
        if episode_seeds is not None:
            seeds = jnp.asarray(episode_seeds, dtype=jnp.uint32).reshape(-1)
            rngs = jax.vmap(lambda s: jax.random.fold_in(self._rng, s))(seeds)
        else:
            rngs = jax.random.split(self._rng, inputs["state"].shape[0])

        start_time = time.monotonic()
        if reference in MG_SELECT_MASK_MODES:
            decoded = self._sample_actions_mg_select(
                rngs,
                _model.Observation.from_dict(inputs),
                best_of_n=best_of_n,
                temperature=temperature,
                top_p=top_p,
                ref_temperature=ref_temperature,
                **kwargs,
            )
        else:
            decoded = self._sample_actions(
                rngs,
                _model.Observation.from_dict(inputs),
                best_of_n=best_of_n,
                temperature=temperature,
                top_p=top_p,
                compute_uniform_kl=(reference == "uniform"),
                **kwargs,
            )
        model_time = time.monotonic() - start_time

        # Token-level outputs: (T,) for one environment and N=1, (B, T) for B environments, (N, B, T) for N > 1.
        outputs = {"state": inputs["state"], "actions": decoded["tokens"], "log_probs": decoded["log_probs"]}
        if "kl_divs" in decoded:
            outputs["kl_divs"] = decoded["kl_divs"]
        outputs = jax.tree.map(_to_numpy, outputs)
        raw_tokens = outputs["actions"]

        # Detokenize (FAST -> continuous actions), unnormalize, and map to the robot's action space.
        outputs = self._output_transform(outputs)
        outputs["action_tokens"] = raw_tokens.astype(np.int32)
        outputs["policy_timing"] = {"infer_ms": model_time * 1000}
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
