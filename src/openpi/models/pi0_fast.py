from collections.abc import Sequence
import dataclasses
import json
import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma_fast as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

logger = logging.getLogger("openpi")

PALIGEMMA_EOS_TOKEN = 1

# Action vocabulary: the set of PaliGemma token ids that FAST action tokens of the training dataset map to.
# Confidence scores (KL divergences) are computed on the predicted distribution renormalized over this subset.
# It is dataset dependent and is produced by `scripts/collect_action_vocab.py` (see README).
_ACTION_VOCAB_PATH: str | None = None
ACTION_VOCAB_SIZE = 0
ACTION_VOCAB_IDS = np.asarray([], dtype=np.int32)


def set_action_vocab(vocab: str | Sequence[int]) -> None:
    """Sets the action vocabulary used for confidence scores: a json file with a list of PaliGemma token ids (written by
    scripts/collect_action_vocab.py), or the ids themselves."""
    global _ACTION_VOCAB_PATH, ACTION_VOCAB_SIZE, ACTION_VOCAB_IDS  # noqa: PLW0603
    source = vocab if isinstance(vocab, str) else f"{len(vocab)} ids"
    if isinstance(vocab, str):
        with open(vocab) as f:  # noqa: PTH123
            vocab = json.load(f)
    _ACTION_VOCAB_PATH = source
    ACTION_VOCAB_SIZE = len(vocab)
    ACTION_VOCAB_IDS = np.asarray(vocab, dtype=np.int32)
    logger.info(f"Action vocabulary: {source} (size={ACTION_VOCAB_SIZE})")


def _require_action_vocab() -> None:
    if ACTION_VOCAB_SIZE == 0:
        raise ValueError(
            "Confidence scores need the action vocabulary; create it with scripts/collect_action_vocab.py "
            "(or set `action_vocab_path` in the model config)."
        )


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@jax.vmap
def left_to_right_align(x, input_mask, attn_mask):
    """Converts input from left-align to right-aligned."""
    # Due to vmap, this is operating in a single example (not batch level).
    assert x.ndim == 2
    assert input_mask.ndim == 1
    assert attn_mask.ndim == 2
    assert x.shape[0] == input_mask.shape[0]
    assert attn_mask.shape[0] == attn_mask.shape[1], attn_mask.shape
    seqlen = jnp.max(input_mask * jnp.arange(input_mask.shape[0])) + 1
    x = jnp.roll(x, -seqlen, axis=0)
    input_mask = jnp.roll(input_mask, -seqlen, axis=0)
    attn_mask = jnp.roll(attn_mask, -seqlen, axis=(0, 1))
    return x, input_mask, attn_mask


def put_along_last_axis(arr, indices, values):
    """Like np.put_along_axis(..., axis=-1), since jax is missing it."""
    assert arr.ndim == indices.ndim == values.ndim, (arr.ndim, indices.ndim, values.ndim)
    onehot = jax.nn.one_hot(indices, arr.shape[-1], dtype=values.dtype)
    put_mask = jnp.einsum("...i,...in->...n", jnp.ones(values.shape, jnp.int32), onehot)
    put_values = jnp.einsum("...i,...in->...n", values, onehot)
    return jnp.where(put_mask, put_values, arr)


def ensure_batched_keys(rng: at.KeyArrayLike, batch_size: int):
    """Returns PRNG keys of shape (B,), from either a single key or keys that are already batched."""
    key_shape = getattr(rng, "shape", None)
    if key_shape == ():
        return jax.random.split(rng, batch_size)
    if key_shape == (batch_size,):
        return rng
    raise ValueError(f"rng must be a single key or batched keys with shape ({batch_size},); got shape {key_shape}")


def make_best_of_n_keys(batched_keys, n: int):
    """(B,) keys -> (n, B) keys, one independent key per candidate and batch element."""
    if n <= 1:
        return batched_keys[None, ...]
    ks = jax.vmap(lambda k: jax.random.split(k, n))(batched_keys)  # (B, n)
    return jnp.transpose(ks, (1, 0))  # (n, B)


# https://github.com/ayaka14732/llama-2-jax/blob/6bb19056f2e10b052321c9c510df8d9474aca333/lib/logits_processing/__init__.py#L50C1-L67C17
def top_p_logits_warper(logits, top_p, filter_value=-jnp.inf):
    """Top-p (nucleus) filtering. logits: (B, V). Keeps the smallest set of tokens whose mass exceeds top_p."""
    batch_size, vocab_size = logits.shape
    # NOTE: dtype should be int32 (vocab size > 65535)
    indices = jnp.broadcast_to(jnp.arange(vocab_size, dtype=jnp.int32), (batch_size, vocab_size))

    # Sort in descending order.
    sorted_logits, sorted_indices = jax.lax.sort_key_val(-logits, indices, is_stable=False)
    sorted_logits = -sorted_logits

    sorted_probs = jax.nn.softmax(sorted_logits, axis=-1)
    cum_probs = jnp.cumsum(sorted_probs, axis=-1)

    # Remove tokens beyond top_p, keeping the token that crosses the threshold.
    to_remove = cum_probs > top_p
    to_remove = jnp.roll(to_remove, 1, axis=-1)
    to_remove = to_remove.at[:, 0].set(False)
    masked_sorted_logits = jnp.where(to_remove, filter_value, sorted_logits)

    # Scatter back to the original order.
    processed_logits = jnp.zeros_like(logits)
    return processed_logits.at[jnp.arange(batch_size)[:, None], sorted_indices].set(masked_sorted_logits)


def _action_vocab_log_probs(p_full, logp_full):
    """Renormalizes a (B, V) distribution over the action vocabulary. Returns (p, log p) over the action vocab."""
    p_action = jnp.take(p_full, ACTION_VOCAB_IDS, axis=-1)
    mass_action = jnp.sum(p_action, axis=-1, keepdims=True)
    mass_action = jnp.clip(mass_action, a_min=1e-12)  # avoid log(0)
    log_mass_action = jnp.log(mass_action)
    logp_action = jnp.take(logp_full, ACTION_VOCAB_IDS, axis=-1) - log_mass_action
    p_action_norm = p_action / mass_action
    return p_action_norm, logp_action


@dataclasses.dataclass(frozen=True)
class Pi0FASTConfig(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 32
    max_token_len: int = 250

    # Joint training of MG-Select* (Sec. 3.3): during fine-tuning, each sample drops the language instruction, the
    # proprioceptive state, or both with these (mutually exclusive) probabilities, so that the model also learns the
    # condition-masking distributions used as references at test time. All zero = standard fine-tuning.
    text_dropout_p: float = 0.0
    state_dropout_p: float = 0.0
    text_state_dropout_p: float = 0.0

    # Action vocabulary json (see `set_action_vocab`), needed only for confidence scores at inference. If None, the
    # policy loads `action_vocab.json` from the dataset's assets directory (next to norm_stats.json).
    action_vocab_path: str | None = None

    @property
    @override
    def model_type(self) -> _model.ModelType:
        return _model.ModelType.PI0_FAST

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0FAST":
        return Pi0FAST(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "base_1_rgb": image_spec,
                    "wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "base_1_rgb": image_mask_spec,
                    "wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
                token_ar_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                token_loss_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.bool_),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        if "lora" in self.paligemma_variant:
            return nnx.All(nnx_utils.PathRegex(".*llm.*"), nnx.Not(nnx_utils.PathRegex(".*lora.*")))
        return nnx.Nothing


class Pi0FAST(_model.BaseModel):
    def __init__(self, config: Pi0FASTConfig, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                **paligemma_config,
                embed_dtype=config.dtype,
                cache_dtype=config.dtype,
            )
        )
        llm.lazy_init(rngs=rngs, method="init")
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.config = config

        logger.info(
            f"Condition dropout p: text={config.text_dropout_p}, state={config.state_dropout_p}, "
            f"text+state={config.text_state_dropout_p}"
        )

    @at.typecheck
    def embed_inputs(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Int[at.Array, "b s"]]:
        input_mask = []
        ar_mask = []
        token_embeddings = []
        # embed images
        for name in obs.images:
            image_token_embeddings, _ = self.PaliGemma.img(obs.images[name], train=False)

            token_embeddings.append(image_token_embeddings)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_token_embeddings.shape[1],
                )
            )
            # image tokens attend to each other --> AR mask = 0
            ar_mask.append(0 * input_mask[-1])

        # add tokenized inputs
        assert obs.tokenized_prompt is not None, "Tokenized prompt is required"
        assert obs.tokenized_prompt_mask is not None, "Tokenized prompt mask is required"
        assert obs.token_ar_mask is not None, "Token auto-regressive mask is required"
        # NOTE: condition dropout (blank text / state) happens at tokenization time, see `FASTTokenizer.tokenize`.
        tokenized_inputs_embeddings = self.PaliGemma.llm(obs.tokenized_prompt, embed_only=True)
        token_embeddings.append(tokenized_inputs_embeddings)
        input_mask.append(obs.tokenized_prompt_mask)
        ar_mask.append(obs.token_ar_mask)

        # return embeddings, input mask, and ar mask
        return (
            jnp.concatenate(token_embeddings, axis=1),
            jnp.concatenate(input_mask, axis=1),
            jnp.concatenate(ar_mask, axis=1),
        )

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        observation = _model.preprocess_observation(
            rng, observation, train=train, image_keys=list(observation.images.keys())
        )

        # Compute inputs: one big forward pass of prefix + suffix at once
        input_token_embeddings, input_mask, ar_mask = self.embed_inputs(observation)
        attn_mask = make_attn_mask(input_mask, ar_mask)

        # Each input predicts *next* token, so we don't input the last token.
        pre_logits, _, _ = self.PaliGemma.llm(
            embedded_prefix=input_token_embeddings[:, :-1],
            mask=attn_mask[:, :-1, :-1],
            return_prelogits=True,
        )

        # Only decode logits for the target tokens to save memory
        # (decoding matmul is large because it is a seq_len x vocab_size dense layer).
        num_targets = observation.tokenized_prompt.shape[1] - 1
        logits, _ = self.PaliGemma.llm(
            pre_logits=pre_logits[:, -num_targets:],
        )

        # Cross-entropy without materializing log_softmax(logits): -log p_y = logsumexp(logits) - logits_y
        assert observation.token_loss_mask is not None, "Token loss mask is required"
        labels = observation.tokenized_prompt[:, 1:]
        loss_mask = observation.token_loss_mask[:, 1:]
        lsm = jax.nn.logsumexp(logits, axis=-1)  # (B, T)
        logits_on_labels = jnp.take_along_axis(logits, labels[..., None], axis=-1).squeeze(-1)  # (B, T)
        ce_per_token = lsm - logits_on_labels
        return jnp.sum(ce_per_token * loss_mask, axis=-1) / jnp.clip(jnp.sum(loss_mask, -1), 1)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        max_decoding_steps: int | at.Int[at.Array, ""] = 256,
        best_of_n: int = 1,
        temperature: float = 0.0,
        top_p: float = 1.0,
        compute_uniform_kl: bool = False,
    ) -> dict[str, at.Array]:
        """Decodes action tokens without a condition-masking reference.

        Covers greedy decoding (temperature=0), random sampling, and the Best-of-N baselines of the paper: likelihood
        (score = token log-probs) and uniform-KL (score = KL(U || P) over the action vocabulary).

        Args:
            rng: a single PRNG key, or one key per batch element (B,).
            best_of_n: number of candidates N. Candidates share one prefill (KV cache).
            compute_uniform_kl: also return the per-token KL divergence from the uniform distribution.

        Returns:
            dict with "tokens" (int32), "log_probs" and, optionally, "kl_divs". Shapes are (B, T) for N=1 and
            (N, B, T) for N>1, with T = max_decoding_steps.
        """
        if compute_uniform_kl:
            _require_action_vocab()

        # TODO: this is a hack to get the image keys.
        observation = _model.preprocess_observation(
            None, observation, train=False, image_keys=list(observation.images.keys())
        )

        # embed inputs
        prefix_token_embeddings, prefix_mask, prefix_ar_mask = self.embed_inputs(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)

        # left to right align all input token sequences
        prefix_token_embeddings, prefix_mask, prefix_attn_mask = left_to_right_align(
            prefix_token_embeddings, prefix_mask, prefix_attn_mask
        )
        prefill_size = prefix_token_embeddings.shape[1]
        prefill_len = jnp.sum(prefix_mask, axis=-1)
        prefix_start = prefill_size - prefill_len

        # first fill KV cache with a forward pass of the prefix
        # pad attention mask to set the size of the KV cache (prefill_size + max_decoding_steps)
        prefix_attn_mask = jnp.pad(prefix_attn_mask, ((0, 0), (0, 0), (0, max_decoding_steps)))
        prefix_positions = jnp.cumsum(prefix_mask, axis=-1) - 1
        prefix_logits, kv_cache, _ = self.PaliGemma.llm(
            embedded_prefix=prefix_token_embeddings, mask=prefix_attn_mask, positions=prefix_positions, decode=True
        )

        # prepare decoding -- final logit decodes the first token
        last_logit = prefix_logits[:, -1:]  # (batch_size, 1, vocab_size)
        batch_size = last_logit.shape[0]

        def sample_single_token(rngs_b, current_last_logit):
            """rngs_b: (B,), current_last_logit: (B, 1, V) -> token (B, 1), p/logp (B, 1, V), token_logp (B, 1)."""
            use_top_p = (temperature > 0.0) & (top_p < 1.0)

            def cat_with_keys(keys, logits_2d):
                return jax.vmap(lambda k, x: jax.random.categorical(k, x, axis=-1))(keys, logits_2d)

            def use_top_p_sampling():
                scaled_logits = current_last_logit / temperature
                filtered_logits = top_p_logits_warper(scaled_logits.squeeze(1), top_p, filter_value=-jnp.inf)
                token = cat_with_keys(rngs_b, filtered_logits)[..., None]
                return token, scaled_logits

            def use_normal_sampling():
                scaled_logits = jax.lax.cond(
                    temperature > 0.0,
                    lambda _: current_last_logit / temperature,
                    lambda _: current_last_logit,
                    operand=None,
                )
                token = jax.lax.cond(
                    temperature > 0.0,
                    lambda _: cat_with_keys(rngs_b, scaled_logits.squeeze(1))[..., None],
                    lambda _: jnp.argmax(scaled_logits, axis=-1),
                    operand=None,
                )
                return token, scaled_logits

            token, scaled_logits = jax.lax.cond(
                use_top_p,
                lambda _: use_top_p_sampling(),
                lambda _: use_normal_sampling(),
                operand=None,
            )

            p = jax.nn.softmax(scaled_logits, axis=-1)
            logp = jax.nn.log_softmax(scaled_logits, axis=-1)
            token_logp = jnp.take_along_axis(logp.squeeze(1), token, axis=-1)
            return token, p, logp, token_logp

        def cond(carry):
            all_eos = carry[-2]
            step = carry[-1]
            return (~all_eos) & (step < max_decoding_steps)

        def step_fn(carry):
            rngs, last_logit, output_tokens, log_probs, kl_divs, cache, finished_mask, _, step = carry

            # per-batch split
            keys = jax.vmap(lambda k: jax.random.split(k, 2))(rngs)  # (B, 2)
            rngs_next = keys[:, 0]
            rngs_step = keys[:, 1]

            token, p, logp, token_logp = sample_single_token(rngs_step, last_logit)

            # Store sampled token and its log-prob at the current step position
            step_idx = jnp.broadcast_to(step, (token.shape[0], 1))
            output_tokens = put_along_last_axis(output_tokens, step_idx, token)
            log_probs = put_along_last_axis(log_probs, step_idx, token_logp)

            if compute_uniform_kl:
                # KL(U || P) over the action vocabulary, with P renormalized over the action vocabulary.
                _, logp_action = _action_vocab_log_probs(p.squeeze(1), logp.squeeze(1))
                action_vocab_size = ACTION_VOCAB_SIZE
                kl_div_action = -jnp.log(action_vocab_size) - (1.0 / action_vocab_size) * jnp.sum(
                    logp_action, axis=-1, keepdims=True
                )  # (B, 1)
                kl_divs = put_along_last_axis(kl_divs, step_idx, kl_div_action)

            # Check for early stopping --> stop if all batch elements have EOS token
            has_eos = jnp.any(token == PALIGEMMA_EOS_TOKEN, axis=-1)
            finished_mask_next = jnp.logical_or(finished_mask, has_eos)  # (B,)
            all_eos_next = jnp.all(finished_mask_next)

            # Decode one step
            token_embedding = self.PaliGemma.llm(token, embed_only=True)
            positions = prefill_len[:, None] + step + 1
            mask = jnp.logical_and(
                jnp.arange(prefill_size + max_decoding_steps)[None, None, :] >= prefix_start[:, None, None],
                jnp.arange(prefill_size + max_decoding_steps)[None, None, :]
                < (jnp.broadcast_to(prefill_size + step + 1, (prefix_start.shape[0], 1, 1))),
            )
            last_logit, kv_cache, _ = self.PaliGemma.llm(
                embedded_prefix=token_embedding, mask=mask, positions=positions, decode=True, kv_cache=cache
            )
            return (
                rngs_next, last_logit, output_tokens, log_probs, kl_divs, kv_cache, finished_mask_next,
                all_eos_next, step + 1,
            )  # fmt: skip

        def decode(rngs_b):
            carry0 = (
                rngs_b,
                last_logit,
                jnp.zeros((batch_size, max_decoding_steps), dtype=jnp.int32),  # output_tokens
                jnp.zeros((batch_size, max_decoding_steps), dtype=jnp.float32),  # log_probs
                jnp.zeros((batch_size, max_decoding_steps), dtype=jnp.float32),  # kl_divs
                kv_cache,
                jnp.zeros((batch_size,), dtype=bool),  # finished_mask
                False,  # all_eos
                0,  # step
            )
            _, _, output_tokens, log_probs, kl_divs, _, _, _, _ = jax.lax.while_loop(cond, step_fn, carry0)
            out = {"tokens": output_tokens, "log_probs": log_probs}
            if compute_uniform_kl:
                out["kl_divs"] = kl_divs
            return out

        rngs_b0 = ensure_batched_keys(rng, batch_size)  # (B,)
        if best_of_n == 1:
            return decode(rngs_b0)
        # Best-of-N: the N candidates share the prefill (KV cache) above and decode in parallel.
        return jax.vmap(decode)(make_best_of_n_keys(rngs_b0, best_of_n))

    def sample_actions_mg_select(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        max_decoding_steps: int | at.Int[at.Array, ""] = 256,
        best_of_n: int = 1,
        temperature: float = 0.0,
        top_p: float = 1.0,
        ref_temperature: float | None = None,
    ) -> dict[str, at.Array]:
        """MG-Select decoding (Sec. 3.2): samples N candidates from the full-condition distribution P and, at every
        step, measures the token-level confidence C_i = KL(Q_i || P_i) against the condition-masking distribution Q.

        Q comes from the same model with the masked prompt in `observation.uncond_*` (text, state or both blanked,
        see `TokenizeFASTInputs(mask_mode=...)`). The full and masked prompts run as one (2B) batch and share every
        decoding step, i.e. Q is evaluated on the same partial action a_<i as P. Both distributions are renormalized
        over the action vocabulary. The candidate-level score (sum over the first k action tokens) and the argmax
        are computed from the returned per-token values, see `openpi_client.mg_select.select_best_of_n`.

        Args:
            rng: a single PRNG key, or one key per batch element (B,).
            best_of_n: number of candidates N. Candidates share one prefill (KV cache).
            temperature: sampling temperature of P (also used for P inside the KL).
            ref_temperature: regularization temperature tau_reg of the reference Q (defaults to `temperature`).

        Returns:
            dict with "tokens" (int32), "log_probs" (log P of the sampled tokens) and "kl_divs" (C_i per step).
            Shapes are (B, T) for N=1 and (N, B, T) for N>1, with T = max_decoding_steps.
        """
        _require_action_vocab()
        if observation.uncond_tokenized_prompt is None or observation.uncond_tokenized_prompt_mask is None:
            raise ValueError("MG-Select needs the condition-masked prompt; serve the policy with a mask mode.")

        # TODO: this is a hack to get the image keys.
        observation = _model.preprocess_observation(
            None, observation, train=False, image_keys=list(observation.images.keys())
        )

        # Image embeddings are shared by the full-condition and the condition-masked inputs.
        image_token_embeddings = []
        mask_parts = []
        ar_parts = []
        for name in observation.images:
            img_tokens, _ = self.PaliGemma.img(observation.images[name], train=False)
            image_token_embeddings.append(img_tokens)
            mask_rep = einops.repeat(observation.image_masks[name], "b -> b s", s=img_tokens.shape[1])
            mask_parts.append(mask_rep)
            # image tokens attend to each other --> AR mask = 0
            ar_parts.append(0 * mask_rep)

        txt_tokens_cond = self.PaliGemma.llm(observation.tokenized_prompt, embed_only=True)
        txt_tokens_uncond = self.PaliGemma.llm(observation.uncond_tokenized_prompt, embed_only=True)

        token_embeddings_cond = jnp.concatenate([*image_token_embeddings, txt_tokens_cond], axis=1)  # (B, S, E)
        token_embeddings_uncond = jnp.concatenate([*image_token_embeddings, txt_tokens_uncond], axis=1)  # (B, S, E)

        prefix_mask_cond = jnp.concatenate([*mask_parts, observation.tokenized_prompt_mask], axis=1)  # (B, S)
        prefix_ar_mask_cond = jnp.concatenate([*ar_parts, observation.token_ar_mask], axis=1)  # (B, S)
        prefix_attn_mask_cond = make_attn_mask(prefix_mask_cond, prefix_ar_mask_cond)

        prefix_mask_uncond = jnp.concatenate([*mask_parts, observation.uncond_tokenized_prompt_mask], axis=1)
        prefix_ar_mask_uncond = jnp.concatenate([*ar_parts, observation.uncond_token_ar_mask], axis=1)
        prefix_attn_mask_uncond = make_attn_mask(prefix_mask_uncond, prefix_ar_mask_uncond)

        # Stack into a single (2B) batch and left-to-right align
        embedded_prefix_all = jnp.concatenate([token_embeddings_cond, token_embeddings_uncond], axis=0)  # (2B,S,E)
        prefix_mask_all = jnp.concatenate([prefix_mask_cond, prefix_mask_uncond], axis=0)  # (2B,S)
        prefix_attn_mask_all = jnp.concatenate([prefix_attn_mask_cond, prefix_attn_mask_uncond], axis=0)  # (2B,S,S)

        embedded_prefix_all, prefix_mask_all, prefix_attn_mask_all = left_to_right_align(
            embedded_prefix_all, prefix_mask_all, prefix_attn_mask_all
        )

        prefill_size = embedded_prefix_all.shape[1]
        prefill_len_all = jnp.sum(prefix_mask_all, axis=-1)
        prefix_start_all = prefill_size - prefill_len_all

        # Pad attention mask to set the size of the KV cache (prefill_size + max_decoding_steps)
        prefix_attn_mask_all = jnp.pad(prefix_attn_mask_all, ((0, 0), (0, 0), (0, max_decoding_steps)))
        prefix_positions_all = jnp.cumsum(prefix_mask_all, axis=-1) - 1
        # Prefill once; the N candidates below share this KV cache.
        prefix_logits_all, kv_cache_all, _ = self.PaliGemma.llm(
            embedded_prefix=embedded_prefix_all, mask=prefix_attn_mask_all, positions=prefix_positions_all, decode=True
        )

        batch_size = prefix_logits_all.shape[0] // 2
        last_logit_cond = prefix_logits_all[:batch_size, -1:]  # (B,1,V)
        last_logit_uncond = prefix_logits_all[batch_size:, -1:]  # (B,1,V)

        def sample_single_token(rngs_b, last_logits_cond, last_logits_uncond):
            """Samples from the full-condition distribution. rngs_b: (B,), last_logits_*: (B, 1, V)."""
            use_top_p = (temperature > 0.0) & (top_p < 1.0)

            def cat_with_keys(keys, logits_2d):
                return jax.vmap(lambda k, x: jax.random.categorical(k, x, axis=-1))(keys, logits_2d)

            scaled_logits_cond = jax.lax.cond(
                temperature > 0.0,
                lambda _: last_logits_cond / temperature,
                lambda _: last_logits_cond,
                operand=None,
            )
            # Regularization temperature tau_reg of the reference distribution
            _ref_temp = ref_temperature if (ref_temperature is not None) else temperature
            scaled_logits_uncond = jax.lax.cond(
                _ref_temp > 0.0,
                lambda _: last_logits_uncond / _ref_temp,
                lambda _: last_logits_uncond,
                operand=None,
            )

            sampling_logits_2d = scaled_logits_cond.squeeze(1)  # (B, V)
            token = jax.lax.cond(
                use_top_p,
                lambda _: cat_with_keys(rngs_b, top_p_logits_warper(sampling_logits_2d, top_p))[..., None],
                lambda _: jax.lax.cond(
                    temperature > 0.0,
                    lambda _: cat_with_keys(rngs_b, sampling_logits_2d)[..., None],
                    lambda _: jnp.argmax(sampling_logits_2d, axis=-1)[..., None],
                    operand=None,
                ),
                operand=None,
            )

            p_cond = jax.nn.softmax(scaled_logits_cond, axis=-1)
            p_uncond = jax.nn.softmax(scaled_logits_uncond, axis=-1)
            logp_cond = jax.nn.log_softmax(scaled_logits_cond, axis=-1)
            logp_uncond = jax.nn.log_softmax(scaled_logits_uncond, axis=-1)
            token_logp_cond = jnp.take_along_axis(logp_cond.squeeze(1), token, axis=-1)
            return token, p_cond, p_uncond, logp_cond, logp_uncond, token_logp_cond

        def cond_fn(carry):
            all_eos, step = carry[-2], carry[-1]
            return (~all_eos) & (step < max_decoding_steps)

        def step_fn(carry):
            (rngs, last_cond, last_uncond, output_tokens, log_probs, kl_divs, cache_all, finished_mask, _, step) = carry

            # per-batch split
            keys_split = jax.vmap(lambda k: jax.random.split(k, 2))(rngs)  # (B, 2)
            rngs_next = keys_split[:, 0]
            rngs_step = keys_split[:, 1]

            token, p_cond, p_uncond, logp_cond, logp_uncond, token_logp_cond = sample_single_token(
                rngs_step, last_cond, last_uncond
            )

            step_idx = jnp.broadcast_to(step, (token.shape[0], 1))
            output_tokens = put_along_last_axis(output_tokens, step_idx, token)
            log_probs = put_along_last_axis(log_probs, step_idx, token_logp_cond)

            # Token-level confidence C_i = KL(Q_i || P_i), both renormalized over the action vocabulary.
            _, logp_action = _action_vocab_log_probs(p_cond.squeeze(1), logp_cond.squeeze(1))
            q_action, logq_action = _action_vocab_log_probs(p_uncond.squeeze(1), logp_uncond.squeeze(1))
            kl_div_action = jnp.sum(q_action * (logq_action - logp_action), axis=-1, keepdims=True)  # (B, 1)
            kl_divs = put_along_last_axis(kl_divs, step_idx, kl_div_action)

            # Check for early stopping --> stop if all batch elements have EOS token
            has_eos = jnp.any(token == PALIGEMMA_EOS_TOKEN, axis=-1)  # (B,)
            finished_mask_next = jnp.logical_or(finished_mask, has_eos)  # (B,)
            all_eos_next = jnp.all(finished_mask_next)

            # Decode one step for both the full and the masked inputs with the same sampled token
            token_embedding = self.PaliGemma.llm(token, embed_only=True)  # (B,1,E)
            token_embedding_all = jnp.concatenate([token_embedding, token_embedding], axis=0)  # (2B,1,E)

            positions = prefill_len_all[:, None] + step + 1  # (2B,1)
            range_full = jnp.arange(prefill_size + max_decoding_steps)[None, None, :]
            mask = jnp.logical_and(
                range_full >= prefix_start_all[:, None, None],
                range_full < (jnp.broadcast_to(prefill_size + step + 1, (prefix_start_all.shape[0], 1, 1))),
            )  # (2B,1,S)

            last_logits_all, cache_all_next, _ = self.PaliGemma.llm(
                embedded_prefix=token_embedding_all, mask=mask, positions=positions, decode=True, kv_cache=cache_all
            )
            return (
                rngs_next, last_logits_all[:batch_size], last_logits_all[batch_size:], output_tokens, log_probs, kl_divs,
                cache_all_next, finished_mask_next, all_eos_next, step + 1,
            )  # fmt: skip

        def decode(rngs_b):
            carry0 = (
                rngs_b,
                last_logit_cond,
                last_logit_uncond,
                jnp.zeros((batch_size, max_decoding_steps), dtype=jnp.int32),  # output_tokens
                jnp.zeros((batch_size, max_decoding_steps), dtype=jnp.float32),  # log_probs
                jnp.zeros((batch_size, max_decoding_steps), dtype=jnp.float32),  # kl_divs
                kv_cache_all,
                jnp.zeros((batch_size,), dtype=bool),  # finished_mask
                False,  # all_eos
                0,  # step
            )
            out = jax.lax.while_loop(cond_fn, step_fn, carry0)
            return {"tokens": out[3], "log_probs": out[4], "kl_divs": out[5]}

        rngs_b0 = ensure_batched_keys(rng, batch_size)  # (B,)
        if best_of_n == 1:
            return decode(rngs_b0)
        return jax.vmap(decode)(make_best_of_n_keys(rngs_b0, best_of_n))
