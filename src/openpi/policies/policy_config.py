import dataclasses
import logging
import pathlib
from typing import Any

import jax.numpy as jnp

import openpi.models.model as _model
import openpi.models.pi0_fast as _pi0_fast
import openpi.models.tokenizer as _tokenizer
import openpi.policies.policy as _policy
import openpi.shared.download as download
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms


def _fast_inference_transforms(
    transforms_list: list[transforms.DataTransformFn], reference: str
) -> list[transforms.DataTransformFn]:
    """Switches TokenizeFASTInputs to inference mode: no condition dropout, and for MG-Select also emit the
    condition-masked prompt that defines the reference distribution Q."""
    mask_mode = reference if reference in _policy.MG_SELECT_MASK_MODES else None
    logging.info(f"FAST tokenizer in inference mode, condition-masked prompt: {mask_mode}")
    return [
        dataclasses.replace(
            t, drop_text_p=0.0, drop_state_p=0.0, drop_text_state_p=0.0, train=False, mask_mode=mask_mode
        )
        if isinstance(t, transforms.TokenizeFASTInputs)
        else t
        for t in transforms_list
    ]


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    rng: int | None = None,
) -> _policy.Policy:
    """Create a policy from a trained checkpoint.

    Args:
        train_config: The training config to use to create the model.
        checkpoint_dir: The directory to load the model from.
        repack_transforms: Optional transforms that will be applied before any other transforms.
        sample_kwargs: The kwargs to pass to the `sample_actions` method. For π0-FAST: best_of_n, temperature,
            top_p, reference ("none", "uniform", "text", "state", "text+state") and ref_temperature (see `Policy`).
        default_prompt: The default prompt to use for the policy. Will inject the prompt into the input
            data if it doesn't already exist.
        norm_stats: The norm stats to use for the policy. If not provided, the norm stats will be loaded
            from the checkpoint directory.
        rng: Seed of the policy's sampling RNG.
    """
    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))

    logging.info("Loading model...")
    model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16))

    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        # We are loading the norm stats from the checkpoint instead of the config assets dir to make sure
        # that the policy is using the same normalization stats as the original training process.
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)

    model_transforms = list(data_config.model_transforms.inputs)
    if train_config.model.model_type == _model.ModelType.PI0_FAST:
        reference = (sample_kwargs or {}).get("reference", "none")
        model_transforms = _fast_inference_transforms(model_transforms, reference)
        if reference != "none":
            # The action vocabulary restricts the confidence scores to FAST action tokens.
            if train_config.model.action_vocab_path is not None:
                _pi0_fast.set_action_vocab(train_config.model.action_vocab_path)
            elif (vocab_path := train_config.data_assets_dir / "action_vocab.json").exists():
                _pi0_fast.set_action_vocab(str(vocab_path))
            else:
                logging.warning(
                    f"{vocab_path} not found (see scripts/collect_action_vocab.py); "
                    "using all FAST tokens as the action vocabulary."
                )
                _pi0_fast.set_action_vocab(_tokenizer.FASTTokenizer().action_token_ids().tolist())
    else:
        sample_kwargs = None

    return _policy.Policy(
        model,
        rng=rng,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *model_transforms,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
    )
