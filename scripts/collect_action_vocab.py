"""Collects the action vocabulary of a dataset: the set of PaliGemma token ids that the FAST tokens of its action
chunks map to. MG-Select renormalizes the predicted distributions over this subset before computing confidence scores
(KL divergences), so that probability mass on non-action tokens does not affect them.

Writes `action_vocab.json` (a sorted json list of token ids) next to the dataset's norm stats, where the policy looks for
it. Run it after `scripts/compute_norm_stats.py`, which it needs for normalizing the actions:

    uv run scripts/collect_action_vocab.py --config-name pi0_fast_robocasa_300demos
"""

import json

import numpy as np
import tqdm
import tyro

import openpi.models.tokenizer as _tokenizer
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as _transforms


def main(config_name: str, max_frames: int | None = None, num_workers: int = 16, batch_size: int = 32) -> None:
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.norm_stats is None:
        raise ValueError("Norm stats not found; run scripts/compute_norm_stats.py first.")

    # Same pipeline as training, without condition dropout (it only changes the prefix, not the action tokens).
    model_transforms = [
        _transforms.TokenizeFASTInputs(t.tokenizer) if isinstance(t, _transforms.TokenizeFASTInputs) else t
        for t in data_config.model_transforms.inputs
    ]
    dataset = _data_loader.TransformedDataset(
        _data_loader.create_dataset(data_config, config.model),
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
            *model_transforms,
        ],
    )
    num_frames = len(dataset) if max_frames is None else min(max_frames, len(dataset))
    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=batch_size,
        num_workers=num_workers,
        shuffle=max_frames is not None,
        num_batches=num_frames // batch_size,
    )

    # The supervised postfix is "Action: " + FAST tokens + "|" + EOS; keep only the FAST tokens.
    pg = _tokenizer.FASTTokenizer()._paligemma_tokenizer  # noqa: SLF001
    prefix_len = len(pg.encode("Action: "))
    suffix = pg.encode("|", add_eos=True)

    vocab: set[int] = set()
    for batch in tqdm.tqdm(loader, total=num_frames // batch_size, desc="Collecting action tokens"):
        tokens = np.asarray(batch["tokenized_prompt"])
        loss_mask = np.asarray(batch["token_loss_mask"]).astype(bool)
        for seq, mask in zip(tokens, loss_mask, strict=True):
            content = seq[mask][prefix_len:]
            if len(content) >= len(suffix) and content[-len(suffix) :].tolist() == suffix:
                content = content[: -len(suffix)]  # (sequences truncated at max_token_len have no suffix)
            vocab.update(int(t) for t in content)

    output_path = config.data_assets_dir / "action_vocab.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(sorted(vocab)))
    print(f"Wrote {len(vocab)} action token ids to {output_path}")


if __name__ == "__main__":
    tyro.cli(main)
