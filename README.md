<h1 align="center">MG-Select: Verifier-free Test-Time Sampling<br>for Vision-Language-Action Models</h1>

<p align="center">
  <a href="https://suhyeok-jang.github.io/">Suhyeok&nbsp;Jang</a><sup>1</sup> &ensp;&middot;&ensp;
  <a href="https://kingdy2002.github.io/">Dongyoung&nbsp;Kim</a><sup>1,3</sup> &ensp;&middot;&ensp;
  <a href="https://changyeon.site/">Changyeon&nbsp;Kim</a><sup>1</sup> &ensp;&middot;&ensp;
  Youngsuk&nbsp;Kim<sup>2</sup> &ensp;&middot;&ensp;
  <a href="https://alinlab.kaist.ac.kr/shin.html">Jinwoo&nbsp;Shin</a><sup>1,3</sup>
  <br>
  <sup>1</sup>KAIST &emsp; <sup>2</sup>Seoul National University &emsp; <sup>3</sup>RLWRLD
  <br>
  <b>ICLR 2026</b>
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=UD4Rw8MOEK"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/button_paper_dark.svg"><img src="docs/figures/button_paper_light.svg" height="36" alt="Paper"></picture></a>
  &nbsp;
  <a href="https://arxiv.org/abs/2510.05681"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/button_arxiv_dark.svg"><img src="docs/figures/button_arxiv_light.svg" height="36" alt="arXiv"></picture></a>
  &nbsp;
  <a href="https://suhyeok-jang.github.io/MG-Select/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/button_page_dark.svg"><img src="docs/figures/button_page_light.svg" height="36" alt="Project Page"></picture></a>
</p>

<p align="center"><img src="docs/figures/overview.png" width="92%" alt="MG-Select overview"></p>

MG-Select (Masking Distribution Guided Selection) is a test-time scaling method for autoregressive VLAs that needs no
verifier. The policy samples N candidate actions, and each candidate is scored by its confidence
`C = sum_i KL(Q_i || P_i)`. Here `P_i` is the policy's next-token distribution and `Q_i` is the distribution of the same
model with the instruction and/or the robot state masked out (the *condition-masking distribution*). The highest-scoring
candidate is executed. A joint training strategy, which randomly drops the instruction and state during fine-tuning,
makes the masked distribution a meaningful reference (MG-Select*).

This is the official implementation of MG-Select for **π0-FAST**, with the training configs and evaluation clients for
RoboCasa, SIMPLER-WidowX, LIBERO and the real-world DROID setup. The OpenVLA and MiniVLA implementations will be released
separately.

## Code overview

The components of MG-Select and where each one is implemented:

| Component | Where |
|---|---|
| Joint training: condition dropout (text / state / both, mutually exclusive) | `FASTTokenizer.tokenize` in [`src/openpi/models/tokenizer.py`](src/openpi/models/tokenizer.py), `TokenizeFASTInputs` in [`src/openpi/transforms.py`](src/openpi/transforms.py) |
| Condition-masking distribution: condition-masked prompts at inference | `FASTTokenizer.tokenize_condition_masked` |
| Best-of-N sampling with a **single shared prefill** for the N candidates; token log-probabilities and uniform-KL scores | `Pi0FAST.sample_actions` in [`src/openpi/models/pi0_fast.py`](src/openpi/models/pi0_fast.py) |
| MG-Select confidence `KL(Q \|\| P)`, with the regularization temperature τ_reg applied to Q and both distributions renormalized over the action vocabulary | `Pi0FAST.sample_actions_mg_select` |
| Candidate scoring and selection (first-k / sum / avg aggregation) on the client | [`packages/openpi-client/src/openpi_client/mg_select.py`](packages/openpi-client/src/openpi_client/mg_select.py) |
| Action vocabulary of a dataset (the PaliGemma ids of its FAST tokens) | [`scripts/collect_action_vocab.py`](scripts/collect_action_vocab.py) |
| Data configs and policy transforms for RoboCasa, BridgeData V2 and the real-world DROID setup | [`src/openpi/training/config.py`](src/openpi/training/config.py), [`src/openpi/policies/`](src/openpi/policies) |

## Installation

We use [uv](https://docs.astral.sh/uv/). Training and inference need an NVIDIA GPU; the paper used A100s.

```bash
git clone --recurse-submodules https://github.com/suhyeok-jang/MG-Select.git
cd MG-Select
GIT_LFS_SKIP_SMUDGE=1 uv sync
```

Base checkpoints (`gs://openpi-assets/checkpoints/pi0_fast_base`, `pi0_fast_droid`) are downloaded automatically on first use.
`uv.lock` takes `av` 14.4.0 from its source distribution, so `uv sync` compiles it against the system FFmpeg; if that
step fails, install the FFmpeg 7 development libraries (for example `ffmpeg` from conda-forge, visible to `pkg-config`).

## Data

Training data is read in LeRobot v2.1 format from `$HF_LEROBOT_HOME` (default `~/.cache/huggingface/lerobot`), or downloaded from the Hugging Face Hub.
A v2.0 dataset can be converted with lerobot's `lerobot/common/datasets/v21/convert_dataset_v20_to_v21.py`.

| Benchmark | Dataset (`repo_id`) | Notes |
|---|---|---|
| RoboCasa | `lerobot_robocasa/robocasa_kitchen_24tasks_{30,100,300}demos` | Built from the per-task RoboCasa data of [GR00T N1](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim) (24 atomic tasks, PandaOmron), N demos per task; see below |
| SIMPLER-WidowX | `IPEC-COMMUNITY/bridge_orig_lerobot` | BridgeData V2 |
| LIBERO | `physical-intelligence/libero` | The four suites, trained jointly |
| Real world | `lerobot_realworld_pnp_joint_position` | Our teleoperated Franka (DROID setup) data, not released; see `LeRobotDroidRealWorldDataConfig` for the expected keys |

The RoboCasa sets are built with [`examples/robocasa/make_robocasa_subset.py`](examples/robocasa/make_robocasa_subset.py),
which selects the same episodes as the paper's training sets (the first 100 episodes of each task for 30 and 100 demos,
30 of them sampled with seed 42; the first 300 for 300 demos):

```bash
huggingface-cli download nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim --repo-type dataset \
  --include "single_panda_gripper.*/meta/*" "single_panda_gripper.*/data/chunk-000/*" \
            "single_panda_gripper.*/videos/chunk-000/*" --local-dir data/gr00t_sim
for n in 30 100 300; do
  uv run examples/robocasa/make_robocasa_subset.py --gr00t-root data/gr00t_sim --num-demos $n --output-root ~/.cache/huggingface/lerobot
done
```

## Training

Each benchmark has two configs: `<name>` is standard fine-tuning (the base model for MG-Select), and `<name>_joint` adds
condition dropout (MG-Select*). Joint training drops the text, state, or both with probability 0.1 each, except on
SIMPLER-WidowX, where it drops only the state. This is the 10% / 10% / 10% (text / state / both) dropout given in the
appendix of the paper.

| Config | Base checkpoint | Steps | Batch | Action horizon |
|---|---|---|---|---|
| `pi0_fast_robocasa_{30,100,300}demos[_joint]` | π0-FAST base | 3k / 5k / 20k | 64 | 16 |
| `pi0_fast_bridge[_joint]` | π0-FAST base | 10k | 64 | 5 |
| `pi0_fast_libero[_joint]` | π0-FAST base | 10k | 32 | 10 |
| `pi0_fast_droid_finetune[_joint]` | π0-FAST-DROID | 10k | 64 | 10 |

For each dataset, first compute the normalization statistics and the action vocabulary, then train. Both files go to
`assets/<asset_id>/`, which is shared by the plain and `_joint` configs (all RoboCasa scales use the 300-demo vocabulary):

```bash
# Normalization statistics, per dataset.
uv run scripts/compute_norm_stats.py --config-name pi0_fast_robocasa_300demos
uv run scripts/compute_norm_stats.py --config-name pi0_fast_robocasa_100demos
# Action vocabulary, used by the confidence scores at inference (on RoboCasa, from the 300-demo dataset).
uv run scripts/collect_action_vocab.py --config-name pi0_fast_robocasa_300demos

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi0_fast_robocasa_100demos_joint --exp-name my_run
```

If `action_vocab.json` is missing at inference, the server falls back to all FAST tokens and logs a warning. The RoboCasa
configs instead name the 300-demo vocabulary explicitly (`action_vocab_path`, relative to the repository root) and fail if
it is missing.

Both scripts read the whole dataset through the data loader, camera videos included, so they take hours on large datasets
(about 17 h for the 1.9M frames of Bridge with the 8 loader workers fixed in `compute_norm_stats.py`). Frames are read
in order, so more workers (`num_workers` in `compute_norm_stats.py`, `--num-workers` in `collect_action_vocab.py`) give
the same output. `collect_action_vocab.py` reads full batches of 32 frames and skips the last partial batch.

Checkpoints are written to `checkpoints/<config>/<exp_name>/<step>`.

## Inference

The policy server samples the candidates and returns their token-level scores. The evaluation client picks the
candidate (see `openpi_client.mg_select`), so the same server serves every Best-of-N variant:

```bash
# MG-Select (text masking), as in the RoboCasa ablations: N=4, tau=0.5, tau_reg=4.0
uv run scripts/serve_policy.py \
  --policy.config pi0_fast_robocasa_100demos_joint \
  --policy.dir checkpoints/pi0_fast_robocasa_100demos_joint/my_run/4999 \
  --policy.best-of-n 4 --policy.temperature 0.5 \
  --policy.reference text --policy.ref-temperature 4.0
```

| Method | Server flags | Client score |
|---|---|---|
| Greedy decoding | (defaults) | - |
| Random sampling | `--policy.temperature τ` | - |
| Likelihood Best-of-N | `--policy.best-of-n N --policy.temperature τ` | `log_probs` |
| Uniform-KL Best-of-N | `... --policy.reference uniform` | `kl_divs` |
| MG-Select | `... --policy.reference {text,state,text+state} --policy.ref-temperature τ_reg` | `kl_divs` |

Candidate scores sum the first 5 action tokens (`--aggregation first5`, the paper's default for π0-FAST). The paper
tunes τ ∈ {0.1, 0.3, 0.5, 0.7, 1.0}, N ∈ {4, 8}, the masking variant and τ_reg ∈ {4, ..., 16} per benchmark. Text masking
works best on RoboCasa and state masking on SIMPLER-WidowX (Section 3.2).

## Evaluation

Start the server as above, then run the benchmark client in its own environment:

| Benchmark | Client | Environment |
|---|---|---|
| RoboCasa | [`examples/robocasa/main.py`](examples/robocasa/main.py) | [RoboCasa v0.2](https://github.com/robocasa/robocasa/tree/v0.2) (not v1.x; it requires MuJoCo 3.2.6 and numpy 1.23.x) + robosuite at commit `3cacd1d` (see below), `gymnasium==1.0.0`; env wrappers adapted from GR00T N1 in `examples/robocasa/robocasa_env` |
| SIMPLER-WidowX | [`examples/simpler/main.py`](examples/simpler/main.py) | `third_party/SimplerEnv-OpenVLA` (submodule), with `ManiSkill2_real2sim` at [allenzren/ManiSkill2_real2sim@91d154bf](https://github.com/allenzren/ManiSkill2_real2sim/tree/91d154bfd864577f8d2e80f3fc2f8b4d9df9ae5c) (the client reads the end-effector pose, `obs["agent"]["eef_pos"]`) and `gymnasium<1.0` |
| LIBERO | [`examples/libero/main.py`](examples/libero/main.py) | `third_party/libero` (submodule), see [`examples/libero/README.md`](examples/libero/README.md) |
| DROID robot (π0-FAST-DROID) | [`examples/droid/main.py`](examples/droid/main.py) | See [`examples/droid/README.md`](examples/droid/README.md) |

The RoboCasa results in the paper use robosuite at commit
[`3cacd1d`](https://github.com/ARISE-Initiative/robosuite/commit/3cacd1d) (2025-07-22). Later commits seed the environments
differently ([#724](https://github.com/ARISE-Initiative/robosuite/pull/724)), so the same seed builds different kitchen
scenes. On top of it, apply upstream commit `232ce7d`, which makes the GL context current before rendering; without it some
episodes crash with `mujoco.FatalError: Default framebuffer is not complete`. It changes no scene or physics.

```bash
git clone https://github.com/ARISE-Initiative/robosuite && cd robosuite
git checkout 3cacd1d && git cherry-pick -n 232ce7d
pip install -e .
```

The MG-Select settings of the main results, as server flags (`--policy.best-of-n N --policy.temperature τ
--policy.reference <masking> --policy.ref-temperature τ_reg`):

| Benchmark | N | τ | Masking | τ_reg | Protocol |
|---|---|---|---|---|---|
| RoboCasa | 4 | 0.5 | `text` | 4.0 | 24 tasks, 50 episodes each (5 environments), generative textures |
| SIMPLER-WidowX | 4 | 0.1 | `state` | 10.0 | 4 tasks, the 24 object configurations of each |
| LIBERO | 4 | 0.5 | `text+state` | 8.0 | 4 suites, 50 trials per task |

All clients use environment seed 7 by default, and MG-Select results are averaged over three policy seeds
(`serve_policy.py --seed`).

Install the client package in the benchmark environment (`pip install -e packages/openpi-client`), then for example:

```bash
# RoboCasa, one task with 5 parallel environments
python examples/robocasa/main.py --env-name PnPCounterToSink --n-envs 5 --n-episodes 50 --generative-textures \
  --video-path data/robocasa/PnPCounterToSink

# SIMPLER-WidowX, one task (the eggplant task starts the robot at a different pose)
python examples/simpler/main.py --task-name widowx_spoon_on_towel --logging-dir data/simpler
python examples/simpler/main.py --task-name widowx_put_eggplant_in_basket --logging-dir data/simpler \
  --robot-init-x-range 0.127 0.127 1 --robot-init-y-range 0.06 0.06 1

# LIBERO, one suite
python examples/libero/main.py --args.task-suite-name libero_spatial --args.video-out-path data/libero/libero_spatial
```

The clients write per-episode videos and results, and resume an interrupted run. On RoboCasa the first 5 FAST tokens of
every chunk are constant (base motion and control mode), so the client skips them before aggregating.

## Citation

```bibtex
@inproceedings{jang2026verifierfree,
  title     = {Verifier-free Test-Time Sampling for Vision-Language-Action Models},
  author    = {Suhyeok Jang and Dongyoung Kim and Changyeon Kim and Youngsuk Kim and Jinwoo Shin},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=UD4Rw8MOEK}
}
```

> [!NOTE]
> While we have made efforts to ensure the correctness of the released code, unintentional errors may have been
> introduced during code cleanup and preparation. If you encounter any issues reproducing the results reported in our
> paper, please feel free to reach out or open an issue. We will continue to verify and improve the codebase.

## Acknowledgments

This code is built on [openpi](https://github.com/Physical-Intelligence/openpi) (Apache-2.0). The RoboCasa environment
wrappers are adapted from [GR00T N1](https://github.com/NVIDIA/Isaac-GR00T) (Apache-2.0) and gymnasium (MIT), and the SIMPLER
client follows [open-pi-zero](https://github.com/allenzren/open-pi-zero) and
[SimplerEnv-OpenVLA](https://github.com/DelinQu/SimplerEnv-OpenVLA).
