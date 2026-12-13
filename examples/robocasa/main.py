"""RoboCasa evaluation client (24 atomic kitchen tasks, PandaOmron).

Start a policy server first (see the README), then run one task:

    python examples/robocasa/main.py --env-name PnPCounterToSink --n-envs 5 --video-path data/robocasa/PnPCounterToSink

Each finished episode is appended to <video-path>/prediction.txt together with its video, so an interrupted run resumes
where it stopped (with --n-envs > 1). When all episodes are done the success rate is written as the last line.

With a Best-of-N server (--policy.best-of-n N > 1) the client selects one of the N candidate action chunks per
environment by the token-level scores the server returns (see openpi_client.mg_select).
"""

import dataclasses
import glob
import logging
import os
import time
from typing import Literal
import warnings

import numpy as np
from openpi_client import mg_select
from openpi_client import websocket_client_policy as _websocket_client_policy
from robocasa_env.robocasa_wrapper import load_robocasa_gym_env
from tqdm import tqdm
import tyro

warnings.simplefilter("ignore", category=FutureWarning)

# The order of the 53-D state the policy was trained on (observation.state of the LeRobot dataset).
STATE_KEYS = (
    "state.base_position",
    "state.base_rotation",
    "state.end_effector_position_absolute",
    "state.end_effector_position_relative",
    "state.end_effector_rotation_absolute",
    "state.end_effector_rotation_relative",
    "state.gripper_qpos",
    "state.gripper_qvel",
    "state.joint_position",
    "state.joint_position_cos",
    "state.joint_position_sin",
    "state.joint_velocity",
)
# Reward of the dummy steps returned by sub-environments that have finished their episodes.
DUMMY_REWARD = -999.0


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8000
    seed: int = 7

    env_name: str = "PnPCounterToSink"  # RoboCasa task name
    video_path: str = "data/robocasa/videos"  # videos and prediction.txt
    n_episodes: int = 50
    n_envs: int = 1  # parallel environments (n_episodes must be divisible by n_envs)

    robots: list[str] = dataclasses.field(default_factory=lambda: ["PandaOmron"])
    layout: list[int] = dataclasses.field(default_factory=lambda: [-1])
    style: list[int] = dataclasses.field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6, 7, 8, 11])
    generative_textures: bool = False

    # Best-of-N selection, used when the server samples N > 1 candidates.
    #   kl_divs:   MG-Select (--policy.reference text|state|text+state) or uniform-KL (--policy.reference uniform)
    #   log_probs: likelihood Best-of-N
    score: Literal["kl_divs", "log_probs"] = "kl_divs"
    aggregation: str = "first5"  # first<k>, sum or avg over the action tokens


def episode_ranges(n_episodes: int, n_envs: int) -> list[tuple[int, int]]:
    """The global episode indices [start, end) run by each environment."""
    assert n_episodes % n_envs == 0, "n_episodes must be divisible by n_envs"
    per_env = n_episodes // n_envs
    return [(i * per_env, (i + 1) * per_env) for i in range(n_envs)]


def _video_episodes(video_path: str, env_name: str) -> dict[int, str]:
    episodes = {}
    for path in glob.glob(os.path.join(video_path, f"{env_name}-env*-episode_*.mp4")):
        try:
            episodes[int(path.split("episode_")[1].split(".mp4")[0])] = path
        except (IndexError, ValueError):
            logging.warning(f"Unexpected video file name: {path}")
    return episodes


def load_finished_episodes(video_path: str, env_name: str) -> dict[int, bool]:
    """Reads the finished episodes ({episode: success}) of an earlier run. An episode counts as finished only if it has
    both a result and a video; incomplete leftovers (a video without a result or vice versa) are removed."""
    prediction_file = os.path.join(video_path, "prediction.txt")
    results = {}
    if os.path.exists(prediction_file):
        with open(prediction_file) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 4 and parts[0] == "episode" and parts[2] == "is_success:":
                    results[int(parts[1])] = parts[3] == "True"

    videos = _video_episodes(video_path, env_name)
    for episode, path in videos.items():
        if episode not in results:
            logging.warning(f"Removing the video of unfinished episode {episode}: {path}")
            os.remove(path)
    results = {episode: success for episode, success in results.items() if episode in videos}
    if os.path.exists(prediction_file):
        _write_predictions(prediction_file, results)
    return results


def _write_predictions(prediction_file: str, results: dict[int, bool], n_episodes: int | None = None) -> None:
    with open(prediction_file, "w") as f:
        for episode in sorted(results):
            f.write(f"episode {episode} is_success: {results[episode]}\n")
        if n_episodes is not None and len(results) == n_episodes:
            n_success = sum(results.values())
            f.write(f"is_success: {n_success / n_episodes:.2f} ({n_success}/{n_episodes})\n")


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    np.random.seed(args.seed)

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    metadata = client.get_server_metadata()
    action_horizon = metadata["action_horizon"]
    best_of_n = metadata.get("best_of_n", 1)
    logging.info(f"Server: {metadata}")

    os.makedirs(args.video_path, exist_ok=True)
    prediction_file = os.path.join(args.video_path, "prediction.txt")
    results = load_finished_episodes(args.video_path, args.env_name)
    ranges = episode_ranges(args.n_episodes, args.n_envs)
    # Environments run their episodes in order, so the finished ones form a prefix of each range.
    skip_episodes_per_env = [sum(start <= e < end for e in results) for start, end in ranges]
    if args.n_envs == 1 and results:
        raise ValueError(
            f"{len(results)} finished episodes found in {args.video_path}; resuming needs --n-envs > 1. "
            "Use an empty --video-path to start over."
        )

    env = load_robocasa_gym_env(
        args.env_name,
        seed=args.seed,
        n_envs=args.n_envs,
        n_episodes=args.n_episodes,
        robots=args.robots,
        camera_widths=256,
        camera_heights=256,
        render_onscreen=False,
        obj_instance_split="A",
        generative_textures="100p" if args.generative_textures else None,
        randomize_cameras=False,
        layout_ids=args.layout,
        style_ids=args.style,
        video_path=args.video_path,
        action_horizon=action_horizon,
        video_delta_indices=np.array([0]),
        state_delta_indices=np.array([0]),
        skip_episodes_per_env=skip_episodes_per_env,
    )

    completed = sum(skip_episodes_per_env)
    episode_numbers = [start + skip for (start, _), skip in zip(ranges, skip_episodes_per_env, strict=True)]
    successes = [False] * args.n_envs
    start_time = time.time()

    obs, _ = env.reset(seed=args.seed)
    pbar = tqdm(total=args.n_episodes - completed, desc=args.env_name)
    while completed < args.n_episodes:
        state = np.concatenate([obs[key] for key in STATE_KEYS], axis=2)  # (B, 1, 53)
        element = {
            "video.left_view": np.squeeze(obs["video.left_view"], axis=1),
            "video.right_view": np.squeeze(obs["video.right_view"], axis=1),
            "video.wrist_view": np.squeeze(obs["video.wrist_view"], axis=1),
            "state": np.squeeze(state, axis=1),
            "annotation.human.action.task_description": [
                obs["annotation.human.action.task_description"][i][0] for i in range(args.n_envs)
            ],
            # One seed per episode makes the sampled candidates reproducible regardless of n_envs.
            "episode_seeds": np.asarray([args.seed + e for e in episode_numbers], dtype=np.int32),
        }
        outputs = client.infer(element)

        if best_of_n > 1:
            action_chunk, _, _ = mg_select.select_best_of_n(
                outputs["actions"],
                outputs["action_tokens"],
                outputs[args.score],
                aggregation=args.aggregation,
                skip_tokens=mg_select.ROBOCASA_SKIP_TOKENS,
            )
        else:
            action_chunk = outputs["actions"]
            if action_chunk.ndim == 2:  # single environment
                action_chunk = action_chunk[None]

        action_dict = {
            "action.base_motion": action_chunk[..., :4],
            "action.control_mode": (action_chunk[..., 4:5] > 0.5).astype(action_chunk.dtype),
            "action.end_effector_position": action_chunk[..., 5:8],
            "action.end_effector_rotation": action_chunk[..., 8:11],
            "action.gripper_close": (action_chunk[..., 11:12] > 0.5).astype(action_chunk.dtype),
        }
        obs, rewards, terminations, truncations, infos = env.step(action_dict)

        for i in range(args.n_envs):
            if rewards[i] == DUMMY_REWARD:
                continue
            success = infos["success"][i]
            if isinstance(success, list | tuple | np.ndarray):
                success = len(success) > 0 and success[0]
            successes[i] |= bool(success)

            if terminations[i] or truncations[i]:
                results[episode_numbers[i]] = successes[i]
                with open(prediction_file, "a") as f:
                    f.write(f"episode {episode_numbers[i]} is_success: {successes[i]}\n")
                successes[i] = False
                episode_numbers[i] += 1
                completed += 1
                pbar.update(1)

    pbar.close()
    env.close()
    logging.info(f"{args.n_episodes} episodes took {time.time() - start_time:.0f} s")

    _write_predictions(prediction_file, results, args.n_episodes)
    n_success = sum(results.values())
    logging.info(f"Success rate: {n_success / args.n_episodes:.2f} ({n_success}/{args.n_episodes})")


if __name__ == "__main__":
    main(tyro.cli(Args))
