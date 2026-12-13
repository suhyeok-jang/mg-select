"""SIMPLER-WidowX (Bridge) evaluation client.

Start a policy server for a `pi0_fast_bridge*` checkpoint first (see the README), then run one task:

    python examples/simpler/main.py --task-name widowx_spoon_on_towel --logging-dir data/simpler

Tasks: widowx_spoon_on_towel, widowx_carrot_on_plate, widowx_stack_cube, widowx_put_eggplant_in_basket. Each runs the 24
object configurations of SimplerEnv's visual-matching setting. The eggplant task uses the sink scene, so pass
`--robot-init-x-range 0.127 0.127 1 --robot-init-y-range 0.06 0.06 1` for it (SimplerEnv `scripts/bridge.sh`).

Videos are saved per episode as <logging-dir>/<task>/{success,failure}_obj_episode_<id>.mp4, and an interrupted run
resumes from the episodes without a video. The success rate is appended to <logging-dir>/average_success.tsv.
"""

import collections
import csv
import dataclasses
import glob
import logging
import os
from typing import Literal

import cv2 as cv
import numpy as np
from openpi_client import mg_select
from openpi_client import websocket_client_policy as _websocket_client_policy
from sapien.core import Pose
import simpler_env
from simpler_env.policies.openpi.geometry import mat2euler
from simpler_env.policies.openpi.geometry import quat2mat
from simpler_env.utils.visualization import write_video
import tqdm
from transforms3d.euler import euler2axangle
from transforms3d.euler import euler2quat
import tyro


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8000

    task_name: str = "widowx_spoon_on_towel"
    robot_init_x_range: list[float] = dataclasses.field(default_factory=lambda: [0.147, 0.147, 1])
    robot_init_y_range: list[float] = dataclasses.field(default_factory=lambda: [0.028, 0.028, 1])
    robot_init_rot_quat_center: list[float] = dataclasses.field(default_factory=lambda: [0, 0, 0, 1])
    robot_init_rot_rpy_range: list[float] = dataclasses.field(default_factory=lambda: [0, 0, 1, 0, 0, 1, 0, 0, 1])
    obj_episode_range: list[int] = dataclasses.field(default_factory=lambda: [0, 24])
    seed: int = 7

    image_size: int = 224
    pred_action_horizon: int = 5
    exec_horizon: int = 4  # actions executed per chunk

    # Best-of-N selection, used when the server samples N > 1 candidates.
    #   kl_divs:   MG-Select (--policy.reference text|state|text+state) or uniform-KL (--policy.reference uniform)
    #   log_probs: likelihood Best-of-N
    score: Literal["kl_divs", "log_probs"] = "kl_divs"
    aggregation: str = "first5"  # first<k>, sum or avg over the action tokens

    logging_dir: str = "data/simpler"


def _linspace(t: list[float]) -> np.ndarray:
    return np.linspace(t[0], t[1], int(t[2]))


def _widowx_state(eef_pos: np.ndarray) -> np.ndarray:
    """End-effector pose in the frame of the Bridge data: xyz + rpy relative to a top-down pose + pad + gripper openness.
    See https://github.com/allenzren/open-pi-zero/blob/c3df7fb062175c16f69d7ca4ce042958ea238fb7/src/agent/env_adapter/simpler.py#L167
    """
    default_rot = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
    rpy = mat2euler(quat2mat(eef_pos[3:7]) @ default_rot.T)
    return np.concatenate([eef_pos[:3], rpy, np.zeros(1), [eef_pos[7]]])


def _env_action(raw_action: np.ndarray) -> np.ndarray:
    """Model action (xyz delta, rpy delta, gripper openness in [0, 1]) -> SimplerEnv WidowX action."""
    axis, angle = euler2axangle(*np.asarray(raw_action[3:6], dtype=np.float64))
    # The WidowX gripper action is 1 for open and -1 for close.
    gripper = 2.0 * (raw_action[6:7] > 0.5) - 1.0
    return np.concatenate([raw_action[:3], axis * angle, gripper])


def run_episode(args: Args, client, env, best_of_n: int, robot_init_xy, robot_init_quat, obj_episode_id: int) -> bool:
    obs, _ = env.reset(
        options={
            "robot_init_options": {"init_xy": np.array(robot_init_xy), "init_rot_quat": robot_init_quat},
            "obj_init_options": {"episode_id": obj_episode_id},
            "seed": args.seed,
        }
    )
    task_description = env.get_language_instruction()
    logging.info(task_description)

    image = obs["image"]["3rd_view_camera"]["rgb"]
    images = [image]
    action_plan = collections.deque()
    done, truncated = False, False
    while not truncated:
        if not action_plan:
            element = {
                "observation/state": _widowx_state(obs["agent"]["eef_pos"]),
                "observation/primary_image": cv.resize(
                    image, (args.image_size, args.image_size), interpolation=cv.INTER_AREA
                ),
                "prompt": task_description,
            }
            outputs = client.infer(element)
            if best_of_n > 1:
                action_chunk, _, _ = mg_select.select_best_of_n(
                    outputs["actions"],
                    outputs["action_tokens"],
                    outputs[args.score],
                    aggregation=args.aggregation,
                    skip_tokens=mg_select.DEFAULT_SKIP_TOKENS,
                )
                action_chunk = action_chunk[0]
            else:
                action_chunk = outputs["actions"]
            action_plan.extend(action_chunk[: args.pred_action_horizon][: args.exec_horizon])

        obs, _, done, truncated, info = env.step(_env_action(action_plan.popleft()))
        if env.get_language_instruction() != task_description:
            task_description = env.get_language_instruction()
            action_plan.clear()
        image = obs["image"]["3rd_view_camera"]["rgb"]
        images.append(image)

    name = f"{'success' if done else 'failure'}_obj_episode_{obj_episode_id}"
    for k, v in info.get("episode_stats", {}).items():
        name += f"_{k}_{v}"
    write_video(os.path.join(args.logging_dir, args.task_name, name + ".mp4"), images, fps=10)
    return bool(done)


def _finished_episodes(video_dir: str) -> dict[int, bool]:
    results = {}
    for path in glob.glob(os.path.join(video_dir, "*_obj_episode_*.mp4")):
        status, rest = os.path.basename(path).split("_obj_episode_", 1)
        results[int(rest.split("_")[0].split(".")[0])] = status == "success"
    return results


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    metadata = client.get_server_metadata()
    best_of_n = metadata.get("best_of_n", 1)
    logging.info(f"Server: {metadata}")

    robot_init_quats = [
        (Pose(q=euler2quat(r, p, y)) * Pose(q=args.robot_init_rot_quat_center)).q
        for r in _linspace(args.robot_init_rot_rpy_range[:3])
        for p in _linspace(args.robot_init_rot_rpy_range[3:6])
        for y in _linspace(args.robot_init_rot_rpy_range[6:])
    ]
    robot_init_xys = [(x, y) for x in _linspace(args.robot_init_x_range) for y in _linspace(args.robot_init_y_range)]
    if len(robot_init_xys) * len(robot_init_quats) != 1:
        raise ValueError("Resuming from videos supports a single robot initial pose.")

    video_dir = os.path.join(args.logging_dir, args.task_name)
    results = _finished_episodes(video_dir)
    episodes = [e for e in range(*args.obj_episode_range) if e not in results]
    logging.info(f"{len(results)} episodes already done, {len(episodes)} to run")

    env = simpler_env.make(args.task_name)
    for obj_episode_id in tqdm.tqdm(episodes, desc=args.task_name):
        results[obj_episode_id] = run_episode(
            args, client, env, best_of_n, robot_init_xys[0], robot_init_quats[0], obj_episode_id
        )
    env.close()

    successes = [results[e] for e in range(*args.obj_episode_range)]
    success_rate = float(np.mean(successes))
    logging.info(f"{args.task_name}: success rate {success_rate:.3f} ({sum(successes)}/{len(successes)})")
    tsv_path = os.path.join(args.logging_dir, "average_success.tsv")
    new_file = not os.path.exists(tsv_path)
    with open(tsv_path, "a", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        if new_file:
            writer.writerow(["task_name", "average_success", "num_episodes"])
        writer.writerow([args.task_name, success_rate, len(successes)])


if __name__ == "__main__":
    main(tyro.cli(Args))
