"""Builds the RoboCasa training sets of the paper (24 atomic kitchen tasks, PandaOmron, N demonstrations per task) as
LeRobot v2.1 datasets, from the per-task RoboCasa datasets of GR00T N1 (`single_panda_gripper.*` in
nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim).

    # The first 1,000 episodes of each task (chunk-000) cover every training set of the paper.
    huggingface-cli download nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim --repo-type dataset \
        --include "single_panda_gripper.*/meta/*" "single_panda_gripper.*/data/chunk-000/*" \
                  "single_panda_gripper.*/videos/chunk-000/*" --local-dir <gr00t-root>
    python examples/robocasa/make_robocasa_subset.py --gr00t-root <gr00t-root> --num-demos 100 \
        --output-root $HF_LEROBOT_HOME

The dataset is written to <output-root>/lerobot_robocasa/robocasa_kitchen_24tasks_<N>demos, which the training configs
expect. As in the paper, the demonstrations of a task are drawn from its first 100 episodes (its first 300 for 300
demos): when N is smaller than this pool, the pool is shuffled with --random-seed (42) and the first N are kept.
"""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import shutil

import numpy as np
from tqdm import tqdm
import tyro

TASK_PATTERN = "single_panda_gripper.*"
VIDEO_KEYS = ("observation.images.left_view", "observation.images.right_view", "observation.images.wrist_view")
CHUNK_SIZE = 1000
# Columns kept in the output parquet files. The per-task annotation columns index per-task task tables, so they are
# replaced by `task_index` into the merged table.
NUMERIC_KEYS = ("observation.state", "action")


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def default_pool_size(num_demos: int) -> int:
    """Episodes per task the paper's training sets were drawn from."""
    return 100 if num_demos <= 100 else 300


def select_episodes(task_episodes: dict[str, list[dict]], num_demos: int, pool_size: int, random_seed: int):
    """Picks the episodes of each task: the first `pool_size` episodes, shuffled and truncated if `num_demos` is
    smaller. Tasks are processed in the given order with one random generator, as in the paper."""
    rng = random.Random(random_seed)
    selected = {}
    for task, episodes in task_episodes.items():
        pool = sorted(episodes, key=lambda e: e["episode_index"])[:pool_size]
        if len(pool) < num_demos:
            raise ValueError(f"{task} has {len(pool)} episodes, fewer than {num_demos}")
        if num_demos < len(pool):
            pool = pool.copy()
            rng.shuffle(pool)
        selected[task] = pool[:num_demos]
    return selected


def _file_path(template: str, chunks_size: int, episode_index: int, **kwargs) -> str:
    return template.format(episode_chunk=episode_index // chunks_size, episode_index=episode_index, **kwargs)


def _episode_stats(table) -> dict:
    stats = {}
    for key in NUMERIC_KEYS:
        values = np.asarray(table.column(key).to_pylist(), dtype=np.float64)
        stats[key] = {
            "min": values.min(0).tolist(),
            "max": values.max(0).tolist(),
            "mean": values.mean(0).tolist(),
            "std": values.std(0).tolist(),
            "count": [len(values)],
        }
    return stats


def _copy_episode(job: dict) -> dict:
    """Writes one episode (parquet and videos) under its new index and returns its stats."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    src, dst, new_index = Path(job["src_root"]), Path(job["dst_root"]), job["new_index"]
    table = pq.read_table(src / job["src_data"])
    length = table.num_rows
    if length != job["length"]:
        raise ValueError(f"{src / job['src_data']} has {length} frames, episodes.jsonl says {job['length']}")

    def column(values, dtype):
        return pa.array(values, type=dtype)

    out = pa.table(
        {
            "observation.state": table.column("observation.state"),
            "action": table.column("action"),
            "timestamp": table.column("timestamp"),
            "frame_index": column(np.arange(length), pa.int64()),
            "episode_index": column(np.full(length, new_index), pa.int64()),
            "index": column(np.arange(job["start"], job["start"] + length), pa.int64()),
            "task_index": column(np.full(length, job["task_index"]), pa.int64()),
        }
    )
    data_path = dst / _file_path(job["data_path"], CHUNK_SIZE, new_index)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out, data_path)

    for video_key in VIDEO_KEYS:
        video_path = dst / _file_path(job["video_path"], CHUNK_SIZE, new_index, video_key=video_key)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / job["src_videos"][video_key], video_path)
    return {"episode_index": new_index, "stats": _episode_stats(out)}


def main(
    gr00t_root: Path,
    num_demos: int,
    output_root: Path,
    pool_size: int | None = None,
    random_seed: int = 42,
    workers: int | None = None,
) -> None:
    """
    Args:
        gr00t_root: directory with the 24 per-task GR00T datasets (`single_panda_gripper.<Task>`).
        num_demos: demonstrations per task (30, 100 or 300 in the paper).
        output_root: LeRobot home; the dataset is written to
            <output_root>/lerobot_robocasa/robocasa_kitchen_24tasks_<num_demos>demos.
        pool_size: episodes per task to draw from (default: 100 for up to 100 demos, otherwise 300).
        random_seed: seed of the per-task shuffle.
        workers: processes used to copy the episodes.
    """
    task_dirs = sorted(Path(gr00t_root).glob(TASK_PATTERN))
    if len(task_dirs) != 24:
        raise ValueError(f"Expected 24 {TASK_PATTERN} datasets in {gr00t_root}, found {len(task_dirs)}")
    pool_size = pool_size or default_pool_size(num_demos)

    task_episodes = {d.name: _read_jsonl(d / "meta" / "episodes.jsonl") for d in task_dirs}
    selected = select_episodes(task_episodes, num_demos, pool_size, random_seed)
    infos = {d.name: json.loads((d / "meta" / "info.json").read_text()) for d in task_dirs}

    output_path = Path(output_root) / f"lerobot_robocasa/robocasa_kitchen_24tasks_{num_demos}demos"
    if output_path.exists():
        shutil.rmtree(output_path)
    (output_path / "meta").mkdir(parents=True)
    info = infos[task_dirs[0].name]

    # The instruction of an episode is the first entry of its `tasks` (the others are the task name and "Valid").
    tasks: dict[str, int] = {}
    episodes, jobs, start = [], [], 0
    for d in task_dirs:
        src_info = infos[d.name]
        for episode in selected[d.name]:
            instruction = episode["tasks"][0]
            task_index = tasks.setdefault(instruction, len(tasks))
            new_index, old_index = len(episodes), episode["episode_index"]
            episodes.append({"episode_index": new_index, "tasks": [instruction], "length": episode["length"]})
            jobs.append(
                {
                    "src_root": str(d),
                    "dst_root": str(output_path),
                    "src_data": _file_path(src_info["data_path"], src_info["chunks_size"], old_index),
                    "src_videos": {
                        k: _file_path(src_info["video_path"], src_info["chunks_size"], old_index, video_key=k)
                        for k in VIDEO_KEYS
                    },
                    "data_path": info["data_path"],
                    "video_path": info["video_path"],
                    "new_index": new_index,
                    "task_index": task_index,
                    "length": episode["length"],
                    "start": start,
                }
            )
            start += episode["length"]

    with ProcessPoolExecutor(max_workers=workers) as executor:
        episode_stats = list(tqdm(executor.map(_copy_episode, jobs, chunksize=8), total=len(jobs), desc="Episodes"))

    features = {k: v for k, v in info["features"].items() if k in (*NUMERIC_KEYS, "timestamp", *VIDEO_KEYS)}
    for key in ("frame_index", "episode_index", "index", "task_index"):
        features[key] = {"dtype": "int64", "shape": [1], "names": None}
    info = {
        **info,
        "codebase_version": "v2.1",
        "total_episodes": len(episodes),
        "total_frames": start,
        "total_tasks": len(tasks),
        "total_videos": len(VIDEO_KEYS) * len(episodes),
        "total_chunks": (len(episodes) + CHUNK_SIZE - 1) // CHUNK_SIZE,
        "chunks_size": CHUNK_SIZE,
        "splits": {"train": f"0:{len(episodes)}"},
        "features": features,
    }
    (output_path / "meta" / "info.json").write_text(json.dumps(info, indent=4))
    with open(output_path / "meta" / "tasks.jsonl", "w") as f:
        for instruction, task_index in tasks.items():
            f.write(json.dumps({"task_index": task_index, "task": instruction}) + "\n")
    with open(output_path / "meta" / "episodes.jsonl", "w") as f:
        for episode in episodes:
            f.write(json.dumps(episode) + "\n")
    with open(output_path / "meta" / "episodes_stats.jsonl", "w") as f:
        for stats in sorted(episode_stats, key=lambda s: s["episode_index"]):
            f.write(json.dumps(stats) + "\n")
    print(f"Wrote {len(episodes)} episodes ({start} frames, {len(tasks)} instructions) to {output_path}")


if __name__ == "__main__":
    tyro.cli(main)
