# LIBERO Benchmark

This example runs the LIBERO benchmark: https://github.com/Lifelong-Robot-Learning/LIBERO

Note: When updating requirements.txt in this directory, there is an additional flag `--extra-index-url https://download.pytorch.org/whl/cu113` that must be added to the `uv pip compile` command.

This example requires git submodules to be initialized. Don't forget to run:

```bash
git submodule update --init --recursive
```

## With Docker

```bash
# Grant access to the X11 server:
sudo xhost +local:docker

export SERVER_ARGS="--policy.config pi0_fast_libero_joint --policy.dir checkpoints/pi0_fast_libero_joint/my_run/9999"
docker compose -f examples/libero/compose.yml up --build
```

## Without Docker

Terminal window 1:

```bash
# Create virtual environment
uv venv --python 3.8 examples/libero/.venv
source examples/libero/.venv/bin/activate
uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
uv pip install -e packages/openpi-client
uv pip install -e third_party/libero
export PYTHONPATH=$PYTHONPATH:$PWD/third_party/libero

# Run the simulation (one suite: libero_spatial, libero_object, libero_goal or libero_10)
python examples/libero/main.py --args.task-suite-name libero_object --args.video-out-path data/libero/libero_object
```

Terminal window 2:

```bash
# Run the server, e.g. MG-Select with N=4 candidates
uv run scripts/serve_policy.py --policy.config pi0_fast_libero_joint \
  --policy.dir checkpoints/pi0_fast_libero_joint/my_run/9999 \
  --policy.best-of-n 4 --policy.temperature 0.5 --policy.reference text --policy.ref-temperature 8.0
```

## Results

Per-task success rates are appended to `<video-out-path>/results.tsv`. Paper results (π0-FAST, 10k steps, average over
3 seeds):

| Model | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-Long | Average |
|-------|---------------|---------------|-------------|-------------|---------|
| π0-FAST (reproduced) | 97.4 | 95.4 | 95.6 | 79.6 | 92.0 |
| + MG-Select* | 97.2 | 98.0 | 94.5 | 82.7 | 93.1 |
