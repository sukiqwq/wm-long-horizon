# Rollout-Stable Latent World Models (CSCI 8945, Fall 2026)

Does rollout-aware training (multi-step unroll, overlapping-trajectory consistency) reduce
error accumulation in latent world models, and does the answer depend on the encoder?
Architecture is fixed to [DINO-WM](https://github.com/gaoyuezhou/dino_wm) (pinned submodule);
we only vary the **training objective** (T0–T3, T2-v2) and the **encoder** (E0 frozen DINOv2; E2 = frozen DINOv2 +
zero-initialised trainable bypass, `notes/e2_design.md`; E1 was cut).
Full spec: [PROJECT_BRIEF.md](PROJECT_BRIEF.md). Task list: [notes/TODO.md](notes/TODO.md).

## Layout
```
third_party/dino_wm/   pinned submodule, never edited (deviations: notes/dino_wm_patches.md)
rswm/                  our package: data/ models/ objectives/ eval/ train.py compat.py paths.py
configs/               Hydra: train.yaml + env/ encoder/ objective/ experiment/ (upstream groups are visible via hydra_plugins/)
scripts/               download_data.sh setup_env.sh slurm/
notes/                 walkthrough, interfaces, experiment log (committed)
data/ outputs/         gitignored; locations set by RSWM_DATA_DIR / RSWM_OUTPUT_DIR
```

## Setup (both machines)
```bash
git clone --recurse-submodules <repo-url> wm-long-horizon && cd wm-long-horizon
bash scripts/setup_env.sh          # micromamba/conda env "rswm" from environment.yaml + locked requirements.txt
cp .env.example .env               # set RSWM_DATA_DIR, RSWM_OUTPUT_DIR, WANDB_* for this machine
micromamba activate rswm           # or: conda activate rswm
bash scripts/download_data.sh      # point_maze, pusht_noise, wall_single  (~6 GB zips -> ~90 GB extracted, see below)
bash scripts/download_data.sh checkpoints   # optional: the authors' pretrained Push-T / PointMaze / Wall models
```
Versions are locked in `environment.yaml` (python 3.10) and `requirements.txt`
(torch 2.9.1+cu128, torchvision 0.24.1, numpy 1.26, hydra 1.3.2, gym 0.23.1, decord 0.6.0).
`requirements.txt` is generated from `requirements.in`; edit the `.in`, then
`uv pip compile requirements.in -o requirements.txt --python-version 3.10 --emit-index-url`.

| machine | GPU | driver | torch | status |
|---|---|---|---|---|
| local (WSL2) | RTX 5090 32 GB, sm_120 | 591.44 (CUDA 13.1) | 2.9.1+cu128 | works (`experiment=local_5090`: batch 16, 8 workers) |
| server (wnlab-asimov2) | 8× RTX A6000 48 GB, sm_86 (shared; GPU 2 has faulty VRAM, never use it) | 580.178.04 (CUDA 13.0) | 2.9.1+cu128 | works (uv `.venv`, no conda, no SLURM; batch 32 Push-T ≈ 1.0 s/it, 36 GB) |

Disk: the zips are small but `obses/` are stored as raw uint8 tensors — PointMaze ≈ 29 GB,
Wall ≈ 55 GB, Push-T (mp4) ≈ 3 GB. Plan ≈ 100 GB per machine.

**PointMaze planning** (not training) needs `mujoco-py`, which is not in the lock because it
compiles against MuJoCo 2.1 + GL headers. `bash scripts/setup_mujoco.sh` does it without sudo
(MuJoCo 2.1 binaries, conda-forge GL/EGL/patchelf, `mujoco-py==2.1.2.14`, a two-line patch to
mujoco-py's `builder.py` so the headless EGL renderer is selected; verified on WSL2 + 5090).
Then `source scripts/mujoco_env.sh` in any shell that runs PointMaze planning. Push-T and Wall
planning need nothing extra. If mujoco-py is installed but broken, `RSWM_FORCE_MUJOCO_STUB=1`
makes `import env` fall back to the stub (training/tests keep working).

**WSL2 memory**: the VM has 30 GB RAM + 8 GB swap; 16 dataloader workers on Push-T filled it and reset the VM.
Run GPU jobs inside a cgroup so the kernel kills the job instead of the VM:
`systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 python -m rswm.train ...`
(and consider `memory=48GB` in `%USERPROFILE%\.wslconfig`). Datasets live on `F:` (`RSWM_DATA_DIR=/mnt/f/...`)
to keep the C: vhdx small; drvfs reads at ~150 MB/s, which is not the bottleneck.

## Resuming on another machine (e.g. the A6000 server)
```bash
git clone --recurse-submodules git@github.com:sukiqwq/wm-long-horizon.git && cd wm-long-horizon
bash scripts/setup_env.sh                      # conda env `rswm`, or ./.venv via uv when there is no conda (server)
cp .env.example .env && $EDITOR .env           # RSWM_DATA_DIR / RSWM_OUTPUT_DIR / WANDB_*
bash scripts/download_data.sh                  # ~100 GB; idempotent via .extracted markers
RSWM_FORCE_MUJOCO_STUB=1 python -m pytest -q   # 5 tests: submodule, upstream imports, Hydra composition
python -m rswm.train experiment=smoke_test     # 2–4 min on a GPU: PointMaze 40 rollouts, 1 epoch
```
Then read `notes/TODO.md` (what is done / next), `notes/experiments.md` (every run so far) and
`notes/dino_wm_walkthrough.md` §7 (reproduction numbers). PointMaze *planning* additionally needs
`bash scripts/setup_mujoco.sh` + `source scripts/mujoco_env.sh` (both backends). Batch 32 fits on 48 GB.
`scripts/slurm/train.sbatch` works with `sbatch` or, on a node without SLURM, as a plain launcher:
`CUDA_VISIBLE_DEVICES=<idle gpu> nohup bash scripts/slurm/train.sbatch env=pusht ... > outputs/server_logs/x.log 2>&1 &`.
`.claude/`, `.env`, `data/`, `outputs/`, `wandb/` are git-ignored on purpose.

**A6000 server (wnlab-asimov2) specifics**: shared 8-GPU node, no sudo, no conda, no SLURM; `setup_env.sh`
therefore builds `./.venv` with uv (system python has no `Python.h`). Activate with `source .venv/bin/activate`.
Pick an idle GPU with `nvidia-smi` and pin it via `CUDA_VISIBLE_DEVICES`; **GPU 2 has faulty VRAM** (silent NaNs,
ECC off), never use it. `/home` is a 2.5 TB share, so data and outputs live in the repo (`.env` points there).
`WANDB_MODE=offline` on the server; `wandb sync outputs/...` later.
Use **at most two GPUs at a time**, and run everything through the detached job queue so that jobs outlive the SSH /
Claude session: `scripts/server/queue.sh start <gpu> <queue-file>` (one runner per GPU, one bash command per line,
done/failed markers next to the queue file), `scripts/server/queue.sh status`, `... retry <queue-file>`, `... stop <gpu>`.
Queue files live in `outputs/server_logs/queues/`; per-job logs in `<queue-file>.state/<job-id>.log`.

## Run an experiment
Always from the repo root, as a module (the entry point adds `third_party/dino_wm` to `sys.path`):
```bash
python -m rswm.train experiment=smoke_test                      # ~minutes, run after every code change
python -m rswm.train env=pusht objective=t0_onestep training.seed=0
python -m rswm.train env=point_maze objective=t0_onestep training.seed=1 training.epochs=50
```
One variant = one config: `env/` (point_maze | pusht | wall, from dino_wm), `encoder/` (e0_dino, …),
`objective/` (t0_onestep, …), `experiment/` (global overrides). Outputs land in
`$RSWM_OUTPUT_DIR/<env>/<encoder>/<objective>/<seed>/` with `checkpoints/model_{epoch}.pth`,
`hydra.yaml` (resolved config) and sample plots; metrics go to wandb (`WANDB_MODE=offline` works, then `wandb sync`).

## Evaluate
Phase 1 (`rswm/eval/`): `python -m rswm.eval.rollout run_dir=... ` → `metrics.json` + curves + figures.
Until then, the upstream planner can be run on any checkpoint with
`python scripts/upstream.py plan --config-name plan_pusht.yaml model_name=<run>` (see notes/dino_wm_walkthrough.md).

## Workflow
`main` always runs. Work on branches (`feat/…`, `exp/…`), merge via PR. Log every run in
[notes/experiments.md](notes/experiments.md) with its wandb link. Interfaces between the two
work streams are fixed in [notes/interfaces.md](notes/interfaces.md).
