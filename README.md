# When Do Representations Matter for DINO-WM? Checkpoint Sensitivity and Adaptation under Visual Corruptions

*Course Final Project — `wm-long-horizon` (CSCI 8945, Fall 2026, University of Georgia)*  
*Authors: Ruqing Liu and Ke Deng*

> **Final Report:** [Markdown](report/report.md) · [LaTeX (ICLR 2027)](report/report.tex) · [PDF](report/report.pdf) · [Numbers Audit](report/numbers_audit.md) · [Figure Index](report/figures.md)

Built on top of [DINO-WM](https://github.com/gaoyuezhou/dino_wm) (pinned submodule in `third_party/dino_wm/`), this project investigates when and how visual representations matter for long-horizon autoregressive rollout and closed-loop planning on **Push-T** across two complementary regimes:

1. **Clean Push-T (full-epoch 2×2):** Crossing encoder trainability (`Frozen` DINOv2 vs. zero-initialized ControlNet-style `Bypass`) with training objective (`TF` one-step teacher forcing vs. `Noise` input-latent perturbation), evaluated via physical-state probes, 229 sliding-window rollouts, and 50-goal closed-loop CEM planning.
2. **Visually Corrupted Push-T (rapid adaptation benchmark):** Comparing clean-target supervision (`head`, `LoRA`), prediction-loss encoder/predictor/joint adaptation (`e2pred`, `predft`, `predft_lowlr`, `joint`), and discounted bisimulation (`bisim` v1–v3) on top of the authors' released Push-T checkpoint, paired with two-protocol state probing (Protocol A clean-space transfer vs. Protocol B re-fitted decodability).

---

## Key Findings

### 1. Clean Push-T: Checkpoint Lottery, Weight Averaging, and Protocol Sensitivity
- **Severe checkpoint lottery:** Within a single `Frozen + TF` training run (1 epoch, 18,685 trajectories, 61,929 steps), 50-goal planning success swings from **0.46** (`step52720`, 23/50) to **0.90** (`step61929`, 45/50) and **0.92** (`step56020`, 46/50), making single-checkpoint comparisons unreliable.
- **Weight averaging is a free improvement:** Both planning-tested arithmetic averages (`avg5`, `avgW1`) reach **0.92–0.94** planning success (matching the authors' released checkpoint at **0.92**), and all six tested averaging windows reduce 10-step rollout error below their best individual member (from 19.0–38.7 px to **12.9 px** at `avg5`).
- **Input-latent noise + averaging halves 20-step error:** `Frozen + Noise` (`avg5`) achieves the lowest rollout error overall (**8.9 px** at $h_{10}$, **13.6 px** at $h_{20}$ — half the authors' released checkpoint's 28.0 px), while planning saturates near ceiling (**0.94** vs. **0.92**).
- **Evaluation protocol reverses the 2×2 ranking:** `Bypass + Noise` wins on the pre-registered last-5-checkpoint mean (−6.0 px [−9.6, −2.2], interaction −5.5 px [−9.9, −0.6]) but loses that advantage once averaged (+1.6 px [+0.2, +3.1] vs. `Frozen + Noise` `avg5`).

| Model (Clean Push-T, valid 21 scenes) | $h_{10}$ Error (px) | $h_{20}$ Error (px) | 50-Goal Planning Success |
|---|---:|---:|---:|
| `Frozen + TF` (`step52720` / `step61929`) | 38.7 / 19.0 | 83.6 / 50.6 | **0.46** / **0.90** |
| `Frozen + TF` (`avg5` / `avgW1`) | 12.9 / 13.1 | 26.7 / 23.3 | **0.92** / **0.94** |
| `Frozen + Noise` (`avg5`) | **8.9** | **13.6** | **0.94** |
| `Bypass + Noise` (`last-5 mean` / `avg5` / `step61929`) | 18.8 / 10.5 / 14.4 | 42.4 / 24.4 / 29.8 | — / — / **0.92** |
| Authors' released checkpoint (`model_latest.pth`) | 14.6 | 28.0 | **0.92** |

### 2. Visually Corrupted Push-T: Clean Supervision vs. Prediction-Loss Adaptation
- **Clean-target supervision works:** On the 6-task FP32 visual corruption suite (two training seeds), the contextual residual `head` (12,288 params) reliably improves control (**+19.1 / +18.8 pp** on `texture`, **+12.5 / +11.2 pp** on held-out `composed`). Rank-4 `LoRA` is stronger on `static_t` (**+15.6 / +11.8 pp**) but sensitive to training mix and seed.
- **Prediction-loss rapid adaptation yields no consistent gain:** Replacing clean supervision with world-model prediction loss fails across encoder-side (`e2pred`, `random_t`, `random_t_mild`), predictor-side (`predft`, `predft_lowlr`), and joint (`joint`) arms; all three discounted-bisimulation iterations (`bisim` v1–v3) proved undecidable on harmful adaptation bases.
- **Distribution alignment, not positional decodability, tracks control:** On clean frames, frozen DINOv2 already achieves a **3.02 px** probe floor. Under corruptions, re-fitted probe error remains **≤ 7.03 px** (Protocol B) while clean-probe error surges to **13–45 px** (Protocol A). Across pooled conditions, planning tracks clean-probe alignment (Spearman $\rho = -0.76$; within-condition pooled-rank $\rho = -0.37$) more closely than re-fitted decodability ($\rho = -0.40$; within-condition $-0.10$), motivating predictor–feature distribution matching as a leading hypothesis alongside our conditional semi-gradient analysis (`report/report.md` §4.5).

| Visual Benchmark Arm (FP32, 6 Push-T tasks, s0 / s1) | Train Mix | `clean` | `static_t` | `texture` | `composed` |
|---|---|---:|---:|---:|---:|
| `frozen` (official DINOv2 + ViT predictor) | — | 78.08 | 66.63 | 54.75 | 51.57 |
| `head` (clean-target MSE, 12.3K params) | 5-cond | 80.50 / 84.54 | 69.94 / 76.22 | **73.89 / 73.51** | **64.08 / 62.73** |
| `LoRA` (clean-target MSE, 12.3K params) | 5-cond | 81.83 / 79.28 | **82.22 / 78.46** | 61.83 / 61.63 | 52.50 / 51.50 |
| `e2pred` (frozen-predictor 1-step MSE) | 5-cond | 72.16 / 71.33 | 71.65 / 61.50 | 49.44 / 45.19 | 39.88 / 40.36 |
| `predft` (predictor LoRA + LN, lr 3e-4) | 6-cond | 75.83 / 74.72 | 54.79 / 50.28 | 29.50 / 21.82 | 21.26 / 20.69 |
| `joint` (`predft` + `e2pred`) | 6-cond | 76.74 / 71.33 | 53.34 / 49.64 | 29.72 / 24.60 | 22.69 / 21.94 |

*Note: `head`, `LoRA`, and `e2pred` rows come from the 5-condition training mix (`visual_bench_e2`), while `predft` and `joint` come from the 6-condition training mix including `random_t` (`visual_bench_predft`). See [report/report.md](report/report.md) Appendix C.4 Panel 2 for all arms side by side under the 6-condition mix.*

---

## Repository Layout

```text
report/                 Final report (report.md, ICLR 2027 report.tex, references.bib, report.pdf, numbers_audit.md, figures.md)
rswm/                   Core package:
  train.py                Clean-regime training entry point (Hydra)
  models/                 e2_dino_ctrl.py (Bypass), dino_lora.py, predictor_lora.py, state_adapter.py
  objectives/             t0_onestep, t1_unroll, t2_consistency, t2v2_consistency, t3_perturb (Noise)
  eval/                   rollout_sliding.py, probe.py, avg_ckpt.py, avg_windows.py, report_2x2.py, planning_curve.py
  visual_bench*.py        Visual corruption benchmark, corruptions, FP32 CEM control, and Protocol A/B probing
  bisim_loss.py           Discounted bisimulation + VICReg loss (v1/v2/v3)
configs/                Hydra: train.yaml + encoder/ objective/ experiment/ (upstream groups such as env/ are exposed via hydra_plugins/) and fixed splits (eval_sets/)
scripts/                Setup, data download, upstream planner wrapper (upstream.py), analysis scripts, server/SLURM launchers
notes/                  Pre-registered hypotheses (hypotheses.md), full run log (experiments.md), visual_benchmark.md, eval_tables.md
outputs/                Committed summary tables, JSON metrics, and figures referenced by the report (checkpoints/logs are gitignored)
tests/                  Unit & compatibility tests (pytest)
third_party/dino_wm/    Pinned upstream DINO-WM submodule (never edited; runtime shims in rswm/compat.py)
```

---

## Setup

### 1. Environment and Dependencies
```bash
git clone --recurse-submodules https://github.com/sukiqwq/wm-long-horizon.git
cd wm-long-horizon
bash scripts/setup_env.sh          # creates conda/micromamba env "rswm", or ./.venv via uv if conda is absent
cp .env.example .env               # configure RSWM_DATA_DIR, RSWM_OUTPUT_DIR, WANDB_*
micromamba activate rswm           # or: conda activate rswm / source .venv/bin/activate
```

Dependencies are pinned in [environment.yaml](environment.yaml) (Python 3.10) and [requirements.txt](requirements.txt) (`torch 2.9.1+cu128`, `torchvision 0.24.1`, `numpy 1.26`, `hydra-core 1.3.2`, `gym 0.23.1`, `decord 0.6.0`). To update the lockfile, edit `requirements.in` and run:
```bash
uv pip compile requirements.in -o requirements.txt --python-version 3.10 --emit-index-url
```

### 2. Datasets and Pretrained Checkpoints
```bash
bash scripts/download_data.sh               # point_maze (~29 GB), wall_single (~55 GB), pusht_noise (~3 GB)
bash scripts/download_data.sh checkpoints   # authors' pretrained DINO-WM checkpoints (required for visual benchmark)
```
Plan ~100 GB of disk space for all extracted datasets (only `pusht_noise` + `checkpoints` are required to reproduce the Push-T experiments in the report).

### 3. Sanity Checks
```bash
RSWM_FORCE_MUJOCO_STUB=1 python -m pytest -q
python -m rswm.train experiment=smoke_test   # quick GPU sanity run (~2–4 min)
```

<details>
<summary>Platform notes (PointMaze MuJoCo, WSL2 memory, multi-GPU server queue)</summary>

- **PointMaze planning** (not needed for Push-T or Wall) requires `mujoco-py`: run `bash scripts/setup_mujoco.sh` and `source scripts/mujoco_env.sh` before planning. Set `RSWM_FORCE_MUJOCO_STUB=1` to bypass MuJoCo imports during Push-T/Wall runs or tests.
- **WSL2 RAM limit:** To avoid OOM-resetting the WSL2 VM when using many dataloader workers, launch training inside a cgroup (e.g., `systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0 python -m rswm.train ...`).
- **Detached GPU job queue:** On shared servers without SLURM, `scripts/server/queue.sh start <gpu> <queue-file>` runs one bash command per line detached from SSH (`status` / `retry` / `stop`). `scripts/slurm/train.sbatch` works both with `sbatch` and as a plain launcher.

</details>

---

## Reproducing Experiments

Always run commands from the repository root as Python modules (entry points automatically register `third_party/dino_wm` via `rswm/compat.py`).

### Clean Push-T 2×2 (Full Epoch, 61,929 Steps)
Note: `configs/encoder/e2_dino_ctrl.yaml` defaults to `encoder.rho=1.0`; all `Bypass` runs in the report override `encoder.rho=0.1`.
```bash
# Frozen + TF (E0 + T0)
python -m rswm.train env=pusht encoder=e0_dino objective=t0_onestep experiment=pusht_full1ep training.seed=0

# Bypass + TF (E2 + T0)
python -m rswm.train env=pusht encoder=e2_dino_ctrl encoder.rho=0.1 objective=t0_onestep experiment=pusht_full1ep training.seed=0

# Frozen + Noise (E0 + T3)
python -m rswm.train env=pusht encoder=e0_dino objective=t3_perturb experiment=pusht_full1ep training.seed=0

# Bypass + Noise (E2 + T3)
python -m rswm.train env=pusht encoder=e2_dino_ctrl encoder.rho=0.1 objective=t3_perturb experiment=pusht_full1ep training.seed=0
```

### Checkpoint Weight Averaging, Rollout Evaluation, and Planning
```bash
# Arithmetic weight average of the last 5 checkpoints -> checkpoints/model_avg5.pth
python -m rswm.eval.avg_ckpt --run_dir <run_dir> \
  --ckpts step49420,step52720,step56020,step59320,step61929 --name avg5

# Sliding-window rollout evaluation (21 validation scenes, 229 windows, horizon 20)
python -m rswm.eval.rollout_sliding --run_dir <run_dir> --ckpt avg5 --split valid --stride 10 --horizon 20

# Fit and apply physical-state probe (eval_dir is a positional argument)
python -m rswm.eval.probe fit   --run_dir <run_dir> --out <probe_dir>
python -m rswm.eval.probe apply --probe <probe_dir>/probe.pt <run_dir>/eval/valid_slide10_h20_avg5

# 50-goal closed-loop CEM planning via upstream planner
python scripts/upstream.py plan --config-name plan_pusht.yaml model_name=<run_name>
```

### Visual Corruption Benchmark and Two-Protocol State Probing
First convert the official Push-T checkpoint if not already cached (`python scripts/convert_official_pusht.py`). All benchmark runs enforce FP32 planning (`RSWM_PLAN_FP32=1`):
```bash
# Example: clean-target adapters + e2pred (seed 0)
CFG=configs/experiment/visual_bench_e2_s0.yaml
python -m rswm.visual_bench init      --config $CFG
python -m rswm.visual_bench train     --config $CFG --env pusht
RSWM_PLAN_FP32=1 python -m rswm.visual_bench pusht --config $CFG --shard 0
RSWM_PLAN_FP32=1 python -m rswm.visual_bench pusht --config $CFG --shard 1
python -m rswm.visual_bench summarize --config $CFG

# Two-protocol state probing (Protocol A clean transfer & Protocol B re-fitted decodability)
PCFG=configs/experiment/visual_bench_probe.yaml
python -m rswm.visual_bench_probe prepare   --config $PCFG
python -m rswm.visual_bench_probe condition --config $PCFG --condition static_t   # repeat per condition
python -m rswm.visual_bench_probe analyze   --config $PCFG
```
Configs for `random`, `random_mild`, `predft`, `predft_lowlr`, and `bisim` (v1/v2/v3) follow the same pattern under `configs/experiment/visual_bench_*.yaml`.

---

## Compiling the Report (ICLR 2027 LaTeX)

The LaTeX source uses the official ICLR 2027 style files bundled in `report/`:
```bash
cd report
pdflatex report.tex && bibtex report && pdflatex report.tex && pdflatex report.tex
```

---

## Documentation & Audit Trail

- [report/report.md](report/report.md) — Complete final report (Markdown source of truth)
- [report/numbers_audit.md](report/numbers_audit.md) — Line-by-line provenance mapping of reported numbers to saved outputs
- [notes/hypotheses.md](notes/hypotheses.md) — Pre-registered decision rules and commit-stamped verdicts
- [notes/experiments.md](notes/experiments.md) — Complete chronological experiment log
- [notes/visual_benchmark.md](notes/visual_benchmark.md) — Visual corruption benchmark protocol and arm-by-arm analysis
- [notes/eval_tables.md](notes/eval_tables.md) — Consolidated rollout, probe, and planning tables
- [notes/e2_design.md](notes/e2_design.md) & [notes/dino_wm_patches.md](notes/dino_wm_patches.md) — Encoder bypass specification and upstream compatibility notes
