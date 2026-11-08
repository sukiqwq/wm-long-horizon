# TODO (mirrors PROJECT_BRIEF.md §6; tick items here or track them as GitHub Issues)

## Phase 0 — environment & reproduction
- [x] repo initialised per §7.1 (.gitignore, README, environment.yaml, scripts/download_data.sh, .env.example, smoke_test.yaml; dino_wm as submodule @ 0a9492f)
- [x] local 5090: env built, torch sees the GPU
- [x] A6000 server: clone, `bash scripts/setup_env.sh` (uv backend), torch 2.9.1+cu128 sees 8 GPUs, driver 580.178.04 in README; pytest + smoke test pass; mujoco-py builds (2026-11-08)
- [x] Push-T / PointMaze / Wall data downloaded (not in git)
- [x] vanilla training runs on PointMaze subset (smoke test + unmodified upstream train.py via scripts/upstream.py)
- [x] vanilla training on Push-T (throughput check: batch 16 / 0.36 s/it on the 5090, §7.3; A6000 batch 32 / 1.0 s/it ≈ 15.5 h per full epoch, §7.4)
- [x] plan.py reproduces paper-level success rate — Push-T 0.90/0.92, Wall 0.92 (paper 0.96), PointMaze 1.00 (paper 0.98); see walkthrough §7.2
- [x] notes/dino_wm_walkthrough.md (§7 reproduction log filled)

## Phase 1 — evaluation framework
- [ ] rswm/eval/rollout.py
- [ ] rswm/eval/metrics.py (+ tests/)
- [ ] rswm/eval/probe.py
- [ ] rswm/eval/plots.py
- [ ] full error-accumulation curves for T0+E0 (RQ1)

## Phase 2 — training objectives
- [ ] T1 multi-step unroll (K, w_k, curriculum)
- [ ] T2 overlap consistency (k, m, stop-grad, λ)
- [ ] T3 perturbation injection
- [ ] Push-T {T0,T1,T2,T3} × E0 × 3 seeds

## Phase 3 — representation axis
- [ ] E1 trainable CNN encoder/decoder + reconstruction loss
- [ ] Push-T {T0,T1,T2,T3} × E1
- [ ] Maze/Wall {T0,T2} × E0

## Phase 4 — planning & write-up
- [ ] planning success rate + planning-horizon sweep for all variants
- [ ] figures, tables, report

## Paused 2026-11-08 05:20 — how to resume (local 5090)
All background jobs were stopped at the user's request. Nothing is running; GPU is free.
1. Wall planning (paper 0.96):
   `SDL_VIDEODRIVER=dummy WANDB_MODE=offline python scripts/upstream.py plan --config-name plan_wall.yaml model_name=wall_single planner.max_iter=3`
   (Push-T took ~47 min per MPC iteration with n_evals=50; cap max_iter so it terminates.)
2. Push-T training throughput:
   `WANDB_MODE=offline python -m rswm.train env=pusht env.dataset.n_rollout=1000 training.epochs=1 tag=_tput`
   → write s/epoch estimate for the full 18 685-trajectory set into notes/dino_wm_walkthrough.md §7.
3. PointMaze planning: mujoco-py now works locally (`scripts/setup_mujoco.sh` + `source scripts/mujoco_env.sh`, EGL renderer, 2026-11-08).
   `python scripts/upstream.py plan --config-name plan_point_maze.yaml model_name=point_maze planner.max_iter=3`
4. Then fill notes/dino_wm_walkthrough.md §7, README version table, and tick the items above.

### Local machine notes (2026-11-08 afternoon)
- Datasets + author checkpoints moved to `F:` → `.env` sets `RSWM_DATA_DIR=/mnt/f/wm-long-horizon-data` (drvfs, cold read ~150 MB/s).
  `data/` in the repo is gone; `scripts/download_data.sh` is still idempotent via the `.extracted` markers that moved with it.
- Two WSL VM resets (11:32, 12:26) hit while Wall planning was finishing; most likely cause: C: drive down to <50 GB
  with the WSL vhdx at 187 GB. uv cache (31 GB) and download zips (5.8 GB) were deleted; vhdx needs `Optimize-VHD` from Windows.
- Remaining GPU jobs are queued in `outputs/phase0_logs/phase0_queue.sh` (Wall plan → PointMaze plan → Push-T throughput);
  run `nohup setsid bash outputs/phase0_logs/phase0_queue.sh > outputs/phase0_logs/phase0_queue.log 2>&1 &` when the machine is free.
- Partial results so far: Wall 0.92 after 3 MPC iters (recovered from wandb, twice); PointMaze 5-eval smoke plan 1.0 (1 iter).
