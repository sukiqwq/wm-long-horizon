# TODO (mirrors PROJECT_BRIEF.md §6; tick items here or track them as GitHub Issues)

## Phase 0 — environment & reproduction
- [x] repo initialised per §7.1 (.gitignore, README, environment.yaml, scripts/download_data.sh, .env.example, smoke_test.yaml; dino_wm as submodule @ 0a9492f)
- [x] local 5090: env built, torch sees the GPU
- [ ] A6000 server: clone, `bash scripts/setup_env.sh`, confirm torch sees the GPU (note driver version in README)
- [x] Push-T / PointMaze / Wall data downloaded (not in git)
- [x] vanilla training runs on PointMaze subset (smoke test + unmodified upstream train.py via scripts/upstream.py)
- [ ] vanilla training on Push-T (throughput check)
- [~] plan.py reproduces paper-level success rate — Push-T done (0.90 @ MPC iter 0, 0.92 @ iter 1; see notes/experiments.md); Wall + PointMaze pending
- [ ] notes/dino_wm_walkthrough.md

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
3. PointMaze planning needs mujoco-py. Status: `scripts/dev/try_mujoco_egl.sh` (EGL builder, env-var
   patches to site-packages mujoco_py/builder.py, backup builder.py.orig) got past compilation and failed
   only because `patchelf` was not on PATH; the script now prepends the env's bin dir — rerun it:
   `bash scripts/dev/try_mujoco_egl.sh > /tmp/try_mujoco_egl.log 2>&1; tail -5 /tmp/try_mujoco_egl.log`
   If it prints `render OK`, run `plan --config-name plan_point_maze.yaml model_name=point_maze planner.max_iter=3`
   with the same env vars the script exports. If it fails: `uv pip uninstall mujoco-py` (or keep
   `RSWM_FORCE_MUJOCO_STUB=1`) and do PointMaze planning on the A6000 server.
4. Then fill notes/dino_wm_walkthrough.md §7, README version table, and tick the items above.
