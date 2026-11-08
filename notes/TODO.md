# TODO (mirrors PROJECT_BRIEF.md §6; tick items here or track them as GitHub Issues)

## Phase 0 — environment & reproduction
- [x] repo initialised per §7.1 (.gitignore, README, environment.yaml, scripts/download_data.sh, .env.example, smoke_test.yaml; dino_wm as submodule @ 0a9492f)
- [x] local 5090: env built, torch sees the GPU
- [ ] A6000 server: clone, `bash scripts/setup_env.sh`, confirm torch sees the GPU (note driver version in README)
- [x] Push-T / PointMaze / Wall data downloaded (not in git)
- [x] vanilla training runs on PointMaze subset (smoke test + unmodified upstream train.py via scripts/upstream.py)
- [ ] vanilla training on Push-T (throughput check)
- [ ] plan.py reproduces paper-level success rate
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
