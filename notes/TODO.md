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
- [x] rswm/eval/rollout.py (2026-11-09: load_world_model, held-out windows, latent/pixel/action-sensitivity metrics, curves.npz, latents.pt, qualitative.png)
- [x] rswm/eval/metrics.py (+ tests/test_metrics.py, 7 tests)
- [x] rswm/eval/probe.py (fit on real-frame latents, trajectory-level hold-out; apply adds state_pos/state_angle + probe floor to an eval dir)
- [x] rswm/eval/plots.py (curves.png with std bands + decoder/probe floors, summary.md/csv, divergence.csv with τ from the baseline label)
- [x] RQ1 reference curves on the authors' checkpoint done (`outputs/figures/author_pusht/`, experiments.md 2026-11-09) — [ ] same for our T0 seeds after training

## Final scope (decided 2026-11-09; supersedes the matrix in PROJECT_BRIEF §4 and the Phase 2–4 lists below)
Push-T main matrix, 8 runs, every run ≤ 10 h on one A6000, all with `experiment=pusht_budget`
(first 1000 rollouts, 10 epochs, batch 32; T0 ≈ 9 h; changed from 2000×2 on 2026-11-09):

| variant | seeds | runs | role |
|---|---|---|---|
| T0 one-step baseline | 0, 1, 2 | 3 | baseline (statistics: T0 vs T2, 3 vs 3) |
| T2 unroll + overlap consistency (main method) | 0, 1, 2 | 3 | main result |
| T1 multi-step unroll | 0 | 1 | "intermediate method" marker on the plots |
| T3 perturbation injection | 0 | 1 | "existing method" marker on the plots |

Wall check: T0 and T2, 1 seed each (budget TBD after a 1-epoch throughput run; expected 2–4 h each).
K is fixed to 10 (no K ablation; say so in the report). Cut: E1, PointMaze experiments, T4, planning-horizon sweep
(planning: only T0 vs T2 success rate at the default horizon).
Server rules: at most two GPUs at a time, jobs go through `scripts/server/queue.sh` so they outlive the session.

## Scope 2026-11-17 (user decision; supersedes "Final scope" below for the remaining work) — main experiment E0-T0 vs E2-T0
- Only E0-T0 vs E2-T0. T1 / T2 / T2-v2 are not studied further; their results go to an appendix "collapse under low-diversity
  training" (the 1000-rollout subset covered 10 scenes). T3 is not run this time.
- Training data: the whole Push-T train split (18 685 trajectories = 185 scenes × 101 noisy replays), not the first-1000 subset.
- Budget by steps: 32 920 optimiser steps (= 3 292 it × 10 epochs of the old budget) at batch 32 ≈ 0.54 epoch of the 1.98 M
  slices; batches = a fixed random permutation of all training slices (`training.data_seed`), checkpoints at 10 973 / 21 947 / 32 920.
- **Budget correction 2026-11-18 (user decision)**: 32 920 steps were only 0.53 epoch; both runs are continued from their step-32 920
  checkpoints to the full epoch, 61 929 steps (1 981 721 slices / 32; the last batch has 25 slices and is kept, DataLoader drop_last=False,
  identical for E0 and E2). New checkpoints every 3 300 steps (36 220 … 59 320) + 61 929, each evaluated on valid like before. The
  step-32 920 results stay in the notes as the interim result; 61 929 is the main result. **Done 2026-11-19 03:30 UTC** (experiments.md).
- **2×2 second half (user decision 2026-11-19)**: E0+T3 and E2+T3, seed 0, one epoch, same permutation / init / checkpoint grid as the
  T0 pair; pre-registered analysis (last-5-checkpoint mean, two-level bootstrap, contrasts a–d, weight-averaged variant). **Done
  2026-11-20 05:00 UTC** (eval_tables.md last section; RQ2 / RQ3 drafts in experiments.md).
- One seed (0); E0 and E2 see the identical batch sequence and identical predictor / decoder initial weights (patches.md #10).
- E2 = configs/encoder/e2_dino_ctrl.yaml with `encoder.rho=0.1` (ρ = 1 left only ≈ 3 % residual); everything else unchanged.
- Evaluation on the valid split (21 trajectories = 21 distinct scenes, unseen by every model, as in DINO-WM), sliding starts every
  10 raw steps, scene-level bootstrap CIs, E2 − E0 paired by scene; authors' checkpoint as the reference. Branch `main-e0-vs-e2`.
- Procedure: verify data → engineering → smoke (300 steps each) → report and wait for confirmation → full training via the scheduler.
- **Done 2026-11-18 10:00 UTC**: both runs trained (E0 10.9 h on GPU 1, E2 11.6 h on GPU 6, scheduler `scripts/server/sched.py`),
  evaluated at 1/3, 2/3 and the end; results in eval_tables.md (last section), figures in outputs/figures/e0_vs_e2/. Final: E2-T0 worse
  than E0-T0 from h5 on (h10 +7.5 px [+4.6, +10.7]); interim lead of E2 at 1/3 and 2/3 reversed in the last third. Single seed.

## Phase 2 — training objectives
- [x] T0 Push-T × 3 seeds (`experiment=pusht_budget`; e10 + e3 evals + probe done)
- [x] T1 multi-step unroll implemented (`rswm/objectives/t1_unroll.py`, K = 10, uniform weights, activation checkpointing; smoke OK) — [x] Push-T × 1 seed done 2026-11-13 (collapsed by both gate criteria)
- [x] T2 overlap consistency implemented (`t2_consistency.py`: K = 10, k_offset = 5, λ = 1, stop-grad on the short branch; smoke OK) — [x] Push-T × 3 seeds done 2026-11-13 (all collapsed, H3)
- [x] T3 perturbation injection implemented (`t3_perturb.py`: Gaussian noise 0.1 × latent std on visual+proprio inputs; smoke OK) — [x] Push-T × 1 seed done
- [x] Wall: 1-epoch throughput run → fix `experiment=wall_budget`; then T0, T2 × 1 seed

## Phase 3 — representation axis
- cut (E1 dropped in the final scope)

## Phase 4 — planning & write-up
- [x] planning success rate T0 vs T2 at the default horizon (Push-T, Wall) — eval_tables.md Planning table (11-17): Push-T T0 0.52 ± 0.03, T2 0.09 ± 0.01, T1 0.22, T3 0.50; Wall T0 0.78, T2 0.86
- [ ] figures, tables, report (note K fixed to 10, E1/PointMaze/T4 cut)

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

## Decisions 2026-11-09 17:30 (user)
- Keep 10 epochs for every Push-T run (equal data); evaluate every run at **epoch 10** (equal samples) and **epoch 3** (≈ equal
  wall-clock to a 10 h T0 run); plots in two groups. Report: all conclusions are relative under the same budget; T0 is under-trained
  relative to the authors' model.
- Queue order: T2 s0/s1 (running) → T0 s2 → T3 s0 → Wall T0 → Wall T2 → T2 s2 → T1 s0 → planning → figures. No downgrades;
  deadline ≈ 2026-11-20.
- Wall: `experiment=wall_budget` = all rollouts, 6 epochs, num_hist 1 (as the authors), **K = 5, k_offset 2** (10-frame trajectories
  cannot hold a 1 + 10 window); report notes the different K per environment and why.
- After training: hand over T0-vs-T2 latent-error curves + divergence tables for the epoch-10 and epoch-3 groups before any re-runs.

## Plan 2026-11-11 evening (user; supersedes every earlier queue arrangement) — implemented 2026-11-12
- **Deadlines**: progress presentation before 2026-11-18 (research question, data so far, why continue). Data cut-off
  **2026-11-17 12:00 UTC**; later results are marked pending; unfinished runs are evaluated at epoch 3 and flagged.
- [x] E2 implemented: `encoder=e2_dino_ctrl` (rswm/models/e2_dino_ctrl.py, notes/e2_design.md), residual penalty in
  `objectives.compute_loss`, per-epoch monitor (rel residual, latent frame variance, action sens, probe h1) for every
  objective; `objective=t0_onestep` registered for the rswm loop (E2+T0). Transfer test: `encoder=e2_frozen
  encoder.from_run=<E2 run>` (rswm/models/e2_frozen.py). 31 unit tests pass. — [x] PointMaze smoke
  (`scripts/server/smoke_e2.sh`, GPU 5, 2026-11-12 02:55–04:04 UTC): E2+T0 → transfer → E2+T1 → E2+T2-v2 all passed (experiments.md).
- [x] Gated queues (`scripts/server/e2_chain.sh`, decisions in `outputs/server_logs/decisions/`, verdicts appended to
  experiments.md; no early stop):
  GPU 4: (T2 s2 evals) → E2+T0 s0 → gate(T1 e10) E2+T1 | E2+T3 → transfer(E2 encoder of that run) → E2+T0 s1 → planning → figures
  GPU 5: (T1 evals) → E0+T2-v2 s0 → gate(E0+T2-v2 e3) E2+T2-v2 | E2+T3 → transfer → planning
  Gate rule = collapse_check: action_sens h20 < 0.3 or h1 pos err > 2 × T0 ⇒ fallback. Caveat: T0's own seeds have
  action_sens 0.09–1.7 at h20, so the 0.3 threshold can trip without a collapse (T3 s0: 0.17, flagged).
- [x] notes/hypotheses.md (H1, H3 verified; H2, H4–H7 pending), notes/presentation_data.md (4-number rows, appended
  automatically by the chain; `python -m rswm.eval.report`).
- [x] 11-14: E2+T0 s0 done (106 px / 0.050 / 9.0 / r 0.025); chain bug (log on stdout → probe path) fixed; E2 probes now fitted on unseen trajectories
- [x] 11-14: E2+T3 s0 done (87 px / 0.38 / 9.0 / r 0.032; E0+T3 45 px) → H7 one seed against; transfer(E2+T3) training on GPU 4
- [ ] presentation figures: `rswm/eval/presentation.py` → `outputs/figures/presentation/` (daily from 11-13; 11-14 17:30: all five figures written; fig4 right panel carries the held-out verdict; regenerate when E2+T0 s1 lands)
- [x] 11-13: unroll implementation audit (K=1 twin run bit-exact, alignment unit test, diag_unroll.png): no bug; H2 verdict written; notes/presentation_outline.md
- [x] 11-13: T1 s0 + T2 s2 evaluated; T1 gate pre-computed → **E2+T3** (collapse_check.json in the T1 e10 eval dir, same thresholds as the gate; H2 不成立)
- [x] E2+T0 s1/s2, E2+T3 s1/s2 (done 11-15 23:49 UTC) → H5 成立 / H7 不成立 with 3 seeds; fig3/fig4 regenerated 11-17
- [x] 11-17 12:00 UTC: tables frozen (every queued run finished before the cut-off, nothing pending); verdicts in hypotheses.md

## Queue state 2026-11-11 17:45 UTC (superseded by the plan above) (see `scripts/server/queue.sh status`)
Done: T0 s0/s1/s2, T2 s0/s1, T3 s0, Wall T0 (+ wall probe), Wall T2, all with e10+e3 evals and probes. No failures.
GPU 4: T2 s2 (running, epoch 2, ends ≈ 11-13 01:30 UTC) → evals → planning (T0 s0/s2, T2 s0/s2, Wall T0) → final figures (waits for GPU 5)
GPU 5: T1 s0 (running, epoch 1, 6.4 s/it, ends ≈ 11-13 01:00 UTC) → evals → planning (T0 s1, T2 s1, T1, T3, Wall T2)
Preliminary comparison written to notes/experiments.md (2026-11-11 entry); figures in `outputs/figures/prelim_*`.
User decision 2026-11-11: add T2-v2 (`objective=t2v2_consistency`: λ 0.1, warm-up 2+1 epochs, consistency only on short-branch steps m ≥ 5) (T4 = T3 noise + T2-v2 was implemented but **cut by the user on 2026-11-11 — not run**); per-epoch monitor + suspected-collapse check at epoch 3, no early stop. Smoke on PointMaze first (`scripts/server/smoke_v2.sh`), then queue on Push-T with `experiment=pusht_budget`.

## Queue state 2026-11-09 17:30 (see `scripts/server/queue.sh status`)
GPU 4: T2 s0 (running, 3 h 43 min/epoch, ends ≈ 11-11 00:00) → evals e10+e3 → T0 s2 → Wall T0 + wall probe → T2 s2 → planning (T0 s0/s2, T2 s0/s2, Wall T0) → final figures (waits for GPU 5)
GPU 5: T2 s1 (running, ends ≈ 11-11 01:30) → evals → T3 s0 → Wall T2 → T1 s0 → planning (T0 s1, T2 s1, T1, T3, Wall T2)
Expected end of training ≈ 2026-11-13, planning ≈ 2026-11-14.
