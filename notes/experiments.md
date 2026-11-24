# Experiment log

One entry per run / variant. Keep it short; the wandb link carries the details.

| date | config / command | wandb | key numbers | conclusion |
|---|---|---|---|---|
| | | | | |

## 2026-11-08 — Phase 0: upstream plan.py on Push-T (author checkpoint)
- cmd: `SDL_VIDEODRIVER=dummy WANDB_MODE=offline python scripts/upstream.py plan --config-name plan_pusht.yaml model_name=pusht`
- config: n_evals=50, goal_H=5, goal_source=dset, CEM 300 samples / topk 30 / 30 opt_steps, `max_iter: null` (= run until all 50 succeed)
- runtime on RTX 5090: ~93 s per CEM step → ~47 min per MPC iteration, GPU 99 % / 30.5 GB
- MPC iter 0 success rate **0.90** (paper: 0.90); iter 1 **0.92**; stopped manually during iter 2 (4/50 still failing; with max_iter=inf it may never terminate)
- outputs: `outputs/plan_outputs/20261108_032833_pusht_gHcfg/` (plan_*_output_*.png, plan_targets.pkl, plan_pusht.log)
- takeaway: for our own planning evals set `planner.max_iter` (e.g. 3) or a wall-clock budget; report success at a fixed iteration.

## 2026-11-08 — Phase 0: upstream plan.py on Wall (author checkpoint)
- cmd: `SDL_VIDEODRIVER=dummy WANDB_MODE=offline python scripts/upstream.py plan --config-name plan_wall.yaml model_name=wall_single planner.max_iter=3`
- config: n_evals=50, goal_H=5, goal_source=random_state, CEM 300 / topk 30 / **10** opt_steps, max_iter capped at 3 (upstream: unbounded)
- runtime on RTX 5090: ~35 s per CEM step, 18 min for 3 MPC iterations, GPU ~11 GB; data read from F: (drvfs)
- cumulative success after MPC iter 0 / 1 / 2 = 0.56 / 0.90 / **0.92** (paper 0.96)
- two earlier attempts of the same run died with the whole WSL VM at the end of iter 2 (C: drive nearly full); the recovered
  wandb histories also showed 0.92 at that point, so the number is stable across 3 runs
- outputs: `outputs/plan_outputs/20261108_125401_wall_single_gHcfg/`

## 2026-11-08 — Phase 0: upstream plan.py on PointMaze (author checkpoint)
- cmd: `source scripts/mujoco_env.sh; RSWM_SERIAL_VENV=1 SDL_VIDEODRIVER=dummy WANDB_MODE=offline python scripts/upstream.py plan --config-name plan_point_maze.yaml model_name=point_maze planner.max_iter=3`
- config: n_evals=50, goal_H=5, goal_source=random_state, CEM 300 / topk 30 / 10 opt_steps
- cumulative success after MPC iter 0 / 1 = 0.88 / **1.00** (paper 0.98) → loop terminated after 2 iterations
- runtime on RTX 5090 + WSL2: 39 min (~110 s per CEM step; eval envs rendered serially in-process because the
  upstream 50-subprocess EGL setup deadlocks on WSL), GPU ~29 GB
- outputs: `outputs/plan_outputs/20261108_133733_point_maze_gHcfg/`

## 2026-11-08 — Phase 0: Push-T vanilla training throughput (local 5090)
- batch 32 (upstream default) does not fit in 32 GB: 4.7–30 s/it with the GPU full, one `misaligned address` crash, one OOM
- batch 16, 8 workers: 0.36 s/it, 21 GB; full 1-epoch run on 100 rollouts (5 630 slices): 5 min 9 s incl. validation + checkpoint,
  train loss 1.7098 / val 1.3095 → `outputs/pusht/e0_dino/t0_onestep/0_e1_b16/` (`experiment=local_5090`)
- full Push-T epoch at batch 16 ≈ 11 h locally → use rollout subsets locally, full runs on the A6000
- logs: `outputs/phase0_logs/{train_pusht_tput,diag_b32,diag_b16,diag_b32exp,train_pusht_e1_b16}.log`

## 2026-11-08 — Phase 0: A6000 server bring-up (wnlab-asimov2)
- env: `bash scripts/setup_env.sh` → uv `.venv` (no conda on the node); torch 2.9.1+cu128 on driver 580.178.04, 8× A6000 visible
- `RSWM_FORCE_MUJOCO_STUB=1 python -m pytest -q` → 5 passed; after `scripts/setup_mujoco.sh` the same 5 pass with the real mujoco-py
- smoke test (`experiment=smoke_test`, GPU 4): train 2.3192 / val 2.0189, 4 min 13 s (1.01 s/it at batch 16 — slower than the 5090's ~90 s;
  4 dataloader workers reading raw uint8 PointMaze tensors from the `/home` share, not yet profiled)
- outputs: `outputs/smoke_test/2026-11-08_21-22-22/`, logs in `outputs/server_logs/`

## 2026-11-08 — Phase 0: Push-T vanilla training throughput (A6000, batch 32)
- cmd: `CUDA_VISIBLE_DEVICES=4 python -m rswm.train env=pusht env.dataset.n_rollout=1000 training.epochs=1 tag=_tput` (upstream batch 32, 16 workers)
- 1.0 s/it, 36 GB, GPU 99 %; 3292 it → 55 min 10 s for the training epoch, then CUDA OOM at validation batch 3/67 (44 GB allocated):
  upstream `Trainer.val` runs the forward pass with autograd on. Fixed in `rswm/train.py` (`RswmTrainer.val` under `torch.no_grad()`,
  dino_wm_patches.md #6); no checkpoint from this run.
- re-check with the fix: `env.dataset.n_rollout=100 training.epochs=1 tag=_e1_b32` → 282 it × 1.0 s/it, val 55 s without OOM,
  train 2.0128 / val 1.7350, ckpt in `outputs/pusht/e0_dino/t0_onestep/0_e1_b32/` (total 6.5 min)
- takeaway: 32 samples/s → ≈15.5 h per full Push-T epoch on one A6000 (5090 batch 16: ≈11 h). Plan experiments as rollout subsets × few epochs.
- logs: `outputs/server_logs/train_pusht_tput.log`, `train_pusht_e1_b32.log`

## 2026-11-08 — Phase 0: upstream plan.py on PointMaze (author checkpoint) — A6000, subprocess envs
- cmd: `source scripts/mujoco_env.sh; CUDA_VISIBLE_DEVICES=5 SDL_VIDEODRIVER=dummy WANDB_MODE=offline python scripts/upstream.py plan --config-name plan_point_maze.yaml model_name=point_maze planner.max_iter=3`
  (upstream `SubprocVectorEnv`, 50 EGL subprocesses — the WSL-only `RSWM_SERIAL_VENV=1` is not needed on the server)
- config: n_evals=50, goal_H=5, goal_source=random_state, CEM 300 / topk 30 / 10 opt_steps, max_iter 3
- cumulative success after MPC iter 0 / 1 / 2 = 0.86 / 0.96 / **1.00** (paper 0.98; 5090 run: 0.88 / 1.00 after 2 iters)
- runtime: 21:37 → 23:43 (2 h 05 min) for 3 iterations on an A6000, ~35 GB; after the final 1.00 the run died with CUDA OOM
  inside `eval_actions` → `VQVAE.decode` (needs a 7.2 GiB block; 6.8 GiB free + 6.1 GiB reserved-but-fragmented). The success
  numbers and `logs.json` (3 rows) are complete; only the last decoded visualisation is missing.
- outputs: `outputs/plan_outputs/20261108_213743_point_maze_gHcfg/` (plan{0,1,2}.png, plan_*_output_*.png, 30 mp4, logs.json)
- re-run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (23:44 → 01:54, 2 h 10 min): identical 0.86 / 0.96 / **1.00**
  (deterministic), final eval 1.00, no OOM → `outputs/plan_outputs/20261108_234439_point_maze_gHcfg/`. `scripts/upstream.py`
  now sets that allocator flag by default.

## 2026-11-09 — Phase 2 start: Push-T T0 baselines queued (A6000, detached queues)
- budget for every Push-T run of the final matrix: `experiment=pusht_budget` = **first 1000 rollouts, 10 epochs, batch 32**
  (`tag=_r1000e10`, T0 ≈ 9 h; fixed 2026-11-09 01:10, see below). Train/val split is `random_seed=42` inside dino_wm, so the val
  trajectories are identical across `training.seed`. (The first version of this entry, 2000 rollouts × 2 epochs, was superseded
  the same night and never produced a checkpoint.)
- run dirs: `outputs/pusht/e0_dino/t0_onestep/{0,1,2}_r1000e10/`; logs: `outputs/server_logs/queues/gpu{4,5}.queue.state/<id>.log`
- 2026-11-09 01:10: the initial 2000 × 2 budget was replaced by 1000 rollouts × 10 epochs — the user asked for 10 epochs and
  kept the ≤ 10 h cap for T0. GPU 4 runner restarted (seed 0 relaunched; the partial `0_r2000e2` dir is dead); GPU 5 queue
  picks up the new config automatically.
- _results pending_

## 2026-11-09 — Phase 1: rollout evaluation pipeline (rswm/eval/rollout.py + metrics.py)
- CPU smoke run on the authors' Push-T checkpoint, `split=valid n_traj=2 horizon=5`: 43 s, all outputs written
  (`outputs/eval_smoke/`). Step-1 numbers: latent MSE 0.040, PSNR 35.1 dB (decoder ceiling 40.1), psnr_gain +6.6 dB, LPIPS 0.008.
- Conventions fixed in notes/interfaces.md: images are in [-1, 1] after dino_wm's transform (mapped to [0, 1] for pixel metrics);
  horizons are model steps (×5 raw steps); Push-T eval set = train rollouts ≥ 1000 with ≥ 211 raw steps (50 of 202).
- Queued: authors' checkpoint on `valid` (h20, 14 traj) and `train`-heldout (h40, 50 traj) on GPU 5; our T0 seed 0 eval on GPU 4 after training.
- probe.py / plots.py smoke-tested on CPU (`outputs/probe_smoke`, `outputs/figures_smoke`); the E0 state probe (400 train
  rollouts, 10 % trajectories held out) is queued on GPU 5 after the authors' evals and applied to every Push-T eval dir.

## 2026-11-09 — Phase 2: objectives T1/T2/T3 implemented, PointMaze smoke runs (GPU 5, `experiment=smoke_test`)
- `rswm/objectives/{t1_unroll,t2_consistency,t3_perturb}.py` + `RswmTrainer` (rswm/train.py, patches.md #7); 6 unit tests.
- smoke (40 PointMaze rollouts, 1 epoch): T3 batch 8 train 2.0974 / val 1.6496 (5.6 min); T2 batch 16 train 3.2197 / val 2.7339,
  peak 8.5 GiB, 8.5 min; T1 batch 16 train 3.1268 / val 2.6153, peak 8.5 GiB, 10.5 min (GPU shared with the authors' eval jobs,
  so timings are upper bounds). Unroll losses are sums over 10 steps and not comparable to T0's one-step loss.
- batch 32 should need ≈ 17 GiB for T1/T2 (activation checkpointing per predictor call); the Push-T cost per epoch is unknown
  until T2 seed 0 runs (queued right after T0 seed 0 on GPU 4) — if it exceeds the 10 h cap, decide between fewer epochs
  (equal wall-clock, PROJECT_BRIEF §9) and accepting longer runs.

## 2026-11-09 — RQ1 reference: open-loop rollout error of the authors' Push-T checkpoint (E0 + T0; authors' public checkpoint, 123 858 parameter updates (2× our 61 929; samples seen not determinable from the payload))
- `python -m rswm.eval.rollout run_dir=$RSWM_DATA_DIR/checkpoints/dino_wm/outputs/pusht ...` on two sets (GPU 5, 17 s / 79 s):
  `valid` (14 trajectories ≥ 111 raw steps, horizon 20 = 100 raw steps; clean held-out) and `train` index ≥ 1000, length ≥ 211
  (50 trajectories, horizon 40 = 200 raw steps; these ARE training data of this checkpoint, but the same protocol as for our runs)
- figures / tables: `outputs/figures/author_pusht/{curves.png,summary.md}`; raw: `<ckpt>/eval/{valid_h20_n14,train_h40_n50}_elatest/`

| set | step | latent MSE | PSNR (dB) | decoder ceiling PSNR | LPIPS | PSNR gain vs repeat-last | action sens. |
|---|---|---|---|---|---|---|---|
| valid h20 | 1 / 5 / 10 / 20 | 0.054 / 0.153 / 0.326 / 0.554 | 35.9 / 29.2 / 25.7 / 24.2 | 39–43 | 0.007 / 0.023 / 0.057 / 0.094 | 7.7 / 5.5 / 4.7 / 2.9 | 0 / 0.58 / 0.97 / 1.33 |
| train-heldout h40 | 1 / 5 / 10 / 20 / 40 | 0.037 / 0.059 / 0.105 / 0.341 / 0.557 | 44.9 / 33.4 / 28.7 / 27.9 / 23.7 | 41–49 | 0.001 / 0.006 / 0.020 / 0.041 / 0.116 | 16.4 / 4.9 / 8.0 / 7.5 / 2.9 | 0 / 0.17 / 0.47 / 0.52 / 0.90 |

- divergence step (τ = c × own step-1 MSE): valid c=3/5/10 → 7.8 / 12.0 / 16.2 steps (7 % / 21 % / 57 % never within 20);
  train-heldout c=3/5/10 → 8.7 / 13.4 / 15.8 steps (none "never" within 40).
- reading: error accumulates smoothly, ≈ 10× in latent MSE over 20 steps on held-out data; by step 20 the model is still better than
  the repeat-last-frame baseline (+2.9 dB) and the pixel decoder is not the bottleneck (ceiling ≥ 39 dB). Action sensitivity grows from 0
  to ≈ 1 (predictions under foreign actions diverge about as much as the real trajectories do), so the model does not ignore actions.
  Training trajectories (train-heldout set) are ≈ 1.5× less erroneous than held-out ones at the same step (memorisation gap of the authors' model).
- state probe v1 (mean/max-pooled MLP) looked good in its own validation (5 px) but gave 20–45 px on never-fitted trajectories and 60 px
  at episode starts → replaced by a spatial-softmax keypoint probe fitted on 400 trajectories spread over the dataset (every 40th index,
  eval indices excluded), see below.
- state probe v2 (`rswm/eval/probe.py`, spatial-softmax keypoints): fit on 400 trajectories (every 40th index, eval indices 2929–2978
  excluded), 10 105 frames, 130 s on an A6000 → `outputs/probes/pusht_e0/`. Held-out trajectories: 4.0 px position (median 3.5),
  0.043 rad angle, R² ≥ 0.994; never-fitted check set 1000–1019: 3.8 px / 0.045 rad. Applied to the two reference evals:
  position error valid h1/5/10/20 = 4.4 / 8.5 / 18.2 / 30.3 px (floor on true latents 4.7), train-heldout h1/5/10/20/40 =
  3.4 / 6.3 / 9.5 / 11.8 / 37.9 px (floor 1.7). Push-T positions are in the 512 px world frame; the T block is ≈ 100 px wide.

## 2026-11-09 — Push-T T0 seeds 0/1 done (`experiment=pusht_budget`, 1000 rollouts × 10 epochs, A6000)
- 55 min/epoch, 9.5 h per run; train/val loss per epoch (seed 0): 0.616/0.172, 0.090/0.152, 0.076/0.147, 0.069/0.143, 0.065/0.140,
  0.061/0.139, 0.058/0.139, 0.056/0.137, 0.054/0.136, 0.053/0.135 (seed 1 within ±0.002) — val loss still creeping down at epoch 10.
- rollout eval (train-heldout h40 n50, pooled over the 2 seeds; `outputs/figures/pusht_t0_vs_author/`):

| variant | latent MSE h1 / 5 / 10 / 20 / 40 | PSNR h1 / 20 | psnr gain h5 | state pos h1 / 20 (px) | divergence c=5 |
|---|---|---|---|---|---|
| T0 r1000e10 (2 seeds) | 0.077 / 0.207 / 0.645 / 1.23 / 0.97 | 30.7 / 21.8 | −2.2 dB | 8 / 67 | 8.9 ± 0.4 |
| authors' public checkpoint, 123 858 parameter updates (2× our 61 929; samples seen not determinable from the payload) | 0.037 / 0.059 / 0.105 / 0.34 / 0.56 | 44.9 / 27.9 | +4.9 dB | 3 / 12 | 13.4 ± 1.7 |

- reading: with the budget the baseline is clearly under-trained relative to the authors' model (2× step-1 error, 3.6× at step 20,
  decoded frames fall below the repeat-last-frame baseline around step 5), and seeds differ a lot in action sensitivity
  (seed 0: 1.7 at h20; seed 1: 0.09) → the 3-seed design is needed. Everything is relative T0-vs-T2 under the same budget.
- Wall 1-epoch throughput (`env=wall`, full 1920 rollouts, batch 32): 30 min/epoch incl. 2 min validation, train 1.19 / val 0.34.
  Wall trajectories are 50 raw steps = 10 frame-skipped frames, so a K=10 unroll window (1 + 10 frames) does not fit: Wall T2 needs
  K ≤ 8 (K=5 → 6-frame windows, 21 slices per trajectory). Proposal: `experiment=wall_budget` = full data, 6 epochs (T0 ≈ 3 h), K=5.
- **T2 cost on Push-T**: 7.1 s/it, 1886 it/epoch → 3 h 43 min per epoch (T0: 55 min), 16.4 GiB peak → **≈ 37 h per 10-epoch run**
  (seeds 0 and 1 running since 11:04 / 12:33; epoch-1 loss 1.235 / 0.684 and 1.236 / 0.642). Over the 10 h cap; checkpoints are saved
  every epoch, so an equal-wall-clock variant (epoch-3 checkpoint ≈ 11 h) can be evaluated from the same runs with `epoch=3`.

## 2026-11-09 17:30 — decisions after the T2 cost measurement
- 10 epochs kept for all Push-T runs; each run is evaluated at epoch 10 and epoch 3 (`epoch=3` → `eval/train_h40_n50_e3/`).
- Wall budget fixed: `configs/experiment/wall_budget.yaml` (all rollouts, 6 epochs, num_hist 1, K = 5 / k_offset 2 for T2).
- Queues rewritten (see TODO.md); final `rswm.eval.plots` jobs produce `outputs/figures/{pusht_e10,pusht_e3,wall_e10,wall_e3}/`.

## 2026-11-11 — preliminary Push-T / Wall results (T0 ×3, T2 ×2, T3 ×1, Wall T0/T2; T2 s2 and T1 s0 still training)
- Wall-clock of the finished runs on an A6000: T0 9.5 h, T2 37.5 h, T3 11.2 h (Push-T, 10 epochs); Wall T0 1 h 38 min,
  Wall T2 2 h 25 min (6 epochs, K=5). T2 s2 (GPU 4) and T1 s0 (GPU 5, 6.4 s/it ≈ 3 h 20 min/epoch) end ≈ 2026-11-13 01:30 UTC.
- T2 training/validation loss (its own multi-step objective, not comparable to T0's one-step loss), seeds 0 / 1: val minimum at
  epoch 3 (0.538 / 0.529), then rising to 0.653 / 0.59 at epoch 10 while train loss keeps falling (0.297 → 0.205): T2 overfits
  the 1000-rollout set after epoch 3.
- Preliminary figures (CPU, `outputs/figures/prelim_{pusht_elatest,pusht_e3,wall_elatest,wall_e3}/`; the final ones with T2 s2
  and T1 are produced by the queue). Push-T, train-heldout set, h40 n50, pooled over seeds:

| group | variant | latent MSE h1 / 5 / 10 / 20 / 40 | state pos h1 / 20 (px) | action sens h20 | div. c=3 / 5 / 10 (τ from T0) |
|---|---|---|---|---|---|
| epoch 10 | T0 (3 seeds) | 0.079 / 0.19 / 0.82 / 1.38 / 1.24 | 8 / 78 | 0.82 ± 2.0 | 6.4 / 9.0 / 11.9 |
| epoch 10 | T2 (2 seeds) | 0.187 / 0.29 / 0.81 / 1.46 / 1.24 | 35 / 147 | 0.008 | 4.3 / 9.0 / 10.5 |
| epoch 10 | T3 (1 seed) | 0.079 / 0.12 / 0.59 / 0.93 / 0.45 | 10 / 45 | 0.17 | 7.2 / 9.0 / 16.6 |
| epoch 3 | T0 (3 seeds) | 0.097 / 0.26 / 0.78 / 1.35 / 1.22 | 9 / 84 | 0.11 | 6.2 / 9.0 / 12.5 |
| epoch 3 | T2 (2 seeds) | 0.215 / 0.32 / 0.64 / 1.29 / 1.17 | 46 / 115 | 0.001 | 3.1 / 9.0 / 14.3 |
| epoch 3 | T3 (1 seed) | 0.100 / 0.17 / 0.69 / 1.66 / 1.25 | 10 / 108 | 0.05 | 9.0 / 9.0 / 13.0 |

- Reading (Push-T): **T2 does not improve long-horizon latent error over T0 under this budget**. Its step-1 error is 2.4× T0's
  (0.19 vs 0.08) and the curves meet T0's from step ≈ 10 on; the only clear gain is a much smaller spread over seeds/trajectories.
  Two symptoms point at a collapsed, action-insensitive predictor: action sensitivity ≈ 0.01 at every horizon (T0: 0.1–1.7,
  authors' model: 1.3) and the probe position error at step 1 is already 35 px (T0: 8 px). The consistency target (stop-grad short
  branch) seems to pull the long branch towards a trajectory-average latent. Per seed the T2 numbers are tight (s0/s1 state pos
  h20 = 144 / 149 px; T0 seeds 44 / 90 / 101 px), so this is not a seed effect. The epoch-3 checkpoints (T2's val-loss minimum)
  show the same picture with a slightly lower h10–h40 MSE but worse h1.
- T3 (input noise) is the best single run at epoch 10 on every metric (h20 MSE 0.93, state pos 45 px, PSNR gain stays ≥ 2 dB),
  but with one seed it sits inside T0's seed range on state error (T0 s0 = 44 px), so it is suggestive, not established; at epoch 3
  it is indistinguishable from T0.
- Wall (valid, h8, one seed each, K=5): epoch 6: T0 latent MSE h1/8 = 0.028 / 0.095, T2 = 0.062 / 0.122; divergence c=3 T0 6.7
  (50 % never) vs T2 4.1 (20 % never); state pos h8 10.3 vs 10.7 px; action sensitivity T0 0.87 vs T2 0.60. Epoch 3: T2 catches up
  at h8 (0.143 vs 0.162) and has better SSIM/PSNR gain, but the ordering at h1 is the same. Wall errors are tiny for both
  (PSNR ≥ 36 dB), so the environment barely discriminates.
- Everything is a relative comparison under the same budget (T0 under-trained vs the authors' model, see 2026-11-09 entry).

## 2026-11-11 — T2-v2 and T4 designed (user decision after the T2 collapse), smoke-tested on PointMaze
- `objective=t2v2_consistency` (`rswm/objectives/t2v2_consistency.py`, `configs/objective/t2v2_consistency.yaml`): T2 with
  three changes to the consistency term only — (1) λ = 0.1 (T2's λ was 1.0); (2) warm-up: λ = 0 in epochs 1–2, linear 0 → λ
  inside epoch 3 (continuous time t = epoch − 1 + batch/n_batches), constant from epoch 4; (3) consistency only on overlap
  frames whose short-branch step count m ≥ 5. With K = 10, k_offset = 5 the overlap has m = 1..5, so **only the last
  overlap frame (m = 5, long branch step 10) carries the consistency loss**. Model, K, unroll loss, branch structure,
  short branch from the real context with stop-grad, decoder losses and budget are unchanged.
- `objective=t4_noise_consistency` (`t4_noise_consistency.py`; **cut by the user 2026-11-11, code kept, never run**): T3's noise (0.1 × latent std on visual+proprio) + all T2-v2
  settings. Choice made: the noise is added to the real context window fed to the long branch (the predictor inputs, as
  in T3); targets, decoder losses and the stop-grad short branch stay clean; validation is noise-free.
- Monitoring: `train_unroll_loss`, `train_consistency_loss` (unweighted), `train_consistency_lambda` and the val terms are
  logged separately (wandb + one "components:" line per epoch in the train log). `rswm/eval/monitor.py` runs at every
  epoch end on the first 20 validation trajectories (horizon 10): action sensitivity (h1/5/10) and probe position error
  at h1/h10 → "monitor (valid)" line in the log and `mon_*` wandb keys. The probe is `outputs/probes/<env>_e0/probe.pt`
  (PointMaze probe fitted 2026-11-11 from the authors' checkpoint for the smoke test).
- Suspected-collapse rule (`rswm/eval/collapse_check.py`, applied to the epoch-3 eval after rollout + probe): flag when
  action_sens h20 < 0.3 or state_pos h1 > 2 × T0's mean h1 error (T0 epoch-3 group: 9.47 px → limit 18.9 px). The run is
  never stopped; the verdict goes to `<eval_dir>/collapse_check.json` and one line in this file. Caveat: T0's own epoch-3
  action sensitivity at h20 is 0.11 (seeds 0.02–0.20), i.e. T0 itself would trip the 0.3 rule; the position criterion is
  the discriminative one (T2 collapsed: 46 px vs T0 9.5 px).
- Unit tests: `tests/test_t2v2.py` (7 tests: schedule, overlap selection, v2 == T2 with full overlap and λ, warm-up,
  min_short_steps, T4 == v2 without noise / clean validation, collapse check); 25 tests pass.
- collapse check E0+T3 s0 elatest: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.166 (min 0.3), state_pos h1 = 9.63 px (limit 2.0 x T0 8.27 = 16.5); reasons: action_sens h20 = 0.166 < 0.3
- collapse check E0+T3 s0 e3: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.0455 (min 0.3), state_pos h1 = 9.78 px (limit 2.0 x T0 9.47 = 18.9); reasons: action_sens h20 = 0.0455 < 0.3

## 2026-11-12 — plan of 2026-11-11 implemented: E2 bypass encoder, transfer test, gated queues, hypotheses, presentation data
- **E2** (`encoder=e2_dino_ctrl`, `rswm/models/e2_dino_ctrl.py`, design in notes/e2_design.md): frozen DINOv2 ViT-S/14 +
  trainable copy of its last 3 blocks (+ final norm) fed from block 9's output, zero-initialised linear W_zero, z = z_dino + Δ.
  At step 0 z == E0's latent exactly (unit test, atol 1e-6). Trainable: bypass 5.3 M params + W_zero; DINOv2 itself frozen and
  run under no_grad. Loss = objective loss + ρ · mean(Δ²)/mean(z_dino²) (ρ = 1.0; = ρ r² with r = ‖Δ‖/‖z_dino‖), added in
  `rswm.objectives.compute_loss` for every objective; `training.encoder_lr = 1e-4` (Adam, upstream's encoder optimiser).
  T0 on E2 runs through `objectives.t0_onestep` in RswmTrainer's loop (same loss as upstream `forward`; E0+T0 unchanged).
  Per-epoch monitor for every objective on E2: action sensitivity, probe h1/h10 (E0 probe = exact at step 0, proxy later),
  latent cross-frame variance, rel residual. `rswm.eval.rollout` records `rel_residual` (mean over the eval batches) in metrics.json.
- **Transfer test** (`encoder=e2_frozen encoder.from_run=<E2 run> encoder_tag=e2frozen_<src>`, `rswm/models/e2_frozen.py`):
  the pickled E2 encoder of the source checkpoint, frozen, under a fresh T0 predictor with `experiment=pusht_budget`.
- Unit tests: `tests/test_e2.py` (6; equality with E0 at init, gradient only into the bypass, penalty / rel-residual bookkeeping,
  frozen re-load, t0_onestep == T3 without noise, penalty added in every objective); 30 tests pass.
- **Queues rewritten** (`scripts/server/e2_chain.sh`; planning jobs moved behind the chain; final-figure jobs unchanged):
  GPU 4: T2 s2 evals → E2+T0 s0 → gate(T1 e10) E2+T1 | E2+T3 → transfer(E2 run of that gate) → E2+T0 s1 → planning → figures;
  GPU 5: T1 evals → E0+T2-v2 s0 → gate(E0+T2-v2 e3) E2+T2-v2 | E2+T3 → transfer → planning. Each chain step: train (resumable),
  eval e10 + e3, probe (fitted on the run's own latents for E2, 400 trajectories as for the E0 probe; the source run's probe for
  transfer runs), collapse check with the T0 refs of the same epoch group (verdict lines below), compact rows → notes/presentation_data.md.
  Gate decisions are cached in `outputs/server_logs/decisions/<gate>.txt` and logged here. Caveat (also in hypotheses.md): the
  gate's action-sensitivity threshold 0.3 is above T0's own seeds 1/2 (0.09 / 0.66 at h20) and T3 s0 (0.17), so "suspected
  collapse" can fire without a T2-like collapse; the rule is applied as specified.
- notes/hypotheses.md (H1, H3 verified; rest pending), notes/presentation_data.md (baseline rows), `rswm/eval/report.py`
  (4-number rows), `rswm/eval/presentation.py` (fig1 error accumulation, fig2 h20 bars written to outputs/figures/presentation/;
  fig3–5 appear once E2 / T2-v2 / transfer evals exist).
- PointMaze smoke of E2 (`scripts/server/smoke_e2.sh`, GPU 5 shared with the T1 run, started 02:55 UTC): E2+T0 batch 16:
  1.55 s/it (E0+T0 smoke: 1.0 s/it → ≈ 1.5× as designed), peak 14.6 GiB; epoch 1 train/val rel residual 0.009 / 0.004,
  penalty 3e-4; monitor OK. _(rest of the smoke: see the next entry)_

## 2026-11-12 — E2 PointMaze smoke passed (`scripts/server/smoke_e2.sh`, GPU 5 shared with the T1 run, 02:55–04:04 UTC)
| step | epochs | s/it (batch 16) | peak GiB | rel residual (train / val, last epoch) | eval latent MSE h1/5/10 | notes |
|---|---|---|---|---|---|---|
| E2+T0 | 2 | 1.55 (E0+T0: 1.0) | 14.6 | 0.004 / 0.004 | 1.70 / 1.79 / 2.13 | checkpoint holds `encoder: DinoV2CtrlEncoder`; probe fitted on E2 latents (val 0.10) |
| transfer(E2+T0) | 1 | ≈ E0+T0 | – | (frozen) | 2.09 / 2.22 / 2.50 | frozen encoder re-loaded in a fresh process; loss 2.33 / 2.04 ≈ E2+T0 epoch 1 (2.39 / 2.05) |
| E2+T1 | 1 | 7.3 (E0+T1: ≈ 7.8) | 11.9 | 0.041 / 0.018 | 2.62 / 2.81 / 2.81 | unroll objectives: no measurable E2 overhead (predictor unroll dominates) |
| E2+T2-v2 | 3 | ≈ E0+T2-v2 | 11.9 | 0.018 / 0.014 (val 0.012 → 0.030 → 0.014) | 1.98 / 2.02 / 2.02 | λ 0 → 0 → 0.049 as scheduled; components logged incl. residual terms |
- First attempt died at the checkpoint check: a pickled E2 encoder needs `dinov2.*` importable (torch.hub adds the repo to
  sys.path only while `hub.load` runs) → `compat.ensure_dinov2_importable()` (called by `setup_upstream` and by the E2 module);
  unit test with a fresh subprocess added (`tests/test_e2.py`, 7 tests; 31 pass). Smoke resumed from the saved E2+T0 run.
- Memory: 11.9 GiB at batch 16 for the unroll objectives → ≈ 24 GiB at batch 32 on Push-T (E0+T2 peak was 16.4 GiB); fits
  without `encoder.checkpoint`. Expected Push-T cost: E2+T0 ≈ 14 h, E2+T1 ≈ 35 h, E2+T2-v2 ≈ 40 h.
- ρ = 1.0 kept: the residual stayed ≤ 4 % in every smoke run (multi-step objectives move it faster than T0: 0.04 vs 0.009 after
  one epoch); H5's 10 % bound is checked on Push-T. All four smoke evals are flagged by the 0.3 action-sensitivity rule exactly
  like the E0 smokes (40-rollout PointMaze, 1–3 epochs: not diagnostic), the position criterion never fires.
- Queues are armed: GPU 4 reaches `e2_chain.sh train_eval e2_dino_ctrl t0_onestep 0` after the T2 s2 evals (T2 s2 at epoch 5,
  4.4 h/epoch on the loaded node → ≈ 11-13 06:00 UTC); GPU 5 reaches `train_eval e0_dino t2v2_consistency 0` after the T1
  evals (T1 at epoch 4, 3.35 h/epoch → ≈ 11-13 02:00 UTC).
- collapse check T1 s0 e10 (gate): **疑似塌缩 / suspected collapse** — action_sens h20 = 0.0875 (min 0.3), state_pos h1 = 31.6 px (limit 2.0 x T0 8.27 = 16.5); reasons: action_sens h20 = 0.0875 < 0.3; state_pos h1 = 31.6 > 2.0 x T0 8.27

## 2026-11-13 — T1 s0 and T2 s2 finished; T1 gate → E2+T3; E2 chain started on both GPUs
- Training ended 02:09 (T1 s0, started 11-11 15:46, 34.4 h: the GPU was shared with the E2 smoke for 1 h and both runs stalled
  ≈ 10 min at 01:30 UTC when other users' jobs pushed the node into memory pressure — load 311, 12.9 GB swap, our trainers had
  ≈ 1 GB swapped out; they recovered to 6.4 / 7.1 s/it by themselves, no restart) and 02:22 UTC (T2 s2, 38.4 h). Evals e10 + e3
  + probe done by 02:50; full rows in eval_tables.md, compact rows in presentation_data.md.
- **T1 s0 (e10)**: h20 position 104 px (T0 78 ± 30), action sens h20 0.088, h1 position 31.6 px = 3.8 × T0 (8.3), latent MSE
  h1 0.164 (T0 0.08), h20 1.05 (T0 1.00 ± 0.3), divergence c=5 9.0. **Both gate criteria fire** (`collapse_check` written to the
  e10 eval dir with the gate's thresholds, so `gate_decide t1` will reuse it): the unroll objective on the frozen representation
  degrades one-step accuracy and action sensitivity much like T2, without the long-horizon gain → **H2 不成立**. The queue's T1
  gate therefore picks **E2+T3 s0** as the second E2 run on GPU 4 (and the transfer test uses that encoder); H5b has no data, H7 gets some.
- **T2 s2 (e10)**: 140 px / 0.004 / h1 30.5 px — same collapse as s0/s1. T2 over 3 seeds: 144 ± 4 px, 0.007 ± 0.004, divergence
  c=5 8.5 ± 0.9 (H3 confirmed with 3 seeds).
- Chain started: GPU 4 `train_eval e2_dino_ctrl t0_onestep 0` from 02:24 UTC — 3292 it/epoch (3+1-frame windows), 1.26 s/it,
  34.5 GiB → ≈ 70 min/epoch, training ends ≈ 11-13 14:30 UTC, evals + E2 probe fit by ≈ 15:30, then E2+T3 s0 (≈ 11 h → 11-14
  ≈ 03:00) → transfer(E2+T3) → E2+T0 s1. GPU 5 `train_eval e0_dino t2v2_consistency 0` from 02:50 UTC — 7.1 s/it, 3.7 h/epoch
  → ends ≈ 11-14 16:00 UTC; the T2-v2 gate reads its e3 eval (produced after the full run) → E2+T2-v2 or E2+T3 (≈ 40 h → ≈ 11-16
  08:00) → transfer. Everything lands before the 11-17 12:00 UTC cut-off if the node stays at this speed.
- Presentation: `python -m rswm.eval.presentation` → fig1 (error accumulation, now with T1/T2 s2), fig2 (h20 bars), fig4 (E0+T1
  panel; E2+T1 will never exist → the panel stays E0-only, E2+T3 goes to fig3/H7); fig3/fig5 pending on E2 runs.

## 2026-11-13 — Unroll implementation audit after the T1 collapse (user request; presentation prerequisite). Verdict: **no bug**
1. **K = 1 twin training** (`scripts/diag/unroll_k1_vs_t0.py`, GPU 7, Push-T 150 rollouts = one epoch of 456 batches at batch 32,
   same init / batches / dropout seeds): `objective=t1_unroll objective.K=1` against `objective=t0_onestep` (rswm loop) and
   dino_wm's own `VWorldModel.forward` evaluated on the same parameters. Result: the one-step latent loss `z_loss` is
   **bit-identical** on all 456 steps (max |Δ| = 0) for T0 vs K = 1 and for T0 vs upstream, and the predictor parameters of the
   two trained copies are identical after 456 steps (max |Δ| = 0). The total losses differ by ≤ 1.5e-3 (relative; median 9e-5):
   that is the decoder term only (non-deterministic conv kernels in the VQ-VAE path; the predictor is unaffected). Figure D of
   `outputs/figures/presentation/diag_unroll.png`; csv in `outputs/pusht/e0_dino/t1_unroll/0_diag_k1/`.
   Side finding (notes/dino_wm_patches.md #9): the rswm loop's total loss = upstream total + `decoder_loss_pred` (max |Δ| 2.4e-7
   after subtracting it); that term sees detached latents, so it only trains the decoder on predicted latents — no effect on the
   predictor or on any latent-space metric. Left unchanged (all rswm-loop runs used it).
2. **Alignment unit test** `tests/test_objectives.py::test_unroll_step_k_uses_action_t_plus_k_and_target_z_t_plus_k_plus_1`
   (recording predictor): at step k the window = real frames k..H−1 (with their own actions) + fed-back predictions carrying the
   real action of the frame they stand for (a_{t+k}: the action channels of frame H+i are act[:, H+i]); the loss of step k
   compares the predictor output with z[:, k+1 : k+1+H], whose last frame is z_{t+k+1}. Passes (32/32 tests with
   `source scripts/mujoco_env.sh`; test_compat needs mujoco's LD_LIBRARY_PATH, unrelated).
3. **Where the unroll loss goes** (`python -m rswm.eval.diag_unroll`, from the offline wandb histories via the new
   `rswm/eval/wandb_offline.py` reader — the trainer logs epoch means of `train_unroll_loss_step{k}`):
   | epoch 10, training latent MSE | T0 (3 seeds) | T3 | T1 s0 | T2 s0/s1/s2 |
   |---|---|---|---|---|
   | one-step / unroll step 1 | 0.0524–0.0527 | 0.0545 | 0.0955 | 0.116 / 0.121 / 0.121 |
   | unroll steps 2–10 (mean) | — | — | 0.129 | 0.150 / 0.155 / 0.156 |
   | unroll step 10 | — | — | 0.163 | 0.187 / 0.192 / 0.194 |
   The step-1 loss of T1 stays 1.8 × T0's one-step loss at every epoch after the first (T2: 2.2 ×) and the curve along the
   unroll is flat on a log scale (0.096 → 0.163 over 10 steps): the unroll objective trades one-step accuracy for a uniformly
   mediocre fit of all 10 steps. Held-out (eval) latent MSE of T1 at h1/h10 = 0.164 / 0.506 vs training 0.096 / 0.163: the
   train→held-out ratio is ≈ 2–3 × (T0: 0.052 → 0.08, 1.5 ×), so the multi-step fit generalises worse as well.
   Caveat for the plots: one T1/T2 epoch = 1886 batches of 13-frame windows, one T0/T3 epoch = 3292 batches of 4-frame windows
   (same 1000 rollouts): equal data, 57 % of the gradient steps.
Conclusion: the implementation is correct; H2's failure is a property of the objective → hypotheses.md H2 = 不成立（多步 MSE
目标在不确定的长程未来上收敛到均值预测，表现为动作不敏感）. GPU 5 queue untouched.
- gate t1 (2026-11-13 14:13:01 UTC): T1 s0 e10 (gate) suspected_collapse=1 -> E2 run uses objective **T3** (preferred T1, fallback T3); transfer test will use the same E2 run
- collapse check E2+T0 s0 elatest: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.0495 (min 0.3), state_pos h1 = 7.46 px (limit 2.0 x T0 8.27 = 16.5); reasons: action_sens h20 = 0.0495 < 0.3
- collapse check E2+T0 s0 e3: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.21 (min 0.3), state_pos h1 = 5.05 px (limit 2.0 x T0 9.47 = 18.9); reasons: action_sens h20 = 0.21 < 0.3

## 2026-11-14 — E2+T0 s0 done; chain bug fixed; E2 probe must be fitted on unseen trajectories; action-sensitivity caveat
- **Chain bug**: `e2_chain.sh` queue job `train_eval e2_dino_ctrl t0_onestep 0` failed after training + e10 rollout + probe fit:
  `log()` wrote to stdout and `probe_for` is captured with `$(...)`, so the probe path contained the log line → `probe apply`
  FileNotFound. Fix: `log()` → stderr; the report step is now idempotent (skips rows whose eval dir is already in
  presentation_data.md). The script was replaced atomically (`mv`), so the gated job that was already running (E2+T3 s0,
  old inode) finishes its training and then fails the same way at `probe_for`; its evals are re-run by hand on GPU 7 with the
  fixed script and the GPU 4 queue is `retry`-ed (both chain lines are idempotent → quick re-pass).
- **E2 probe fitting set matters** (diag on E2+T0 s0 e10, GPU 7): the probe fitted on the run's training rollouts (index
  0..399, `--first_index 0`) reports val pos err 2.15 px on held-out *frames* of those rollouts but a floor of **18.6 px** on
  the eval trajectories (index 2929..2978, never trained on); the E0 probe applied to the same E2 latents has a floor of
  2.7 px; an E2 probe fitted on trajectories the E2 encoder never saw (`--first_index 1000 --stride 4 --exclude 2929:2979`)
  has a floor of 5.1 px and val err 3.5 px. So Δ carries trajectory-specific (memorised) structure on the training rollouts
  that a probe fitted there latches onto; it is tiny in norm (r = 2.5 %) but enough to move a spatial-softmax read-out.
  The h20 number is robust to the probe (102 / 103 / 106 px with the three probes), h1 is not (18.5 / 8.5 / 7.5 px).
  Decision: E2 probes are fitted on unseen trajectories (chain updated; `probes/pusht_e2_t0_onestep_s0/probe.pt` replaced,
  the old one kept as `probe_fit_on_train_rollouts.pt`); E2+T0 rows / collapse lines above were recomputed with it.
  Conversely the E2 probe applied to E0 latents has a floor of 20.7 px: the two latent spaces are not interchangeable
  for the read-out even at 2.5 % residual.
- **E2+T0 s0 (e10)**: h20 106 px (T0 78 ± 30; seeds 44 / 90 / 101), h1 7.5 px (T0 8.3), latent MSE h1 0.076 (own latent
  space), action sens h20 0.050, divergence c=5 9.0, relative residual 0.025 (monitor: 0.040 at epoch 1 → 0.025 at epoch 10,
  monotone; state_pos h10 on valid 47.6 → 40.4 px). Training 11.8 h (1.26 s/it, 34.5 GiB). Verdict for H5: one seed says
  "trainable representation alone does not reduce error accumulation" (h20 within / above T0's spread) and the residual bound
  holds; E2+T0 s1 is at the end of the GPU 4 queue.
- **Action sensitivity is split- and seed-unstable**: on the train-heldout set (50 long trajectories, h20) the per-trajectory
  medians are T0 s0/s1/s2 0.77 / 0.024 / 0.13, T3 0.042, E2+T0 0.011, T1 0.014, T2 0.001; the fraction of trajectories above
  the 0.3 gate is 0.66 / 0.04 / 0.36 for the three T0 seeds. On the valid split (20 trajectories, h10) E2+T0 s0 = 0.66 and
  E0+T0 s0 = 0.68 (E0+T0 s0 on heldout h10: 0.23). The metric separates the collapsed runs (T2 ≈ 0.001 everywhere) but its
  absolute level depends on the trajectory set; the 0.3 gate on the heldout set flags E2+T0 (0.05) like it flags T0 s1 (0.09)
  and T3 (0.17). Reported as is; the collapse verdict for E2 runs should lean on the h1 position criterion (not flagged).
- E2+T3 s0 monitor (valid, epochs 1–9): action sens h10 0.56 → 0.71, residual 0.046 → 0.033, state_pos h1 9.4 → 8.6 px.
  E0+T2-v2 s0 monitor (epochs 1–6): action sens h10 0.19 → 0.42, state_pos h1 36 → 17.5 px (λ ramps 0 → 0.1 at epoch 3–4);
  not collapsed by the monitor so far, but h1 is still ≈ 2 × T0.
- transfer test (2026-11-14 02:01:08 UTC): frozen encoder of /home/rl12687/wm-long-horizon/outputs/pusht/e2_dino_ctrl/t3_perturb/0_r1000e10 (chosen by gate t1) + fresh T0 predictor, seed 0 -> encoder_tag e2frozen_t3
- collapse check E2+T3 s0 elatest: no collapse flag — action_sens h20 = 0.378 (min 0.3), state_pos h1 = 9.01 px (limit 2.0 x T0 8.27 = 16.5)
- collapse check E2+T3 s0 e3: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.051 (min 0.3), state_pos h1 = 9.33 px (limit 2.0 x T0 9.47 = 18.9); reasons: action_sens h20 = 0.051 < 0.3
- **E2+T3 s0 (e10)** (trained 2026-11-13 14:13 → 11-14 01:58 UTC, 11.8 h; evals re-run on GPU 7 with the fixed chain, probe
  fitted on unseen trajectories, floor 2.8 px): h20 87 px vs E0+T3 s0 45 px (T0 78 ± 30); h1 9.0 px (E0+T3 9.6); action sens
  h20 0.38 (E0+T3 0.17; per-trajectory medians 0.042 for both); divergence c=5 9.0 (c=10 12.9 vs 16.6); residual 0.032;
  latent MSE h1 0.087 / h20 1.47 (own space). No collapse flag at e10 (the only run besides T0 s0/s2 above the 0.3 gate);
  e3 flagged by the action criterion only (0.051). H7, one seed each: the trainable bypass under the noise objective does
  not reduce error accumulation — it is worse at h20 than E0+T3, in line with E2+T0 vs E0+T0. Both E2 runs keep the
  residual small (2.5–3.2 %) and keep h1 at T0's level, i.e. the representation is barely moved and what moves does not help.
- Transfer test (frozen E2+T3 encoder + fresh T0 predictor, `e2frozen_t3`) started 02:01 UTC on GPU 4, 1.2 s/it → ≈ 14:00
  UTC + evals (probe pointer: probes/pusht_e2_t3_perturb_s0/probe.pt). GPU 4 queue after it: re-pass of the two fixed chain
  lines (idempotent, minutes) → E2+T0 s1 (≈ 12 h, ends ≈ 11-15 03:00) → planning → figures.
- collapse check transfer(t3)+T0 s0 elatest: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.0419 (min 0.3), state_pos h1 = 6.65 px (limit 2.0 x T0 8.27 = 16.5); reasons: action_sens h20 = 0.0419 < 0.3
- collapse check transfer(t3)+T0 s0 e3: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.0133 (min 0.3), state_pos h1 = 11.2 px (limit 2.0 x T0 9.47 = 18.9); reasons: action_sens h20 = 0.0133 < 0.3
- collapse check E0+T2-v2 s0 elatest: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.0088 (min 0.3), state_pos h1 = 30.2 px (limit 2.0 x T0 8.27 = 16.5); reasons: action_sens h20 = 0.0088 < 0.3; state_pos h1 = 30.2 > 2.0 x T0 8.27
- collapse check E0+T2-v2 s0 e3: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.00612 (min 0.3), state_pos h1 = 32.1 px (limit 2.0 x T0 9.47 = 18.9); reasons: action_sens h20 = 0.00612 < 0.3; state_pos h1 = 32.1 > 2.0 x T0 9.47
- gate t2v2 (2026-11-14 16:05:32 UTC): E0+T2-v2 s0 e3 (gate) suspected_collapse=1 -> E2 run uses objective **T3** (preferred T2-v2, fallback T3); transfer test will use the same E2 run
- transfer test (2026-11-14 16:05:33 UTC): frozen encoder of /home/rl12687/wm-long-horizon/outputs/pusht/e2_dino_ctrl/t3_perturb/0_r1000e10 (chosen by gate t2v2) + fresh T0 predictor, seed 0 -> encoder_tag e2frozen_t3
- 2026-11-14 17:30 UTC status. **Transfer test (frozen E2+T3 encoder + new T0 predictor, s0)** finished 11:42 UTC (9.7 h):
  e10 h20 86 px / action sens 0.042 / div 9.0 / r 0.032; e3 156 px / 0.013 / 9.0. Same h20 as the co-trained E2+T3 (87 px) and
  inside the E0+T0 seed range (44/90/101) → the E2 representation is neither better nor worse than frozen DINOv2 (H6b, 1 seed,
  not supported); fig5 written. Its own decoder is weak (PSNR 21 dB even on true latents), latent/probe metrics unaffected.
  **E0+T2-v2 s0** finished 16:05 UTC (37.9 h): e10 h20 156 px / 0.009 / 8.9, h1 30.2 px; e3 114 px / 0.006 / 9.0, h1 32.1 px →
  collapses exactly like T2 (H4 不成立). The training monitor (valid split, h10) sat at 0.34–0.48 from epoch 2 on and never
  showed it — fig4's right panel now prints the held-out verdict next to the monitor curve. T2-v2 gate → T3; E2+T3 s0 already
  exists (GPU 4), so the GPU-5 chain skipped both the E2 run and the transfer (identical to the GPU-4 one). H6 has no data.
- Planning jobs (Phase 4) failed on GPU 5 within 6 s each: mujoco_py needs `LD_LIBRARY_PATH` from scripts/mujoco_env.sh, which
  the queue runner does not source. Fixed by prefixing every `upstream.py plan` line in both queues with
  `source scripts/mujoco_env.sh &&` (new job ids; the GPU-4 "wait for GPU 5" line now waits for f5324fa7bc). Also fixed
  `queue.sh start`, which exited 1 silently when the last runner pid file was stale (pipefail inside the runner count).
  GPU 5 runner restarted 17:10 UTC; the first Push-T planning run (T0 s1) is past model loading. GPU 4: E2+T0 s1 at epoch 5
  (1.24 s/it, ≈ 68 min/epoch) → training ends ≈ 23:00 UTC, evals ≈ 23:30, then its five planning jobs, then the final plots
  after GPU 5 finishes.
- 2026-11-14 17:45 UTC, user decision: **E2+T0 and E2+T3 get three seeds each.** Queued via the chain (train + evals + probe fit
  on unseen trajectories + rows): GPU 4 E2+T0 s1 (running) → E2+T3 s1; GPU 5 (after the running Push-T planning job, max_iter=3,
  ≈ 3 h) E2+T0 s2 → E2+T3 s2. ≈ 12 h each → all four evaluated by ≈ 11-15 21:00 UTC, inside the 11-17 12:00 cut-off. The
  planning jobs stay behind them on both GPUs; final E0 plots after GPU 5 finishes (unchanged).
- collapse check E2+T0 s1 elatest: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.0388 (min 0.3), state_pos h1 = 7.48 px (limit 2.0 x T0 8.27 = 16.5); reasons: action_sens h20 = 0.0388 < 0.3
- collapse check E2+T0 s1 e3: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.0282 (min 0.3), state_pos h1 = 8.21 px (limit 2.0 x T0 9.47 = 18.9); reasons: action_sens h20 = 0.0282 < 0.3
- collapse check E2+T3 s1 elatest: no collapse flag — action_sens h20 = 0.391 (min 0.3), state_pos h1 = 7.13 px (limit 2.0 x T0 8.27 = 16.5)
- collapse check E2+T3 s1 e3: no collapse flag — action_sens h20 = 1.05 (min 0.3), state_pos h1 = 7.68 px (limit 2.0 x T0 9.47 = 18.9)
- collapse check E2+T0 s2 elatest: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.0594 (min 0.3), state_pos h1 = 10.3 px (limit 2.0 x T0 8.27 = 16.5); reasons: action_sens h20 = 0.0594 < 0.3
- collapse check E2+T0 s2 e3: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.0173 (min 0.3), state_pos h1 = 10.2 px (limit 2.0 x T0 9.47 = 18.9); reasons: action_sens h20 = 0.0173 < 0.3
- collapse check E2+T3 s2 elatest: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.034 (min 0.3), state_pos h1 = 9.06 px (limit 2.0 x T0 8.27 = 16.5); reasons: action_sens h20 = 0.034 < 0.3
- collapse check E2+T3 s2 e3: **疑似塌缩 / suspected collapse** — action_sens h20 = 0.0417 (min 0.3), state_pos h1 = 6.23 px (limit 2.0 x T0 9.47 = 18.9); reasons: action_sens h20 = 0.0417 < 0.3
- 2026-11-17 15:30 UTC status — **everything queued finished before the 11-17 12:00 cut-off**; both runners exited (GPU 4
  11-16 19:47, GPU 5 11-16 19:45). No run is pending, so nothing is evaluated at epoch 3 as "unfinished".
  **E2 seeds** (chain; probes fitted on unseen trajectories, floors 2.0–5.6 px): E2+T0 s1 110 px / 0.039 / 9.0 / r 0.026,
  s2 103 / 0.059 / 9.0 / 0.027 → **E2+T0 107 ± 3 px, 0.049 ± 0.010, 9.0, 0.026** vs E0+T0 78 ± 30 → H5 成立 (weak: no
  reduction of error accumulation, slightly worse, within T0's seed spread; residual 2.6 %). E2+T3 s1 99 / 0.39 / 9.0 / 0.031,
  s2 110 / 0.034 / 9.0 / 0.031 → **E2+T3 98 ± 12 px, 0.27 ± 0.20, 9.0, 0.031** vs E0+T3 45 (1 seed) → H7 不成立. Collapse rule:
  all E2+T0 seeds and E2+T3 s2 flagged by the action criterion only (h1 always ≤ 10.3 px); E2+T3 s0/s1 unflagged.
  **Planning** (Phase 4, 10 jobs, 3 MPC iterations, 50 goals): Push-T T0 0.54 / 0.54 / 0.48, T2 0.10 / 0.10 / 0.08, T1 0.22,
  T3 0.50; Wall T0 0.78, T2 0.86 (table in eval_tables.md). First attempt of the five GPU-5 jobs failed on the mujoco
  LD_LIBRARY_PATH (11-14, fixed by sourcing scripts/mujoco_env.sh in the queue lines). Final E0 plots written by the queue
  (outputs/figures/pusht_elatest, pusht_e3, wall_elatest, wall_e3, 11-16 19:47). Presentation figures regenerated with all
  E2 seeds (fig3 residual curves ×6, fig4 E2+T3 band of 3 seeds).
- 2026-11-17 16:30 UTC — **action sensitivity vs horizon, E0+T0 vs E2+T0 (user request)**: `rswm/eval/asens_horizon.py` →
  fig6_action_sens_horizon.png; valid-split evals (h20, n14 — the longest the 21 valid rollouts allow; h40 needs ≥ 211 raw
  steps, none has) run for all six T0 runs (`valid_h20_n14_elatest`, GPUs 4/5, ≈ 1 min each). Numbers in eval_tables.md (last
  section). Finding: E0 and E2 coincide on both sets up to h5 and on the whole valid curve (both reach ≈ 1.0 at h20, seeds
  ± 0.1); on the held-out set E2 stays flat at 0.05–0.10 from step 8 on (3 seeds within ± 0.01) while E0 rises above 1 after
  step 10 with a 20× seed spread (0.09 / 0.66 / 1.7), i.e. the E0 held-out mean is driven by trajectories whose rollout
  diverges more than the real pair does. So E2+T0's low h20 value is set-specific, not a monotone long-horizon fade; the
  held-out h20 action sensitivity does not separate E0 from E2. Caveat found on the way: **h1 action sensitivity is 0 by
  construction** (the action producing frame 1 is part of the shared context; rollout.py swaps actions from frame n_ctx on),
  so every h1 column of that metric in the tables is uninformative; h2 is the first informative step.

## 2026-11-17 17:55 UTC — RQ1 step 1: the step 8–10 jump is the data, not the models (branch `rq1-eval`)
`rswm/eval/diag_jump.py` (CPU, reads only curves.npz + latents.pt of T0 s0/s1/s2 and the authors' `train_h40_n50_elatest`) →
`outputs/figures/rq1/diag1_per_trajectory.png`, `diag2_true_motion.png`, `diag3_alignment.png`, `diag_report.txt`.
- **The held-out set is one scene.** `pusht_noise/train` is 185 initial states × 101 noisy replays, contiguous in index
  (scene k = idx 101k … 101k+100; every replay of a scene has the same episode length). The current eval set idx 2929–2978 is
  50 of the 101 replays of scene 29 (all 246 raw steps): identical initial state (agent 351/118, block 253.5/468, angle 3.67),
  between-trajectory latent variance 0.013 at step 1 (per-step latent change 0.3). The 202 trajectories with ≥ 211 raw steps
  are exactly scenes 29 and 160; ≥ 111 raw steps (h20) covers 108 scenes (idx ≥ 1010). **n = 50 was effectively n = 1 scene.**
  Also: scene 9 spans idx 909–1009, so `min_index=1000` is not scene-clean (1000–1009 are replays of a training scene);
  nothing evaluated so far used them, but the new sets start at 1010.
- **The jump = block-motion onset of that scene.** Block displacement is exactly 0 in steps 1–7 of all 50 trajectories and
  > 1 px/step from step 8 in all 50 (agent–block distance 210 px at step 1 → 38 px at step 6, i.e. contact at steps 6–8). The
  true-latent step change ‖z_f − z_{f−1}‖² goes 0.2–0.3 → 0.81/0.78 at steps 9–10 and the copy-last-frame latent MSE 0.45 → 1.02.
  The c = 5 divergence step (τ 0.394) of T0 s0/s1/s2 is 9 in 50/47/49 trajectories (Spearman ρ with onset 1.00/0.86/0.98, 100 %
  within ± 1 step); the authors' model crosses τ at 14–17 (ρ 0.17, 6 % within ± 1), i.e. it survives the onset by ~7 steps. So
  "divergence step 9.0 for every run" says only "the block starts moving at step 8 and an under-trained predictor loses it one
  step later"; it is not a model difference. The mean curve's "jump" is not an outlier effect either (median = mean).
- **h20 > h40 is not a static block.** The block moves in 48 % of the trajectory-steps 21–40 of every trajectory (total
  displacement 160–260 px; no trajectory at rest), and the h40/h20 ratio does not correlate with it (ρ −0.27 / 0.01 / 0.14).
  Instead the *scene* comes back: block-to-goal distance 65 px at steps 21–30 → 23 px at 33–40, and the copy-last baseline is
  itself non-monotone (1.47 at h20 → 1.18 at h40), as is the between-trajectory latent variance. A predictor with mid-level
  error (T0 s0, h40 < h20 in 94 % of trajectories) profits from the scene returning to a pose it has "seen"; s1/s2 (66 % / 36 %)
  and the authors' model (18 %; its error still grows at h40) do not. Any absolute-error curve on this scene inherits this shape,
  hence baseline-relative metrics (step 2).
- Not a bug of the eval code: predicted and true latents are aligned (step t ↔ frame n_ctx + t − 1), and the jump is present
  in the true-latent step change and in the copy-last baseline, which contain no prediction. Step 2 goes ahead.
- Consequence for step 3 (eval set): "≈ 200 trajectories with ≥ 211 steps" would be 2 scenes × 101 replays. New sets:
  **h20 = 108 scenes × 2 replays (idx 101k and 101k + 50) = 216 trajectories**, bootstrap over *scenes*; **h40 = all 202
  (scenes 29 + 160)**, reported with n_scene = 2. Scenes per horizon (idx ≥ 1010): h10 172, h20 108, h25 74, h30 26, h40 2.

## 2026-11-17 18:00 UTC — RQ1 step 2: copy-last-frame baselines, latent_gain, skill_horizon (offline, no rollout re-run)
- `rswm/eval/metrics.py`: `copy_last_latent_err` (latent of the last true context frame as the prediction for every step, same
  distance as `latent_err`), `copy_last_state_err` (true state of the last context frame vs the true state, no probe),
  `baseline_gain` (= baseline − model), `baseline_ratio` (= model / baseline), `skill_horizon` (first step with model ≥ baseline,
  T + 1 = never), `summarize_horizon_steps` (mean / median / frac_never / n). Tests: tests/test_metrics.py 7 → 10, all pass.
  Full suite 34 pass + 1 pre-existing failure (`test_compat.py::test_gym_envs_register_without_mujoco`, mujoco_py builder env
  var; identical on main, unrelated).
- `rswm/eval/baseline_relative.py <eval_dir>…` adds to curves.npz / metrics.json: `copy_last_latent_mse/_cos`, `latent_gain`,
  `latent_ratio`, `skill_horizon_latent`, `copy_last_state_pos/_angle`, `state_pos_gain/_ratio`, `skill_horizon_pos` (the state
  version needs `probe apply` first). Nothing was missing from latents.pt: it stores the true latents and states of the whole
  window (context + rollout), so the last context frame (index n_ctx − 1) is there and no rollout was re-run. Applied to all 17
  Push-T `train_h40_n50_elatest` dirs, the authors' two Push-T evals and the two Wall e6 evals (adds keys only; the frozen means
  in eval_tables.md are untouched).
- Old held-out set (scene 29, n = 50 replays), epoch 10, latent skill horizon (mean / median / never): T0 s0 35.1 / 41 / 74 %,
  s1 13.8 / 13 / 0 %, s2 10.5 / 10 / 0 %; T3 41 / 41 / 100 %; T1 41 / 41 / 100 %; T2 s0/s1/s2 35.6 / 16.3 / 16.1 (never 12 / 0 / 0 %);
  T2-v2 10.0 / 10 / 0 %; E2+T0 17.4 / 17.8 / 17.7 (never 0 %); E2+T3 24.6 / 18.7 / 17.0 (never 6 / 0 / 0 %); transfer 32.0 / 38 / 14 %;
  authors 40.2 / 41 / 96 %. Copy-last latent MSE on this scene: h1 0.341, h5 0.456, h10 1.03, h20 1.47, h40 1.18 (non-monotone,
  step 1). Probe-position skill horizon: authors never 96 %, T0 s0/s1/s2 never 84 / 6 / 16 %, T3 100 %, T1 100 %, T2 0 % (mean
  10.6 / 19.0 / 18.2), E2+T0 never 0 % (mean ≈ 36), E2+T3 88 / 24 / 0 %.
- Caveats seen already: (1) the latent skill horizon rewards mean prediction — T1 (collapsed, h20 position 104 px) "never"
  loses to the baseline in latent MSE because a blurred mean latent is closer in MSE than a copied frame; read it together with
  the probe version and action sensitivity. (2) Copy-last *position* error on Push-T is dominated by the fast-moving agent
  (138 px at h5), so the position skill horizon is generous; (3) on Wall the copy-last position error at h1 (3.9 px) is below the
  probe floor (5.2 px), so `skill_horizon_pos` there is set by probe noise, not by the model (T0 e6 never 22 %, median 1).

## 2026-11-17 19:00 UTC — RQ1 steps 3–4: scene-level eval sets, paired scene-bootstrap statistics, cross-environment (GPUs 4/5, 18:02–18:57 UTC)
- **Counts (step 3 request)**: Push-T train idx ≥ 1000 with ≥ 211 raw steps = 202 trajectories; ≥ 111 raw steps (h20) = 10 918.
  But these are scenes × replays (step 1): 202 = scenes 29 + 160 × 101 replays; 10 918 ≈ 108 scenes. Scene 9 spans idx 909–1009, so the
  clean boundary is idx ≥ 1010 (scenes per horizon from there: h10 172, h20 108, h25 74, h30 26, h40 2).
- **Sets** (`rswm/eval/pusht_scenes.py` → `configs/eval_sets/pusht_scenes_h{20,40}.json`, `rollout.py traj_file=`): h20 = 108 scenes × replays
  {0, 50} = 216 trajectories; h40 = all 202 (2 scenes). Out dirs `scenes_h20_n216_elatest`, `scenes_h40_n202_elatest`; the `*_n50_*` dirs
  are untouched (only new keys appended to their curves.npz/metrics.json by step 2). 18 runs × 2 sets + 5 cross-env jobs through
  `scripts/server/rq1_eval.sh` (rollout → probe apply → baseline_relative) in `outputs/server_logs/queues/rq1_gpu{4,5}.queue`; 2.3 min
  per h20 job, 3.3 min per h40 job, 39/39 OK. E2 probes = the per-run probes already fitted (fitted on idx 1000 + 4k — replays of scenes
  that also appear in the h20 set; a small possible advantage for E2's position numbers, noted, not corrected).
- **Statistics** (`rswm/eval/rq1_report.py`): seeds averaged per trajectory, paired Δ per trajectory, 10 000 bootstrap resamples of
  scenes (h20 set) → 95 % CI; the h40 set (2 scenes) gets a trajectory-level CI that is explicitly *not* scene-level (per-scene means
  printed instead). All numbers in eval_tables.md "RQ1" section; headline Δ at h20 (px, A − B, negative = A better): T0 − authors
  +42.0 [+35.4, +48.5]; T3 − T0 −2.8 [−8.8, +3.1]; T1 − T0 +6.8 [+0.3, +14.2]; T2 − T0 +7.9 [+1.8, +14.3]; T2-v2 − T0 +10.0 [+2.3, +18.2];
  E2+T0 − T0 +4.6 [+0.7, +8.4]; E2+T3 − T3 −1.7 [−7.5, +4.2]; transfer − T0 −1.7 [−6.3, +3.0]. At h10: T1/T2/T2-v2 − T0 = +13 / +16 / +15
  (CIs exclude 0), T3 − T0 +0.8 [−2.9, +4.6], E2+T0 − T0 +2.4 [−0.3, +5.3]. **What changed vs the frozen 11-17 tables:** T3's 45 px
  (vs T0 78 ± 30) was scene 29 — on 108 scenes T3 = T0; T0's seed spread shrinks from 44/90/101 to 78/72/73 px; the held-out action
  sensitivity becomes seed-stable (T0 0.71–0.96); the divergence step is dropped (step 1).
- **Step 4, cross-environment** (authors' checkpoints; Wall valid n192 h9; PointMaze valid n200 h17, new probe
  `outputs/probes/point_maze_e0_rq1` fitted on 400 train-split trajectories, val 0.032 units; Push-T h20 n216 / h40 n202): see
  eval_tables.md. Push-T keeps growing (latent ratio 0.22 → 0.40 → 0.61 at h10/20/40; position 16 → 32 → 53 px; latent skill never
  94 % at h20, 86 % at h40); Wall plateaus (ratio 0.05 → 0.13 at h1 → h9, never 94 %; positions at the 5 px probe floor, which makes
  `skill_h pos` on Wall meaningless: copy-last is 4 px at h1); PointMaze's latent error plateaus (0.045 → 0.107, h5 → h17) but so does
  the copy-last baseline (0.16 → 0.17; a few-pixel ball in a static maze), so the ratio sits at 0.73–0.81 and only 34 % of trajectories
  are "never" — in position the model is clearly better than copying (0.7 vs 1.8 units). Our Wall T0/T2 e6: ratio 0.11 → 0.30 / 0.24 →
  0.33, never 89 / 90 %, 10.5 / 11.1 px at h9 vs authors 11.4.
- Caveats: one checkpoint per environment and different step/time scales (Push-T 5 raw steps per model step over up to 200 raw steps;
  Wall 9 steps of a 50-step episode; PointMaze 17 of 100), so the cross-env comparison is about shapes, not levels; PointMaze's latent
  metric is dominated by static background (ratio, not absolute MSE, is the informative number); the h40 Push-T set is two scenes.

## 2026-11-17 19:15 UTC — RQ1 step 5: outputs + answer draft
Figures in `outputs/figures/rq1/`: diag1_per_trajectory / diag2_true_motion / diag3_alignment (step 1); fig_curves_h20, fig_curves_h40
(latent_gain(t) and probe position error with the copy-last baseline, 95 % CI bands); fig_skill_horizon_h20 / _h40 (ECDFs, never
fractions in the legend); fig_cross_env (authors' Push-T / Wall / PointMaze + our Wall runs: absolute latent MSE, ratio-of-means vs
copy-last in latent and position space, skill-horizon ECDF normalised by horizon); fig_forest (paired Δ, h10/h20/h40). Tables:
eval_tables.md "RQ1（11-17 …）" (frozen tables above it unchanged except an annotation under the divergence note); hypotheses.md H1 row
+ note. All on branch `rq1-eval` (not pushed, not merged).

**RQ1 answer (draft for the report).** On Push-T, rollout error accumulates from the first step and never plateaus within the
horizons the data allow: for the authors' model the latent MSE goes 0.03 → 0.31 → 0.54 → 0.91 at h1/10/20/40 and the read-out position
error 3 → 16 → 32 → 53 px, super-linear while the T block is first pushed and roughly linear afterwards, and the model's margin over the
copy-last-frame baseline shrinks steadily (MSE ratio 0.22 → 0.61) although it still beats that baseline on 86–94 % of trajectories at the
last step. "Where it diverges" has no model-specific answer in absolute terms: the threshold-crossing step we had reported (step 9 for
every run) was the block-motion onset of the single scene that made up the old evaluation set, so we replaced it by the baseline-relative
skill horizon, which separates the models (authors never-lose 94 % of trajectories at h20, T0 71 %, collapsed T1/T2 59–62 % in latent and
58–71 % in position). Under-training multiplies the error (our 1000-rollout × 10-epoch T0 is +42 px [+35, +49] worse than the authors'
model at h20 on 108 held-out scenes) but does not change its shape. Across representations the picture is flat: the trainable E2
bypass changes the E0+T0 error by +4.6 px [+0.7, +8.4] at h20 and its own-space latent ratio by +0.01 [−0.02, +0.04], and the
frozen-E2-encoder transfer run is −1.7 px [−6.3, +3.0] from T0. Across environments the growth shape follows the presence of object
contact: Push-T (agent pushes a block) keeps accumulating, whereas Wall (agent alone, static walls) and PointMaze (ball in a static
maze) plateau within their horizons at ratios of 0.13 and 0.75 to copy-last — with the caveat that PointMaze's latent is dominated by
static background, that each environment is one checkpoint at its own time scale, and that our Push-T h40 set contains only two scenes.
Finally, the evaluation-set structure matters more than the model differences we were chasing: `pusht_noise` is 185 scenes × 101
noisy replays, so 50 "trajectories" from consecutive indices were one scene, and every scene-specific feature (block-motion onset at
step 8, the h20 > h40 dip, the 20× seed spread of action sensitivity) had been read as a model property.

## 2026-11-17 20:20 UTC — main experiment E0-T0 vs E2-T0, step 1: data structure verified (branch `main-e0-vs-e2`, from `rq1-eval`)
- `pusht_noise/train`: 18 685 trajectories = **185 scenes × 101 replays**, scene k = idx 101k … 101k + 100 (checked for every
  index), episode length constant within a scene. The old training subset idx 0–999 covers **scenes 0–9 only** (scene 9 with 91 of
  its 101 replays), i.e. every Push-T run so far learnt from 10 initial configurations.
- `valid` (21 trajectories, raw lengths 76–167, all 21 initial states distinct) vs the 185 train scenes, initial-state distance per
  valid trajectory to its nearest train scene: block centre 2.0–94 px, agent 3–84 px, angle 0.17–3.04 rad; combined block + agent
  distance min 54 px (train scene-to-nearest-train-scene: min 24 px, median 85 px). No valid trajectory is a replay of a train
  scene (the closest pair, val 9 / scene 102, has the block 2.6 px apart but the agent 54 px and the angle 0.39 rad apart). Valid is
  therefore a clean, scene-disjoint evaluation split; it is also what the authors' checkpoint never trained on.
- Sliding windows on valid (context 3 frames, frameskip 5, start every 10 raw steps): windows reaching step t and scenes n_scenes(t):
  t = 1–13: 21 scenes (229 → 103 windows); t = 14–15: 19; t = 16: 18; t = 17: 16; t = 18: 15; t = 19–20: 14 (47 / 42 windows);
  t = 21: 10; t = 22–24: 9 / 8 / 7; t = 25–27: 5; t = 28: 4; t = 29–30: 3. So h20 is the last horizon with ≥ 10 scenes; everything
  beyond step 20 is shown dashed / flagged.

## 2026-11-17 21:10 UTC — main experiment, steps 2–3 implemented; step 4 (smoke) blocked by GPU availability
- **Step 2, training engineering** (`rswm/train.py`, patches.md #10; `configs/experiment/pusht_full33k.yaml`): `training.max_steps`
  (stop inside the epoch, `checkpoints/model_step{N}.pth` + `model_latest.pth` at `save_at_steps` = 10 973 / 21 947 / 32 920, each
  followed by the valid monitor → `monitor_step{N}.json` with action sensitivity, probe position error, latent variance, E2 residual);
  with a step budget E0+T0 runs the rswm loop too (same loop / loss as E2). `training.data_seed=1234` re-permutes the 1 981 721
  training slices from a canonical order with a dedicated generator (upstream used numpy's global RNG at dataset construction;
  DataLoader shuffle=False → the batch sequence is this permutation, uniform over all slices, 32 920 × 32 = 1.05 M of them = 53 %).
  `training.dump_batch_hashes=50` writes `batch_hashes.json` (sha1 of each batch's slice triples and state tensor + initial-weight
  hashes of predictor / decoder / action & proprio encoders). E2's `W_zero` is built under `torch.random.fork_rng` so the predictor /
  decoder initial weights are identical to E0's. Run dirs: `<enc>/t0_onestep/0_full33k` (smoke `0_full33k_smoke`); nothing existing
  is overwritten. Verification (batch-hash identity, init-hash identity, throughput, GPU util ≥ 95 %, host memory) = step 4.
- **Step 3, evaluation** (`rswm/eval/rollout_sliding.py`, `e0e2_report.py`, `motion_analysis.py`, `scripts/server/e0e2_chain.sh`):
  sliding starts every 10 raw steps on valid (229 windows, 21 scenes; windows keep their own horizon ≤ 20, NaN beyond), action
  sensitivity with the future actions of a window of another trajectory (never the same scene), latents.pt compatible with `probe
  apply` and `baseline_relative`. Report: scene means → scene bootstrap (10 000) CIs, Δ = E2 − E0 paired by scene, latent ratio to
  copy-last, skill-horizon survival S(t) (horizon-agnostic), n_scenes(t) panel, steps with < 10 scenes dashed / †. Probes: E0 one probe
  on the frozen encoder, E2 one probe per checkpoint on its own encoder, both fitted on 400 train-split trajectories (every 47th →
  all 185 scenes; valid is scene-disjoint). Motion analysis for the authors' checkpoint: onset-aligned curves and contact vs
  non-contact growth rates. All three ran end-to-end on CPU (authors' checkpoint, 2 valid trajectories, h6).
- **Step 4 blocked**: both 300-step smokes failed at 20:35 UTC with CUDA OOM — GPUs 4, 5 and 7 are now occupied by another user's
  jobs (44 GB, 97 % util each); only GPU 6 is free. Not re-launched on GPU 6 without the user's decision (the task names GPUs 4
  and 5). Queue files for the smoke (`main_gpu6.queue`, two sequential 300-step runs) and for the formal runs
  (`main_e0_gpu4.queue`, `main_e2_gpu5.queue`: training with the checkpoint evals started on the same GPU as each checkpoint
  appears, then the final eval, the authors' valid eval and the report) are written but not started.

## 2026-11-17 21:40 UTC — main experiment, step 4: smoke tests passed (GPU 6; GPUs 4/5/7 taken by another user, user allowed any non-faulty GPU)
- Two bugs found and fixed on the way (both in `rswm/train.py`): mid-epoch `torch.save` of the whole checkpoint failed with
  `cannot pickle 'weakref.ReferenceType'` — accelerate's `AcceleratedOptimizer` carries a `GradientState` that references the live
  DataLoader iterator while an epoch is running (upstream only saves after the epoch, when that reference is gone). Fix: the step
  checkpoints and (for step-budget runs) the epoch-end `save_ckpt` store the unwrapped optimizers (resume re-creates them anyway;
  eval reads only the modules). Partial files of the failed saves were renamed `*.bak` inside the smoke dirs.
- **Smoke (300 steps each, `*_full33k_smoke`, GPU 6, 21:18–21:35 UTC)**: E0 1.20 s/it steady state (1.27 incl. checkpoint +
  monitor pauses), peak allocated 26.4 GiB (nvidia-smi 32.4 GB); E2 1.28 s/it (1.36 incl.), 28.6 GiB (34.5 GB). GPU utilisation 100 %
  in steady state, mean 87 / 90 % over the whole 300-step run including the three checkpoint + monitor pauses and the final val
  (10-s samples); dataloader (16 workers, mp4 decoding) is not the bottleneck. Host memory: machine-wide 567–608 GiB used (shared
  with other users' jobs), ≥ 399 GiB available throughout. **ETA for 32 920 steps: E0 ≈ 11.0 h, E2 ≈ 11.7 h** (+ three monitor
  pauses and the concurrent checkpoint evals, ≈ +0.3 h).
- **Batch-sequence identity**: `batch_hashes.json` — slice-order sha1 identical (5448f5df757f7fba), 50/50 batches with identical slice
  hashes and identical state-tensor hashes; initial-weight hashes of predictor, decoder, action encoder and proprio encoder identical
  between E0 and E2 (only the encoder differs). Sampler: one fixed permutation of all 1 981 721 slices, sequential batches
  (uniform without replacement; 53 % of the slices are seen in 32 920 steps).
- **Pipeline on the smoke checkpoints (step 300)**: rollout_sliding (229 windows, 46 s) → probe (E2: fitted on its own step-300
  encoder, 398 train trajectories across all scenes, val 3.8 px; E0: `pusht_e0_full`, 3.8 px) → baseline_relative → e0e2_report
  (`outputs/figures/e0_vs_e2/smoke/`), all OK. Numbers are meaningless at 300 steps (h1 latent MSE 1.7 vs copy-last 0.34) but the
  chain, the NaN-padded windows, the scene bootstrap, the Δ tables and the dashed < 10-scene steps all behave.
- Authors' checkpoint on the same valid pipeline (`valid_slide10_h20_latest`): latent MSE 0.061 / 0.151 / 0.271 / 0.407 / 0.458 at
  h1/5/10/15/20 (ratio to copy-last 0.22 / 0.18 / 0.25 / 0.34 / 0.36), position 4.1 / 8.1 / 14.3 / 22.0 / 24.9 px (copy-last 26 → 137),
  action sensitivity 0.67 / 1.03 / 1.22 / 1.48 at h5/10/15/20. RQ1 follow-ups (`motion_analysis.py`, 101 of 229 windows contain a
  block-motion onset, 21 scenes): latent MSE doubles within two steps of the onset (0.068 → 0.103 → 0.128 → 0.182 at −1/0/+1/+2),
  per-step growth during contact 0.037 [0.029, 0.045] vs 0.016 [0.012, 0.021] without contact (Δ +0.020 [+0.011, +0.030]);
  position growth 0.94 [0.50, 1.39] vs 0.49 [0.27, 0.69] px/step (Δ +0.45 [−0.05, +0.96]).
- Waiting for the user's go before step 5. GPU status at 21:40 UTC: 4 / 5 / 7 occupied by another user (44 GB, 97 %), 0 / 1 / 3 / 6
  free (2 faulty, never used).

## 2026-11-17 22:10 UTC — main experiment, step 0 + A: scheduler and resume (user go-ahead for step 5 at 21:45 UTC; auto-scheduling)
- **Scheduler** `scripts/server/sched.py` (+ `sched.sh start|stop|status|add`, detached daemon, state in `outputs/server_logs/sched/`):
  candidates = all GPUs but 2 (all eight are RTX A6000, checked at start; resumes are restricted to the model of the first
  attempt); free = < 1 GiB used and no foreign process at two consecutive 1-min polls; at most 2 GPUs occupied by our jobs; training
  jobs first; eval / probe jobs share the GPU of their training run (`affinity`) when ≤ 47 GiB would be used, otherwise they wait
  for a slot; "WAIT" lines at most every 5 min; failed jobs with `resume: true` are re-queued up to 3 attempts (training resumes
  from `model_latest.pth` on any free A6000); every assignment / completion is logged with time, job, GPU and pid (`sched.log`).
  First use: resume_A → GPU 1 (after the two confirming polls), probe_curve_e0 → GPU 3, resume_B → GPU 6 (A's slot).
- **Resume** (`rswm/train.py`): the step checkpoint carries `global_step`; on resume the training slices are re-permuted with the
  same `data_seed` and the first `global_step × batch` slices are skipped; the saved optimizers' state is copied into the
  re-created optimizers; the action / proprio encoders — which upstream `init_models` re-instantiates after loading, silently
  dropping their weights — get their saved weights copied back; `action_encoder_optimizer` (never saved upstream) is now saved
  too; checkpoints are written atomically (tmp + rename). **Test**: A = 200 steps in one go; B = A's step-100 checkpoint copied to a
  new run dir, resumed to step 200: the 100 resumed batches have identical slice hashes and identical state-tensor hashes to A's
  batches 100–199 (100/100; same permutation sha1 5448f5df757f7fba; same first slices [13229, 67, 87] …).

## 2026-11-17 22:10 UTC — main experiment, step B (E0 probe learning curve) and step C (training launched)
- **Probe sets** (`configs/eval_sets/probe_sets.json`, seed 0): held-out scenes {2, 7, 12, 30, 45, 52, 85, 89, 99, 103, 106, 108,
  114, 115, 132, 141, 142, 161, 172, 174} (20 scenes, evaluated on 5 random replays each = 100 trajectories, 2 340 frames, never
  used for any fit); fitting levels from the other 165 scenes: 100 / 200 / 400 (one replay per scene, scenes evenly spread),
  800 / 1600 (4–5 and 9–10 replays per scene); all frames of every trajectory (frameskip grid); probe.py defaults (60 epochs,
  batch 256, lr 1e-3, hidden 128, patch 128; 10 % internal trajectory hold-out).
- **E0 curve** (`outputs/probes/curve_e0/curve.json`, GPU 3, 13 min): held-out position error 6.79 / 5.26 / 4.88 / 3.79 / 2.98 px at
  100 / 200 / 400 / 800 / 1600 (medians 6.25 / 4.75 / 4.46 / 3.43 / 2.69); valid floor 6.87 / 5.38 / 5.08 / 3.84 / 2.94 px. **No plateau
  by 1600** (800 → 1600 still gains 0.81 px > 0.3), so n* = 1600 = the largest level (`probe_setting.json`: n_star 1600, fit_ids =
  the 1600-trajectory set, check_ids = the 100 held-out trajectories). Note for the report: the E0 floor is still data-limited at
  1600 (2.9 px); step D may raise n* only if the E2 curve demands it, and both encoders then use the same level.
- **Training launched by the scheduler at 22:05:59 UTC**: train_e0 → GPU 1 (pid 1769301), train_e2 (ρ = 0.1) → GPU 6 (pid 1769302);
  run dirs `outputs/pusht/e0_dino/t0_onestep/0_full33k`, `outputs/pusht/e2_dino_ctrl/t0_onestep/0_full33k`. Expected end (smoke
  throughput 1.20 / 1.28 s/it + monitors + concurrent checkpoint evals): E0 ≈ 2026-11-18 09:15 UTC, E2 ≈ 09:55 UTC. Queued behind
  them (scheduler): E2 probe curve at step 10 973 → probe_decide → evals of every checkpoint on the training run's GPU → authors'
  re-probe with n* → reports after each checkpoint pair and at the end.

## 2026-11-18 02:00 UTC — main experiment: 1/3 checkpoints (step 10 973) reached; E2 collapse check
- E0 saved step 10 973 at ≈ 01:43 UTC, E2 at ≈ 01:57 UTC (E0 1.19 s/it, E2 1.26 s/it steady; ETAs unchanged, E0 ≈ 09:10, E2 ≈ 10:10 UTC).
- Checkpoint monitor (valid, 20 trajectories, h10, E0 probe `pusht_e0`): E0 action sens h5/h10 0.49 / 0.75, position h1 / h10
  6.9 / 39.0 px (probe floor 4.6); E2 action sens 0.54 / 0.86, position 7.3 / 27.0 px (floor 6.8 with the E0 probe on E2 latents).
  **E2 at 1/3: relative residual ‖Δ‖/‖z_dino‖ = 0.0757** (ρ = 0.1; the ρ = 1 runs sat at 0.026–0.032), between-frame latent variance
  0.434 vs E0's 0.406 (constant for the frozen encoder) — no collapse (variance far from 0, h1 position error 7.3 px < 2 × E0's 6.9).
- Scheduler: `probe_curve_e2_s10973` started 01:58 UTC on GPU 6 next to the E2 training (affinity rule); probe_decide and the
  step-10 973 evals of both runs follow automatically.
- **Step D, E2 probe curve on the step-10 973 encoder** (`outputs/probes/curve_e2_step10973/curve.json`, 18 min on GPU 6 next to the
  training): held-out 6.26 / 4.92 / 4.21 / 3.22 / 2.76 px at 100 / 200 / 400 / 800 / 1600 (E0: 6.79 / 5.26 / 4.88 / 3.79 / 2.98), valid
  6.37 / 4.92 / 4.50 / 3.39 / 2.78 (E0 6.87 … 2.94). Same shape as E0, 0.2–0.6 px lower at every level, likewise no plateau by 1600
  (800 → 1600 gains 0.46 px) → n* stays 1600 for both encoders (probe_decide). E0 − E2 floor difference at n* ≈ 0.2 px on the
  held-out scenes and on valid (< 1 px, so h1–h5 position comparisons are not floor-limited).

- probe_decide (2026-11-18 02:17:02 UTC): n*_E0 = 1600, n*_E2 (step-10973 encoder) = 1600 -> n* = 1600 (unchanged); n=100: E0 held-out 6.79 px / valid 6.87; E2 held-out 6.26 / valid 6.37 | n=200: E0 held-out 5.26 px / valid 5.38; E2 held-out 4.92 / valid 4.92 | n=400: E0 held-out 4.88 px / valid 5.08; E2 held-out 4.21 / valid 4.50 | n=800: E0 held-out 3.79 px / valid 3.84; E2 held-out 3.22 / valid 3.39 | n=1600: E0 held-out 2.98 px / valid 2.94; E2 held-out 2.76 / valid 2.78

## 2026-11-18 02:35 UTC — main experiment: step-10 973 (1/3) evaluation, valid split, scene-level (single seed)
Probes with n* = 1600 (all frames, probe.py defaults): E0 `probes/pusht_e0_n1600` (internal val 3.56 px, 100 held-out trajectories
3.10 px, valid floor 3.02 px); E2 `probes/e2_dino_ctrl_0_full33k_step10973_n1600` (3.32 / 2.68 / valid floor 2.58 px). Floor
difference 0.44 px (< 1 px → h1–h5 comparisons not floor-limited). Authors' checkpoint re-probed with the same E0 probe.
`outputs/figures/e0_vs_e2/step10973/` (e0e2_tables.md, fig_curves / fig_delta / fig_skill). 229 windows, 21 scenes (14 at h20).

| step (n_scenes) | E0 pos px [CI] | E2 pos px [CI] | authors | Δ E2 − E0 px [CI] | latent ratio E0 / E2 | Δ ratio [CI] | action sens E0 / E2 / authors |
|---|---|---|---|---|---|---|---|
| 1 (21) | 5.1 [4.7, 5.5] | 4.4 [4.0, 4.8] | 4.1 | −0.6 [−1.0, −0.3] | 0.33 / 0.32 | −0.01 [−0.02, −0.00] | 0 / 0 / 0 |
| 5 (21) | 14.3 [12.6, 16.2] | 11.7 [10.4, 13.1] | 8.1 | −2.6 [−3.8, −1.4] | 0.29 / 0.24 | −0.05 [−0.08, −0.02] | 0.55 / 0.60 / 0.68 |
| 10 (21) | 29.1 [24.5, 33.9] | 20.6 [16.7, 25.4] | 14.9 | −8.5 [−12.2, −5.2] | 0.42 / 0.31 | −0.11 [−0.15, −0.08] | 0.82 / 0.88 / 1.03 |
| 15 (19) | 49.2 [41.3, 58.0] | 31.7 [23.4, 42.4] | 26.4 | −17.5 [−25.7, −10.0] | 0.61 / 0.46 | −0.14 [−0.20, −0.09] | 1.06 / 1.20 / 1.35 |
| 20 (14) | 61.9 [50.9, 73.2] | 40.5 [27.2, 56.4] | 28.8 | −21.4 [−37.1, −6.9] | 0.63 / 0.45 | −0.18 [−0.29, −0.07] | 1.33 / 1.34 / 1.46 |

Reading (interim, 1/3 of the budget, one seed): on scene-disjoint valid data with full-data training, E2-T0 (ρ = 0.1, residual
0.073) accumulates less error than E0-T0 at every step — the paired per-scene Δ excludes 0 from h1 on, growing to −8.5 px at h10
and −21 px at h20 — and sits roughly half-way between E0 and the authors' fully trained model; its latent-space margin over
copy-last is also larger (ratio 0.31 vs 0.42 at h10), and action sensitivity is slightly higher (+0.06 at h10, CI excludes 0), i.e.
no sign of the action-ignoring collapse. Survival vs copy-last: E2 1.00 / 0.96 (pos / latent) at h10 vs E0 0.99 / 0.95. This
reverses the earlier 10-scene-subset result (E2+T0 − T0 = +4.6 px on 108 scenes); to be confirmed at 2/3 and at the full budget.

## 2026-11-18 06:10 UTC — main experiment: step-21 947 (2/3) evaluation (valid, scene-level, single seed; probes n* = 1600)
E2 at 2/3: relative residual 0.060 (0.076 at 1/3; monitor 0.063), latent variance 0.425 (E0 0.406), h1 position 5.6 px (monitor, E0
probe) — no collapse. Probe floors on valid: E0 3.02 px, E2 (step-21 947 probe) 2.50 px (Δ 0.52 < 1 px).
`outputs/figures/e0_vs_e2/step21947/`.

| step (n_scenes) | E0 pos px [CI] | E2 pos px [CI] | Δ E2 − E0 px [CI] | latent ratio E0 / E2 | Δ ratio [CI] | action sens E0 / E2 |
|---|---|---|---|---|---|---|
| 1 (21) | 4.4 [4.1, 4.8] | 4.0 [3.7, 4.4] | −0.4 [−0.6, −0.1] | 0.30 / 0.30 | −0.01 [−0.01, +0.00] | 0 / 0 |
| 5 (21) | 13.5 [11.7, 15.4] | 9.7 [8.3, 11.5] | −3.8 [−5.3, −2.3] | 0.28 / 0.22 | −0.06 [−0.09, −0.04] | 0.62 / 0.64 |
| 10 (21) | 24.7 [20.8, 29.0] | 20.2 [16.4, 24.4] | −4.5 [−8.4, −0.8] | 0.39 / 0.30 | −0.09 [−0.14, −0.04] | 0.89 / 0.97 |
| 15 (19) | 41.8 [34.3, 49.8] | 32.7 [25.0, 41.7] | −9.1 [−16.8, −1.3] | 0.55 / 0.41 | −0.15 [−0.25, −0.05] | 1.10 / 1.17 |
| 20 (14) | 53.5 [40.4, 71.1] | 47.3 [33.4, 63.3] | −6.2 [−21.2, +8.9] | 0.59 / 0.47 | −0.12 [−0.31, +0.06] | 1.53 / 1.49 |

Reading: E2 still ahead at every step, but the gap narrowed from 1/3 to 2/3 (h10: −8.5 → −4.5 px; h20: −21 → −6 px, now with 0 in
the CI) because E0 improved more over this interval (h10 29.1 → 24.7 px) than E2 (20.6 → 20.2 px). The latent-ratio advantage
(−0.09 at h10, CI excludes 0) and the slightly higher action sensitivity (+0.08 at h10) persist. Final checkpoint decides.

## 2026-11-18 10:00 UTC — main experiment finished: E0-T0 vs E2-T0 at the full budget (valid, scene-level, single seed)
- Training: E0 32 920 steps in 10.91 h (GPU 1, 1.18 s/it, train loss 0.150, val 0.078), E2 11.64 h (GPU 6, 1.26 s/it, 0.164 / 0.080);
  no failure, no resume needed; scheduler log `outputs/server_logs/sched/sched.log` (52 lines: every assignment / completion).
  All evals ran on the training run's GPU as each checkpoint appeared (12–14 min each incl. the n* probe fit); final report + motion
  analysis at 09:54 UTC. Scheduler stopped afterwards; GPUs 1 and 6 released.
- **Result** (full table in eval_tables.md, last section): final checkpoint, Δ(E2 − E0) position error −0.4 px [−0.6, −0.2] at h1,
  +2.6 [+1.8, +3.3] at h5, **+7.5 [+4.6, +10.7] at h10**, +14.0 [+6.3, +24.0] at h15, +14.8 [+6.8, +23.1] at h20 (14 scenes); latent /
  copy-last ratio +0.08 [+0.03, +0.12] at h10; action sensitivity −0.06 [−0.11, −0.01] at h10. E0 final: 4.0 / 9.3 / 18.8 / 41.9 px at
  h1/5/10/20 (authors 3.3 / 7.6 / 14.6 / 28.0); E2 3.6 / 11.9 / 26.3 / 56.7. Floors 3.02 (E0) / 2.50 (E2) px.
- **Trajectory over training** (h10 / h20, px): E0 29.1 / 61.9 → 24.7 / 53.5 → 18.8 / 41.9; E2 20.6 / 40.5 → 20.2 / 47.3 → 26.3 / 56.7.
  E2 led at 1/3 and 2/3 and regressed in the last third while E0 kept improving. E2 residual 0.076 → 0.060 → 0.056, latent variance
  0.434 → 0.425 → 0.419: the representation was still moving (slowly) through the end, so the predictor's regression targets were
  not stationary — the natural suspect for the late regression, but with one seed this cannot be separated from run-to-run noise.
  No collapse by any criterion. Contact analysis: contact roughly doubles the per-step error growth for all three models; E2's
  contact-phase growth (2.8 px/step) is the largest.
- Caveats for the report: single seed; valid has 21 scenes (14 at h20) so h20 CIs are wide; probes not plateaued at 1600 (floors
  2.5–3.0 px, difference < 1 px); 0.54 epoch of training (E0 still 4–14 px behind the authors' model).

**Answer draft (main experiment, for the report).** Trained on the full Push-T split with identical batches and initialisation,
a trainable ControlNet-style bypass on DINOv2 (E2-T0, ρ = 0.1, 5.6 % residual) does not reduce rollout error accumulation relative
to the frozen encoder (E0-T0): on 21 unseen scenes its probe position error is 7.5 px [4.6, 10.7] higher at 10 steps and 15 px
[7, 23] higher at 20 steps, its latent error relative to the copy-last baseline is higher (0.37 vs 0.29 at h10), and it loses to the
baseline on more windows beyond step 12; only the one-step error is marginally lower (3.6 vs 4.0 px, floors 2.5 vs 3.0). The
comparison is not a collapse story — action sensitivity and latent variance stay at E0's level — but a convergence one: E2 was
ahead at one and two thirds of the budget and fell behind in the last third while E0 kept improving, consistent with the predictor
chasing a representation that is still drifting. With one seed we cannot rule out run-to-run variability; a second seed and a ρ
sweep are the next step. The earlier 10-scene-subset result (E2 slightly worse, +4.6 px on 108 scenes) is therefore confirmed in
direction at the full budget, and the earlier reading of E2's low action sensitivity as a collapse is not supported on
scene-disjoint data.

## 2026-11-18 15:40 UTC — main experiment: post-hoc completion check of the two training runs (user request before the old-vs-new comparison)
Why: the scheduler recorded `rc=None` for `train_e0` and `train_e2`. The scheduler was restarted twice while they ran — 22:06:00 UTC
(to apply commit 80f8da9 "unbuffered job output", one second after the two trainings were launched) and 02:16:58 UTC (commit b557201
"cpu-only jobs run without a GPU slot", so probe_decide would not wait for a GPU). On restart the scheduler re-attaches a running job
by pid (`REATTACH job=train_e0 pid=1769301 gpu=1`, `train_e2 pid=1769302 gpu=6`, logged at both restarts) and from then on only
watches `/proc/<pid>`; the exit code of a re-attached process is unavailable, so `finish()` records `rc=None` and decides success by
`success_file` (the step-32 920 checkpoint). The training processes themselves were never stopped or restarted. Checks:
1. **Checkpoints**: `model_step{10973,21947,32920}.pth` exist for both runs (378 MB E0, 532 MB E2), load with the upstream modules,
   `global_step` = 10 973 / 21 947 / 32 920, `model_latest.pth` global_step 32 920; every parameter of predictor (20.12 M), decoder
   (10.14 M), E2 encoder (27.53 M), action / proprio encoders is finite; optimizer objects present (predictor AdamW, decoder Adam,
   E2 encoder Adam, action-encoder AdamW).
2. **Logs**: no traceback / OOM / CUDA error / NaN / Inf in either `train.log` (0 matches); last 30 logged losses E0 0.067–0.101,
   E2 0.070–0.113 (step 32 000 → 32 900: E0 0.082 0.071 0.082 0.068 0.072 0.072 0.091 0.096 0.101 0.074; E2 0.088 0.075 0.088 0.070
   0.076 0.075 0.097 0.100 0.106 0.077 — same batch sequence, same fluctuation); throughput steady (1.182 / 1.262 s/it); logs end
   with the epoch summary (E0 train 0.1498 / val 0.0775; E2 0.1638 / 0.0796) and "Saved checkpoint at step 32920 … model_1.pth".
3. **Timestamps (UTC)**: E0 step-32 920 checkpoint (= success_file) 09:00:46 → validation pass → model_latest 09:02:32, model_1 /
   last log line 09:02:33 → scheduler DONE 09:03:12 (pid gone). E2: 09:44:46 → 09:46:29 / 09:46:31 → DONE 09:47:25. The success
   file is written before the upstream epoch-end validation by design; the scheduler marked DONE only after the process exited.
4. **No resume**: one pid per job for the whole run (state.json history: one attempt, pid 1769301 / 1769302, started 22:05:59,
   finished 09:03:12 / 09:47:25); one `train_e*.1.log`; `train.log` has one "Model saved dir" header, one "re-permuted" line, no
   skip / resume line; one wandb offline run each; `batch_hashes_from0.json` of both runs: same permutation sha1 5448f5df757f7fba,
   identical slice and state hashes for the 50 dumped batches (init hashes differ only because E2 has an encoder).
Verdict: both runs completed normally; rc=None is a scheduler bookkeeping artefact of the restarts, not a training event.

## 2026-11-18 15:35 UTC — old-setting E0-T0 (scenes 0–9, seeds 0/1/2) evaluated on valid with the main-experiment pipeline
Scheduler jobs eval_old_s{0,1,2} (`e0e2_chain.sh eval <run> e0 latest`, GPUs 1 / 5, ≈ 1.5 min each, no probe fit needed — the
E0 probe `pusht_e0_n1600` is shared); new dirs `…/{0,1,2}_r1000e10/eval/valid_slide10_h20_latest` (nothing overwritten). Table in
eval_tables.md (last section) and `outputs/figures/e0_vs_e2/old_vs_new_tables.md` (`rswm.eval.old_vs_new_report`). Position error
h1 / h5 / h10 / h20: old 6.3–6.4 / 17.0–19.0 / 29.3–32.7 / 51–57 px (3 seeds), full-data 4.0 / 9.3 / 18.8 / 41.9, authors 3.3 / 7.6 / 14.6 /
28.0; paired Δ(new − mean of old seeds) −2.3 [−2.9, −1.8] / −8.7 [−10.1, −7.2] / −12.3 [−13.9, −10.8] / −12.3 [−18.1, −6.3]. Scheduler
stopped afterwards; GPUs 1 and 5 released. Single seed for the new model.

## 2026-11-18 16:00 UTC — budget correction: continue E0-T0 / E2-T0 from step 32 920 to one full epoch (61 929 steps); pre-flight checks
User decision: 32 920 steps = 0.53 epoch; both runs are resumed from `checkpoints/model_latest.pth` (= model_step32920, weights
verified identical module by module) to 61 929 steps = 1 981 721 slices / 32, with checkpoints every 3 300 steps (36 220, 39 520,
42 820, 46 120, 49 420, 52 720, 56 020, 59 320) and 61 929. Checks before launching:
- **Learning rates are constant.** Upstream `init_optimizers` builds plain Adam / AdamW with fixed lr (predictor 5e-4, decoder 3e-4,
  action/proprio encoders 5e-4, E2 encoder bypass 1e-4); no `lr_scheduler`, warm-up or decay anywhere in `third_party/dino_wm` or
  `rswm` (grep); the `param_groups` lr stored in every step checkpoint (10 973 / 21 947 / 32 920) equals the configured value.
  Nothing is tied to `max_steps`, so raising it changes only where the loop stops.
- **Resume point.** `_reseed_slices` re-permutes the canonical slice order with data_seed 1234 and skips global_step × 32 =
  1 053 440 slices; the remaining 928 281 slices give 29 009 batches (the last one 25 slices, kept: plain DataLoader and the
  accelerate-prepared one both have length 61 929 per full epoch, `drop_last=False`; identical for E0 and E2), so the epoch ends at
  exactly step 61 929 = `max_steps`. Expected slice hashes of batches 32 920–32 969 were computed offline from the permutation
  (`expected_from32920.json`; the method reproduces all 50 stored hashes of batches 0–49 of both runs) and are checked against
  `batch_hashes_from32920.json` of both runs once they are written (see the next entry). Optimizer objects in the step-32 920
  checkpoints hold Adam moments for every trained parameter with step = 32 920 (E2 encoder: 46 bypass tensors), and
  `action_encoder_optimizer` is included.
- **Clean resume test with the current code** (jobs rt_a2 / rt_a3 / rt_b2, GPUs 0 / 4 / 5, 15:49–15:59 UTC; E0-T0, same init as the
  real run, batch hashes of a2 = a3 = the real run for steps 0–49): two straight 200-step runs (a2, a3) are bitwise identical in the
  predictor, action / proprio encoders and their Adam states (the VQ-VAE decoder differs by 5.8e-2 max-abs between them — its
  kernels are non-deterministic, and its loss is computed on `z_pred.detach()`, so it never touches the predictor). b2 = a2's
  step-100 checkpoint resumed for 100 steps: log shows all three optimizers and both small modules restored; batches 100–199 have
  identical slice and state hashes to a2's; Adam step counts 200; exp_avg_sq max-abs difference to a2 1.6e-7 (predictor), i.e. the
  optimizer state is carried over. Predictor weights differ from a2 by 7.6e-3 max-abs after the 100 resumed steps (loss at step
  200: 1.8747 vs 1.8753). Cause: the predictor uses dropout 0.1 and the torch RNG state is not part of the checkpoint, so the
  resumed run draws different dropout masks — equivalent to a different dropout seed from the resume point on, the same for E0
  and E2. Data order and optimizer state are exact. (The earlier 11-17 resume test ran before `action_encoder_optimizer` was saved.)
- Scripts added: `rswm/eval/val_loss.py` (one-step validation loss of a checkpoint over the whole valid split) and
  `rswm/eval/e0e2_steps.py` (position error / Δ / E2 monitor / losses over all checkpoints). Jobs: train_e0_ep1, train_e2_ep1
  (`training.max_steps=61929 training.save_at_steps=[…]`, original hydra.yaml kept as hydra_33k.yaml), eval_e{0,2}_s<N> +
  report_s<N> per new checkpoint, valloss_e{0,2} (12 checkpoints), motion_s61929, report_steps.

## 2026-11-18 16:05 UTC — continuation launched (step 32 920 → 61 929), both runs resumed by the scheduler at 16:01:00 UTC
- train_e0_ep1 → GPU 0 (pid 4040671), train_e2_ep1 → GPU 4 (pid 4040672); GPUs 1 / 3 / 6 / 7 were occupied by other users, GPU 2 excluded.
- Resume verified in the logs of both runs: `resuming at global_step 32920 -> skipping the first 1053440 slices`; weights of the
  action / proprio encoders restored; optimizer state restored for predictor / decoder / action-encoder (E2 also encoder)
  optimizers. `batch_hashes_from32920.json` of both runs: permutation sha1 5448f5df757f7fba, batches 32 920–32 969 have exactly the
  slice hashes computed offline for those permutation positions (first slice [7485, 95, 115]), and E0 and E2 agree on all 50 slice
  and state-tensor hashes. First logged losses after the resume (step 33 000): E0 0.080, E2 0.085 — continuous with the last
  logged losses before the stop (E0 0.067–0.101, E2 0.070–0.113).
- Remaining 29 009 steps at the earlier steady throughput (1.18 / 1.26 s/it, plus the per-checkpoint evals that share the GPU):
  E0 expected to finish ≈ 2026-11-19 01:45 UTC, E2 ≈ 02:30 UTC; evaluation of step 61 929, val-loss pass over 12 checkpoints and
  the final reports ≈ 03:00 UTC. The old hydra.yaml / batch_hashes_from0.json of each run are kept as hydra_33k.yaml /
  batch_hashes_from0_33k.json (the trainer rewrites hydra.yaml with the new max_steps).

## 2026-11-19 03:30 UTC — continuation finished: E0-T0 vs E2-T0 at one full epoch (61 929 steps; valid, scene-level, single seed)
- Training: resumed 16:01:00 UTC (E0 GPU 0 pid 4040671, E2 GPU 4 pid 4040672); E0 finished 02:17:16 UTC (29 009 steps in 10.27 h,
  1.18 s/it; epoch-2 trainer val loss 0.0697), E2 02:26:19 UTC (10.42 h, 1.26 s/it; val loss 0.0958). rc = 0 for both, no failure, no
  resume. Each new checkpoint was evaluated on its training GPU as it appeared (E0 2 min, E2 12 min incl. probe fit); val-loss pass over
  the 12 checkpoints (34 min each run), motion analysis and the steps report ran afterwards; scheduler stopped 03:10 UTC, GPUs 0 / 4 / 7
  released. Fix: `rswm.eval.val_loss` double-counted the total loss (comps["loss"] added to the returned loss); the 24 JSON files were
  halved in place (`total_fixed: true`) and the steps report regenerated — the component losses were never affected.
- **Main result (step 61 929)** — table in eval_tables.md (last section): Δ(E2 − E0) position error +0.8 [+0.5, +1.1] (h1), +3.9
  [+2.8, +5.1] (h5), +6.5 [+3.0, +10.3] (h10), +12.1 [+4.6, +20.5] (h15, 19 scenes), +14.2 [+2.4, +26.7] (h20, 14 scenes); E0 3.4 / 8.8 /
  19.0 / 50.6 px, E2 4.2 / 12.7 / 25.5 / 64.7, authors 3.3 / 7.6 / 14.6 / 28.0 (h1 / 5 / 10 / 20). Latent ratio Δ h10 +0.06 [+0.01, +0.12],
  action sensitivity Δ h10 −0.04 [−0.13, +0.05], skill-horizon (latent) E0 20.5 vs E2 19.8 (93 % vs 88 % never beaten).
- **Anomaly at the final E2 checkpoint**: E2's training loss shows 14 isolated spikes (> 0.15 in the 100-step log; E0 none) that recover
  within the next log interval; the last ones at step 59 100 (0.60) and 61 900 (0.18). Step 61 929 lands right after the latter: E2
  relative residual 0.201 (0.04–0.08 at all 11 other checkpoints), one-step valid loss 0.096 (0.075–0.085 before), h1 error with the
  E0 probe 8.6 px (4.7–5.5 before). Weights moved little between 59 320 and 61 929 (bypass 2.3 %, predictor 13 % vs E0's 10 %), so it
  is a transient state, not a divergence. The main-result numbers for E2 are therefore pessimistic; this is stated in the tables.
- **Trajectory over the 9 continuation checkpoints** (Δ h10): −3.8, −0.8, +7.0, +10.4, −3.5, −1.4, −3.9, −0.4, +6.5 (mean +1.1 px; E0
  h10 median 25.5, E2 26.0). Checkpoint-to-checkpoint swings (E0 h10 18.8–38.7 px) exceed the E0–E2 gap and both models swing
  together (same batch sequence): the earlier "E2 regresses in the last third" reading (32 920) was one such swing, not a trend.
  E0's one-step valid loss falls monotonically (0.0780 → 0.0701); E2's rises exactly at the checkpoints where its rollout error rises
  (42 820, 49 420, 61 929) — no divergence between one-step and rollout quality, the spikes drive both. E2 latent variance 0.434 →
  0.407 (E0 0.406), residual 0.076 → 0.04–0.05 outside spikes: the bypass output shrinks towards the frozen features.
- Budget note for the report: 32 920 steps = 0.53 epoch (interim tables kept above); 61 929 = 1 epoch is the main result. Single seed.

**Answer draft (main experiment, one epoch, for the report).** With identical data order and initialisation, a trainable ControlNet-style
bypass on DINOv2 (E2-T0, ρ = 0.1) does not reduce rollout error accumulation relative to the frozen encoder (E0-T0) on 21 unseen
Push-T scenes. At the end of one epoch its probe position error is 6.5 px [3.0, 10.3] higher at 10 steps and 14 px [2, 27] higher at 20
steps, with the caveat that this checkpoint coincides with one of E2's recurring training-loss spikes (residual 0.20 instead of 0.05);
averaged over the nine checkpoints of the second half-epoch the two models are indistinguishable (mean Δ at h10 +1.1 px, five
checkpoints favouring E2, three favouring E0). E2 is not collapsed (latent variance and action sensitivity at E0's level), but its
optimisation is less stable (14 loss spikes vs none for E0) and its representation drifts towards the frozen one (residual falling to
0.04–0.05). The frozen encoder is thus the better default; any benefit of a trainable bypass would require stabilising its training
(lower lr or gradient clipping on the bypass, averaging checkpoints) and more than one seed. Both of our one-epoch models remain
behind the authors' public checkpoint, 123 858 parameter updates (2× our 61 929; samples seen not determinable from the payload) (h10 19.0 / 25.5 vs 14.6 px).

## 2026-11-19 03:30 UTC — 2×2 second half (E0+T3, E2+T3, one epoch, seed 0): pre-registered analysis plan (written BEFORE launch)
Setting (fixed): `objective=t3_perturb` (noise_std 0.1 relative, noise_on visual_proprio, `configs/objective/t3_perturb.yaml`, no sweep);
E0+T3 `encoder=e0_dino`; E2+T3 `encoder=e2_dino_ctrl encoder.rho=0.1`; `experiment=pusht_full1ep` (whole train split, data_seed 1234 →
permutation sha1 5448f5df757f7fba, batch 32, 61 929 steps = one epoch, last batch 25 slices kept, checkpoints on the same 12-step grid as
the T0 pair: 10 973 / 21 947 / 32 920 / 36 220 / 39 520 / 42 820 / 46 120 / 49 420 / 52 720 / 56 020 / 59 320 / 61 929); constant learning
rates; run dirs `outputs/pusht/{e0_dino,e2_dino_ctrl}/t3_perturb/0_full1ep`. Both runs use the rswm loop (patches.md #10).
Validation loss: `t3_perturb.compute_loss(train=False)` sets noise_std to 0, i.e. the clean one-step loss with the same
`emb_loss_components` + `decoder_losses` as T0 — the trainer's "Validation loss" and `rswm.eval.val_loss` are the same quantity for
all four cells.
- **Primary metric**: mean over the LAST FIVE checkpoints (49 420 / 52 720 / 56 020 / 59 320 / 61 929) of the valid h10 probe position
  error (sliding starts stride 10, scene means). CI: two-level bootstrap — resample the 21 scenes and the 5 checkpoints simultaneously,
  10 000 draws. h5 and h20 (14 scenes) are secondary. Earlier checkpoints are reported as training dynamics only.
- **Contrasts**, paired by scene and by checkpoint, each with point estimate and two-level bootstrap CI:
  (a) T3 − T0 | E0; (b) T3 − T0 | E2; (c) E2 − E0 | T3; (d) interaction = (E2+T3 − E2+T0) − (E0+T3 − E0+T0).
- **Secondary metrics** (same aggregation): latent MSE / copy-last ratio (no probe), action sensitivity (foreign-scene actions), E2
  relative residual and between-frame latent variance (checkpoint monitors), number of training-loss spikes (100-step log value
  > 2 × the median of the previous 20 entries; E2+T0 14 by the 1.3× criterion used earlier / 12 by this one, E0+T0 0) and whether
  E2+T3's spikes fall on the same batches as E2+T0's (identical batch sequence).
- **Weight-averaged variant**: per cell, arithmetic mean of the weights of the last five checkpoints (predictor, decoder, action /
  proprio encoders; E2 also the bypass), saved as `checkpoints/model_avg5.pth` (new file, nothing overwritten); E2 cells get a freshly
  fitted n* = 1600 probe on the averaged encoder; evaluated on valid with the same pipeline and reported next to the 5-checkpoint mean.
- Probes: E0 cells reuse `probes/pusht_e0_n1600`; E2+T3 fits one probe per checkpoint with the same `probe_setting.json` (same 1600
  trajectories, same hyper-parameters) as E2+T0.
- Report: 2×2 table (5-checkpoint means h1 / h5 / h10 / h20 with n_scenes; contrasts (a)–(d)); h10 curves of all four cells over the 12
  checkpoints, Δ curves (a), (b) and the interaction over steps; E2+T3 residual / variance / spikes vs E2+T0; one-step validation loss
  curves of the four cells; RQ2 / RQ3 answer drafts (≤ 5 sentences each). Single seed throughout.

## 2026-11-19 03:55 UTC — 2×2 second half, step 1: pre-launch checks of E0+T3 / E2+T3 (smoke 300 steps + resume test; all passed)
Jobs smoke_e0t3_2 / smoke_e2t3_2 (GPUs 0 / 1, 03:37–03:47 UTC, `experiment=pusht_full1ep tag=_full1ep_smoke max_steps=300`) and
rt_e0t3_2 / rt_e2t3_2 (each smoke's step-100 checkpoint copied into `0_full1ep_rt`, resumed to 200). A first attempt (03:28) failed at
step 100 because the checkpoint monitor — now run BEFORE the save so that the saved RNG states are the ones training continues
from — wrote into a `checkpoints/` dir that did not exist yet; fixed (`os.makedirs`), the failed dirs kept as `*_smoke_failed1_monitor_dir`.
1. **Permutation / batches**: both T3 smokes re-permute with data_seed 1234 → sha1 5448f5df757f7fba; the first 50 batches have slice AND
   state-tensor hashes identical to E0+T0 / E2+T0 (`batch_hashes_from0_33k.json`), 50/50 each. T3's noise (`torch.randn_like` on the
   latents, CUDA RNG) touches neither the dataset nor the loader order.
2. **Initial weights**: init hashes of predictor / decoder / action / proprio encoders identical to the T0 pair's (E0+T3 = E0+T0;
   E2+T3 = E2+T0 incl. the E2 encoder with its bypass).
3. **RNG states in checkpoints + bitwise resume** (patches.md #10 addendum): step checkpoints carry torch / CUDA / numpy / python RNG
   states; after the resume the log shows "RNG states … restored"; batches 100–199 of the resumed runs have the smoke runs' hashes;
   at step 200 the predictor, action / proprio encoders and (E2) the encoder are **bitwise identical** to the straight run's for both
   E0+T3 and E2+T3 (max |diff| 0). The VQ-VAE decoder differs by ≤ 3e-2 as in every earlier test (non-deterministic kernels; its loss is
   on detached latents and never reaches the predictor; two straight runs differ by the same amount).
4. **Throughput**: E0+T3 1.26 s/it, 26.4 GiB; E2+T3 1.34 s/it, 28.5 GiB → 61 929 steps ≈ 21.7 h / 23.1 h (+ ≈ 1 h of same-GPU evals).
5. **Validation loss**: `t3_perturb.compute_loss(train=False)` uses noise_std = 0 → the clean one-step loss with the same
   `emb_loss_components` + `decoder_losses` as T0; the trainer's "Validation loss" and `rswm.eval.val_loss` are therefore the same
   quantity in all four cells (also recorded in the pre-registration above).

## 2026-11-19 04:20 UTC — 2×2 second half, step 3: E0+T3 and E2+T3 launched by the scheduler
- train_e0t3 → GPU 0 (pid 1954966) at 03:59:24 UTC; train_e2t3 → GPU 1 (pid 1984251) at 04:19:31 UTC (GPUs 1 / 3–7 were taken by other
  users when the jobs were queued at 03:54; the scheduler started each run as soon as a card passed the two free-polls). Run dirs
  `outputs/pusht/e0_dino/t3_perturb/0_full1ep`, `outputs/pusht/e2_dino_ctrl/t3_perturb/0_full1ep`; permutation sha1 5448f5df757f7fba.
- Throughput E0+T3 1.19 s/it (26.4 GiB) → 61 929 steps ≈ 20.4 h; E2+T3 expected ≈ 1.3 s/it ≈ 22.5 h. Expected end: E0+T3 ≈ 2026-11-20
  00:45 UTC, E2+T3 ≈ 03:00 UTC (+ same-GPU evals at the 12 checkpoints, val-loss passes, avg5 weight averages and their evals →
  final 2×2 report ≈ 2026-11-20 04:30 UTC). Failures auto-resume from the latest checkpoint (RNG states included) up to 3 attempts.
- Queued behind them: eval_e{0,2}t3_s<N> + report_t3_s<N> per checkpoint (E0+T3 reuses `probes/pusht_e0_n1600`; E2+T3 fits a probe
  per checkpoint with the shared n* setting), valloss_e{0,2}t3, avg_e{0,2}t3 + eval_*_avg5; the T0 cells' avg5 checkpoints were
  built at 03:56 UTC (`checkpoints/model_avg5.pth`, new files) and their evals wait for a GPU slot behind the trainings.

## 2026-11-19 08:40 UTC — interim: weight-averaged checkpoints of the T0 cells (avg5 = mean of 49 420 … 61 929; evaluated on valid)
- **E0+T0 avg5**: position error h1 / h5 / h10 / h20 = 3.3 [3.0, 3.6] / 6.7 [5.8, 7.8] / 12.9 [9.7, 16.8] / 26.7 [17.5, 38.6] px — better than
  every single checkpoint (h10 19–39 px across the 12) and at or below the authors' model (authors' public checkpoint, 123 858 parameter updates (2× our 61 929; samples seen not determinable from the payload); 14.6 / 28.0). The checkpoint-to-
  checkpoint swings of the frozen-encoder model are therefore largely weight-space noise that averaging removes.
- **E2+T0 avg5**: 8.6 / 26.0 / 45.5 [36.8, 54.5] / 78.8 px, relative residual of the averaged encoder 0.52 (single checkpoints 0.04–0.20),
  probe floor 2.53 px. Averaging a trainable encoder together with the predictor trained on each checkpoint's features does not give a
  usable model: the averaged bypass produces features far from any of the five feature spaces the (averaged) predictor saw, even
  though they remain linearly decodable. Δ(E2T0 − E0T0) on avg5 = +32.6 px [+24.6, +41.1] at h10 is thus not a fair comparison of the
  encoders; it is reported as pre-registered but interpreted as "weight averaging is not applicable to E2 as defined".
- Supplementary diagnostic queued (not pre-registered): avg4 = mean of 49 420 … 59 320 (excluding the step-61 929 spike state) for both
  T0 cells, to see how much of the E2 failure is the spike checkpoint.

## 2026-11-19 19:05 UTC — diagnostic: can object-mask geometry predict the 1-/5-step probe error? (E0+T0 avg5, pusht_scenes_h20; no training)
Question: does the frozen DINO feature miss contact-related information that is visible in the frame? `rswm/eval/diag_mask.py`
(new; CPU) + `rswm/eval/rollout_sliding.py --traj_file` (new option, same semantics as rollout.py's).
- **Data.** `rollout_sliding` of `0_full33k` ckpt `avg5` on `configs/eval_sets/pusht_scenes_h20.json` (108 scenes × 2 replays, train
  split idx ≥ 1010, i.e. scenes the model was trained on), stride 10, horizon 5 → `eval/scenes_h20_slide10_h5_avg5/` (2970 windows,
  2538 with the full horizon 5; GPU 4, 7 min) + `probe apply` (pusht_e0_n1600): state_pos h1 2.90 px, h5 5.23 px, probe floor 2.46 /
  2.51 px. Windows with h = 5 are used for both targets (2537 after segmentation, 108 scenes).
- **Masks.** Colour thresholds on the 224×224 frames: T block = LightSlateGray fill/outline (B > G > R), agent = RoyalBlue; the
  LightGreen goal T and the grey walls are excluded by the thresholds, largest connected component kept. Checks: agent-mask centroid
  vs dataset agent position 1.73 px mean / 2.52 px p95 (world units); T stem axis from the mask's 3rd moment vs the dataset block
  angle: constant offset on 170/170 test frames (no sign flips); T centroid vs body origin 41.0 ± 0.6 px (constant, as expected).
  `outputs/figures/diag_mask/mask_check.png` (6 windows × 8 frames with overlays). The T's major PCA axis is NOT the bar (stem-axis
  variance is larger), so the axes are identified by skewness, not by eigenvalue order.
- **Features (14-d, last context frame + its predecessor = what the predictor sees).** agent–T centroid distance, disc–T gap,
  contact flag (gap < 6 px or dilated masks touch; contact rate 0.52), overlap pixels, nearest-T-pixel coordinates in the T frame
  (|u| along the bar, signed v towards the stem = which edge), T angle (sin, cos), agent bearing in the T frame (2), T displacement and
  rotation over the last two context frames, agent speed and radial velocity (from the dataset state = unnormalised proprio).
- **Regression.** Ridge, alpha by inner grouped grid search, 5-fold GroupKFold by scene, pooled out-of-fold R² [per-fold mean ± sd].
  A = DINO (mean-pooled patches of the last true context frame, 384-d), B = mask features, C = A + B, R = N(0,1) 384-d.
  | target (px, mean ± sd) | A | B | C | random | C − A |
  |---|---|---|---|---|---|
  | step-1 position error (3.0 ± 1.4) | +0.122 [+0.117 ± 0.037] | +0.116 [+0.114 ± 0.047] | +0.140 [+0.136 ± 0.037] | −0.001 | **+0.018** |
  | step-5 position error (5.2 ± 3.5) | +0.061 [+0.052 ± 0.033] | +0.056 [+0.048 ± 0.047] | +0.069 [+0.060 ± 0.036] | −0.003 | **+0.008** |
  Block-only / agent-only components (same probe): step-1 block A 0.063 / B 0.071 / C 0.080 (C − A +0.017), step-5 block 0.029 / 0.056 /
  0.043 (+0.014); step-1 agent 0.078 / 0.068 / 0.087 (+0.009), step-5 agent 0.052 / 0.004 / 0.049 (−0.003). Oracle features from the
  5 target frames (future contact fraction, T displacement / rotation to t+5) raise C by at most +0.02 (C+ − A = +0.021 / +0.018);
  log1p targets give the same picture (C − A +0.018 / +0.008). Full tables: `outputs/figures/diag_mask/r2_table.md`.
- **Which mask features matter (B, standardised coefficients / Spearman ρ; `feature_weights.md`).** Step-1 error is larger when the
  agent is at the block: ρ(contact) +0.24, ρ(gap) −0.25, ρ(dist_ct) −0.26, ρ(overlap) +0.22, ρ(T displacement) +0.17, and smaller at
  high agent speed (ρ −0.18, the far-away approach phase). Step-5 error correlates with nothing in the context (all |ρ| ≤ 0.15; the
  largest are the T angle sin/cos at +0.15, i.e. a scene-pose effect, not contact; ρ(contact) −0.03).
- **Conclusion: C − A ≈ 0 (+0.018 at step 1, +0.008 at step 5).** The mask branch adds no held-out explanatory power beyond DINO:
  the part of the error that mask geometry can explain (contact / proximity at step 1) is already linearly readable from the DINO
  features, so a mask branch into the latent is not justified by this test. Two further readings: (i) the explainable part is small
  in absolute terms — even C reaches only R² 0.14 / 0.07 — because on these training scenes the avg5 model's error is close to the
  probe floor (h1 2.90 vs 2.46 px), so most of the target variance is probe noise; (ii) the step-5 error is essentially unpredictable
  from the context by either representation, and even oracle knowledge of future contact adds ≤ 0.02 — on this set the 5-step error
  is not a "contact-is-coming" effect. Caveats: training-split scenes (by the task spec), one checkpoint, linear read-out only; a
  valid-split repeat (21 scenes) would have far fewer scenes for the grouped CV.
- Env: scikit-learn 1.7.2 installed into `.venv` (uv). Nothing in the run directory was modified; new files only.

## 2026-11-20 05:00 UTC — 2×2 second half finished: E0+T3 and E2+T3 at one epoch; full 2×2 analysis (pre-registered plan of 11-19 03:30)
- Training: train_e0t3 GPU 0, 2026-11-19 03:59:24 → 11-20 02:20:31 UTC (22.4 h; 1.18 s/it with slow phases of 2.6–2.8 s/it under host load);
  train_e2t3 GPU 1, 04:19:31 → 03:49:58 UTC (23.5 h). rc = 0, no failure, no resume, 13 checkpoints each (12 grid + model_latest).
  Epoch-end: E0+T3 train (noisy) 0.1165 / clean val 0.0701 (E0+T0 0.0697); E2+T3 0.1762 / 0.1301 (residual 0.136, latent var 0.414).
- Pipeline: per-checkpoint valid evals on the training GPU (E0+T3 2 min, E2+T3 12 min incl. probe fit), val-loss passes (fixed script),
  avg5 weight averages + evals. Incident: eval_e2t3_avg5 ran on GPU 6 which another user filled right after assignment → probe fit
  OOM after the rollout had written metrics.json; the scheduler counted it DONE because the success file existed → fixed
  (`finish`: non-zero rc is a failure even with the success file, commit bf2abf3), re-run as eval_e2t3_avg5_2 on GPU 1 (rc 0).
- **Results**: eval_tables.md last section (2×2 table, contrasts (a)–(d), weight-averaged variant, dynamics, spikes, val loss).
  Primary (last-5 mean h10, two-level bootstrap): E0T0 26.5 [19.9, 34.3], E2T0 26.0 [19.5, 33.1], E0T3 24.8 [18.4, 31.6],
  E2T3 18.8 [14.7, 23.2] px; (a) T3 − T0 | E0 −1.7 [−7.3, +3.6]; (b) T3 − T0 | E2 −7.2 [−13.7, −0.9]; (c) E2 − E0 | T3 −6.0 [−9.6, −2.2];
  (d) interaction −5.5 [−9.9, −0.6]. Weight-averaged: E0T0 12.9, E2T0 45.5 (unusable, residual 0.52), E0T3 8.9 [7.1, 11.0],
  E2T3 10.5 [8.6, 12.5]; (a) avg5 −4.0 [−7.5, −1.5] at h10, −13.1 [−24.1, −4.4] at h20.
- Scheduler stopped 04:30 UTC; GPUs released. Single seed throughout.

**RQ2 answer draft (does noise injection during training reduce rollout error accumulation?).** With the frozen DINOv2 encoder
(E0), T3's input-noise injection (σ = 0.1 of the latent std) does not change the one-step validation loss and gives only a small,
non-significant reduction of the 10-step rollout error at the end of one epoch (−1.7 px [−7.3, +3.6] on 21 unseen scenes, last five
checkpoints). Its effect becomes clear once checkpoint noise is removed by weight averaging: E0+T3 avg5 reaches 8.9 px [7.1, 11.0]
at h10 and 13.6 px [10.4, 16.8] at h20, 4 px and 13 px below E0+T0 avg5 and half the 20-step error of the authors' (authors' public checkpoint, 123 858 parameter updates (2× our 61 929; samples seen not determinable from the payload))
checkpoint. On the trainable encoder (E2) the noise helps already at single checkpoints (−7.2 px [−13.7, −0.9] at h10) and halves the
number of training-loss spikes (13 → 3). Action sensitivity is unchanged by T3 in both encoders. Single seed.

**RQ3 answer draft (does a trainable representation change error accumulation, and does it interact with the objective?).** Alone,
the ControlNet-style bypass (E2+T0) does not reduce error accumulation (E2 − E0 | T0 = −0.6 px [−4.1, +3.6] at h10 over the last five
checkpoints; its training is less stable, 13 loss spikes vs 0). Combined with noise injection it does: E2+T3 is the best cell on the
pre-registered metric (18.8 px vs 24.8 for E0+T3, −6.0 [−9.6, −2.2]), with a negative interaction of −5.5 px [−9.9, −0.6] — the
benefits of the two interventions are super-additive. The bypass keeps the representation close to DINOv2 (residual 0.10, latent
variance and probe floor unchanged), so the gain comes from a slightly adapted, not a collapsed, representation. The caveats are one
seed, 21 scenes, and that weight averaging — which cannot be applied to E2+T0 — reverses the E2 vs E0 ordering under T3 (E0+T3 avg5
8.9 vs E2+T3 avg5 10.5 px); whether the trainable encoder is worth its instability therefore depends on whether checkpoint averaging
is part of the recipe.

## 2026-11-20 17:35 UTC — Push-T planning, 4 arms on the same 50 goals (branch main-e0-vs-e2, HEAD de3ede6)
- Arms (upstream plan.py, `plan_pusht.yaml` defaults: seed 99, n_evals 50, goal_source dset, goal_H 5, CEM 300 / topk 30 / opt_steps 30,
  alpha 1, `planner.max_iter=3`): A = E0+T0 `0_full33k` avg5; B = E0+T3 `0_full1ep` avg5; C = E2+T3 `0_full1ep` step61929;
  D = authors' `pusht` latest (`$RSWM_DATA_DIR/checkpoints/dino_wm`). A–C use `ckpt_base_path=$RSWM_OUTPUT_DIR/..` (repo root) as on 11-15.
- Pre-launch checks (all passed; dry-run log in the scratchpad, summary here):
  1. Files: A/B `model_avg5.pth` 136 MB each, payload keys {action_encoder, averaged_from, decoder, epoch, global_step, predictor,
     proprio_encoder}, `averaged_from = [step49420, step52720, step56020, step59320, step61929]`, global_step 61929 (A epoch 2, B epoch 1);
     C `model_step61929.pth` 532 MB (encoder `rswm.models.e2_dino_ctrl.DinoV2CtrlEncoder` pickled in the payload, epoch 1);
     D `model_latest.pth` 378 MB (epoch 2, no encoder key — frozen DINO rebuilt from hydra.yaml, same as A/B).
  2. plan.py load path (`plan.load_model(hydra.yaml, model_<epoch>.pth)` imported from the unmodified plan.py, GPU 0): all four build a
     VWorldModel and encode a 2×3-frame batch to (2, 3, 196, 384) float32 finite latents; A/B/D encoder DinoV2Encoder (52.3 M params),
     C DinoV2CtrlEncoder (57.8 M params, last_rel_residual 0.170 on random input). hydra.yaml dataset blocks are identical across the
     four (pusht_noise, n_rollout null, split_ratio 0.9; the authors' `${oc.env:DATASET_DIR}` resolves through rswm.paths); the valid split
     is the fixed `pusht_noise/val` directory, so `goal_source=dset` with seed 99 should draw the same 50 goals in every arm (to be
     verified by hashing plan_targets.pkl).
  3. No half precision on the planning path: grep for autocast / .half() / float16 / bfloat16 over plan.py, planning/,
     models/visual_world_model.py, rswm/compat.py, rswm/models/ → no hits. (Hits exist only in rswm/eval/rollout*.py and probe.py —
     fp16 storage of latents in our own rollout evaluator, not used by plan.py.) All loaded parameters are float32.
  4. Memory: 11-15 Push-T planning jobs ≈ 30.5 GB → `mem_gib 34`, no affinity, one job per GPU; the scheduler's slot rule (max 2 GPUs,
     GPU 2 excluded, foreign-occupied GPUs untouched) applies. Peak memory is sampled every 30 s by the new wrapper
     `scripts/server/gpu_peak.sh` → `outputs/server_logs/sched/plan_<arm>.gpu_peak.txt`.
- Jobs: `scripts/server/jobs_plan_2x2_4arms.json` (kind eval, mem_gib 34, resume false), queued in the order B, A, C, D; the scheduler
  (restarted 17:35 UTC) assigned B → GPU 0 and A → GPU 4 at 17:36 UTC; C and D wait for the first free slot. Logs
  `outputs/server_logs/sched/plan_<arm>.1.log`, outputs `outputs/plan_outputs/20261120_*_pusht_<model>_gHcfg/`.
- 2026-11-21 00:05 UTC — two more arms queued behind C and D (`after: [plan_C…, plan_D…]`, `scripts/server/jobs_plan_2x2_arms_EF.json`,
  same settings): E = E0+T0 `0_full33k` step61929 (the un-averaged counterpart of A), F = E0+T3 `0_full1ep` step61929 (counterpart of B).
  Pre-launch: both `model_step61929.pth` exist (378 MB, epoch 2 / 1, global_step 61929, no encoder key, float32); plan.py's load_model
  rebuilds both (CPU dry-run, GPUs 0/4 busy with A/B) and encodes a 2×3-frame batch to finite (2, 3, 196, 384) latents.
  Interim (23:30 UTC): A iterations 0/1 = 0.90 / 0.90, B = 0.90 / 0.92, both in iteration 2; peak memory so far 33.8 GB.

## 2026-11-21 14:30 UTC — Push-T planning, six arms finished (A–F, same 50 goals); facts only
- All six jobs rc 0, no retries, one job per GPU (scheduler: A GPU 4, B GPU 0, C GPU 6, D GPU 4, E GPU 1, F GPU 0). Wall-clock
  A 6.82 h, B 6.85 h, C 6.99 h, D 6.13 h, E 6.85 h, F 6.83 h (≈ 2.3 h per MPC iteration; the three iterations re-plan every goal that is not
  yet solved with the full CEM budget). Peak memory 45.4 GB (C 46.3 GB) in the final decode; ≈ 28.9 GB (E2 26.6 GB) while planning.
  Scheduler stopped at 14:30 UTC, GPUs released.
- Goal identity: the six plan_targets.pkl are identical field by field (obs_0 / obs_g / state_0 / state_g / gt_actions / goal_H sha1);
  the file-level sha1 differs between runs only in 24 bytes inside the pickled `gt_actions` torch tensor (storage persistent id),
  the same goals as the 11-15/16 runs (same field hashes as 20261116_120415_*).
- Cumulative success after MPC iteration 0 / 1 / 2 (50 goals): A E0+T0 avg5 0.90 / 0.90 / 0.92; B E0+T3 avg5 0.90 / 0.92 / 0.94;
  C E2+T3 step61929 0.90 / 0.92 / 0.92; D authors latest 0.90 / 0.92 / 0.92; E E0+T0 step61929 0.88 / 0.90 / 0.90;
  F E0+T3 step61929 0.74 / 0.78 / 0.78. Wilson CIs, per-goal lists, all 15 paired differences with paired-bootstrap CIs:
  `outputs/figures/planning_2x2/plan_report.md` (+ .json) and the new Planning section of eval_tables.md. D's 0.92 at max_iter 3 is
  consistent with the 11-08 run of the same checkpoint (0.90 after iteration 1, experiments.md 2026-11-08).
- Differences outside the ±7-pt resolution of 50 goals: B − F = +0.16 [+0.06, +0.26], C − F = +0.14 [+0.04, +0.26], F − D = −0.14
  [−0.26, −0.02], F − E = −0.12 [−0.26, +0.00]; everything else (incl. B − A = +0.02, A − E = +0.02, C − E = +0.02 and every
  comparison with D) is within noise. Single seed throughout (training seed 0, planning seed 99); 11-15's table is a different budget
  (r1000e10) and is not comparable.
- Committed: logs.json, plan_targets.pkl, output_final.png, plan.log of the six runs (no mp4 / per-goal png), gpu_peak files, job logs,
  scheduler log / state, plan_report.{md,json}.

## 2026-11-21 16:50 UTC — Push-T planning, arms G and H queued (branch main-e0-vs-e2, HEAD 1e5ec0a)
- Same settings and command template as A–F. G = E0+T0 `0_full33k` step52720 (worst h10 of the last 5 checkpoints, 38.7 px);
  H = E0+T3 `0_full1ep` step59320 (second-to-last checkpoint, h10 21.8 px). `scripts/server/jobs_plan_arms_GH.json`: kind eval,
  mem_gib 46 (so the two jobs never share a GPU), no affinity, resume false.
- Pre-launch: both `model_step*.pth` exist (378 MB, global_step 52720 / 59320, no encoder key, float32); plan.py's load_model rebuilds
  both on CPU and encodes a 2×3-frame batch to finite (2, 3, 196, 384) latents. Pre-registered reading rule (i)/(ii)/(iii) written to
  hypotheses.md before launch.

## 2026-11-22 00:10 UTC — Push-T planning, arms G and H finished; facts only
- Both rc 0, no retries, started 17:00:41 UTC 11-21 on GPU 0 (G) / GPU 1 (H), 7.02 h each, peak 45.4 GB (final decode). Scheduler stopped
  00:05 UTC, GPUs released. plan_targets.pkl field hashes identical to A–F.
- Cumulative success after iteration 0 / 1 / 2: G E0+T0 step52720 0.38 / 0.42 / 0.46 (23/50); H E0+T3 step59320 0.82 / 0.92 / 0.92 (46/50).
  G − E = −0.44 [−0.60, −0.28] (25 goals solved by E only, 3 by G only); H − F = +0.14 [+0.06, +0.24] (7 goals by H only, 0 by F only);
  H − B = −0.02 [−0.06, +0.00]; G − A = −0.46 [−0.60, −0.32]. Full report `outputs/figures/planning_2x2/plan_report.md` (8 arms).
- Pre-registered rule (hypotheses.md, 11-21): G = 0.46 ≤ 0.80 → case (iii). Verdict recorded in hypotheses.md.
- Per-checkpoint rollout h10 of the same checkpoints (tables_2x2.md, valid, px): E0+T0 step52720 38.7 vs step61929 19.0 (planning 0.46 vs
  0.90, same order); E0+T3 step59320 21.8 vs step61929 17.5 (planning 0.92 vs 0.78, opposite order). So within E0+T0 the h10 error and the
  planning success rank the two checkpoints the same way, within E0+T3 they do not.

## 2026-11-23 15:30 UTC — 规划曲线：E0+T0 最后 5 档的三个缺档 I/J/K（exp/planning-curve）
- 分支自 origin/main-e0-vs-e2 cd044bb（用户给的 e817277 是其祖先，不含 G/H 臂），以 git worktree `~/wm-lh-planning-curve` 跑；作业 `scripts/server/jobs_plan_curve_arms_IJK.json`，cmd 里 `PYTHONPATH=<worktree> RSWM_OUTPUT_DIR=<worktree>/outputs`，checkpoint 以符号链接指向主树。
- 启动失败 3 次（worktree 无 third_party/dino_wm 子模块；主树 run dir 缺 hydra.yaml → ckpt_base_path 改 worktree；I、J 同秒启动撞同一 hydra 目录 → 杀掉后带显式 hydra.run.dir 重排），每次以新 id 重排（调度器不能重置失败作业）；K_r3 以自动目录 20261123_050451_… 单独启动。日志全部保留在 outputs/server_logs/sched/。
- 运行：K GPU 4 05:04 → 14:06，I GPU 0 05:05 → 14:24（两者与 visual_bench_random 的 shard 同卡到 08:5x，wall-clock 9.0 / 9.3 h），J GPU 6 08:19 → 15:10（6.85 h；08:18 调度器 MAX_GPUS 2 → 4 后拿到空闲的 6 号卡）。峰值 45.4 / 45.4 / 46.7 GB。
- 结果：I 0.66 [0.52, 0.78]，J 0.92 [0.81, 0.97]，K 0.88 [0.76, 0.94]（50 目标，iter 2 累计）；plan_report 每臂完成后重跑（9 → 10 → 11 臂）；planning_curve：五档 0.66 / 0.46 / 0.92 / 0.88 / 0.90 vs avg5 0.92，成功率与 h10 探针误差 Spearman ρ = −0.899（n = 6，p = 0.015）。表与图见 notes/eval_tables.md 末节、outputs/figures/planning_curve/。
- 同分支文字修正（commit 58cf23b）：作者 checkpoint 的"100 ep / 全量 × 100 ep"改为"作者公开 checkpoint，参数更新 123 858 次（本文 61 929 的 2 倍；看过的样本数不可从 payload 确定）"，只改措辞，数字未动。

## 2026-11-23 19:46 UTC — 权重平均的窗口检查（exp/planning-curve）
- `scripts/server/jobs_avg_windows.json`：六个 `rswm.eval.avg_ckpt`（CPU，各 1 min）→ 六个 `e0e2_chain.sh eval`（GPU 0/4/5/6/7 各一，每个 2 min，峰值 1.8–2.1 GB），19:38 → 19:44 UTC，全部 rc 0。worktree 里为两个 run 的九档 checkpoint 和 probes/pusht_e0_n1600 做了符号链接；平均 checkpoint（model_avgW*.pth）写在 worktree 的 checkpoints/（未提交）。
- 结果与判读见 notes/eval_tables.md 权重平均小节、hypotheses.md；`outputs/figures/avg_windows/`（md/json/csv；eval 目录只提交 metrics.json，curves.npz 留本地）。六个窗口 h10 全低于成员最小值 → "平均收益与窗口无关"；E0+T0 W1 13.1 < 23.6 → 触发 L（avgW1 规划臂，排在第二、三部分之后）。

## 2026-11-24 12:40 UTC — 规划臂 L（E0+T0 avgW1）跑完（exp/planning-curve）
- `scripts/server/jobs_plan_curve_arm_L.json`（id plan_L_e0t0_avgW1，kind eval，mem_gib 46，after = 第三部分四个 summarize），05:46 UTC 入队并立刻拿到 GPU 7；05:46:48 → 12:39:55 UTC（6.89 h），峰值 45.4 GB，rc 0，无重试。显式 hydra.run.dir = `outputs/plan_outputs/20261123_planL_pusht_e0_dino_t0_onestep_0_full33k_avgW1_gHcfg`，model_epoch=avgW1（`checkpoints/model_avgW1.pth`，worktree 本地，未提交）。
- 结果：iter 0/1/2 累计 0.92 / 0.94 / 0.94 [0.84, 0.98]（47/50）；L − A avg5 = +0.02 [+0.00, +0.06]（1 / 0 / 46），L − I 49420 = +0.28 [+0.14, +0.42]，L 与 B E0+T3 avg5 逐目标完全相同。plan_report 重跑为 12 臂（`outputs/figures/planning_2x2/plan_report.{md,json}`）；表与判读在 notes/eval_tables.md"规划臂 L"小节与 hypotheses.md。
- 调度记录（state.json 条目、plan_L_e0t0_avgW1.1.log、gpu_peak.txt）从主树复制到 worktree 的 outputs/server_logs/sched/ 一并提交；mp4 / pkl / wandb 不提交。

