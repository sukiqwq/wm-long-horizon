# DINO-WM walkthrough (submodule @ `0a9492f`, 2025-03-24)

What the pinned code actually does, so we can build on it without reading it again.
Shapes below were verified on the smoke test / data files (Phase 0, 2026-11-08).

## 1. Data on disk (`$RSWM_DATA_DIR`, from OSF `bmw48`)

| env | dir | trajectories | length | obs file format | states | actions | extra |
|---|---|---|---|---|---|---|---|
| PointMaze | `point_maze/` | 2000 | 100 (all) | `obses/episode_%03d.pth`: uint8 `(100, 224, 224, 3)` THWC | `(2000, 100, 4)` f64 = (x, y, vx, vy) | `(2000, 100, 2)` f64 in [-1, 1] | `seq_lengths.pth` |
| Push-T | `pusht_noise/{train,val}/` | 18685 / 21 | 49–246, mean 125 | `obses/episode_%03d.mp4` (decord → uint8 THWC) | `(N, 246, 5)` = (agent_x, agent_y, T_x, T_y, T_angle) padded to 246 | `rel_actions.pth` `(N, 246, 2)` (pixels/step; used by default), `abs_actions.pth` | `velocities.pth` `(N, 246, 2)`, `seq_lengths.pkl`, `tokens.pth` (unused) |
| Wall | `wall_single/` | 1920 | 50 | `obses/episode_%03d.pth`: float32 `(51, 3, 224, 224)` TCHW, 0–255 | `(1920, 50, 2)` f32 (x, y) | `(1920, 50, 2)` f32 | `door_locations.pth`, `wall_locations.pth` (constant 30 / 32) |

Sizes after extraction: PointMaze ≈ 29 GB, Wall ≈ 55 GB (raw tensors), Push-T ≈ 7 GB (mp4).

**Push-T long trajectories**: the official `val` split has only 21 trajectories, all < 200 steps.
`train` contains 505 trajectories with ≥ 200 steps (none ≥ 250). For the ≥ 200-step long-horizon
test set required by the brief we must carve trajectories out of `train` by index (Phase 1,
`rswm/data`), and exclude them from training.

Per-trajectory tuple returned by every `TrajDataset.__getitem__(i)`:
`obs = {"visual": float (T, 3, 224, 224) in [0, 1], "proprio": float (T, P) z-scored}`, `act (T, A)` z-scored,
`state (T, S)` raw, `env_info` (Push-T: `{'shape': 'T'}`, Wall: door/wall location, PointMaze: `{}`).

| env | proprio P | state S | action A | normalisation |
|---|---|---|---|---|
| PointMaze | 4 (= state) | 4 | 2 | mean/std computed from the data |
| Push-T | 4 = (agent_x, agent_y, vx, vy) | 7 = state ⊕ velocity | 2 | hard-coded constants in `datasets/pusht_dset.py`; `rel_actions / 100` first |
| Wall | 2 (= state) | 2 | 2 | mean/std computed from the data |

## 2. Slicing, splits, frameskip

`TrajSlicerDataset(dset, num_frames = num_hist + num_pred, frameskip)` enumerates **every** window
`[start, start + num_frames * frameskip)` of every trajectory (stride 1), shuffles them once with
`np.random.permutation` (so set the seed before building it), and returns
`obs[::frameskip]` (num_frames frames), `state[::frameskip]`, and the actions of all skipped frames
concatenated: `act (num_frames, frameskip * A)`. With the defaults (`num_hist=3, num_pred=1, frameskip=5`)
one sample = 4 frames spanning 16 raw steps, each frame paired with the 5 raw actions that follow it.

Splits: PointMaze / Wall use `split_traj_datasets(train_fraction=0.9, random_seed=42)` — a
**trajectory-level** random split with a fixed seed (val = 200 / 192 trajectories). Push-T uses
the on-disk `train/` and `val/` folders. `n_rollout` truncates to the first n trajectories
(used by `configs/experiment/smoke_test.yaml`).

## 3. Model (`models/visual_world_model.py: VWorldModel`)

```
obs["visual"] (B, T, 3, 224, 224) ─ DinoV2Encoder (dinov2_vits14, frozen, patch tokens) ─► (B, T, 196, 384)
obs["proprio"] (B, T, P)          ─ ProprioceptiveEmbedding (Conv1d, k=1) ────────────► (B, T, 10)   tiled over 196 patches
act (B, T, 5·A)                   ─ ProprioceptiveEmbedding (Conv1d, k=1) ────────────► (B, T, 10)   tiled over 196 patches
                                   concat_dim=1 → z (B, T, 196, 404) = [visual 384 | proprio 10 | action 10]
predictor: ViTPredictor(num_patches=196, num_frames=num_hist, dim=404, depth=6, heads=16, mlp_dim=2048)
           input  z[:, :num_hist] flattened to (B, num_hist·196, 404) + learned pos-emb
           block-causal attention mask: frame t attends to frames ≤ t (all patches within a frame)
           output (B, num_hist, 196, 404): position i is the prediction of frame i+1 (shifted by num_pred=1)
decoder:   VQVAE(channel=384, quantize=False) on the visual 384 dims only → (B·T, 3, 224, 224); diff term is 0
```
- Encoder resize: `encoder_image_size = (224 // 16) * 14 = 196` px, so DINOv2 sees 196×196 → 14×14 = 196 patches.
- `forward(obs, act)`: `z_src = z[:, :num_hist]`, `z_tgt = z[:, num_pred:]` (**all** `num_hist` output positions get a target, i.e.
  the loss is over predictions of frames 1..num_hist given the causal prefix, not only the last one).
  Loss = `MSE(z_pred[..., :-10], z_tgt[..., :-10])` (visual + proprio dims, action dims excluded)
  `+ decoder loss on z.detach()` (decoder never shapes the latent). Reported components:
  `z_loss`, `z_visual_loss`, `z_proprio_loss`, `decoder_recon_loss_*`.
- `rollout(obs_0, act)`: encodes the context (`obs_0` has `num_hist` or 1 frame(s)), then loops
  `z_pred = predict(z[:, -num_hist:]); z_new = z_pred[:, -1:]; replace_actions_from_z(z_new, next action)`
  and appends — **this is the autoregressive rollout we will instrument** (its gradient is not cut, so
  multi-step unroll for T1/T2 can reuse it). Returns `z_obses = {"visual": (B, T_ctx + T_act + 1, 196, 384), "proprio": ...}`
  (context encodings + one extra prediction after the last action) and the full `z`.
- `separate_emb(z)` splits the 404-dim token into visual / proprio / action; `replace_actions_from_z` overwrites the action slice.
- Trainable parameters (E0/T0): predictor (~15 M) + decoder + the two Conv1d embeddings; encoder frozen (`train_encoder=False`,
  its Adam optimiser is created but never stepped).

## 4. Training loop (`train.py: Trainer`)

- Hydra config `conf/train.yaml`; the run dir **is** the cwd (`cfg.saved_folder = os.getcwd()`): `checkpoints/model_{epoch}.pth`,
  `checkpoints/model_latest.pth`, `hydra.yaml` (resolved config, also used by `plan.py` to rebuild the model),
  `train/`, `valid/` sample grids, `rollout_plots/`. We set `hydra.job.chdir=true` to keep this behaviour.
- `accelerate` wraps models/optimisers (single GPU here); optimisers: AdamW(predictor, 5e-4), AdamW(action+proprio emb, 5e-4),
  Adam(decoder, 3e-4). No LR schedule, no grad clipping, no AMP. `batch_size=32`, `epochs=100` by default.
- Every epoch: `train()` → `val()`: (a) `openloop_rollout` on 10 random train and 10 val trajectories with random start and
  random horizon (≥ 2 + num_hist frames), context = `num_hist` frames **and** 1 frame; logs the latent MSE of the **last**
  rollout frame vs. the encoded ground truth (`*_z_visual_err_rollout`, `*_1framestart`); (b) one-step val loss over all slices.
  Image metrics (SSIM/PSNR/LPIPS-VGG) only on the first batch per epoch.
- Checkpoints store whole `nn.Module` objects (`torch.save({"predictor": module, ...})`) → needs
  `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` with torch ≥ 2.6.
- wandb: `project="dino_wm"` (`"dino_wm_debug"` if `debug=true`) hard-coded; run name = relative run dir.
  Use `WANDB_MODE=offline` without a key.

## 5. Planning (`plan.py`, `planning/`)

- Loads `<ckpt_base_path>/outputs/<model_name>/hydra.yaml` + `checkpoints/model_<epoch>.pth`, rebuilds `VWorldModel`,
  loads the dataset's **val** split for initial/goal sampling, and creates `n_evals` gym envs
  (`SubprocVectorEnv` for Push-T / PointMaze, `SerialVectorEnv` for Wall).
- Goal sources: `dset` (replay `goal_H * frameskip` dataset actions from a dataset state → goal obs),
  `random_state` (env-specific random init/goal), `random_action`.
- Planner configs: `plan_pusht.yaml` / `plan_point_maze.yaml` / `plan_wall.yaml` = MPC (`n_taken_actions = goal_H`)
  with a CEM sub-planner (`num_samples=300, topk=30, opt_steps=30 (10 for maze)`), objective = MSE between the
  **last** imagined latent and the encoded goal (`alpha` weights the proprio term). Success is decided by the real env
  after executing the planned actions (`env.eval_state`; Push-T: T-block position error < 20 px and angle < π/9).
- Outputs in `hydra.run.dir` (`plan_outputs/...` by default; `scripts/upstream.py` redirects to `$RSWM_OUTPUT_DIR/plan_outputs/`):
  `logs.json` (one line per MPC iteration + `final_eval/success_rate`), `plan_targets.pkl`, `output_final.png` / `.mp4`.
- Envs: Push-T = pymunk/pygame (`env/pusht`), Wall = numpy/torch (`env/wall`), PointMaze = mujoco-py via d4rl's `MazeEnv`
  (`env/pointmaze`) — the only one that needs a compiled dependency.

## 6. Key config knobs (our `configs/train.yaml` copies the upstream values)

| key | default | meaning |
|---|---|---|
| `num_hist` / `num_pred` | 3 / 1 | context frames / predicted frames (only 1 supported) |
| `frameskip` | 5 | raw env steps per world-model step; actions are concatenated |
| `img_size` | 224 | must be a multiple of 224 (decoder stride 16 → 14 patches of 14 px) |
| `concat_dim` | 1 | 1 = concat proprio/action embeddings to every patch's feature dim; 0 = extra tokens |
| `action_emb_dim`, `proprio_emb_dim` | 10, 10 | embedding sizes → predictor dim 384 + 20 |
| `num_action_repeat`, `num_proprio_repeat` | 1, 1 | tile the embeddings to give them more weight |
| `model.train_encoder/predictor/decoder` | F / T / T | which parts get gradients |
| `has_decoder` | True | set False to skip the decoder (faster; no pixel metrics) |
| `training.*` | see §4 | seed, epochs, batch_size, LRs, save/plot frequency |
| `env.dataset.n_rollout` | null | truncate to the first n trajectories (smoke tests) |
| `env.num_workers` | 16 | dataloader workers (Push-T decodes mp4 in workers; keep high) |
| `plan_settings.plan_cfg_path` | null | upstream's in-training SLURM planning jobs; keep null |

## 7. Phase 0 reproduction log

Machine: WSL2 Ubuntu 24.04, RTX 5090 32 GB, driver 591.44, torch 2.9.1+cu128, env from `environment.yaml` / `requirements.txt`.
Datasets + author checkpoints via `scripts/download_data.sh` (~100 GB on disk after extraction).

### 7.1 Vanilla training (PointMaze subset)
| run | cmd | result |
|---|---|---|
| smoke test (ours) | `python -m rswm.train experiment=smoke_test` (40 rollouts, 1 epoch, batch 16) | ~90 s, train loss 2.3176 / val 2.0187, ckpt 361 MB → `outputs/smoke_test/2026-11-08_03-22-38/` |
| unmodified upstream | `python scripts/upstream.py train env=point_maze env.dataset.n_rollout=40 training.epochs=1 training.batch_size=16` | loss 2.3178 / 2.0187 → `outputs/upstream/outputs/2026-11-08/03-26-42/` |

Identical losses confirm the Hydra search-path plugin + compat shims do not change upstream behaviour.

### 7.2 Planning with author checkpoints (`scripts/upstream.py plan`)
Common: n_evals=50, goal_H=5, CEM 300 samples / topk 30 / 30 opt_steps, `WANDB_MODE=offline`, `SDL_VIDEODRIVER=dummy`.

| env | paper | ours | MPC iters | wall-clock | notes |
|---|---|---|---|---|---|
| Push-T (`plan_pusht.yaml`, goal_source=dset) | 0.90 | **0.90** (iter 0), **0.92** (iter 1) | stopped manually in iter 2 | ~47 min / iter (93 s per CEM step, GPU 99 %, 30.5 GB) | upstream `max_iter: null` loops until all 50 succeed → may never terminate; cap it |
| Wall (`plan_wall.yaml`, goal_source=random_state, opt_steps=10) | 0.96 | **0.92** after 3 MPC iters (iter 0 / 1 / 2 cumulative: 0.56 / 0.90 / 0.92) | `planner.max_iter=3` | 18 min total (~35 s per CEM step, GPU ~11 GB) | 4/50 goals never reached in 3 iters; upstream default is unbounded |
| PointMaze (`plan_point_maze.yaml`, goal_source=random_state, opt_steps=10) | 0.98 | **1.00** (iter 0 / 1 cumulative: 0.88 / 1.00; loop ends when all succeed) | `planner.max_iter=3` (2 used) | 39 min (~110 s per CEM step incl. serial rendering of 50 envs, GPU 29 GB) | mujoco-py via `scripts/setup_mujoco.sh`; `RSWM_SERIAL_VENV=1` (see dino_wm_patches.md) |

Outputs land in `outputs/plan_outputs/<timestamp>_<model>_gHcfg/` (plan_<iter>_output_<step>.png, plan_targets.pkl, wandb/).

### 7.3 Push-T training throughput (RTX 5090 32 GB, data on F: via drvfs)
| config | s/it | GPU mem | notes |
|---|---|---|---|
| upstream batch 32, 16 workers | 4.7 s/it, then `CUDA error: misaligned address` at it 600 | 31.8 GB (full) | 16 decord workers also OOM-killed the 30 GB WSL VM once |
| batch 32, 8 workers | **30 s/it** | 32.1 GB (full) | allocator thrashing; `expandable_segments:True` → hard OOM |
| **batch 16, 8 workers** | **0.36 s/it** (2.8 it/s) | 21 GB | clean; 1 epoch on 100 rollouts = 5 min incl. val + ckpt (loss 1.7098 / 1.3095); `configs/experiment/local_5090.yaml` |
| dataloader alone, 8 workers | 0.58 s/batch(32) from F:, 0.64 from ext4 | – | decoding, not the drive, is the loader cost |

Dataset size: 1000 rollouts → 105 323 training slices (num_hist 3 + num_pred 1, frameskip 5); the full train split
(0.9 × 18 685 rollouts) is ≈1.77 M slices → ≈110 k iterations/epoch at batch 16 → **≈11 h per epoch** locally.
Upstream trains 100 epochs on H100s, so local Push-T runs must use `env.dataset.n_rollout` subsets / few epochs,
and the A6000 (48 GB) should take batch 32.

### 7.4 A6000 server (wnlab-asimov2, 2026-11-08)
Node: 8× RTX A6000 48 GB (sm_86), driver 580.178.04 / CUDA 13.0, Ubuntu 24.04, 255 cores, 1 TB RAM, no sudo,
no conda, no SLURM, shared with other users (GPUs 0/1/3 busy at the time; **GPU 2 has faulty VRAM**, see README).
Environment: `scripts/setup_env.sh` → uv-managed CPython 3.10 in `./.venv` + the locked `requirements.txt`;
torch 2.9.1+cu128 / torchvision 0.24.1+cu128 see all 8 GPUs. mujoco-py via `scripts/setup_mujoco.sh`
(GL/EGL packages in a separate micromamba env `rswm-gl`; EGL render test passes; NVIDIA libs in
`/usr/lib/x86_64-linux-gnu` instead of `/usr/lib/nvidia`). Data: `scripts/download_data.sh` into the repo
(`/home` is a 2.5 TB share; ZFS-style compression makes `du` report ~2 GB for PointMaze instead of 29 GB).

| run | cmd | result |
|---|---|---|
| pytest (stubs and real mujoco-py) | `RSWM_FORCE_MUJOCO_STUB=1 python -m pytest -q` and `source scripts/mujoco_env.sh; python -m pytest -q` | 5 passed both ways |
| smoke test | `CUDA_VISIBLE_DEVICES=4 python -m rswm.train experiment=smoke_test` | 4 min 13 s (183 it × 1.01 s/it + 27 s val), train 2.3192 / val 2.0189 (5090: 2.3176 / 2.0187) → `outputs/smoke_test/2026-11-08_21-22-22/` |
| Push-T throughput, batch 32, 16 workers | `python -m rswm.train env=pusht env.dataset.n_rollout=1000 training.epochs=1 tag=_tput` | **1.0 s/it** (1.02 it/s), 36 GB, GPU 99 %; 3292 it = **55 min 10 s** per epoch on 1000 rollouts; then **OOM in validation** (val it 3/67, 44 GB allocated): upstream `Trainer.val` runs the model with autograd enabled → patch #6 in dino_wm_patches.md (`RswmTrainer.val` under `torch.no_grad()`) |
| Push-T 100 rollouts, batch 32 (with patch #6) | `python -m rswm.train env=pusht env.dataset.n_rollout=100 training.epochs=1 tag=_e1_b32` | 282 it × 1.0 s/it = 5 min 02 s train + 55 s val (1.2 it/s, no OOM) + ckpt; train 2.0128 / val 1.7350 → `outputs/pusht/e0_dino/t0_onestep/0_e1_b32/` |

Throughput: 32 samples/s at batch 32 (5090: 44 samples/s at batch 16, §7.3), i.e. the A6000 is ~1.4× slower per sample and
GPU-bound (99 % with 16 workers). Full Push-T train split (≈1.77 M slices → ≈55 k it at batch 32) ≈ **15.5 h per epoch**,
so 100 upstream epochs are out of reach on one A6000; budget runs by rollout subset / epoch count (PROJECT_BRIEF §9).
Upstream's 100-epoch H100 schedule is the reference, not a target.

| run | cmd | result |
|---|---|---|
| PointMaze planning, upstream subprocess envs (no `RSWM_SERIAL_VENV`) | `source scripts/mujoco_env.sh; CUDA_VISIBLE_DEVICES=5 SDL_VIDEODRIVER=dummy WANDB_MODE=offline python scripts/upstream.py plan --config-name plan_point_maze.yaml model_name=point_maze planner.max_iter=3` | cumulative success after MPC iter 0 / 1 / 2 = 0.86 / 0.96 / **1.00** (paper 0.98; 5090: 0.88 / 1.00); 50 EGL subprocess envs work on the server (no WSL deadlock); 2 h 05 min for 3 iterations (5090 + serial envs: 39 min for 2), GPU ~35 GB; then **CUDA OOM in the final `eval_actions` → `decode_obs`** (7.2 GiB contiguous block, 6.1 GiB reserved-but-fragmented) after the 1.00 was logged → re-run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: same numbers, completes in 2 h 10 min (flag now default in `scripts/upstream.py`) |
