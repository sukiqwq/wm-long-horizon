# Deviations from vanilla dino_wm

dino_wm is a git submodule pinned at `0a9492fa` and is **never edited in place**. Everything
below lives in `rswm/compat.py` (or env vars) and is applied by every rswm entry point.

| # | What | Why | Where |
|---|---|---|---|
| 1 | `sys.path.insert(0, third_party/dino_wm)` | dino_wm uses top-level module names (`models`, `datasets`, `env`, `utils`, `planning`, `metrics`, `train`) | `compat.add_upstream_to_path` |
| 2 | `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` | dino_wm checkpoints pickle whole `nn.Module`s; torch ≥ 2.6 defaults `torch.load(weights_only=True)` and refuses them | `compat.set_torch_load_compat`, `.env.example` |
| 3 | stub `mujoco_py` / `d4rl` modules when not installed | `import env` registers all gym envs and imports PointMaze → `gym.envs.mujoco` → `mujoco_py` at import time, even for Push-T / Wall. Stubs only make the import succeed; PointMaze *planning* still needs real mujoco-py | `compat.install_mujoco_stubs` |
| 4 | `DATASET_DIR` is set from `RSWM_DATA_DIR` | dino_wm `conf/env/*.yaml` interpolate `${oc.env:DATASET_DIR}` | `paths.export_env_defaults` |
| 5 | Hydra search-path plugin appends `third_party/dino_wm/conf` | reuse upstream config groups without copying them; `hydra.job.chdir=true` restores the cwd behaviour the upstream Trainer relies on (Hydra ≥ 1.2 defaults to no chdir) | `hydra_plugins/rswm_searchpath`, `configs/train.yaml` |
| 6 | `Trainer.val` wrapped in `torch.no_grad()` (subclass `RswmTrainer`) | upstream validates with autograd enabled; at batch 32 the decoder's graph OOMs a 48 GB A6000 right after the training epoch (val it 3/67, 44 GB allocated). No backward happens in `val`, so results are unchanged | `rswm/train.py` |
| 7 | `RswmTrainer` (T1/T2/T3): `cfg.num_pred` is set to K while upstream `__init__` builds datasets + model, then reset to 1 (`model.num_pred = 1`, `hydra.yaml` re-written) | dino_wm sizes a training slice as `num_hist + num_pred` frames; unroll objectives need `num_hist + K`. The model stays a one-step predictor for plan.py / eval. `train`/`val` are replaced for these objectives (loss from `rswm.objectives.compute_loss`, same optimiser steps, upstream `openloop_rollout` kept; no sample plots) | `rswm/train.py` |
| 8 | E2 (`encoder=e2_dino_ctrl`, `rswm/models/e2_dino_ctrl.py`): DINOv2 wrapped in a module with a zero-initialised bypass; `model.train_encoder=true` so upstream builds `encoder_optimizer` (Adam, `training.encoder_lr`) over the module and pickles it into the checkpoints. The residual penalty is added in `rswm.objectives.compute_loss`; T0 on a trainable encoder therefore runs through `RswmTrainer`'s loop (`objectives.t0_onestep`, same loss as upstream `forward`) instead of the upstream loop. `encoder=e2_frozen` (`rswm/models/e2_frozen.py`) re-loads a saved E2 encoder frozen (transfer test). | let the long-horizon objectives shape the representation without touching DINOv2's weights (notes/e2_design.md) | `rswm/models/`, `configs/encoder/e2_*.yaml`, `rswm/objectives/__init__.py`, `rswm/train.py` |

## mujoco-py (site-packages, not the submodule)
`scripts/setup_mujoco.sh` patches `mujoco_py/builder.py` (backup `builder.py.orig`) so that
(a) `MUJOCO_PY_FORCE_GPU=1` selects the EGL builder even when `/usr/lib/nvidia` is absent and
(b) `MUJOCO_PY_NVIDIA_LIB_DIR` overrides the NVIDIA lib dir lookup (WSL2 keeps it in `/usr/lib/wsl/lib`).
mujoco-py's CPU (OSMesa) builder cannot compile against mesa ≥ 24 from conda-forge, hence EGL.
Runtime env vars live in `scripts/mujoco_env.sh`. Nothing in `third_party/dino_wm` is touched.

## Serial eval envs for planning (`RSWM_SERIAL_VENV=1`, `rswm/serial_venv.py`)
Upstream `plan.py` hard-codes `SubprocVectorEnv` (one process per eval env) and only `SubprocEnvWorker`
implements rollout/prepare/sample_random_init_goal_states/eval_state/update_env. With 50 mujoco-py EGL
contexts on WSL2 every worker deadlocks in `dxgkio_wait_sync_obj`. `scripts/upstream.py plan` swaps
`env.venv.SubprocVectorEnv` for `rswm.serial_venv.SerialVectorEnv` (same API, same process) when
`RSWM_SERIAL_VENV=1`. Results are identical (same env code, deterministic seeds); only wall-clock differs.

## 9. Decoder loss in the rswm loop includes `decoder_loss_pred` (found 2026-11-13 by the K = 1 twin check)
`VWorldModel.forward` computes `decoder_loss_pred` (reconstruction of the detached one-step prediction) but adds
only `decoder_loss_reconstructed` to the total loss. `rswm.objectives.common.decoder_losses` returns the sum of both,
so every rswm-loop run (T1, T2, T2-v2, T3, all E2 runs, and T0 through `t0_onestep`) trains the decoder additionally
on predicted latents. Both terms use detached latents → predictor, action/proprio encoders and every latent-space
metric (latent MSE, probe, action sensitivity, divergence) are unaffected; only the decoder (pixel PSNR / LPIPS)
differs from an upstream-loop run. Not changed, so that the runs stay comparable; the diagnostic
`scripts/diag/unroll_k1_vs_t0.py` verifies that the rswm total equals the upstream total plus this term.

## 10. Step-budget training loop shared by E0 and E2 (`rswm/train.py`, 2026-11-17, main experiment E0-T0 vs E2-T0)
With `training.max_steps` set, `RswmTrainer` runs EVERY objective — including E0+T0, which so far used the unmodified upstream
loop — through its own `_train_objective` loop (loss from `rswm.objectives.t0_onestep`, i.e. upstream's z-loss + both decoder
terms, patch #9), so that E0 and E2 share one loop, one loss definition and one batch sequence. Additions, all in the subclass
(upstream `train.py` untouched): (a) stop after `max_steps` optimiser steps inside the epoch and save
`checkpoints/model_step{N}.pth` (+ `model_latest.pth`, payload = upstream's + `global_step`) at `training.save_at_steps`, each
followed by the valid-split monitor (`checkpoints/monitor_step{N}.json`); (b) `training.data_seed`: upstream permutes the
training slices with numpy's global RNG at dataset construction (`TrajSlicerDataset`, DataLoader `shuffle=False`), we re-permute
them from a sorted canonical order with `np.random.default_rng(data_seed)` so the batch order depends only on the data and that
seed; (c) `training.dump_batch_hashes`: `batch_hashes.json` with the sha1 of each batch's slice triples and state tensor plus the
initial-weight hashes of predictor / decoder / action & proprio encoders (run-to-run identity check); (d) throughput / ETA log
every `log_every_steps`. Companion change in our E2 encoder (`rswm/models/e2_dino_ctrl.py`): the zero-initialised `W_zero`
linear is created under `torch.random.fork_rng`, so constructing E2 consumes no global RNG and predictor / decoder initial
weights are bit-identical between E0 and E2 for the same seed. Upstream `run()` still calls `val()` + `save_ckpt()`
(`model_1.pth`) after the truncated epoch; `training.epochs` must be 1.
- 2026-11-19 (2×2, E0/E2 × T0/T3 at one epoch): step checkpoints now also carry the RNG states (`ckpt["rng"]`: torch CPU, all CUDA
  devices, numpy, python `random`), captured AFTER the checkpoint monitor so that they are the states the next training step uses;
  `load_ckpt` keeps them and `_train_objective` restores them right before the first resumed batch (after the DataLoader iterator
  has drawn its worker base seed). With this, dropout masks and the T3 input noise (`torch.randn_like`, CUDA RNG) continue
  bitwise-identically after a resume; verified by "200 straight vs 100 + 100" with bitwise-equal predictor weights (experiments.md
  2026-11-19). Checkpoints written before this change (the T0 pair) have no `rng` key and resume with fresh RNG streams.

## 10b. Predictor-side LoRA by instance patching (2026-11-23, exp/visual-bench-predft)
`rswm/models/predictor_lora.py` adapts the frozen official PushT predictor (`rswm.pilot.Dynamics.f`, upstream
`models.vit.ViTPredictor`) without editing `third_party/dino_wm`: on the model INSTANCE every attention block's fused
`to_qkv` linear is replaced by `PredictorQVLoRA` (frozen copy of the linear + rank-4 LoRA on the Q and V thirds, K unchanged,
B initialised to zero so the output is identical at initialisation) and the affine parameters of every `nn.LayerNorm` in
`f` are unfrozen; all other parameters stay frozen. `rswm.eval.fast_attention.install` (SDPA inference path) calls
`self.to_qkv`, so it works unchanged on the patched instance. Used by the predft / joint arms of visual_bench.
