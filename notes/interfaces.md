# Interface conventions (agree here before splitting work)

Status: **draft from Phase 0** — edit freely, then both of us commit to it.

## Latents (inherited from dino_wm, do not change)
- Image obs: `obs["visual"]` float tensor `(B, T, 3, 224, 224)` in **[0, 1]** (dino_wm's
  `default_transform` only resizes; no mean/std normalisation). `obs["proprio"]` `(B, T, P)` z-scored.
- Encoder output `z_visual`: `(B, T, N, E)` with `N = 196` patches (14×14 grid for 224 px
  input, DINOv2 ViT-S/14) and `E = 384`. E1 must produce the same `(N, E)` shape.
- Predictor token = concat along the feature dim (`concat_dim=1`):
  `[z_visual (384) | proprio_emb (10) | action_emb (10)]` → `D = 404`, tiled over all N patches.
  `VWorldModel.separate_emb(z)` splits it back.
- `VWorldModel.rollout(obs_0, act)` → `(z_obses, z)`; `z_obses["visual"]` is `(B, T_ctx + T_act + 1, N, E)`,
  i.e. context frames (encoded, not predicted) followed by one prediction per action chunk.
  Actions passed to the world model are already frame-skipped and concatenated: `(B, T, frameskip * action_dim)`.

## Checkpoints
- dino_wm layout: `<run_dir>/checkpoints/model_{epoch}.pth` and `model_latest.pth`, a dict of
  **whole modules** `{encoder?, predictor, decoder, action_encoder, proprio_encoder, epoch, *_optimizer}`;
  `<run_dir>/hydra.yaml` is the resolved train config (needed to rebuild the model).
- Our run dir: `$RSWM_OUTPUT_DIR/<env>/<encoder_tag>/<objective.name>/<seed>/`.
- Loader to share: `rswm.eval.rollout.load_world_model(run_dir, epoch="latest") -> VWorldModel` (Phase 1).

## Metrics (rswm/eval/metrics.py, Phase 1)
Every metric is a pure function on tensors, returns per-trajectory values so mean±std is done by the caller:
```python
latent_err(z_pred, z_true, kind="mse"|"cos") -> (B, T)
divergence_step(err_curve: (B, T), tau) -> (B,)
psnr(img_pred, img_true) -> (B, T);  ssim(...) -> (B, T);  lpips(..., net="alex") -> (B, T)
rollout_psnr_gain(img_pred, img_true, img_last_ctx) -> (B, T)
state_err(state_pred, state_true) -> dict(pos=(B, T), angle=(B, T))
action_sensitivity(z_a, z_a_prime, z_true_a, z_true_a_prime) -> (B, T)
```
Images for pixel metrics are `(B, T, 3, H, W)` in [0, 1]. Outputs are saved as JSON
(`metrics.json`: `{metric: {horizon: {mean, std, n}}}`) plus `curves.npz`.

## Objectives (rswm/objectives, Phase 2)
`compute_loss(model, obs, act, cfg) -> (loss, components: dict[str, Tensor])`, one module per Tx;
selected by `objective.name` from configs/objective/*.yaml. All take the same batch format as
dino_wm's `VWorldModel.forward` but with `num_frames = num_hist + K` frames per slice.
