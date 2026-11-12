# Interface conventions (agree here before splitting work)

Status: **draft from Phase 0** — edit freely, then both of us commit to it.

## Latents (inherited from dino_wm, do not change)
- Image obs: `obs["visual"]` float tensor `(B, T, 3, 224, 224)` in **[-1, 1]** (dino_wm's
  `default_transform` = Resize + CenterCrop + Normalize(0.5, 0.5); corrected 2026-11-09). The decoder is trained
  against these normalised images, so pixel metrics map both sides back to [0, 1] with `(x + 1) / 2`
  (`rswm.eval.rollout.to_unit`). `obs["proprio"]` `(B, T, P)` z-scored.
- Encoder output `z_visual`: `(B, T, N, E)` with `N = 196` patches (14×14 grid for 224 px
  input, DINOv2 ViT-S/14) and `E = 384`. E1 must produce the same `(N, E)` shape (E1 cut; E2 = `rswm/models/e2_dino_ctrl.py` keeps it: z = z_dino + Δ, same (N, E) = (256, 384)).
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

## Evaluation set and horizons (rswm/eval/rollout.py, configs/eval.yaml)
- Horizons are **model steps**; one step = `frameskip` (= 5) raw env steps. Push-T trajectories are 49–246 raw
  steps, so the longest possible rollout is ≈ 45 steps; the brief's "100 / 200" are raw steps → 20 / 40 model steps.
  Default: context `num_hist` = 3 frames + `horizon` = 40 steps (= 200 raw steps), summary horizons 1/5/10/20/40.
- Push-T eval set `split=train min_index=1000`: the first `n_traj` = 50 train rollouts with index ≥ 1000 and
  ≥ 211 raw steps (202 qualify; indices start at 2929). They are never seen by our models (`pusht_budget` trains
  on rollouts 0–999) but **are training data of the authors' checkpoint**; the only clean held-out set for that
  checkpoint is `split=valid` (21 trajectories, ≤ 167 raw steps → `horizon` ≤ 31).
- Wall: `split=valid` (10 % random split, seed 42 inside dino_wm), trajectories are 50 raw steps → horizon ≤ 9.
- Action sensitivity pairs trajectory i with trajectory i-1 of the eval set (same context actions, foreign
  future actions) and normalises by the distance between the two trajectories' real latents.
- Outputs per run: `<run_dir>/eval/<split>_h<H>_n<n>_e<epoch>/{metrics.json, curves.npz, latents.pt, qualitative.png}`.
- State probe (`rswm.eval.probe`): one probe per encoder (E0 → `outputs/probes/pusht_e0/probe.pt`), spatial-softmax keypoint
  read-out fitted on real-frame latents of trajectories spread over the dataset (eval indices excluded). `apply` adds
  `state_pos` / `state_angle` (+ `_floor` on true latents) to an eval dir; units: Push-T 512-px world frame, radians.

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
Images for pixel metrics are `(B, T, 3, H, W)` in [0, 1]; step index 0 is the first predicted frame; `divergence_step`
is 1-based and returns T + 1 for "never". Outputs are saved as JSON (`metrics.json`: `{metric: {horizon: {mean, std, n}}}`)
plus `curves.npz` with the per-trajectory `(n_traj, T)` curves (so cross-run thresholds can be recomputed later).

## Objectives (rswm/objectives, Phase 2)
`compute_loss(model, obs, act, cfg) -> (loss, components: dict[str, Tensor])`, one module per Tx;
selected by `objective.name` from configs/objective/*.yaml. All take the same batch format as
dino_wm's `VWorldModel.forward` but with `num_frames = num_hist + K` frames per slice.
