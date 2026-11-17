# Presentation outline (progress talk, before 2026-11-18; data cut-off 2026-11-17 12:00 UTC)

Storyline (user, 2026-11-13): **H1 → multi-step / consistency collapse + diagnosis → noise works → E2+T3 and
collapse-free multi-step training as the next step.** Every number is the epoch-10 compact table
(notes/presentation_data.md); figures in outputs/figures/presentation/.

## 1. Research question (1 slide)
- Latent world models (DINO-WM: frozen DINOv2 patch latents + ViT predictor, one-step teacher forcing) are rolled out
  autoregressively for planning, but trained one step at a time → exposure bias / error accumulation.
- RQ: can a training objective (multi-step unroll, overlap consistency, input noise) or a trainable representation
  (E2) reduce long-horizon error accumulation, under a fixed budget (Push-T, 1000 rollouts × 10 epochs)?
- Metrics: probe position error at h20 (px), action sensitivity at h20, divergence step (c = 5, τ from T0).

## 2. H1 — error accumulation exists and is budget-dependent (fig1)
- E0+T0 (3 seeds): h20 78 ± 30 px vs authors' model 12 px; latent MSE reaches the "repeat last frame" level by step ≈ 10.
- Our T0 is under-trained relative to the authors (10 epochs on 1000 rollouts vs 100 epochs on all data): every later
  comparison is relative under the same budget.

## 3. Multi-step and consistency objectives collapse (fig2, fig4-left, diag_unroll)
- T1 (K = 10 unroll): h20 104 px (worse than T0), action sensitivity 0.088, h1 position 31.6 px = 3.8 × T0 → H2 不成立.
- T2 (unroll + overlap consistency, 3 seeds): 144 ± 4 px, action sensitivity 0.007 → H3 成立 (collapse).
- Diagnosis (diag_unroll.png + unit test + K = 1 twin run): the unroll implementation reproduces T0 at K = 1 and
  the actions / targets are aligned (unit test), so the collapse is a property of the objective, not a bug:
  the step-1 loss of T1 is ≈ 1.8 × T0's one-step loss at epoch 10 and the steps 2–10 loss sits at the level of the
  "repeat last frame" baseline → the multi-step MSE target on an uncertain long-horizon future converges to a mean
  prediction, which shows up as action insensitivity.
- T2-v2 (λ 0.1, warm-up, consistency only on late steps): per-epoch monitor (fig4-right) — pending / epoch-3 result.

## 4. Noise injection works (fig2)
- T3 (Gaussian input noise 0.1 × latent std, one seed): h20 45 px (T0 78 ± 30), action sensitivity 0.17, divergence
  c=10 16.6 (T0 11.9). One seed — flagged as suggestive, not significant.

## 5. Trainable representation E2 (fig3, fig5) — status at the cut-off
- E2 = frozen DINOv2 + ControlNet-style zero-init bypass (3 blocks), residual penalty ρ = 1; r = ‖Δ‖/‖z_dino‖ reported.
- E2+T0 s0 (H5): does a trainable representation alone change error accumulation? (+ residual < 10 %).
- E2+T3 s0 (H7, chosen by the T1 gate): noise objective on a trainable representation; transfer test (frozen E2+T3
  encoder + fresh T0 predictor) → is the representation itself better (H6b)?
- E2+T2-v2 or E2+T3 on GPU 5 (T2-v2 gate), transfer test: H6 (core) if it finishes before the cut-off, else pending.

## 6. Why continue / next steps (1 slide)
- Established: error accumulation (H1); naive multi-step / consistency objectives collapse on a frozen representation
  (H2, H3) for a diagnosable reason; noise injection is the one objective that helps (T3).
- Next: (a) E2+T3 — noise objective with a trainable representation; (b) collapse-free multi-step training: unroll
  loss that keeps the one-step term dominant / schedules K / discounts late steps, consistency only where the
  future is predictable (T2-v2 is the first attempt); (c) more seeds for T3; (d) planning success rate T0 vs best.

## Figure map
| fig | file | section |
|---|---|---|
| 1 | fig1_error_accumulation.png | 2 |
| 2 | fig2_bars_h20.png | 3, 4 |
| diag | diag_unroll.png | 3 |
| 3 | fig3_e2_residual.png (pending E2+T0) | 5 |
| 4 | fig4_e2_t1_and_t2v2.png | 3, 5 |
| 5 | fig5_transfer.png (pending transfer test) | 5 |
- fig6_action_sens_horizon.png（§5 补充）：动作敏感度随 horizon，E0+T0 vs E2+T0 各 3 seeds，held-out 与 valid 两版——说明 held-out 的 h20 动作敏感度不能区分二者。
