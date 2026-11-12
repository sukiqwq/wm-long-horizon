"""Training objectives T0–T3 + T2-v2 (PROJECT_BRIEF §4; T2-v2 added 2026-11-11, E2 support 2026-11-12).
E0+T0 runs dino_wm's own forward pass / loop (rswm/train.py); every other combination goes through compute_loss.

    compute_loss(model, obs, act, cfg, train=True, t_epoch=None) -> (loss, components: dict[str, Tensor])

selected by cfg.objective.name; `window_frames(cfg)` tells the trainer how many frames a training
slice needs (num_hist + 1 for one-step objectives, num_hist + K for unroll objectives)."""
from __future__ import annotations

from rswm.objectives import t0_onestep, t1_unroll, t2_consistency, t2v2_consistency, t3_perturb

OBJECTIVES = {
    "t0_onestep": t0_onestep.compute_loss,
    "t1_unroll": t1_unroll.compute_loss,
    "t2_consistency": t2_consistency.compute_loss,
    "t2v2_consistency": t2v2_consistency.compute_loss,
    "t3_perturb": t3_perturb.compute_loss,
}
UNROLL_OBJECTIVES = ("t1_unroll", "t2_consistency", "t2v2_consistency")
CONSISTENCY_OBJECTIVES = ("t2_consistency", "t2v2_consistency")


def is_upstream(cfg) -> bool:
    """E0+T0 = the unmodified upstream loop. A trainable encoder (E2, model.train_encoder) needs the residual
    penalty and the monitor of the rswm loop, so T0 then runs through t0_onestep.compute_loss (same loss)."""
    model_cfg = cfg.get("model") or {}
    return cfg.objective.name == "t0_onestep" and not bool(model_cfg.get("train_encoder", False))


def window_pred_frames(cfg) -> int:
    """frames after the context in a training slice (= dino_wm's num_pred for the dataset slicer)."""
    return int(cfg.objective.get("K", 1)) if cfg.objective.name in UNROLL_OBJECTIVES else 1


def compute_loss(model, obs, act, cfg, train: bool = True, t_epoch=None):
    """t_epoch: continuous training time (epoch - 1 + batch fraction; validation: epoch) for scheduled
    objectives (T2-v2 consistency warm-up); ignored by the others."""
    name = cfg.objective.name
    if name not in OBJECTIVES:
        raise KeyError(f"unknown objective {name!r}; known: {sorted(OBJECTIVES)}")
    loss, comps = OBJECTIVES[name](model, obs, act, cfg, train, t_epoch=t_epoch)
    return add_residual_penalty(model, loss, comps)


def add_residual_penalty(model, loss, comps):
    """E2 (rswm/models/e2_dino_ctrl.py): + rho * mean(Δ²)/mean(z_dino²) of this batch's encode; logs the penalty
    and the relative residual norm ‖Δ‖/‖z_dino‖. No-op for encoders without `residual_penalty` (E0, frozen E2)."""
    enc = getattr(model, "encoder", None)
    if enc is None or not callable(getattr(enc, "residual_penalty", None)):
        return loss, comps
    pen = enc.residual_penalty()
    loss = loss + pen
    comps = dict(comps)
    comps["residual_penalty"] = pen.detach()
    comps["rel_residual"] = enc.last_rel_residual.detach().clone()
    comps["loss"] = loss.detach()
    return loss, comps
