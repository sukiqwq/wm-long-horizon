"""Training objectives T1–T4 (PROJECT_BRIEF §4; T2-v2 and T4 added 2026-11-11). T0 is dino_wm's own forward pass (rswm/train.py).

    compute_loss(model, obs, act, cfg, train=True, t_epoch=None) -> (loss, components: dict[str, Tensor])

selected by cfg.objective.name; `window_frames(cfg)` tells the trainer how many frames a training
slice needs (num_hist + 1 for one-step objectives, num_hist + K for unroll objectives)."""
from __future__ import annotations

from rswm.objectives import t1_unroll, t2_consistency, t2v2_consistency, t3_perturb, t4_noise_consistency

OBJECTIVES = {
    "t1_unroll": t1_unroll.compute_loss,
    "t2_consistency": t2_consistency.compute_loss,
    "t2v2_consistency": t2v2_consistency.compute_loss,
    "t3_perturb": t3_perturb.compute_loss,
    "t4_noise_consistency": t4_noise_consistency.compute_loss,
}
UNROLL_OBJECTIVES = ("t1_unroll", "t2_consistency", "t2v2_consistency", "t4_noise_consistency")
CONSISTENCY_OBJECTIVES = ("t2_consistency", "t2v2_consistency", "t4_noise_consistency")


def is_upstream(cfg) -> bool:
    return cfg.objective.name == "t0_onestep"


def window_pred_frames(cfg) -> int:
    """frames after the context in a training slice (= dino_wm's num_pred for the dataset slicer)."""
    return int(cfg.objective.get("K", 1)) if cfg.objective.name in UNROLL_OBJECTIVES else 1


def compute_loss(model, obs, act, cfg, train: bool = True, t_epoch=None):
    """t_epoch: continuous training time (epoch - 1 + batch fraction; validation: epoch) for scheduled
    objectives (T2-v2 / T4 consistency warm-up); ignored by the others."""
    name = cfg.objective.name
    if name not in OBJECTIVES:
        raise KeyError(f"unknown objective {name!r}; known: {sorted(OBJECTIVES)} (+ t0_onestep = upstream)")
    return OBJECTIVES[name](model, obs, act, cfg, train, t_epoch=t_epoch)
