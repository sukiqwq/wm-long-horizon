"""Training objectives T1–T3 (PROJECT_BRIEF §4). T0 is dino_wm's own forward pass (rswm/train.py).

    compute_loss(model, obs, act, cfg, train=True) -> (loss, components: dict[str, Tensor])

selected by cfg.objective.name; `window_frames(cfg)` tells the trainer how many frames a training
slice needs (num_hist + 1 for one-step objectives, num_hist + K for unroll objectives)."""
from __future__ import annotations

from rswm.objectives import t1_unroll, t2_consistency, t3_perturb

OBJECTIVES = {
    "t1_unroll": t1_unroll.compute_loss,
    "t2_consistency": t2_consistency.compute_loss,
    "t3_perturb": t3_perturb.compute_loss,
}


def is_upstream(cfg) -> bool:
    return cfg.objective.name == "t0_onestep"


def window_pred_frames(cfg) -> int:
    """frames after the context in a training slice (= dino_wm's num_pred for the dataset slicer)."""
    return int(cfg.objective.get("K", 1)) if cfg.objective.name in ("t1_unroll", "t2_consistency") else 1


def compute_loss(model, obs, act, cfg, train: bool = True):
    name = cfg.objective.name
    if name not in OBJECTIVES:
        raise KeyError(f"unknown objective {name!r}; known: {sorted(OBJECTIVES)} (+ t0_onestep = upstream)")
    return OBJECTIVES[name](model, obs, act, cfg, train)
