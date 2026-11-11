"""T1: multi-step unroll. From the real context, roll the predictor out K steps feeding its own
predictions back (with the real actions) and penalise every step: Σ_k w_k · d(ẑ_{t+k}, z_{t+k}).
cfg.objective: K (int), weights ("uniform" | "decay"), decay (float, w_k = decay^k), detach_every (int | null),
checkpoint (bool: activation checkpointing of each predictor call; keeps full BPTT at ~1/K of the memory)."""
from __future__ import annotations

from typing import Dict, Tuple

import torch

from rswm.objectives.common import decoder_losses, emb_loss_components, unroll


def step_weights(K: int, kind: str = "uniform", decay: float = 0.9, device=None) -> torch.Tensor:
    if kind == "uniform":
        w = torch.ones(K, device=device)
    elif kind == "decay":
        w = decay ** torch.arange(K, device=device, dtype=torch.float32)
    else:
        raise ValueError(f"unknown weights {kind!r}")
    return w / w.sum()


def unroll_loss(model, z: torch.Tensor, act: torch.Tensor, K: int, weights: torch.Tensor, detach_every=None, prefix: str = "", checkpoint: bool = False,
                z_ctx: torch.Tensor | None = None):
    """Weighted sum over the K unroll steps of dino_wm's z_loss between the predictor output of step k
    (frames k+1 .. k+num_hist, the last of which is the fully autoregressive one) and the real latents."""
    H = model.num_hist
    preds = unroll(model, z, act, 0, K, detach_every, checkpoint, z_ctx=z_ctx)
    comps: Dict[str, torch.Tensor] = {}
    total = torch.zeros((), device=z.device)
    for k, z_pred in enumerate(preds):
        tgt = z[:, k + 1 : k + 1 + H]
        loss_k, c = emb_loss_components(model, z_pred, tgt, prefix=f"{prefix}step{k + 1}_")
        comps[f"{prefix}unroll_loss_step{k + 1}"] = c[f"{prefix}step{k + 1}_z_loss"]
        if k == 0:  # same quantities as T0's one-step loss, for comparability across objectives
            comps.update({f"{prefix}z_loss": c[f"{prefix}step1_z_loss"], f"{prefix}z_visual_loss": c[f"{prefix}step1_z_visual_loss"],
                          f"{prefix}z_proprio_loss": c[f"{prefix}step1_z_proprio_loss"]})
        total = total + weights[k] * loss_k
    comps[f"{prefix}unroll_loss"] = total
    return total, comps, preds


def compute_loss(model, obs, act, cfg, train: bool = True, t_epoch: float | None = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    o = cfg.objective
    z = model.encode(obs, act)
    w = step_weights(int(o.K), o.get("weights", "uniform"), float(o.get("decay", 0.9)), z.device)
    loss, comps, preds = unroll_loss(model, z, act, int(o.K), w, o.get("detach_every"), checkpoint=bool(o.get("checkpoint", True)))
    dec_loss, dec_comps = decoder_losses(model, z, preds[0], obs["visual"])
    comps.update(dec_comps)
    loss = loss + dec_loss
    comps["loss"] = loss
    return loss, comps
