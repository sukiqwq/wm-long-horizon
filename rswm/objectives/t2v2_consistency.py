"""T2-v2: T2 with three changes to the consistency term only (decided 2026-11-11 after T2 collapsed to an
action-insensitive predictor on Push-T; everything else — model, K, unroll loss, branch structure, short
branch from the real context with stop-grad, budget — is identical to T2):
  1. λ = T2's λ / 10 (T2: 1.0 -> 0.1).
  2. warm-up: λ = 0 during epochs 1..zero_epochs, then a linear ramp from 0 to λ over the next ramp_epochs
     epochs (default: zero for epochs 1-2, ramp inside epoch 3), constant afterwards. The trainer passes the
     continuous training time t_epoch = (epoch - 1) + batch / n_batches (validation: t_epoch = epoch).
  3. the consistency loss only uses the overlap frames for which the short branch has already unrolled
     m >= min_short_steps steps (m = 1..K - k_offset; with K=10, k_offset=5, min_short_steps=5 that is the
     last overlap frame only).
cfg.objective: K, k_offset, lambda, stop_grad, min_short_steps, warmup.{zero_epochs, ramp_epochs},
weights/decay/detach_every/checkpoint as in T1/T2."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from rswm.objectives.common import decoder_losses, obs_channels, unroll
from rswm.objectives.t1_unroll import step_weights, unroll_loss


def lambda_schedule(t_epoch: Optional[float], lam: float, zero_epochs: float = 2.0, ramp_epochs: float = 1.0) -> float:
    """Consistency weight at continuous training time t_epoch (0 = start of epoch 1, 1 = end of epoch 1, ...).
    None (schedule unknown, e.g. unit tests) -> the full λ."""
    if t_epoch is None:
        return float(lam)
    t = float(t_epoch)
    if t < zero_epochs:
        return 0.0
    if ramp_epochs > 0 and t < zero_epochs + ramp_epochs:
        return float(lam) * (t - zero_epochs) / ramp_epochs
    return float(lam)


def overlap_steps(K: int, k_offset: int, min_short_steps: int) -> list:
    """Indices j (0-based, into the K - k_offset overlap frames) whose short-branch step count m = j + 1
    is >= min_short_steps. Raises if nothing is left."""
    m_total = K - k_offset
    if m_total < 1:
        raise ValueError(f"k_offset {k_offset} must be < K {K}")
    js = [j for j in range(m_total) if j + 1 >= min_short_steps]
    if not js:
        raise ValueError(f"min_short_steps {min_short_steps} leaves no overlap frame (overlap = {m_total} steps)")
    return js


def consistency_loss(model, z: torch.Tensor, act: torch.Tensor, preds_a, K: int, k_offset: int, stop_grad: bool = True,
                     checkpoint: bool = False, min_short_steps: int = 1) -> torch.Tensor:
    """As T2's consistency loss, restricted to the overlap frames selected by overlap_steps(). Branch B is
    always unrolled from the clean real context at k_offset."""
    js = overlap_steps(K, k_offset, min_short_steps)
    m = K - k_offset
    if stop_grad:
        with torch.no_grad():
            preds_b = unroll(model, z, act, k_offset, m)
    else:
        preds_b = unroll(model, z, act, k_offset, m, checkpoint=checkpoint)
    za = torch.stack([obs_channels(model, preds_a[k_offset + j][:, -1]) for j in js], 1)
    zb = torch.stack([obs_channels(model, preds_b[j][:, -1]) for j in js], 1)
    return model.emb_criterion(za, zb.detach() if stop_grad else zb)


def compute_loss_with_ctx(model, obs, act, cfg, train: bool = True, t_epoch: Optional[float] = None,
                          z_ctx_fn=None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Body of T2-v2. z_ctx_fn(model, z_ctx_clean) -> replacement context for the long branch (training only);
    None = clean context (always, since the noise variant T4 was cut on 2026-11-11)."""
    o = cfg.objective
    K, k_off = int(o.K), int(o.k_offset)
    wu = o.get("warmup", {}) or {}
    lam = lambda_schedule(t_epoch, float(o.get("lambda", 0.1)), float(wu.get("zero_epochs", 2)), float(wu.get("ramp_epochs", 1)))
    z = model.encode(obs, act)
    z_ctx = z_ctx_fn(model, z[:, : model.num_hist]) if (z_ctx_fn is not None and train) else None
    w = step_weights(K, o.get("weights", "uniform"), float(o.get("decay", 0.9)), z.device)
    loss, comps, preds = unroll_loss(model, z, act, K, w, o.get("detach_every"), checkpoint=bool(o.get("checkpoint", True)), z_ctx=z_ctx)
    cons = consistency_loss(model, z, act, preds, K, k_off, bool(o.get("stop_grad", True)), bool(o.get("checkpoint", True)),
                            int(o.get("min_short_steps", 5)))
    comps["consistency_loss"] = cons                      # unweighted, logged separately from the unroll loss
    comps["consistency_lambda"] = torch.tensor(lam, device=z.device)
    comps["consistency_weighted"] = lam * cons
    loss = loss + lam * cons
    dec_loss, dec_comps = decoder_losses(model, z, preds[0], obs["visual"])
    comps.update(dec_comps)
    loss = loss + dec_loss
    comps["loss"] = loss
    return loss, comps


def compute_loss(model, obs, act, cfg, train: bool = True, t_epoch: Optional[float] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    return compute_loss_with_ctx(model, obs, act, cfg, train, t_epoch, z_ctx_fn=None)
