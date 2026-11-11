"""T2: multi-step unroll (T1) + overlapping-trajectory consistency.
Branch A unrolls K steps from the context at t; branch B starts from the real context at t + k_offset
and unrolls K - k_offset steps, so the two predict the same frames t+num_hist+k_offset .. t+num_hist+K-1.
Consistency loss = d(ẑ^A_j, sg(ẑ^B_j)) over that overlap (B is the shorter, more accurate rollout and
acts as the target; stop_grad=false makes it symmetric). Total = unroll loss + λ · consistency.
cfg.objective: K, k_offset, lambda, stop_grad, weights/decay/detach_every as in T1."""
from __future__ import annotations

from typing import Dict, Tuple

import torch

from rswm.objectives.common import decoder_losses, obs_channels, unroll
from rswm.objectives.t1_unroll import step_weights, unroll_loss


def consistency_loss(model, z: torch.Tensor, act: torch.Tensor, preds_a, K: int, k_offset: int, stop_grad: bool = True, checkpoint: bool = False):
    """preds_a: T1's predictor outputs from the context at 0 (list of (B, num_hist, N, D), output k predicts frames k+1..k+H).
    Branch B is unrolled from the real context at k_offset for K - k_offset steps."""
    H = model.num_hist
    m = K - k_offset
    if m < 1:
        raise ValueError(f"k_offset {k_offset} must be < K {K}")
    if stop_grad:
        with torch.no_grad():
            preds_b = unroll(model, z, act, k_offset, m)
    else:
        preds_b = unroll(model, z, act, k_offset, m, checkpoint=checkpoint)
    # the last frame of output j in branch B is frame k_offset + H + j; branch A's output k_offset + j has the same last frame
    za = torch.stack([obs_channels(model, preds_a[k_offset + j][:, -1]) for j in range(m)], 1)
    zb = torch.stack([obs_channels(model, preds_b[j][:, -1]) for j in range(m)], 1)
    return model.emb_criterion(za, zb.detach() if stop_grad else zb)


def compute_loss(model, obs, act, cfg, train: bool = True, t_epoch: float | None = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    o = cfg.objective
    K, k_off = int(o.K), int(o.k_offset)
    z = model.encode(obs, act)
    w = step_weights(K, o.get("weights", "uniform"), float(o.get("decay", 0.9)), z.device)
    loss, comps, preds = unroll_loss(model, z, act, K, w, o.get("detach_every"), checkpoint=bool(o.get("checkpoint", True)))
    cons = consistency_loss(model, z, act, preds, K, k_off, bool(o.get("stop_grad", True)), bool(o.get("checkpoint", True)))
    comps["consistency_loss"] = cons
    loss = loss + float(o.get("lambda", 1.0)) * cons
    dec_loss, dec_comps = decoder_losses(model, z, preds[0], obs["visual"])
    comps.update(dec_comps)
    loss = loss + dec_loss
    comps["loss"] = loss
    return loss, comps
