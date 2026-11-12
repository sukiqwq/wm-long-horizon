"""T0 inside the rswm loop: one-step teacher forcing with the same loss as dino_wm's VWorldModel.forward
(z_loss on visual + proprio channels of the one-step prediction, targets detached, plus the decoder losses).
Used when T0 has to run through RswmTrainer's own loop — i.e. for trainable encoders (E2), where the residual
penalty and the per-epoch monitor are added there. E0+T0 keeps using the unmodified upstream loop
(objectives.is_upstream), so the existing baselines are untouched. Identical to T3 with noise_std = 0."""
from __future__ import annotations

from typing import Dict, Tuple

import torch

from rswm.objectives.common import decoder_losses, emb_loss_components


def compute_loss(model, obs, act, cfg, train: bool = True, t_epoch: float | None = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    H = model.num_hist
    z = model.encode(obs, act)
    z_pred = model.predict(z[:, :H])
    loss, comps = emb_loss_components(model, z_pred, z[:, 1 : H + 1])
    dec_loss, dec_comps = decoder_losses(model, z, z_pred, obs["visual"])
    comps.update(dec_comps)
    loss = loss + dec_loss
    comps["loss"] = loss
    return loss, comps
