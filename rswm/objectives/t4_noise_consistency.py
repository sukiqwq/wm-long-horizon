"""T4: T3's perturbation + T2-v2's consistency. Identical to T2-v2 except that, during training, the real
context window fed to the long branch is perturbed exactly as in T3 (Gaussian noise, σ = noise_std × batch
std of the visual latents, on the visual + proprio channels, never on the actions). Targets, the decoder
losses and the short (stop-grad) branch use the clean latents, as T3 keeps its targets clean. Validation
(train=False) is noise-free, i.e. the T2-v2 validation loss.
cfg.objective: noise_std, noise_on (T3) + everything of T2-v2."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from rswm.objectives.t2v2_consistency import compute_loss_with_ctx
from rswm.objectives.t3_perturb import perturb


def compute_loss(model, obs, act, cfg, train: bool = True, t_epoch: Optional[float] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    o = cfg.objective
    std, on = float(o.get("noise_std", 0.1)), o.get("noise_on", "visual_proprio")
    return compute_loss_with_ctx(model, obs, act, cfg, train, t_epoch, z_ctx_fn=lambda m, z_ctx: perturb(m, z_ctx, std, on))
