"""T3: perturbation injection (cf. "Closing the Train-Test Gap in World Models", arXiv:2512.09929).
One-step teacher forcing like T0, but Gaussian noise is added to the INPUT latents (visual and proprio
channels, never the action channels) to imitate the errors the predictor sees at rollout time; targets
stay clean. σ = noise_std × std of the visual latents in the batch (relative, so it transfers across
encoders). cfg.objective: noise_std (float), noise_on ("visual" | "visual_proprio")."""
from __future__ import annotations

from typing import Dict, Tuple

import torch

from rswm.objectives.common import decoder_losses, emb_loss_components


def perturb(model, z_src: torch.Tensor, noise_std: float, noise_on: str = "visual_proprio") -> torch.Tensor:
    if noise_std <= 0:
        return z_src
    a, p = model.action_dim, model.proprio_dim
    scale = z_src[..., : -(p + a)].detach().std()
    noise = torch.randn_like(z_src) * (noise_std * scale)
    mask = torch.ones(z_src.shape[-1], device=z_src.device)
    mask[-a:] = 0
    if noise_on == "visual":
        mask[-(p + a) : -a] = 0
    return z_src + noise * mask


def compute_loss(model, obs, act, cfg, train: bool = True, t_epoch: float | None = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """train=False (validation) evaluates the clean one-step loss, i.e. the same quantity as T0."""
    o = cfg.objective
    H = model.num_hist
    z = model.encode(obs, act)
    z_src = perturb(model, z[:, :H], float(o.noise_std) if train else 0.0, o.get("noise_on", "visual_proprio"))
    z_pred = model.predict(z_src)
    loss, comps = emb_loss_components(model, z_pred, z[:, 1 : H + 1])
    dec_loss, dec_comps = decoder_losses(model, z, z_pred, obs["visual"])
    comps.update(dec_comps)
    loss = loss + dec_loss
    comps["loss"] = loss
    return loss, comps
