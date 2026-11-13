"""Shared pieces of the training objectives (PROJECT_BRIEF §4, axis 1).

All objectives work on dino_wm's VWorldModel and its latent layout (notes/interfaces.md):
  z = model.encode(obs, act): (B, F, N, D) with D = E + proprio_emb + action_emb (concat_dim = 1),
  the last `model.action_dim` channels are the action embedding of that frame.
A window has F = num_hist + K frames; frames 0..num_hist-1 are the real context.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.utils.checkpoint


def obs_channels(model, z: torch.Tensor) -> torch.Tensor:
    """visual + proprio channels (what the latent losses are computed on)."""
    return z[..., : -model.action_dim]


def emb_loss_components(model, z_pred: torch.Tensor, z_tgt: torch.Tensor, prefix: str = "") -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """dino_wm's z_loss / z_visual_loss / z_proprio_loss on (B, T, N, D) tensors (targets detached)."""
    a, p = model.action_dim, model.proprio_dim
    z_tgt = z_tgt.detach()
    z_loss = model.emb_criterion(z_pred[..., :-a], z_tgt[..., :-a])
    z_visual = model.emb_criterion(z_pred[..., : -(p + a)], z_tgt[..., : -(p + a)])
    z_proprio = model.emb_criterion(z_pred[..., -(p + a) : -a], z_tgt[..., -(p + a) : -a])
    return z_loss, {f"{prefix}z_loss": z_loss, f"{prefix}z_visual_loss": z_visual, f"{prefix}z_proprio_loss": z_proprio}


def predict_next(model, seq: torch.Tensor, act_next: torch.Tensor, checkpoint: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """One autoregressive step. seq: (B, >= num_hist, N, D) latent sequence (real and/or predicted).
    Returns (z_pred (B, num_hist, N, D): the predictor's output for the next num_hist frames,
             z_new (B, 1, N, D): the last predicted frame with its action channels replaced by act_next (B, 1, A)).
    checkpoint=True recomputes the predictor's activations in the backward pass (torch.utils.checkpoint), so a
    K-step unroll with full BPTT costs the memory of one step instead of K."""
    window = seq[:, -model.num_hist :]
    if checkpoint and torch.is_grad_enabled():
        z_pred = torch.utils.checkpoint.checkpoint(model.predict, window, use_reentrant=False)
    else:
        z_pred = model.predict(window)
    z_new = model.replace_actions_from_z(z_pred[:, -1:].clone(), act_next)  # clone: upstream writes in place
    return z_pred, z_new


def unroll(model, z: torch.Tensor, act: torch.Tensor, n_ctx_start: int, K: int, detach_every: int | None = None, checkpoint: bool = False,
           z_ctx: torch.Tensor | None = None):
    """Autoregressive unroll from the real context z[:, start : start + num_hist] for K steps using
    the real actions of the predicted frames. Returns the list of predictor outputs
    [(B, num_hist, N, D)] * K; output k predicts frames start+k+1 .. start+k+num_hist.
    `detach_every` = truncated BPTT: cut the gradient through the fed-back latent every n steps.
    `checkpoint` = activation checkpointing of every predictor call (see predict_next).
    `z_ctx` (B, num_hist, N, D): optional replacement for the real context window fed to the predictor
    (T4: perturbed context; targets elsewhere still come from the clean z)."""
    H = model.num_hist
    seq = z[:, n_ctx_start : n_ctx_start + H] if z_ctx is None else z_ctx
    preds = []
    for k in range(K):
        next_frame = n_ctx_start + H + k
        z_pred, z_new = predict_next(model, seq, act[:, next_frame : next_frame + 1], checkpoint)
        preds.append(z_pred)
        if detach_every and (k + 1) % detach_every == 0:
            z_new = z_new.detach()
        seq = torch.cat([seq, z_new], 1)
    return preds


def decoder_losses(model, z: torch.Tensor, z_pred1: torch.Tensor, obs_visual: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """dino_wm's decoder training signal, kept identical for every objective: reconstruct the first
    num_hist + 1 real frames from their (detached) latents and the first one-step prediction from its
    (detached) latent. z_pred1: (B, num_hist, N, D) predictor output for frames 1..num_hist."""
    comps: Dict[str, torch.Tensor] = {}
    if model.decoder is None:
        return torch.zeros((), device=z.device), comps
    H = model.num_hist
    obs_pred, diff_pred = model.decode(z_pred1.detach())
    recon_pred = model.decoder_criterion(obs_pred["visual"], obs_visual[:, 1 : H + 1])
    comps["decoder_recon_loss_pred"] = recon_pred
    comps["decoder_vq_loss_pred"] = diff_pred
    comps["decoder_loss_pred"] = recon_pred + model.decoder_latent_loss_weight * diff_pred
    obs_rec, diff_rec = model.decode(z[:, : H + 1].detach())
    recon_rec = model.decoder_criterion(obs_rec["visual"], obs_visual[:, : H + 1])
    comps["decoder_recon_loss_reconstructed"] = recon_rec
    comps["decoder_vq_loss_reconstructed"] = diff_rec
    comps["decoder_loss_reconstructed"] = recon_rec + model.decoder_latent_loss_weight * diff_rec
    # Deviation from dino_wm (notes/dino_wm_patches.md #9): upstream's total loss adds only decoder_loss_reconstructed
    # (decoder_loss_pred is computed and logged but not optimised); every rswm objective adds both. Both terms see
    # detached latents, so only the decoder is affected (it also learns to decode predicted latents); the predictor
    # and all latent-space metrics are identical. Kept as is since every rswm-loop run (T1/T2/T3/T2-v2/E2) used it.
    return comps["decoder_loss_pred"] + comps["decoder_loss_reconstructed"], comps
