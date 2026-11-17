"""E2: trainable representation as a ControlNet-style zero-initialised bypass on a frozen DINOv2
(notes/e2_design.md, 2026-11-12).

    z = z_dino + Δ,   Δ = W_zero( g( x_mid ) )[patch tokens]

z_dino: the frozen DINOv2 patch tokens exactly as E0 produces them (dino_wm's DinoV2Encoder).
x_mid : the (frozen) output of block 12 - n_bypass_blocks, i.e. the same input the last n blocks see.
g     : a trainable copy of the last n_bypass_blocks transformer blocks (+ a copy of the final LayerNorm).
W_zero: zero-initialised linear E -> E, so that Δ = 0 and z == z_dino exactly at step 0; zero weights do
        not block the gradient (∂L/∂W depends on the upstream activations and the loss).
Trainable: g and W_zero only. DINOv2 itself keeps requires_grad=False and runs under no_grad.

Residual penalty (design §4): rho * mean(Δ²) / mean(z_dino²)  (= rho * r² with r the relative residual norm
‖Δ‖_F / ‖z_dino‖_F of the batch). `residual_penalty()` returns it with gradient for the last forward pass;
`last_rel_residual` holds r (detached) for logging / the per-epoch monitor. Both refer to the most recent
forward call, which in every rswm objective is the single `model.encode` of the batch.

Same interface as dino_wm's DinoV2Encoder (name, feature_key, emb_dim, latent_ndim, patch_size, forward
(B, 3, H, W) -> (B, N, E)), so VWorldModel / predictor / decoder / eval are unchanged. The whole module is
pickled into the checkpoints (dino_wm saves `encoder` when model.train_encoder is true)."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.utils.checkpoint

from rswm import compat

torch.hub._validate_not_a_forked_repo = lambda a, b, c: True  # as upstream models/dino.py
compat.ensure_dinov2_importable()  # unpickling a saved E2 encoder resolves dinov2.* classes (this module is imported first)


class DinoV2CtrlEncoder(nn.Module):
    def __init__(self, name: str = "dinov2_vits14", feature_key: str = "x_norm_patchtokens", n_bypass_blocks: int = 3,
                 rho: float = 1.0, checkpoint: bool = False):
        super().__init__()
        if feature_key != "x_norm_patchtokens":
            raise ValueError("E2 bypass is defined on the patch tokens only")
        self.name, self.feature_key = name, feature_key
        self.base_model = torch.hub.load("facebookresearch/dinov2", name)
        if getattr(self.base_model, "chunked_blocks", False):
            raise ValueError("chunked DINOv2 blocks are not supported")
        self.emb_dim = self.base_model.num_features
        self.latent_ndim = 2
        self.patch_size = self.base_model.patch_size
        self.n_bypass_blocks = int(n_bypass_blocks)
        self.rho = float(rho)
        self.checkpoint = bool(checkpoint)  # activation checkpointing of the bypass blocks (unroll objectives: B x (H+K) images)
        depth = len(self.base_model.blocks)
        if not 1 <= self.n_bypass_blocks < depth:
            raise ValueError(f"n_bypass_blocks must be in [1, {depth - 1}]")
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        self.base_model.eval()
        # bypass g: trainable copies of the last n blocks and of the final norm, initialised from DINOv2
        self.bypass_blocks = nn.ModuleList(copy.deepcopy(self.base_model.blocks[depth - self.n_bypass_blocks :]))
        self.bypass_norm = copy.deepcopy(self.base_model.norm)
        for p in self.bypass_parameters():
            p.requires_grad_(True)
        with torch.random.fork_rng(devices=[]):  # nn.Linear's default init draws from the CPU RNG; keep the global RNG state
            self.w_zero = nn.Linear(self.emb_dim, self.emb_dim)  # identical to E0's so that predictor / decoder inits match (2026-11-17)
        nn.init.zeros_(self.w_zero.weight)
        nn.init.zeros_(self.w_zero.bias)
        self.register_buffer("last_rel_residual", torch.zeros(()), persistent=False)
        self._last_penalty: torch.Tensor | None = None

    # ---- parameter groups ----------------------------------------------------------------------
    def bypass_parameters(self):
        yield from self.bypass_blocks.parameters()
        yield from self.bypass_norm.parameters()

    def trainable_parameters(self):
        yield from self.bypass_parameters()
        yield from self.w_zero.parameters()

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()  # the frozen trunk never changes mode (no dropout / drop-path anyway)
        return self

    # ---- forward -------------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base_model
        n_skip = base.num_register_tokens + 1  # cls (+ register) tokens are not part of the latent
        depth = len(base.blocks)
        with torch.no_grad():
            h = base.prepare_tokens_with_masks(x)
            for blk in base.blocks[: depth - self.n_bypass_blocks]:
                h = blk(h)
            x_mid = h
            for blk in base.blocks[depth - self.n_bypass_blocks :]:
                h = blk(h)
            z_dino = base.norm(h)[:, n_skip:]
        g = x_mid
        for blk in self.bypass_blocks:
            if getattr(self, "checkpoint", False) and torch.is_grad_enabled():  # getattr: encoders pickled before this flag existed
                g = torch.utils.checkpoint.checkpoint(blk, g, use_reentrant=False)
            else:
                g = blk(g)
        delta = self.w_zero(self.bypass_norm(g))[:, n_skip:]
        z = z_dino + delta
        denom = z_dino.pow(2).mean()
        self._last_penalty = self.rho * delta.pow(2).mean() / denom
        self.last_rel_residual = (delta.detach().norm() / z_dino.norm().clamp_min(1e-12)).to(self.last_rel_residual.dtype)
        return z

    def residual_penalty(self) -> torch.Tensor:
        """rho * mean(Δ²) / mean(z_dino²) of the last forward pass (with gradient); 0 before any forward."""
        if self._last_penalty is None:
            return torch.zeros((), device=self.w_zero.weight.device)
        return self._last_penalty

    def extra_repr(self) -> str:
        return f"name={self.name}, n_bypass_blocks={self.n_bypass_blocks}, rho={self.rho}, checkpoint={getattr(self, 'checkpoint', False)}"
