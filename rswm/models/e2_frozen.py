"""Transfer test encoder (plan of 2026-11-11 §3): the encoder of a finished E2 run (DINOv2 + bypass + W_zero),
loaded from its checkpoint and frozen as a whole, so that a fresh T0 predictor can be trained on top of it with
the same budget / initialisation as E0+T0. Any difference to E0+T0 then comes from the representation alone.

    python -m rswm.train env=pusht objective=t0_onestep experiment=pusht_budget training.seed=0 \
        encoder=e2_frozen encoder.from_run=$RSWM_OUTPUT_DIR/pusht/e2_dino_ctrl/t1_unroll/0_r1000e10 encoder_tag=e2frozen_t1

(`encoder=e2_frozen_from:<run_dir>` in the plan = `encoder=e2_frozen encoder.from_run=<run_dir>` in Hydra syntax.)
Not saved into the new run's checkpoints (model.train_encoder is false); rswm.eval.rollout re-instantiates it
from hydra.yaml, so the source run directory must still exist at evaluation time."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class FrozenEncoderFromRun(nn.Module):
    def __init__(self, from_run: str, epoch: str = "latest"):
        super().__init__()
        ckpt = Path(from_run) / "checkpoints" / f"model_{epoch}.pth"
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        if "encoder" not in payload or payload["encoder"] is None:
            raise ValueError(f"{ckpt} holds no encoder (was the source run trained with model.train_encoder=true?)")
        self.inner = payload["encoder"]
        self.from_run, self.epoch = str(from_run), str(epoch)
        self.source_epoch = int(payload.get("epoch", -1))
        if hasattr(self.inner, "rho"):
            self.inner.rho = 0.0  # no residual penalty: nothing is trained here
        for p in self.inner.parameters():
            p.requires_grad_(False)
        self.inner.eval()
        self.name = getattr(self.inner, "name", "frozen")
        self.feature_key = getattr(self.inner, "feature_key", "x_norm_patchtokens")
        self.emb_dim = self.inner.emb_dim
        self.latent_ndim = self.inner.latent_ndim
        self.patch_size = self.inner.patch_size

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x)

    @property
    def last_rel_residual(self):
        return getattr(self.inner, "last_rel_residual", None)

    def extra_repr(self) -> str:
        return f"from_run={self.from_run}, epoch={self.epoch} (source epoch {self.source_epoch})"
