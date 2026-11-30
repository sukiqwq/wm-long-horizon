"""Small, identity-initialized adapter for cached DINO patch features."""
import torch
from torch import nn


class StateAdapter(nn.Module):
    def __init__(self, dim=384, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        return z + self.net(z)

    def penalty(self, z):
        return self.net(z).square().mean() / z.square().mean().clamp_min(1e-8)
