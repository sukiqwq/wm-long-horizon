"""Frozen DINO reference + Q/V LoRA branch with fixed residual mixing."""
import copy
import math
import torch
from torch import nn


class QVLoRA(nn.Module):
    def __init__(self, linear, rank=4):
        super().__init__()
        self.base = copy.deepcopy(linear).requires_grad_(False)
        dim = linear.in_features
        if linear.out_features != 3 * dim or rank < 1:
            raise ValueError('Expected fused QKV and positive rank')
        self.q_a = nn.Parameter(torch.empty(rank, dim))
        self.q_b = nn.Parameter(torch.zeros(dim, rank))
        self.v_a = nn.Parameter(torch.empty(rank, dim))
        self.v_b = nn.Parameter(torch.zeros(dim, rank))
        nn.init.kaiming_uniform_(self.q_a, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.v_a, a=math.sqrt(5))
        # LoRA alpha=rank, so internal alpha/rank scale is 1.

    def forward(self, x):
        q, k, v = self.base(x).chunk(3, dim=-1)
        return torch.cat((q + (x @ self.q_a.T) @ self.q_b.T,
                          k, v + (x @ self.v_a.T) @ self.v_b.T), dim=-1)


class DualDinoLoRA(nn.Module):
    def __init__(self, tail, rank=4, blend=0.1):
        super().__init__()
        if not 0 < blend <= 1:
            raise ValueError('blend must be in (0,1]')
        self.reference = copy.deepcopy(tail).requires_grad_(False)
        self.adapted = copy.deepcopy(tail).requires_grad_(False)
        self.blend = blend
        for block in self.adapted.blocks:
            old = block.attn.qkv
            block.attn.qkv = QVLoRA(old, rank).to(device=old.weight.device, dtype=old.weight.dtype)
        self.configure_trainable(True)

    def configure_trainable(self, enabled):
        self.requires_grad_(False)
        for module in self.adapted.modules():
            if isinstance(module, QVLoRA):
                for name in ('q_a', 'q_b', 'v_a', 'v_b'):
                    getattr(module, name).requires_grad_(enabled)

    def forward(self, h):
        with torch.no_grad():
            z0 = self.reference(h)
        return z0 + self.blend * (self.adapted(h) - z0)
