"""Predictor-side adaptation (exp/visual-bench-predft): rank-r LoRA on the Q and V projections of every attention block of the
frozen official PushT predictor (rswm.pilot.Dynamics.f, a ViTPredictor with fused to_qkv: dim 404 -> 3 x 1024) plus trainable
LayerNorm affine parameters (attention norm, feed-forward norm, final transformer norm); everything else stays frozen.
The upstream module is not edited: the instance's `to_qkv` linears are replaced by wrappers (see notes/dino_wm_patches.md)."""
import copy
import math
import torch
from torch import nn


class PredictorQVLoRA(nn.Module):
    """Wraps a fused QKV linear (in = dim, out = 3 * inner): LoRA on Q and V, K unchanged, alpha = rank (scale 1)."""
    def __init__(self, linear, rank=4):
        super().__init__()
        self.base = copy.deepcopy(linear).requires_grad_(False)
        dim, out = linear.in_features, linear.out_features
        if out % 3 or rank < 1:
            raise ValueError('Expected fused QKV and positive rank')
        inner = out // 3
        self.q_a = nn.Parameter(torch.empty(rank, dim)); self.q_b = nn.Parameter(torch.zeros(inner, rank))
        self.v_a = nn.Parameter(torch.empty(rank, dim)); self.v_b = nn.Parameter(torch.zeros(inner, rank))
        nn.init.kaiming_uniform_(self.q_a, a=math.sqrt(5)); nn.init.kaiming_uniform_(self.v_a, a=math.sqrt(5))

    def forward(self, x):
        q, k, v = self.base(x).chunk(3, dim=-1)
        return torch.cat((q + (x @ self.q_a.T) @ self.q_b.T, k, v + (x @ self.v_a.T) @ self.v_b.T), dim=-1)


def adapt_predictor(dyn, rank=4):
    """In place: freeze `dyn`, wrap every attention to_qkv of dyn.f with PredictorQVLoRA, unfreeze all LayerNorm affine
    parameters of dyn.f. Returns the list of trainable parameters (LoRA A/B + LayerNorm weight/bias)."""
    dyn.requires_grad_(False)
    for attn, ff in dyn.f.transformer.layers:
        old = attn.to_qkv
        attn.to_qkv = PredictorQVLoRA(old, rank).to(device=old.weight.device, dtype=old.weight.dtype)
    for m in dyn.f.modules():
        if isinstance(m, nn.LayerNorm):
            m.weight.requires_grad_(True); m.bias.requires_grad_(True)
    return [p for p in dyn.parameters() if p.requires_grad]


def trainable_state(dyn):
    return {k: v.detach().clone() for k, v in dyn.named_parameters() if v.requires_grad}


def parameter_counts(dyn):
    lora = sum(p.numel() for n, p in dyn.named_parameters() if p.requires_grad and n.split('.')[-1] in ('q_a', 'q_b', 'v_a', 'v_b'))
    norm = sum(p.numel() for n, p in dyn.named_parameters() if p.requires_grad and n.split('.')[-1] not in ('q_a', 'q_b', 'v_a', 'v_b'))
    return {'lora': lora, 'layernorm': norm, 'trainable': lora + norm, 'total': sum(p.numel() for p in dyn.parameters())}
