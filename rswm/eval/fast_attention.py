"""Equivalent inference-only SDPA for the pinned predictor's explicit attention."""
from types import MethodType
import torch
from torch.nn import functional as F


def sdpa_forward(self,x):
    b,t,_=x.shape
    q,k,v=[a.reshape(b,t,self.heads,-1).transpose(1,2) for a in self.to_qkv(self.norm(x)).chunk(3,-1)]
    out=F.scaled_dot_product_attention(q,k,v,attn_mask=self.bias[:,:,:t,:t].bool(),dropout_p=0.,scale=self.scale)
    return self.to_out(out.transpose(1,2).reshape(b,t,-1))


@torch.inference_mode()
def install(model):
    model.eval()
    for layer in model.f.transformer.layers:
        layer[0].forward=MethodType(sdpa_forward,layer[0])
