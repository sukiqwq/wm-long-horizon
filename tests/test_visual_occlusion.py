import numpy as np
import torch
from torch import nn
from rswm.visual_occlusion import apply,make_spec,occlusion_mask,fraction,ContextResidualHead


def test_static_nested_occlusion_preserves_input_and_controls_severity():
    image=np.full((224,224,3),255,np.uint8)
    image[90:110,80:140]=[119,136,153];image[110:150,100:120]=[119,136,153]
    before=image.copy();spec=make_spec(image,716)
    assert abs(fraction(image,spec,'mild')-.2)<.035
    assert abs(fraction(image,spec,'strong')-.4)<.035
    mild=occlusion_mask(image.shape,spec,'mild');strong=occlusion_mask(image.shape,spec,'strong')
    assert not (mild&~strong).any()
    changed=apply(image,spec,'strong')
    np.testing.assert_array_equal(image,before)
    np.testing.assert_array_equal(changed[~strong],before[~strong])
    np.testing.assert_array_equal(apply(image,spec,'clean'),before)
    # Moving the underlying object must not move the occluder.
    shifted=np.roll(image,20,axis=0)
    np.testing.assert_array_equal(apply(shifted,spec,'strong')[strong],changed[strong])


def test_head_identity_and_frozen_reference_with_trainable_correction():
    reference=nn.Linear(384,384,bias=False);head=ContextResidualHead(reference)
    x=torch.randn(2,196,384);expected=reference(x).detach()
    assert torch.equal(head(x),expected)
    assert sum(p.numel() for p in head.parameters() if p.requires_grad)==12288
    (head(x)-torch.randn_like(expected)).square().mean().backward()
    assert reference.weight.grad is None and head.up.weight.grad.abs().sum()>0
