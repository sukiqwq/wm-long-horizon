import numpy as np
import pytest
from rswm.visual_bench_corruptions import make_layout, corrupt, t_mask, foreground, CONDITIONS


def example(env):
    im = np.full((224, 224, 3), 255, np.uint8)
    if env == 'pusht':
        im[80:105, 70:150] = [119, 136, 153]
        im[105:150, 100:120] = [119, 136, 153]
    else:
        im[20:90, 100:120] = 0
        im[125:205, 100:120] = 0
        im[90:100, 130:140] = [255, 0, 0]
    return im


@pytest.mark.parametrize('env', ['pusht', 'wall'])
def test_determinism_identity_and_no_input_mutation(env):
    im = example(env); original = im.copy()
    s = make_layout(im, env, 1729)
    assert s == make_layout(im, env, 1729)
    np.testing.assert_array_equal(corrupt(im, s, 'clean'), im)
    for c in CONDITIONS:
        out = corrupt(im, s, c, time=13)
        np.testing.assert_array_equal(im, original)
        np.testing.assert_array_equal(out, corrupt(im, s, c, time=13))
        assert out.dtype == im.dtype and out.shape == im.shape
        if c != 'clean':
            assert np.any(out != im)
    for c in ['clutter', 'texture']:
        out = corrupt(im, s, c)
        np.testing.assert_array_equal(out[im.min(-1) <= 240], im[im.min(-1) <= 240])


@pytest.mark.parametrize('env', ['pusht', 'wall'])
def test_partial_masks_are_nested_and_motion_depends_only_on_time(env):
    im = example(env); s = make_layout(im, env, 33, origin=10)
    a = t_mask(im.shape, s, 'mild'); b = t_mask(im.shape, s, 'strong')
    assert not (a & ~b).any()
    f = foreground(im, env)
    assert abs((a & f).sum()/f.sum()-.2) < .04
    assert abs((b & f).sum()/f.sum()-.4) < .04
    np.testing.assert_array_equal(b, t_mask(im.shape, s, 'strong', 10, True))
    moved = t_mask(im.shape, s, 'strong', 20, True)
    assert np.any(b != moved)
    first = corrupt(im, s, 'moving_t', time=20)
    second = corrupt(np.roll(im, 30, 0), s, 'moving_t', time=20)
    np.testing.assert_array_equal(first[moved], second[moved])


def test_wall_proprio_inverse_recovers_coordinates_and_rejects_rank_loss():
    import torch
    from types import SimpleNamespace
    from rswm.visual_bench import inverse_proprio
    layer = torch.nn.Conv1d(2, 10, 1)
    model = SimpleNamespace(p=SimpleNamespace(patch_embed=layer))
    xy = torch.randn(20, 2)
    mean, std = torch.tensor([31., 30.]), torch.tensor([17., 16.])
    embedded = ((xy-mean)/std) @ layer.weight[:, :, 0].T + layer.bias
    torch.testing.assert_close(inverse_proprio(model, embedded, mean, std), xy, atol=2e-5, rtol=0)
    with torch.no_grad():
        layer.weight.zero_()
    with pytest.raises(ValueError, match='not injective'):
        inverse_proprio(model, embedded, mean, std)
