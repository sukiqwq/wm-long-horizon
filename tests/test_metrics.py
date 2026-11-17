"""Unit tests for rswm.eval.metrics (CPU, no data, no GPU, no network)."""
import math

import torch

from rswm.eval import metrics as M

torch.manual_seed(0)


def test_latent_err_zero_for_perfect_prediction_and_shapes():
    z = torch.randn(2, 5, 7, 3)
    assert M.latent_err(z, z, "mse").shape == (2, 5)
    assert torch.allclose(M.latent_err(z, z, "mse"), torch.zeros(2, 5))
    assert torch.allclose(M.latent_err(z, z, "cos"), torch.zeros(2, 5), atol=1e-6)
    assert torch.allclose(M.latent_err(z + 1, z, "mse"), torch.ones(2, 5))
    assert torch.allclose(M.latent_err(z, -z, "cos"), 2 * torch.ones(2, 5), atol=1e-6)


def test_divergence_step():
    err = torch.tensor([[0.1, 0.2, 0.9, 1.0], [0.1, 0.1, 0.1, 0.1], [5.0, 0.0, 0.0, 0.0]])
    assert M.divergence_step(err, tau=0.5).tolist() == [3, 5, 1]  # 1-based; T+1 = never


def test_psnr_ssim_perfect_and_monotone():
    img = torch.rand(2, 3, 3, 32, 32)
    assert torch.allclose(M.psnr(img, img), torch.full((2, 3), 100.0))
    assert torch.allclose(M.ssim(img, img), torch.ones(2, 3), atol=1e-4)
    noisy = (img + 0.1 * torch.randn_like(img)).clamp(0, 1)
    noisier = (img + 0.3 * torch.randn_like(img)).clamp(0, 1)
    assert (M.psnr(noisy, img) > M.psnr(noisier, img)).all()
    assert (M.ssim(noisy, img) > M.ssim(noisier, img)).all()
    assert (M.ssim(noisy, img) < 1).all()
    # psnr of a known mse: 0.1 offset everywhere -> mse 0.01 -> 20 dB
    assert torch.allclose(M.psnr(torch.full((1, 1, 3, 8, 8), 0.5), torch.full((1, 1, 3, 8, 8), 0.6)), torch.tensor([[20.0]]), atol=1e-4)


def test_rollout_psnr_gain_zero_for_repeat_last_frame():
    last = torch.rand(2, 3, 16, 16)
    true = torch.rand(2, 4, 3, 16, 16)
    pred = last.unsqueeze(1).expand_as(true).clone()  # the baseline itself
    assert torch.allclose(M.rollout_psnr_gain(pred, true, last), torch.zeros(2, 4), atol=1e-5)
    assert (M.rollout_psnr_gain(true, true, last) > 0).all()  # perfect prediction beats the baseline


def test_state_err_pos_and_wrapped_angle():
    true = torch.zeros(1, 2, 5)
    pred = torch.zeros(1, 2, 5)
    pred[0, 0, 0:2] = torch.tensor([3.0, 4.0])      # agent 5 away at step 0
    pred[0, 1, 2:4] = torch.tensor([0.0, 1.0])      # block 1 away at step 1
    pred[0, :, 4] = torch.tensor([2 * math.pi - 0.1, math.pi + 0.5])  # wraps to -0.1 and -(pi-0.5)
    out = M.state_err(pred, true, pos_dims=((0, 1), (2, 3)), angle_dims=(4,))
    assert torch.allclose(out["pos"], torch.tensor([[2.5, 0.5]]))
    assert torch.allclose(out["angle"], torch.tensor([[0.1, math.pi - 0.5]]), atol=1e-6)


def test_action_sensitivity_ratio():
    z_true_a = torch.zeros(1, 3, 4, 2)
    z_true_b = torch.ones(1, 3, 4, 2)           # real divergence: mse 1
    assert torch.allclose(M.action_sensitivity(z_true_a, z_true_a, z_true_a, z_true_b), torch.zeros(1, 3))  # ignores actions
    assert torch.allclose(M.action_sensitivity(z_true_a, z_true_b, z_true_a, z_true_b), torch.ones(1, 3))   # matches reality
    half = torch.full((1, 3, 4, 2), 0.5)
    assert torch.allclose(M.action_sensitivity(z_true_a, half, z_true_a, z_true_b), torch.full((1, 3), 0.25))


def test_summarize_horizons():
    curve = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    s = M.summarize(curve, [1, 3, 10])
    assert set(s) == {"1", "3"}
    assert s["1"]["mean"] == 2.0 and s["1"]["n"] == 2 and abs(s["1"]["std"] - 1.0) < 1e-6


# ----------------------------------------------------------------------------- baseline-relative metrics (RQ1 step 2)
def test_copy_last_latent_err_matches_latent_err_of_repeated_context_frame():
    z_all = torch.randn(2, 3 + 4, 5, 3)  # n_ctx = 3, T = 4
    base = M.copy_last_latent_err(z_all, 3, "mse")
    assert base.shape == (2, 4)
    expected = M.latent_err(z_all[:, 2:3].expand(-1, 4, -1, -1), z_all[:, 3:], "mse")
    assert torch.allclose(base, expected)
    # a rollout frame identical to the last context frame has zero baseline error
    z_all[:, 5] = z_all[:, 2]
    assert torch.allclose(M.copy_last_latent_err(z_all, 3, "mse")[:, 2], torch.zeros(2))
    assert torch.allclose(M.copy_last_latent_err(z_all, 3, "cos")[:, 2], torch.zeros(2), atol=1e-6)


def test_copy_last_state_err_is_distance_to_last_context_state():
    st = torch.zeros(1, 2 + 3, 5)                 # n_ctx = 2, T = 3
    st[0, 1, 0:2] = torch.tensor([1.0, 1.0])      # last context frame: agent at (1, 1)
    st[0, 2, 0:2] = torch.tensor([4.0, 5.0])      # step 1: agent 5 away
    st[0, 3, 2:4] = torch.tensor([0.0, 2.0])      # step 2: block 2 away (agent distance sqrt(2))
    st[0, 4, 4] = 3.0                             # step 3: angle 3 rad away
    out = M.copy_last_state_err(st, 2, pos_dims=((0, 1), (2, 3)), angle_dims=(4,))
    assert torch.allclose(out["pos"], torch.tensor([[2.5, (2 ** 0.5 + 2) / 2, 2 ** 0.5 / 2]]))
    assert torch.allclose(out["angle"], torch.tensor([[0.0, 0.0, 3.0]]))


def test_gain_ratio_and_skill_horizon():
    base = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]])
    model = torch.tensor([[0.5, 0.9, 1.0, 2.0], [0.1, 0.2, 0.3, 0.4], [2.0, 0.1, 0.1, 0.1]])
    assert torch.allclose(M.baseline_gain(model, base), base - model)
    assert torch.allclose(M.baseline_ratio(model, base), model / base)
    sh = M.skill_horizon(model, base)
    assert sh.tolist() == [3, 5, 1]  # first step with model >= baseline; 5 = T + 1 = never
    s = M.summarize_horizon_steps(sh, 4)
    assert s["n"] == 3 and abs(s["frac_never"] - 1 / 3) < 1e-6 and s["mean"] == 3.0 and s["median"] == 3.0
