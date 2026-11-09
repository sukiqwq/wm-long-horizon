"""Unit tests for rswm.objectives with a tiny stand-in for dino_wm's VWorldModel (CPU, no data)."""
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from rswm import objectives
from rswm.objectives import t2_consistency, t3_perturb
from rswm.objectives.common import emb_loss_components

torch.manual_seed(0)
E, P, A, N = 4, 2, 2, 3  # visual emb, proprio emb, action emb, patches


class FakeWM(nn.Module):
    """Same latent layout / method names as VWorldModel (concat_dim = 1), linear predictor, no decoder."""

    def __init__(self, num_hist=2, identity=False):
        super().__init__()
        self.num_hist, self.num_pred = num_hist, 1
        self.proprio_dim, self.action_dim = P, A
        self.decoder = None
        self.emb_criterion = nn.MSELoss()
        self.lin = nn.Linear(E + P + A, E + P + A, bias=False)
        if identity:
            with torch.no_grad():
                self.lin.weight.copy_(torch.eye(E + P + A))

    def encode(self, obs, act):
        B, F = act.shape[:2]
        pro = obs["proprio"][:, :, None, :].expand(B, F, N, P)
        a = act[:, :, None, :].expand(B, F, N, A)
        return torch.cat([obs["visual"], pro, a], -1)

    def predict(self, z):
        return self.lin(z)

    def replace_actions_from_z(self, z, act):
        z[..., -A:] = act[:, :, None, :].expand(z.shape[0], z.shape[1], N, A)
        return z


def make_batch(B=2, F=6, constant=False):
    vis = torch.randn(B, 1 if constant else F, N, E).expand(B, F, N, E).clone()
    obs = {"visual": vis, "proprio": torch.randn(B, F, P)}
    act = torch.randn(B, F, A)
    return obs, act


def cfg_for(name, **kw):
    return OmegaConf.create({"objective": {"name": name, **kw}})


def onestep_loss(model, obs, act):
    z = model.encode(obs, act)
    return emb_loss_components(model, model.predict(z[:, : model.num_hist]), z[:, 1 : model.num_hist + 1])[0]


def test_t1_with_k1_equals_one_step_teacher_forcing():
    m, (obs, act) = FakeWM(), make_batch()
    loss, comps = objectives.compute_loss(m, obs, act, cfg_for("t1_unroll", K=1))
    assert torch.allclose(loss, onestep_loss(m, obs, act))
    assert torch.allclose(comps["z_loss"], comps["unroll_loss_step1"])


def test_t1_unroll_runs_k_steps_and_backprops():
    m, (obs, act) = FakeWM(), make_batch(F=2 + 4)
    loss, comps = objectives.compute_loss(m, obs, act, cfg_for("t1_unroll", K=4, weights="decay", decay=0.5))
    assert {f"unroll_loss_step{k}" for k in range(1, 5)} <= set(comps)
    loss.backward()
    assert m.lin.weight.grad is not None and m.lin.weight.grad.abs().sum() > 0
    # K steps need num_hist + K frames
    try:
        objectives.compute_loss(FakeWM(), *make_batch(F=3), cfg_for("t1_unroll", K=4))
        assert False, "should fail on a too-short window"
    except (RuntimeError, IndexError, ValueError):
        pass


def test_t2_consistency_zero_for_identity_predictor_on_constant_scene():
    m = FakeWM(identity=True)
    obs, act = make_batch(F=2 + 6, constant=True)
    obs["proprio"] = obs["proprio"][:, :1].expand_as(obs["proprio"]).clone()
    cfg = cfg_for("t2_consistency", K=6, k_offset=3, **{"lambda": 1.0})
    _, comps = objectives.compute_loss(m, obs, act, cfg)
    assert comps["consistency_loss"].abs() < 1e-6
    obs2, act2 = make_batch(F=8)  # moving scene: the two branches disagree
    _, comps2 = objectives.compute_loss(m, obs2, act2, cfg)
    assert comps2["consistency_loss"] > 1e-4


def test_t2_lambda_scales_total_loss():
    m, (obs, act) = FakeWM(), make_batch(F=8)
    l1, c1 = objectives.compute_loss(m, obs, act, cfg_for("t2_consistency", K=6, k_offset=2, **{"lambda": 1.0}))
    l2, c2 = objectives.compute_loss(m, obs, act, cfg_for("t2_consistency", K=6, k_offset=2, **{"lambda": 3.0}))
    assert torch.allclose(l2 - l1, 2 * c1["consistency_loss"], atol=1e-6)
    assert torch.allclose(c1["unroll_loss"], c2["unroll_loss"])


def test_t3_noise_free_equals_t0_and_noise_never_touches_actions():
    m, (obs, act) = FakeWM(), make_batch(F=3)
    loss, _ = objectives.compute_loss(m, obs, act, cfg_for("t3_perturb", noise_std=0.0))
    assert torch.allclose(loss, onestep_loss(m, obs, act))
    loss_val, _ = objectives.compute_loss(m, obs, act, cfg_for("t3_perturb", noise_std=0.5), train=False)
    assert torch.allclose(loss_val, onestep_loss(m, obs, act))  # validation is clean
    z = m.encode(obs, act)[:, :2]
    zn = t3_perturb.perturb(m, z, 0.5, "visual")
    assert torch.equal(zn[..., -A:], z[..., -A:]) and torch.equal(zn[..., -(P + A) : -A], z[..., -(P + A) : -A])
    assert not torch.equal(zn[..., :E], z[..., :E])


def test_window_frames_and_dispatch():
    assert objectives.window_pred_frames(cfg_for("t0_onestep")) == 1
    assert objectives.window_pred_frames(cfg_for("t3_perturb", noise_std=0.1)) == 1
    assert objectives.window_pred_frames(cfg_for("t2_consistency", K=10, k_offset=5)) == 10
    assert objectives.is_upstream(cfg_for("t0_onestep")) and not objectives.is_upstream(cfg_for("t1_unroll", K=2))
