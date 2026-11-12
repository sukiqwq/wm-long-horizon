"""E2 (ControlNet-style zero-init bypass on frozen DINOv2), the frozen transfer-test encoder, and the residual
penalty hook in rswm.objectives. The DINOv2 ViT-S/14 weights come from the torch.hub cache (CPU, 2 small images)."""
import pytest
import torch
from omegaconf import OmegaConf

from rswm import objectives
from rswm.objectives import t0_onestep, t3_perturb
from tests.test_objectives import FakeWM, cfg_for, make_batch



@pytest.fixture(autouse=True)
def _isolated_rng():
    """Leave the global RNG untouched for the other test modules (they rely on their import-time seed)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        yield


@pytest.fixture(scope="module")
def encoders():
    from rswm import compat

    compat.setup_upstream()
    from models.dino import DinoV2Encoder

    from rswm.models.e2_dino_ctrl import DinoV2CtrlEncoder

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        e0 = DinoV2Encoder("dinov2_vits14", "x_norm_patchtokens").eval()
        e2 = DinoV2CtrlEncoder("dinov2_vits14", "x_norm_patchtokens", n_bypass_blocks=2, rho=1.0)
    return e0, e2


@pytest.fixture(scope="module")
def images():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        return torch.rand(2, 3, 56, 56) * 2 - 1  # 4x4 patches of 14 px


def test_e2_equals_e0_at_init_and_exposes_the_same_interface(encoders, images):
    e0, e2 = encoders
    with torch.no_grad():
        z0, z2 = e0(images), e2(images)
    assert z2.shape == z0.shape == (2, 16, 384)
    assert torch.allclose(z2, z0, atol=1e-6)
    assert (e2.emb_dim, e2.latent_ndim, e2.patch_size) == (e0.emb_dim, e0.latent_ndim, e0.patch_size)
    assert float(e2.last_rel_residual) == 0.0
    assert float(e2.residual_penalty()) == 0.0


def test_e2_gradient_reaches_bypass_only_and_zero_init_does_not_block_it(encoders, images):
    _, e2 = encoders
    e2.train()
    z = e2(images)
    (z.pow(2).mean() + e2.residual_penalty()).backward()
    assert e2.w_zero.weight.grad is not None and e2.w_zero.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in e2.base_model.parameters())
    assert all(not p.requires_grad for p in e2.base_model.parameters())
    # the bypass blocks only get gradient through W_zero, which is zero at init -> their grads are zero now,
    # but they are trainable and would receive gradient after the first W_zero step
    assert all(p.requires_grad for p in e2.bypass_parameters())
    n_trainable = sum(p.numel() for p in e2.trainable_parameters())
    n_total = sum(p.numel() for p in e2.parameters())
    assert 0 < n_trainable < n_total
    e2.zero_grad(set_to_none=True)


def test_e2_residual_penalty_and_rel_residual_track_delta(encoders, images):
    _, e2 = encoders
    with torch.no_grad():
        e2.w_zero.weight.fill_(0.01)
        z_dino = e2.base_model.forward_features(images)["x_norm_patchtokens"]
        z = e2(images)
        delta = z - z_dino
        r = delta.norm() / z_dino.norm()
        assert abs(float(e2.last_rel_residual) - float(r)) < 1e-5
        assert torch.allclose(e2.residual_penalty(), 1.0 * delta.pow(2).mean() / z_dino.pow(2).mean(), rtol=1e-4)
        e2.w_zero.weight.zero_()


def test_frozen_encoder_from_run_reproduces_the_saved_e2(encoders, images, tmp_path):
    _, e2 = encoders
    from rswm.models.e2_frozen import FrozenEncoderFromRun

    with torch.no_grad():
        e2.w_zero.weight.fill_(0.01)
        ref = e2(images).clone()
    (tmp_path / "checkpoints").mkdir()
    torch.save({"encoder": e2, "epoch": 7}, tmp_path / "checkpoints" / "model_latest.pth")
    fz = FrozenEncoderFromRun(str(tmp_path), "latest")
    assert fz.source_epoch == 7 and fz.emb_dim == 384 and fz.latent_ndim == 2
    assert all(not p.requires_grad for p in fz.parameters())
    assert torch.allclose(fz(images), ref, atol=1e-6)
    assert not callable(getattr(fz, "residual_penalty", None))  # no penalty in the transfer run
    fz.train()
    assert not fz.inner.training
    with torch.no_grad():
        e2.w_zero.weight.zero_()


# ---- objective hooks (no DINOv2 needed) ------------------------------------------------------------------------
class FakeE2(torch.nn.Module):
    def __init__(self, pen):
        super().__init__()
        self.pen = torch.nn.Parameter(torch.tensor(float(pen)))
        self.last_rel_residual = torch.tensor(0.25)

    def residual_penalty(self):
        return self.pen * 1.0


def test_t0_onestep_equals_t3_without_noise_and_is_not_upstream_for_trainable_encoders():
    m, (obs, act) = FakeWM(), make_batch(F=3)
    l0, c0 = t0_onestep.compute_loss(m, obs, act, cfg_for("t0_onestep"))
    l3, _ = t3_perturb.compute_loss(m, obs, act, cfg_for("t3_perturb", noise_std=0.0))
    assert torch.allclose(l0, l3)
    cfg = OmegaConf.create({"objective": {"name": "t0_onestep"}, "model": {"train_encoder": False}})
    assert objectives.is_upstream(cfg)
    cfg.model.train_encoder = True
    assert not objectives.is_upstream(cfg)
    assert objectives.window_pred_frames(cfg) == 1
    l_reg, c_reg = objectives.compute_loss(m, obs, act, cfg)
    assert torch.allclose(l_reg, l0) and "residual_penalty" not in c_reg


def test_residual_penalty_is_added_for_e2_encoders_in_every_objective():
    m, (obs, act) = FakeWM(), make_batch(F=2 + 6)
    m.encoder = FakeE2(0.5)
    for name, kw in [("t0_onestep", {}), ("t1_unroll", {"K": 6}), ("t3_perturb", {"noise_std": 0.1}),
                     ("t2v2_consistency", {"K": 6, "k_offset": 3, "lambda": 0.1, "min_short_steps": 1})]:
        cfg = cfg_for(name, **kw)
        torch.manual_seed(3)  # T3 draws noise: same draw for both calls
        loss, comps = objectives.compute_loss(m, obs, act, cfg, t_epoch=5.0)
        torch.manual_seed(3)
        base, _ = objectives.OBJECTIVES[name](m, obs, act, cfg, True, t_epoch=5.0)
        assert torch.allclose(loss, base + 0.5), name
        assert float(comps["residual_penalty"]) == 0.5 and float(comps["rel_residual"]) == 0.25
        loss.backward()
        assert m.encoder.pen.grad is not None
        m.zero_grad(set_to_none=True)


def test_saved_e2_encoder_loads_in_a_fresh_process(encoders, images, tmp_path):
    """The checkpoint pickles DINOv2 classes (`dinov2.*`, only on sys.path while torch.hub.load runs) — compat makes them
    importable so rswm.eval / the transfer encoder can torch.load an E2 checkpoint (smoke failure of 2026-11-12)."""
    import subprocess, sys
    _, e2 = encoders
    (tmp_path / "checkpoints").mkdir()
    torch.save({"encoder": e2, "epoch": 1}, tmp_path / "checkpoints" / "model_latest.pth")
    code = ("from rswm import compat; compat.setup_upstream(); import torch; "
            f"c = torch.load({str(tmp_path / 'checkpoints' / 'model_latest.pth')!r}, weights_only=False, map_location='cpu'); "
            "print(type(c['encoder']).__name__)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**__import__('os').environ, "RSWM_FORCE_MUJOCO_STUB": "1"})
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("DinoV2CtrlEncoder")
