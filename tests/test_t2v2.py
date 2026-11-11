"""T2-v2 / T4 objectives (λ/10, warm-up schedule, min_short_steps) and the suspected-collapse check."""
import json

import torch
from omegaconf import OmegaConf

from rswm import objectives
from rswm.eval import collapse_check
from rswm.objectives import t2v2_consistency as v2
from tests.test_objectives import A, E, P, FakeWM, cfg_for, make_batch

torch.manual_seed(0)
V2 = dict(K=6, k_offset=2, min_short_steps=1, warmup={"zero_epochs": 2, "ramp_epochs": 1}, **{"lambda": 0.1})


def test_lambda_schedule_zero_then_ramp_then_constant():
    f = lambda t: v2.lambda_schedule(t, 0.1, 2, 1)
    assert f(0.0) == 0.0 and f(1.0) == 0.0 and f(1.999) == 0.0      # epochs 1-2: off
    assert abs(f(2.0) - 0.0) < 1e-9 and abs(f(2.5) - 0.05) < 1e-9   # inside epoch 3: linear 0 -> λ
    assert abs(f(2.999) - 0.0999) < 1e-9
    assert f(3.0) == 0.1 and f(10.0) == 0.1                         # epoch 4 on: constant
    assert v2.lambda_schedule(None, 0.1) == 0.1                     # no schedule info -> full λ
    assert v2.lambda_schedule(0.5, 0.1, 0, 0) == 0.1                # warm-up disabled


def test_overlap_steps_min_short_steps():
    assert v2.overlap_steps(10, 5, 1) == [0, 1, 2, 3, 4]
    assert v2.overlap_steps(10, 5, 5) == [4]           # only the last overlap frame (m = 5)
    assert v2.overlap_steps(10, 5, 3) == [2, 3, 4]
    for bad in [(10, 5, 6), (10, 10, 1)]:
        try:
            v2.overlap_steps(*bad); assert False, bad
        except ValueError:
            pass


def test_v2_with_full_overlap_and_lambda_equals_t2():
    m, (obs, act) = FakeWM(), make_batch(F=2 + 6)
    l_t2, c_t2 = objectives.compute_loss(m, obs, act, cfg_for("t2_consistency", K=6, k_offset=2, **{"lambda": 0.1}))
    l_v2, c_v2 = objectives.compute_loss(m, obs, act, cfg_for("t2v2_consistency", **V2), t_epoch=5.0)
    assert torch.allclose(l_t2, l_v2) and torch.allclose(c_t2["consistency_loss"], c_v2["consistency_loss"])
    assert torch.allclose(c_t2["unroll_loss"], c_v2["unroll_loss"])


def test_v2_warmup_removes_consistency_from_the_total():
    m, (obs, act) = FakeWM(), make_batch(F=2 + 6)
    cfg = cfg_for("t2v2_consistency", **V2)
    l0, c0 = objectives.compute_loss(m, obs, act, cfg, t_epoch=1.5)   # epoch 2: λ = 0
    l1, c1 = objectives.compute_loss(m, obs, act, cfg, t_epoch=2.5)   # mid epoch 3: λ = 0.05
    l2, c2 = objectives.compute_loss(m, obs, act, cfg, t_epoch=4.0)   # λ = 0.1
    assert c0["consistency_lambda"].item() == 0.0 and torch.allclose(l0, c0["unroll_loss"])  # FakeWM has no decoder
    assert torch.allclose(c0["consistency_loss"], c1["consistency_loss"])  # logged unweighted either way
    assert torch.allclose(l1 - l0, 0.05 * c1["consistency_loss"]) and torch.allclose(l2 - l0, 0.1 * c2["consistency_loss"])
    # validation uses the λ of the epoch end
    lv, cv = objectives.compute_loss(m, obs, act, cfg, train=False, t_epoch=3.0)
    assert abs(cv["consistency_lambda"].item() - 0.1) < 1e-6


def test_v2_min_short_steps_uses_only_late_overlap_frames():
    m, (obs, act) = FakeWM(), make_batch(F=2 + 6)
    cfg_all = cfg_for("t2v2_consistency", **{**V2, "min_short_steps": 1})
    cfg_last = cfg_for("t2v2_consistency", **{**V2, "min_short_steps": 4})  # overlap = 4 -> m=4 only
    _, c_all = objectives.compute_loss(m, obs, act, cfg_all, t_epoch=5.0)
    _, c_last = objectives.compute_loss(m, obs, act, cfg_last, t_epoch=5.0)
    # recompute the single-frame term by hand: last long-branch output vs short branch unrolled 4 steps from frame 2
    z = m.encode(obs, act)
    from rswm.objectives.common import obs_channels, unroll
    pa = unroll(m, z, act, 0, 6)
    with torch.no_grad():
        pb = unroll(m, z, act, 2, 4)
    ref = m.emb_criterion(obs_channels(m, pa[5][:, -1]), obs_channels(m, pb[3][:, -1]).detach())
    assert torch.allclose(c_last["consistency_loss"], ref)
    assert not torch.allclose(c_all["consistency_loss"], c_last["consistency_loss"])
    try:
        objectives.compute_loss(m, obs, act, cfg_for("t2v2_consistency", **{**V2, "min_short_steps": 5}), t_epoch=5.0)
        assert False, "min_short_steps > overlap must fail"
    except ValueError:
        pass


def test_t4_equals_v2_without_noise_and_noise_only_on_context_inputs():
    m, (obs, act) = FakeWM(), make_batch(F=2 + 6)
    cfg0 = cfg_for("t4_noise_consistency", noise_std=0.0, **V2)
    cfg1 = cfg_for("t4_noise_consistency", noise_std=0.5, **V2)
    l_v2, c_v2 = objectives.compute_loss(m, obs, act, cfg_for("t2v2_consistency", **V2), t_epoch=5.0)
    l_0, _ = objectives.compute_loss(m, obs, act, cfg0, t_epoch=5.0)
    assert torch.allclose(l_v2, l_0)
    l_1, c_1 = objectives.compute_loss(m, obs, act, cfg1, t_epoch=5.0)
    assert not torch.allclose(l_1, l_v2)                                   # noise changes the training loss
    l_val, _ = objectives.compute_loss(m, obs, act, cfg1, train=False, t_epoch=5.0)
    assert torch.allclose(l_val, l_v2)                                      # validation is clean
    assert objectives.window_pred_frames(cfg1) == 6
    l_1.backward(); assert m.lin.weight.grad is not None


def _write_eval(tmp_path, asens, pos1):
    d = tmp_path / "ev"; d.mkdir(parents=True)
    s = {"action_sens": {"20": {"mean": asens}}, "state_pos": {"1": {"mean": pos1}}, "meta": {}}
    (d / "metrics.json").write_text(json.dumps(s)); return d


def test_collapse_check_flags_and_notes(tmp_path):
    ref = _write_eval(tmp_path / "r", 0.9, 9.5)
    ok = _write_eval(tmp_path / "a", 0.8, 12.0)
    bad_a = _write_eval(tmp_path / "b", 0.01, 12.0)
    bad_p = _write_eval(tmp_path / "c", 0.8, 30.0)
    note = tmp_path / "notes.md"
    r0 = collapse_check.main([str(ok), "--ref", str(ref), "--note", str(note), "--label", "ok"])
    r1 = collapse_check.main([str(bad_a), "--ref", str(ref), "--note", str(note), "--label", "bad-a"])
    r2 = collapse_check.main([str(bad_p), "--ref_pos_h1", "9.5", "--note", str(note)])
    assert not r0["suspected_collapse"] and r1["suspected_collapse"] and r2["suspected_collapse"]
    assert "action_sens" in r1["reasons"][0] and "state_pos" in r2["reasons"][0]
    assert json.load(open(ok / "collapse_check.json"))["ref_pos_h1"] == 9.5
    lines = note.read_text().strip().splitlines()
    assert len(lines) == 3 and "疑似塌缩" in lines[1] and "疑似塌缩" not in lines[0]
