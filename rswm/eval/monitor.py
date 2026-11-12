"""Per-epoch collapse monitor for the training loop (T2-v2, E2): on a fixed set of validation trajectories,
roll the model out `horizon` steps and report the action sensitivity (metrics.action_sensitivity, foreign actions
from the previous trajectory of the set) and the probe position error at h=1 (and h=horizon) — the two quantities
that exposed T2's collapse (action sensitivity ≈ 0.01, 35 px at step 1). Same conventions as rswm.eval.rollout
(model steps = frameskip raw steps, context = num_hist frames, start = raw frame 0).

    monitor_validation(model, dset, num_hist, frameskip, horizon=10, n_traj=20, probe_path=None, device, batch_size)
        -> {"action_sens_h1": .., "action_sens_h5": .., "action_sens_h<H>": .., "state_pos_h1": .., "state_pos_h<H>": ..,
            "state_pos_floor_h1": .., "latent_frame_var": .., ["rel_residual": ..,] "n_traj": n, "horizon": H}
           (state keys only when a probe is given and found; rel_residual only for E2 encoders)
    latent_frame_var: variance of the real-frame visual latents across the frames of a trajectory, averaged over
    trajectories, tokens and channels (E2 design §5: a trainable encoder can collapse all frames to one vector;
    this tends to 0 then. E0's value is the reference since its latents never change).
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import torch

from rswm.eval import metrics as M
from rswm.eval.rollout import load_window, rollout_latents


def _probe(probe_path: Optional[str], device: str):
    if not probe_path or not os.path.exists(str(probe_path)):
        return None
    from rswm.eval.probe import load_probe

    return load_probe(str(probe_path), device)


@torch.no_grad()
def monitor_validation(model, dset, num_hist: int, frameskip: int, horizon: int = 10, n_traj: int = 20,
                       probe_path: Optional[str] = None, device: str = "cuda", batch_size: int = 10) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    n_frames = num_hist + horizon
    min_len = (n_frames - 1) * frameskip + 1
    idx = [i for i in range(len(dset)) if dset.get_seq_length(i) >= min_len][:n_traj]  # as many as the split has
    if len(idx) < 2:  # action sensitivity needs a partner trajectory
        if was_training:
            model.train()
        return {"n_traj": float(len(idx)), "horizon": float(horizon)}
    windows = [load_window(dset, i, 0, n_frames, frameskip) for i in idx]
    obs_all = {k: torch.stack([w[0][k] for w in windows]) for k in windows[0][0]}
    act_all = torch.stack([w[1] for w in windows])
    state_all = torch.stack([w[2] for w in windows])
    n = len(windows)
    perm = torch.roll(torch.arange(n), shifts=1)

    z_true: List[torch.Tensor] = []
    for b in range(0, n, batch_size):
        obs = {k: v[b : b + batch_size].to(device).float() for k, v in obs_all.items()}
        z_true.append(model.encode_obs(obs)["visual"].cpu())
    z_true_t = torch.cat(z_true)                                   # (n, n_frames, N, E)
    latent_frame_var = z_true_t.float().var(dim=1, unbiased=False).mean().item()
    rel_residual = getattr(getattr(model, "encoder", None), "last_rel_residual", None)

    sens, z_pred = [], []
    for b in range(0, n, batch_size):
        sl = slice(b, min(b + batch_size, n))
        obs = {k: v[sl].to(device).float() for k, v in obs_all.items()}
        act = act_all[sl].to(device)
        zp = rollout_latents(model, obs, act, num_hist)["visual"]
        act_p = torch.cat([act[:, :num_hist], act_all[perm[sl]][:, num_hist:].to(device)], 1)
        zp_p = rollout_latents(model, obs, act_p, num_hist)["visual"]
        zt = z_true_t[sl, num_hist:].to(device)
        zt_p = z_true_t[perm[sl], num_hist:].to(device)
        sens.append(M.action_sensitivity(zp, zp_p, zt, zt_p, "mse").cpu())
        z_pred.append(zp.cpu())
    sens_t = torch.cat(sens)                                       # (n, H)
    out: Dict[str, float] = {"n_traj": float(n), "horizon": float(horizon)}
    for h in sorted({1, min(5, horizon), horizon}):
        out[f"action_sens_h{h}"] = sens_t[:, h - 1].mean().item()
    out["latent_frame_var"] = latent_frame_var
    if rel_residual is not None:
        out["rel_residual"] = float(rel_residual)

    probe = _probe(probe_path, device)
    if probe is not None:
        from rswm.eval.probe import ANGLE_DIMS, POS_PAIRS

        env = probe.env
        cols = [i for _, i, _ in probe.spec]
        s_true = state_all[:, num_hist:][..., cols].float()
        e_pred = M.state_err(probe.predict(torch.cat(z_pred).to(device)).cpu(), s_true, POS_PAIRS[env], ANGLE_DIMS[env])
        e_true = M.state_err(probe.predict(z_true_t[:, num_hist:].to(device)).cpu(), s_true, POS_PAIRS[env], ANGLE_DIMS[env])
        for h in sorted({1, horizon}):
            out[f"state_pos_h{h}"] = e_pred["pos"][:, h - 1].mean().item()
        out["state_pos_floor_h1"] = e_true["pos"][:, 0].mean().item()
    if was_training:
        model.train()
    return out


def format_monitor(m: Dict[str, float]) -> str:
    keys = [k for k in m if k.startswith(("action_sens", "state_pos", "latent_frame_var", "rel_residual"))]
    return f"n={int(m['n_traj'])} h={int(m['horizon'])}: " + "  ".join(f"{k}={m[k]:.4g}" for k in keys)
