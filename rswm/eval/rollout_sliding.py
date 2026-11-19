"""Sliding-start open-loop rollout evaluation on a trajectory split (main experiment E0-T0 vs E2-T0, 2026-11-17).

    python -m rswm.eval.rollout_sliding --run_dir <run> --ckpt step10973 [--split valid --stride 10 --horizon 20
                                        --out_dir <run>/eval/valid_slide10_h20_<ckpt> --traj_file configs/eval_sets/pusht_scenes_h20.json]

Every trajectory of the split contributes one window per start s = 0, stride, 2·stride, … (raw steps); a window has
`num_hist` context frames and as many rollout steps as the trajectory still allows, capped at --horizon (frame-skipped as in
training). Windows therefore have DIFFERENT horizons h_w; all per-step arrays are stored (n_windows, horizon) with NaN beyond
h_w and a boolean `mask`. The statistical unit is the trajectory (= scene on the Push-T valid split: 21 distinct initial states),
stored per window as `traj_idx`; n_scenes(t) and n_windows(t) are written to metrics.json.
Metrics per window and step: latent_mse / latent_cos / proprio_mse vs the true latents, action sensitivity (the future actions of
a window of ANOTHER trajectory with at least the same horizon; never a replay of the same scene). Pixel metrics are not computed
(no decoder needed). latents.pt (z_pred / z_true / states, NaN-padded) feeds `rswm.eval.probe apply` and
`rswm.eval.baseline_relative` unchanged; `rswm.eval.e0e2_report` does the scene-level statistics.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from einops import rearrange

from rswm import compat
from rswm.eval import metrics as M
from rswm.eval.rollout import load_traj_datasets, load_world_model, rollout_latents

compat.setup_upstream()


def plan_windows(lengths: List[int], n_ctx: int, fs: int, stride: int, H: int, min_h: int = 1) -> List[Tuple[int, int, int]]:
    """(trajectory position, raw start, horizon) for every window; horizon = min(H, frames available after the context)."""
    out = []
    for i, L in enumerate(lengths):
        for s in range(0, L, stride):
            h = min(H, (L - 1 - s) // fs - (n_ctx - 1))
            if h >= min_h:
                out.append((i, s, h))
    return out


@torch.no_grad()
def encode_trajectory(model, obs: Dict[str, torch.Tensor], device: str, bs: int = 64):
    zs_v, zs_p, rel = [], [], []
    T = obs["visual"].shape[0]
    for b in range(0, T, bs):
        o = {k: v[b : b + bs].unsqueeze(0).to(device).float() for k, v in obs.items()}
        z = model.encode_obs(o)
        zs_v.append(z["visual"][0].half().cpu()); zs_p.append(z["proprio"][0].cpu())
        r = getattr(model.encoder, "last_rel_residual", None)
        if r is not None:
            rel.append(float(r))
    return torch.cat(zs_v), torch.cat(zs_p), rel


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True); ap.add_argument("--ckpt", default="latest", help="checkpoints/model_<ckpt>.pth")
    ap.add_argument("--split", default="valid"); ap.add_argument("--stride", type=int, default=10); ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--n_traj", type=int, default=0, help="0 = all trajectories of the split"); ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--traj_file", default=None, help='JSON {"traj_idx": [...]} — explicit trajectory list (scene-level eval sets, rswm.eval.pusht_scenes); overrides --n_traj')
    ap.add_argument("--out_dir", default=None); ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    t0 = time.time()
    device = a.device if torch.cuda.is_available() else "cpu"
    model, train_cfg, ckpt_epoch = load_world_model(a.run_dir, a.ckpt, device)
    n_ctx, fs, H = int(train_cfg.num_hist), int(train_cfg.frameskip), int(a.horizon)
    dset = load_traj_datasets(train_cfg)[a.split]
    if a.traj_file:
        traj_ids = [int(i) for i in json.load(open(a.traj_file))["traj_idx"]]
    else:
        traj_ids = list(range(len(dset) if not a.n_traj else min(a.n_traj, len(dset))))
    n_traj = len(traj_ids)
    lengths = [int(dset.get_seq_length(j)) for j in traj_ids]
    windows = plan_windows(lengths, n_ctx, fs, a.stride, H)
    out_dir = Path(a.out_dir) if a.out_dir else Path(a.run_dir) / "eval" / f"{a.split}_slide{a.stride}_h{H}_{a.ckpt}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[slide] {train_cfg.env.name} {a.split}: {n_traj} trajectories, {len(windows)} windows (stride {a.stride}, horizon ≤ {H}), "
          f"context {n_ctx}, frameskip {fs}, ckpt {a.ckpt} (epoch {ckpt_epoch}), device {device}")

    # pass 0: decode + encode every trajectory once (frames on the stride-fs grid from raw frame 0; starts are multiples of fs) ----
    assert a.stride % fs == 0, "stride must be a multiple of frameskip so that windows lie on one frame grid"
    traj: Dict[int, dict] = {}
    rel_res = []
    for i in range(n_traj):
        obs, act, state, _ = dset[traj_ids[i]]
        grid = torch.arange(0, lengths[i], fs)
        o = {k: v[grid] for k, v in obs.items()}
        zv, zp, rel = encode_trajectory(model, o, device)
        rel_res += rel
        traj[i] = {"obs": {k: (v.half() if k == "visual" else v.float()) for k, v in o.items()}, "act": act, "state": state[grid].float(), "zv": zv, "zp": zp}
        if (i + 1) % 5 == 0:
            print(f"[slide] encoded {i + 1}/{n_traj} trajectories, {time.time() - t0:.0f} s")

    # window tensors -------------------------------------------------------------------------------------------------
    n, N, E = len(windows), traj[0]["zv"].shape[1], traj[0]["zv"].shape[2]
    P, D = traj[0]["zp"].shape[1], traj[0]["state"].shape[1]
    A = traj[0]["act"].shape[1] * fs
    F = n_ctx + H
    z_true = torch.full((n, F, N, E), float("nan"), dtype=torch.float16)
    p_true = torch.full((n, F, P), float("nan")); state = torch.full((n, F, D), float("nan"))
    act_all = torch.zeros(n, F - 1, A)
    z_pred = torch.full((n, H, N, E), float("nan"), dtype=torch.float16); p_pred = torch.full((n, H, P), float("nan"))
    curves = {k: np.full((n, H), np.nan, dtype=np.float32) for k in ("latent_mse", "latent_cos", "proprio_mse", "action_sens")}
    mask = np.zeros((n, H), dtype=bool)
    for w, (i, s, h) in enumerate(windows):
        g0 = s // fs; nf = n_ctx + h
        z_true[w, :nf] = traj[i]["zv"][g0 : g0 + nf]; p_true[w, :nf] = traj[i]["zp"][g0 : g0 + nf]; state[w, :nf] = traj[i]["state"][g0 : g0 + nf]
        act_all[w, : nf - 1] = rearrange(traj[i]["act"][s : s + (nf - 1) * fs], "(n f) d -> n (f d)", f=fs)
        mask[w, :h] = True
    pos_of = np.array([i for i, _, _ in windows]); traj_of = np.array([traj_ids[i] for i, _, _ in windows])  # position in traj_ids / dataset index
    start_of = np.array([s for _, s, _ in windows]); h_of = np.array([h for _, _, h in windows])
    # action-sensitivity partner: a window of another trajectory with horizon >= h_w (round-robin among candidates) -------
    rng = np.random.default_rng(0)
    partner = np.full(n, -1)
    for w in range(n):
        cand = np.where((traj_of != traj_of[w]) & (h_of >= h_of[w]))[0]
        if len(cand):
            partner[w] = int(rng.choice(cand))

    # pass 1: rollouts, grouped by horizon ----------------------------------------------------------------------------
    for h in sorted(set(h_of.tolist())):
        idx = np.where(h_of == h)[0]
        for b in range(0, len(idx), a.batch_size):
            sl = idx[b : b + a.batch_size]
            nf = n_ctx + h
            obs = {k: torch.stack([traj[pos_of[w]]["obs"][k][start_of[w] // fs : start_of[w] // fs + nf] for w in sl]).to(device).float() for k in traj[0]["obs"]}
            act = act_all[sl, : nf - 1].to(device)
            zt = z_true[sl, n_ctx:nf].to(device).float(); pt = p_true[sl, n_ctx:nf].to(device)
            zp = rollout_latents(model, obs, act, n_ctx)
            curves["latent_mse"][sl, :h] = M.latent_err(zp["visual"], zt, "mse").cpu().numpy()
            curves["latent_cos"][sl, :h] = M.latent_err(zp["visual"], zt, "cos").cpu().numpy()
            curves["proprio_mse"][sl, :h] = ((zp["proprio"] - pt) ** 2).mean(-1).cpu().numpy()
            z_pred[sl, :h] = zp["visual"].half().cpu(); p_pred[sl, :h] = zp["proprio"].cpu()
            ok = partner[sl] >= 0
            if ok.any():
                sl_ok, pr = sl[ok], partner[sl][ok]
                act_p = torch.cat([act[ok][:, :n_ctx], act_all[pr, n_ctx : nf - 1].to(device)], 1)  # same context actions, foreign future
                zp_p = rollout_latents(model, {k: v[ok] for k, v in obs.items()}, act_p, n_ctx)
                zt_p = z_true[pr, n_ctx:nf].to(device).float()
                curves["action_sens"][sl_ok, :h] = M.action_sensitivity(zp["visual"][ok], zp_p["visual"], zt[ok], zt_p, "mse").cpu().numpy()
        print(f"[slide] horizon {h}: {len(idx)} windows done, {time.time() - t0:.0f} s")

    # summaries --------------------------------------------------------------------------------------------------------
    hs = sorted(set([1, 5, 10, 15, 20, 25, 30, 40, H]))
    hs = [x for x in hs if x <= H]
    summary: Dict[str, object] = {k: M.summarize(torch.from_numpy(v), hs) for k, v in curves.items()}
    n_scenes_t = [int(len(set(traj_of[mask[:, t]].tolist()))) for t in range(H)]
    n_windows_t = [int(mask[:, t].sum()) for t in range(H)]
    summary["tau_ref_step1_mse"] = float(np.nanmean(curves["latent_mse"][:, 0]))
    if rel_res:
        summary["rel_residual"] = {"mean": float(np.mean(rel_res)), "n_batches": len(rel_res)}
    summary["meta"] = {"run_dir": str(a.run_dir), "ckpt": a.ckpt, "epoch": ckpt_epoch, "env": str(train_cfg.env.name), "split": a.split,
                       "n_traj": n, "n_trajectories": n_traj, "n_windows": n, "stride": a.stride, "num_hist": n_ctx, "frameskip": fs, "horizon": H,
                       "n_scenes_t": n_scenes_t, "n_windows_t": n_windows_t, "lengths": lengths, "seconds": round(time.time() - t0, 1),
                       "sliding": True, "traj_idx": traj_of.tolist(), "traj_file": str(a.traj_file or ""), "traj_ids": traj_ids}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=1))
    np.savez(out_dir / "curves.npz", **curves, mask=mask, traj_idx=traj_of, start=start_of, h_w=h_of, partner=partner)
    torch.save({"z_pred": z_pred, "z_true": z_true, "proprio_pred": p_pred, "proprio_true": p_true, "state": state, "traj_idx": torch.from_numpy(traj_of),
                "start": torch.from_numpy(start_of), "h_w": torch.from_numpy(h_of)}, out_dir / "latents.pt")
    print(f"[slide] done in {time.time() - t0:.0f} s -> {out_dir}; n_scenes(t) = {n_scenes_t}")
    print("  latent_mse " + "  ".join(f"h{h}={v['mean']:.4g}(n{v['n']})" for h, v in summary["latent_mse"].items()))


if __name__ == "__main__":
    main()
