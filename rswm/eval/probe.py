"""Phase 1: physical-state probe (PROJECT_BRIEF §5.2 metric 5, `state_err`).

A small probe maps the encoder's patch latents (N, E) of ONE frame to the dataset's physical state
(Push-T: agent x/y, block x/y, block angle). It is trained only on latents of REAL frames and is
frozen afterwards; applied to predicted latents it turns latent error into position / angle error.
Because every variant of the final matrix uses the same frozen DINOv2 encoder (E0), one probe per
environment serves all runs.

    python -m rswm.eval.probe fit   --run_dir <any run with that encoder> --out <probe_dir> [--n_traj 400 --stride 40 --exclude 2929:2979 --check 1000:1020]
    python -m rswm.eval.probe apply --probe <probe_dir>/probe.pt --eval_dir <run_dir>/eval/<...>  [more eval dirs]

`fit` writes probe.pt + probe_fit.json (held-out R² / errors on real latents = the probe's own noise floor);
`apply` reads latents.pt of an evaluation directory and adds state_pos / state_angle curves to curves.npz and
metrics.json (and the probe floor on the true latents as state_pos_floor / state_angle_floor).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn

from rswm import compat
from rswm.eval import metrics as M

compat.setup_upstream()

# which state dimensions the probe predicts, per environment: (name, index, kind)
STATE_SPEC = {
    "pusht": [("agent_x", 0, "pos"), ("agent_y", 1, "pos"), ("block_x", 2, "pos"), ("block_y", 3, "pos"), ("block_angle", 4, "angle")],
    "wall": [("x", 0, "pos"), ("y", 1, "pos")],
    "point_maze": [("x", 0, "pos"), ("y", 1, "pos")],
}
POS_PAIRS = {"pusht": ((0, 1), (2, 3)), "wall": ((0, 1),), "point_maze": ((0, 1),)}
ANGLE_DIMS = {"pusht": (4,), "wall": (), "point_maze": ()}


class StateProbe(nn.Module):
    """Keypoint read-out that keeps the patch grid: per-patch MLP -> one logit map per position target ->
    spatial softmax over the 14x14 patches -> expected grid position (+ a softmax-weighted sub-patch offset)
    -> learnable affine map to dataset units. Angles are read from the features attention-pooled by the
    block's own softmax map and predicted as (sin, cos). This generalises to unseen trajectories, which a
    mean/max-pooled MLP did not (2 px on fitted trajectories vs 20-45 px on unseen ones, 2026-11-09)."""

    def __init__(self, emb_dim: int, spec: Sequence, hidden: int = 128, patch_dim: int = 128, grid: int | None = None):
        super().__init__()
        self.spec = list(spec)
        self.pos_j = [j for j, (_, _, k) in enumerate(self.spec) if k == "pos"]
        self.ang_j = [j for j, (_, _, k) in enumerate(self.spec) if k == "angle"]
        # position targets come in (x, y) pairs: keypoint i = spec entries pos_j[2i], pos_j[2i+1]
        assert len(self.pos_j) % 2 == 0, "position dims must come in (x, y) pairs"
        self.n_kp = len(self.pos_j) // 2
        self.grid = grid
        self.patch = nn.Sequential(nn.Linear(emb_dim, patch_dim), nn.GELU(), nn.Linear(patch_dim, patch_dim), nn.GELU())
        self.logits = nn.Linear(patch_dim, self.n_kp)            # one heat-map per keypoint
        self.offset = nn.Linear(patch_dim, 2 * self.n_kp)        # sub-patch refinement (grid units)
        self.ang_head = nn.Sequential(nn.Linear(patch_dim, hidden), nn.GELU(), nn.Linear(hidden, 2 * len(self.ang_j)))
        self.ang_kp = nn.Parameter(torch.zeros(len(self.ang_j), dtype=torch.long), requires_grad=False)  # which keypoint pools the angle
        # affine map from normalised grid coordinates in [0, 1] to dataset units, initialised in `init_affine`
        self.scale = nn.Parameter(torch.ones(self.n_kp, 2))
        self.shift = nn.Parameter(torch.zeros(self.n_kp, 2))
        self.register_buffer("mean", torch.zeros(len(self.spec)))  # standardisation of the regression targets
        self.register_buffer("std", torch.ones(len(self.spec)))

    @torch.no_grad()
    def init_affine(self, state: torch.Tensor) -> None:
        """affine init from the training states: grid [0,1] -> [min, max] of every position dim."""
        for i in range(self.n_kp):
            for d in range(2):
                v = state[:, self.spec[self.pos_j[2 * i + d]][1]]
                lo, hi = v.min(), v.max()
                self.scale[i, d] = hi - lo
                self.shift[i, d] = lo
        for j, idx in enumerate([self.spec[j][1] for j in self.pos_j]):
            self.mean[self.pos_j[j]] = state[:, idx].mean(); self.std[self.pos_j[j]] = state[:, idx].std().clamp_min(1e-6)
        if self.ang_j:  # the angle belongs to the LAST keypoint by default (Push-T: the block)
            self.ang_kp.fill_(self.n_kp - 1)

    def _grid_centers(self, N: int, device, dtype) -> torch.Tensor:
        g = self.grid or int(round(math.sqrt(N)))
        ys, xs = torch.meshgrid(torch.arange(g, device=device, dtype=dtype), torch.arange(g, device=device, dtype=dtype), indexing="ij")
        return torch.stack([(xs + 0.5) / g, (ys + 0.5) / g], -1).reshape(N, 2)  # (N, 2) in [0, 1], x = column

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z (..., N, E) -> standardised targets (..., n_out): positions in dataset units (standardised), then sin/cos per angle"""
        h = self.patch(z)                                   # (..., N, P)
        N = z.shape[-2]
        attn = torch.softmax(self.logits(h), dim=-2)        # (..., N, K)
        centers = self._grid_centers(N, z.device, h.dtype)  # (N, 2)
        exp_pos = torch.einsum("...nk,nd->...kd", attn, centers)                      # (..., K, 2)
        off = self.offset(h).unflatten(-1, (self.n_kp, 2))                            # (..., N, K, 2)
        exp_off = torch.einsum("...nk,...nkd->...kd", attn, off) / (self.grid or math.sqrt(N))
        pos = (exp_pos + exp_off) * self.scale + self.shift                           # dataset units
        cols = []
        for i in range(self.n_kp):
            for d in range(2):
                j = self.pos_j[2 * i + d]
                cols.append((pos[..., i, d] - self.mean[j]) / self.std[j])
        if self.ang_j:
            pooled = torch.einsum("...nk,...np->...kp", attn, h)                      # (..., K, P)
            ang = self.ang_head(pooled[..., self.ang_kp[0], :])                       # (..., 2 * n_ang)
            cols += [ang[..., i] for i in range(ang.shape[-1])]
        return torch.stack(cols, -1)

    def targets(self, state: torch.Tensor) -> torch.Tensor:
        """dataset state (..., D) -> standardised regression targets (..., n_out), same column order as forward"""
        cols = [(state[..., self.spec[j][1]] - self.mean[j]) / self.std[j] for j in self.pos_j]
        for j in self.ang_j:
            v = state[..., self.spec[j][1]]
            cols += [torch.sin(v), torch.cos(v)]
        return torch.stack(cols, -1)

    @torch.no_grad()
    def predict(self, z: torch.Tensor, chunk: int = 512) -> torch.Tensor:
        """latents (..., N, E) -> state in dataset units (..., len(spec)) in spec order, angles wrapped to [0, 2π)"""
        flat = z.reshape(-1, *z.shape[-2:])
        outs = [self(flat[i : i + chunk].float()) for i in range(0, flat.shape[0], chunk)]
        y = torch.cat(outs).reshape(*z.shape[:-2], -1)
        out = torch.zeros(*z.shape[:-2], len(self.spec), device=z.device, dtype=y.dtype)
        for c, j in enumerate(self.pos_j):
            out[..., j] = y[..., c] * self.std[j] + self.mean[j]
        c = len(self.pos_j)
        for j in self.ang_j:
            out[..., j] = torch.remainder(torch.atan2(y[..., c], y[..., c + 1]), 2 * math.pi); c += 2
        return out


# ----------------------------------------------------------------------------- fit
@torch.no_grad()
def encode_dataset_frames(model, dset, traj_ids: Sequence[int], frameskip: int, max_frames_per_traj: int, device: str):
    """Real-frame latents (n_frames, N, E) fp16, states (n_frames, D) and the owning trajectory index of every frame."""
    zs, ss, owner = [], [], []
    for k, i in enumerate(traj_ids):
        obs, _, state, _ = dset[i]
        sel = torch.arange(0, obs["visual"].shape[0], frameskip)[:max_frames_per_traj]
        o = {kk: v[sel].unsqueeze(0).to(device).float() for kk, v in obs.items()}
        zs.append(model.encode_obs(o)["visual"][0].half().cpu()); ss.append(state[sel]); owner.append(torch.full((len(sel),), k))
        if (k + 1) % 50 == 0:
            print(f"[probe] encoded {k + 1}/{len(traj_ids)} trajectories")
    return torch.cat(zs), torch.cat(ss), torch.cat(owner)


def fit_probe(z: torch.Tensor, s: torch.Tensor, owner: torch.Tensor, spec, env: str, epochs: int = 60, batch_size: int = 256,
              lr: float = 1e-3, hidden: int = 128, patch_dim: int = 128, device: str = "cuda", seed: int = 0, verbose: bool = True):
    """Train a StateProbe on real-frame latents z (n, N, E) with states s (n, D); `owner` (n,) = fitting trajectory index of each
    frame, 10 % of the trajectories are held out for the reported validation error. Returns (probe, report)."""
    n = z.shape[0]
    g = torch.Generator().manual_seed(seed)
    n_fit_traj = int(owner.max().item()) + 1
    n_val_traj = max(1, n_fit_traj // 10)
    val_traj = set(torch.randperm(n_fit_traj, generator=g)[:n_val_traj].tolist())
    is_val = torch.tensor([o in val_traj for o in owner.tolist()])
    val_i, tr_i = torch.nonzero(is_val).flatten(), torch.nonzero(~is_val).flatten()
    probe = StateProbe(z.shape[-1], spec, hidden, patch_dim).to(device)
    probe.init_affine(s[tr_i].to(device))
    opt = torch.optim.AdamW([p for p in probe.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    zt, st = z.to(device), s.to(device)
    for ep in range(epochs):
        probe.train()
        idx = tr_i[torch.randperm(len(tr_i), generator=g)]
        tot = 0.0
        for b in range(0, len(idx), batch_size):
            bi = idx[b : b + batch_size].to(device)
            loss = torch.nn.functional.mse_loss(probe(zt[bi].float()), probe.targets(st[bi]))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(bi)
        sched.step()
        if verbose and ((ep + 1) % 10 == 0 or ep == 0):
            probe.eval()
            with torch.no_grad():
                vl = torch.nn.functional.mse_loss(probe(zt[val_i.to(device)].float()), probe.targets(st[val_i.to(device)])).item()
            print(f"[probe] epoch {ep + 1}/{epochs} train {tot / len(idx):.4f} val {vl:.4f}")
    probe.eval()
    pred = probe.predict(zt[val_i.to(device)]).cpu()
    true = st[val_i.to(device)].cpu()[:, [idx for _, idx, _ in spec]]
    err = M.state_err(pred.unsqueeze(0), true.unsqueeze(0), POS_PAIRS[env], ANGLE_DIMS[env] if env in ANGLE_DIMS else ())
    report = {"env": env, "n_frames": n, "n_traj": n_fit_traj, "n_val_traj": n_val_traj, "epochs": epochs,
              "val_pos_err": err["pos"].mean().item(), "val_pos_err_median": err["pos"].median().item()}
    if "angle" in err:
        report["val_angle_err"] = err["angle"].mean().item()
    for j, (name, idx, kind) in enumerate(spec):
        if kind == "pos":
            report[f"val_r2_{name}"] = 1 - ((pred[:, j] - true[:, j]) ** 2).mean().item() / true[:, j].var().item()
    return probe, report


def probe_error(probe: StateProbe, z: torch.Tensor, s: torch.Tensor, env: str, device: str = "cuda") -> Dict[str, float]:
    """mean / median position (and angle) error of a fitted probe on real-frame latents z (n, N, E), states s (n, D)."""
    spec = probe.spec
    pred = probe.predict(z.to(device)).cpu(); true = s[:, [idx for _, idx, _ in spec]]
    e = M.state_err(pred.unsqueeze(0), true.unsqueeze(0), POS_PAIRS[env], ANGLE_DIMS.get(env, ()))
    out = {"pos_err": e["pos"].mean().item(), "pos_err_median": e["pos"].median().item(), "n_frames": int(z.shape[0])}
    if "angle" in e:
        out["angle_err"] = e["angle"].mean().item()
    return out


def fit(args) -> None:
    from rswm.eval.rollout import load_traj_datasets, load_world_model

    t0 = time.time()
    device = args.device if torch.cuda.is_available() else "cpu"
    model, train_cfg, _ = load_world_model(args.run_dir, args.epoch, device)
    env = str(train_cfg.env.name)
    spec = STATE_SPEC[env]
    dset = load_traj_datasets(train_cfg)["train"]
    if args.traj_file:  # explicit fitting set (JSON {"fit_ids": [...], "check_ids": [...]}; the probe learning-curve setting)
        tf = json.load(open(args.traj_file))
        ids = [int(i) for i in tf["fit_ids"]]
        check_ids = [int(i) for i in tf.get("check_ids", [])]
    else:
        excl = set()
        if args.exclude:
            a, b = (int(x) for x in args.exclude.split(":")); excl = set(range(a, b))
        ids = [i for i in range(args.first_index, len(dset), args.stride) if i not in excl][: args.n_traj]
        check_ids = []
        if args.check:
            a, b = (int(x) for x in args.check.split(":")); check_ids = [i for i in range(a, b) if i not in ids]
    z, s, owner = encode_dataset_frames(model, dset, ids, int(train_cfg.frameskip), args.max_frames_per_traj, device)
    print(f"[probe] {env}: {z.shape[0]} frames from {len(ids)} trajectories, {time.time() - t0:.0f} s")
    probe, report = fit_probe(z, s, owner, spec, env, args.epochs, args.batch_size, args.lr, args.hidden, args.patch_dim, device)
    report.update({"first_index": args.first_index, "fit_ids": ids, "traj_file": args.traj_file or "", "max_frames_per_traj": args.max_frames_per_traj,
                   "run_dir": str(args.run_dir), "epoch": str(args.epoch)})
    if check_ids:  # error on a separate, never-fitted set of trajectories (whole trajectories, all frames)
        zc, sc, _ = encode_dataset_frames(model, dset, check_ids, int(train_cfg.frameskip), 10**6, device)
        ec = probe_error(probe, zc, sc, env, device)
        report.update({"check_ids": args.check or args.traj_file, "n_check_traj": len(check_ids), "check_pos_err": ec["pos_err"], "check_pos_err_median": ec["pos_err_median"]})
        if "angle_err" in ec:
            report["check_angle_err"] = ec["angle_err"]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": probe.state_dict(), "spec": spec, "emb_dim": z.shape[-1], "hidden": args.hidden, "patch_dim": args.patch_dim,
                "env": env, "run_dir": str(args.run_dir), "report": report}, out / "probe.pt")
    (out / "probe_fit.json").write_text(json.dumps(report, indent=1))
    print(f"[probe] saved {out / 'probe.pt'} — val pos err {report['val_pos_err']:.2f} (median {report['val_pos_err_median']:.2f})"
          + (f", angle err {report['val_angle_err']:.3f} rad" if "val_angle_err" in report else "")
          + (f"; check set ({report['n_check_traj']} traj) pos err {report['check_pos_err']:.2f}" if "check_pos_err" in report else "") + f", {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------- apply
def load_probe(path, device="cpu") -> StateProbe:
    ck = torch.load(path, map_location=device, weights_only=False)
    probe = StateProbe(ck["emb_dim"], ck["spec"], ck["hidden"], ck["patch_dim"])
    probe.load_state_dict(ck["state_dict"]); probe.env = ck["env"]
    return probe.to(device).eval()


def apply(args) -> None:
    device = args.device if torch.cuda.is_available() else "cpu"
    probe = load_probe(args.probe, device)
    env = probe.env
    cols = [idx for _, idx, _ in probe.spec]
    for d in args.eval_dir:
        d = Path(d)
        lat = torch.load(d / "latents.pt", map_location="cpu", weights_only=False)
        n_ctx = int(json.load(open(d / "metrics.json"))["meta"]["num_hist"])
        state_true = lat["state"][:, n_ctx:, :][..., cols].float()                      # (n, H, k)
        pred_from_pred = probe.predict(lat["z_pred"].to(device)).cpu()                # (n, H, k)
        pred_from_true = probe.predict(lat["z_true"][:, n_ctx:].to(device)).cpu()     # probe floor on real latents
        e_pred = M.state_err(pred_from_pred, state_true, POS_PAIRS[env], ANGLE_DIMS[env])
        e_true = M.state_err(pred_from_true, state_true, POS_PAIRS[env], ANGLE_DIMS[env])
        curves = dict(np.load(d / "curves.npz"))
        summary = json.load(open(d / "metrics.json"))
        horizons = [int(h) for h in summary["latent_mse"].keys()]
        for name, e in [("state_pos", e_pred["pos"]), ("state_pos_floor", e_true["pos"])] + (
            [("state_angle", e_pred["angle"]), ("state_angle_floor", e_true["angle"])] if "angle" in e_pred else []):
            curves[name] = e.numpy(); summary[name] = M.summarize(e, horizons)
        summary["meta"]["probe"] = str(args.probe)
        np.savez(d / "curves.npz", **curves)
        (d / "metrics.json").write_text(json.dumps(summary, indent=1))
        print(f"[probe] {d}: state_pos " + "  ".join(f"h{h}={v['mean']:.2f}" for h, v in summary["state_pos"].items())
              + f"  (floor h1={summary['state_pos_floor']['1']['mean']:.2f})")


def main(argv: List[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--run_dir", required=True); f.add_argument("--epoch", default="latest"); f.add_argument("--out", required=True)
    f.add_argument("--n_traj", type=int, default=400); f.add_argument("--first_index", type=int, default=0)
    f.add_argument("--stride", type=int, default=1, help="take every stride-th trajectory from first_index (spreads the fit over the dataset)")
    f.add_argument("--exclude", default=None, help="a:b — trajectory indices never used for fitting (e.g. the evaluation set)")
    f.add_argument("--check", default=None, help="a:b — extra never-fitted trajectories to report the error on")
    f.add_argument("--traj_file", default=None, help='JSON {"fit_ids": [...], "check_ids": [...]} — explicit fitting / check trajectories (overrides n_traj/first_index/stride/exclude)')
    f.add_argument("--max_frames_per_traj", type=int, default=60)
    f.add_argument("--epochs", type=int, default=60); f.add_argument("--batch_size", type=int, default=256); f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--hidden", type=int, default=128); f.add_argument("--patch_dim", type=int, default=128); f.add_argument("--device", default="cuda")
    a = sub.add_parser("apply")
    a.add_argument("--probe", required=True); a.add_argument("eval_dir", nargs="+"); a.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    fit(args) if args.cmd == "fit" else apply(args)


if __name__ == "__main__":
    main()
