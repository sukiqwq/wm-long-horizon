"""RQ1 follow-ups on a sliding-start eval dir (2026-11-17): (a) rollout error aligned to the block-motion onset and (b) error
growth per step during contact vs. non-contact steps. Scene-level statistics (bootstrap over trajectories = scenes).

    python -m rswm.eval.motion_analysis label=<sliding eval dir> [label=<dir> ...] [--out outputs/figures/e0_vs_e2] [--n_boot 10000]

Contact proxy per rollout step t of a window (true states from latents.pt): the T block moved by more than MOVE_PX between frame
f-1 and f (f = n_ctx + t - 1). Onset = first rollout step of a window at which the block moves after being at rest for the
context; windows whose block already moves during the context have no onset and are excluded from (a). Growth rate = err(t) −
err(t−1) (err(0) := 0 for latent MSE / the h1 value for the position), averaged separately over contact and non-contact steps of
each window, then over the windows of a scene, then over scenes (bootstrap CI). Writes fig_onset_<label>.png, motion_tables.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from rswm import paths
from rswm.eval.e0e2_report import COLORS, boot, scene_means
from rswm.eval.presentation import INK, MUTED, REPEAT, _plt

MOVE_PX = 1.0
REL = np.arange(-5, 11)


def analyse(d: Path) -> Dict[str, np.ndarray]:
    lat = torch.load(d / "latents.pt", map_location="cpu", weights_only=False)
    c = np.load(d / "curves.npz")
    meta = json.load(open(d / "metrics.json"))["meta"]
    n_ctx, H = int(meta["num_hist"]), int(meta["horizon"])
    st = lat["state"].float().numpy()                   # (n, n_ctx + H, D)
    f = np.arange(n_ctx, n_ctx + H)
    disp = np.linalg.norm(st[:, f, 2:4] - st[:, f - 1, 2:4], axis=-1)  # (n, H), NaN beyond h_w
    ctx_disp = np.linalg.norm(st[:, 1:n_ctx, 2:4] - st[:, : n_ctx - 1, 2:4], axis=-1).max(1)  # block motion inside the context
    mask = c["mask"]
    moving = (disp > MOVE_PX) & mask
    out = {"scene": c["traj_idx"], "mask": mask, "moving": moving, "H": H}
    onset = np.full(len(disp), -1)
    for w in range(len(disp)):
        if ctx_disp[w] <= MOVE_PX and moving[w].any():
            onset[w] = int(moving[w].argmax()) + 1
    out["onset"] = onset
    for k in ("latent_mse", "state_pos", "latent_ratio"):
        if k in c.files:
            out[k] = c[k]
    return out


def aligned(x: np.ndarray, onset: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(n, H) -> (n, len(REL)) values at onset + REL (NaN outside the window)."""
    n, H = x.shape
    out = np.full((n, len(REL)), np.nan)
    for w in range(n):
        if onset[w] < 0:
            continue
        for j, r in enumerate(REL):
            i = onset[w] - 1 + r
            if 0 <= i < H and mask[w, i]:
                out[w, j] = x[w, i]
    return out


def growth(x: np.ndarray, mask: np.ndarray, moving: np.ndarray, first_zero: bool):
    """per window: mean of err(t) − err(t−1) over contact steps and over non-contact steps (NaN if none)."""
    prev = np.concatenate([np.zeros((x.shape[0], 1)) if first_zero else x[:, :1], x[:, :-1]], 1)
    g = x - prev
    g[~mask] = np.nan
    with np.errstate(all="ignore"):
        gc = np.where(moving, g, np.nan); gn = np.where(mask & ~moving, g, np.nan)
        return np.nanmean(gc, 1), np.nanmean(gn, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("evals", nargs="+"); ap.add_argument("--out", default=str(paths.output_dir() / "figures" / "e0_vs_e2")); ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    plt = _plt(); plt.rcParams.update({"font.size": 12, "legend.fontsize": 10})
    md: List[str] = ["# Block-motion onset alignment and contact vs non-contact error growth (scene-level, 95 % scene-bootstrap CI)", ""]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for item in a.evals:
        lab, _, d = item.partition("=")
        r = analyse(Path(d))
        sc, mask, moving, onset = r["scene"], r["mask"], r["moving"], r["onset"]
        n_on = int((onset >= 0).sum()); sc_on = len(np.unique(sc[onset >= 0]))
        md += [f"## {lab}: `{d}` — {len(onset)} windows, {n_on} with a block-motion onset inside the window ({sc_on} scenes); "
               f"contact steps {int(moving.sum())} of {int(mask.sum())} window-steps", ""]
        col = COLORS.get(lab, INK)
        for ax, k, yl in zip(axes[:2], ("latent_mse", "state_pos"), ("latent MSE (log)", "probe position error (px)")):
            if k not in r:
                continue
            al = aligned(r[k], onset, mask)
            m, lo, hi, ns = boot(scene_means(al, sc), a.n_boot)
            ok = ns >= 5
            ax.plot(REL[ok], m[ok], color=col, label=f"{lab} (n_scenes {ns.min()}–{ns.max()})"); ax.fill_between(REL, lo, hi, color=col, alpha=0.15, lw=0)
            ax.axvline(0, color=REPEAT, lw=1); ax.set_xlabel("rollout steps relative to block-motion onset"); ax.set_ylabel(yl)
            md.append(f"- {k} aligned to onset, steps −2/−1/0/+1/+2/+5/+10: " + " / ".join(f"{m[list(REL).index(j)]:.3f}" for j in (-2, -1, 0, 1, 2, 5, 10)))
        md.append("")
        md += ["| metric | growth per step, contact [CI] | non-contact [CI] | Δ contact − non-contact [CI] | n_scenes |", "|---|---|---|---|---|"]
        for k, fz in (("latent_mse", True), ("state_pos", False), ("latent_ratio", True)):
            if k not in r:
                continue
            gc, gn = growth(r[k], mask, moving, fz)
            C = scene_means(gc[:, None], sc)[:, 0]; N = scene_means(gn[:, None], sc)[:, 0]
            mc, lc, hc, nc = boot(C[:, None], a.n_boot); mn, ln, hn, nn = boot(N[:, None], a.n_boot); md_, ld, hd, nd = boot((C - N)[:, None], a.n_boot)
            md.append(f"| {k} | {mc[0]:+.4f} [{lc[0]:+.4f}, {hc[0]:+.4f}] | {mn[0]:+.4f} [{ln[0]:+.4f}, {hn[0]:+.4f}] | {md_[0]:+.4f} [{ld[0]:+.4f}, {hd[0]:+.4f}] | {nd[0]} |")
            if k == "state_pos":
                axes[2].bar([f"{lab}\ncontact", f"{lab}\nno contact"], [mc[0], mn[0]], yerr=[[mc[0] - lc[0], mn[0] - ln[0]], [hc[0] - mc[0], hn[0] - mn[0]]], color=[col, "#c9c8c3"], capsize=4)
        md.append("")
    axes[0].set_yscale("log"); axes[0].legend(fontsize=9); axes[1].legend(fontsize=9)
    axes[2].set_ylabel("probe position error growth per step (px)"); axes[2].axhline(0, color=REPEAT, lw=1)
    fig.suptitle("Error aligned to the block-motion onset (left, middle) and growth rate during contact vs non-contact steps (right)", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(); fig.savefig(out / "fig_onset_contact.png", dpi=150); plt.close(fig)
    (out / "motion_tables.md").write_text("\n".join(md)); print("\n".join(md)); print(f"[motion] -> {out}")


if __name__ == "__main__":
    main()
