"""RQ1 step 1 (2026-11-17): why does the latent error of EVERY Push-T run jump between rollout steps 8 and 10, and why
is the h20 error above the h40 error? Per-trajectory diagnosis from existing eval dirs only (curves.npz + latents.pt;
CPU, no model).

    python -m rswm.eval.diag_jump [--out outputs/figures/rq1] [label=eval_dir ...]

For every trajectory and predicted step t (1-based; frame f = n_ctx + t - 1 of the window) it computes the TRUE motion
between frame f-1 and f from latents.pt's `state` (Push-T: agent x/y, block x/y, block angle, agent velocity):
block displacement, block angle change, agent speed, agent-block centre distance (contact proxy), the true-latent step
change ‖z_f - z_{f-1}‖² and the copy-last-frame latent baseline ‖z_f - z_{n_ctx-1}‖² (both with the same mean over
patches × channels as latent_mse). Writes three figures and prints the statistics quoted in notes/experiments.md:
  diag1_per_trajectory.png   latent MSE / probe position error of every trajectory (no mean), one panel per run
  diag2_true_motion.png      mean true motion, true-latent change and copy-last baseline vs step
  diag3_alignment.png        jump step vs block-motion onset per trajectory, event-aligned error, h20 vs h40
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from rswm import paths
from rswm.eval import metrics as M
from rswm.eval.presentation import AUTHORS, INK, MUTED, REPEAT, SLOT, _plt

DEFAULT_RUNS = ["T0 s0=outputs/pusht/e0_dino/t0_onestep/0_r1000e10/eval/train_h40_n50_elatest",
                "T0 s1=outputs/pusht/e0_dino/t0_onestep/1_r1000e10/eval/train_h40_n50_elatest",
                "T0 s2=outputs/pusht/e0_dino/t0_onestep/2_r1000e10/eval/train_h40_n50_elatest",
                "authors=data/checkpoints/dino_wm/outputs/pusht/eval/train_h40_n50_elatest"]
TAU_C5 = 0.394          # c = 5 threshold used in eval_tables.md (5 × T0's mean step-1 latent MSE)
MOVE_PX = 1.0           # block displacement per model step (5 raw steps) that counts as "the block moves"
JUMP_BAND = (8, 10)


def load(eval_dir: Path) -> Dict[str, np.ndarray]:
    lat = torch.load(eval_dir / "latents.pt", map_location="cpu", weights_only=False)
    meta = json.load(open(eval_dir / "metrics.json"))["meta"]
    n_ctx, H = int(meta["num_hist"]), int(meta["horizon"])
    st = lat["state"].float().numpy()                       # (n, n_ctx + H, 7)
    z = lat["z_true"].float()                               # (n, n_ctx + H, N, E)
    f = np.arange(n_ctx, n_ctx + H)                         # window frame of predicted step t = 1..H
    agent, block, ang = st[..., 0:2], st[..., 2:4], st[..., 4]
    d = {"n_ctx": n_ctx, "H": H, "traj_idx": lat["traj_idx"].numpy()}
    d["block_disp"] = np.linalg.norm(block[:, f] - block[:, f - 1], axis=-1)
    d["angle_chg"] = np.abs(M.wrap_angle(torch.from_numpy(ang[:, f] - ang[:, f - 1])).numpy())
    d["agent_speed"] = np.linalg.norm(agent[:, f] - agent[:, f - 1], axis=-1)
    d["dist"] = np.linalg.norm(agent[:, f] - block[:, f], axis=-1)
    d["dz_true"] = ((z[:, f] - z[:, f - 1]) ** 2).flatten(2).mean(-1).numpy()
    d["copy_last"] = ((z[:, f] - z[:, n_ctx - 1 : n_ctx]) ** 2).flatten(2).mean(-1).numpy()
    d["goal_dist"] = np.linalg.norm(block[:, f] - np.array([256.0, 256.0]), axis=-1)       # Push-T goal T pose is fixed at (256, 256)
    d["spread"] = ((z[:, f] - z[:, f].mean(0, keepdim=True)) ** 2).flatten(2).mean(-1).numpy()  # between-trajectory latent variance per step
    c = np.load(eval_dir / "curves.npz")
    for k in ("latent_mse", "state_pos", "divergence_step_c5"):
        if k in c:
            d[k] = c[k]
    d["div_c5_tab"] = M.divergence_step(torch.from_numpy(d["latent_mse"]), TAU_C5).numpy()  # same τ for every run (eval_tables)
    # per-trajectory events (1-based steps; H + 1 = never)
    moved = d["block_disp"] > MOVE_PX
    d["onset"] = np.where(moved.any(1), moved.argmax(1) + 1, H + 1)
    d["jump"] = np.diff(d["latent_mse"], axis=1, prepend=0).argmax(1) + 1  # step with the largest single-step increase
    return d


def mean_iqr(x: np.ndarray):
    return x.mean(0), np.percentile(x, 25, 0), np.percentile(x, 75, 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", default=DEFAULT_RUNS)
    ap.add_argument("--out", default=str(paths.output_dir() / "figures" / "rq1"))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    root = paths.REPO_ROOT
    runs = {lab: load(root / d) for lab, _, d in (r.partition("=") for r in a.runs)}
    plt = _plt()
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9})
    first = next(iter(runs.values()))
    H, n = first["H"], first["latent_mse"].shape[0]
    t = np.arange(1, H + 1)
    report: List[str] = [f"[diag_jump] {n} trajectories, horizon {H}, context {first['n_ctx']} (frames 0..{first['n_ctx'] + H - 1}, raw step = 5 × frame)"]

    # ---------------------------------------------------------------- fig 1: every trajectory, no mean
    fig, axes = plt.subplots(2, len(runs), figsize=(4.2 * len(runs), 6.4), sharex=True, squeeze=False)
    for j, (lab, d) in enumerate(runs.items()):
        col = AUTHORS if lab == "authors" else SLOT["T0"]
        for r, (key, yl) in enumerate([("latent_mse", "latent MSE (log)"), ("state_pos", "probe position error (px)")]):
            ax = axes[r, j]
            if key not in d:
                ax.axis("off"); continue
            for i in range(n):
                ax.plot(t, d[key][i], color=col, lw=0.7, alpha=0.35)
            ax.plot(t, np.median(d[key], 0), color=INK, lw=2.2, label="median")
            ax.plot(t, d[key].mean(0), color=INK, lw=2.2, ls="--", label="mean")
            ax.axvspan(JUMP_BAND[0] - 0.5, JUMP_BAND[1] + 0.5, color=REPEAT, alpha=0.18, lw=0)
            if key == "latent_mse":
                ax.set_yscale("log"); ax.axhline(TAU_C5, color=REPEAT, ls=":", lw=1.2); ax.text(H, TAU_C5, "τ (c=5) ", ha="right", va="bottom", fontsize=8, color=MUTED)
            if j == 0:
                ax.set_ylabel(yl)
            if r == 0:
                ax.set_title(f"{lab} (n = {n}, every trajectory)", loc="left")
            if r == 1:
                ax.set_xlabel("rollout step")
        axes[0, j].legend(loc="lower right")
    fig.suptitle("Push-T held-out set: per-trajectory rollout error (grey band = steps 8–10)", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(); fig.savefig(out / "diag1_per_trajectory.png", dpi=150); plt.close(fig)

    # ---------------------------------------------------------------- fig 2: true motion vs step (data only, identical for all runs)
    d = first
    panels = [("block_disp", "block displacement per step (px)"), ("angle_chg", "block angle change per step (rad)"),
              ("agent_speed", "agent displacement per step (px)"), ("dist", "agent–block centre distance (px)"),
              ("dz_true", "true-latent step change ‖z_f − z_{f−1}‖² (mean)"), ("copy_last", "copy-last-frame latent MSE"),
              ("goal_dist", "block distance to the goal pose (px)"), ("spread", "between-trajectory latent variance (mean)")]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharex=True)
    for ax, (key, yl) in zip(axes.flat, panels):
        m, lo, hi = mean_iqr(d[key])
        ax.fill_between(t, lo, hi, color=SLOT["T0"], alpha=0.18, lw=0, label="IQR over trajectories")
        ax.plot(t, m, color=SLOT["T0"], lw=2.2, label="mean"); ax.plot(t, np.median(d[key], 0), color=INK, lw=1.4, ls="--", label="median")
        ax.axvspan(JUMP_BAND[0] - 0.5, JUMP_BAND[1] + 0.5, color=REPEAT, alpha=0.18, lw=0)
        ax.set_ylabel(yl, fontsize=9)
        if key in ("copy_last", "spread"):
            for lab, dd in runs.items():
                if True:
                    ax.plot(t, dd["latent_mse"].mean(0), lw=1.2, color=AUTHORS if lab == "authors" else SLOT["T0"], alpha=0.8,
                            ls="-" if lab == "authors" else ":", label=f"model latent MSE ({lab})")
        if key == "block_disp":
            frac = (d["block_disp"] > MOVE_PX).mean(0)
            ax2 = ax.twinx(); ax2.plot(t, frac, color=SLOT["T3"], lw=1.6); ax2.set_ylim(0, 1); ax2.set_ylabel("fraction of trajectories with block moving", color=SLOT["T3"], fontsize=8); ax2.grid(False)
    for ax in axes[1]:
        ax.set_xlabel("rollout step (frame f = step + 2; raw step = 5 f)")
    axes[0, 0].legend(loc="upper right"); axes[1, 1].legend(loc="lower right", fontsize=7)
    fig.suptitle("True motion of the held-out trajectories vs rollout step (same windows for every run)", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(); fig.savefig(out / "diag2_true_motion.png", dpi=150); plt.close(fig)

    # ---------------------------------------------------------------- fig 3: alignment
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax = axes[0, 0]
    for lab, dd in runs.items():
        col = AUTHORS if lab == "authors" else SLOT["T0"]
        jit = (np.random.RandomState(0).rand(n) - 0.5) * 0.5
        ax.scatter(dd["onset"] + jit, dd["div_c5_tab"] + jit, s=16, color=col, alpha=0.6, label=lab)
    ax.plot([0, H + 1], [0, H + 1], color=REPEAT, ls=":", lw=1); ax.set_xlabel(f"block-motion onset step (> {MOVE_PX:g} px / step; {H + 1} = never)")
    ax.set_ylabel(f"divergence step c = 5 (τ = {TAU_C5}; {H + 1} = never)"); ax.legend(); ax.set_title("per trajectory: divergence step vs block-motion onset", loc="left")
    ax = axes[0, 1]
    ax.hist(first["onset"], bins=np.arange(0.5, H + 2), color=SLOT["T3"], alpha=0.8, label="block-motion onset")
    ax.hist(first["div_c5_tab"], bins=np.arange(0.5, H + 2), color=SLOT["T0"], alpha=0.5, label="divergence step (T0 s0)")
    ax.hist(first["jump"], bins=np.arange(0.5, H + 2), histtype="step", color=INK, lw=1.5, label="largest single-step increase (T0 s0)")
    ax.set_xlabel("step"); ax.set_ylabel("trajectories"); ax.legend(); ax.set_title("where the events sit", loc="left")
    ax = axes[1, 0]
    rel = np.arange(-8, 13)
    for lab, dd in runs.items():
        col = AUTHORS if lab == "authors" else SLOT["T0"]
        sel = [i for i in range(n) if 3 <= dd["onset"][i] <= H - 12]
        if not sel:
            continue
        al = np.stack([dd["latent_mse"][i, dd["onset"][i] - 1 + rel] for i in sel])
        ax.plot(rel, al.mean(0), color=col, lw=2, label=f"{lab}: aligned to onset (n = {len(sel)})")
        ax.plot(rel, dd["latent_mse"][sel][:, 8 - 1 + rel].mean(0), color=col, lw=1.2, ls=":", label=f"{lab}: aligned to step 8 (same trajectories)")
    ax.axvline(0, color=REPEAT, lw=1); ax.set_yscale("log"); ax.set_xlabel("steps relative to block-motion onset (dotted: relative to step 8)")
    ax.set_ylabel("latent MSE (mean over trajectories, log)"); ax.legend(fontsize=7); ax.set_title("event-aligned error", loc="left")
    ax = axes[1, 1]
    for lab, dd in runs.items():
        col = AUTHORS if lab == "authors" else SLOT["T0"]
        if H < 40:
            continue
        move2 = first["block_disp"][:, 20:40].sum(1)
        ratio = dd["latent_mse"][:, 39] / dd["latent_mse"][:, 19]
        ax.scatter(move2, ratio, s=16, color=col, alpha=0.6, label=lab)
    ax.axhline(1, color=REPEAT, ls=":", lw=1); ax.set_yscale("log"); ax.set_xlabel("total block displacement in steps 21–40 (px)")
    ax.set_ylabel("latent MSE at h40 / at h20 (log)"); ax.legend(); ax.set_title("h40 < h20 ↔ block at rest in the second half?", loc="left")
    fig.suptitle("Alignment of the step 8–10 jump with the true block motion", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(); fig.savefig(out / "diag3_alignment.png", dpi=150); plt.close(fig)

    # ---------------------------------------------------------------- numbers for the notes
    def counts(x):
        s_, c_ = np.unique(x, return_counts=True)
        return ", ".join(f"{int(a)}:{int(b)}" for a, b in zip(s_, c_))

    def row(x, fmt, k=14):
        return " ".join(format(v, fmt) for v in x[:k])

    def srho(x, y):
        return np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]

    d = first
    moving = d["block_disp"] > MOVE_PX
    report.append(f"block-motion onset (> {MOVE_PX:g} px per step), step:count -> " + counts(d["onset"]))
    report.append("fraction of trajectories with the block moving, steps 1..14: " + row(moving.mean(0), ".2f"))
    report.append("mean block displacement px, steps 1..14: " + row(d["block_disp"].mean(0), ".1f"))
    report.append("mean agent-block distance px, steps 1..14: " + row(d["dist"].mean(0), ".0f"))
    report.append("mean agent displacement px, steps 1..14: " + row(d["agent_speed"].mean(0), ".1f"))
    report.append("mean true-latent step change, steps 1..14: " + row(d["dz_true"].mean(0), ".3f"))
    report.append("mean copy-last latent MSE, steps 1..14: " + row(d["copy_last"].mean(0), ".3f"))
    report.append("mean block distance to goal px, steps 1..40 every 4: " + " ".join(f"{v:.0f}" for v in d["goal_dist"].mean(0)[::4]))
    report.append("between-trajectory latent variance, steps 1..40 every 4: " + " ".join(f"{v:.3f}" for v in d["spread"].mean(0)[::4]))
    report.append("copy-last latent MSE h10/h20/h40: " + " / ".join(f"{d['copy_last'][:, h - 1].mean():.3f}" for h in (10, 20, 40) if h <= H))
    if H >= 40:
        move2 = d["block_disp"][:, 20:40].sum(1)
        rest = move2 < 5
        report.append(f"block moving in steps 21-40: {moving[:, 20:40].mean():.2f} of trajectory-steps; trajectories with total block displacement "
                      f"< 5 px in steps 21-40: {int(rest.sum())} / {n}")
    for lab, dd in runs.items():
        div, lm = dd["div_c5_tab"], dd["latent_mse"]
        report.append(f"-- {lab}: divergence step c=5 (tau {TAU_C5}) mean {div.mean():.2f} std {div.std():.2f}, step:count -> {counts(div)}; "
                      f"largest single-step increase step:count -> {counts(dd['jump'])}")
        report.append("   mean latent MSE steps 1..14: " + row(lm.mean(0), ".3f"))
        report.append("   median latent MSE steps 1..14: " + row(np.median(lm, 0), ".3f"))
        ok = (div <= H) & (dd["onset"] <= H)
        if ok.sum() > 2:
            within = (np.abs(div[ok] - dd["onset"][ok]) <= 1).mean()
            report.append(f"   divergence step vs block-motion onset: Spearman rho = {srho(div[ok], dd['onset'][ok]):.2f} (n = {int(ok.sum())}), "
                          f"|delta| <= 1 step for {within:.0%}; mean onset {dd['onset'][ok].mean():.1f} vs mean divergence {div[ok].mean():.1f}")
        if H >= 40:
            r = lm[:, 39] / lm[:, 19]
            med_rest = np.median(r[rest]) if rest.any() else float("nan")
            med_mov = np.median(r[~rest]) if (~rest).any() else float("nan")
            report.append(f"   h40 < h20 in {(r < 1).mean():.0%} of trajectories; mean h20 {lm[:, 19].mean():.3f} h40 {lm[:, 39].mean():.3f}; "
                          f"median h20 {np.median(lm[:, 19]):.3f} h40 {np.median(lm[:, 39]):.3f}; h40/h20 ratio median: block at rest in 21-40 "
                          f"(n={int(rest.sum())}) {med_rest:.2f}, block moving (n={int((~rest).sum())}) {med_mov:.2f}; "
                          f"Spearman(ratio, block displacement 21-40) = {srho(r, move2):.2f}")
            if "state_pos" in dd:
                sp = dd["state_pos"]
                report.append(f"   probe position error mean h10/h20/h40: {sp[:, 9].mean():.1f} / {sp[:, 19].mean():.1f} / {sp[:, 39].mean():.1f} px; "
                              f"median {np.median(sp[:, 9]):.1f} / {np.median(sp[:, 19]):.1f} / {np.median(sp[:, 39]):.1f}")
    (out / "diag_report.txt").write_text("\n".join(report))
    print("\n".join(report)); print(f"[diag_jump] figures -> {out}")


if __name__ == "__main__":
    main()
