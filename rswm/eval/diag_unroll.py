"""Diagnostic figure for the unroll objectives (2026-11-13, after T1 collapsed): where does the unroll loss go?

    python -m rswm.eval.diag_unroll  ->  outputs/figures/presentation/diag_unroll.png

Panel A: per-epoch training loss of unroll step 1 (T1, T2 seeds) against the one-step loss of T0 (3 seeds) and T3,
         from the offline wandb histories (rswm.eval.wandb_offline); epoch means, log scale.
Panel B: per-epoch mean of unroll steps 2–10 (T1, T2) on the same axis.
Panel C: loss per unroll step k = 1..10 at epochs 1, 3, 10 (T1 and T2 s0).
Panel D: the K = 1 twin-training check (scripts/diag/unroll_k1_vs_t0.py): |loss_t0 − loss_k1| per step, if the csv exists.
Note: an epoch of T1/T2 is 1886 batches of 13-frame windows, an epoch of T0/T3 is 3292 batches of 4-frame windows
(same 1000 rollouts), so "epoch" is equal data, not equal gradient steps."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from rswm import paths
from rswm.eval.presentation import INK, MUTED, SLOT, _plt, finish
from rswm.eval.wandb_offline import history

K = 10


def _runs(pattern):
    return sorted(paths.output_dir().glob(pattern))


def _hist(d):
    try:
        rows = [r for r in history(d) if "epoch" in r]
    except FileNotFoundError:
        return []
    return sorted(rows, key=lambda r: r["epoch"])


def main():
    plt = _plt()
    out = paths.output_dir() / "figures" / "presentation"; out.mkdir(parents=True, exist_ok=True)
    groups = {"T0": _runs("pusht/e0_dino/t0_onestep/*_r1000e10"), "T3": _runs("pusht/e0_dino/t3_perturb/*_r1000e10"),
              "T1": _runs("pusht/e0_dino/t1_unroll/*_r1000e10"), "T2": _runs("pusht/e0_dino/t2_consistency/*_r1000e10")}
    hists = {g: [(d, _hist(d)) for d in ds] for g, ds in groups.items()}
    hists = {g: [(d, h) for d, h in v if h] for g, v in hists.items()}
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    fig.subplots_adjust(wspace=0.28, hspace=0.4, bottom=0.13, top=0.94)
    fig.text(0.01, 0.015, "Note: one epoch = the same 1000 Push-T rollouts; T1/T2 see 1886 batches of 13-frame windows, T0/T3 3292 batches of 4-frame windows.\n"
             "Panel D: Push-T 150 rollouts, batch 32, same initialisation, batches and dropout masks for both copies.", fontsize=11, color=MUTED)
    axA, axB, axC, axD = axes.ravel()
    for g in ("T0", "T3"):
        for j, (d, h) in enumerate(hists[g]):
            ep = [r["epoch"] for r in h]; y = [r["train_z_loss"] for r in h]
            axA.plot(ep, y, color=SLOT[g], marker="o", ms=5, lw=2, alpha=0.9, label=f"{g} one-step loss" if j == 0 else None)
            axB.plot(ep, y, color=SLOT[g], marker="o", ms=5, lw=2, alpha=0.9, label=f"{g} one-step loss (reference)" if j == 0 else None)
    for g in ("T1", "T2"):
        for j, (d, h) in enumerate(hists[g]):
            ep = [r["epoch"] for r in h]
            s1 = [r["train_unroll_loss_step1"] for r in h]
            s2 = [np.mean([r[f"train_unroll_loss_step{k}"] for k in range(2, K + 1)]) for r in h]
            axA.plot(ep, s1, color=SLOT[g], marker="s", ms=6, lw=2, ls="--", label=f"{g} unroll step 1" if j == 0 else None)
            axB.plot(ep, s2, color=SLOT[g], marker="s", ms=6, lw=2, ls="--", label=f"{g} unroll steps 2–10 (mean)" if j == 0 else None)
    for ax, title in ((axA, "A. Unroll step 1 vs one-step objectives"), (axB, "B. Unroll steps 2–10 vs one-step objectives")):
        ax.set_yscale("log"); finish(ax, "epoch (equal data, see note)", "training latent MSE (epoch mean)", title)
    for g in ("T1", "T2"):
        if not hists[g]:
            continue
        d, h = hists[g][0]
        for ep, alpha in ((1, 0.35), (3, 0.6), (10, 1.0)):
            r = next((r for r in h if r["epoch"] == ep), None)
            if r is None:
                continue
            y = [r[f"train_unroll_loss_step{k}"] for k in range(1, K + 1)]
            axC.plot(range(1, K + 1), y, color=SLOT[g], marker="o", ms=5, lw=2, alpha=alpha, label=f"{g} s{d.name.split('_')[0]} epoch {ep}")
    for g in ("T0",):
        for j, (d, h) in enumerate(hists[g]):
            r = h[-1]; axC.axhline(r["train_z_loss"], color=SLOT[g], ls=":", lw=1.5, label="T0 one-step loss, epoch 10" if j == 0 else None)
    axC.set_yscale("log"); finish(axC, "unroll step k", "training latent MSE at step k", "C. Loss along the unroll (targets = real latents)")
    csvs = _runs("pusht/e0_dino/t1_unroll/*_diag_k1/unroll_k1_vs_t0.csv")
    if csvs:
        rows = list(csv.DictReader(open(csvs[-1])))
        st = np.array([int(r["step"]) for r in rows])
        za = np.array([float(r["z_loss_t0"]) for r in rows]); zb = np.array([float(r["z_loss_k1"]) for r in rows])
        zu = np.array([float(r["z_loss_upstream"]) for r in rows])
        la = np.array([float(r["loss_t0"]) for r in rows]); lb = np.array([float(r["loss_k1"]) for r in rows])
        axD.plot(st, za, color=SLOT["T0"], lw=2, label="T0 (rswm loop)")
        axD.plot(st, zb, color=SLOT["T1"], lw=2, ls="--", label="T1 with K = 1")
        axD.plot(st, zu, color=INK, lw=1, ls=":", label="dino_wm forward (upstream loop)")
        axD.set_yscale("log")
        axD.text(0.98, 0.96, f"z_loss: max |T0 − K1| = {np.abs(za - zb).max():.0e}, max |T0 − upstream| = {np.abs(za - zu).max():.0e}\ntotal loss (incl. decoder): max rel |T0 − K1| = {np.max(np.abs(la - lb) / np.abs(la)):.1e}",
                 transform=axD.transAxes, fontsize=11, color=MUTED, ha="right", va="top")
        finish(axD, f"training step ({len(st)} steps, see note)", "one-step latent loss (z_loss)", "D. K = 1 unroll reproduces T0 step by step")
        axD.legend(loc="lower left")
    else:
        axD.set_title("D. K = 1 twin training: pending (scripts/diag/unroll_k1_vs_t0.py)", loc="left"); axD.axis("off")
    fig.savefig(out / "diag_unroll.png", dpi=160); print("wrote", out / "diag_unroll.png")
    # numbers for the notes
    for g in ("T0", "T3", "T1", "T2"):
        for d, h in hists[g]:
            r = h[-1]
            extra = f"  step1 {r['train_unroll_loss_step1']:.4f}  steps2-10 {np.mean([r[f'train_unroll_loss_step{k}'] for k in range(2, K + 1)]):.4f}  step10 {r['train_unroll_loss_step10']:.4f}" if g in ("T1", "T2") else ""
            print(f"{g} {d.name}: epoch {r['epoch']} train_z_loss {r['train_z_loss']:.4f}{extra}")


if __name__ == "__main__":
    main()
