"""Phase 1: curves, summary tables and qualitative comparisons across runs (PROJECT_BRIEF §5.3).

    python -m rswm.eval.plots --out outputs/figures/pusht T0=<eval_dir>[,<eval_dir>...] T2=<eval_dir>,... [--horizons 1,5,10,20,40]

Each label is one variant; several comma-separated eval dirs (seeds) are POOLED, so mean ± std are over
trajectories × seeds. The first label is the baseline: the divergence thresholds τ = c × its step-1 latent
MSE (PROJECT_BRIEF §5.2) are recomputed from the pooled curves for every label.
Writes curves.png (one panel per metric, mean line + std band), summary.md / summary.csv (metric × horizon ×
label), divergence.csv and, when the eval dirs contain qualitative.png, copies them side by side.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from rswm.eval import metrics as M

# validated categorical palette, fixed slot order (dataviz reference palette, light mode)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
FLOOR = "#8a8a86"
PANELS = [  # (curve key, axis label, lower-is-better, floor curve key)
    ("latent_mse", "latent MSE", True, None), ("latent_cos", "latent cosine distance", True, None),
    ("psnr", "PSNR (dB)", False, "psnr_recon"), ("ssim", "SSIM", False, "ssim_recon"), ("lpips", "LPIPS (AlexNet)", True, "lpips_recon"),
    ("psnr_gain", "PSNR gain vs repeat-last-frame (dB)", False, None), ("action_sens", "action sensitivity", False, None),
    ("state_pos", "state position error (probe)", True, "state_pos_floor"), ("state_angle", "block angle error (rad, probe)", True, "state_angle_floor"),
]


def load_runs(spec: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
    runs: Dict[str, Dict[str, np.ndarray]] = {}
    for item in spec:
        label, _, dirs = item.partition("=")
        parts = [dict(np.load(Path(d) / "curves.npz")) for d in dirs.split(",") if d]
        pooled: Dict[str, np.ndarray] = {}
        for k in parts[0]:
            if k == "traj_idx" or not all(k in p for p in parts):
                continue
            arrs = [p[k] for p in parts]
            if arrs[0].ndim == 2:
                T = min(a.shape[1] for a in arrs)
                pooled[k] = np.concatenate([a[:, :T] for a in arrs], 0)
            else:
                pooled[k] = np.concatenate(arrs, 0)
        pooled["_dirs"] = np.array(dirs.split(","))
        runs[label] = pooled
    return runs


def plot_curves(runs: Dict[str, Dict[str, np.ndarray]], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [p for p in PANELS if any(p[0] in r for r in runs.values())]
    ncol = 3
    nrow = (len(panels) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.3 * nrow), squeeze=False)
    labels = list(runs)
    for ax, (key, ylabel, _, floor) in zip(axes.flat, panels):
        for li, label in enumerate(labels):
            if key not in runs[label]:
                continue
            c = runs[label][key]
            t = np.arange(1, c.shape[1] + 1)
            mu, sd = c.mean(0), c.std(0)
            ax.plot(t, mu, color=SERIES[li], lw=2, label=f"{label} (n={c.shape[0]})")
            ax.fill_between(t, mu - sd, mu + sd, color=SERIES[li], alpha=0.15, lw=0)
            ax.annotate(label, (t[-1], mu[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8, color="#52514e", va="center")
        if floor and floor in runs[labels[0]]:
            f = runs[labels[0]][floor]
            ax.plot(np.arange(1, f.shape[1] + 1), f.mean(0), color=FLOOR, lw=1.5, ls="--", label="decoder / probe floor (true latents)")
        ax.set_xlabel("rollout step"); ax.set_ylabel(ylabel)
        ax.grid(True, color="#e6e5e1", lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.margins(x=0.08)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    handles, lbls = [], []
    for ax in axes.flat:  # one legend for the figure: every variant once, plus the floor line if any panel has it
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in lbls:
                handles.append(h); lbls.append(l)
    fig.legend(handles, lbls, loc="lower center", ncol=min(len(lbls), 5), frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Open-loop rollout error vs. step (mean ± std over trajectories × seeds)", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out / "curves.png", dpi=130); plt.close(fig)


def summary_tables(runs: Dict[str, Dict[str, np.ndarray]], horizons: List[int], div_c: List[int], out: Path) -> None:
    labels = list(runs)
    keys = [p[0] for p in PANELS if any(p[0] in r for r in runs.values())]
    rows = []
    md = ["# Summary at fixed horizons (mean ± std over trajectories × seeds)", ""]
    for key in keys:
        md += [f"## {key}", "", "| variant | " + " | ".join(f"h={h}" for h in horizons) + " |", "|---|" + "---|" * len(horizons)]
        for label in labels:
            if key not in runs[label]:
                continue
            s = M.summarize(torch.from_numpy(runs[label][key]), horizons)
            md.append(f"| {label} | " + " | ".join(f"{s[str(h)]['mean']:.4g} ± {s[str(h)]['std']:.2g}" if str(h) in s else "–" for h in horizons) + " |")
            for h in horizons:
                if str(h) in s:
                    rows.append({"metric": key, "variant": label, "horizon": h, **s[str(h)]})
        md.append("")
    # divergence steps relative to the baseline (first label)
    base = runs[labels[0]]["latent_mse"][:, 0].mean()
    md += ["## divergence step (first step with latent MSE > c × baseline step-1 MSE; T+1 = never)", "",
           "| variant | " + " | ".join(f"c={c}" for c in div_c) + " |", "|---|" + "---|" * len(div_c)]
    div_rows = []
    for label in labels:
        c_ = torch.from_numpy(runs[label]["latent_mse"])
        cells = []
        for c in div_c:
            d = M.divergence_step(c_, c * base).float()
            never = (d > c_.shape[1]).float().mean().item()
            cells.append(f"{d.mean():.1f} ± {d.std(unbiased=False):.1f} (never {never:.0%})")
            div_rows.append({"variant": label, "c": c, "tau": c * base, "mean": d.mean().item(), "std": d.std(unbiased=False).item(), "frac_never": never, "n": int(d.numel())})
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md += ["", f"baseline = {labels[0]}, step-1 latent MSE = {base:.4g}", ""]
    md += ["## runs", ""] + [f"- {label}: " + ", ".join(runs[label]["_dirs"].tolist()) for label in labels]
    (out / "summary.md").write_text("\n".join(md))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "variant", "horizon", "mean", "std", "n"]); w.writeheader(); w.writerows(rows)
    with open(out / "divergence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "c", "tau", "mean", "std", "frac_never", "n"]); w.writeheader(); w.writerows(div_rows)


def main(argv: List[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="label=eval_dir[,eval_dir...]")
    p.add_argument("--out", required=True)
    p.add_argument("--horizons", default="1,5,10,20,40")
    p.add_argument("--div_c", default="3,5,10")
    args = p.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.runs)
    horizons = [int(h) for h in args.horizons.split(",")]
    plot_curves(runs, out)
    summary_tables(runs, horizons, [int(c) for c in args.div_c.split(",")], out)
    for label in runs:
        q = Path(runs[label]["_dirs"][0]) / "qualitative.png"
        if q.exists():
            shutil.copy(q, out / f"qualitative_{label}.png")
    print(f"[plots] {len(runs)} variants -> {out}/curves.png, summary.md")


if __name__ == "__main__":
    main()
