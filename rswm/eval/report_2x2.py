"""2×2 main experiment (E0/E2 × T0/T3, one epoch, single seed): pre-registered analysis (experiments.md 2026-11-19 03:30 UTC).

    python -m rswm.eval.report_2x2 --out outputs/figures/2x2 \\
        E0T0=outputs/pusht/e0_dino/t0_onestep/0_full33k E2T0=outputs/pusht/e2_dino_ctrl/t0_onestep/0_full33k \\
        E0T3=outputs/pusht/e0_dino/t3_perturb/0_full1ep E2T3=outputs/pusht/e2_dino_ctrl/t3_perturb/0_full1ep

Primary: mean over the LAST FIVE checkpoints of the valid h10 probe position error (eval dirs valid_slide10_h20_step<N>, scene
means); CI = two-level bootstrap (scenes × checkpoints resampled together, 10 000 draws). Contrasts paired by scene and checkpoint:
(a) T3 − T0 | E0, (b) T3 − T0 | E2, (c) E2 − E0 | T3, (d) interaction (E2T3 − E2T0) − (E0T3 − E0T0). Secondary: h5 / h20, latent /
copy-last ratio, action sensitivity (same aggregation); E2 monitors (residual, latent variance) and training-loss spikes; one-step
validation loss per checkpoint (eval/val_loss_step<N>.json); weight-averaged checkpoints (eval dir valid_slide10_h20_avg5, scene
bootstrap). Missing cells / checkpoints are skipped. Writes tables_2x2.md and figures into --out.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rswm import paths  # noqa: E402
from rswm.eval.e0e2_report import boot, load, scene_means  # noqa: E402
from rswm.eval.presentation import INK, REPEAT  # noqa: E402

STEPS = [10973, 21947, 32920, 36220, 39520, 42820, 46120, 49420, 52720, 56020, 59320, 61929]
LAST5 = [49420, 52720, 56020, 59320, 61929]
HS = (1, 5, 10, 20)
METRICS = {"state_pos": "probe position error (px)", "latent_ratio": "latent MSE / copy-last", "action_sens": "action sensitivity"}
COL = {"E0T0": "#2f7fd6", "E2T0": "#7b5cd6", "E0T3": "#1fa37a", "E2T3": "#d6652f"}
LS = {"E0T0": "-", "E2T0": "-", "E0T3": "--", "E2T3": "--"}
CONTRASTS = [("(a) T3 − T0 | E0", "E0T3", "E0T0"), ("(b) T3 − T0 | E2", "E2T3", "E2T0"), ("(c) E2 − E0 | T3", "E2T3", "E0T3"),
             ("(c0, supplementary) E2 − E0 | T0", "E2T0", "E0T0")]


def two_level_boot(x: np.ndarray, n_boot: int, seed: int = 0):
    """x: (n_scenes, n_ckpt) (NaN allowed). Mean over both axes; CI by resampling scenes and checkpoints simultaneously."""
    rng = np.random.default_rng(seed)
    S, C = x.shape
    with np.errstate(all="ignore"):
        m = np.nanmean(x)
        ps = rng.integers(0, S, size=(n_boot, S)); pc = rng.integers(0, C, size=(n_boot, C))
        bs = np.array([np.nanmean(x[np.ix_(ps[b], pc[b])]) for b in range(n_boot)])
    return m, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


def fmt(m, lo, hi, d=1, sign=False):
    f = f"{{:{'+' if sign else ''}.{d}f}}"
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]"


def spikes(run: Path, factor: float = 2.0, window: int = 20):
    L = [(int(a), float(b)) for a, b in re.findall(r"step (\d+)/\d+\s+loss ([0-9.]+)", open(run / "train.log").read())]
    st, lo = np.array([s for s, _ in L]), np.array([l for _, l in L])
    out = []
    for i in range(window, len(L)):
        if lo[i] > factor * np.median(lo[i - window:i]):
            out.append((int(st[i]), float(lo[i])))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+", help="NAME=run_dir with NAME in E0T0 E2T0 E0T3 E2T3")
    ap.add_argument("--out", default=str(paths.output_dir() / "figures" / "2x2")); ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--authors", default=str(paths.REPO_ROOT / "data/checkpoints/dino_wm/outputs/pusht/eval/valid_slide10_h20_latest"))
    a = ap.parse_args(argv)
    runs = {k: Path(v) for k, v in (c.split("=", 1) for c in a.cells)}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    # ---- load everything: sm[cell][step][metric] = (n_scenes, T) scene means; scenes must agree -----------------------------
    sm: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {k: {} for k in runs}
    scenes_ref = None
    for k, r in runs.items():
        for s in STEPS + ["avg5"]:
            e = load(r / "eval" / f"valid_slide10_h20_{s if s == 'avg5' else f'step{s}'}")
            if e is None or "state_pos" not in e:  # not evaluated yet, or probe not applied yet
                continue
            sc = np.unique(e["scene"])
            scenes_ref = sc if scenes_ref is None else scenes_ref
            assert np.array_equal(sc, scenes_ref), f"{k} {s}: scene set differs"
            sm[k][s] = {m: scene_means(e[m], e["scene"]) for m in METRICS}
    au = load(Path(a.authors))
    n_sc = {h: int((~np.isnan(next(iter(sm[next(iter(runs))].values()))["state_pos"][:, h - 1])).sum()) for h in HS}
    md = ["# 2×2 main experiment: E0/E2 × T0/T3 at one epoch (valid, sliding starts, scene-level; single seed)", "",
          f"Cells: " + ", ".join(f"{k} = `{r}`" for k, r in runs.items()), "",
          f"n_scenes at h1 / h5 / h10 / h20 = {n_sc[1]} / {n_sc[5]} / {n_sc[10]} / {n_sc[20]}. Primary metric = mean over the last five checkpoints "
          f"({', '.join(map(str, LAST5))}) of the h10 probe position error; CI = two-level bootstrap over scenes × checkpoints ({a.n_boot}).", ""]

    def stack(k, metric, h, steps):
        cols = [sm[k][s][metric][:, h - 1] for s in steps if s in sm[k]]
        return np.stack(cols, 1) if cols else None

    # ---- primary + secondary tables ----------------------------------------------------------------------------------------
    for metric, label in METRICS.items():
        md += [f"## {label}: mean over the last five checkpoints (two-level bootstrap 95 % CI)", "",
               "| cell | n_ckpt | " + " | ".join(f"h{h}" for h in HS) + " |", "|---|---|" + "---|" * len(HS)]
        X = {}
        for k in runs:
            X[k] = {h: stack(k, metric, h, LAST5) for h in HS}
            if X[k][10] is None:
                continue
            cells = [fmt(*two_level_boot(X[k][h], a.n_boot), d=(1 if metric == "state_pos" else 3)) for h in HS]
            md.append(f"| {k} | {X[k][10].shape[1]} | " + " | ".join(cells) + " |")
        if au is not None and metric == "state_pos":
            ab = boot(scene_means(au["state_pos"], au["scene"]), a.n_boot)
            md.append("| authors' public checkpoint, 123 858 parameter updates (2× our 61 929; samples seen not determinable from the payload) | – | " + " | ".join(fmt(ab[0][h - 1], ab[1][h - 1], ab[2][h - 1]) for h in HS) + " |")
        md += ["", "| contrast | " + " | ".join(f"h{h}" for h in HS) + " |", "|---|" + "---|" * len(HS)]
        for name, p, q in CONTRASTS:
            if X.get(p, {}).get(10) is None or X.get(q, {}).get(10) is None or X[p][10].shape != X[q][10].shape:
                continue
            md.append(f"| {name} | " + " | ".join(fmt(*two_level_boot(X[p][h] - X[q][h], a.n_boot), d=(1 if metric == "state_pos" else 3), sign=True) for h in HS) + " |")
        if all(X.get(k, {}).get(10) is not None for k in ("E0T0", "E2T0", "E0T3", "E2T3")) and len({X[k][10].shape for k in X}) == 1:
            md.append("| (d) interaction (E2T3 − E2T0) − (E0T3 − E0T0) | " + " | ".join(
                fmt(*two_level_boot((X["E2T3"][h] - X["E2T0"][h]) - (X["E0T3"][h] - X["E0T0"][h]), a.n_boot), d=(1 if metric == "state_pos" else 3), sign=True) for h in HS) + " |")
        md.append("")
    # ---- weight-averaged checkpoints -----------------------------------------------------------------------------------------
    if any("avg5" in sm[k] for k in runs):
        md += ["## Weight-averaged checkpoints (mean of the last five; probe position error, scene bootstrap 95 % CI)", "",
               "| cell | " + " | ".join(f"h{h}" for h in HS) + " |", "|---|" + "---|" * len(HS)]
        A = {k: sm[k]["avg5"]["state_pos"] for k in runs if "avg5" in sm[k]}
        for k, x in A.items():
            b = boot(x, a.n_boot); md.append(f"| {k} avg5 | " + " | ".join(fmt(b[0][h - 1], b[1][h - 1], b[2][h - 1]) for h in HS) + " |")
        for name, p, q in CONTRASTS:
            if p in A and q in A:
                b = boot(A[p] - A[q], a.n_boot); md.append(f"| {name} | " + " | ".join(fmt(b[0][h - 1], b[1][h - 1], b[2][h - 1], sign=True) for h in HS) + " |")
        if all(k in A for k in ("E0T0", "E2T0", "E0T3", "E2T3")):
            b = boot((A["E2T3"] - A["E2T0"]) - (A["E0T3"] - A["E0T0"]), a.n_boot)
            md.append("| (d) interaction | " + " | ".join(fmt(b[0][h - 1], b[1][h - 1], b[2][h - 1], sign=True) for h in HS) + " |")
        md.append("")
    # ---- per-checkpoint h10 table (training dynamics) --------------------------------------------------------------------------
    md += ["## Training dynamics: h10 probe position error per checkpoint (scene mean [scene-bootstrap CI]) and contrasts", "",
           "| step | " + " | ".join(runs) + " | (a) | (b) | (d) |", "|---|" + "---|" * (len(runs) + 3)]
    per = {k: {} for k in runs}; con = {"(a)": {}, "(b)": {}, "(d)": {}}
    for s in STEPS:
        row = []
        for k in runs:
            if s in sm[k]:
                b = boot(sm[k][s]["state_pos"], a.n_boot); per[k][s] = (b[0][9], b[1][9], b[2][9]); row.append(fmt(*per[k][s]))
            else:
                row.append("–")
        for lab, p, q in (("(a)", "E0T3", "E0T0"), ("(b)", "E2T3", "E2T0")):
            if s in sm.get(p, {}) and s in sm.get(q, {}):
                b = boot(sm[p][s]["state_pos"] - sm[q][s]["state_pos"], a.n_boot); con[lab][s] = (b[0][9], b[1][9], b[2][9]); row.append(fmt(*con[lab][s], sign=True))
            else:
                row.append("–")
        if all(s in sm.get(k, {}) for k in ("E0T0", "E2T0", "E0T3", "E2T3")):
            d = (sm["E2T3"][s]["state_pos"] - sm["E2T0"][s]["state_pos"]) - (sm["E0T3"][s]["state_pos"] - sm["E0T0"][s]["state_pos"])
            b = boot(d, a.n_boot); con["(d)"][s] = (b[0][9], b[1][9], b[2][9]); row.append(fmt(*con["(d)"][s], sign=True))
        else:
            row.append("–")
        md.append(f"| {s} | " + " | ".join(row) + " |")
    md.append("")
    # ---- E2 monitors + spikes --------------------------------------------------------------------------------------------------
    mon = {k: {s: json.load(open(runs[k] / "checkpoints" / f"monitor_step{s}.json")) for s in STEPS if (runs[k] / "checkpoints" / f"monitor_step{s}.json").exists()} for k in runs}
    e2 = [k for k in runs if k.startswith("E2") and mon[k]]
    if e2:
        md += ["## E2 monitors (valid, 20 trajectories): relative residual ‖Δ‖/‖z_dino‖ and between-frame latent variance", "",
               "| step | " + " | ".join(f"{k} residual | {k} latent var" for k in e2) + " |", "|---|" + "---|" * (2 * len(e2))]
        for s in STEPS:
            md.append(f"| {s} | " + " | ".join(f"{mon[k][s].get('rel_residual', float('nan')):.4f} | {mon[k][s].get('latent_frame_var', float('nan')):.3f}" if s in mon[k] else "– | –" for k in e2) + " |")
        md.append("")
    sp = {k: spikes(r) for k, r in runs.items() if (r / "train.log").exists()}
    md += ["## Training-loss spikes (100-step log value > 2 × median of the previous 20 entries)", ""]
    for k, v in sp.items():
        md.append(f"- {k}: {len(v)} spikes at steps {[s for s, _ in v]}")
    if "E2T0" in sp and "E2T3" in sp:
        s0, s3 = {s for s, _ in sp["E2T0"]}, {s for s, _ in sp["E2T3"]}
        md.append(f"- E2T0 ∩ E2T3 (same batch sequence, identical step = identical batch): {sorted(s0 & s3)} ({len(s0 & s3)} of {len(s0)} / {len(s3)})")
    md.append("")
    # ---- validation loss -------------------------------------------------------------------------------------------------------
    vl = {k: {s: json.load(open(runs[k] / "eval" / f"val_loss_step{s}.json"))["loss"] for s in STEPS if (runs[k] / "eval" / f"val_loss_step{s}.json").exists()} for k in runs}
    md += ["## One-step validation loss (whole valid split, clean inputs; the same quantity for T0 and T3)", "",
           "| step | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
    for s in STEPS:
        md.append(f"| {s} | " + " | ".join(f"{vl[k][s]:.5f}" if s in vl[k] else "–" for k in runs) + " |")
    (out / "tables_2x2.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    # ---- figures ---------------------------------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k in runs:
        xs = sorted(per[k]); 
        if not xs:
            continue
        m = np.array([per[k][s][0] for s in xs]); lo = np.array([per[k][s][1] for s in xs]); hi = np.array([per[k][s][2] for s in xs])
        ax.plot(xs, m, "o", ls=LS[k], color=COL[k], label=k); ax.fill_between(xs, lo, hi, color=COL[k], alpha=0.12, lw=0)
    if au is not None:
        ax.axhline(boot(scene_means(au["state_pos"], au["scene"]), 1000)[0][9], color="#555", ls=":", label="authors' public ckpt (123 858 updates = 2x ours)")
    ax.axvspan(LAST5[0] - 1500, STEPS[-1] + 500, color=REPEAT, alpha=0.08, lw=0)
    ax.set_xlabel("training step"); ax.set_ylabel("h10 probe position error (px)"); ax.legend(frameon=False, ncol=3)
    ax.set_title("valid h10 position error of the four cells over training (shaded = the five checkpoints of the primary metric)", loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(out / "fig_2x2_h10.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (lab, title) in zip(axes, [("(a)", "(a) T3 − T0 | E0"), ("(b)", "(b) T3 − T0 | E2"), ("(d)", "(d) interaction")]):
        xs = sorted(con[lab])
        if xs:
            m = np.array([con[lab][s][0] for s in xs]); lo = np.array([con[lab][s][1] for s in xs]); hi = np.array([con[lab][s][2] for s in xs])
            ax.plot(xs, m, "o-", color=INK); ax.fill_between(xs, lo, hi, color=INK, alpha=0.12, lw=0)
        ax.axhline(0, color=REPEAT, lw=1.5); ax.set_title(title + " at h10 (px, scene-bootstrap CI)", loc="left", fontsize=10); ax.set_xlabel("training step")
    fig.tight_layout(); fig.savefig(out / "fig_2x2_contrasts.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for k in runs:
        if vl[k]:
            xs = sorted(vl[k]); axes[0].plot(xs, [vl[k][s] for s in xs], "o", ls=LS[k], color=COL[k], label=k)
    axes[0].set_title("one-step validation loss (clean)", loc="left"); axes[0].set_xlabel("training step"); axes[0].legend(frameon=False)
    for k in e2:
        xs = sorted(mon[k]); axes[1].plot(xs, [mon[k][s].get("rel_residual", np.nan) for s in xs], "o", ls=LS[k], color=COL[k], label=f"{k} residual")
    axes[1].set_title("E2 relative residual (valid monitor)", loc="left"); axes[1].set_xlabel("training step"); axes[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_2x2_valloss_monitor.png", dpi=150); plt.close(fig)
    print(f"[2x2] -> {out}")


if __name__ == "__main__":
    main()
