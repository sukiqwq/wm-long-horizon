"""Main experiment, training-trajectory view: every evaluated checkpoint of E0-T0 and E2-T0 on the valid split.

    python -m rswm.eval.e0e2_steps --e0 <run> --e2 <run> --steps 10973,21947,32920,36220,... --out outputs/figures/e0_vs_e2/steps

Per step: scene-mean probe position error at h5 / h10 / h20 with 95 % scene-bootstrap CI (eval dirs valid_slide10_h20_step<N>),
paired Δ = E2 − E0 per scene with CI, E2 relative residual and between-frame latent variance (checkpoints/monitor_step<N>.json),
training loss (train.log step lines, smoothed) and one-step validation loss (eval/val_loss_step<N>.json from rswm.eval.val_loss,
plus the epoch-end "Validation loss" lines of train.log). Writes steps_tables.md, fig_steps.png, fig_delta_steps.png,
fig_e2_monitor.png, fig_loss.png. Single seed.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rswm import paths  # noqa: E402
from rswm.eval.e0e2_report import COLORS, E2_COLOR, INK, REPEAT, boot, load, scene_means  # noqa: E402

HS = (5, 10, 20)
STEP_RE = re.compile(r"\[(\S+ \S+)\]\[train\]\[INFO\] - step (\d+)/\d+\s+loss ([0-9.]+)")
VAL_RE = re.compile(r"\[(\S+ \S+)\]\[train\]\[INFO\] - Epoch (\d+)\s+Training loss: ([0-9.]+)\s+Validation loss: ([0-9.]+)")


def read_log(run: Path, max_step: int):
    steps, losses, val = [], [], []
    for line in open(run / "train.log"):
        m = STEP_RE.search(line)
        if m:
            steps.append(int(m.group(2))); losses.append(float(m.group(3)))
        m = VAL_RE.search(line)
        if m:
            val.append((int(m.group(2)), float(m.group(3)), float(m.group(4))))
    steps, losses = np.array(steps), np.array(losses)
    keep = steps <= max_step
    return steps[keep], losses[keep], val


def smooth(x, w=10):
    if len(x) < w:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0)); s = (c[w:] - c[:-w]) / w
    return np.concatenate([np.full(w - 1, np.nan), s])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0", required=True); ap.add_argument("--e2", required=True); ap.add_argument("--steps", required=True)
    ap.add_argument("--authors", default=str(paths.REPO_ROOT / "data/checkpoints/dino_wm/outputs/pusht/eval/valid_slide10_h20_latest"))
    ap.add_argument("--out", default=str(paths.output_dir() / "figures" / "e0_vs_e2" / "steps")); ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args(argv)
    steps = [int(s) for s in a.steps.split(",")]
    runs = {"E0": Path(a.e0), "E2": Path(a.e2)}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    md = ["# E0-T0 vs E2-T0 over training (valid, sliding starts, scene-level; single seed)", ""]
    # ---- position error per checkpoint -------------------------------------------------------------------------------------
    pos = {k: {} for k in runs}; delta = {}; nsc = {}; avail = []
    for s in steps:
        ev = {k: load(r / "eval" / f"valid_slide10_h20_step{s}") for k, r in runs.items()}
        if any(v is None for v in ev.values()):
            continue
        avail.append(s)
        sm = {k: scene_means(v["state_pos"], v["scene"]) for k, v in ev.items()}
        assert np.array_equal(np.unique(ev["E0"]["scene"]), np.unique(ev["E2"]["scene"]))
        for k in runs:
            pos[k][s] = boot(sm[k], a.n_boot)
        delta[s] = boot(sm["E2"] - sm["E0"], a.n_boot)
        nsc[s] = pos["E0"][s][3]
    au = load(Path(a.authors))
    au_b = boot(scene_means(au["state_pos"], au["scene"]), a.n_boot) if au is not None else None
    md += ["## Probe position error (px, scene mean [95 % CI]; n_scenes h5 / h10 / h20 = " + " / ".join(str(int(nsc[avail[0]][h - 1])) for h in HS) + ")", "",
           "| step | " + " | ".join(f"E0 h{h} | E2 h{h} | Δ h{h}" for h in HS) + " |", "|---|" + "---|" * (3 * len(HS))]
    for s in avail:
        cells = []
        for h in HS:
            i = h - 1
            for k in ("E0", "E2"):
                m, lo, hi, _ = pos[k][s]; cells.append(f"{m[i]:.1f} [{lo[i]:.1f}, {hi[i]:.1f}]")
            m, lo, hi, _ = delta[s]; cells.append(f"{m[i]:+.1f} [{lo[i]:+.1f}, {hi[i]:+.1f}]")
        md.append(f"| {s} | " + " | ".join(cells) + " |")
    if au_b is not None:
        md.append("| authors | " + " | ".join(f"{au_b[0][h - 1]:.1f} [{au_b[1][h - 1]:.1f}, {au_b[2][h - 1]:.1f}] | | " for h in HS) + " |")
    # ---- monitors ----------------------------------------------------------------------------------------------------------
    mon = {k: {} for k in runs}
    for k, r in runs.items():
        for s in steps:
            f = r / "checkpoints" / f"monitor_step{s}.json"
            if f.exists():
                mon[k][s] = json.load(open(f))
    md += ["", "## E2 collapse monitor (valid, 20 trajectories): relative residual ‖Δ‖/‖z_dino‖ and between-frame latent variance (E0 variance constant)", "",
           "| step | E2 rel. residual | E2 latent var | E0 latent var | E2 action sens h10 | E0 action sens h10 |", "|---|---|---|---|---|---|"]
    for s in steps:
        if s in mon["E2"]:
            m2, m0 = mon["E2"][s], mon["E0"].get(s, {})
            md.append(f"| {s} | {m2.get('rel_residual', float('nan')):.4f} | {m2.get('latent_frame_var', float('nan')):.3f} | {m0.get('latent_frame_var', float('nan')):.3f} | "
                      f"{m2.get('action_sens_h10', float('nan')):.3f} | {m0.get('action_sens_h10', float('nan')):.3f} |")
    # ---- losses ------------------------------------------------------------------------------------------------------------
    logs = {k: read_log(r, max(steps)) for k, r in runs.items()}
    vl = {k: {s: json.load(open(r / "eval" / f"val_loss_step{s}.json")) for s in steps if (r / "eval" / f"val_loss_step{s}.json").exists()} for k, r in runs.items()}
    md += ["", "## Losses (training loss = mean of the logged step losses in the 1000 steps before the checkpoint; validation = one-step loss over the whole valid split, rswm.eval.val_loss)", "",
           "| step | E0 train | E2 train | E0 val | E2 val | E2 val rel. residual |", "|---|---|---|---|---|---|"]
    for s in steps:
        cells = []
        for k in runs:
            st, ls, _ = logs[k]; sel = (st > s - 1000) & (st <= s)
            cells.append(f"{ls[sel].mean():.4f}" if sel.any() else "–")
        for k in runs:
            cells.append(f"{vl[k][s]['loss']:.5f}" if s in vl[k] else "–")
        cells.append(f"{vl['E2'][s].get('rel_residual', float('nan')):.4f}" if s in vl["E2"] else "–")
        md.append(f"| {s} | " + " | ".join(cells) + " |")
    for k in runs:
        for ep, tr, va in logs[k][2]:
            md.append(f"| epoch {ep} end ({k}) | {tr:.4f} (epoch mean) | | {va:.4f} (trainer) | | |")
    (out / "steps_tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    # ---- figures -----------------------------------------------------------------------------------------------------------
    x = np.array(avail)
    fig, axes = plt.subplots(1, len(HS), figsize=(5 * len(HS), 4), sharex=True)
    for ax, h in zip(axes, HS):
        i = h - 1
        for k in runs:
            m = np.array([pos[k][s][0][i] for s in avail]); lo = np.array([pos[k][s][1][i] for s in avail]); hi = np.array([pos[k][s][2][i] for s in avail])
            ax.plot(x, m, "o-", color=COLORS[k], label=k); ax.fill_between(x, lo, hi, color=COLORS[k], alpha=0.15, lw=0)
        if au_b is not None:
            ax.axhline(au_b[0][i], color=COLORS["authors"], ls="--", label="authors' public ckpt (123 858 updates = 2x ours)")
        ax.axvline(32920, color=REPEAT, lw=1, ls=":"); ax.set_title(f"h{h}  (n_scenes {int(nsc[avail[0]][i])})", loc="left"); ax.set_xlabel("training step"); ax.set_ylabel("probe position error (px)")
    axes[0].legend(frameon=False)
    fig.suptitle("Valid position error over training (scene mean, 95 % scene-bootstrap CI; dotted line = old 32 920-step budget)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(); fig.savefig(out / "fig_steps.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, len(HS), figsize=(5 * len(HS), 4), sharex=True)
    for ax, h in zip(axes, HS):
        i = h - 1
        m = np.array([delta[s][0][i] for s in avail]); lo = np.array([delta[s][1][i] for s in avail]); hi = np.array([delta[s][2][i] for s in avail])
        ax.plot(x, m, "o-", color=E2_COLOR); ax.fill_between(x, lo, hi, color=E2_COLOR, alpha=0.15, lw=0); ax.axhline(0, color=REPEAT, lw=1.5)
        ax.axvline(32920, color=REPEAT, lw=1, ls=":"); ax.set_title(f"Δ E2 − E0 at h{h}", loc="left"); ax.set_xlabel("training step"); ax.set_ylabel("Δ position error (px)")
    fig.suptitle("Paired per-scene Δ = E2 − E0 over training (negative = E2 better; 95 % scene-bootstrap CI)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(); fig.savefig(out / "fig_delta_steps.png", dpi=150); plt.close(fig)
    if mon["E2"]:
        ms = sorted(mon["E2"]); fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(ms, [mon["E2"][s].get("rel_residual", np.nan) for s in ms], "o-", color=E2_COLOR); axes[0].set_title("E2 relative residual ‖Δ‖/‖z_dino‖", loc="left")
        axes[1].plot(ms, [mon["E2"][s].get("latent_frame_var", np.nan) for s in ms], "o-", color=E2_COLOR, label="E2")
        if mon["E0"]:
            axes[1].axhline(next(iter(mon["E0"].values())).get("latent_frame_var", np.nan), color=COLORS["E0"], ls="--", label="E0 (frozen)")
        axes[1].set_title("between-frame latent variance (valid)", loc="left"); axes[1].legend(frameon=False)
        for ax in axes:
            ax.set_xlabel("training step"); ax.axvline(32920, color=REPEAT, lw=1, ls=":")
        fig.tight_layout(); fig.savefig(out / "fig_e2_monitor.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for k in runs:
        st, ls, _ = logs[k]
        axes[0].plot(st, ls, color=COLORS[k], alpha=0.25, lw=0.8); axes[0].plot(st, smooth(ls), color=COLORS[k], label=f"{k} train (10-point mean)")
        if vl[k]:
            vs = sorted(vl[k]); axes[1].plot(vs, [vl[k][s]["loss"] for s in vs], "o-", color=COLORS[k], label=f"{k} one-step val loss")
    axes[0].set_yscale("log"); axes[0].set_title("training loss (logged every 100 steps)", loc="left"); axes[0].legend(frameon=False)
    axes[1].set_title("one-step validation loss at the checkpoints", loc="left"); axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_xlabel("training step"); ax.axvline(32920, color=REPEAT, lw=1, ls=":")
    fig.tight_layout(); fig.savefig(out / "fig_loss.png", dpi=150); plt.close(fig)
    print(f"[steps] -> {out}")


if __name__ == "__main__":
    main()
