"""Action sensitivity vs rollout horizon, E0+T0 vs E2+T0, one line per seed, held-out set and valid split side by side.

    python -m rswm.eval.asens_horizon [--out $RSWM_OUTPUT_DIR/figures/presentation]

Purpose (request of 2026-11-17): decide whether E2+T0's low h20 action sensitivity is a long-horizon fade or noise of the
held-out evaluation set. Left panel: train-heldout set (index >= 1000, 50 trajectories, 40 steps). Right panel: valid split
(14 of the 21 valid rollouts are long enough for 20 steps). Each line = per-step mean over the set's trajectories of one seed;
thick line = mean over seeds. Step 1 is 0 by construction (the action that produces frame 1 belongs to the shared context,
only actions from frame n_ctx on are swapped), so the log axis starts at step 2. Prints mean ± std over seeds at the summary
horizons and writes fig6_action_sens_horizon.png."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

from rswm import paths
from rswm.eval.presentation import INK, MUTED, REPEAT, _plt

E0, E2 = "#2a78d6", "#7b5cd6"  # E0 = T0's slot hue; E2 = a hue no objective uses (six lines of one hue are unreadable)
SETS = {"held-out (train idx ≥ 1000, n = 50, 40 steps)": "train_h40_n50_elatest",
        "valid split (n = 14, 20 steps)": "valid_h20_n14_elatest"}
RUNS = {"E0+T0": "pusht/e0_dino/t0_onestep/{s}_r1000e10", "E2+T0": "pusht/e2_dino_ctrl/t0_onestep/{s}_r1000e10"}
HORIZONS = (1, 2, 5, 10, 20, 40)


def seed_curves(out_root: Path, eval_name: str) -> Dict[str, List[np.ndarray]]:
    """{group: [per-step mean curve of seed 0, 1, 2]} (missing evals are skipped)."""
    res: Dict[str, List[np.ndarray]] = {}
    for g, pat in RUNS.items():
        for s in (0, 1, 2):
            f = out_root / pat.format(s=s) / "eval" / eval_name / "curves.npz"
            if f.exists():
                res.setdefault(g, []).append(np.load(f)["action_sens"].mean(0))
    return res


def table(curves: Dict[str, List[np.ndarray]], title: str) -> List[str]:
    lines = [f"{title}: action sensitivity, mean ± std over seeds of the per-seed mean (per-seed values in brackets)"]
    for g, cs in curves.items():
        T = min(len(c) for c in cs)
        cells = []
        for h in HORIZONS:
            if h > T:
                continue
            v = np.array([c[h - 1] for c in cs])
            cells.append(f"h{h} {v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f} [{' / '.join(f'{x:.3f}' for x in v)}]")
        lines.append(f"  {g} ({len(cs)} seeds): " + "; ".join(cells))
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(paths.output_dir() / "figures" / "presentation"))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [2, 1.15]})
    report: List[str] = []
    for ax, (title, eval_name) in zip(axes, SETS.items()):
        curves = seed_curves(paths.output_dir(), eval_name)
        if not curves:
            ax.set_title(f"{title}: no evals", loc="left"); ax.axis("off"); continue
        for g, cs in curves.items():
            color, ls, mk = (E0, "-", "o") if g == "E0+T0" else (E2, "--", "s")
            T = min(len(c) for c in cs)
            x = np.arange(2, T + 1)  # step 1 is 0 by construction
            for c in cs:
                ax.plot(x, c[1:T], color=color, ls=ls, lw=1.4, alpha=0.55)
            m = np.mean([c[:T] for c in cs], 0)
            ax.plot(x, m[1:], color=color, ls=ls, lw=3, label=f"{g} ({len(cs)} seeds; thin = seeds)")
            hs = [h for h in HORIZONS if 2 <= h <= T]
            ax.plot(hs, [m[h - 1] for h in hs], ls="none", marker=mk, ms=9, color=color, mec="white", mew=1.5)
        T = min(len(c) for cs in curves.values() for c in cs)
        ax.axhline(0.3, color=REPEAT, ls=":", lw=1.5); ax.text(T, 0.3, "gate 0.3 ", va="top", ha="right", fontsize=12, color=MUTED)
        ax.axhline(1.0, color=REPEAT, ls="-", lw=1.0); ax.text(T, 1.0, "predicted divergence = real divergence ", va="top", ha="right", fontsize=12, color=MUTED)
        ax.set_yscale("log"); ax.set_xlabel("rollout step (log y; step 1 = 0 by construction)")
        ax.set_ylabel("action sensitivity"); ax.set_title(title, loc="left", color=INK)
        ax.legend(loc="lower right")
        report += table(curves, title)
    fig.suptitle("Action sensitivity vs horizon: E0+T0 vs E2+T0, per seed, two evaluation sets", x=0.01, ha="left", fontsize=18, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig6_action_sens_horizon.png", dpi=160)
    print("\n".join(report)); print(f"[asens_horizon] written {out / 'fig6_action_sens_horizon.png'}")


if __name__ == "__main__":
    main()
