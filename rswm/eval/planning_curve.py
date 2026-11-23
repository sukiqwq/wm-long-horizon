"""Planning success of the last five E0+T0 checkpoints (and avg5) -> two figures + json/md (facts only).

    python -m rswm.eval.planning_curve --report outputs/figures/planning_2x2/plan_report.json \
        --steps outputs/figures/e0_vs_e2/steps/steps_tables.md --tables_2x2 outputs/figures/2x2/tables_2x2.md \
        --out outputs/figures/planning_curve

Figure 1: x = training step (49 420 ... 61 929), y = cumulative success rate after MPC iteration 2 (final), Wilson 95 % CI;
avg5 (A) as a horizontal line with its CI band. Figure 2: x = the checkpoint's h10 probe position error on valid (scene mean,
E0 column of steps_tables.md; avg5 from tables_2x2.md), y = the same success rate; six points, Spearman rho (scipy, n = 6).
Arms are looked up in plan_report.json by their label suffix ("E0+T0 step<N>" and "E0+T0 avg5").
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from rswm.eval.plan_report import wilson

STEPS = [49420, 52720, 56020, 59320, 61929]


def h10_from_steps_table(path: Path) -> dict:
    out = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"\|\s*(\d+)\s*\|", line)
        if not m:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        # columns: step | E0 h5 | E2 h5 | Δ h5 | E0 h10 | ...
        mm = re.match(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", cells[4]) if len(cells) > 4 else None
        if mm is None or int(cells[0]) in out:   # later tables of the file (monitor, losses) also start with the step
            continue
        out[int(cells[0])] = [float(mm.group(1)), float(mm.group(2)), float(mm.group(3))]
    return out


def h10_avg5_from_2x2(path: Path) -> list:
    for line in Path(path).read_text().splitlines():
        if line.startswith("| E0T0 avg5 |"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            mm = re.match(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", cells[3])  # h1 | h5 | h10 | h20
            return [float(mm.group(1)), float(mm.group(2)), float(mm.group(3))]
    raise KeyError("E0T0 avg5 row not found in " + str(path))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", default="outputs/figures/planning_2x2/plan_report.json")
    ap.add_argument("--steps", default="outputs/figures/e0_vs_e2/steps/steps_tables.md")
    ap.add_argument("--tables_2x2", default="outputs/figures/2x2/tables_2x2.md")
    ap.add_argument("--out", default="outputs/figures/planning_curve")
    a = ap.parse_args(argv)
    rep = json.load(open(a.report))
    arms = rep["arms"]
    by_suffix = {}
    for label, r in arms.items():
        by_suffix[label.split(" ", 1)[1]] = (label, r)
    h10 = h10_from_steps_table(Path(a.steps)); h10["avg5"] = h10_avg5_from_2x2(Path(a.tables_2x2))
    points = []
    for s in STEPS + ["avg5"]:
        key = f"E0+T0 step{s}" if s != "avg5" else "E0+T0 avg5"
        label, r = by_suffix[key]
        k = int(sum(r["per_goal"])); n = len(r["per_goal"]); lo, hi = wilson(k, n)
        points.append({"arm": label, "step": None if s == "avg5" else s, "successes": k, "n": n, "rates_by_iter": r["rates"],
                       "final_rate": k / n, "wilson_ci": [float(lo), float(hi)], "h10_px": h10[s], "dir": r.get("dir")})
    from scipy.stats import spearmanr
    x = [p["h10_px"][0] for p in points]; y = [p["final_rate"] for p in points]
    sp = spearmanr(x, y)
    singles = [p for p in points if p["step"] is not None]
    sp_s = spearmanr([p["h10_px"][0] for p in singles], [p["final_rate"] for p in singles])
    result = {"points": points, "spearman_h10_vs_success": {"rho": float(sp.statistic), "p": float(sp.pvalue), "n": len(points)},
              "spearman_singles_only": {"rho": float(sp_s.statistic), "p": float(sp_s.pvalue), "n": len(singles)},
              "report_commit": rep.get("commit"), "targets_identical": rep.get("targets_identical")}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "planning_curve.json").write_text(json.dumps(result, indent=1))
    md = ["# Planning success of the last five E0+T0 checkpoints and avg5 (50 goals, final = cumulative after MPC iteration 2, Wilson 95 % CI)", "",
          "| arm | step | iter 0 / 1 / 2 | successes | final [95 % CI] | h10 probe position error px (scene mean [95 % CI]) |", "|---|---|---|---|---|---|"]
    for p in points:
        md.append(f"| {p['arm']} | {p['step'] or 'avg5'} | {' / '.join(f'{r:.2f}' for r in p['rates_by_iter'])} | {p['successes']}/{p['n']} | "
                  f"{p['final_rate']:.2f} [{p['wilson_ci'][0]:.2f}, {p['wilson_ci'][1]:.2f}] | {p['h10_px'][0]:.1f} [{p['h10_px'][1]:.1f}, {p['h10_px'][2]:.1f}] |")
    md += ["", f"Spearman rho (h10 probe error vs final success, 6 points incl. avg5) = {sp.statistic:.3f} (p = {sp.pvalue:.3f}); "
           f"five single checkpoints only: rho = {sp_s.statistic:.3f} (p = {sp_s.pvalue:.3f}).",
           "Figures: fig_success_vs_step.png, fig_success_vs_h10.png. h10 values: E0 column of steps_tables.md; avg5 from tables_2x2.md."]
    (out / "planning_curve.md").write_text("\n".join(md) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C_SINGLE, C_AVG = "#2a78d6", "#eb6834"
    avg = [p for p in points if p["step"] is None][0]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    xs = [p["step"] for p in singles]; ys = [p["final_rate"] for p in singles]
    err = np.array([[p["final_rate"] - p["wilson_ci"][0] for p in singles], [p["wilson_ci"][1] - p["final_rate"] for p in singles]])
    ax.axhspan(avg["wilson_ci"][0], avg["wilson_ci"][1], color=C_AVG, alpha=.15, lw=0)
    ax.axhline(avg["final_rate"], color=C_AVG, lw=2, label=f"avg5 (A): {avg['final_rate']:.2f} [{avg['wilson_ci'][0]:.2f}, {avg['wilson_ci'][1]:.2f}]")
    ax.errorbar(xs, ys, yerr=err, fmt="o-", color=C_SINGLE, lw=2, ms=7, capsize=3, label="single checkpoint (Wilson 95 % CI)")
    for p in singles:
        ax.annotate(f"{p['final_rate']:.2f}", (p["step"], p["final_rate"]), xytext=(4, 6), textcoords="offset points", fontsize=8, color="#444")
    ax.set_xticks(xs); ax.set_xticklabels([f"{s:,}".replace(",", " ") for s in xs], fontsize=8)
    ax.set_xlabel("training step (E0+T0, 0_full33k)"); ax.set_ylabel("planning success rate, final (50 goals)")
    ax.set_ylim(0, 1.02); ax.grid(color="#e6e6e6", lw=.6); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    ax.legend(fontsize=8, frameon=False, loc="lower right"); ax.set_title("Planning success over the last five checkpoints", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_success_vs_step.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for p in points:
        c = C_AVG if p["step"] is None else C_SINGLE
        ax.errorbar(p["h10_px"][0], p["final_rate"], xerr=[[p["h10_px"][0] - p["h10_px"][1]], [p["h10_px"][2] - p["h10_px"][0]]],
                    yerr=[[p["final_rate"] - p["wilson_ci"][0]], [p["wilson_ci"][1] - p["final_rate"]]], fmt="s" if p["step"] is None else "o",
                    color=c, ms=7, capsize=2, lw=1)
        off, ha = ((5, -13), "left") if p["step"] == 61929 else ((5, 5), "left")   # 61 929 and 56 020 sit 0.8 px apart: label the former below
        ax.annotate("avg5" if p["step"] is None else f"step {p['step']:,}".replace(",", " "), (p["h10_px"][0], p["final_rate"]), xytext=off, textcoords="offset points", fontsize=8, color="#444", ha=ha)
    ax.set_xlabel("h10 probe position error on valid (px, scene mean, 95 % CI)"); ax.set_ylabel("planning success rate, final (50 goals)")
    ax.set_ylim(0, 1.02); ax.grid(color="#e6e6e6", lw=.6); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    ax.set_title(f"Spearman rho = {sp.statistic:.2f} (n = 6, p = {sp.pvalue:.2f}); singles only rho = {sp_s.statistic:.2f}", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_success_vs_h10.png"); plt.close(fig)
    print("\n".join(md))


if __name__ == "__main__":
    main()
