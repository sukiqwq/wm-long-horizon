"""Window check of weight averaging: averaged checkpoints over several step windows vs their members and avg5 (facts only).

    python -m rswm.eval.avg_windows --out outputs/figures/avg_windows

Per run (E0+T0 0_full33k, E0+T3 0_full1ep) and horizon h1/h5/h10/h20: scene-mean probe position error on valid (eval dirs
valid_slide10_h20_<ckpt>, scene bootstrap 95 % CI, same loader / bootstrap as report_2x2). Rows: every member checkpoint, avg5,
the windows; per window two extra columns at every h: window − min(members), window − median(members) (point estimates of the
scene means). Writes avg_windows.md / .json / .csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rswm import paths
from rswm.eval.e0e2_report import boot, load, scene_means

HS = (1, 5, 10, 20)
RUNS = {"E0T0": "pusht/e0_dino/t0_onestep/0_full33k", "E0T3": "pusht/e0_dino/t3_perturb/0_full1ep"}
WINDOWS = {"E0T0": {"avgW1": [36220, 39520, 42820, 46120, 49420], "avgW2": [56020, 59320, 61929],
                    "avgW3": [36220, 39520, 42820, 46120, 49420, 52720, 56020, 59320, 61929], "avgW4": [39520, 46120, 52720, 59320]},
           "E0T3": {"avgW1": [36220, 39520, 42820, 46120, 49420], "avgW2": [56020, 59320, 61929]}}
AVG5 = [49420, 52720, 56020, 59320, 61929]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/figures/avg_windows"); ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res, md, rows = {}, ["# Weight averaging over step windows: probe position error on valid (px, scene mean [scene-bootstrap 95 % CI]; h1 / h5 / h10 / h20)", ""], []
    for cell, rel in RUNS.items():
        run = paths.output_dir() / rel
        steps = sorted({s for w in WINDOWS[cell].values() for s in w} | set(AVG5))
        sm = {}
        for name in [f"step{s}" for s in steps] + ["avg5"] + list(WINDOWS[cell]):
            e = load(run / "eval" / f"valid_slide10_h20_{name}")
            if e is None or "state_pos" not in e:
                md.append(f"- {cell} {name}: not evaluated"); continue
            x = scene_means(e["state_pos"], e["scene"]); m, lo, hi, n = boot(x, a.n_boot)
            sm[name] = {"mean": {h: float(m[h - 1]) for h in HS}, "lo": {h: float(lo[h - 1]) for h in HS}, "hi": {h: float(hi[h - 1]) for h in HS}, "n_scenes": {h: int(n[h - 1]) for h in HS}}
        res[cell] = {"single": {k: v for k, v in sm.items() if k.startswith("step")}, "avg5": sm.get("avg5"), "windows": {}}
        md += [f"## {cell} ({rel})", "", "| checkpoint | members | " + " | ".join(f"h{h}" for h in HS) + " |", "|---|---|" + "---|" * len(HS)]
        for s in steps:
            k = f"step{s}"
            if k in sm:
                md.append(f"| {k} | – | " + " | ".join(f"{sm[k]['mean'][h]:.1f} [{sm[k]['lo'][h]:.1f}, {sm[k]['hi'][h]:.1f}]" for h in HS) + " |")
        if "avg5" in sm:
            md.append("| avg5 | " + "/".join(map(str, AVG5)) + " | " + " | ".join(f"{sm['avg5']['mean'][h]:.1f} [{sm['avg5']['lo'][h]:.1f}, {sm['avg5']['hi'][h]:.1f}]" for h in HS) + " |")
        md += ["", "| window | members | " + " | ".join(f"h{h}" for h in HS) + " | " + " | ".join(f"h{h}: win − min(members) / win − median(members)" for h in HS) + " |",
               "|---|---|" + "---|" * (2 * len(HS))]
        for w, mem in list(WINDOWS[cell].items()) + [("avg5", AVG5)]:
            if w not in sm or any(f"step{s}" not in sm for s in mem):
                continue
            mm = {h: [sm[f"step{s}"]["mean"][h] for s in mem] for h in HS}
            d = {h: {"window": sm[w]["mean"][h], "min_member": float(min(mm[h])), "median_member": float(np.median(mm[h])),
                     "argmin_member": int(mem[int(np.argmin(mm[h]))]), "minus_min": sm[w]["mean"][h] - float(min(mm[h])),
                     "minus_median": sm[w]["mean"][h] - float(np.median(mm[h])), "below_min": bool(sm[w]["mean"][h] < min(mm[h])),
                     "above_median": bool(sm[w]["mean"][h] > np.median(mm[h]))} for h in HS}
            res[cell]["windows"][w] = {"members": mem, "stats": sm[w], "vs_members": d}
            md.append(f"| {w} | " + "/".join(map(str, mem)) + " | " + " | ".join(f"{sm[w]['mean'][h]:.1f} [{sm[w]['lo'][h]:.1f}, {sm[w]['hi'][h]:.1f}]" for h in HS) + " | "
                      + " | ".join(f"{d[h]['minus_min']:+.1f} (min {d[h]['min_member']:.1f} @ {d[h]['argmin_member']}) / {d[h]['minus_median']:+.1f} (median {d[h]['median_member']:.1f})" for h in HS) + " |")
            for h in HS:
                rows.append({"cell": cell, "window": w, "members": " ".join(map(str, mem)), "h": h, **{k: v for k, v in d[h].items()}, "lo": sm[w]["lo"][h], "hi": sm[w]["hi"][h]})
        md.append("")
    (out / "avg_windows.md").write_text("\n".join(md) + "\n"); (out / "avg_windows.json").write_text(json.dumps(res, indent=1))
    with open(out / "avg_windows.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
