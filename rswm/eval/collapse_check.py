"""Suspected-collapse check on a finished rollout evaluation (rule of 2026-11-11, applied to the epoch-3
checkpoint of T2-v2 / T4): the run is flagged "suspected collapse" when

    action sensitivity at h=<asens_h>  <  asens_min   (default 0.3)
or  probe position error at h=1       >  pos_factor × T0's mean h=1 error   (default 2×)

The run is NOT stopped; the check only writes <eval_dir>/collapse_check.json, prints the verdict and, with
--note, appends one markdown line to a notes file (e.g. notes/experiments.md).

    python -m rswm.eval.collapse_check <eval_dir> --ref <t0_eval_dir> [<t0_eval_dir> ...] [--label "T2-v2 s0 e3"]
                                       [--asens_h 20 --asens_min 0.3 --pos_factor 2 --note notes/experiments.md]
    (or --ref_pos_h1 <px> instead of --ref)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional


def _h(summary: Dict, key: str, h: int) -> Optional[float]:
    d = summary.get(key) or {}
    v = d.get(str(h), d.get(h))
    return None if v is None else float(v["mean"])


def check(summary: Dict, ref_pos_h1: float, asens_h: int = 20, asens_min: float = 0.3, pos_factor: float = 2.0) -> Dict:
    asens = _h(summary, "action_sens", asens_h)
    pos1 = _h(summary, "state_pos", 1)
    reasons = []
    if asens is not None and asens < asens_min:
        reasons.append(f"action_sens h{asens_h} = {asens:.3g} < {asens_min}")
    if pos1 is not None and pos1 > pos_factor * ref_pos_h1:
        reasons.append(f"state_pos h1 = {pos1:.3g} > {pos_factor} x T0 {ref_pos_h1:.3g}")
    return {"suspected_collapse": bool(reasons), "reasons": reasons, "action_sens": asens, "asens_h": asens_h,
            "asens_min": asens_min, "state_pos_h1": pos1, "ref_pos_h1": ref_pos_h1, "pos_factor": pos_factor,
            "missing": [k for k, v in (("action_sens", asens), ("state_pos", pos1)) if v is None]}


def ref_from_dirs(dirs) -> float:
    vals = [_h(json.load(open(Path(d) / "metrics.json")), "state_pos", 1) for d in dirs]
    vals = [v for v in vals if v is not None]
    if not vals:
        raise ValueError("no state_pos h1 in the reference evals (run the probe first)")
    return sum(vals) / len(vals)


def main(argv=None) -> Dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir")
    ap.add_argument("--ref", nargs="*", default=[], help="T0 eval dirs; their mean state_pos h1 is the reference")
    ap.add_argument("--ref_pos_h1", type=float, default=None)
    ap.add_argument("--asens_h", type=int, default=20)
    ap.add_argument("--asens_min", type=float, default=0.3)
    ap.add_argument("--pos_factor", type=float, default=2.0)
    ap.add_argument("--label", default=None)
    ap.add_argument("--note", default=None, help="markdown file to append the verdict line to")
    a = ap.parse_args(argv)
    d = Path(a.eval_dir)
    summary = json.load(open(d / "metrics.json"))
    ref = a.ref_pos_h1 if a.ref_pos_h1 is not None else ref_from_dirs(a.ref)
    res = check(summary, ref, a.asens_h, a.asens_min, a.pos_factor)
    res["eval_dir"] = str(d)
    (d / "collapse_check.json").write_text(json.dumps(res, indent=1))
    label = a.label or str(d)
    verdict = "**疑似塌缩 / suspected collapse**" if res["suspected_collapse"] else "no collapse flag"
    asens = "n/a" if res["action_sens"] is None else f"{res['action_sens']:.3g}"
    pos = "n/a" if res["state_pos_h1"] is None else f"{res['state_pos_h1']:.3g}"
    line = (f"- collapse check {label}: {verdict} — action_sens h{a.asens_h} = {asens} (min {a.asens_min}), "
            f"state_pos h1 = {pos} px (limit {a.pos_factor} x T0 {ref:.3g} = {a.pos_factor * ref:.3g})"
            + (f"; reasons: {'; '.join(res['reasons'])}" if res["reasons"] else "")
            + (f"; missing: {', '.join(res['missing'])}" if res["missing"] else ""))
    print(line)
    if a.note:
        with open(a.note, "a") as f:
            f.write(line + "\n")
    return res


if __name__ == "__main__":
    main()
