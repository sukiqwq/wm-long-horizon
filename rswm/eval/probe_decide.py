"""Step D of the main experiment: confirm the probe fitting size n* on the E2 encoder (first evaluation checkpoint).

    python -m rswm.eval.probe_decide --e0 outputs/probes/curve_e0/curve.json --e2 outputs/probes/curve_e2_step10973/curve.json
                                     --setting configs/eval_sets/probe_setting.json --sets configs/eval_sets/probe_sets.json

n*_final = max(n*_E0, n*_E2) (the smallest level at which BOTH curves have plateaued, < 0.3 px gain to the next level). If it
differs from the current setting, the setting file is rewritten with that level's fitting trajectories (E0 and E2 are then both
re-fitted by scripts/server/e0e2_chain.sh, whose probe directories carry the n* in their names) and a line is appended to
notes/experiments.md. Always writes <setting dir>/probe_decision.json.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from rswm import paths


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0", required=True); ap.add_argument("--e2", required=True)
    ap.add_argument("--setting", default=str(paths.REPO_ROOT / "configs/eval_sets/probe_setting.json"))
    ap.add_argument("--sets", default=str(paths.REPO_ROOT / "configs/eval_sets/probe_sets.json"))
    a = ap.parse_args(argv)
    c0, c2 = json.load(open(a.e0)), json.load(open(a.e2))
    setting, sets = json.load(open(a.setting)), json.load(open(a.sets))
    n0, n2, cur = int(c0["n_star"]), int(c2["n_star"]), int(setting["n_star"])
    final = max(n0, n2)
    rows = []
    for n in c0["levels"]:
        k = str(n)
        rows.append(f"n={n}: E0 held-out {c0['curve'][k]['heldout_pos_err']:.2f} px / valid {c0['curve'][k]['valid_pos_err']:.2f}; "
                    f"E2 held-out {c2['curve'][k]['heldout_pos_err']:.2f} / valid {c2['curve'][k]['valid_pos_err']:.2f}")
    decision = {"n_star_e0": n0, "n_star_e2": n2, "n_star_final": final, "changed": final != cur, "previous": cur, "rows": rows,
                "e2_source": c2.get("run_dir", "") + " @ " + str(c2.get("epoch", "")), "time": datetime.now(timezone.utc).strftime("%F %T UTC")}
    if final != cur:
        setting.update({"n_star": final, "fit_ids": sets["levels"][str(final)], "source": setting.get("source", "") + f"; raised to {final} by probe_decide (E2 n* = {n2})"})
        Path(a.setting).write_text(json.dumps(setting, indent=1))
    Path(a.setting).with_name("probe_decision.json").write_text(json.dumps(decision, indent=1))
    line = (f"- probe_decide ({decision['time']}): n*_E0 = {n0}, n*_E2 (step-10973 encoder) = {n2} -> n* = {final}"
            + (f" (**changed** from {cur}; E0 and E2 probes are re-fitted with {final} trajectories)" if final != cur else " (unchanged)")
            + "; " + " | ".join(rows))
    with open(paths.REPO_ROOT / "notes" / "experiments.md", "a") as f:
        f.write("\n" + line + "\n")
    print(line)


if __name__ == "__main__":
    main()
