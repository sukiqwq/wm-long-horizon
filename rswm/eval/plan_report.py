"""Summarise upstream plan.py runs of several arms on the same goals -> markdown + json (facts only).

    python -m rswm.eval.plan_report --out outputs/figures/planning_2x2 \
        --arm "A E0+T0 avg5=outputs/plan_outputs/<dir>:outputs/server_logs/sched/plan_A_e0t0_avg5.1.log:plan_A_e0t0_avg5" ...

Per arm: cumulative success rate per MPC iteration (from logs.json `mpc/success_rate`), the per-goal 0/1 list (the final
`self.is_success:` array printed by planning/mpc.py into the job log), Wilson 95% CI, wall-clock and peak memory from the scheduler
state / gpu_peak files. Across arms: field-level sha1 of plan_targets.pkl (obs_0 / obs_g / state_0 / state_g / gt_actions / goal_H),
pairwise differences of the final success rate with a paired-bootstrap 95% CI over the 50 goals (10 000 resamples) and the
number of goals won by each arm.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def per_goal_lists(job_log: Path):
    txt = job_log.read_text(errors="replace")
    blocks = re.findall(r"self\.is_success:\s*\[([^\]]*)\]", txt)
    return [np.array([t == "True" for t in b.split()], dtype=int) for b in blocks]


def targets_hash(pkl: Path):
    d = pickle.load(open(pkl, "rb"))
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = {kk: hashlib.sha1(np.ascontiguousarray(np.asarray(vv)).tobytes()).hexdigest()[:16] for kk, vv in v.items()}
        elif hasattr(v, "shape"):
            out[k] = hashlib.sha1(np.ascontiguousarray(np.asarray(v)).tobytes()).hexdigest()[:16]
        else:
            out[k] = repr(v)
    return out, hashlib.sha1(pkl.read_bytes()).hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help='"label=plan_out_dir:job_log:job_id"')
    ap.add_argument("--cell", action="append", default=[], help='"row|col=label" for the 2x2 grid (e.g. "single|T0=E E0+T0 step61929")')
    ap.add_argument("--out", required=True); ap.add_argument("--n_boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    state = json.load(open("outputs/server_logs/sched/state.json"))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    arms = {}
    for spec in a.arm:
        label, rest = spec.split("=", 1); d, log, jid = rest.split(":")
        d = Path(d)
        iters = [json.loads(l) for l in open(d / "logs.json")]
        rates = [r["mpc/success_rate"] for r in iters if "mpc/success_rate" in r]
        final = [r for r in iters if "final_eval/success_rate" in r]
        lists = per_goal_lists(Path(log))
        pg = lists[-1]
        assert len(pg) == 50 and abs(pg.mean() - rates[-1]) < 1e-9, (label, len(pg), pg.mean(), rates[-1])
        st = state.get(jid, {}); hist = (st.get("history") or [{}])[-1]
        peak = Path(f"outputs/server_logs/sched/{jid}.gpu_peak.txt")
        pk = re.search(r"peak_mib=(\d+)", peak.read_text()).group(1) if peak.exists() else "NA"
        th, bh = targets_hash(d / "plan_targets.pkl")
        arms[label] = dict(dir=str(d), job=jid, rates=rates, final=final[0] if final else None, per_goal=pg.tolist(),
                           per_iter_lists=[l.tolist() for l in lists], gpu=hist.get("gpu", st.get("gpu")), started=hist.get("started", st.get("started")), finished=hist.get("finished", st.get("finished")),
                           rc=hist.get("rc"), peak_mib=pk, targets_fields=th, targets_file_sha1=bh)
    rng = np.random.default_rng(a.seed)
    pairs = []
    labels = list(arms)
    for x, y in combinations(labels, 2):
        px, py = np.array(arms[x]["per_goal"]), np.array(arms[y]["per_goal"])
        diff = px - py; n = len(diff)
        idx = rng.integers(0, n, size=(a.n_boot, n))
        boots = diff[idx].mean(1)
        pairs.append(dict(a=x, b=y, diff=float(diff.mean()), ci=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                          a_only=int(((px == 1) & (py == 0)).sum()), b_only=int(((px == 0) & (py == 1)).sum()), both=int(((px == 1) & (py == 1)).sum())))
    same = len({json.dumps(v["targets_fields"], sort_keys=True) for v in arms.values()}) == 1
    lines = [f"Planning report ({commit}); targets field-level identical across arms: {same}", ""]
    lines += ["| arm | iter 0 | iter 1 | iter 2 | final (Wilson 95% CI) | successes | wall-clock | GPU | peak MiB | rc | dir |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for l, v in arms.items():
        k = int(sum(v["per_goal"])); lo, hi = wilson(k, 50)
        wall = ""
        if v["started"] and v["finished"]:
            from datetime import datetime
            t = datetime.fromisoformat(v["finished"]) - datetime.fromisoformat(v["started"]); wall = f"{t.total_seconds() / 3600:.2f} h"
        r = v["rates"] + [None] * (3 - len(v["rates"]))
        lines.append(f"| {l} | " + " | ".join("" if x is None else f"{x:.2f}" for x in r) + f" | {k / 50:.2f} [{lo:.2f}, {hi:.2f}] | {k}/50 | {wall} | {v['gpu']} | {v['peak_mib']} | {v['rc']} | {Path(v['dir']).name} |")
    if a.cell:
        cells = {}
        for c in a.cell:
            rc_, lab = c.split("=", 1); r, col = rc_.split("|"); cells[(r, col)] = lab
        rows = list(dict.fromkeys(r for r, _ in cells)); cols = list(dict.fromkeys(c for _, c in cells))
        def cell_txt(lab):
            v = arms[lab]; k0, k2 = int(sum(v["per_iter_lists"][0])), int(sum(v["per_goal"]))
            (l0, h0), (l2, h2) = wilson(k0, 50), wilson(k2, 50)
            return f"iter 0: {k0 / 50:.2f} [{l0:.2f}, {h0:.2f}] / iter 2: {k2 / 50:.2f} [{l2:.2f}, {h2:.2f}]"
        lines += ["", "2×2 grid (cumulative success rate after MPC iteration 0 / iteration 2, Wilson 95% CI, 50 goals):", "",
                  "| | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for r in rows:
            lines.append(f"| {r} | " + " | ".join(cell_txt(cells[(r, c)]) if (r, c) in cells else "" for c in cols) + " |")
        extra = [l for l in arms if l not in cells.values()]
        for l in extra:
            lines.append(f"| {l} | " + cell_txt(l) + " |" + " |" * (len(cols) - 1))
    lines += ["", "Per-goal success (final iteration, goal index 0–49):"]
    for l, v in arms.items():
        lines.append(f"- {l}: " + "".join(str(x) for x in v["per_goal"]))
    lines += ["", "| pair | Δ success rate | paired bootstrap 95% CI | won only by first / only by second / both |", "|---|---|---|---|"]
    for p in pairs:
        lines.append(f"| {p['a']} − {p['b']} | {p['diff']:+.2f} | [{p['ci'][0]:+.2f}, {p['ci'][1]:+.2f}] | {p['a_only']} / {p['b_only']} / {p['both']} |")
    lines += ["", "plan_targets.pkl: file sha1 / field hashes"]
    for l, v in arms.items():
        lines.append(f"- {l}: file {v['targets_file_sha1']}; fields {json.dumps(v['targets_fields'], sort_keys=True)}")
    (out / "plan_report.md").write_text("\n".join(lines) + "\n")
    json.dump(dict(commit=commit, arms=arms, pairs=pairs, targets_identical=same), open(out / "plan_report.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
