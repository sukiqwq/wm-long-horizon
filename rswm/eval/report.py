"""Compact result row (plan of 2026-11-11 §6 / reporting format of 2026-11-12): per variant, epoch 10,

    | 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |

h20 probe position error (px), action sensitivity at h20, divergence step for c = 5 with τ = 5 × the mean step-1
latent MSE of the T0 reference evals (same τ for every variant), relative residual norm ‖Δ‖/‖z_dino‖ (E2 only).
Several eval dirs (seeds) -> mean ± std over seeds (per-seed values are trajectory means).

    python -m rswm.eval.report "E2+T0 (1 seed)" <eval_dir>[,<eval_dir>...] --t0 <t0_eval_dir> [...] \
        [--h 20] [--c 5] [--note notes/presentation_data.md] [--status "epoch 10"]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from rswm.eval import metrics as M


def _mean_h(summary: dict, key: str, h: int) -> Optional[float]:
    d = summary.get(key) or {}
    v = d.get(str(h))
    return None if v is None else float(v["mean"])


def t0_tau(t0_dirs: List[str], c: float) -> float:
    m = [float(json.load(open(Path(d) / "metrics.json"))["latent_mse"]["1"]["mean"]) for d in t0_dirs]
    return c * float(np.mean(m))


def row_numbers(eval_dirs: List[str], tau: float, h: int = 20) -> dict:
    pos, sens, div, res, never = [], [], [], [], []
    for d in eval_dirs:
        d = Path(d)
        s = json.load(open(d / "metrics.json"))
        pos.append(_mean_h(s, "state_pos", h))
        sens.append(_mean_h(s, "action_sens", h))
        curves = np.load(d / "curves.npz")
        steps = M.divergence_step(torch.tensor(curves["latent_mse"]), tau).float()
        div.append(steps.mean().item()); never.append(float((steps > curves["latent_mse"].shape[1]).float().mean()))
        r = s.get("rel_residual")
        res.append(None if r is None else float(r["mean"]))
    return {"state_pos": pos, "action_sens": sens, "div": div, "frac_never": never, "rel_residual": res, "n_seeds": len(eval_dirs)}


def _fmt(vals: List[Optional[float]], unit: str = "", digits: int = 2) -> str:
    v = [x for x in vals if x is not None]
    if not v:
        return "—"
    if len(v) == 1:
        return f"{v[0]:.{digits}f}{unit}"
    return f"{np.mean(v):.{digits}f} ± {np.std(v, ddof=1):.{digits}f}{unit}"


def format_row(label: str, nums: dict, status: str = "") -> str:
    pos = _fmt(nums["state_pos"], " px", 0 if all(x is None or x >= 10 for x in nums["state_pos"]) else 1)
    sens = _fmt(nums["action_sens"], "", 3 if all(x is not None and x < 0.1 for x in nums["action_sens"]) else 2)
    div = _fmt(nums["div"], "", 1)
    never = [x for x in nums["frac_never"] if x]
    if never:
        div += f" ({100 * np.mean(nums['frac_never']):.0f} % never)"
    res = _fmt(nums["rel_residual"], "", 3)
    tail = f" {status}" if status else ""
    return f"| {label}{tail} | {pos} | {sens} | {div} | {res} |"


HEADER = "| 变体 | h20 位置误差 | 动作敏感度 | 发散步 | 残差范数 |\n|---|---|---|---|---|"


def main(argv=None) -> Tuple[str, dict]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label")
    ap.add_argument("eval_dirs", help="comma-separated eval dirs (seeds) of ONE variant")
    ap.add_argument("--t0", nargs="+", required=True, help="T0 eval dirs defining τ (same epoch group)")
    ap.add_argument("--h", type=int, default=20)
    ap.add_argument("--c", type=float, default=5.0)
    ap.add_argument("--status", default="")
    ap.add_argument("--note", default=None, help="markdown file to append the row to (with a dated header line)")
    a = ap.parse_args(argv)
    tau = t0_tau(a.t0, a.c)
    nums = row_numbers([d for d in a.eval_dirs.split(",") if d], tau, a.h)
    row = format_row(a.label, nums, a.status)
    print(HEADER); print(row)
    if a.note:
        p = Path(a.note)
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        with open(p, "a") as f:
            f.write(f"\n<!-- {stamp}; tau c={a.c:g} from T0 = {tau:.4f}; dirs: {a.eval_dirs} -->\n{HEADER}\n{row}\n")
    return row, nums


if __name__ == "__main__":
    main()
