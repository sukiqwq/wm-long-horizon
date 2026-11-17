"""RQ1 step 2: baseline-relative rollout metrics, computed OFFLINE from an existing eval dir (no model, no GPU).

    python -m rswm.eval.baseline_relative <eval_dir> [<eval_dir> ...]

Reads latents.pt (true latents of context + rollout frames, dataset states), curves.npz and metrics.json and adds
  copy_last_latent_mse / copy_last_latent_cos   copy-last-frame baseline in latent space (last true context latent as the
                                                prediction for every step; same distance as latent_mse / latent_cos)
  latent_gain (= baseline − model) and latent_ratio (= model / baseline), per trajectory and step
  skill_horizon_latent                          first step at which the model's latent MSE >= the baseline's (T + 1 = never)
  copy_last_state_pos (+ _angle)                copy-last-frame baseline in state space: the TRUE state of the last context frame
  state_pos_gain, state_pos_ratio, skill_horizon_pos   against the probe's state_pos curve (needs `probe apply` first)
to curves.npz (per-trajectory arrays) and metrics.json (summaries at the eval's horizons; skill horizons as
mean / median / frac_never / n). Idempotent: re-running overwrites the same keys and nothing else.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from rswm.eval import metrics as M
from rswm.eval.probe import ANGLE_DIMS, POS_PAIRS


def compute(eval_dir: Path) -> Dict[str, object]:
    lat = torch.load(eval_dir / "latents.pt", map_location="cpu", weights_only=False)
    summary = json.load(open(eval_dir / "metrics.json"))
    curves = dict(np.load(eval_dir / "curves.npz"))
    meta = summary["meta"]
    n_ctx, env, H = int(meta["num_hist"]), meta["env"], int(meta["horizon"])
    horizons = [int(h) for h in summary["latent_mse"].keys()]
    z = lat["z_true"].float()
    model_mse = torch.from_numpy(curves["latent_mse"]).float()
    new: Dict[str, torch.Tensor] = {}
    new["copy_last_latent_mse"] = M.copy_last_latent_err(z, n_ctx, "mse")
    new["copy_last_latent_cos"] = M.copy_last_latent_err(z, n_ctx, "cos")
    new["latent_gain"] = M.baseline_gain(model_mse, new["copy_last_latent_mse"])
    new["latent_ratio"] = M.baseline_ratio(model_mse, new["copy_last_latent_mse"])
    steps = {"skill_horizon_latent": M.skill_horizon(model_mse, new["copy_last_latent_mse"])}
    st = lat["state"].float()
    e = M.copy_last_state_err(st, n_ctx, POS_PAIRS[env], ANGLE_DIMS.get(env, ()))
    new["copy_last_state_pos"] = e["pos"]
    if "angle" in e:
        new["copy_last_state_angle"] = e["angle"]
    if "state_pos" in curves:
        sp = torch.from_numpy(curves["state_pos"]).float()
        new["state_pos_gain"] = M.baseline_gain(sp, e["pos"])
        new["state_pos_ratio"] = M.baseline_ratio(sp, e["pos"])
        steps["skill_horizon_pos"] = M.skill_horizon(sp, e["pos"])
    for k, v in new.items():
        curves[k] = v.numpy(); summary[k] = M.summarize(v, horizons)
    for k, v in steps.items():
        curves[k] = v.numpy(); summary[k] = M.summarize_horizon_steps(v, H)
    np.savez(eval_dir / "curves.npz", **curves)
    (eval_dir / "metrics.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir", nargs="+")
    a = ap.parse_args(argv)
    for d in a.eval_dir:
        d = Path(d)
        if not (d / "latents.pt").exists():
            print(f"[baseline_relative] {d}: no latents.pt, skipped"); continue
        s = compute(d)
        hs = list(s["latent_mse"].keys())
        line = f"[baseline_relative] {d}\n   latent MSE   " + " ".join(f"h{h}={s['latent_mse'][h]['mean']:.3f}" for h in hs)
        line += "\n   copy-last    " + " ".join(f"h{h}={s['copy_last_latent_mse'][h]['mean']:.3f}" for h in hs)
        sh = s["skill_horizon_latent"]
        line += f"\n   skill_horizon_latent mean {sh['mean']:.1f} median {sh['median']:.0f} never {sh['frac_never']:.0%} (n {sh['n']}, T {sh['T']})"
        if "skill_horizon_pos" in s:
            sh = s["skill_horizon_pos"]
            line += (f"\n   state_pos    " + " ".join(f"h{h}={s['state_pos'][h]['mean']:.1f}" for h in hs) + "\n   copy-last pos" +
                     " ".join(f" h{h}={s['copy_last_state_pos'][h]['mean']:.1f}" for h in hs) +
                     f"\n   skill_horizon_pos mean {sh['mean']:.1f} median {sh['median']:.0f} never {sh['frac_never']:.0%}")
        print(line)


if __name__ == "__main__":
    main()
