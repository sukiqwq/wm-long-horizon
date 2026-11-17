"""Probe learning curve: how many fitting trajectories does the state probe need? (main experiment, step B, 2026-11-17)

    python -m rswm.eval.probe_curve --run_dir <run> --epoch <ckpt> --out outputs/probes/curve_<tag> [--levels 100,200,400,800,1600]
                                    [--sets configs/eval_sets/probe_sets.json] [--write_setting configs/eval_sets/probe_setting.json]

Sets (`probe_sets.json`, created once with seed 0 and reused for every encoder): 20 random train scenes are HELD OUT from every
probe fit and provide the learning-curve error (5 random replays per held-out scene, all frames); the fitting sets of
100 / 200 / 400 / 800 / 1600 trajectories come from the other 165 scenes — at most one replay per scene (scenes spread evenly)
below 165, equal numbers of replays per scene above. All frames of a trajectory are used (frameskip grid), probe.py defaults
otherwise. The valid split is never used for selection; its error is reported as the final floor only.
n* = the smallest level whose improvement to the next level is < 0.3 px on the held-out scenes (else the largest level).
Writes <out>/curve.json, <out>/n<level>/probe.pt per level and, with --write_setting, the fitting setting (n*, fit_ids,
check_ids) that `probe fit --traj_file` and scripts/server/e0e2_chain.sh use for E0 and E2 alike.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from rswm import compat, paths
from rswm.eval import probe as P

compat.setup_upstream()

REPLAYS, N_SCENES = 101, 185
PLATEAU_PX = 0.3


def build_sets(path: Path, levels, seed: int = 0, n_heldout: int = 20, heldout_replays: int = 5) -> dict:
    if path.exists():
        return json.load(open(path))
    rng = np.random.default_rng(seed)
    L = np.array(pickle.load(open(paths.data_dir() / "pusht_noise" / "train" / "seq_lengths.pkl", "rb")))
    assert len(L) == REPLAYS * N_SCENES
    scenes = np.arange(N_SCENES)
    heldout = sorted(rng.choice(scenes, n_heldout, replace=False).tolist())
    rest = [s for s in scenes if s not in heldout]
    heldout_eval = [int(s * REPLAYS + r) for s in heldout for r in sorted(rng.choice(REPLAYS, heldout_replays, replace=False).tolist())]
    sets = {}
    for n in levels:
        if n <= len(rest):
            pick = [rest[i] for i in np.linspace(0, len(rest) - 1, n).round().astype(int)]  # evenly spread scenes, one replay each
            ids = [int(s * REPLAYS + rng.integers(REPLAYS)) for s in pick]
        else:
            k, extra = divmod(n, len(rest))
            extra_scenes = set(rng.choice(rest, extra, replace=False).tolist())
            ids = []
            for s in rest:
                m = k + (1 if s in extra_scenes else 0)
                ids += [int(s * REPLAYS + r) for r in sorted(rng.choice(REPLAYS, m, replace=False).tolist())]
        sets[str(n)] = sorted(ids)
    out = {"seed": seed, "heldout_scenes": heldout, "heldout_eval_ids": heldout_eval, "levels": sets,
           "note": "scene k = idx 101k..101k+100; held-out scenes never used for fitting; valid split only reported"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True); ap.add_argument("--epoch", default="latest"); ap.add_argument("--out", required=True)
    ap.add_argument("--levels", default="100,200,400,800,1600"); ap.add_argument("--sets", default=str(paths.REPO_ROOT / "configs" / "eval_sets" / "probe_sets.json"))
    ap.add_argument("--write_setting", default=None, help="write the n* fitting setting to this JSON (probe fit --traj_file)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    from rswm.eval.rollout import load_traj_datasets, load_world_model

    t0 = time.time()
    levels = [int(x) for x in a.levels.split(",")]
    sets = build_sets(Path(a.sets), levels)
    device = a.device if torch.cuda.is_available() else "cpu"
    model, cfg, _ = load_world_model(a.run_dir, a.epoch, device)
    env, fs = str(cfg.env.name), int(cfg.frameskip)
    spec = P.STATE_SPEC[env]
    dsets = load_traj_datasets(cfg)
    union = sorted({i for n in levels for i in sets["levels"][str(n)]})
    print(f"[curve] encoding {len(union)} fitting trajectories (union of levels {levels}) + {len(sets['heldout_eval_ids'])} held-out + valid")
    z_u, s_u, owner_u = P.encode_dataset_frames(model, dsets["train"], union, fs, 10**6, device)
    pos_of = {tid: k for k, tid in enumerate(union)}
    z_h, s_h, _ = P.encode_dataset_frames(model, dsets["train"], sets["heldout_eval_ids"], fs, 10**6, device)
    z_v, s_v, _ = P.encode_dataset_frames(model, dsets["valid"], list(range(len(dsets["valid"]))), fs, 10**6, device)
    print(f"[curve] encoded: fit {z_u.shape[0]} frames, held-out {z_h.shape[0]}, valid {z_v.shape[0]}; {time.time() - t0:.0f} s")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    curve = {}
    for n in levels:
        ids = sets["levels"][str(n)]
        sel = torch.cat([torch.nonzero(owner_u == pos_of[i]).flatten() for i in ids])
        owner = torch.cat([torch.full((int((owner_u == pos_of[i]).sum()),), k) for k, i in enumerate(ids)])
        probe, rep = P.fit_probe(z_u[sel], s_u[sel], owner, spec, env, device=device, verbose=False)
        eh, ev = P.probe_error(probe, z_h, s_h, env, device), P.probe_error(probe, z_v, s_v, env, device)
        curve[str(n)] = {"n_traj": n, "n_frames": int(sel.numel()), "val10_pos_err": rep["val_pos_err"], "heldout_pos_err": eh["pos_err"],
                         "heldout_pos_err_median": eh["pos_err_median"], "valid_pos_err": ev["pos_err"], "valid_pos_err_median": ev["pos_err_median"]}
        if "angle_err" in eh:
            curve[str(n)].update({"heldout_angle_err": eh["angle_err"], "valid_angle_err": ev["angle_err"]})
        d = out / f"n{n}"; d.mkdir(exist_ok=True)
        torch.save({"state_dict": probe.state_dict(), "spec": spec, "emb_dim": z_u.shape[-1], "hidden": 128, "patch_dim": 128, "env": env,
                    "run_dir": str(a.run_dir), "report": {**rep, "fit_ids": ids, "heldout": eh, "valid": ev}}, d / "probe.pt")
        print(f"[curve] n={n:5d} ({sel.numel()} frames): internal val {rep['val_pos_err']:.2f} px | held-out 20 scenes {eh['pos_err']:.2f} px "
              f"(median {eh['pos_err_median']:.2f}) | valid {ev['pos_err']:.2f} px; {time.time() - t0:.0f} s")
    n_star = levels[-1]
    for i, n in enumerate(levels[:-1]):
        if curve[str(n)]["heldout_pos_err"] - curve[str(levels[i + 1])]["heldout_pos_err"] < PLATEAU_PX:
            n_star = n; break
    result = {"run_dir": str(a.run_dir), "epoch": str(a.epoch), "levels": levels, "curve": curve, "n_star": n_star, "plateau_px": PLATEAU_PX,
              "heldout_scenes": sets["heldout_scenes"], "seconds": round(time.time() - t0, 1)}
    (out / "curve.json").write_text(json.dumps(result, indent=1))
    print(f"[curve] n* = {n_star} (first level whose gain to the next is < {PLATEAU_PX} px on the held-out scenes) -> {out / 'curve.json'}")
    if a.write_setting:
        setting = {"n_star": n_star, "fit_ids": sets["levels"][str(n_star)], "check_ids": sets["heldout_eval_ids"], "heldout_scenes": sets["heldout_scenes"],
                   "max_frames_per_traj": 1000000, "epochs": 60, "batch_size": 256, "lr": 1e-3, "hidden": 128, "patch_dim": 128,
                   "source": f"{a.run_dir} @ {a.epoch}", "curve": curve}
        Path(a.write_setting).write_text(json.dumps(setting, indent=1))
        print(f"[curve] setting written -> {a.write_setting}")


if __name__ == "__main__":
    main()
