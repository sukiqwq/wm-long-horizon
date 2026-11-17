"""Scene-level evaluation sets for Push-T (RQ1 step 3, 2026-11-17).

`pusht_noise/train` is 185 initial states ("scenes") × 101 noisy replays, contiguous in index (scene k = idx 101k … 101k+100,
same episode length within a scene). Replays of one scene share the block-motion onset and every other event, so trajectories
are only independent across scenes; the old held-out set (idx 2929–2978) was 50 replays of scene 29.

    python -m rswm.eval.pusht_scenes [--out configs/eval_sets] [--min_index 1010] [--replays 0,50]

writes
  pusht_scenes_h20.json   every scene with >= 111 raw steps (horizon 20 with 3 context frames, frameskip 5), `replays` per scene
  pusht_scenes_h40.json   every trajectory with >= 211 raw steps (= all replays of the only two long scenes, 29 and 160)
each {"traj_idx": [...], "scene": [...], "horizon": H, "min_len": L, "note": ...}; rswm.eval.rollout takes them via `traj_file=`.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from rswm import paths

REPLAYS_PER_SCENE = 101
N_CTX, FRAMESKIP = 3, 5


def min_len(H: int) -> int:
    return (N_CTX + H - 1) * FRAMESKIP + 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(paths.REPO_ROOT / "configs" / "eval_sets"))
    ap.add_argument("--min_index", type=int, default=1010, help="first scene-clean index (scene 9 = idx 909..1009 overlaps the 1000-rollout training subset)")
    ap.add_argument("--replays", default="0,50", help="replay offsets inside each scene for the h20 set")
    a = ap.parse_args(argv)
    L = np.array(pickle.load(open(paths.data_dir() / "pusht_noise" / "train" / "seq_lengths.pkl", "rb")))
    scene = np.arange(len(L)) // REPLAYS_PER_SCENE
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    offsets = [int(x) for x in a.replays.split(",")]

    sets = {}
    ok20 = (np.arange(len(L)) >= a.min_index) & (L >= min_len(20))
    idx20 = []
    for s in np.unique(scene[ok20]):
        members = np.where((scene == s) & ok20)[0]
        idx20 += [int(members[o]) for o in offsets if o < len(members)]
    sets["pusht_scenes_h20"] = {"traj_idx": idx20, "scene": [int(scene[i]) for i in idx20], "horizon": 20, "min_len": min_len(20),
                               "note": f"{len(np.unique(scene[ok20]))} scenes x replays {offsets} (idx >= {a.min_index}, >= {min_len(20)} raw steps)"}
    ok40 = (np.arange(len(L)) >= a.min_index) & (L >= min_len(40))
    idx40 = [int(i) for i in np.where(ok40)[0]]
    sets["pusht_scenes_h40"] = {"traj_idx": idx40, "scene": [int(scene[i]) for i in idx40], "horizon": 40, "min_len": min_len(40),
                               "note": f"all {len(idx40)} trajectories with >= {min_len(40)} raw steps = {len(np.unique(scene[ok40]))} scenes x all replays"}
    for name, d in sets.items():
        (out / f"{name}.json").write_text(json.dumps(d))
        print(f"[pusht_scenes] {name}: {len(d['traj_idx'])} trajectories, {len(set(d['scene']))} scenes -> {out / (name + '.json')}  ({d['note']})")


if __name__ == "__main__":
    main()
