"""One-step validation loss of saved checkpoints (same loss as training, valid split, whole valid slice dataset).

    python -m rswm.eval.val_loss --run_dir <run> --ckpts step10973,step21947,...   # -> <run>/eval/val_loss_<ckpt>.json

Rebuilds the valid TrajSlicerDataset exactly as the trainer does (hydra.yaml of the run: num_hist, num_pred = 1, frameskip) and
averages rswm.objectives.compute_loss(train=False) over all batches (batch size = the run's gpu_batch_size). Used for the
"does the one-step validation loss still fall while the rollout error rises?" question of the main experiment.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

from rswm import compat, objectives

compat.setup_upstream()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True); ap.add_argument("--ckpts", required=True, help="comma-separated, e.g. step10973,latest")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    from rswm.eval.rollout import load_world_model

    run = Path(a.run_dir)
    cfg = OmegaConf.load(run / "hydra.yaml")
    datasets, _ = hydra.utils.call(cfg.env.dataset, num_hist=cfg.num_hist, num_pred=cfg.num_pred, frameskip=cfg.frameskip)
    dl = torch.utils.data.DataLoader(datasets["valid"], batch_size=int(cfg.gpu_batch_size), shuffle=False, num_workers=4)
    device = a.device if torch.cuda.is_available() else "cpu"
    (run / "eval").mkdir(exist_ok=True)
    for ck in a.ckpts.split(","):
        out = run / "eval" / f"val_loss_{ck}.json"
        if out.exists() and not a.force:
            print(f"[val_loss] {out} exists"); continue
        t0 = time.time()
        model, _, _ = load_world_model(str(run), ck, device)
        sums, n = {}, 0
        with torch.no_grad():
            for obs, act, _ in dl:
                obs = {k: v.to(device) for k, v in obs.items()}; act = act.to(device)
                loss, comps = objectives.compute_loss(model, obs, act, cfg, train=False, t_epoch=None)
                b = act.shape[0]
                sums["loss"] = sums.get("loss", 0.0) + float(loss) * b
                for k, v in comps.items():
                    if k == "loss":  # compute_loss returns the total separately; comps["loss"] would double-count it
                        continue
                    sums[k] = sums.get(k, 0.0) + float(v.mean()) * b
                n += b
        res = {k: v / n for k, v in sums.items()}
        res.update({"ckpt": ck, "n_windows": n, "n_batches": len(dl), "seconds": round(time.time() - t0, 1)})
        out.write_text(json.dumps(res, indent=1))
        print(f"[val_loss] {run.name} {ck}: loss {res['loss']:.5f} over {n} windows ({res['seconds']} s) -> {out}")
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
