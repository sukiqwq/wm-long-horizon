"""Arithmetic weight average of several step checkpoints of one run -> checkpoints/model_<name>.pth (never overwrites an existing file).

    python -m rswm.eval.avg_ckpt --run_dir <run> --ckpts step49420,step52720,step56020,step59320,step61929 --name avg5

Averages every floating-point tensor of the pickled modules (predictor, decoder, action / proprio encoders and, for E2, the encoder
with its bypass); integer buffers are taken from the last checkpoint; optimizers are dropped. The payload keeps `epoch` and sets
`global_step` to the last checkpoint's and `averaged_from` to the list, so rollout_sliding / probe fit load it like any checkpoint.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from rswm import compat

compat.setup_upstream()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True); ap.add_argument("--ckpts", required=True); ap.add_argument("--name", default="avg5")
    a = ap.parse_args(argv)
    run = Path(a.run_dir); names = a.ckpts.split(",")
    out = run / "checkpoints" / f"model_{a.name}.pth"
    if out.exists():
        print(f"[avg_ckpt] {out} exists; not overwritten"); return
    payloads = [torch.load(run / "checkpoints" / f"model_{n}.pth", map_location="cpu", weights_only=False) for n in names]
    base = payloads[-1]
    result = {}
    for k, v in base.items():
        if isinstance(v, torch.nn.Module):
            sd = v.state_dict()
            for t in sd:
                if sd[t].is_floating_point():
                    sd[t] = torch.stack([p[k].state_dict()[t].float() for p in payloads]).mean(0).to(sd[t].dtype)
            v.load_state_dict(sd)
            result[k] = v
        elif k.endswith("_optimizer") or k == "rng":
            continue
        else:
            result[k] = v
    result["averaged_from"] = names
    torch.save(result, out)
    n = sum(p.numel() for k, v in result.items() if isinstance(v, torch.nn.Module) for p in v.parameters())
    print(f"[avg_ckpt] {out}: mean of {names} ({n / 1e6:.1f} M parameters)")


if __name__ == "__main__":
    main()
