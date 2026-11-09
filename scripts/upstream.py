#!/usr/bin/env python
"""Run dino_wm's *unmodified* entry points inside our environment (Phase 0 reproduction and
for planning with the authors' checkpoints):

    python scripts/upstream.py train env=point_maze env.dataset.n_rollout=100 training.epochs=2
    python scripts/upstream.py plan --config-name plan_pusht.yaml model_name=pusht

Defaults injected unless you override them on the command line:
  train: ckpt_base_path=$RSWM_OUTPUT_DIR/upstream   -> runs in $RSWM_OUTPUT_DIR/upstream/outputs/<date>/<time>
  plan : ckpt_base_path=$RSWM_DATA_DIR/checkpoints/dino_wm  (where scripts/download_data.sh checkpoints puts
         the authors' models: <ckpt_base_path>/outputs/<model_name>/{hydra.yaml,checkpoints/})
         hydra.run.dir=$RSWM_OUTPUT_DIR/plan_outputs/<timestamp>_<model_name>_gH<goal_H or 'cfg'>
  plan + RSWM_SERIAL_VENV=1: eval envs run in-process (rswm.serial_venv) instead of 50 subprocesses
"""
import os
import runpy
import sys
import time

from rswm import compat, paths


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in {"train", "plan"}:
        raise SystemExit(__doc__)
    which, overrides = sys.argv[1], sys.argv[2:]
    compat.setup_upstream()
    # plan.py's final decode needs one large contiguous block after hours of CEM allocations; without this
    # the A6000 run OOMed at 35 GB of 48 GB through fragmentation (notes/experiments.md 2026-11-08).
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out, data = paths.output_dir(), paths.data_dir()

    def add_default(key: str, value: str) -> None:
        if not any(o.split("=", 1)[0].lstrip("+") == key for o in overrides):
            overrides.append(f"{key}={value}")

    if which == "train":
        add_default("ckpt_base_path", str(out / "upstream"))
    else:
        add_default("ckpt_base_path", str(data / "checkpoints" / "dino_wm"))
        # Hydra's CLI grammar rejects ${...} interpolations, so build the run dir here.
        def value_of(key: str, default: str) -> str:
            for o in overrides:
                k, _, v = o.partition("=")
                if k.lstrip("+") == key:
                    return v
            return default

        stamp = time.strftime("%Y%m%d_%H%M%S")
        model = value_of("model_name", "model").replace("/", "_")
        add_default("hydra.run.dir", str(out / "plan_outputs" / f"{stamp}_{model}_gH{value_of('goal_H', 'cfg')}"))

    if which == "plan" and os.environ.get("RSWM_SERIAL_VENV") == "1":
        # plan.py does `from env.venv import SubprocVectorEnv` at import time; swap in the in-process
        # implementation first (see rswm/serial_venv.py and notes/dino_wm_patches.md).
        import env.venv as venv
        from rswm.serial_venv import SerialVectorEnv

        venv.SubprocVectorEnv = SerialVectorEnv

    script = paths.UPSTREAM_ROOT / f"{which}.py"
    sys.argv = [str(script)] + overrides
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
