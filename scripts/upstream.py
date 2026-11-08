#!/usr/bin/env python
"""Run dino_wm's *unmodified* entry points inside our environment (Phase 0 reproduction and
for planning with the authors' checkpoints):

    python scripts/upstream.py train env=point_maze env.dataset.n_rollout=100 training.epochs=2
    python scripts/upstream.py plan --config-name plan_pusht.yaml model_name=pusht

Defaults injected unless you override them on the command line:
  train: ckpt_base_path=$RSWM_OUTPUT_DIR/upstream   -> runs in $RSWM_OUTPUT_DIR/upstream/outputs/<date>/<time>
  plan : ckpt_base_path=$RSWM_DATA_DIR/checkpoints/dino_wm  (where scripts/download_data.sh checkpoints puts
         the authors' models: <ckpt_base_path>/outputs/<model_name>/{hydra.yaml,checkpoints/})
         hydra.run.dir=$RSWM_OUTPUT_DIR/plan_outputs/<timestamp>_<model_name>_gH<goal_H>
"""
import runpy
import sys

from rswm import compat, paths


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in {"train", "plan"}:
        raise SystemExit(__doc__)
    which, overrides = sys.argv[1], sys.argv[2:]
    compat.setup_upstream()
    out, data = paths.output_dir(), paths.data_dir()

    def add_default(key: str, value: str) -> None:
        if not any(o.split("=", 1)[0].lstrip("+") == key for o in overrides):
            overrides.append(f"{key}={value}")

    if which == "train":
        add_default("ckpt_base_path", str(out / "upstream"))
    else:
        add_default("ckpt_base_path", str(data / "checkpoints" / "dino_wm"))
        add_default(
            "hydra.run.dir",
            str(out / "plan_outputs") + "/${now:%Y%m%d%H%M%S}_${replace_slash:${model_name}}_gH${goal_H}",
        )

    script = paths.UPSTREAM_ROOT / f"{which}.py"
    sys.argv = [str(script)] + overrides
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
