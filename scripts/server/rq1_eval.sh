#!/usr/bin/env bash
# RQ1 (steps 3–4, 2026-11-17): evaluate ONE run on ONE eval set — rollout (skipped if metrics.json exists), probe apply
# (skipped if state_pos is already there), baseline-relative metrics (always recomputed, idempotent).
# Run from the repo root with .venv activated and .env exported (scripts/server/queue.sh does both).
#
#   scripts/server/rq1_eval.sh <run_dir> <probe.pt> <eval_name> <horizon> <summary_horizons> [rollout overrides...]
#   e.g. scripts/server/rq1_eval.sh outputs/pusht/e0_dino/t0_onestep/0_r1000e10 outputs/probes/pusht_e0/probe.pt \
#          scenes_h20_n216_elatest 20 [1,5,10,20] traj_file=configs/eval_sets/pusht_scenes_h20.json
# Output: <run_dir>/eval/<eval_name>/ (never touches the frozen *_n50_* directories).
set -euo pipefail
run_dir="$1"; probe="$2"; name="$3"; H="$4"; hs="$5"; shift 5
ev="$run_dir/eval/$name"
if [ ! -f "$ev/metrics.json" ]; then
  python -m rswm.eval.rollout run_dir="$run_dir" out_dir="$ev" horizon="$H" "summary_horizons=$hs" "qual_steps=$hs" "$@"
fi
grep -q '"state_pos"' "$ev/metrics.json" || python -m rswm.eval.probe apply --probe "$probe" "$ev"
python -m rswm.eval.baseline_relative "$ev"
