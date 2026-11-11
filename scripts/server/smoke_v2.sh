#!/usr/bin/env bash
# PointMaze smoke test of T2-v2 and T4: 3 epochs (warm-up: λ=0 in epochs 1-2, ramp in epoch 3), per-epoch monitor,
# rollout eval + probe + suspected-collapse check on the epoch-3 checkpoint. Run detached:
#   CUDA_VISIBLE_DEVICES=4 setsid nohup bash scripts/server/smoke_v2.sh > outputs/server_logs/smoke_v2/smoke.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate; set -a; source .env; set +a
export SDL_VIDEODRIVER=dummy
LOGDIR=outputs/server_logs/smoke_v2; mkdir -p "$LOGDIR"
NOTE=$LOGDIR/collapse_notes.md; : > "$NOTE"
for obj in t2v2_consistency t4_noise_consistency; do
  echo "===== $obj $(date)"
  python -m rswm.train experiment=smoke_test objective=$obj training.epochs=3 2>&1 | tee "$LOGDIR/train_$obj.log" | grep -E "objective:|components:|monitor|Training loss|Saved model|Error|error" || true
  run_dir=$(grep -oE "Saved model to \S+" "$LOGDIR/train_$obj.log" | tail -1 | awk '{print $4}')
  echo "run_dir=$run_dir"
  python -m rswm.eval.rollout run_dir=$run_dir epoch=3 split=valid min_index=0 n_traj=4 horizon=10 summary_horizons='[1,5,10]' qual_steps='[1,5,10]' 2>&1 | tail -6
  ev=$run_dir/eval/valid_h10_n4_e3
  python -m rswm.eval.probe apply --probe $RSWM_OUTPUT_DIR/probes/point_maze_e0/probe.pt $ev
  python -m rswm.eval.collapse_check $ev --ref $ev --asens_h 10 --label "smoke $obj e3" --note "$NOTE"
done
echo "===== smoke done $(date)"
