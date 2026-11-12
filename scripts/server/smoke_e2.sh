#!/usr/bin/env bash
# PointMaze smoke test of E2 (encoder=e2_dino_ctrl) under T0 / T1 / T2-v2, plus the transfer test (encoder=e2_frozen)
# on the E2+T0 smoke run. Checks: training runs (loss, rel_residual, memory, s/it), the checkpoint holds the encoder,
# rollout eval + probe fit on E2 latents + collapse check work, the frozen encoder re-loads. Run detached on a GPU
# that has >= 15 GB free (the project's two training GPUs are shared):
#   CUDA_VISIBLE_DEVICES=5 setsid nohup bash scripts/server/smoke_e2.sh > outputs/server_logs/smoke_e2/smoke.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate; set -a; source .env; set +a
export SDL_VIDEODRIVER=dummy
LOGDIR=outputs/server_logs/smoke_e2; mkdir -p "$LOGDIR"
NOTE=$LOGDIR/collapse_notes.md; : > "$NOTE"
T0_PROBE=$RSWM_OUTPUT_DIR/probes/point_maze_e0/probe.pt

run_dir_of() { grep -oE "Saved model to \S+" "$1" | tail -1 | awk '{print $4}'; }
filter() { grep -E "objective:|components:|monitor|Training loss|Saved model|peak GPU|s/it|Error|error|Traceback" || true; }

train_one() {  # <label> <log> <hydra overrides...>
  local label=$1 log=$2; shift 2
  echo "===== $label $(date -u '+%F %T')"
  python -m rswm.train experiment=smoke_test "$@" 2>&1 | tee "$log" | filter
  tail -c 300 "$log" | tr '\r' '\n' | grep -oE "[0-9.]+s/it|[0-9.]+it/s" | tail -1 || true
}

eval_one() {  # <label> <run_dir> <probe_out_dir>
  local label=$1 run_dir=$2 probe_dir=$3
  python -c "from rswm import compat; compat.setup_upstream(); import torch; c=torch.load('$run_dir/checkpoints/model_latest.pth', weights_only=False, map_location='cpu'); print('ckpt keys:', sorted(c.keys()), '| encoder:', type(c.get('encoder')).__name__)"
  python -m rswm.eval.rollout run_dir=$run_dir epoch=latest split=valid min_index=0 n_traj=4 horizon=10 summary_horizons='[1,5,10]' qual_steps='[1,5,10]' 2>&1 | tail -6
  local ev=$run_dir/eval/valid_h10_n4_elatest
  python -m rswm.eval.probe fit --run_dir $run_dir --out $probe_dir --n_traj 60 --stride 4 --epochs 30 2>&1 | tail -2
  python -m rswm.eval.probe apply --probe $probe_dir/probe.pt $ev
  python -m rswm.eval.collapse_check $ev --ref $ev --asens_h 10 --label "smoke $label" --note "$NOTE"
}

# 1) E2 + T0, 2 epochs (watch rel_residual grow from 0); RUN_T0=<dir> in the environment skips the training
if [ -z "${RUN_T0:-}" ]; then
  train_one "E2+T0" "$LOGDIR/train_e2_t0.log" encoder=e2_dino_ctrl objective=t0_onestep training.epochs=2
  RUN_T0=$(run_dir_of "$LOGDIR/train_e2_t0.log")
fi
echo "run_dir=$RUN_T0"
eval_one "E2+T0" "$RUN_T0" "$RSWM_OUTPUT_DIR/probes/point_maze_e2_smoke_t0"

# 2) transfer test: frozen E2 encoder from (1) + fresh T0 predictor, 1 epoch
train_one "transfer(E2+T0)" "$LOGDIR/train_transfer.log" encoder=e2_frozen encoder.from_run=$RUN_T0 encoder_tag=e2frozen_smoke objective=t0_onestep training.epochs=1
RUN_TR=$(run_dir_of "$LOGDIR/train_transfer.log"); echo "run_dir=$RUN_TR"
python -m rswm.eval.rollout run_dir=$RUN_TR epoch=latest split=valid min_index=0 n_traj=4 horizon=10 summary_horizons='[1,5,10]' qual_steps='[1,5,10]' 2>&1 | tail -5
python -m rswm.eval.probe apply --probe $RSWM_OUTPUT_DIR/probes/point_maze_e2_smoke_t0/probe.pt $RUN_TR/eval/valid_h10_n4_elatest

# 3) E2 + T1, 1 epoch (memory / speed of the unroll with encoder activations)
train_one "E2+T1" "$LOGDIR/train_e2_t1.log" encoder=e2_dino_ctrl objective=t1_unroll training.epochs=1
RUN_T1=$(run_dir_of "$LOGDIR/train_e2_t1.log"); echo "run_dir=$RUN_T1"
eval_one "E2+T1" "$RUN_T1" "$RSWM_OUTPUT_DIR/probes/point_maze_e2_smoke_t1"

# 4) E2 + T2-v2, 3 epochs (warm-up: λ = 0 in epochs 1-2, ramp in epoch 3)
train_one "E2+T2-v2" "$LOGDIR/train_e2_t2v2.log" encoder=e2_dino_ctrl objective=t2v2_consistency training.epochs=3
RUN_V2=$(run_dir_of "$LOGDIR/train_e2_t2v2.log"); echo "run_dir=$RUN_V2"
eval_one "E2+T2-v2" "$RUN_V2" "$RSWM_OUTPUT_DIR/probes/point_maze_e2_smoke_t2v2"

echo "===== smoke done $(date -u '+%F %T')"
