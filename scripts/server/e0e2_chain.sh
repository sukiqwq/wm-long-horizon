#!/usr/bin/env bash
# Main experiment E0-T0 vs E2-T0 (2026-11-17): evaluation chain for ONE run — for every step checkpoint: sliding-start valid
# rollout, probe (E2: fitted on the run's own encoder at that checkpoint, train split, scenes spread over the whole split; E0: one
# probe on the frozen encoder, same recipe), baseline-relative metrics. Idempotent; run from the repo root with .venv + .env
# (queue.sh does both). Never touches existing eval dirs of other runs.
#
#   scripts/server/e0e2_chain.sh eval <run_dir> <enc: e0|e2> [stride=10] [horizon=20] [ckpt ...]   # default ckpts: every model_step*.pth
#   scripts/server/e0e2_chain.sh wait_eval <run_dir> <enc> <step>      # block until checkpoints/model_step<step>.pth exists, then eval it
set -euo pipefail
cmd="$1"; run_dir="$2"; enc="$3"; shift 3
STRIDE=${STRIDE:-10}; HORIZON=${HORIZON:-20}
PROBE_ARGS="--n_traj 400 --stride 47 --first_index 0 --max_frames_per_traj 60"   # 400 trajectories = every 47th -> all 185 scenes
log() { echo "[$(date -u '+%F %T')] $*" >&2; }

probe_for() {  # <run_dir> <enc> <ckpt> -> probe path (fitted if needed)
  local rd="$1" e="$2" ck="$3" pdir
  if [ "$e" = "e0" ]; then pdir="$RSWM_OUTPUT_DIR/probes/pusht_e0_full"; else pdir="$RSWM_OUTPUT_DIR/probes/$(basename "$(dirname "$(dirname "$rd")")")_$(basename "$rd")_$ck"; fi
  if [ ! -f "$pdir/probe.pt" ]; then
    log "fitting probe -> $pdir (encoder of $rd ckpt $ck)"
    python -m rswm.eval.probe fit --run_dir "$rd" --epoch "$ck" --out "$pdir" $PROBE_ARGS >&2
  fi
  echo "$pdir/probe.pt"
}

eval_ckpt() {  # <run_dir> <enc> <ckpt>
  local rd="$1" e="$2" ck="$3" ev="$1/eval/valid_slide${STRIDE}_h${HORIZON}_$3"
  [ -f "$ev/metrics.json" ] || python -m rswm.eval.rollout_sliding --run_dir "$rd" --ckpt "$ck" --split valid --stride "$STRIDE" --horizon "$HORIZON" --out_dir "$ev"
  local probe; probe=$(probe_for "$rd" "$e" "$ck")
  grep -q '"state_pos"' "$ev/metrics.json" || python -m rswm.eval.probe apply --probe "$probe" "$ev"
  python -m rswm.eval.baseline_relative "$ev"
  log "eval done: $ev"
}

case "$cmd" in
  eval)
    if [ $# -eq 0 ]; then set -- $(ls "$run_dir"/checkpoints/model_step*.pth 2>/dev/null | sed -E 's/.*model_(step[0-9]+)\.pth/\1/' | sort -t p -k2 -n); fi
    [ $# -gt 0 ] || { log "no checkpoints in $run_dir"; exit 1; }
    for ck in "$@"; do eval_ckpt "$run_dir" "$enc" "$ck"; done ;;
  wait_eval)
    step="$1"; f="$run_dir/checkpoints/model_step$step.pth"
    while [ ! -f "$f" ]; do sleep 120; done
    sleep 30  # let torch.save finish
    eval_ckpt "$run_dir" "$enc" "step$step" ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
