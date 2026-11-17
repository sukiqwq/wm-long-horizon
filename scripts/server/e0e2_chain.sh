#!/usr/bin/env bash
# Main experiment E0-T0 vs E2-T0 (2026-11-17): evaluation chain for ONE run — for every step checkpoint: sliding-start valid
# rollout, probe (E2: fitted on the run's own encoder at that checkpoint, train split, scenes spread over the whole split; E0: one
# probe on the frozen encoder, same recipe), baseline-relative metrics. Idempotent; run from the repo root with .venv + .env
# (queue.sh does both). Never touches existing eval dirs of other runs.
#
#   scripts/server/e0e2_chain.sh eval <run_dir> <enc: e0|e2> [stride=10] [horizon=20] [ckpt ...]   # default ckpts: every model_step*.pth
#   scripts/server/e0e2_chain.sh wait_eval <run_dir> <enc> <step>      # block until checkpoints/model_step<step>.pth exists, then eval it
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cmd="$1"; run_dir="$2"; enc="$3"; shift 3
STRIDE=${STRIDE:-10}; HORIZON=${HORIZON:-20}
SETTING="$REPO_ROOT/configs/eval_sets/probe_setting.json"   # n* fitting set (rswm.eval.probe_curve --write_setting), shared by E0 and E2
log() { echo "[$(date -u '+%F %T')] $*" >&2; }

n_star() { python -c "import json,sys; print(json.load(open('$SETTING'))['n_star'])"; }

probe_for() {  # <run_dir> <enc> <ckpt> -> probe path (fitted with the n* setting if needed)
  local rd="$1" e="$2" ck="$3" pdir ns; ns=$(n_star)
  if [ "$e" = "e0" ]; then pdir="$RSWM_OUTPUT_DIR/probes/pusht_e0_n$ns"; else pdir="$RSWM_OUTPUT_DIR/probes/$(basename "$(dirname "$(dirname "$rd")")")_$(basename "$rd")_${ck}_n$ns"; fi
  if [ ! -f "$pdir/probe.pt" ]; then
    log "fitting probe -> $pdir (encoder of $rd ckpt $ck, n* = $ns, setting $SETTING)"
    python -m rswm.eval.probe fit --run_dir "$rd" --epoch "$ck" --out "$pdir" --traj_file "$SETTING" --max_frames_per_traj 1000000 >&2
  fi
  echo "$pdir/probe.pt"
}

eval_ckpt() {  # <run_dir> <enc> <ckpt>
  local rd="$1" e="$2" ck="$3" ev="$1/eval/valid_slide${STRIDE}_h${HORIZON}_$3"
  [ -f "$ev/metrics.json" ] || python -m rswm.eval.rollout_sliding --run_dir "$rd" --ckpt "$ck" --split valid --stride "$STRIDE" --horizon "$HORIZON" --out_dir "$ev"
  local probe; probe=$(probe_for "$rd" "$e" "$ck")
  # (re-)apply when the eval was never probed or was probed with a different (older n*) probe
  grep -q "\"probe\": \"$probe\"" "$ev/metrics.json" || python -m rswm.eval.probe apply --probe "$probe" "$ev"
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
