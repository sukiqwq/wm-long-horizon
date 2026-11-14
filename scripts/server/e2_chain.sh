#!/usr/bin/env bash
# Push-T E2 chain for the detached queues (plan of 2026-11-11 §4). One queue line = one call; every step is
# idempotent (train resumes from model_latest.pth via dino_wm, evals / probes are skipped when their outputs exist).
#
#   e2_chain.sh train_eval <encoder> <objective> <seed> [<encoder_tag>] [hydra overrides...]
#       train with experiment=pusht_budget, eval epoch 10 + epoch 3 (train-heldout h40 n50), probe (fit on the run's
#       own latents for E2 encoders, E0 probe otherwise), collapse check (T0 refs of the same epoch group), compact
#       result row -> notes/presentation_data.md, collapse lines -> notes/experiments.md
#   e2_chain.sh gated <gate> <preferred_obj> <fallback_obj> <encoder> <seed>
#       <gate> = t1 | t2v2: wait for the gate eval, run the collapse check, pick the objective, write the decision to
#       outputs/server_logs/decisions/<gate>.txt and notes/experiments.md, then train_eval
#   e2_chain.sh transfer <gate> <seed>
#       frozen encoder of the E2 run chosen by <gate> (outputs/server_logs/decisions/<gate>.txt) + fresh T0 predictor
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate; set -a; source .env; set +a
export SDL_VIDEODRIVER=dummy
OUT=$RSWM_OUTPUT_DIR
DEC=outputs/server_logs/decisions; mkdir -p "$DEC"
EXP=notes/experiments.md; PRES=notes/presentation_data.md
T0_E10=$(echo $OUT/pusht/e0_dino/t0_onestep/{0,1,2}_r1000e10/eval/train_h40_n50_elatest)
T0_E3=$(echo $OUT/pusht/e0_dino/t0_onestep/{0,1,2}_r1000e10/eval/train_h40_n50_e3)
EVAL_ARGS="split=train min_index=1000 n_traj=50 horizon=40"

log() { echo "[$(date -u '+%F %T')] $*" >&2; }  # stderr: callers capture stdout of probe_for
note_exp() { printf '%s\n' "$1" >> "$EXP"; }
short() { case "$1" in t0_onestep) echo T0;; t1_unroll) echo T1;; t2v2_consistency) echo "T2-v2";; t3_perturb) echo T3;; t2_consistency) echo T2;; *) echo "$1";; esac; }
enc_short() { case "$1" in e0_dino) echo E0;; e2_dino_ctrl) echo E2;; e2frozen_*) echo "transfer(${1#e2frozen_})";; *) echo "$1";; esac; }

probe_for() {  # <run_dir> <encoder_tag> <objective> <seed> -> path of the probe to apply (fitted if needed)
  local run_dir=$1 tag=$2 obj=$3 seed=$4 probe
  case "$tag" in
    e0_dino) probe=$OUT/probes/pusht_e0/probe.pt ;;
    e2_dino_ctrl) probe=$OUT/probes/pusht_e2_${obj}_s${seed}/probe.pt
      if [ ! -f "$probe" ]; then
        log "fit probe on the E2 latents of $run_dir"
        # fit on trajectories the E2 encoder never trained on (index >= 1000; the eval set 2929..2978 excluded): a probe
        # fitted on the training rollouts exploits trajectory-specific parts of Δ and does not transfer (floor 18.6 px vs
        # 5.1 px on E2+T0 s0, experiments.md 2026-11-14)
        python -m rswm.eval.probe fit --run_dir "$run_dir" --out "$(dirname "$probe")" --n_traj 400 --first_index 1000 --stride 4 --exclude 2929:2979 >&2
      fi ;;
    e2frozen_*) probe=$(cat "$DEC/probe_${tag#e2frozen_}.txt") ;;  # written by `transfer`: the source E2 run's probe
    *) echo "unknown encoder tag $tag" >&2; return 1 ;;
  esac
  echo "$probe"
}

train_eval() {  # <encoder> <objective> <seed> [<encoder_tag>] [overrides...]
  local enc=$1 obj=$2 seed=$3; shift 3
  local tag=${1:-}; [ -n "$tag" ] && shift || tag=$enc
  local run_dir=$OUT/pusht/$tag/$obj/${seed}_r1000e10 label
  label="$(enc_short "$tag")+$(short "$obj") s$seed"
  if [ ! -f "$run_dir/checkpoints/model_10.pth" ]; then
    log "train $label -> $run_dir"
    python -m rswm.train env=pusht objective=$obj encoder=$enc experiment=pusht_budget training.seed=$seed encoder_tag=$tag "$@"
  else
    log "train $label: model_10.pth exists, skip"
  fi
  local probe; probe=$(probe_for "$run_dir" "$tag" "$obj" "$seed")
  for ep in latest 3; do
    local ev=$run_dir/eval/train_h40_n50_e$ep
    [ -f "$ev/metrics.json" ] || python -m rswm.eval.rollout run_dir=$run_dir epoch=$ep $EVAL_ARGS
    grep -q '"state_pos"' "$ev/metrics.json" || python -m rswm.eval.probe apply --probe "$probe" "$ev"
    if [ ! -f "$ev/collapse_check.json" ]; then
      local refs; [ "$ep" = latest ] && refs=$T0_E10 || refs=$T0_E3
      python -m rswm.eval.collapse_check "$ev" --ref $refs --asens_h 20 --label "$label e$ep" --note "$EXP"
    fi
  done
  # compact rows -> presentation_data.md (idempotent: the row's comment names the eval dir)
  grep -q "$run_dir/eval/train_h40_n50_elatest" "$PRES" || python -m rswm.eval.report "$label" "$run_dir/eval/train_h40_n50_elatest" --t0 $T0_E10 --status "(epoch 10)" --note "$PRES"
  grep -q "$run_dir/eval/train_h40_n50_e3" "$PRES" || python -m rswm.eval.report "$label" "$run_dir/eval/train_h40_n50_e3" --t0 $T0_E3 --status "(epoch 3)" --note "$PRES"
  echo "$run_dir" > "$DEC/last_run_${tag}_${obj}_s${seed}.txt"
}

gate_decide() {  # <gate> <preferred_obj> <fallback_obj> -> prints the chosen objective (cached in decisions/<gate>.txt)
  local gate=$1 pref=$2 fb=$3 ev refs label
  if [ -f "$DEC/$gate.txt" ]; then cat "$DEC/$gate.txt"; return; fi
  case "$gate" in
    t1)   ev=$OUT/pusht/e0_dino/t1_unroll/0_r1000e10/eval/train_h40_n50_elatest; refs=$T0_E10; label="T1 s0 e10 (gate)";;
    t2v2) ev=$OUT/pusht/e0_dino/t2v2_consistency/0_r1000e10/eval/train_h40_n50_e3; refs=$T0_E3; label="E0+T2-v2 s0 e3 (gate)";;
    *) echo "unknown gate $gate" >&2; return 1;;
  esac
  while ! { [ -f "$ev/metrics.json" ] && grep -q '"state_pos"' "$ev/metrics.json"; }; do
    log "gate $gate: waiting for $ev (rollout + probe)" >&2; sleep 600
  done
  [ -f "$ev/collapse_check.json" ] || python -m rswm.eval.collapse_check "$ev" --ref $refs --asens_h 20 --label "$label" --note "$EXP" >&2
  local collapsed; collapsed=$(python -c "import json; print(int(json.load(open('$ev/collapse_check.json'))['suspected_collapse']))")
  local chosen; [ "$collapsed" = 0 ] && chosen=$pref || chosen=$fb
  echo "$chosen" > "$DEC/$gate.txt"
  note_exp "- gate $gate ($(date -u '+%F %T UTC')): $label suspected_collapse=$collapsed -> E2 run uses objective **$(short "$chosen")** (preferred $(short "$pref"), fallback $(short "$fb")); transfer test will use the same E2 run"
  echo "$chosen"
}

case "${1:-}" in
  train_eval) shift; train_eval "$@" ;;
  gated)
    gate=$2 pref=$3 fb=$4 enc=$5 seed=$6
    obj=$(gate_decide "$gate" "$pref" "$fb"); log "gate $gate -> $obj"
    train_eval "$enc" "$obj" "$seed" ;;
  transfer)
    gate=$2 seed=$3
    obj=$(cat "$DEC/$gate.txt")
    src=$OUT/pusht/e2_dino_ctrl/$obj/0_r1000e10
    [ -f "$src/checkpoints/model_10.pth" ] || { echo "source E2 run $src not finished" >&2; exit 1; }
    tagshort=$(short "$obj" | tr -d '-' | tr 'A-Z' 'a-z')   # t1 / t2v2 / t3
    echo "$OUT/probes/pusht_e2_${obj}_s0/probe.pt" > "$DEC/probe_${tagshort}.txt"
    note_exp "- transfer test ($(date -u '+%F %T UTC')): frozen encoder of $src (chosen by gate $gate) + fresh T0 predictor, seed $seed -> encoder_tag e2frozen_$tagshort"
    train_eval e2_frozen t0_onestep "$seed" "e2frozen_$tagshort" encoder.from_run=$src ;;
  *) sed -n '2,15p' "$0"; exit 1 ;;
esac
