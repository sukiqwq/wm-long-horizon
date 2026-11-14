#!/usr/bin/env bash
# Session-independent job queue, one runner per GPU (the A6000 node has no SLURM).
#
#   scripts/server/queue.sh start <gpu> <queue-file>   launch a detached runner for <queue-file> on GPU <gpu>
#   scripts/server/queue.sh status                     runners + per-job state of every queue in outputs/server_logs/queues/
#   scripts/server/queue.sh retry <queue-file>         forget failed jobs so the next runner re-runs them
#   scripts/server/queue.sh stop <gpu>                 stop the runner (the running job is killed too)
#
# Queue file: one job per line (a bash command run from the repo root with .venv activated, .env exported and
# CUDA_VISIBLE_DEVICES=<gpu>); blank lines and # comments are ignored. The runner re-reads the file after every
# job, so lines can be appended while it runs. A job is done when it exited 0 (marker in <queue-file>.state/);
# a failed job is skipped on later passes until `retry`. The runner exits when nothing is pending.
# Runner survives the SSH/Claude session: setsid + nohup, stdin from /dev/null.
# Project rule: at most TWO GPUs at a time (one runner on each); GPU 2 is faulty, never use it.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QDIR="$REPO_ROOT/outputs/server_logs/queues"
mkdir -p "$QDIR"

job_id() { printf '%s' "$1" | sha1sum | cut -c1-10; }

runner() {   # _run <gpu> <queue-file>
  local gpu="$1" qf="$2" st="$2.state" line id log
  mkdir -p "$st"
  cd "$REPO_ROOT"
  source .venv/bin/activate
  set -a; [ -f .env ] && source .env; set +a
  export CUDA_VISIBLE_DEVICES="$gpu" SDL_VIDEODRIVER=dummy
  echo "[$(date '+%F %T')] runner start gpu=$gpu queue=$qf pid=$$"
  while true; do
    local picked=""
    while IFS= read -r line || [ -n "$line" ]; do
      [[ -z "${line// }" || "$line" == \#* ]] && continue
      id=$(job_id "$line")
      [ -e "$st/$id.ok" ] || [ -e "$st/$id.fail" ] && continue
      picked="$line"; break
    done < "$qf"
    [ -z "$picked" ] && { echo "[$(date '+%F %T')] queue empty, runner exit"; break; }
    id=$(job_id "$picked"); log="$st/$id.log"
    printf '%s\n' "$picked" > "$st/$id.cmd"; echo "$$" > "$st/$id.running"
    echo "[$(date '+%F %T')] START $id: $picked"
    if bash -c "$picked" > "$log" 2>&1; then
      touch "$st/$id.ok"; echo "[$(date '+%F %T')] OK    $id"
    else
      echo "$?" > "$st/$id.fail"; echo "[$(date '+%F %T')] FAIL  $id (exit $(cat "$st/$id.fail")) -> $log"
    fi
    rm -f "$st/$id.running"
  done
}

case "${1:-}" in
  _run) runner "$2" "$3" ;;
  start)
    gpu="$2"; qf="$(readlink -f "$3")"
    [ "$gpu" = "2" ] && { echo "GPU 2 has faulty VRAM; refusing"; exit 1; }
    pidf="$QDIR/runner_gpu$gpu.pid"
    if [ -f "$pidf" ] && kill -0 "$(cat "$pidf")" 2>/dev/null; then echo "runner for GPU $gpu already active (pid $(cat "$pidf"))"; exit 1; fi
    n=$( { ls "$QDIR"/runner_gpu*.pid 2>/dev/null || true; } | while read -r f; do kill -0 "$(cat "$f")" 2>/dev/null && echo x || true; done | wc -l)
    [ "$n" -ge 2 ] && { echo "two runners already active; project rule is at most two GPUs"; exit 1; }
    setsid nohup bash "$0" _run "$gpu" "$qf" >> "$QDIR/runner_gpu$gpu.log" 2>&1 < /dev/null &
    echo $! > "$pidf"; echo "runner gpu=$gpu pid=$! queue=$qf log=$QDIR/runner_gpu$gpu.log" ;;
  stop)
    pidf="$QDIR/runner_gpu$2.pid"; [ -f "$pidf" ] || { echo "no runner for GPU $2"; exit 1; }
    pkill -TERM -s "$(cat "$pidf")" 2>/dev/null || kill "$(cat "$pidf")" 2>/dev/null || true; rm -f "$pidf"; echo "stopped" ;;
  retry) rm -f "$(readlink -f "$2").state"/*.fail; echo "failed markers cleared" ;;
  status)
    echo "== runners =="
    for f in "$QDIR"/runner_gpu*.pid; do [ -f "$f" ] || continue; g=${f##*runner_gpu}; g=${g%.pid}
      kill -0 "$(cat "$f")" 2>/dev/null && s=active || s=exited; echo "GPU $g: $s (pid $(cat "$f"))"; done
    echo "== queues =="
    for qf in "$QDIR"/*.queue; do [ -f "$qf" ] || continue; echo "-- $(basename "$qf")"
      while IFS= read -r line || [ -n "$line" ]; do
        [[ -z "${line// }" || "$line" == \#* ]] && continue; id=$(job_id "$line"); st="$qf.state"
        if [ -e "$st/$id.ok" ]; then s="ok     "; elif [ -e "$st/$id.fail" ]; then s="FAIL   "; elif [ -e "$st/$id.running" ]; then s="RUNNING"; else s="pending"; fi
        echo "  [$s] $id  ${line:0:110}"; done < "$qf"; done
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | sed 's/^/  gpu /' ;;
  *) sed -n '2,15p' "$0"; exit 1 ;;
esac
