#!/usr/bin/env bash
# Wrapper for scripts/server/sched.py (GPU job scheduler; see its docstring).
#   sched.sh start | stop | status | add <jobs.json>
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SD="$REPO_ROOT/outputs/server_logs/sched"; mkdir -p "$SD"
PY="$REPO_ROOT/.venv/bin/python"
case "${1:-}" in
  start)
    if [ -f "$SD/sched.pid" ] && kill -0 "$(cat "$SD/sched.pid")" 2>/dev/null; then echo "scheduler already running (pid $(cat "$SD/sched.pid"))"; exit 1; fi
    cd "$REPO_ROOT"
    setsid nohup "$PY" scripts/server/sched.py run >> "$SD/sched.out" 2>&1 < /dev/null &
    echo $! > "$SD/sched.pid"; echo "scheduler started pid=$! (log $SD/sched.log)" ;;
  stop)
    [ -f "$SD/sched.pid" ] && kill -TERM "$(cat "$SD/sched.pid")" 2>/dev/null && echo "stop signal sent" || echo "no scheduler pid"
    rm -f "$SD/sched.pid" ;;
  status) "$PY" "$REPO_ROOT/scripts/server/sched.py" status ;;
  add) "$PY" "$REPO_ROOT/scripts/server/sched.py" add "$2" ;;
  *) sed -n '2,3p' "$0"; exit 1 ;;
esac
