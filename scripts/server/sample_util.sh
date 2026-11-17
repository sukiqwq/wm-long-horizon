#!/usr/bin/env bash
# Sample GPU utilisation / GPU memory / host memory every N seconds while a command runs:
#   scripts/server/sample_util.sh <gpu> <out.csv> <interval_s> -- <command...>
set -uo pipefail
gpu="$1"; out="$2"; iv="$3"; shift 4
echo "time,gpu_util_pct,gpu_mem_mib,host_used_gib,host_avail_gib" > "$out"
( while true; do
    g=$(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')
    h=$(free -g | awk '/^Mem:/{print $3","$7}')
    echo "$(date -u +%H:%M:%S),$g,$h" >> "$out"; sleep "$iv"; done ) &
sp=$!
"$@"; rc=$?
kill $sp 2>/dev/null
exit $rc
