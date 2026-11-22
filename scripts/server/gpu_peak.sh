#!/usr/bin/env bash
# Run a command while sampling the memory used on $CUDA_VISIBLE_DEVICES every 30 s; the peak (MiB) and the
# samples go to the given file. Usage: scripts/server/gpu_peak.sh <peak_file> <command ...>
# (The scheduler sets CUDA_VISIBLE_DEVICES to one physical index, which is also nvidia-smi's index.)
set -uo pipefail
PEAK="$1"; shift
GPU="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "$(dirname "$PEAK")"
: > "$PEAK.samples"
( while true; do nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' >> "$PEAK.samples"; sleep 30; done ) &
SAMPLER=$!
"$@"; RC=$?
kill "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null
PK=$(sort -n "$PEAK.samples" | tail -1)
echo "gpu=$GPU peak_mib=${PK:-NA} n_samples=$(wc -l < "$PEAK.samples") rc=$RC" | tee "$PEAK"
exit $RC
