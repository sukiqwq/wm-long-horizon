#!/usr/bin/env bash
# Download the DINO-WM offline datasets (and optionally the authors' pretrained
# checkpoints) from OSF (https://osf.io/bmw48) into $RSWM_DATA_DIR.
#
# Usage:
#   scripts/download_data.sh                      # point_maze pusht_noise wall_single
#   scripts/download_data.sh checkpoints          # authors' checkpoints -> $RSWM_DATA_DIR/checkpoints/dino_wm
#   scripts/download_data.sh point_maze           # a single dataset
#
# Nothing here is ever committed to git (data/ is gitignored). Re-running is
# idempotent: finished archives/extractions are skipped.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${RSWM_DATA_DIR:-$REPO_ROOT/data}"
VIEW_ONLY="a56a296ce3b24cceaf408383a175ce28"   # public view-only token from the DINO-WM README

declare -A URLS=(
  [point_maze]="https://osf.io/download/vr5gy/"
  [pusht_noise]="https://osf.io/download/k2d8w/"
  [wall_single]="https://osf.io/download/49rnx/"
  [checkpoints]="https://osf.io/download/xvzs4/"
)
declare -A SIZES=( [point_maze]="0.7 GB" [pusht_noise]="2.8 GB" [wall_single]="1.7 GB" [checkpoints]="1.0 GB" )

TARGETS=("$@")
if [ ${#TARGETS[@]} -eq 0 ]; then TARGETS=(point_maze pusht_noise wall_single); fi

mkdir -p "$DATA_DIR/_downloads"
echo "Data dir: $DATA_DIR"

for name in "${TARGETS[@]}"; do
  url="${URLS[$name]:-}"
  if [ -z "$url" ]; then echo "Unknown target '$name' (choose from: ${!URLS[*]})"; exit 1; fi

  if [ "$name" = "checkpoints" ]; then dest="$DATA_DIR/checkpoints/dino_wm"; else dest="$DATA_DIR/$name"; fi
  if [ -f "$dest/.extracted" ]; then echo "[$name] already extracted at $dest, skipping"; continue; fi

  zip="$DATA_DIR/_downloads/$name.zip"
  if [ ! -f "$zip" ]; then
    echo "[$name] downloading (${SIZES[$name]}) ..."
    curl -L --fail --retry 5 --retry-delay 10 -o "$zip.part" "${url}?view_only=${VIEW_ONLY}"
    mv "$zip.part" "$zip"
  else
    echo "[$name] archive already present: $zip"
  fi

  echo "[$name] extracting to $dest ..."
  tmp="$DATA_DIR/_extract_tmp_$name"
  rm -rf "$tmp"; mkdir -p "$tmp"
  python3 -I - "$zip" "$tmp" <<'PY'
import sys, zipfile
src, dst = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(src) as zf:
    # skip macOS resource forks (__MACOSX/, .DS_Store) present in the authors' zips
    members = [m for m in zf.namelist() if '__MACOSX' not in m and not m.endswith('.DS_Store')]
    zf.extractall(dst, members=members)
PY
  # If the archive wraps everything in a single top-level folder, unwrap it — except for the
  # checkpoints, whose top-level `outputs/` is part of the layout dino_wm's plan.py expects
  # (<ckpt_base_path>/outputs/<model_name>/{hydra.yaml,checkpoints/}).
  shopt -s nullglob dotglob
  entries=("$tmp"/*)
  shopt -u nullglob dotglob
  rm -rf "$dest"; mkdir -p "$(dirname "$dest")"
  if [ "$name" != "checkpoints" ] && [ ${#entries[@]} -eq 1 ] && [ -d "${entries[0]}" ]; then
    mv "${entries[0]}" "$dest"; rmdir "$tmp"
  else
    mv "$tmp" "$dest"
  fi
  touch "$dest/.extracted"
  echo "[$name] done -> $dest"
  ls "$dest" | head
done

echo "All requested targets are in $DATA_DIR. The zip files are kept in $DATA_DIR/_downloads (delete to free space)."
