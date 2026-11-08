#!/usr/bin/env bash
# One-shot environment setup for a fresh machine (local 5090 or the A6000 server).
#   bash scripts/setup_env.sh            # creates/updates the 'rswm' env and installs rswm in editable mode
# Requires: git, curl, a C compiler (build-essential). No sudo needed.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# 1. make sure the dino_wm submodule is checked out at the pinned commit
git submodule update --init --recursive

# 2. find a conda-compatible solver; install micromamba into ~/.local/bin if none exists
if command -v micromamba >/dev/null 2>&1; then MM=micromamba
elif command -v mamba >/dev/null 2>&1; then MM=mamba
elif command -v conda >/dev/null 2>&1; then MM=conda
else
  echo "No conda/mamba found; installing micromamba to ~/.local/bin (no sudo required)"
  mkdir -p ~/.local/bin
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /tmp bin/micromamba
  mv /tmp/bin/micromamba ~/.local/bin/micromamba
  export PATH="$HOME/.local/bin:$PATH"
  MM=micromamba
fi
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"

# 3. create the env from environment.yaml if it does not exist yet
#    (python + ffmpeg from conda-forge; everything else comes from the locked requirements.txt)
if ! $MM env list 2>/dev/null | grep -qE "^\s*rswm\s"; then
  $MM env create -y -n rswm -f environment.yaml
fi
PYBIN="$($MM run -n rswm python -c 'import sys; print(sys.executable)')"

# 4. (re)apply the lock and install our package in editable mode; both are no-ops when up to date
"$PYBIN" -m pip install -q -r requirements.txt
"$PYBIN" -m pip install -q -e . --no-deps

# 5. sanity check
"$PYBIN" - <<'PY'
import torch, torchvision
print(f"torch {torch.__version__}  torchvision {torchvision.__version__}  cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}  sm_{p.major}{p.minor}  {p.total_memory/2**30:.1f} GiB")
    x = torch.randn(1024, 1024, device="cuda"); print("matmul ok:", (x @ x).sum().item() == (x @ x).sum().item())
PY
echo
echo "Done. Next: cp .env.example .env && edit paths; then bash scripts/download_data.sh"
echo "Activate with:  $MM activate rswm"
