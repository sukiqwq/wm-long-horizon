#!/usr/bin/env bash
# One-shot environment setup for a fresh machine (local 5090 or the A6000 server).
#   bash scripts/setup_env.sh            # creates/updates the 'rswm' env and installs rswm in editable mode
# Requires: git, curl, a C compiler (build-essential). No sudo needed.
# Backend: micromamba/mamba/conda env "rswm" (environment.yaml) when one is available; otherwise, if `uv`
# is installed, a `.venv` in the repo built from a uv-managed CPython 3.10 (the A6000 server has no conda
# and its system python lacks Python.h). RSWM_ENV_BACKEND=uv|conda forces one. Both apply requirements.txt.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# 1. make sure the dino_wm submodule is checked out at the pinned commit
git submodule update --init --recursive

# 2. pick a backend: conda-compatible solver, else uv, else install micromamba into ~/.local/bin
BACKEND="${RSWM_ENV_BACKEND:-}"
if [ -z "$BACKEND" ]; then
  if command -v micromamba >/dev/null 2>&1 || command -v mamba >/dev/null 2>&1 || command -v conda >/dev/null 2>&1; then BACKEND=conda
  elif command -v uv >/dev/null 2>&1; then BACKEND=uv
  else BACKEND=conda; fi
fi

if [ "$BACKEND" = "uv" ]; then
  echo "No conda/mamba found; using uv + managed CPython 3.10 -> $REPO_ROOT/.venv"
  [ -x .venv/bin/python ] || uv venv --python 3.10 --python-preference only-managed .venv
  PYBIN="$REPO_ROOT/.venv/bin/python"
  uv pip install --python "$PYBIN" -r requirements.txt
  uv pip install --python "$PYBIN" -e . --no-deps
  ACTIVATE="source .venv/bin/activate"
else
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
ACTIVATE="$MM activate rswm"
fi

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
echo "Activate with:  $ACTIVATE"
