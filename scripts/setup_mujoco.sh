#!/usr/bin/env bash
# Optional: mujoco-py (MuJoCo 2.1) for PointMaze *planning* (training and Push-T/Wall never need it).
# No sudo required: GL/EGL headers+libs come from conda-forge, rendering goes through EGL (surfaceless).
# Tested on WSL2 + RTX 5090 (2026-11-08, conda env) and on the A6000 server (uv .venv, 2026-11-08).
#
# Two layouts are supported:
#   conda backend : env "rswm" holds python AND the GL dev packages (PREFIX = CONDA_PREFIX).
#   uv backend    : python is ./.venv; the GL dev packages go into a tiny micromamba env "rswm-gl"
#                   (created here if missing; micromamba is installed to ~/.local/bin if absent).
# On a server with /usr/lib/nvidia present the MUJOCO_PY_NVIDIA_LIB_DIR override is unnecessary but harmless.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"
export PATH="$HOME/.local/bin:$PATH"
MJ="$HOME/.mujoco/mujoco210"

if [ -x "$REPO_ROOT/.venv/bin/python" ] && [ -z "${CONDA_PREFIX:-}" ]; then
  PY="$REPO_ROOT/.venv/bin/python"
  GL_PREFIX="$MAMBA_ROOT_PREFIX/envs/rswm-gl"
else
  GL_PREFIX="${CONDA_PREFIX:-$MAMBA_ROOT_PREFIX/envs/rswm}"
  PY="$GL_PREFIX/bin/python"
fi

# 0. a conda-compatible solver for the GL packages (micromamba is a single static binary)
if ! command -v micromamba >/dev/null 2>&1 && ! command -v mamba >/dev/null 2>&1 && ! command -v conda >/dev/null 2>&1; then
  echo "installing micromamba to ~/.local/bin"
  mkdir -p ~/.local/bin; tmp=$(mktemp -d)
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$tmp" bin/micromamba
  mv "$tmp/bin/micromamba" ~/.local/bin/micromamba; rm -rf "$tmp"
fi
MM="$(command -v micromamba || command -v mamba || command -v conda)"

# 1. MuJoCo 2.1 binaries
if [ ! -d "$MJ" ]; then
  mkdir -p "$HOME/.mujoco"; tmp=$(mktemp -d)
  curl -L --fail --retry 5 -o "$tmp/mujoco210.tar.gz" https://github.com/deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz
  tar -xzf "$tmp/mujoco210.tar.gz" -C "$HOME/.mujoco" && rm -rf "$tmp"
fi

# 2. build deps (GL headers/libs, EGL, patchelf) — no apt needed
"$MM" install -y -p "$GL_PREFIX" -c conda-forge glew mesalib patchelf libgl-devel libegl-devel

# 3. python deps (mujoco-py needs Cython<3)
"$PY" -m pip install -q "cython<3" cffi fasteners glfw imageio "mujoco-py==2.1.2.14" 2>/dev/null \
  || uv pip install --python "$PY" "cython<3" cffi fasteners glfw imageio "mujoco-py==2.1.2.14"

# 4. patch mujoco-py's builder: EGL builder selectable without /usr/lib/nvidia; rpath via -Wl,-rpath (see below)
B="$("$PY" -c 'import mujoco_py, os; print(os.path.join(os.path.dirname(mujoco_py.__file__), "builder.py"))' 2>/dev/null || true)"
[ -n "$B" ] || B="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/mujoco_py/builder.py"
[ -f "$B.orig" ] || cp "$B" "$B.orig"
"$PY" - "$B" <<'PYP'
import pathlib, sys
B = pathlib.Path(sys.argv[1]); s = B.read_text()
old1 = "if os.getenv('MUJOCO_PY_FORCE_CPU') is None and get_nvidia_lib_dir() is not None:"
new1 = "if os.getenv('MUJOCO_PY_FORCE_CPU') is None and (get_nvidia_lib_dir() is not None or os.getenv('MUJOCO_PY_FORCE_GPU') is not None):"
old2 = "def get_nvidia_lib_dir():\n"
new2 = old2 + "    if os.getenv('MUJOCO_PY_NVIDIA_LIB_DIR'):\n        return os.getenv('MUJOCO_PY_NVIDIA_LIB_DIR')\n"
# distutils emits a bare "-R<dir>" for runtime_library_dirs unless sysconfig's CC contains "gcc";
# uv-managed CPython reports CC="cc -pthread" and gcc rejects "-R". Use an explicit rpath instead.
old3 = "self.extension.runtime_library_dirs = [join(mujoco_path, 'bin')]"
new3 = "self.extension.extra_link_args.append('-Wl,-rpath,' + join(mujoco_path, 'bin'))"
if "MUJOCO_PY_FORCE_GPU" not in s: s = s.replace(old1, new1)
if "MUJOCO_PY_NVIDIA_LIB_DIR" not in s: s = s.replace(old2, new2, 1)
if old3 in s: s = s.replace(old3, new3)
B.write_text(s); print("builder.py patched (backup: builder.py.orig)")
PYP

# 5. compile + render test with the runtime env vars from scripts/mujoco_env.sh
source "$REPO_ROOT/scripts/mujoco_env.sh"
"$PY" - <<'PYT'
import numpy as np, mujoco_py
from mujoco_py import load_model_from_xml, MjSim
xml = """<mujoco><worldbody><light pos="0 0 3"/><geom type="plane" size="1 1 .1"/><body pos="0 0 .3"><joint type="free"/><geom type="sphere" size=".1" rgba="1 0 0 1"/></body></worldbody></mujoco>"""
sim = MjSim(load_model_from_xml(xml)); sim.step(); img = sim.render(224, 224)
assert (img > 0).sum() > 1000, "rendered a black image"
print("mujoco-py OK:", mujoco_py.__file__, "render", img.shape)
PYT
echo "Done. Before PointMaze planning run:  source scripts/mujoco_env.sh"
