#!/usr/bin/env bash
# Optional: mujoco-py (MuJoCo 2.1) for PointMaze *planning* (training and Push-T/Wall never need it).
# No sudo required: system libs come from conda-forge, rendering goes through EGL (surfaceless).
# Tested on WSL2 + RTX 5090 (2026-11-08). On a server with /usr/lib/nvidia present the
# MUJOCO_PY_NVIDIA_LIB_DIR override is unnecessary but harmless.
set -euo pipefail
PREFIX="${CONDA_PREFIX:-$HOME/micromamba/envs/rswm}"
PY="$PREFIX/bin/python"
MM="$(command -v micromamba || command -v mamba || command -v conda)"
MJ="$HOME/.mujoco/mujoco210"

# 1. MuJoCo 2.1 binaries
if [ ! -d "$MJ" ]; then
  mkdir -p "$HOME/.mujoco"
  curl -L --fail --retry 5 -o /tmp/mujoco210.tar.gz https://github.com/deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz
  tar -xzf /tmp/mujoco210.tar.gz -C "$HOME/.mujoco" && rm /tmp/mujoco210.tar.gz
fi

# 2. build deps (GL headers/libs, EGL, patchelf) into the env — no apt needed
"$MM" install -y -p "$PREFIX" -c conda-forge glew mesalib patchelf libgl-devel libegl-devel

# 3. python deps (mujoco-py needs Cython<3)
"$PY" -m pip install -q "cython<3" cffi fasteners glfw imageio "mujoco-py==2.1.2.14"

# 4. patch mujoco-py's builder so the EGL (GPU) builder can be selected without /usr/lib/nvidia
B="$PREFIX/lib/python3.10/site-packages/mujoco_py/builder.py"
[ -f "$B.orig" ] || cp "$B" "$B.orig"
"$PY" - "$B" <<'PYP'
import pathlib, sys
B = pathlib.Path(sys.argv[1]); s = B.read_text()
old1 = "if os.getenv('MUJOCO_PY_FORCE_CPU') is None and get_nvidia_lib_dir() is not None:"
new1 = "if os.getenv('MUJOCO_PY_FORCE_CPU') is None and (get_nvidia_lib_dir() is not None or os.getenv('MUJOCO_PY_FORCE_GPU') is not None):"
old2 = "def get_nvidia_lib_dir():\n"
new2 = old2 + "    if os.getenv('MUJOCO_PY_NVIDIA_LIB_DIR'):\n        return os.getenv('MUJOCO_PY_NVIDIA_LIB_DIR')\n"
if "MUJOCO_PY_FORCE_GPU" not in s: s = s.replace(old1, new1)
if "MUJOCO_PY_NVIDIA_LIB_DIR" not in s: s = s.replace(old2, new2, 1)
B.write_text(s); print("builder.py patched (backup: builder.py.orig)")
PYP

# 5. compile + render test with the runtime env vars from scripts/mujoco_env.sh
source "$(dirname "$0")/mujoco_env.sh"
"$PY" - <<'PYT'
import numpy as np, mujoco_py
from mujoco_py import load_model_from_xml, MjSim
xml = """<mujoco><worldbody><light pos="0 0 3"/><geom type="plane" size="1 1 .1"/><body pos="0 0 .3"><joint type="free"/><geom type="sphere" size=".1" rgba="1 0 0 1"/></body></worldbody></mujoco>"""
sim = MjSim(load_model_from_xml(xml)); sim.step(); img = sim.render(224, 224)
assert (img > 0).sum() > 1000, "rendered a black image"
print("mujoco-py OK:", mujoco_py.__file__, "render", img.shape)
PYT
echo "Done. Before PointMaze planning run:  source scripts/mujoco_env.sh"
