#!/usr/bin/env bash
# Third attempt: EGL builder + point mujoco-py's "nvidia lib dir" at WSL's driver libs via env var.
set -x
PREFIX=$HOME/micromamba/envs/rswm; PY=$PREFIX/bin/python
B=$PREFIX/lib/python3.10/site-packages/mujoco_py/builder.py
$PY - <<'PYP'
import pathlib, os
B = pathlib.Path(os.path.expanduser("~/micromamba/envs/rswm/lib/python3.10/site-packages/mujoco_py/builder.py"))
s = B.read_text()
old = "def get_nvidia_lib_dir():\n"
new = "def get_nvidia_lib_dir():\n    if os.getenv('MUJOCO_PY_NVIDIA_LIB_DIR'):\n        return os.getenv('MUJOCO_PY_NVIDIA_LIB_DIR')\n"
if "MUJOCO_PY_NVIDIA_LIB_DIR" in s: print("already patched")
elif old in s: B.write_text(s.replace(old, new, 1)); print("get_nvidia_lib_dir patched")
else: print("pattern not found")
PYP
rm -rf $PREFIX/lib/python3.10/site-packages/mujoco_py/generated/_pyxbld_*
export MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210 MUJOCO_PY_FORCE_GPU=1 MUJOCO_PY_NVIDIA_LIB_DIR=/usr/lib/wsl/lib
export CPATH=$PREFIX/include LIBRARY_PATH=$PREFIX/lib
export LD_LIBRARY_PATH=$PREFIX/lib:$HOME/.mujoco/mujoco210/bin:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}
export EGL_PLATFORM=surfaceless MESA_LOADER_DRIVER_OVERRIDE=llvmpipe LIBGL_ALWAYS_SOFTWARE=1
$PY -c "import mujoco_py; print('mujoco_py import OK', mujoco_py.__file__)" 2>&1 | grep -E "error|Error|OK|undefined|Exception" | head -20
$PY - <<'PYT' 2>&1 | tail -15
import os, numpy as np
import mujoco_py
from mujoco_py import load_model_from_xml, MjSim
xml = """<mujoco><worldbody><light pos="0 0 3"/><geom type="plane" size="1 1 .1"/><body pos="0 0 .3"><joint type="free"/><geom type="sphere" size=".1" rgba="1 0 0 1"/></body></worldbody></mujoco>"""
sim = MjSim(load_model_from_xml(xml)); sim.step()
img = sim.render(224, 224)
print("render OK", img.shape, img.dtype, "nonzero:", int((img > 0).sum()))
PYT
