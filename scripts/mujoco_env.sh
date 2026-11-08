# source this before anything that imports mujoco_py (PointMaze planning). Safe to source on every machine.
# GL prefix: the conda env "rswm" (python + GL packages) or, with the uv backend, the "rswm-gl" env that
# only holds the conda-forge GL/EGL packages (see scripts/setup_mujoco.sh).
_R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -n "${CONDA_PREFIX:-}" ]; then _P="$CONDA_PREFIX"
elif [ -x "$_R/.venv/bin/python" ]; then _P="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}/envs/rswm-gl"; export PATH="$_R/.venv/bin:$_P/bin:$PATH"   # patchelf lives in rswm-gl
else _P="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}/envs/rswm"; export PATH="$_P/bin:$PATH"; fi
export MUJOCO_PY_MUJOCO_PATH="${MUJOCO_PY_MUJOCO_PATH:-$HOME/.mujoco/mujoco210}"
export MUJOCO_PY_FORCE_GPU=1                       # use the EGL builder (headless, no X)
export EGL_PLATFORM=surfaceless
# headers/libs for the one-off mujoco-py compile (gcc does not search a conda prefix by itself)
export CPATH="$_P/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$_P/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
# mujoco-py's EGL builder insists on a directory with the NVIDIA user-space libs (default /usr/lib/nvidia):
# WSL2 keeps them in /usr/lib/wsl/lib, Ubuntu servers (e.g. the A6000 node) in /usr/lib/x86_64-linux-gnu.
if [ -z "${MUJOCO_PY_NVIDIA_LIB_DIR:-}" ] && [ ! -d /usr/lib/nvidia ]; then
  if [ -d /usr/lib/wsl/lib ]; then export MUJOCO_PY_NVIDIA_LIB_DIR=/usr/lib/wsl/lib
  elif ls /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so* >/dev/null 2>&1; then export MUJOCO_PY_NVIDIA_LIB_DIR=/usr/lib/x86_64-linux-gnu
  fi
fi
export LD_LIBRARY_PATH="$_P/lib:$MUJOCO_PY_MUJOCO_PATH/bin${MUJOCO_PY_NVIDIA_LIB_DIR:+:$MUJOCO_PY_NVIDIA_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset _P _R
