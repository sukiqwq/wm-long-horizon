# source this before anything that imports mujoco_py (PointMaze planning). Safe to source on every machine.
_P="${CONDA_PREFIX:-$HOME/micromamba/envs/rswm}"
export PATH="$_P/bin:$PATH"
export MUJOCO_PY_MUJOCO_PATH="${MUJOCO_PY_MUJOCO_PATH:-$HOME/.mujoco/mujoco210}"
export MUJOCO_PY_FORCE_GPU=1                       # use the EGL builder (headless, no X)
export EGL_PLATFORM=surfaceless
# WSL2 keeps the NVIDIA user-space libs here; on a normal Linux box leave this unset if /usr/lib/nvidia exists
[ -d /usr/lib/wsl/lib ] && export MUJOCO_PY_NVIDIA_LIB_DIR="${MUJOCO_PY_NVIDIA_LIB_DIR:-/usr/lib/wsl/lib}"
export LD_LIBRARY_PATH="$_P/lib:$MUJOCO_PY_MUJOCO_PATH/bin${MUJOCO_PY_NVIDIA_LIB_DIR:+:$MUJOCO_PY_NVIDIA_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset _P
