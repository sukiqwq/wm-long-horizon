"""Glue that lets the pinned, unmodified dino_wm checkout run inside our environment.

Every deviation from a vanilla dino_wm run is listed in notes/dino_wm_patches.md.
"""
import importlib.util
import os
import sys
import types

from rswm import paths

_UPSTREAM = str(paths.UPSTREAM_ROOT)


def add_upstream_to_path() -> None:
    """dino_wm uses top-level module names (models, datasets, env, utils, planning, ...)."""
    if _UPSTREAM not in sys.path:
        sys.path.insert(0, _UPSTREAM)


def set_torch_load_compat() -> None:
    """dino_wm checkpoints pickle whole nn.Modules; torch>=2.6 defaults to weights_only=True."""
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def install_mujoco_stubs() -> None:
    """`import env` (dino_wm's gym registry) imports the PointMaze env, which needs mujoco_py
    and d4rl at *import* time even if you only want Push-T or Wall. When those packages are
    not installed we register empty stand-ins so the Push-T / Wall envs stay usable.
    PointMaze planning itself still needs the real mujoco-py (see README)."""
    if importlib.util.find_spec("mujoco_py") is None:
        sys.modules["mujoco_py"] = types.ModuleType("mujoco_py")
    if importlib.util.find_spec("d4rl") is None:
        import gym

        d4rl = types.ModuleType("d4rl")
        offline_env = types.ModuleType("d4rl.offline_env")

        class OfflineEnv(gym.Env):  # only used as a base class by dino_wm's MazeEnv
            def __init__(self, **kwargs):
                pass

        offline_env.OfflineEnv = OfflineEnv
        d4rl.offline_env = offline_env
        sys.modules["d4rl"] = d4rl
        sys.modules["d4rl.offline_env"] = offline_env


def setup_upstream(mujoco_stubs: bool = True) -> None:
    paths.export_env_defaults()
    set_torch_load_compat()
    add_upstream_to_path()
    if mujoco_stubs:
        install_mujoco_stubs()
