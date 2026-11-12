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


def _missing(name: str) -> bool:
    """True if `name` is neither installed nor already stubbed/imported."""
    if name in sys.modules:
        return False
    if os.environ.get("RSWM_FORCE_MUJOCO_STUB") == "1":
        return True
    return importlib.util.find_spec(name) is None


def install_mujoco_stubs() -> None:
    """`import env` (dino_wm's gym registry) imports the PointMaze env, which needs mujoco_py
    and d4rl at *import* time even if you only want Push-T or Wall. When those packages are
    not installed we register empty stand-ins so the Push-T / Wall envs stay usable.
    PointMaze planning itself still needs the real mujoco-py (see README).
    Set RSWM_FORCE_MUJOCO_STUB=1 to use the stubs even if mujoco-py is installed (e.g. when
    its compiled extension is broken on this machine). Idempotent."""
    if _missing("mujoco_py"):
        sys.modules["mujoco_py"] = types.ModuleType("mujoco_py")
    if _missing("d4rl"):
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
    ensure_dinov2_importable()
    if mujoco_stubs:
        install_mujoco_stubs()


def ensure_dinov2_importable() -> None:
    """Make torch.hub's cached DINOv2 repo importable as `dinov2` (patches.md #8). torch.hub.load adds it to sys.path
    only while it runs; a checkpoint that pickles a DINOv2 module (E2 encoders, `model.train_encoder=true`) needs
    `dinov2.models.vision_transformer` resolvable before torch.load. No-op when the hub cache is absent."""
    import sys

    try:
        import torch
    except ImportError:
        return
    hub = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
    if os.path.isdir(hub) and hub not in sys.path:
        sys.path.append(hub)
