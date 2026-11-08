"""rswm: rollout-stable world models built on top of the pinned dino_wm submodule.

Importing this package does NOT import torch or dino_wm; call `rswm.compat.setup_upstream()`
(done by every entry point) before importing anything from dino_wm.
"""
__version__ = "0.1.0"
