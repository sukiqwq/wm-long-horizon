"""In-process (serial) vector env with dino_wm's planning API.

dino_wm's ``plan.py`` always builds a ``SubprocVectorEnv`` (one OS process per eval env) and only the
subprocess worker implements the planning calls (rollout / prepare / sample_random_init_goal_states /
eval_state / update_env). On WSL2 the 50 mujoco-py EGL contexts of PointMaze deadlock inside the GPU
paravirtualisation layer (every worker stuck in ``dxgkio_wait_sync_obj``), so ``scripts/upstream.py``
swaps in this serial implementation when ``RSWM_SERIAL_VENV=1``. Semantics mirror ``env/venv.py::_worker``.
Rendering 50 envs sequentially costs a few seconds per CEM step, which is negligible next to the GPU work.
"""
from __future__ import annotations

from typing import Any, Callable, List

import gym

from env.venv import BaseVectorEnv, DummyEnvWorker


class SerialEnvWorker(DummyEnvWorker):
    """DummyEnvWorker + the planning calls that upstream only implemented for SubprocEnvWorker."""

    def rollout(self, seed, init_state, actions) -> None:
        # Subproc version: send "rollout", result fetched later via recv(); keep that protocol.
        self.result = self.env.rollout(seed, init_state, actions)

    def prepare(self, seed, init_state):
        return self.env.prepare(seed, init_state)

    def sample_random_init_goal_states(self, seed):
        return self.env.sample_random_init_goal_states(seed)

    def eval_state(self, goal_state, cur_state):
        return self.env.eval_state(goal_state, cur_state)

    def update_env(self, env_info):
        return self.env.update_env(env_info)


class SerialVectorEnv(BaseVectorEnv):
    """Drop-in replacement for ``env.venv.SubprocVectorEnv`` that runs every env in the calling process."""

    def __init__(self, env_fns: List[Callable[[], gym.Env]], **kwargs: Any) -> None:
        kwargs.pop("share_memory", None)  # subproc-only option
        super().__init__(env_fns, SerialEnvWorker, **kwargs)

    # BaseVectorEnv forwards these through __getattribute__ in the subproc version; keep parity.
    def check_success(self):
        return [w.check_success() for w in self.workers]

    def get_sim_state(self):
        return [w.get_sim_state() for w in self.workers]

    def set_init_state(self, init_states):
        return [w.set_init_state(s) for w, s in zip(self.workers, init_states)]
