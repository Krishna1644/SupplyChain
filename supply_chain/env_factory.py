"""Environment factory for Phase 1 single-echelon inventory control."""

from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from gym_invmgmt import CoreEnv

from supply_chain.config import ENV_KWARGS, MAX_ORDER_QTY


class UnitIntervalActionWrapper(gym.ActionWrapper):
    """Map agent actions in [0, 1] to order quantities in [0, max_order]."""

    def __init__(self, env: gym.Env, max_order: float = MAX_ORDER_QTY) -> None:
        super().__init__(env)
        self.max_order = float(max_order)
        n = int(np.prod(env.action_space.shape))
        self.action_space = spaces.Box(
            low=np.zeros(n, dtype=np.float64),
            high=np.ones(n, dtype=np.float64),
            dtype=np.float64,
        )

    def action(self, action: np.ndarray) -> np.ndarray:
        scaled = np.clip(np.asarray(action, dtype=np.float64), 0.0, 1.0) * self.max_order
        return scaled.reshape(self.env.action_space.shape)


class MaxOrderWrapper(gym.ActionWrapper):
    """Clip actions to [0, max_order] and expose a bounded action space."""

    def __init__(self, env: gym.Env, max_order: float = MAX_ORDER_QTY) -> None:
        super().__init__(env)
        self.max_order = float(max_order)
        n = int(np.prod(env.action_space.shape))
        self.action_space = spaces.Box(
            low=np.zeros(n, dtype=np.float64),
            high=np.full(n, self.max_order, dtype=np.float64),
            dtype=np.float64,
        )

    def action(self, action: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(action, dtype=np.float64), 0.0, self.max_order)
        return clipped.reshape(self.env.action_space.shape)


def make_base_env(seed: int | None = None) -> CoreEnv:
    """Create the unwrapped Phase 1 CoreEnv."""
    env = CoreEnv(**ENV_KWARGS)
    if seed is not None:
        env.reset(seed=seed)
    return env


def make_training_env(seed: int = 0) -> gym.Env:
    """CoreEnv with order cap and [0,1] action scaling for PPO."""
    env = make_base_env(seed=seed)
    env = MaxOrderWrapper(env)
    env = UnitIntervalActionWrapper(env)
    return env


def make_eval_env(seed: int | None = None) -> gym.Env:
    """Evaluation env for PPO: same wrapper stack as training."""
    env = make_base_env(seed=seed)
    env = MaxOrderWrapper(env)
    env = UnitIntervalActionWrapper(env)
    return env


def env_factory(seed: int = 0) -> Callable[[], gym.Env]:
    """Stable-Baselines3 SubprocVecEnv factory."""

    def _init() -> gym.Env:
        return make_training_env(seed=seed)

    return _init
