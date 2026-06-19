"""Phase selection and shared factory routing."""

from __future__ import annotations

from typing import Callable, Literal

import gymnasium as gym

Phase = Literal["g0", "g1"]

DEFAULT_PHASE: Phase = "g0"


def normalize_phase(phase: str | None) -> Phase:
    if phase is None:
        return DEFAULT_PHASE
    phase = phase.lower()
    if phase in ("g0", "phase0", "phase1", "p1"):
        return "g0"
    if phase in ("g1", "phase2"):
        return "g1"
    raise ValueError(f"Unknown phase: {phase!r}. Use 'g0' or 'g1'.")


def make_base_env(phase: Phase = "g0", seed: int | None = None) -> gym.Env:
    if phase == "g0":
        from supply_chain.env_factory import make_base_env as make_g0

        return make_g0(seed=seed)
    from supply_chain.g1_env import StochasticInventoryEnv

    env = StochasticInventoryEnv()
    if seed is not None:
        env.reset(seed=seed)
    return env


def make_training_env(phase: Phase = "g0", seed: int = 0) -> gym.Env:
    if phase == "g0":
        from supply_chain.env_factory import make_training_env as make_g0

        return make_g0(seed=seed)

    from supply_chain.env_factory import MaxOrderWrapper, UnitIntervalActionWrapper
    from supply_chain.g1_config import MAX_ORDER_QTY
    from supply_chain.g1_env import StochasticInventoryEnv

    env = StochasticInventoryEnv()
    env = MaxOrderWrapper(env, max_order=MAX_ORDER_QTY)
    env = UnitIntervalActionWrapper(env, max_order=MAX_ORDER_QTY)
    if seed is not None:
        env.reset(seed=seed)
    return env


def env_factory(phase: Phase = "g0", seed: int = 0) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        return make_training_env(phase=phase, seed=seed)

    return _init
