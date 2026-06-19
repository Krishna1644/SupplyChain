"""Order recommendation for human-in-the-loop planner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from supply_chain.baselines import load_ss_policy
from supply_chain.config import LEAD_TIME, MAX_ORDER_QTY, MODEL_DIR
from supply_chain.env_factory import make_base_env, make_training_env
from supply_chain.evaluate import _load_vec_normalize, _normalize_obs


def _build_observation(
    env,
    on_hand: float,
    pipeline: list[float],
    backlog: float,
    period: int,
) -> np.ndarray:
    """Construct observation vector matching gym-invmgmt state layout."""
    base = env.unwrapped
    demand = np.zeros(len(base.network.retail_links))
    backlog_arr = np.array([backlog])
    inventory = np.array([on_hand])

    L = LEAD_TIME
    pipeline_arr = np.array(pipeline[:L] + [0.0] * max(0, L - len(pipeline)))[:L]
    extra = base.demand_engine.get_observation(period)

    return np.hstack([demand, backlog_arr, inventory, pipeline_arr, extra]).astype(np.float64)


def recommend_order(
    on_hand: float,
    pipeline: list[float] | None = None,
    backlog: float = 0.0,
    period: int = 0,
    seed: int = 42,
) -> dict:
    """Return PPO and (s,S) order recommendations for current system state."""
    pipeline = pipeline or [0.0] * LEAD_TIME
    env = make_base_env(seed=seed)

    ss_policy = load_ss_policy()
    in_transit = float(sum(pipeline[:LEAD_TIME]))
    inv_pos = on_hand + in_transit - backlog
    if inv_pos < ss_policy.s:
        ss_action = float(min(MAX_ORDER_QTY, max(0.0, ss_policy.S - inv_pos)))
    else:
        ss_action = 0.0

    model_path = MODEL_DIR / "ppo_phase1.zip"
    stats_path = MODEL_DIR / "vec_normalize.pkl"
    ppo_action = None
    ppo_available = model_path.exists()

    if ppo_available:
        obs = _build_observation(env, on_hand, pipeline, backlog, period)
        vec_normalize = _load_vec_normalize(stats_path)
        obs_norm = _normalize_obs(obs, vec_normalize)
        model = PPO.load(model_path)
        action, _ = model.predict(obs_norm, deterministic=True)
        ppo_action = float(np.clip(np.asarray(action).ravel()[0], 0.0, 1.0) * MAX_ORDER_QTY)

    in_transit = float(sum(pipeline))
    inv_pos = on_hand + in_transit - backlog

    return {
        "state": {
            "on_hand": on_hand,
            "pipeline": list(pipeline[:LEAD_TIME]),
            "backlog": backlog,
            "inventory_position": inv_pos,
            "period": period,
        },
        "recommendations": {
            "ppo_units": ppo_action,
            "ss_units": ss_action,
        },
        "ss_parameters": {
            "s": ss_policy.s,
            "S": ss_policy.S,
        },
        "ppo_available": ppo_available,
    }
