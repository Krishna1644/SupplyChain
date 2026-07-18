"""Baselines for G0 (gym-invmgmt) and G1 (stochastic lead time) environments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gym_invmgmt import CoreEnv
from gym_invmgmt.utils import compute_kpis as gim_compute_kpis

from supply_chain.config import (
    MAX_ORDER_QTY,
    MODEL_DIR as G0_MODEL_DIR,
    RANDOM_SEED,
    SS_CAPITAL_S_MAX,
    SS_CAPITAL_S_MIN,
    SS_CAPITAL_S_STEP,
    SS_S_MAX,
    SS_S_MIN,
    SS_S_STEP,
)
from supply_chain import g1_config
from supply_chain.g1_env import StochasticInventoryEnv
from supply_chain.phase import Phase, normalize_phase


@dataclass
class SSPolicy:
    s: float
    S: float
    max_order: float = MAX_ORDER_QTY

    def get_action_g0(self, env: CoreEnv, period: int) -> np.ndarray:
        node = env.network.main_nodes[0]
        node_idx = env.network.node_map[node]
        on_hand = float(env.X[period, node_idx])
        in_transit = float(np.sum(env.Y[period, :]))
        backlog = float(np.sum(env.U[period - 1, :])) if period > 0 else 0.0
        inv_pos = on_hand + in_transit - backlog
        if inv_pos < self.s:
            order = min(max(0.0, self.S - inv_pos), self.max_order)
        else:
            order = 0.0
        return np.array([order], dtype=np.float64)

    def get_action_g1(self, env: StochasticInventoryEnv) -> np.ndarray:
        in_transit = float(np.sum(env.pipeline))
        inv_pos = env.on_hand + in_transit - env.backlog
        if inv_pos < self.s:
            order = min(max(0.0, self.S - inv_pos), self.max_order)
        else:
            order = 0.0
        return np.array([order], dtype=np.float64)

    def unit_action_g1(self, on_hand: float, pipeline, backlog: float) -> float:
        """Normalized [0, 1] expert action from inventory state (SubprocVecEnv-safe)."""
        in_transit = float(np.sum(pipeline))
        inv_pos = float(on_hand) + in_transit - float(backlog)
        if inv_pos < self.s:
            order = min(max(0.0, self.S - inv_pos), self.max_order)
        else:
            order = 0.0
        return float(order / self.max_order)

    def unit_action_g0(self, env: CoreEnv, period: int) -> float:
        """Normalized [0, 1] expert action for G0."""
        return float(self.get_action_g0(env, period)[0] / self.max_order)


def _model_dir(phase: Phase) -> Path:
    return g1_config.MODEL_DIR if phase == "g1" else G0_MODEL_DIR


def _baseline_path(phase: Phase) -> Path:
    name = "ss_baseline_g1.json" if phase == "g1" else "ss_baseline.json"
    return _model_dir(phase) / name


def run_g0_episode(env: CoreEnv, policy: SSPolicy, seed: int) -> dict[str, float]:
    obs, _ = env.reset(seed=seed)
    done = False
    period = 0
    while not done:
        action = policy.get_action_g0(env, period)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        period += 1
    kpis = gim_compute_kpis(env)
    kpis["total_cost"] = -kpis["total_profit"]
    kpis["n_orders"] = int(np.sum(env.R[: env.num_periods, :] > 0.0))
    return kpis


def run_g1_episode(env: StochasticInventoryEnv, policy: SSPolicy, seed: int) -> dict[str, float]:
    env.reset(seed=seed)
    done = False
    while not done:
        action = policy.get_action_g1(env)
        _, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    return env.compute_kpis()


def tune_ss_policy(
    phase: Phase = "g0",
    n_tune_episodes: int = 50,
    seed: int = RANDOM_SEED,
) -> tuple[SSPolicy, dict]:
    phase = normalize_phase(phase)
    rng = np.random.default_rng(seed)
    eval_seeds = rng.integers(0, 1_000_000, size=n_tune_episodes).tolist()

    if phase == "g1":
        s_min, s_max, s_step = g1_config.SS_S_MIN, g1_config.SS_S_MAX, g1_config.SS_S_STEP
        cap_min, cap_max, cap_step = (
            g1_config.SS_CAPITAL_S_MIN,
            g1_config.SS_CAPITAL_S_MAX,
            g1_config.SS_CAPITAL_S_STEP,
        )
        max_order = g1_config.MAX_ORDER_QTY
    else:
        s_min, s_max, s_step = SS_S_MIN, SS_S_MAX, SS_S_STEP
        cap_min, cap_max, cap_step = SS_CAPITAL_S_MIN, SS_CAPITAL_S_MAX, SS_CAPITAL_S_STEP
        max_order = MAX_ORDER_QTY

    best_policy: SSPolicy | None = None
    best_mean_cost = float("inf")
    best_stats: dict = {}

    for s in range(s_min, s_max + 1, s_step):
        for S in range(max(s + 1, cap_min), cap_max + 1, cap_step):
            policy = SSPolicy(s=float(s), S=float(S), max_order=max_order)
            costs: list[float] = []
            fill_rates: list[float] = []
            n_orders_list: list[int] = []

            for ep_seed in eval_seeds:
                if phase == "g1":
                    from supply_chain.phase import make_base_env

                    env = make_base_env(phase="g1")
                    kpis = run_g1_episode(env, policy, seed=int(ep_seed))
                else:
                    from supply_chain.env_factory import make_base_env as make_g0

                    env = make_g0()
                    kpis = run_g0_episode(env, policy, seed=int(ep_seed))
                costs.append(kpis["total_cost"])
                fill_rates.append(kpis["fill_rate"])
                n_orders_list.append(int(kpis.get("n_orders", 0)))

            mean_cost = float(np.mean(costs))
            mean_fill = float(np.mean(fill_rates))

            if mean_fill >= 0.95 and mean_cost < best_mean_cost:
                best_mean_cost = mean_cost
                best_policy = policy
                best_stats = {
                    "s": s,
                    "S": S,
                    "mean_profit": float(-mean_cost),
                    "mean_cost": mean_cost,
                    "std_cost": float(np.std(costs)),
                    "mean_fill_rate": mean_fill,
                    "mean_n_orders": float(np.mean(n_orders_list)),
                    "n_tune_episodes": n_tune_episodes,
                    "phase": phase,
                }

    if best_policy is None:
        raise RuntimeError(f"No (s, S) policy met the 95% fill-rate constraint for {phase}.")

    out_dir = _model_dir(phase)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"policy": {"s": best_policy.s, "S": best_policy.S}, "stats": best_stats}
    out_path = _baseline_path(phase)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return best_policy, best_stats


def load_ss_policy(phase: Phase = "g0") -> SSPolicy:
    phase = normalize_phase(phase)
    path = _baseline_path(phase)
    data = json.loads(path.read_text(encoding="utf-8"))
    p = data["policy"]
    max_order = g1_config.MAX_ORDER_QTY if phase == "g1" else MAX_ORDER_QTY
    return SSPolicy(s=float(p["s"]), S=float(p["S"]), max_order=max_order)
