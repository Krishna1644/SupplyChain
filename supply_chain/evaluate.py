"""Monte Carlo evaluation with phase-aware gates."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Callable

import numpy as np
from stable_baselines3 import PPO

from gym_invmgmt.utils import compute_kpis as gim_compute_kpis

from supply_chain.baselines import SSPolicy, load_ss_policy
from supply_chain.config import MODEL_DIR as G0_MODEL_DIR, N_EVAL_EPISODES, RANDOM_SEED, RESULTS_DIR as G0_RESULTS
from supply_chain import g1_config
from supply_chain.g1_env import StochasticInventoryEnv
from supply_chain.metrics import evaluate_g0_mechanics_gate, evaluate_g1_profit_gate
from supply_chain.phase import Phase, make_base_env, make_training_env, normalize_phase


def _model_paths(phase: Phase) -> tuple[Path, Path, Path]:
    if phase == "g1":
        return (
            g1_config.MODEL_DIR / "ppo_g1.zip",
            g1_config.MODEL_DIR / "vec_normalize.pkl",
            g1_config.RESULTS_DIR,
        )
    return G0_MODEL_DIR / "ppo_phase1.zip", G0_MODEL_DIR / "vec_normalize.pkl", G0_RESULTS


def _load_vec_normalize(stats_path: Path):
    if not stats_path.exists():
        return None
    with open(stats_path, "rb") as f:
        return pickle.load(f)


def _normalize_obs(obs: np.ndarray, vec_normalize) -> np.ndarray:
    if vec_normalize is None:
        return obs
    obs = np.asarray(obs, dtype=np.float32)
    # Match VecNormalize during training (includes clip_obs=10.0).
    if hasattr(vec_normalize, "normalize_obs"):
        return vec_normalize.normalize_obs(obs)
    mean = vec_normalize.obs_rms.mean
    var = vec_normalize.obs_rms.var
    eps = vec_normalize.epsilon
    normalized = (obs - mean) / np.sqrt(var + eps)
    clip = getattr(vec_normalize, "clip_obs", 0.0)
    if clip and clip > 0:
        normalized = np.clip(normalized, -clip, clip)
    return normalized


def _unwrap(env):
    base = env.unwrapped
    while hasattr(base, "unwrapped") and base.unwrapped is not base:
        base = base.unwrapped
    return base


def _episode_trajectory(env, policy_fn: Callable, seed: int, phase: Phase) -> dict[str, Any]:
    obs, _ = env.reset(seed=seed)
    inventories: list[float] = []
    orders: list[float] = []
    demands: list[float] = []
    rewards: list[float] = []
    done = False
    period = 0

    while not done:
        if phase == "g0":
            base = _unwrap(env)
            if period > 0:
                demands.append(float(base.D[period - 1, 0]))
            else:
                demands.append(0.0)
            node = base.network.main_nodes[0]
            inventories.append(float(base.X[period, base.network.node_map[node]]))
        else:
            base = _unwrap(env)
            demands.append(float(base.last_demand))
            inventories.append(float(base.on_hand))

        action = policy_fn(env, obs, period)
        obs, reward, terminated, truncated, info = env.step(action)
        if phase == "g1":
            orders.append(float(info.get("executed_order", action[0])))
        else:
            base = _unwrap(env)
            orders.append(float(base.action_log[period, 0]))
        rewards.append(float(reward))
        done = terminated or truncated
        period += 1

    if phase == "g0":
        kpis = gim_compute_kpis(env)
        kpis["total_cost"] = -kpis["total_profit"]
    else:
        kpis = _unwrap(env).compute_kpis()

    return {
        "kpis": kpis,
        "inventories": inventories,
        "orders": orders,
        "demands": demands,
        "rewards": rewards,
    }


def evaluate_ppo(
    phase: Phase = "g0",
    n_episodes: int = N_EVAL_EPISODES,
    seed: int = RANDOM_SEED,
    model_path: Path | None = None,
    stats_path: Path | None = None,
) -> dict[str, Any]:
    phase = normalize_phase(phase)
    default_model, default_stats, _ = _model_paths(phase)
    model_path = model_path or default_model
    stats_path = stats_path or default_stats
    model = PPO.load(model_path)
    vec_normalize = _load_vec_normalize(stats_path)

    def ppo_fn(env, obs, period):
        obs_norm = _normalize_obs(np.asarray(obs, dtype=np.float64), vec_normalize)
        action, _ = model.predict(obs_norm, deterministic=True)
        # Gaussian policy mean is unbounded; env wrapper clips but saturated [0,1] = max order.
        return np.clip(np.asarray(action, dtype=np.float64), 0.0, 1.0)

    return _run_monte_carlo(ppo_fn, n_episodes, seed, phase, use_base_env=False)


def evaluate_baseline(
    phase: Phase = "g0",
    policy: SSPolicy | None = None,
    n_episodes: int = N_EVAL_EPISODES,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    phase = normalize_phase(phase)
    policy = policy or load_ss_policy(phase)

    def ss_fn(env, obs, period):
        base = _unwrap(env)
        if phase == "g1":
            return policy.get_action_g1(base)
        return policy.get_action_g0(base, period)

    return _run_monte_carlo(ss_fn, n_episodes, seed, phase, use_base_env=True)


def _run_monte_carlo(
    policy_fn: Callable,
    n_episodes: int,
    seed: int,
    phase: Phase,
    use_base_env: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    eval_seeds = rng.integers(0, 1_000_000, size=n_episodes).tolist()

    costs: list[float] = []
    profits: list[float] = []
    fill_rates: list[float] = []
    orders_all: list[float] = []
    n_orders_all: list[int] = []
    sample_trajectory: dict | None = None

    for i, ep_seed in enumerate(eval_seeds):
        env = make_base_env(phase=phase, seed=int(ep_seed)) if use_base_env else make_training_env(phase=phase)
        traj = _episode_trajectory(env, policy_fn, seed=int(ep_seed), phase=phase)
        kpis = traj["kpis"]
        costs.append(kpis["total_cost"])
        profits.append(kpis["total_profit"])
        fill_rates.append(kpis["fill_rate"])
        orders_all.extend(traj["orders"])
        n_orders = int(kpis.get("n_orders", int(np.sum(np.asarray(traj["orders"]) > 0.0))))
        n_orders_all.append(n_orders)
        if i == 0:
            sample_trajectory = traj

    return {
        "label": "rl",
        "costs": np.array(costs),
        "profits": np.array(profits),
        "fill_rates": np.array(fill_rates),
        "n_orders": np.array(n_orders_all, dtype=np.int32),
        "mean_order": float(np.mean(orders_all)) if orders_all else 0.0,
        "mean_n_orders": float(np.mean(n_orders_all)) if n_orders_all else 0.0,
        "sample_trajectory": sample_trajectory,
    }


def run_full_evaluation(
    phase: Phase = "g0",
    n_episodes: int = N_EVAL_EPISODES,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    from supply_chain.plots import generate_evaluation_plots

    phase = normalize_phase(phase)
    _, _, results_dir = _model_paths(phase)
    results_dir.mkdir(parents=True, exist_ok=True)

    rl = evaluate_ppo(phase=phase, n_episodes=n_episodes, seed=seed)
    rl["label"] = "ppo"

    baseline = evaluate_baseline(phase=phase, n_episodes=n_episodes, seed=seed)
    baseline["label"] = "baseline"

    if phase == "g0":
        gate = evaluate_g0_mechanics_gate(
            rl["fill_rates"],
            rl["profits"],
            np.array([rl["mean_order"]] * len(rl["profits"])),
            min_episodes=n_episodes,
        )
    else:
        gate = evaluate_g1_profit_gate(
            rl["costs"],
            baseline["costs"],
            rl["fill_rates"],
            baseline["fill_rates"],
            min_improvement=g1_config.MIN_COST_IMPROVEMENT,
        )

    results: dict[str, Any] = {
        "phase": phase,
        "gate": {
            "type": gate.gate_type,
            "passed": gate.passed,
            "message": gate.message,
            "fill_rate_ok": gate.fill_rate_ok,
            "policy_stable": gate.policy_stable,
            "rl_fill_rate": {
                "mean": gate.rl_fill_ci.mean,
                "lower": gate.rl_fill_ci.lower,
                "upper": gate.rl_fill_ci.upper,
            },
        },
        "n_episodes": n_episodes,
    }

    if gate.cost_improvement_pct is not None:
        results["gate"]["cost_improvement_pct"] = gate.cost_improvement_pct
        results["gate"]["non_overlapping_ci"] = gate.non_overlapping_ci
        assert gate.rl_cost_ci and gate.baseline_cost_ci
        results["gate"]["rl_profit"] = {
            "mean": -gate.rl_cost_ci.mean,
            "lower": -gate.rl_cost_ci.upper,
            "upper": -gate.rl_cost_ci.lower,
        }
        results["gate"]["baseline_profit"] = {
            "mean": -gate.baseline_cost_ci.mean,
            "lower": -gate.baseline_cost_ci.upper,
            "upper": -gate.baseline_cost_ci.lower,
        }
        results["gate"]["rl_mean_n_orders"] = float(rl["mean_n_orders"])
        results["gate"]["baseline_mean_n_orders"] = float(baseline["mean_n_orders"])

    if phase == "g0":
        results["gate"]["rl_profit"] = {
            "mean": float(np.mean(rl["profits"])),
            "note": "Informational only — G0 gate is mechanics pass, not profit beat.",
        }
        results["gate"]["baseline_profit"] = {
            "mean": float(np.mean(baseline["profits"])),
        }
        results["gate"]["rl_mean_n_orders"] = float(rl["mean_n_orders"])
        results["gate"]["baseline_mean_n_orders"] = float(baseline["mean_n_orders"])

    out = results_dir / "evaluation_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    full = {**results, "rl": rl, "baseline": baseline}
    plot_paths = generate_evaluation_plots(full, output_dir=results_dir, phase=phase)
    full["plot_paths"] = [str(p) for p in plot_paths]
    return full
