"""Evaluation metrics, confidence intervals, and phase gate logic."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from supply_chain.config import MIN_FILL_RATE, N_EVAL_EPISODES
from supply_chain import g1_config


@dataclass
class ConfidenceInterval:
    mean: float
    lower: float
    upper: float
    n: int


@dataclass
class GateResult:
    passed: bool
    gate_type: str
    rl_cost_ci: ConfidenceInterval | None
    baseline_cost_ci: ConfidenceInterval | None
    rl_fill_ci: ConfidenceInterval
    baseline_fill_ci: ConfidenceInterval | None
    cost_improvement_pct: float | None
    non_overlapping_ci: bool | None
    fill_rate_ok: bool
    policy_stable: bool
    message: str


def bootstrap_ci(
    samples: np.ndarray,
    n_bootstrap: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> ConfidenceInterval:
    samples = np.asarray(samples, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(samples)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        draw = rng.choice(samples, size=n, replace=True)
        boot_means[i] = float(np.mean(draw))
    lower = float(np.percentile(boot_means, 100 * alpha / 2))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return ConfidenceInterval(mean=float(np.mean(samples)), lower=lower, upper=upper, n=n)


def evaluate_g0_mechanics_gate(
    rl_fill_rates: np.ndarray,
    rl_profits: np.ndarray,
    rl_orders: np.ndarray | None = None,
    min_episodes: int | None = None,
) -> GateResult:
    """G0 mechanics pass: MDP loop works, fill rate met, policy did not collapse."""
    min_episodes = min_episodes or N_EVAL_EPISODES
    rl_fill_ci = bootstrap_ci(rl_fill_rates)
    fill_ok = rl_fill_ci.mean >= MIN_FILL_RATE

    # Policy collapse check: must place some orders and not hemorrhage profit
    if rl_orders is not None:
        mean_orders = float(np.mean(rl_orders))
        policy_stable = mean_orders > 1.0 and float(np.mean(rl_profits)) > -100_000
    else:
        policy_stable = float(np.mean(rl_profits)) > -100_000

    n_ok = len(rl_fill_rates) >= min_episodes
    passed = fill_ok and policy_stable and n_ok

    if passed:
        msg = (
            f"G0 MECHANICS PASS: fill rate {rl_fill_ci.mean:.1%} (>= {MIN_FILL_RATE:.0%}), "
            f"policy stable, pipeline end-to-end OK."
        )
    else:
        reasons = []
        if not fill_ok:
            reasons.append(f"fill rate {rl_fill_ci.mean:.1%} < {MIN_FILL_RATE:.0%}")
        if not policy_stable:
            reasons.append("policy collapsed (no meaningful orders or catastrophic profit)")
        if not n_ok:
            reasons.append(f"fewer than {min_episodes} episodes")
        msg = "G0 MECHANICS FAIL: " + "; ".join(reasons)

    return GateResult(
        passed=passed,
        gate_type="g0_mechanics",
        rl_cost_ci=None,
        baseline_cost_ci=None,
        rl_fill_ci=rl_fill_ci,
        baseline_fill_ci=None,
        cost_improvement_pct=None,
        non_overlapping_ci=None,
        fill_rate_ok=fill_ok,
        policy_stable=policy_stable,
        message=msg,
    )


def evaluate_g1_profit_gate(
    rl_costs: np.ndarray,
    baseline_costs: np.ndarray,
    rl_fill_rates: np.ndarray,
    baseline_fill_rates: np.ndarray,
    min_improvement: float | None = None,
) -> GateResult:
    """G1 pass: beat tuned (s,S) on profit with non-overlapping 95% CIs + fill rate."""
    if min_improvement is None:
        min_improvement = g1_config.MIN_COST_IMPROVEMENT
    rl_profits = -rl_costs
    baseline_profits = -baseline_costs

    rl_profit_ci = bootstrap_ci(rl_profits)
    base_profit_ci = bootstrap_ci(baseline_profits)
    rl_fill_ci = bootstrap_ci(rl_fill_rates)
    base_fill_ci = bootstrap_ci(baseline_fill_rates)

    rl_cost_ci = ConfidenceInterval(
        mean=float(-rl_profit_ci.mean),
        lower=float(-rl_profit_ci.upper),
        upper=float(-rl_profit_ci.lower),
        n=rl_profit_ci.n,
    )
    base_cost_ci = ConfidenceInterval(
        mean=float(-base_profit_ci.mean),
        lower=float(-base_profit_ci.upper),
        upper=float(-base_profit_ci.lower),
        n=base_profit_ci.n,
    )

    profit_improvement = (rl_profit_ci.mean - base_profit_ci.mean) / abs(base_profit_ci.mean)
    non_overlap = rl_profit_ci.lower > base_profit_ci.upper
    fill_ok = rl_fill_ci.mean >= MIN_FILL_RATE
    passed = profit_improvement >= min_improvement and non_overlap and fill_ok

    if passed:
        msg = (
            f"G1 PASS: RL profit ${rl_profit_ci.mean:,.1f} vs baseline ${base_profit_ci.mean:,.1f} "
            f"({profit_improvement:.1%} improvement), fill rate {rl_fill_ci.mean:.1%}."
        )
    else:
        reasons = []
        if profit_improvement < min_improvement:
            reasons.append(f"profit improvement {profit_improvement:.1%} < {min_improvement:.0%}")
        if not non_overlap:
            reasons.append("95% profit CIs overlap")
        if not fill_ok:
            reasons.append(f"RL fill rate {rl_fill_ci.mean:.1%} < {MIN_FILL_RATE:.0%}")
        msg = "G1 FAIL: " + "; ".join(reasons)

    return GateResult(
        passed=passed,
        gate_type="g1_profit",
        rl_cost_ci=rl_cost_ci,
        baseline_cost_ci=base_cost_ci,
        rl_fill_ci=rl_fill_ci,
        baseline_fill_ci=base_fill_ci,
        cost_improvement_pct=float(profit_improvement),
        non_overlapping_ci=non_overlap,
        fill_rate_ok=fill_ok,
        policy_stable=True,
        message=msg,
    )


# Backward-compatible alias used by existing evaluate.py
def evaluate_gate(
    rl_costs: np.ndarray,
    baseline_costs: np.ndarray,
    rl_fill_rates: np.ndarray,
    baseline_fill_rates: np.ndarray,
) -> GateResult:
    """Legacy profit gate — prefer evaluate_g0_mechanics_gate for Phase 1."""
    return evaluate_g1_profit_gate(rl_costs, baseline_costs, rl_fill_rates, baseline_fill_rates)
