"""G1 single-echelon environment with stochastic lead times and supplier capacity.

Orders are placed each review period with a random lead time drawn from
``Uniform{LEAD_TIME_MIN, ..., LEAD_TIME_MAX}``.  The pipeline tracks exact
arrival buckets so order crossover is handled naturally.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.stats import poisson

from supply_chain import g1_config as cfg


class StochasticInventoryEnv(gym.Env):
    """Single-echelon inventory with stochastic lead times and capped supplier capacity."""

    metadata = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.num_periods = cfg.EPISODE_LENGTH
        self.max_pipeline = cfg.MAX_PIPELINE_HORIZON

        # [on_hand, backlog, pipeline[1..H], last_demand, time_fraction]
        obs_dim = 2 + self.max_pipeline + 2
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float64,
        )
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float64),
            high=np.array([cfg.MAX_ORDER_QTY], dtype=np.float64),
            dtype=np.float64,
        )

        self.lead_time_values = np.arange(cfg.LEAD_TIME_MIN, cfg.LEAD_TIME_MAX + 1)
        self._demand_dist = poisson(cfg.DEMAND_MEAN)
        self.np_random: np.random.Generator | None = None

        self.period = 0
        self.on_hand = 0.0
        self.backlog = 0.0
        self.pipeline = np.zeros(self.max_pipeline, dtype=np.float64)
        self.last_demand = 0.0
        self.total_profit = 0.0

        # Trajectory logging for KPIs
        self._orders: list[float] = []
        self._demands: list[float] = []
        self._sales: list[float] = []
        self._inventories: list[float] = []

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        elif self.np_random is None:
            self.np_random = np.random.default_rng()

        self.period = 0
        self.on_hand = float(cfg.INITIAL_INVENTORY)
        self.backlog = 0.0
        self.pipeline = np.zeros(self.max_pipeline, dtype=np.float64)
        self.last_demand = 0.0
        self.total_profit = 0.0
        self._orders = []
        self._demands = []
        self._sales = []
        self._inventories = []

        return self._build_obs(), {}

    def _build_obs(self) -> np.ndarray:
        time_frac = self.period / max(self.num_periods, 1)
        return np.hstack(
            [
                [self.on_hand, self.backlog],
                self.pipeline.copy(),
                [self.last_demand, time_frac],
            ]
        ).astype(np.float64)

    def _sample_lead_time(self) -> int:
        assert self.np_random is not None
        return int(self.np_random.choice(self.lead_time_values))

    def step(self, action: np.ndarray):
        if self.period >= self.num_periods:
            return self._build_obs(), 0.0, False, True, {}

        requested = float(np.clip(action[0], 0.0, cfg.MAX_ORDER_QTY))
        executed = min(requested, cfg.SUPPLIER_CAPACITY)

        # 1. Receive today's scheduled arrivals (pipeline[0])
        self.on_hand += self.pipeline[0]
        self.pipeline = np.roll(self.pipeline, -1)
        self.pipeline[-1] = 0.0

        # 2. Place order with stochastic lead time (order crossover capable)
        lead_time = self._sample_lead_time()
        bucket = lead_time - 1
        if 0 <= bucket < self.max_pipeline:
            self.pipeline[bucket] += executed

        # 3. Realize demand and fulfill (backorder model)
        demand = float(self._demand_dist.rvs(random_state=self.np_random))
        self.last_demand = demand
        effective_demand = demand + self.backlog
        sold = min(effective_demand, self.on_hand)
        self.on_hand -= sold
        self.backlog = effective_demand - sold

        # 4. Profit for this period
        revenue = cfg.SELLING_PRICE * sold
        procurement = cfg.PROCUREMENT_COST * executed
        holding = cfg.HOLDING_COST * self.on_hand
        penalty = cfg.BACKLOG_PENALTY * self.backlog
        fixed_order = cfg.FIXED_ORDER_COST if executed > 0.0 else 0.0
        step_profit = revenue - procurement - holding - penalty - fixed_order
        self.total_profit += step_profit

        self._orders.append(executed)
        self._demands.append(demand)
        self._sales.append(sold)
        self._inventories.append(self.on_hand)

        self.period += 1
        terminated = False
        truncated = self.period >= self.num_periods

        info = {
            "period": self.period,
            "step_profit": step_profit,
            "executed_order": executed,
            "fixed_order_cost": fixed_order,
            "lead_time": lead_time,
            "total_profit": self.total_profit,
        }
        return self._build_obs(), float(step_profit), terminated, truncated, info

    def compute_kpis(self) -> dict[str, float]:
        """Compute episode KPIs (call after episode ends)."""
        total_demand = float(np.sum(self._demands))
        total_sold = float(np.sum(self._sales))
        fill_rate = total_sold / total_demand if total_demand > 0 else 1.0
        avg_inventory = float(np.mean(self._inventories)) if self._inventories else 0.0
        n_orders = int(np.sum(np.asarray(self._orders, dtype=np.float64) > 0.0))
        return {
            "total_profit": float(self.total_profit),
            "total_cost": float(-self.total_profit),
            "total_demand": total_demand,
            "total_sold": total_sold,
            "fill_rate": fill_rate,
            "avg_inventory": avg_inventory,
            "total_backlog": float(self.backlog),
            "n_orders": n_orders,
            "mean_order_qty": float(np.mean([o for o in self._orders if o > 0.0])) if n_orders else 0.0,
        }
