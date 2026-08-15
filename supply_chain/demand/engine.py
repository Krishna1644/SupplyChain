"""Demand scenario engine: rate-scaled Poisson / Negative Binomial draws.

Demand is never formed by adding noise to a mean. Multipliers scale λ_t:

    λ_t = base × M_DOW(t) × M_seasonal(t) × M_promo(t)

High-velocity SKUs use Poisson(λ_t). Intermittent SKUs use NegBin with
mean λ_t (overdispersion without negative demand).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from supply_chain.demand.scenarios import (
    SCENARIOS,
    ScenarioConfig,
    ScenarioName,
    build_promo_curve,
    build_seasonal_curve,
    get_scenario,
)


@dataclass(frozen=True)
class DemandDraw:
    """One-day draw with the rate and multipliers used (for diagnostics)."""

    t: int
    demand: int
    lambda_t: float
    m_dow: float
    m_seasonal: float
    m_promo: float


class DemandScenarioEngine:
    """Generate integer daily demand for a named scenario.

    Parameters
    ----------
    scenario:
        Scenario name or a fully specified ``ScenarioConfig``.
    seed:
        Seed for the promo/surge calendar only. Day-to-day stochastic draws
        use the ``rng`` passed to ``demand`` / ``generate`` so episode seeds
        stay independent of the calendar seed.
    """

    def __init__(
        self,
        scenario: ScenarioName | str | ScenarioConfig = "baseline",
        *,
        seed: int | None = 0,
    ) -> None:
        if isinstance(scenario, ScenarioConfig):
            self.config = scenario
        else:
            self.config = get_scenario(str(scenario))

        cal_rng = np.random.default_rng(seed)
        self._seasonal = build_seasonal_curve(self.config)
        self._promo = build_promo_curve(self.config, cal_rng)
        self._dow = tuple(float(x) for x in self.config.dow_multipliers)
        if len(self._dow) != 7:
            raise ValueError("dow_multipliers must have length 7 (Mon..Sun cycle)")

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def horizon_days(self) -> int:
        return int(self.config.horizon_days)

    def lambda_t(self, t: int) -> float:
        """Rate parameter λ_t after all multipliers (clamped to ≥ 0)."""
        if t < 0:
            raise ValueError(f"t must be ≥ 0, got {t}")
        idx = t % self.horizon_days
        m_dow = self._dow[t % 7]
        m_seas = float(self._seasonal[idx])
        m_promo = float(self._promo[idx])
        return max(0.0, float(self.config.base) * m_dow * m_seas * m_promo)

    def multipliers(self, t: int) -> tuple[float, float, float]:
        """Return (M_DOW, M_seasonal, M_promo) for day ``t``."""
        idx = t % self.horizon_days
        return self._dow[t % 7], float(self._seasonal[idx]), float(self._promo[idx])

    def demand(self, t: int, rng: np.random.Generator) -> int:
        """Sample demand for day ``t`` (integer ≥ 0)."""
        return self.draw(t, rng).demand

    def draw(self, t: int, rng: np.random.Generator) -> DemandDraw:
        """Sample demand and return diagnostics for day ``t``."""
        m_dow, m_seas, m_promo = self.multipliers(t)
        lam = max(0.0, float(self.config.base) * m_dow * m_seas * m_promo)
        qty = self._sample(lam, rng)
        return DemandDraw(
            t=t,
            demand=qty,
            lambda_t=lam,
            m_dow=m_dow,
            m_seasonal=m_seas,
            m_promo=m_promo,
        )

    def generate(
        self,
        n_days: int,
        rng: np.random.Generator,
        *,
        start_t: int = 0,
    ) -> np.ndarray:
        """Return a length-``n_days`` int array of demand starting at ``start_t``."""
        if n_days < 0:
            raise ValueError("n_days must be ≥ 0")
        out = np.empty(n_days, dtype=np.int64)
        for i in range(n_days):
            out[i] = self.demand(start_t + i, rng)
        return out

    def rate_path(self, n_days: int, *, start_t: int = 0) -> np.ndarray:
        """Deterministic λ_t path (useful for plots / unit checks)."""
        return np.array(
            [self.lambda_t(start_t + i) for i in range(n_days)],
            dtype=np.float64,
        )

    def _sample(self, lam: float, rng: np.random.Generator) -> int:
        if lam <= 0.0:
            return 0
        if self.config.dist == "poisson":
            return int(rng.poisson(lam))
        if self.config.dist == "negbin":
            return _sample_negbin(lam, self.config.negbin_r, rng)
        raise ValueError(f"Unsupported dist {self.config.dist!r}")


def _sample_negbin(mean: float, r: float, rng: np.random.Generator) -> int:
    """NegBin with mean ``mean`` and size ``r`` (variance = mean + mean²/r).

    Uses NumPy's failures-until-r-successes parameterization:
    mean = r * (1 - p) / p  ⇒  p = r / (r + mean).
    """
    if mean <= 0.0:
        return 0
    if r <= 0.0:
        raise ValueError(f"negbin_r must be > 0, got {r}")
    p = r / (r + mean)
    return int(rng.negative_binomial(r, p))


def list_scenarios() -> list[str]:
    names = set(SCENARIOS)
    names.update({"from_csv", "store_a", "store_b"})
    return sorted(names)


__all__ = [
    "DemandDraw",
    "DemandScenarioEngine",
    "list_scenarios",
]
