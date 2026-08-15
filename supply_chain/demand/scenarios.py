"""Scenario configuration suite for non-stationary demand generation.

All multipliers scale the rate parameter λ_t (never additive noise):

    λ_t = base × M_DOW(t) × M_seasonal(t) × M_promo(t)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

DistName = Literal["poisson", "negbin"]
ScenarioName = Literal[
    "baseline",
    "intermittent",
    "seasonal",
    "surge",
    "combined",
    "bread_retail",
    "from_csv",
    "store_a",
    "store_b",
]

HORIZON_DAYS = 365

# Mon..Sun style DOW factors (index = t % 7).
_MILD_DOW = (0.90, 0.92, 0.95, 1.00, 1.05, 1.15, 1.03)
_VOLATILE_DOW = (0.75, 0.80, 0.90, 1.00, 1.15, 1.40, 1.20)
# Grocery bakery: Mon soft, Fri–Sun peak (Circana weekend traffic).
_BREAD_DOW = (0.85, 0.90, 0.95, 1.00, 1.10, 1.20, 1.15)
# FAH/bakery: Jan trough, summer mild lift, Dec holiday peak (USDA ERS / bakery Q4).
_BREAD_MONTHLY = (
    0.85,  # Jan
    0.90,  # Feb
    0.95,  # Mar
    1.00,  # Apr
    1.05,  # May
    1.08,  # Jun
    1.10,  # Jul
    1.08,  # Aug
    1.02,  # Sep
    1.00,  # Oct
    1.10,  # Nov (Thanksgiving run-up)
    1.25,  # Dec
)

# Fixed holiday / event windows on a Jan-1 start calendar: (start, end_excl, mult).
_BREAD_HOLIDAY_WINDOWS: tuple[tuple[int, int, float], ...] = (
    (90, 97, 2.0),  # early-April Easter proxy week
    (325, 332, 2.2),  # Thanksgiving week (late Nov)
    (353, 359, 2.5),  # Dec 20–25 Christmas peak
)


@dataclass(frozen=True)
class ScenarioConfig:
    """Parameters that define one demand scenario over a fixed horizon."""

    name: str
    dist: DistName
    base: float
    dow_multipliers: tuple[float, ...] = _MILD_DOW
    # Seasonal amplitude for sine wave: M = 1 + A * sin(2π t / period)
    seasonal_amplitude: float = 0.0
    seasonal_period: int = HORIZON_DAYS
    # Optional monthly step multipliers (length 12). Overrides sine when set.
    monthly_steps: tuple[float, ...] | None = None
    # Fixed promo windows: (start_day inclusive, end_day exclusive, multiplier)
    promo_windows: tuple[tuple[int, int, float], ...] = ()
    # Random promo / surge calendar (on top of fixed windows)
    surge_prob_per_day: float = 0.0
    surge_min_mult: float = 3.0
    surge_max_mult: float = 5.0
    surge_duration_days: int = 3
    # NegBin dispersion (size). Smaller → more overdispersion / zeros.
    negbin_r: float = 2.0
    horizon_days: int = HORIZON_DAYS
    description: str = ""


def _sine_seasonal(horizon: int, amplitude: float, period: int) -> np.ndarray:
    if amplitude == 0.0:
        return np.ones(horizon, dtype=np.float64)
    t = np.arange(horizon, dtype=np.float64)
    return 1.0 + amplitude * np.sin(2.0 * np.pi * t / float(period))


def _monthly_step_seasonal(horizon: int, steps: tuple[float, ...]) -> np.ndarray:
    if len(steps) != 12:
        raise ValueError("monthly_steps must have length 12")
    out = np.empty(horizon, dtype=np.float64)
    for t in range(horizon):
        month = min((t * 12) // horizon, 11)
        out[t] = float(steps[month])
    return out


def build_seasonal_curve(cfg: ScenarioConfig) -> np.ndarray:
    """Return length-horizon seasonal multipliers M_seasonal(t)."""
    if cfg.monthly_steps is not None:
        return _monthly_step_seasonal(cfg.horizon_days, cfg.monthly_steps)
    return _sine_seasonal(cfg.horizon_days, cfg.seasonal_amplitude, cfg.seasonal_period)


def build_promo_curve(cfg: ScenarioConfig, rng: np.random.Generator) -> np.ndarray:
    """Build promo/surge multipliers (1.0 on quiet days).

    Fixed ``promo_windows`` are applied first; random surges (if any) layer on top
    via max().
    """
    m = np.ones(cfg.horizon_days, dtype=np.float64)
    h = cfg.horizon_days

    for start, end, mult in cfg.promo_windows:
        s = max(0, int(start))
        e = min(h, int(end))
        if e > s:
            m[s:e] = np.maximum(m[s:e], float(mult))

    if cfg.surge_prob_per_day <= 0.0:
        return m

    t = 0
    while t < h:
        if rng.random() < cfg.surge_prob_per_day:
            mult = float(rng.uniform(cfg.surge_min_mult, cfg.surge_max_mult))
            end = min(t + cfg.surge_duration_days, h)
            m[t:end] = np.maximum(m[t:end], mult)
            t = end
        else:
            t += 1
    return m


def scenario_to_dict(cfg: ScenarioConfig) -> dict[str, Any]:
    """Serialize a scenario for JSON (tuples → lists)."""
    d = asdict(cfg)
    d["dow_multipliers"] = list(cfg.dow_multipliers)
    if cfg.monthly_steps is not None:
        d["monthly_steps"] = list(cfg.monthly_steps)
    d["promo_windows"] = [list(w) for w in cfg.promo_windows]
    return d


def scenario_from_dict(data: dict[str, Any]) -> ScenarioConfig:
    """Deserialize a scenario dict (e.g. from config/bread_demand.json)."""
    monthly = data.get("monthly_steps")
    windows = data.get("promo_windows") or ()
    promo_windows = tuple(
        (int(w[0]), int(w[1]), float(w[2])) for w in windows
    )
    dow = data.get("dow_multipliers", _MILD_DOW)
    return ScenarioConfig(
        name=str(data["name"]),
        dist=data.get("dist", "poisson"),  # type: ignore[arg-type]
        base=float(data["base"]),
        dow_multipliers=tuple(float(x) for x in dow),
        seasonal_amplitude=float(data.get("seasonal_amplitude", 0.0)),
        seasonal_period=int(data.get("seasonal_period", HORIZON_DAYS)),
        monthly_steps=tuple(float(x) for x in monthly) if monthly is not None else None,
        promo_windows=promo_windows,
        surge_prob_per_day=float(data.get("surge_prob_per_day", 0.0)),
        surge_min_mult=float(data.get("surge_min_mult", 3.0)),
        surge_max_mult=float(data.get("surge_max_mult", 5.0)),
        surge_duration_days=int(data.get("surge_duration_days", 3)),
        negbin_r=float(data.get("negbin_r", 2.0)),
        horizon_days=int(data.get("horizon_days", HORIZON_DAYS)),
        description=str(data.get("description", "")),
    )


def save_scenario_json(cfg: ScenarioConfig, path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(scenario_to_dict(cfg), indent=2) + "\n", encoding="utf-8")
    return target


def load_scenario_json(path: Path | str) -> ScenarioConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Scenario JSON must be an object: {path}")
    return scenario_from_dict(data)


# ---------------------------------------------------------------------------
# Named scenario suite (365-day default horizon)
# ---------------------------------------------------------------------------

SCENARIOS: dict[str, ScenarioConfig] = {
    "baseline": ScenarioConfig(
        name="baseline",
        dist="poisson",
        base=12.0,
        dow_multipliers=_MILD_DOW,
        description="Stationary demand with minor day-of-week variance.",
    ),
    "intermittent": ScenarioConfig(
        name="intermittent",
        dist="negbin",
        base=0.35,
        dow_multipliers=(0.70, 0.75, 0.85, 1.00, 1.10, 1.40, 0.90),
        surge_prob_per_day=0.04,
        surge_min_mult=4.0,
        surge_max_mult=8.0,
        surge_duration_days=1,
        negbin_r=0.9,
        description="Low/intermittent: frequent zero-sale days, occasional 1–3 unit spikes.",
    ),
    "seasonal": ScenarioConfig(
        name="seasonal",
        dist="poisson",
        base=12.0,
        dow_multipliers=_MILD_DOW,
        monthly_steps=(
            0.75,
            0.80,
            0.90,
            1.00,
            1.10,
            1.25,
            1.30,
            1.25,
            1.10,
            0.95,
            0.85,
            0.80,
        ),
        description="Monthly step-function seasonal multipliers.",
    ),
    "surge": ScenarioConfig(
        name="surge",
        dist="poisson",
        base=12.0,
        dow_multipliers=_MILD_DOW,
        surge_prob_per_day=0.025,
        surge_min_mult=3.0,
        surge_max_mult=5.0,
        surge_duration_days=3,
        description="Temporary 3×–5× promo / exogenous demand spikes.",
    ),
    "combined": ScenarioConfig(
        name="combined",
        dist="poisson",
        base=12.0,
        dow_multipliers=_VOLATILE_DOW,
        seasonal_amplitude=0.35,
        seasonal_period=HORIZON_DAYS,
        surge_prob_per_day=0.03,
        surge_min_mult=3.0,
        surge_max_mult=5.0,
        surge_duration_days=3,
        description="High volatility: seasonal peaks compounded with random surges.",
    ),
    "bread_retail": ScenarioConfig(
        name="bread_retail",
        dist="poisson",
        base=12.0,
        dow_multipliers=_BREAD_DOW,
        monthly_steps=_BREAD_MONTHLY,
        promo_windows=_BREAD_HOLIDAY_WINDOWS,
        # Occasional circular / local promo on top of holidays (mild).
        surge_prob_per_day=0.015,
        surge_min_mult=1.8,
        surge_max_mult=3.0,
        surge_duration_days=3,
        description=(
            "Literature-calibrated fresh bread: Fri–Sun DOW lift, Jan trough / "
            "Dec holiday seasonality, Easter/Thanksgiving/Christmas promo windows."
        ),
    ),
}


def default_fitted_scenario_path() -> Path:
    from supply_chain.config import PROJECT_ROOT

    return PROJECT_ROOT / "config" / "bread_demand.json"


def fitted_scenario_path(name: str) -> Path:
    """Path for a named fitted scenario JSON under config/."""
    from supply_chain.config import PROJECT_ROOT

    key = name.strip().lower()
    if key == "from_csv":
        return default_fitted_scenario_path()
    return PROJECT_ROOT / "config" / f"bread_demand_{key}.json"


def get_scenario(name: str) -> ScenarioConfig:
    key = name.strip().lower()
    if key in SCENARIOS:
        return SCENARIOS[key]

    # Fitted / imported scenarios: from_csv, store_a, store_b, or bread_demand_<name>.json
    path = fitted_scenario_path(key)
    if path.is_file():
        return load_scenario_json(path)

    known = ", ".join(sorted(list(SCENARIOS) + ["from_csv", "store_a", "store_b"]))
    raise KeyError(
        f"Unknown scenario {name!r}. Choose one of: {known}. "
        f"Missing fitted file: {path}"
    )


__all__ = [
    "HORIZON_DAYS",
    "SCENARIOS",
    "DistName",
    "ScenarioConfig",
    "ScenarioName",
    "build_promo_curve",
    "build_seasonal_curve",
    "default_fitted_scenario_path",
    "fitted_scenario_path",
    "get_scenario",
    "load_scenario_json",
    "save_scenario_json",
    "scenario_from_dict",
    "scenario_to_dict",
]
