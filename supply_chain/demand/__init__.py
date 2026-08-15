"""Non-stationary demand scenarios and supplier delivery uncertainty.

Public surface:

- ``DemandScenarioEngine`` — day-t integer demand via rate-scaled Poisson / NegBin
- ``SCENARIOS`` / ``get_scenario`` — named 365-day test configurations
- ``Supplier`` — late / partial fulfillment sampler

CSV fitting lives in ``supply_chain.demand.fit`` (``python -m supply_chain.demand.fit``).
"""

from __future__ import annotations

from supply_chain.demand.engine import DemandDraw, DemandScenarioEngine, list_scenarios
from supply_chain.demand.scenarios import (
    HORIZON_DAYS,
    SCENARIOS,
    ScenarioConfig,
    default_fitted_scenario_path,
    get_scenario,
    load_scenario_json,
    save_scenario_json,
)
from supply_chain.demand.supplier import DeliveryResult, Supplier, SupplierConfig

__all__ = [
    "HORIZON_DAYS",
    "SCENARIOS",
    "DeliveryResult",
    "DemandDraw",
    "DemandScenarioEngine",
    "ScenarioConfig",
    "Supplier",
    "SupplierConfig",
    "default_fitted_scenario_path",
    "get_scenario",
    "list_scenarios",
    "load_scenario_json",
    "save_scenario_json",
]
