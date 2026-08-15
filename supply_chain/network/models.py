"""Typed helpers and validation for the tiny network state."""

from __future__ import annotations

from typing import Any, Literal

from supply_chain.network.inventory import (
    MAX_PO_LEAD,
    MAX_SHELF_LIFE,
    MAX_TRANSFER_LEAD,
    WASTE_PENALTY,
    empty_transfer_pipeline,
    fresh_age,
    zeros_i,
)

OrderType = Literal["TRANSFER", "PO"]
OrderStatus = Literal["pending", "in_transit", "received", "cancelled"]

TRANSFER_LEAD_TIME_DAYS = MAX_TRANSFER_LEAD
STORE_LOW_STOCK = 20
WAREHOUSE_LOW_STOCK = 50
# Default demand scenario base rate (loaves/day) per store. See supply_chain.demand.
DEMAND_MEAN = 12
DEMAND_SEED = 42
# Two retail stores sharing one warehouse (Favorita-fitted demand per site).
STORE_IDS: tuple[str, ...] = ("store_a", "store_b")
STORE_META: dict[str, dict[str, str]] = {
    "store_a": {
        "name": "Store A (Quito)",
        "scenario": "store_a",
        "label": "Favorita #44 Quito",
    },
    "store_b": {
        "name": "Store B (Santo Domingo)",
        "scenario": "store_b",
        "label": "Favorita #5 Santo Domingo",
    },
}
# Back-compat aliases (network no longer toggles a single global scenario).
DEMAND_SCENARIO = "store_a"
DEMAND_NETWORK_SCENARIOS = STORE_IDS
DEMAND_NETWORK_LABELS = {
    sid: f"{STORE_META[sid]['name']} - {STORE_META[sid]['label']}" for sid in STORE_IDS
}

PRODUCT_ID = "bread"
PRODUCT_NAME = "Bread"
PRODUCT_UNIT = "loaf"
PRODUCT_UNIT_PLURAL = "loaves"

# Network economics (per loaf unless noted). Delivery charged when a shipment ships.
UNIT_PRICE = 20.0
UNIT_PROCUREMENT = 10.0
HOLDING_PER_UNIT_DAY = 0.50
HOLDING_PER_DOZEN_DAY = HOLDING_PER_UNIT_DAY  # back-compat alias
STOCKOUT_PENALTY = 10.0
TRANSFER_DELIVERY_FIXED = 5.0  # warehouse -> store, per shipment
TRANSFER_DELIVERY_PER_UNIT = 0.25
TRANSFER_DELIVERY_PER_DOZEN = TRANSFER_DELIVERY_PER_UNIT  # back-compat alias
PO_DELIVERY_FIXED = 15.0  # supplier -> warehouse, per shipment
PO_DELIVERY_PER_UNIT = 0.50
PO_DELIVERY_PER_DOZEN = PO_DELIVERY_PER_UNIT  # back-compat alias

__all__ = [
    "DEMAND_MEAN",
    "DEMAND_NETWORK_LABELS",
    "DEMAND_NETWORK_SCENARIOS",
    "DEMAND_SCENARIO",
    "DEMAND_SEED",
    "STORE_IDS",
    "STORE_META",
    "HOLDING_PER_DOZEN_DAY",
    "HOLDING_PER_UNIT_DAY",
    "MAX_PO_LEAD",
    "MAX_SHELF_LIFE",
    "MAX_TRANSFER_LEAD",
    "NetworkError",
    "PO_DELIVERY_FIXED",
    "PO_DELIVERY_PER_DOZEN",
    "PO_DELIVERY_PER_UNIT",
    "PRODUCT_ID",
    "PRODUCT_NAME",
    "PRODUCT_UNIT",
    "PRODUCT_UNIT_PLURAL",
    "STOCKOUT_PENALTY",
    "STORE_LOW_STOCK",
    "TRANSFER_DELIVERY_FIXED",
    "TRANSFER_DELIVERY_PER_DOZEN",
    "TRANSFER_DELIVERY_PER_UNIT",
    "TRANSFER_LEAD_TIME_DAYS",
    "UNIT_PRICE",
    "UNIT_PROCUREMENT",
    "WAREHOUSE_LOW_STOCK",
    "WASTE_PENALTY",
    "qty_label",
    "require_positive_int",
    "seed_state",
]


def qty_label(qty: int | float) -> str:
    """Format a quantity with the product unit (e.g. '1 loaf', '12 loaves')."""
    n = int(qty)
    unit = PRODUCT_UNIT if n == 1 else PRODUCT_UNIT_PLURAL
    return f"{n} {unit}"


class NetworkError(ValueError):
    """User-facing validation / business-rule error."""


def _empty_store_demand(store_id: str) -> dict[str, Any]:
    meta = STORE_META[store_id]
    return {
        "scenario": meta["scenario"],
        "seed": DEMAND_SEED,
        "mean": DEMAND_MEAN,
        "last_lambda": 0.0,
        "last_demand": 0,
        "last_sold": 0,
        "last_unmet": 0,
        "history": [],
        "label": DEMAND_NETWORK_LABELS[store_id],
    }


def seed_state() -> dict[str, Any]:
    store_qty = 40
    wh_qty = 300  # shared WH serving two stores
    locations: dict[str, Any] = {}
    for sid in STORE_IDS:
        locations[sid] = {
            "id": sid,
            "name": STORE_META[sid]["name"],
            "age": fresh_age(store_qty),
            "on_hand": store_qty,
        }
    locations["warehouse"] = {
        "id": "warehouse",
        "name": "Central Warehouse",
        "age": fresh_age(wh_qty),
        "on_hand": wh_qty,
    }
    pipeline: dict[str, Any] = {
        "to_warehouse": zeros_i(MAX_PO_LEAD),
    }
    for sid in STORE_IDS:
        pipeline[f"to_{sid}"] = empty_transfer_pipeline()

    demand_stores = {sid: _empty_store_demand(sid) for sid in STORE_IDS}
    return {
        "day": 0,
        "product": {
            "id": PRODUCT_ID,
            "name": PRODUCT_NAME,
            "unit": PRODUCT_UNIT,
            "unit_plural": PRODUCT_UNIT_PLURAL,
        },
        "locations": locations,
        "supplier": {
            "id": "bakery_supplier",
            "name": "Local Bakery Co.",
            "lead_time_days": MAX_PO_LEAD,
            "capacity_per_day": None,
        },
        "pipeline": pipeline,
        "demand": {
            "stores": demand_stores,
            # Network aggregates (sum across stores) for bench / Master KPIs
            "last_demand": 0,
            "last_sold": 0,
            "last_unmet": 0,
        },
        "agent": {
            "enabled": True,
            "mode": "ss",
            "store_target": 35,
            "warehouse_target": 90,
            "store_s": 25,
            "store_S": 35,
            "warehouse_s": 50,
            "warehouse_S": 90,
            "_baseline_applied": True,
            "last_actions": [],
        },
        "orders": [],
        "events": [
            {
                "day": 0,
                "message": (
                    f"Network seeded: 2 stores -> 1 warehouse -> 1 supplier. "
                    f"{STORE_META['store_a']['name']} and {STORE_META['store_b']['name']} "
                    f"({store_qty} {PRODUCT_UNIT_PLURAL} each), warehouse {wh_qty}, "
                    f"shelf life {MAX_SHELF_LIFE}d. "
                    "Per-store Favorita demand (store_a / store_b). "
                    "Baseline (s,S): each store(25,35), shared warehouse(50,90)."
                ),
            }
        ],
        "next_order_id": 1,
        "low_stock_threshold": {
            **{sid: STORE_LOW_STOCK for sid in STORE_IDS},
            "warehouse": WAREHOUSE_LOW_STOCK,
        },
        "economics_day": {
            "holding": 0.0,
            "waste_qty": 0,
            "waste_cost": 0.0,
            "waste_store": 0,
            "waste_warehouse": 0,
            "waste_transit": 0,
        },
    }


def require_positive_int(qty: Any, field: str = "qty") -> int:
    try:
        value = int(qty)
    except (TypeError, ValueError) as exc:
        raise NetworkError(f"{field} must be an integer") from exc
    if value <= 0:
        raise NetworkError(f"{field} must be > 0")
    return value
