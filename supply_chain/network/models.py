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
# Mean daily customer demand at the store (loaves). Poisson each Advance day.
DEMAND_MEAN = 12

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


def seed_state() -> dict[str, Any]:
    store_qty = 40
    wh_qty = 200
    return {
        "day": 0,
        "product": {
            "id": PRODUCT_ID,
            "name": PRODUCT_NAME,
            "unit": PRODUCT_UNIT,
            "unit_plural": PRODUCT_UNIT_PLURAL,
        },
        "locations": {
            "store": {
                "id": "store",
                "name": "Main Store",
                "age": fresh_age(store_qty),
                "on_hand": store_qty,
            },
            "warehouse": {
                "id": "warehouse",
                "name": "Central Warehouse",
                "age": fresh_age(wh_qty),
                "on_hand": wh_qty,
            },
        },
        "supplier": {
            "id": "bakery_supplier",
            "name": "Local Bakery Co.",
            "lead_time_days": MAX_PO_LEAD,
            # null = unlimited order size (no daily capacity cap)
            "capacity_per_day": None,
        },
        "pipeline": {
            # 2D: [transit_day][remaining_life] — age-preserving transfers
            "to_store": empty_transfer_pipeline(),
            # 1D: [transit_day] — supplier always ships fresh
            "to_warehouse": zeros_i(MAX_PO_LEAD),
        },
        "demand": {
            "mean": DEMAND_MEAN,
            "last_demand": 0,
            "last_sold": 0,
            "last_unmet": 0,
            "history": [],
        },
        "agent": {
            "enabled": True,
            "mode": "ss",
            "store_target": 35,
            "warehouse_target": 45,
            "store_s": 25,
            "store_S": 35,
            "warehouse_s": 25,
            "warehouse_S": 45,
            "_baseline_applied": True,
            "last_actions": [],
        },
        "orders": [],
        "events": [
            {
                "day": 0,
                "message": (
                    f"Network seeded: {PRODUCT_NAME.lower()} ({PRODUCT_UNIT_PLURAL}) "
                    "at Main Store (40) and "
                    f"Central Warehouse (200), shelf life {MAX_SHELF_LIFE}d. "
                    f"Daily demand ~Poisson({DEMAND_MEAN}). "
                    "Baseline policy: tuned (s,S) store(25,35) warehouse(25,45); "
                    "no supplier order limit."
                ),
            }
        ],
        "next_order_id": 1,
        "low_stock_threshold": {
            "store": STORE_LOW_STOCK,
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
