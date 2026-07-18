"""Typed helpers and validation for the tiny network state."""

from __future__ import annotations

from typing import Any, Literal

OrderType = Literal["TRANSFER", "PO"]
OrderStatus = Literal["pending", "in_transit", "received", "cancelled"]

TRANSFER_LEAD_TIME_DAYS = 1
STORE_LOW_STOCK = 20
WAREHOUSE_LOW_STOCK = 50
# Mean daily customer demand at the store (dozen). Poisson each Advance day.
DEMAND_MEAN = 12

# Network economics (per dozen unless noted). Delivery charged when a shipment ships.
UNIT_PRICE = 20.0
UNIT_PROCUREMENT = 10.0
HOLDING_PER_DOZEN_DAY = 0.50
STOCKOUT_PENALTY = 10.0
TRANSFER_DELIVERY_FIXED = 5.0  # warehouse -> store, per shipment
TRANSFER_DELIVERY_PER_DOZEN = 0.25
PO_DELIVERY_FIXED = 15.0  # supplier -> warehouse, per shipment
PO_DELIVERY_PER_DOZEN = 0.50


class NetworkError(ValueError):
    """User-facing validation / business-rule error."""


def seed_state() -> dict[str, Any]:
    return {
        "day": 0,
        "product": {
            "id": "eggs",
            "name": "Eggs",
            "unit": "dozen",
        },
        "locations": {
            "store": {
                "id": "store",
                "name": "Main Store",
                "on_hand": 40,
            },
            "warehouse": {
                "id": "warehouse",
                "name": "Central Warehouse",
                "on_hand": 200,
            },
        },
        "supplier": {
            "id": "egg_supplier",
            "name": "Egg Supplier Co.",
            "lead_time_days": 3,
            # null = unlimited order size (no daily capacity cap)
            "capacity_per_day": None,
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
            "store_target": 25,
            "warehouse_target": 80,
            "store_s": 15,
            "store_S": 25,
            "warehouse_s": 40,
            "warehouse_S": 80,
            "_baseline_applied": True,
            "last_actions": [],
        },
        "orders": [],
        "events": [
            {
                "day": 0,
                "message": (
                    "Network seeded: eggs (dozen) at Main Store (40) and "
                    f"Central Warehouse (200). Daily demand ~Poisson({DEMAND_MEAN}). "
                    "Baseline policy: tuned (s,S) store(15,25) warehouse(40,80); "
                    "no supplier order limit."
                ),
            }
        ],
        "next_order_id": 1,
        "low_stock_threshold": {
            "store": STORE_LOW_STOCK,
            "warehouse": WAREHOUSE_LOW_STOCK,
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
