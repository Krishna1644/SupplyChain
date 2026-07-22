"""Fixed-length age vectors and pipelines for perishable bread inventory."""

from __future__ import annotations

from typing import Any

MAX_SHELF_LIFE = 7
MAX_PO_LEAD = 3
MAX_TRANSFER_LEAD = 1
WASTE_PENALTY = 10.0


def zeros_i(n: int) -> list[int]:
    return [0] * n


def fresh_age(qty: int, shelf_life: int = MAX_SHELF_LIFE) -> list[int]:
    age = zeros_i(shelf_life)
    if qty > 0:
        age[-1] = int(qty)
    return age


def age_total(age: list[int]) -> int:
    return int(sum(int(x) for x in age))


def shift_left(vec: list[int]) -> list[int]:
    if not vec:
        return []
    return [int(x) for x in vec[1:]] + [0]


def fifo_take(age: list[int], qty: int) -> tuple[list[int], int, list[int]]:
    """Remove up to qty from oldest buckets. Returns (new_age, taken, taken_dist)."""
    need = int(qty)
    out = [int(x) for x in age]
    taken_dist = zeros_i(len(out))
    taken = 0
    for k in range(len(out)):
        if need <= 0:
            break
        use = min(out[k], need)
        out[k] -= use
        taken_dist[k] = use
        need -= use
        taken += use
    return out, taken, taken_dist


def fifo_add_fresh(age: list[int], qty: int) -> list[int]:
    out = [int(x) for x in age]
    if qty > 0:
        out[-1] += int(qty)
    return out


def add_age_vectors(a: list[int], b: list[int]) -> list[int]:
    n = max(len(a), len(b))
    out = zeros_i(n)
    for i in range(n):
        out[i] = (int(a[i]) if i < len(a) else 0) + (int(b[i]) if i < len(b) else 0)
    return out


def empty_transfer_pipeline(
    lead: int = MAX_TRANSFER_LEAD, shelf_life: int = MAX_SHELF_LIFE
) -> list[list[int]]:
    return [zeros_i(shelf_life) for _ in range(lead)]


def shift_transit_2d(pipe2d: list[list[int]]) -> tuple[list[list[int]], int]:
    """Advance a 2D transfer pipeline one day.

    Outer index = days until arrival; inner = remaining shelf life.
    Units that age past life while on the truck are returned as transit_waste.
    """
    if not pipe2d:
        return [], 0
    shelf = len(pipe2d[0])
    transit_waste = 0
    aged: list[list[int]] = []
    for batch in pipe2d:
        b = [int(x) for x in batch]
        if len(b) < shelf:
            b = b + [0] * (shelf - len(b))
        transit_waste += int(b[0])
        aged.append(b[1:] + [0])
    new_pipe = aged[1:] + [zeros_i(shelf)]
    return new_pipe, transit_waste


def sync_on_hand(loc: dict[str, Any]) -> int:
    total = age_total(loc.get("age") or [])
    loc["on_hand"] = total
    return total


def pipeline_transfer_qty(state: dict[str, Any]) -> int:
    pipe = state.get("pipeline", {}).get("to_store") or []
    return int(sum(age_total(batch) for batch in pipe))


def pipeline_po_qty(state: dict[str, Any]) -> int:
    pipe = state.get("pipeline", {}).get("to_warehouse") or []
    return int(sum(int(x) for x in pipe))


def system_inventory(state: dict[str, Any]) -> int:
    """All units inside the system boundary (locations + both pipelines)."""
    store = age_total(state["locations"]["store"].get("age") or [])
    wh = age_total(state["locations"]["warehouse"].get("age") or [])
    return store + wh + pipeline_transfer_qty(state) + pipeline_po_qty(state)


def observation_vector(state: dict[str, Any]) -> list[int]:
    """Fixed-length RL observation: store age | wh age | flat to_store | to_warehouse."""
    store = [int(x) for x in state["locations"]["store"]["age"]]
    wh = [int(x) for x in state["locations"]["warehouse"]["age"]]
    flat_xfer: list[int] = []
    for batch in state["pipeline"]["to_store"]:
        flat_xfer.extend(int(x) for x in batch)
    po = [int(x) for x in state["pipeline"]["to_warehouse"]]
    return store + wh + flat_xfer + po


def ensure_perishable_state(state: dict[str, Any]) -> dict[str, Any]:
    """Migrate legacy scalar on_hand state into age vectors + pipelines."""
    from supply_chain.network.models import (
        PRODUCT_ID,
        PRODUCT_NAME,
        PRODUCT_UNIT,
        PRODUCT_UNIT_PLURAL,
    )

    product = state.get("product")
    if not isinstance(product, dict):
        product = {}
        state["product"] = product
    product["id"] = PRODUCT_ID
    product["name"] = PRODUCT_NAME
    product["unit"] = PRODUCT_UNIT
    product["unit_plural"] = PRODUCT_UNIT_PLURAL

    supplier = state.get("supplier")
    if isinstance(supplier, dict):
        supplier["id"] = "bakery_supplier"
        supplier["name"] = "Local Bakery Co."

    lead_po = int(state.get("supplier", {}).get("lead_time_days", MAX_PO_LEAD))
    lead_po = max(lead_po, MAX_PO_LEAD)

    for loc_id, loc in state["locations"].items():
        age = loc.get("age")
        if not isinstance(age, list) or len(age) != MAX_SHELF_LIFE:
            qty = int(loc.get("on_hand", 0))
            loc["age"] = fresh_age(qty)
        else:
            loc["age"] = [int(x) for x in age]
        sync_on_hand(loc)

    pipe = state.get("pipeline")
    if not isinstance(pipe, dict):
        pipe = {}
        state["pipeline"] = pipe

    to_store = pipe.get("to_store")
    if (
        not isinstance(to_store, list)
        or len(to_store) != MAX_TRANSFER_LEAD
        or any(not isinstance(b, list) or len(b) != MAX_SHELF_LIFE for b in to_store)
    ):
        pipe["to_store"] = empty_transfer_pipeline()
    else:
        pipe["to_store"] = [[int(x) for x in batch] for batch in to_store]

    to_wh = pipe.get("to_warehouse")
    if not isinstance(to_wh, list) or len(to_wh) != lead_po:
        # Preserve quantities if length differs by rebuilding empty then
        # leaving reconstruction to callers; default empty fixed length.
        pipe["to_warehouse"] = zeros_i(lead_po)
    else:
        pipe["to_warehouse"] = [int(x) for x in to_wh]

    econ = state.get("economics_day")
    if not isinstance(econ, dict):
        state["economics_day"] = {
            "holding": 0.0,
            "waste_qty": 0,
            "waste_cost": 0.0,
            "waste_store": 0,
            "waste_warehouse": 0,
            "waste_transit": 0,
        }
    return state
