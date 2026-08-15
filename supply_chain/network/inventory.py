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


def pipeline_key_for_store(store_id: str) -> str:
    return f"to_{store_id}"


def pipeline_transfer_qty(state: dict[str, Any], store_id: str | None = None) -> int:
    """Transfer pipeline units. If store_id is None, sum all store pipes."""
    from supply_chain.network.models import STORE_IDS

    pipe = state.get("pipeline") or {}
    if store_id is not None:
        batches = pipe.get(pipeline_key_for_store(store_id)) or []
        return int(sum(age_total(batch) for batch in batches))
    total = 0
    for sid in STORE_IDS:
        batches = pipe.get(pipeline_key_for_store(sid)) or []
        total += int(sum(age_total(batch) for batch in batches))
    # Legacy single-store pipe
    legacy = pipe.get("to_store") or []
    if legacy and not any(pipe.get(pipeline_key_for_store(s)) for s in STORE_IDS):
        total += int(sum(age_total(batch) for batch in legacy))
    return total


def pipeline_po_qty(state: dict[str, Any]) -> int:
    pipe = state.get("pipeline", {}).get("to_warehouse") or []
    return int(sum(int(x) for x in pipe))


def system_inventory(state: dict[str, Any]) -> int:
    """All units inside the system boundary (locations + all pipelines)."""
    from supply_chain.network.models import STORE_IDS

    total = 0
    locs = state.get("locations") or {}
    for sid in STORE_IDS:
        loc = locs.get(sid)
        if isinstance(loc, dict):
            total += age_total(loc.get("age") or [])
    # Legacy single store
    if "store" in locs and "store_a" not in locs:
        total += age_total(locs["store"].get("age") or [])
    wh = locs.get("warehouse") or {}
    total += age_total(wh.get("age") or [])
    return total + pipeline_transfer_qty(state) + pipeline_po_qty(state)


def observation_vector(state: dict[str, Any]) -> list[int]:
    """RL observation: store_a age | store_b age | wh age | both xfer pipes | PO."""
    from supply_chain.network.models import STORE_IDS

    out: list[int] = []
    for sid in STORE_IDS:
        out.extend(int(x) for x in state["locations"][sid]["age"])
    out.extend(int(x) for x in state["locations"]["warehouse"]["age"])
    for sid in STORE_IDS:
        for batch in state["pipeline"][pipeline_key_for_store(sid)]:
            out.extend(int(x) for x in batch)
    out.extend(int(x) for x in state["pipeline"]["to_warehouse"])
    return out


def ensure_perishable_state(state: dict[str, Any]) -> dict[str, Any]:
    """Migrate legacy single-store state into dual-store age vectors + pipelines."""
    from supply_chain.network.models import (
        DEMAND_MEAN,
        DEMAND_NETWORK_LABELS,
        DEMAND_SEED,
        PRODUCT_ID,
        PRODUCT_NAME,
        PRODUCT_UNIT,
        PRODUCT_UNIT_PLURAL,
        STORE_IDS,
        STORE_LOW_STOCK,
        STORE_META,
        WAREHOUSE_LOW_STOCK,
        _empty_store_demand,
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

    locs = state.get("locations")
    if not isinstance(locs, dict):
        locs = {}
        state["locations"] = locs

    # Migrate legacy "store" -> store_a
    if "store" in locs and "store_a" not in locs:
        legacy = locs.pop("store")
        legacy["id"] = "store_a"
        legacy["name"] = STORE_META["store_a"]["name"]
        locs["store_a"] = legacy

    for sid in STORE_IDS:
        loc = locs.get(sid)
        if not isinstance(loc, dict):
            loc = {
                "id": sid,
                "name": STORE_META[sid]["name"],
                "age": fresh_age(40),
                "on_hand": 40,
            }
            locs[sid] = loc
        loc["id"] = sid
        loc["name"] = STORE_META[sid]["name"]
        age = loc.get("age")
        if not isinstance(age, list) or len(age) != MAX_SHELF_LIFE:
            qty = int(loc.get("on_hand", 0))
            loc["age"] = fresh_age(qty)
        else:
            loc["age"] = [int(x) for x in age]
        sync_on_hand(loc)

    wh = locs.get("warehouse")
    if not isinstance(wh, dict):
        wh = {"id": "warehouse", "name": "Central Warehouse", "age": fresh_age(300), "on_hand": 300}
        locs["warehouse"] = wh
    age = wh.get("age")
    if not isinstance(age, list) or len(age) != MAX_SHELF_LIFE:
        wh["age"] = fresh_age(int(wh.get("on_hand", 0)))
    else:
        wh["age"] = [int(x) for x in age]
    sync_on_hand(wh)

    pipe = state.get("pipeline")
    if not isinstance(pipe, dict):
        pipe = {}
        state["pipeline"] = pipe

    # Migrate legacy to_store -> to_store_a
    if "to_store" in pipe and "to_store_a" not in pipe:
        pipe["to_store_a"] = pipe.pop("to_store")

    for sid in STORE_IDS:
        key = pipeline_key_for_store(sid)
        to_store = pipe.get(key)
        if (
            not isinstance(to_store, list)
            or len(to_store) != MAX_TRANSFER_LEAD
            or any(not isinstance(b, list) or len(b) != MAX_SHELF_LIFE for b in to_store)
        ):
            pipe[key] = empty_transfer_pipeline()
        else:
            pipe[key] = [[int(x) for x in batch] for batch in to_store]

    to_wh = pipe.get("to_warehouse")
    if not isinstance(to_wh, list) or len(to_wh) != lead_po:
        pipe["to_warehouse"] = zeros_i(lead_po)
    else:
        pipe["to_warehouse"] = [int(x) for x in to_wh]

    # Demand: nested per-store
    demand = state.get("demand")
    if not isinstance(demand, dict):
        demand = {}
        state["demand"] = demand
    stores_dem = demand.get("stores")
    if not isinstance(stores_dem, dict):
        stores_dem = {}
        # Lift legacy flat demand onto store_a
        legacy_flat = {
            k: demand[k]
            for k in (
                "scenario",
                "seed",
                "mean",
                "last_lambda",
                "last_demand",
                "last_sold",
                "last_unmet",
                "history",
            )
            if k in demand
        }
        demand["stores"] = stores_dem
        if legacy_flat:
            stores_dem["store_a"] = {**_empty_store_demand("store_a"), **legacy_flat}
            stores_dem["store_a"]["scenario"] = "store_a"
    for sid in STORE_IDS:
        if sid not in stores_dem or not isinstance(stores_dem[sid], dict):
            stores_dem[sid] = _empty_store_demand(sid)
        else:
            base = _empty_store_demand(sid)
            base.update(stores_dem[sid])
            base["scenario"] = STORE_META[sid]["scenario"]
            base["label"] = DEMAND_NETWORK_LABELS[sid]
            base.setdefault("mean", DEMAND_MEAN)
            base.setdefault("seed", DEMAND_SEED)
            stores_dem[sid] = base
    demand["stores"] = stores_dem
    demand.setdefault("last_demand", 0)
    demand.setdefault("last_sold", 0)
    demand.setdefault("last_unmet", 0)

    thresholds = state.get("low_stock_threshold")
    if not isinstance(thresholds, dict):
        thresholds = {}
        state["low_stock_threshold"] = thresholds
    if "store" in thresholds and "store_a" not in thresholds:
        thresholds["store_a"] = thresholds.pop("store")
    for sid in STORE_IDS:
        thresholds.setdefault(sid, STORE_LOW_STOCK)
    thresholds.setdefault("warehouse", WAREHOUSE_LOW_STOCK)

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
