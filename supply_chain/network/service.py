"""Mutations for the tiny bread network (shared source of truth)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from supply_chain.network.agent import ensure_agent, run_replenish
from supply_chain.network.inventory import (
    MAX_SHELF_LIFE,
    WASTE_PENALTY,
    add_age_vectors,
    age_total,
    ensure_perishable_state,
    fifo_add_fresh,
    fifo_take,
    pipeline_po_qty,
    pipeline_transfer_qty,
    shift_left,
    shift_transit_2d,
    sync_on_hand,
    system_inventory,
    zeros_i,
)
from supply_chain.network.models import (
    DEMAND_MEAN,
    HOLDING_PER_UNIT_DAY,
    PRODUCT_NAME,
    TRANSFER_LEAD_TIME_DAYS,
    NetworkError,
    qty_label,
    require_positive_int,
    seed_state,
)
from supply_chain.network.state import load_state, reset_state, save_state


class NetworkService:
    def __init__(self, path: Path | None = None, *, in_memory: bool = False) -> None:
        self.path = path
        self.quiet = False
        self._mem: dict[str, Any] | None = seed_state() if in_memory else None

    def _load(self) -> dict[str, Any]:
        if self._mem is not None:
            return ensure_perishable_state(self._mem)
        return ensure_perishable_state(load_state(self.path))

    def _save(self, state: dict[str, Any]) -> None:
        ensure_perishable_state(state)
        if self._mem is not None:
            self._mem = state
            return
        save_state(state, self.path)

    def snapshot(self) -> dict[str, Any]:
        return self._enrich(self._load())

    def reset(self) -> dict[str, Any]:
        if self._mem is not None:
            self._mem = seed_state()
            return self._enrich(self._mem)
        state = reset_state(self.path)
        return self._enrich(state)

    def sell(self, qty: Any) -> dict[str, Any]:
        qty = require_positive_int(qty)
        state = self._load()
        store = state["locations"]["store"]
        new_age, taken, _ = fifo_take(store["age"], qty)
        if taken < qty:
            raise NetworkError(
                f"Cannot sell {qty}: store only has "
                f"{qty_label(age_total(store['age']))} on hand"
            )
        store["age"] = new_age
        sync_on_hand(store)
        self._event(
            state,
            f"Store sold {qty_label(qty)} of {PRODUCT_NAME.lower()} "
            f"(on-hand now {store['on_hand']}).",
        )
        self._save(state)
        return self._enrich(state)

    def request_transfer(self, qty: Any) -> dict[str, Any]:
        qty = require_positive_int(qty)
        state = self._load()
        order = self._new_order(
            state,
            order_type="TRANSFER",
            qty=qty,
            source="warehouse",
            destination="store",
            status="pending",
            eta_days=None,
        )
        state["orders"].append(order)
        self._event(
            state,
            f"Store requested transfer {order['id']}: {qty_label(qty)} from warehouse.",
        )
        self._save(state)
        return self._enrich(state)

    def fulfill_transfer(self, order_id: str) -> dict[str, Any]:
        state = self._load()
        order = self._find_order(state, order_id)
        if order["type"] != "TRANSFER":
            raise NetworkError(f"{order_id} is not a transfer order")
        if order["status"] != "pending":
            raise NetworkError(f"{order_id} is {order['status']}, expected pending")

        warehouse = state["locations"]["warehouse"]
        qty = int(order["qty"])
        new_age, taken, taken_dist = fifo_take(warehouse["age"], qty)
        if taken < qty:
            raise NetworkError(
                f"Cannot fulfill {order_id}: warehouse only has "
                f"{qty_label(age_total(warehouse['age']))}"
            )
        warehouse["age"] = new_age
        sync_on_hand(warehouse)
        self._enter_transfer_pipeline(state, taken_dist)
        order["status"] = "in_transit"
        order["eta_days"] = TRANSFER_LEAD_TIME_DAYS
        order["age_dist"] = taken_dist
        order["updated_day"] = state["day"]
        self._event(
            state,
            f"Warehouse fulfilled {order_id}: {qty_label(qty)} in transit to store "
            f"(ETA {order['eta_days']} day(s)).",
        )
        self._save(state)
        return self._enrich(state)

    def order_supplier(self, qty: Any) -> dict[str, Any]:
        qty = require_positive_int(qty)
        state = self._load()
        lead = int(state["supplier"]["lead_time_days"])
        order = self._new_order(
            state,
            order_type="PO",
            qty=qty,
            source="supplier",
            destination="warehouse",
            status="in_transit",
            eta_days=lead,
        )
        state["orders"].append(order)
        self._enter_po_pipeline(state, qty, lead)
        self._event(
            state,
            f"PO {order['id']} placed with {state['supplier']['name']}: "
            f"{qty_label(qty)} (ETA {lead} day(s), no order limit).",
        )
        self._save(state)
        return self._enrich(state)

    def receive(self, order_id: str) -> dict[str, Any]:
        state = self._load()
        order = self._find_order(state, order_id)
        if order["status"] != "in_transit":
            raise NetworkError(f"{order_id} is {order['status']}, expected in_transit")
        eta = order.get("eta_days")
        if eta is not None and int(eta) > 0:
            raise NetworkError(f"{order_id} still in transit (ETA {eta} day(s))")
        self._receive_order_manual(state, order)
        self._save(state)
        return self._enrich(state)

    def set_agent_enabled(self, enabled: bool) -> dict[str, Any]:
        state = self._load()
        agent = ensure_agent(state)
        agent["enabled"] = bool(enabled)
        self._event(
            state,
            f"[Agent] Auto-replenish {'enabled' if agent['enabled'] else 'disabled'}.",
        )
        self._save(state)
        return self._enrich(state)

    def run_agent(self, *, force: bool = True) -> dict[str, Any]:
        """Run replenish rules now (force=True ignores enabled flag)."""
        state = self._load()
        ensure_agent(state)
        actions = run_replenish(
            state,
            new_order=self._new_order,
            event=self._event,
            force=force,
        )
        if not actions:
            self._event(state, "[Agent] Skipped (disabled). Enable on Master to run.")
        self._save(state)
        return self._enrich(state)

    def advance_day(
        self,
        rng: np.random.Generator | None = None,
        *,
        enrich: bool = True,
    ) -> dict[str, Any]:
        state = self._load()
        state["day"] = int(state["day"]) + 1
        ensure_agent(state)
        rng = rng if rng is not None else np.random.default_rng()

        store = state["locations"]["store"]
        warehouse = state["locations"]["warehouse"]
        pipe_s = state["pipeline"]["to_store"]
        pipe_w = state["pipeline"]["to_warehouse"]

        # --- 1. Receive arrivals (due today = index 0) ---
        arrived: list[str] = []
        recv_store = [int(x) for x in pipe_s[0]]
        recv_wh = int(pipe_w[0])
        pipe_s[0] = zeros_i(MAX_SHELF_LIFE)
        pipe_w[0] = 0

        store["age"] = add_age_vectors(store["age"], recv_store)
        warehouse["age"] = fifo_add_fresh(warehouse["age"], recv_wh)
        sync_on_hand(store)
        sync_on_hand(warehouse)

        for order in state["orders"]:
            if order["status"] != "in_transit":
                continue
            eta = order.get("eta_days")
            if eta is None:
                continue
            order["eta_days"] = int(eta) - 1
            order["updated_day"] = state["day"]
            if order["eta_days"] <= 0:
                order["eta_days"] = 0
                order["status"] = "received"
                arrived.append(order["id"])

        # --- 2. Fulfill demand (FIFO; same-day-expiry still sellable) ---
        demand_info = self._apply_daily_demand(state, rng=rng)

        # --- 3. Spoil expired leftovers at age[0] ---
        waste_store = int(store["age"][0])
        waste_wh = int(warehouse["age"][0])
        store["age"][0] = 0
        warehouse["age"][0] = 0

        # --- 4. Advance time (shift age + pipelines) ---
        store["age"] = shift_left(store["age"])
        warehouse["age"] = shift_left(warehouse["age"])
        new_pipe_s, waste_transit = shift_transit_2d(pipe_s)
        state["pipeline"]["to_store"] = new_pipe_s
        state["pipeline"]["to_warehouse"] = shift_left(pipe_w)
        sync_on_hand(store)
        sync_on_hand(warehouse)

        # --- 5. Holding + waste (end-of-day on-hand after spoil+shift) ---
        waste_qty = waste_store + waste_wh + waste_transit
        holding = HOLDING_PER_UNIT_DAY * (store["on_hand"] + warehouse["on_hand"])
        waste_cost = WASTE_PENALTY * waste_qty
        state["economics_day"] = {
            "holding": float(holding),
            "waste_qty": int(waste_qty),
            "waste_cost": float(waste_cost),
            "waste_store": int(waste_store),
            "waste_warehouse": int(waste_wh),
            "waste_transit": int(waste_transit),
        }

        # --- 6. Agent (writes into pipelines; goods already aged today) ---
        agent_actions = run_replenish(
            state,
            new_order=self._new_order,
            event=self._event,
            force=False,
        )

        if not self.quiet:
            msg = f"Advanced to day {state['day']}."
            if arrived:
                msg += " Arrived: " + ", ".join(arrived) + "."
            msg += (
                f" Demand {qty_label(demand_info['demand'])}"
                f" (sold {demand_info['sold']}, unmet {demand_info['unmet']})."
            )
            if waste_qty:
                msg += f" Waste {qty_label(waste_qty)}."
            if ensure_agent(state).get("enabled", True):
                msg += f" Agent: {len(agent_actions)} action(s)."
            else:
                msg += " Agent: off."
            self._event(state, msg)

        self._save(state)
        return self._enrich(state) if enrich else state

    def _enter_transfer_pipeline(self, state: dict[str, Any], age_dist: list[int]) -> None:
        lead = TRANSFER_LEAD_TIME_DAYS
        idx = max(0, lead - 1)
        pipe = state["pipeline"]["to_store"]
        while len(pipe) <= idx:
            pipe.append(zeros_i(MAX_SHELF_LIFE))
        pipe[idx] = add_age_vectors(pipe[idx], age_dist)

    def _enter_po_pipeline(self, state: dict[str, Any], qty: int, lead: int) -> None:
        idx = max(0, int(lead) - 1)
        pipe = state["pipeline"]["to_warehouse"]
        while len(pipe) <= idx:
            pipe.append(0)
        pipe[idx] = int(pipe[idx]) + int(qty)

    def _ensure_demand(self, state: dict[str, Any]) -> dict[str, Any]:
        demand = state.get("demand")
        if not isinstance(demand, dict):
            demand = {}
            state["demand"] = demand
        demand.setdefault("mean", DEMAND_MEAN)
        demand.setdefault("last_demand", 0)
        demand.setdefault("last_sold", 0)
        demand.setdefault("last_unmet", 0)
        demand.setdefault("history", [])
        return demand

    def _apply_daily_demand(
        self, state: dict[str, Any], rng: np.random.Generator | None = None
    ) -> dict[str, int]:
        demand_cfg = self._ensure_demand(state)
        mean = float(demand_cfg.get("mean", DEMAND_MEAN))
        rng = rng if rng is not None else np.random.default_rng()
        demanded = int(rng.poisson(mean))
        store = state["locations"]["store"]
        new_age, sold, _ = fifo_take(store["age"], demanded)
        store["age"] = new_age
        sync_on_hand(store)
        unmet = demanded - sold
        record = {
            "day": state["day"],
            "demand": demanded,
            "sold": sold,
            "unmet": unmet,
            "on_hand_after": store["on_hand"],
        }
        demand_cfg["last_demand"] = demanded
        demand_cfg["last_sold"] = sold
        demand_cfg["last_unmet"] = unmet
        history = list(demand_cfg.get("history") or [])
        history.insert(0, record)
        demand_cfg["history"] = history[:60]
        return {"demand": demanded, "sold": sold, "unmet": unmet}

    def _receive_order_manual(self, state: dict[str, Any], order: dict[str, Any]) -> None:
        """Dashboard/manual receive when eta already 0; pulls from pipeline slot 0."""
        dest = order["destination"]
        qty = int(order["qty"])
        if order["type"] == "TRANSFER":
            dist = order.get("age_dist")
            if isinstance(dist, list) and age_total(dist) == qty:
                taken = [int(x) for x in dist]
            else:
                taken = [int(x) for x in state["pipeline"]["to_store"][0]]
                if age_total(taken) < qty:
                    # Fall back: consume FIFO from pipeline slot
                    new_slot, got, taken = fifo_take(state["pipeline"]["to_store"][0], qty)
                    state["pipeline"]["to_store"][0] = new_slot
                    if got < qty:
                        raise NetworkError(
                            f"Cannot receive {order['id']}: pipeline short {qty - got}"
                        )
                else:
                    # Remove matching mass from slot 0 via FIFO
                    new_slot, _, taken = fifo_take(state["pipeline"]["to_store"][0], qty)
                    state["pipeline"]["to_store"][0] = new_slot
                order["age_dist"] = taken
            state["locations"][dest]["age"] = add_age_vectors(
                state["locations"][dest]["age"], taken
            )
        else:
            if int(state["pipeline"]["to_warehouse"][0]) < qty:
                raise NetworkError(
                    f"Cannot receive {order['id']}: PO pipeline short"
                )
            state["pipeline"]["to_warehouse"][0] = (
                int(state["pipeline"]["to_warehouse"][0]) - qty
            )
            state["locations"][dest]["age"] = fifo_add_fresh(
                state["locations"][dest]["age"], qty
            )
        sync_on_hand(state["locations"][dest])
        order["status"] = "received"
        order["eta_days"] = 0
        order["updated_day"] = state["day"]
        self._event(
            state,
            f"Received {order['id']}: {qty_label(qty)} into "
            f"{state['locations'][dest]['name']} "
            f"(on-hand {state['locations'][dest]['on_hand']}).",
        )

    def _new_order(
        self,
        state: dict[str, Any],
        *,
        order_type: str,
        qty: int,
        source: str,
        destination: str,
        status: str,
        eta_days: int | None,
        age_dist: list[int] | None = None,
    ) -> dict[str, Any]:
        oid = int(state["next_order_id"])
        state["next_order_id"] = oid + 1
        order: dict[str, Any] = {
            "id": f"ORD-{oid}",
            "type": order_type,
            "status": status,
            "qty": qty,
            "source": source,
            "destination": destination,
            "eta_days": eta_days,
            "created_day": state["day"],
            "updated_day": state["day"],
        }
        if age_dist is not None:
            order["age_dist"] = [int(x) for x in age_dist]
        return order

    def _find_order(self, state: dict[str, Any], order_id: str) -> dict[str, Any]:
        for order in state["orders"]:
            if order["id"] == order_id:
                return order
        raise NetworkError(f"Order not found: {order_id}")

    def _event(self, state: dict[str, Any], message: str) -> None:
        if self.quiet:
            return
        state["events"].insert(0, {"day": state["day"], "message": message})
        state["events"] = state["events"][:100]

    def _enrich(self, state: dict[str, Any]) -> dict[str, Any]:
        out = deepcopy(ensure_perishable_state(state))
        self._ensure_demand(out)
        ensure_agent(out)
        thresholds = out.get("low_stock_threshold", {})
        alerts: list[dict[str, Any]] = []
        for loc_id, loc in out["locations"].items():
            threshold = int(thresholds.get(loc_id, 0))
            on_hand = int(loc["on_hand"])
            if on_hand <= threshold:
                alerts.append(
                    {
                        "location_id": loc_id,
                        "location_name": loc["name"],
                        "on_hand": on_hand,
                        "threshold": threshold,
                        "message": (
                            f"{loc['name']} low stock: "
                            f"{qty_label(on_hand)} <= {threshold}"
                        ),
                    }
                )
        demand = out["demand"]
        if int(demand.get("last_unmet") or 0) > 0:
            alerts.insert(
                0,
                {
                    "location_id": "store",
                    "location_name": out["locations"]["store"]["name"],
                    "on_hand": out["locations"]["store"]["on_hand"],
                    "threshold": thresholds.get("store"),
                    "message": (
                        f"Stockout: unmet demand {qty_label(demand['last_unmet'])} "
                        f"on day {out['day']} (wanted {demand['last_demand']})"
                    ),
                },
            )
        waste_qty = int((out.get("economics_day") or {}).get("waste_qty") or 0)
        if waste_qty > 0:
            alerts.append(
                {
                    "location_id": "network",
                    "location_name": "Network",
                    "on_hand": system_inventory(out),
                    "threshold": None,
                    "message": (
                        f"Spoilage: {qty_label(waste_qty)} wasted on day {out['day']}"
                    ),
                }
            )
        open_orders = [
            o for o in out["orders"] if o["status"] in ("pending", "in_transit")
        ]
        out["alerts"] = alerts
        out["open_orders"] = open_orders
        out["inbound_warehouse"] = pipeline_po_qty(out)
        out["inbound_store"] = pipeline_transfer_qty(out)
        out["system_inventory"] = system_inventory(out)
        return out
