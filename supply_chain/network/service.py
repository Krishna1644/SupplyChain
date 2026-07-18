"""Mutations for the tiny eggs network (shared source of truth)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from supply_chain.network.models import (
    DEMAND_MEAN,
    TRANSFER_LEAD_TIME_DAYS,
    NetworkError,
    require_positive_int,
    seed_state,
)
from supply_chain.network.agent import ensure_agent, run_replenish
from supply_chain.network.state import load_state, reset_state, save_state


class NetworkService:
    def __init__(self, path: Path | None = None, *, in_memory: bool = False) -> None:
        self.path = path
        self.quiet = False
        self._mem: dict[str, Any] | None = seed_state() if in_memory else None

    def _load(self) -> dict[str, Any]:
        if self._mem is not None:
            return self._mem
        return load_state(self.path)

    def _save(self, state: dict[str, Any]) -> None:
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
        if store["on_hand"] < qty:
            raise NetworkError(
                f"Cannot sell {qty}: store only has {store['on_hand']} dozen on hand"
            )
        store["on_hand"] -= qty
        self._event(state, f"Store sold {qty} dozen eggs (on-hand now {store['on_hand']}).")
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
            f"Store requested transfer {order['id']}: {qty} dozen from warehouse.",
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
        if warehouse["on_hand"] < qty:
            raise NetworkError(
                f"Cannot fulfill {order_id}: warehouse only has {warehouse['on_hand']} dozen"
            )

        warehouse["on_hand"] -= qty
        order["status"] = "in_transit"
        order["eta_days"] = TRANSFER_LEAD_TIME_DAYS
        order["updated_day"] = state["day"]
        self._event(
            state,
            f"Warehouse fulfilled {order_id}: {qty} dozen in transit to store "
            f"(ETA {order['eta_days']} day(s)).",
        )
        self._save(state)
        return self._enrich(state)

    def order_supplier(self, qty: Any) -> dict[str, Any]:
        qty = require_positive_int(qty)
        state = self._load()
        # No supplier capacity / order-size limit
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
        self._event(
            state,
            f"PO {order['id']} placed with {state['supplier']['name']}: "
            f"{qty} dozen (ETA {lead} day(s), no order limit).",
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
        self._receive_order(state, order)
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

        arrived: list[str] = []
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
                self._receive_order(state, order, log=False)
                arrived.append(order["id"])

        demand_info = self._apply_daily_demand(state, rng=rng)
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
                f" Demand {demand_info['demand']} dozen"
                f" (sold {demand_info['sold']}, unmet {demand_info['unmet']})."
            )
            if ensure_agent(state).get("enabled", True):
                msg += f" Agent: {len(agent_actions)} action(s)."
            else:
                msg += " Agent: off."
            self._event(state, msg)

        self._save(state)
        return self._enrich(state) if enrich else state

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
        on_hand = int(store["on_hand"])
        sold = min(on_hand, demanded)
        unmet = demanded - sold
        store["on_hand"] = on_hand - sold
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

    def _receive_order(
        self, state: dict[str, Any], order: dict[str, Any], *, log: bool = True
    ) -> None:
        dest = order["destination"]
        qty = int(order["qty"])
        state["locations"][dest]["on_hand"] += qty
        order["status"] = "received"
        order["eta_days"] = 0
        order["updated_day"] = state["day"]
        if log:
            self._event(
                state,
                f"Received {order['id']}: {qty} dozen into "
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
    ) -> dict[str, Any]:
        oid = int(state["next_order_id"])
        state["next_order_id"] = oid + 1
        return {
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
        out = deepcopy(state)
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
                        "message": f"{loc['name']} low stock: {on_hand} <= {threshold} dozen",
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
                        f"Stockout: unmet demand {demand['last_unmet']} dozen "
                        f"on day {out['day']} (wanted {demand['last_demand']})"
                    ),
                },
            )
        open_orders = [
            o for o in out["orders"] if o["status"] in ("pending", "in_transit")
        ]
        out["alerts"] = alerts
        out["open_orders"] = open_orders
        out["inbound_warehouse"] = sum(
            int(o["qty"])
            for o in out["orders"]
            if o["type"] == "PO" and o["status"] == "in_transit"
        )
        out["inbound_store"] = sum(
            int(o["qty"])
            for o in out["orders"]
            if o["type"] == "TRANSFER" and o["status"] == "in_transit"
        )
        return out
