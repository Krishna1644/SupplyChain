"""Mutations for the bread network: 2 stores -> 1 warehouse -> 1 supplier."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from supply_chain.demand import DemandScenarioEngine, get_scenario
from supply_chain.network.agent import ensure_agent, run_replenish
from supply_chain.network.inventory import (
    MAX_SHELF_LIFE,
    WASTE_PENALTY,
    add_age_vectors,
    age_total,
    ensure_perishable_state,
    fifo_add_fresh,
    fifo_take,
    pipeline_key_for_store,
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
    DEMAND_NETWORK_LABELS,
    DEMAND_SEED,
    HOLDING_PER_UNIT_DAY,
    PRODUCT_NAME,
    STORE_IDS,
    STORE_META,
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
        self._demand_engines: dict[str, DemandScenarioEngine] = {}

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
        self._demand_engines = {}
        if self._mem is not None:
            self._mem = seed_state()
            return self._enrich(self._mem)
        state = reset_state(self.path)
        return self._enrich(state)

    def _require_store_id(self, store_id: str) -> str:
        key = str(store_id).strip().lower()
        if key not in STORE_IDS:
            raise NetworkError(
                f"store_id must be one of {', '.join(STORE_IDS)} (got {store_id!r})"
            )
        return key

    def sell(self, qty: Any, store_id: str = "store_a") -> dict[str, Any]:
        qty = require_positive_int(qty)
        sid = self._require_store_id(store_id)
        state = self._load()
        store = state["locations"][sid]
        new_age, taken, _ = fifo_take(store["age"], qty)
        if taken < qty:
            raise NetworkError(
                f"Cannot sell {qty}: {STORE_META[sid]['name']} only has "
                f"{qty_label(age_total(store['age']))} on hand"
            )
        store["age"] = new_age
        sync_on_hand(store)
        self._event(
            state,
            f"{STORE_META[sid]['name']} sold {qty_label(qty)} of {PRODUCT_NAME.lower()} "
            f"(on-hand now {store['on_hand']}).",
        )
        self._save(state)
        return self._enrich(state)

    def request_transfer(self, qty: Any, store_id: str = "store_a") -> dict[str, Any]:
        qty = require_positive_int(qty)
        sid = self._require_store_id(store_id)
        state = self._load()
        order = self._new_order(
            state,
            order_type="TRANSFER",
            qty=qty,
            source="warehouse",
            destination=sid,
            status="pending",
            eta_days=None,
        )
        state["orders"].append(order)
        self._event(
            state,
            f"{STORE_META[sid]['name']} requested transfer {order['id']}: "
            f"{qty_label(qty)} from warehouse.",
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

        dest = self._require_store_id(str(order.get("destination") or "store_a"))
        order["destination"] = dest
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
        self._enter_transfer_pipeline(state, taken_dist, dest)
        order["status"] = "in_transit"
        order["eta_days"] = TRANSFER_LEAD_TIME_DAYS
        order["age_dist"] = taken_dist
        order["updated_day"] = state["day"]
        self._event(
            state,
            f"Warehouse fulfilled {order_id}: {qty_label(qty)} in transit to "
            f"{STORE_META[dest]['name']} (ETA {order['eta_days']} day(s)).",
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

        warehouse = state["locations"]["warehouse"]
        pipe_w = state["pipeline"]["to_warehouse"]

        # --- 1. Receive arrivals ---
        arrived: list[str] = []
        for sid in STORE_IDS:
            pipe_s = state["pipeline"][pipeline_key_for_store(sid)]
            recv = [int(x) for x in pipe_s[0]]
            pipe_s[0] = zeros_i(MAX_SHELF_LIFE)
            store = state["locations"][sid]
            store["age"] = add_age_vectors(store["age"], recv)
            sync_on_hand(store)

        recv_wh = int(pipe_w[0])
        pipe_w[0] = 0
        warehouse["age"] = fifo_add_fresh(warehouse["age"], recv_wh)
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

        # --- 2. Demand at both stores ---
        demand_info = self._apply_daily_demand(state, rng=rng)

        # --- 3. Spoil ---
        waste_store = 0
        for sid in STORE_IDS:
            store = state["locations"][sid]
            w = int(store["age"][0])
            waste_store += w
            store["age"][0] = 0
        waste_wh = int(warehouse["age"][0])
        warehouse["age"][0] = 0

        # --- 4. Shift time ---
        waste_transit = 0
        for sid in STORE_IDS:
            store = state["locations"][sid]
            store["age"] = shift_left(store["age"])
            key = pipeline_key_for_store(sid)
            new_pipe, wt = shift_transit_2d(state["pipeline"][key])
            state["pipeline"][key] = new_pipe
            waste_transit += int(wt)
            sync_on_hand(store)
        warehouse["age"] = shift_left(warehouse["age"])
        state["pipeline"]["to_warehouse"] = shift_left(pipe_w)
        sync_on_hand(warehouse)

        # --- 5. Economics ---
        on_hand_all = warehouse["on_hand"] + sum(
            int(state["locations"][sid]["on_hand"]) for sid in STORE_IDS
        )
        waste_qty = waste_store + waste_wh + waste_transit
        holding = HOLDING_PER_UNIT_DAY * on_hand_all
        waste_cost = WASTE_PENALTY * waste_qty
        state["economics_day"] = {
            "holding": float(holding),
            "waste_qty": int(waste_qty),
            "waste_cost": float(waste_cost),
            "waste_store": int(waste_store),
            "waste_warehouse": int(waste_wh),
            "waste_transit": int(waste_transit),
        }

        # --- 6. Agent ---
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
            parts = []
            for sid in STORE_IDS:
                d = demand_info["by_store"][sid]
                parts.append(
                    f"{STORE_META[sid]['name']}: "
                    f"demand {d['demand']} sold {d['sold']} unmet {d['unmet']}"
                )
            msg += " " + "; ".join(parts) + "."
            if waste_qty:
                msg += f" Waste {qty_label(waste_qty)}."
            if ensure_agent(state).get("enabled", True):
                msg += f" Agent: {len(agent_actions)} action(s)."
            else:
                msg += " Agent: off."
            self._event(state, msg)

        self._save(state)
        return self._enrich(state) if enrich else state

    def _enter_transfer_pipeline(
        self, state: dict[str, Any], age_dist: list[int], store_id: str
    ) -> None:
        lead = TRANSFER_LEAD_TIME_DAYS
        idx = max(0, lead - 1)
        key = pipeline_key_for_store(store_id)
        pipe = state["pipeline"][key]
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
        ensure_perishable_state(state)
        demand = state["demand"]
        stores = demand["stores"]
        for sid in STORE_IDS:
            cfg = stores[sid]
            scenario = STORE_META[sid]["scenario"]
            cfg["scenario"] = scenario
            cfg["label"] = DEMAND_NETWORK_LABELS[sid]
            try:
                cfg["mean"] = float(get_scenario(scenario).base)
            except KeyError:
                cfg["mean"] = float(DEMAND_MEAN)
            cfg.setdefault("seed", DEMAND_SEED)
            cfg.setdefault("history", [])
        demand["last_demand"] = sum(int(stores[s]["last_demand"]) for s in STORE_IDS)
        demand["last_sold"] = sum(int(stores[s]["last_sold"]) for s in STORE_IDS)
        demand["last_unmet"] = sum(int(stores[s]["last_unmet"]) for s in STORE_IDS)
        return demand

    def _get_demand_engine(self, store_id: str, demand_cfg: dict[str, Any]) -> DemandScenarioEngine:
        scenario = str(demand_cfg.get("scenario", STORE_META[store_id]["scenario"]))
        seed = int(demand_cfg.get("seed", DEMAND_SEED))
        key = f"{store_id}:{scenario}:{seed}"
        eng = self._demand_engines.get(key)
        if eng is None:
            eng = DemandScenarioEngine(scenario, seed=seed)
            self._demand_engines[key] = eng
        return eng

    def _apply_daily_demand(
        self, state: dict[str, Any], rng: np.random.Generator | None = None
    ) -> dict[str, Any]:
        demand_root = self._ensure_demand(state)
        rng = rng if rng is not None else np.random.default_rng()
        t = max(0, int(state["day"]) - 1)
        by_store: dict[str, dict[str, int]] = {}
        total_d = total_s = total_u = 0

        for sid in STORE_IDS:
            cfg = demand_root["stores"][sid]
            engine = self._get_demand_engine(sid, cfg)
            draw = engine.draw(t, rng)
            demanded = int(draw.demand)
            store = state["locations"][sid]
            new_age, sold, _ = fifo_take(store["age"], demanded)
            store["age"] = new_age
            sync_on_hand(store)
            unmet = demanded - sold
            record = {
                "day": state["day"],
                "demand": demanded,
                "sold": sold,
                "unmet": unmet,
                "lambda": float(draw.lambda_t),
                "on_hand_after": store["on_hand"],
            }
            cfg["last_demand"] = demanded
            cfg["last_sold"] = sold
            cfg["last_unmet"] = unmet
            cfg["last_lambda"] = float(draw.lambda_t)
            history = list(cfg.get("history") or [])
            history.insert(0, record)
            cfg["history"] = history[:60]
            by_store[sid] = {"demand": demanded, "sold": sold, "unmet": unmet}
            total_d += demanded
            total_s += sold
            total_u += unmet

        demand_root["last_demand"] = total_d
        demand_root["last_sold"] = total_s
        demand_root["last_unmet"] = total_u
        return {
            "demand": total_d,
            "sold": total_s,
            "unmet": total_u,
            "by_store": by_store,
        }

    def _receive_order_manual(self, state: dict[str, Any], order: dict[str, Any]) -> None:
        dest = order["destination"]
        qty = int(order["qty"])
        if order["type"] == "TRANSFER":
            if dest not in STORE_IDS:
                dest = "store_a"
                order["destination"] = dest
            key = pipeline_key_for_store(dest)
            dist = order.get("age_dist")
            if isinstance(dist, list) and age_total(dist) == qty:
                taken = [int(x) for x in dist]
            else:
                taken = [int(x) for x in state["pipeline"][key][0]]
                if age_total(taken) < qty:
                    new_slot, got, taken = fifo_take(state["pipeline"][key][0], qty)
                    state["pipeline"][key][0] = new_slot
                    if got < qty:
                        raise NetworkError(
                            f"Cannot receive {order['id']}: pipeline short {qty - got}"
                        )
                else:
                    new_slot, _, taken = fifo_take(state["pipeline"][key][0], qty)
                    state["pipeline"][key][0] = new_slot
                order["age_dist"] = taken
            state["locations"][dest]["age"] = add_age_vectors(
                state["locations"][dest]["age"], taken
            )
        else:
            if int(state["pipeline"]["to_warehouse"][0]) < qty:
                raise NetworkError(f"Cannot receive {order['id']}: PO pipeline short")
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
        for sid in STORE_IDS:
            dem = demand["stores"][sid]
            if int(dem.get("last_unmet") or 0) > 0:
                alerts.insert(
                    0,
                    {
                        "location_id": sid,
                        "location_name": out["locations"][sid]["name"],
                        "on_hand": out["locations"][sid]["on_hand"],
                        "threshold": thresholds.get(sid),
                        "message": (
                            f"Stockout at {out['locations'][sid]['name']}: unmet "
                            f"{qty_label(dem['last_unmet'])} on day {out['day']} "
                            f"(wanted {dem['last_demand']})"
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
        out["inbound_store"] = {
            sid: pipeline_transfer_qty(out, sid) for sid in STORE_IDS
        }
        out["system_inventory"] = system_inventory(out)
        out["store_ids"] = list(STORE_IDS)
        out["demand_options"] = [
            {"id": sid, "label": DEMAND_NETWORK_LABELS[sid]} for sid in STORE_IDS
        ]
        return out
