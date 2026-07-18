"""Replenishment policies for the eggs tiny network (rules + tuned (s,S))."""

from __future__ import annotations

from typing import Any, Callable

from supply_chain.network.models import (
    STORE_LOW_STOCK,
    TRANSFER_LEAD_TIME_DAYS,
    WAREHOUSE_LOW_STOCK,
)

STORE_TARGET_DEFAULT = 40
WAREHOUSE_TARGET_DEFAULT = 150


from supply_chain.network.baseline import apply_baseline_to_agent, load_ss_baseline


def ensure_agent(state: dict[str, Any]) -> dict[str, Any]:
    agent = state.get("agent")
    if not isinstance(agent, dict):
        agent = {}
        state["agent"] = agent
    agent.setdefault("enabled", True)
    agent.setdefault("mode", "ss")  # checkpoint default: tuned (s,S) baseline
    agent.setdefault("store_target", STORE_TARGET_DEFAULT)
    agent.setdefault("warehouse_target", WAREHOUSE_TARGET_DEFAULT)
    agent.setdefault("store_s", STORE_LOW_STOCK)
    agent.setdefault("store_S", STORE_TARGET_DEFAULT)
    agent.setdefault("warehouse_s", WAREHOUSE_LOW_STOCK)
    agent.setdefault("warehouse_S", WAREHOUSE_TARGET_DEFAULT)
    agent.setdefault("last_actions", [])
    # One-time apply of versioned baseline params when still on placeholder defaults
    if agent.get("mode") == "ss" and not agent.get("_baseline_applied"):
        apply_baseline_to_agent(agent)
        agent["_baseline_applied"] = True
    return agent


def _pipeline_qty(state: dict[str, Any], order_type: str) -> int:
    total = 0
    for order in state.get("orders", []):
        if order.get("type") != order_type:
            continue
        if order.get("status") in ("pending", "in_transit"):
            total += int(order["qty"])
    return total


def _fulfill_pending(
    state: dict[str, Any],
    *,
    event: Callable[[dict[str, Any], str], None],
    actions: list[str],
    tag: str,
) -> None:
    for order in list(state.get("orders", [])):
        if order.get("type") != "TRANSFER" or order.get("status") != "pending":
            continue
        qty = int(order["qty"])
        warehouse = state["locations"]["warehouse"]
        if int(warehouse["on_hand"]) < qty:
            actions.append(
                f"Skipped fulfill {order['id']}: warehouse only has {warehouse['on_hand']}"
            )
            continue
        warehouse["on_hand"] = int(warehouse["on_hand"]) - qty
        order["status"] = "in_transit"
        order["eta_days"] = TRANSFER_LEAD_TIME_DAYS
        order["updated_day"] = state["day"]
        line = (
            f"Fulfilled transfer {order['id']}: {qty} dozen to store "
            f"(ETA {TRANSFER_LEAD_TIME_DAYS}d)"
        )
        actions.append(line)
        event(state, f"[{tag}] {line}.")


def _ship_transfer(
    state: dict[str, Any],
    *,
    qty: int,
    new_order: Callable[..., dict[str, Any]],
    event: Callable[[dict[str, Any], str], None],
    actions: list[str],
    tag: str,
    reason: str,
) -> None:
    warehouse = state["locations"]["warehouse"]
    qty = min(qty, int(warehouse["on_hand"]))
    if qty <= 0:
        return
    warehouse["on_hand"] = int(warehouse["on_hand"]) - qty
    order = new_order(
        state,
        order_type="TRANSFER",
        qty=qty,
        source="warehouse",
        destination="store",
        status="in_transit",
        eta_days=TRANSFER_LEAD_TIME_DAYS,
    )
    state["orders"].append(order)
    line = f"Transfer {order['id']}: {qty} dozen warehouse -> store ({reason})"
    actions.append(line)
    event(state, f"[{tag}] {line}.")


def _place_po(
    state: dict[str, Any],
    *,
    qty: int,
    new_order: Callable[..., dict[str, Any]],
    event: Callable[[dict[str, Any], str], None],
    actions: list[str],
    tag: str,
    reason: str,
) -> None:
    """No supplier capacity / order-size limit — qty is whatever the policy asks."""
    if qty <= 0:
        return
    lead = int(state["supplier"]["lead_time_days"])
    order = new_order(
        state,
        order_type="PO",
        qty=qty,
        source="supplier",
        destination="warehouse",
        status="in_transit",
        eta_days=lead,
    )
    state["orders"].append(order)
    line = f"PO {order['id']}: {qty} dozen from supplier ({reason}, ETA {lead}d)"
    actions.append(line)
    event(state, f"[{tag}] {line}.")


def run_replenish(
    state: dict[str, Any],
    *,
    new_order: Callable[..., dict[str, Any]],
    event: Callable[[dict[str, Any], str], None],
    force: bool = False,
) -> list[str]:
    """Dispatch to rules or (s,S) policy based on agent.mode."""
    agent = ensure_agent(state)
    if not force and not agent.get("enabled", True):
        agent["last_actions"] = []
        return []
    mode = agent.get("mode", "rules")
    if mode == "ss":
        return run_ss_replenish(state, new_order=new_order, event=event, force=force)
    return run_rules_replenish(state, new_order=new_order, event=event, force=force)


def run_rules_replenish(
    state: dict[str, Any],
    *,
    new_order: Callable[..., dict[str, Any]],
    event: Callable[[dict[str, Any], str], None],
    force: bool = False,
) -> list[str]:
    """Fixed reorder threshold + order-up-to targets (hand-picked). No PO size cap."""
    agent = ensure_agent(state)
    if not force and not agent.get("enabled", True):
        agent["last_actions"] = []
        return []

    actions: list[str] = []
    thresholds = state.get("low_stock_threshold") or {}
    store_reorder = int(thresholds.get("store", STORE_LOW_STOCK))
    wh_reorder = int(thresholds.get("warehouse", WAREHOUSE_LOW_STOCK))
    store_target = int(agent.get("store_target", STORE_TARGET_DEFAULT))
    wh_target = int(agent.get("warehouse_target", WAREHOUSE_TARGET_DEFAULT))

    _fulfill_pending(state, event=event, actions=actions, tag="Agent")

    store = state["locations"]["store"]
    warehouse = state["locations"]["warehouse"]
    store_pos = int(store["on_hand"]) + _pipeline_qty(state, "TRANSFER")
    if store_pos <= store_reorder:
        need = max(0, store_target - store_pos)
        if need > 0 and int(warehouse["on_hand"]) <= 0:
            actions.append(
                f"Store needs {need} dozen but warehouse is empty "
                f"(pos {store_pos}, on-hand {warehouse['on_hand']})"
            )
        elif need > 0:
            _ship_transfer(
                state,
                qty=need,
                new_order=new_order,
                event=event,
                actions=actions,
                tag="Agent",
                reason=f"pos {store_pos} <= {store_reorder}, target {store_target}",
            )

    wh_pos = int(warehouse["on_hand"]) + _pipeline_qty(state, "PO")
    if wh_pos <= wh_reorder:
        need = max(0, wh_target - wh_pos)
        _place_po(
            state,
            qty=need,
            new_order=new_order,
            event=event,
            actions=actions,
            tag="Agent",
            reason=f"wh pos {wh_pos} <= {wh_reorder}, target {wh_target}",
        )

    agent["last_actions"] = actions
    if not actions:
        idle = "No replenishment needed"
        agent["last_actions"] = [idle]
        if force:
            event(state, f"[Agent] {idle}.")
        return [idle]
    return actions


def run_ss_replenish(
    state: dict[str, Any],
    *,
    new_order: Callable[..., dict[str, Any]],
    event: Callable[[dict[str, Any], str], None],
    force: bool = False,
) -> list[str]:
    """
    Classic (s, S) at store and warehouse.
    When position <= s, order up to S (qty = S - position).
    No supplier order-size limit. Transfer still limited by warehouse on-hand.
    Larger (S - s) => fewer, bigger shipments (batches fixed delivery fees).
    """
    agent = ensure_agent(state)
    if not force and not agent.get("enabled", True):
        agent["last_actions"] = []
        return []

    actions: list[str] = []
    store_s = int(agent["store_s"])
    store_S = int(agent["store_S"])
    wh_s = int(agent["warehouse_s"])
    wh_S = int(agent["warehouse_S"])
    if store_S < store_s:
        store_S = store_s
    if wh_S < wh_s:
        wh_S = wh_s

    _fulfill_pending(state, event=event, actions=actions, tag="(s,S)")

    store = state["locations"]["store"]
    warehouse = state["locations"]["warehouse"]
    store_pos = int(store["on_hand"]) + _pipeline_qty(state, "TRANSFER")
    if store_pos <= store_s:
        need = max(0, store_S - store_pos)
        _ship_transfer(
            state,
            qty=need,
            new_order=new_order,
            event=event,
            actions=actions,
            tag="(s,S)",
            reason=f"store pos {store_pos} <= s={store_s}, order-up-to S={store_S}",
        )

    wh_pos = int(warehouse["on_hand"]) + _pipeline_qty(state, "PO")
    if wh_pos <= wh_s:
        need = max(0, wh_S - wh_pos)
        _place_po(
            state,
            qty=need,
            new_order=new_order,
            event=event,
            actions=actions,
            tag="(s,S)",
            reason=f"wh pos {wh_pos} <= s={wh_s}, order-up-to S={wh_S}",
        )

    agent["last_actions"] = actions
    if not actions:
        idle = "No replenishment needed"
        agent["last_actions"] = [idle]
        return [idle]
    return actions
