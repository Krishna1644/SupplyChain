"""Monte Carlo benchmark: challenger vs frozen tuned (s,S) baseline.

Default opponent is config/network_ss_baseline.json (not re-tuned each run).
A challenger beats the baseline only with higher profit, non-overlapping 95% CIs,
and fill rate >= 95%.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from supply_chain.config import PROJECT_ROOT, RANDOM_SEED
from supply_chain.metrics import bootstrap_ci
from supply_chain.network.baseline import load_ss_baseline, save_ss_baseline
from supply_chain.network.inventory import system_inventory
from supply_chain.network.models import (
    HOLDING_PER_UNIT_DAY,
    PO_DELIVERY_FIXED,
    PO_DELIVERY_PER_UNIT,
    STOCKOUT_PENALTY,
    TRANSFER_DELIVERY_FIXED,
    TRANSFER_DELIVERY_PER_UNIT,
    UNIT_PRICE,
    UNIT_PROCUREMENT,
    WASTE_PENALTY,
)
from supply_chain.network.service import NetworkService

RESULTS_DIR = PROJECT_ROOT / "results" / "network"
DEFAULT_EPISODES = 100
DEFAULT_DAYS = 90
MIN_FILL_RATE = 0.95


def _economics_dict() -> dict[str, float | None]:
    return {
        "unit_price": UNIT_PRICE,
        "unit_procurement": UNIT_PROCUREMENT,
        "holding_per_unit_day": HOLDING_PER_UNIT_DAY,
        "stockout_penalty": STOCKOUT_PENALTY,
        "waste_penalty": WASTE_PENALTY,
        "transfer_delivery_fixed": TRANSFER_DELIVERY_FIXED,
        "transfer_delivery_per_unit": TRANSFER_DELIVERY_PER_UNIT,
        "po_delivery_fixed": PO_DELIVERY_FIXED,
        "po_delivery_per_unit": PO_DELIVERY_PER_UNIT,
        "supplier_order_limit": None,
    }


def _assert_conservation(
    *,
    day: int,
    i_start: int,
    cum_supplier: int,
    i_now: int,
    cum_sold: int,
    cum_waste: int,
) -> None:
    """I_start + ΣO_supp = I_now + ΣS + ΣW (exact integer mass balance)."""
    expected = i_start + cum_supplier
    actual = i_now + cum_sold + cum_waste
    if expected != actual:
        raise AssertionError(
            f"Inventory conservation failed on day {day}: "
            f"expected={expected} (I_start={i_start} + ΣO={cum_supplier}), "
            f"actual={actual} (I_now={i_now} + ΣS={cum_sold} + ΣW={cum_waste}), "
            f"delta={actual - expected}"
        )


def _delivery_cost(order_type: str, qty: int) -> float:
    if order_type == "TRANSFER":
        return TRANSFER_DELIVERY_FIXED + TRANSFER_DELIVERY_PER_UNIT * qty
    if order_type == "PO":
        return PO_DELIVERY_FIXED + PO_DELIVERY_PER_UNIT * qty
    return 0.0


def _charge_new_shipments(
    snap: dict[str, Any], charged_ids: set[str]
) -> tuple[float, float, int, int, int]:
    """Charge newly shipped in_transit orders. Returns supplier qty entered."""
    delivery = 0.0
    procurement = 0.0
    n_transfers = 0
    n_pos = 0
    supplier_qty = 0
    for order in snap.get("orders", []):
        oid = order["id"]
        if oid in charged_ids:
            continue
        if order.get("status") != "in_transit":
            continue
        charged_ids.add(oid)
        qty = int(order["qty"])
        otype = order["type"]
        delivery += _delivery_cost(otype, qty)
        if otype == "PO":
            procurement += UNIT_PROCUREMENT * qty
            n_pos += 1
            supplier_qty += qty
        elif otype == "TRANSFER":
            n_transfers += 1
    return delivery, procurement, n_transfers, n_pos, supplier_qty


def run_episode(
    *,
    n_days: int,
    seed: int,
    mode: str = "ss",
    ss_params: dict[str, int] | None = None,
    enabled: bool = True,
    demand_scenario: str | None = None,
) -> dict[str, float]:
    """
    mode: 'rules' | 'ss' | 'none'
    ss_params: store_s, store_S, warehouse_s, warehouse_S (required for fair ss runs)
    demand_scenario: optional DemandScenarioEngine name (default: network seed scenario)
    """
    svc = NetworkService(in_memory=True)
    svc.quiet = True
    state = svc._load()
    state["supplier"]["capacity_per_day"] = None
    state["agent"]["enabled"] = enabled and mode != "none"
    state["agent"]["mode"] = "ss" if mode == "ss" else "rules"
    if ss_params:
        state["agent"].update(ss_params)
        state["agent"]["_baseline_applied"] = True
    state["events"] = []
    svc._save(state)
    if demand_scenario:
        # Dual-store network ignores global scenario override; stores use fixed profiles.
        pass
    rng = np.random.default_rng(seed)

    i_start = system_inventory(svc._load())
    cum_supplier = 0
    cum_sold = 0
    cum_waste = 0

    revenue = 0.0
    procurement = 0.0
    holding = 0.0
    stockout = 0.0
    delivery = 0.0
    waste_cost = 0.0
    total_demand = 0
    total_sold = 0
    total_unmet = 0
    n_transfers = 0
    n_pos = 0
    store_inv_sum = 0.0
    wh_inv_sum = 0.0
    charged: set[str] = set()

    for _ in range(n_days):
        snap = svc.advance_day(rng=rng, enrich=False)
        dem = snap["demand"]
        sold = int(dem["last_sold"])
        unmet = int(dem["last_unmet"])
        demanded = int(dem["last_demand"])
        total_demand += demanded
        total_sold += sold
        total_unmet += unmet
        cum_sold += sold
        revenue += UNIT_PRICE * sold
        stockout += STOCKOUT_PENALTY * unmet

        econ = snap.get("economics_day") or {}
        day_waste = int(econ.get("waste_qty") or 0)
        cum_waste += day_waste
        waste_cost += float(econ.get("waste_cost") or (WASTE_PENALTY * day_waste))
        store_oh = sum(
            int(snap["locations"][sid]["on_hand"])
            for sid in ("store_a", "store_b")
            if sid in snap["locations"]
        )
        if not store_oh and "store" in snap["locations"]:
            store_oh = int(snap["locations"]["store"]["on_hand"])
        wh_oh = int(snap["locations"]["warehouse"]["on_hand"])
        holding += float(
            econ.get("holding")
            if econ.get("holding") is not None
            else HOLDING_PER_UNIT_DAY * (store_oh + wh_oh)
        )

        store_inv_sum += store_oh
        wh_inv_sum += wh_oh

        d_cost, p_cost, nt, np_, supplier_qty = _charge_new_shipments(snap, charged)
        delivery += d_cost
        procurement += p_cost
        n_transfers += nt
        n_pos += np_
        cum_supplier += supplier_qty

        _assert_conservation(
            day=int(snap["day"]),
            i_start=i_start,
            cum_supplier=cum_supplier,
            i_now=system_inventory(snap),
            cum_sold=cum_sold,
            cum_waste=cum_waste,
        )

    # Terminal check (same equation at episode end)
    _assert_conservation(
        day=int(svc._load()["day"]),
        i_start=i_start,
        cum_supplier=cum_supplier,
        i_now=system_inventory(svc._load()),
        cum_sold=cum_sold,
        cum_waste=cum_waste,
    )

    profit = revenue - procurement - holding - stockout - delivery - waste_cost
    fill = total_sold / total_demand if total_demand > 0 else 1.0
    return {
        "profit": profit,
        "revenue": revenue,
        "procurement": procurement,
        "holding": holding,
        "stockout": stockout,
        "delivery": delivery,
        "waste": waste_cost,
        "waste_qty": float(cum_waste),
        "fill_rate": fill,
        "total_demand": float(total_demand),
        "total_sold": float(total_sold),
        "total_unmet": float(total_unmet),
        "n_transfers": float(n_transfers),
        "n_pos": float(n_pos),
        "avg_store_inventory": store_inv_sum / n_days,
        "avg_warehouse_inventory": wh_inv_sum / n_days,
    }


def _ss_grid() -> list[dict[str, int]]:
    """Grid includes leaner warehouse bands — perishability penalizes excess stock."""
    grid: list[dict[str, int]] = []
    for store_s in (10, 12, 15, 18, 20, 25):
        for store_gap in (8, 10, 15, 20, 30):
            store_S = store_s + store_gap
            for wh_s in (25, 30, 35, 40, 50, 60, 80):
                for wh_gap in (20, 30, 40, 60, 80):
                    grid.append(
                        {
                            "store_s": store_s,
                            "store_S": store_S,
                            "warehouse_s": wh_s,
                            "warehouse_S": wh_s + wh_gap,
                        }
                    )
    return grid


def tune_ss_policy(
    *,
    n_tune_episodes: int = 12,
    n_days: int = 90,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Pick (s,S) pairs that maximize mean profit (includes delivery + waste)."""
    best: dict[str, Any] | None = None
    for i, params in enumerate(_ss_grid()):
        profits = []
        fills = []
        for ep in range(n_tune_episodes):
            ep_seed = seed + 17_000 + i * 1_000 + ep
            out = run_episode(
                n_days=n_days,
                seed=ep_seed,
                mode="ss",
                ss_params=params,
            )
            profits.append(out["profit"])
            fills.append(out["fill_rate"])
        mean_profit = float(np.mean(profits))
        mean_fill = float(np.mean(fills))
        score = mean_profit + (500.0 if mean_fill >= MIN_FILL_RATE else 0.0)
        if best is None or score > best["score"]:
            best = {
                "params": params,
                "mean_profit": mean_profit,
                "mean_fill": mean_fill,
                "score": score,
                "n_tune_episodes": n_tune_episodes,
                "n_days": n_days,
            }
    assert best is not None
    return best


def _summarize(samples: list[dict[str, float]], key: str) -> dict[str, float]:
    arr = np.asarray([s[key] for s in samples], dtype=np.float64)
    ci = bootstrap_ci(arr, n_bootstrap=2_000, seed=RANDOM_SEED)
    return {
        "mean": ci.mean,
        "ci95_lower": ci.lower,
        "ci95_upper": ci.upper,
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
    }


def _ci_non_overlap(a: dict[str, float], b: dict[str, float]) -> bool:
    return a["ci95_upper"] < b["ci95_lower"] or b["ci95_upper"] < a["ci95_lower"]


def _frozen_baseline_params() -> tuple[dict[str, int], dict[str, Any]]:
    doc = load_ss_baseline()
    params = {
        "store_s": int(doc["params"]["store_s"]),
        "store_S": int(doc["params"]["store_S"]),
        "warehouse_s": int(doc["params"]["warehouse_s"]),
        "warehouse_S": int(doc["params"]["warehouse_S"]),
    }
    return params, doc


def run_benchmark(
    *,
    n_episodes: int = DEFAULT_EPISODES,
    n_days: int = DEFAULT_DAYS,
    seed: int = RANDOM_SEED,
    challenger: str = "rules",
    retune: bool = False,
) -> dict[str, Any]:
    """
    Compare a challenger policy against the frozen tuned (s,S) baseline.

    challenger: 'rules' (default) or 'retuned_ss' (only with retune=True)
    retune: if True, grid-search a new (s,S) and use it as the challenger
    """
    baseline_params, baseline_doc = _frozen_baseline_params()
    print(
        "Frozen baseline (s,S): "
        f"store ({baseline_params['store_s']}, {baseline_params['store_S']}), "
        f"warehouse ({baseline_params['warehouse_s']}, {baseline_params['warehouse_S']})"
    )

    retuned: dict[str, Any] | None = None
    if retune or challenger == "retuned_ss":
        print("Retuning (s,S) challenger on profit (delivery included)...")
        retuned = tune_ss_policy(seed=seed)
        challenger_params = retuned["params"]
        challenger_key = "retuned_ss"
        challenger_cfg: dict[str, Any] = {"mode": "ss", "ss_params": challenger_params}
        print(
            f"  Challenger (s,S): store ({challenger_params['store_s']}, "
            f"{challenger_params['store_S']}), warehouse "
            f"({challenger_params['warehouse_s']}, {challenger_params['warehouse_S']}) "
            f"| tune profit ${retuned['mean_profit']:,.0f}"
        )
    else:
        challenger_key = "rules_agent"
        challenger_cfg = {"mode": "rules", "ss_params": None}

    policies: dict[str, dict[str, Any]] = {
        "baseline_ss": {"mode": "ss", "ss_params": baseline_params},
        challenger_key: challenger_cfg,
    }
    raw: dict[str, list[dict[str, float]]] = {name: [] for name in policies}

    for ep in range(n_episodes):
        ep_seed = seed + ep * 10_007
        for name, cfg in policies.items():
            raw[name].append(
                run_episode(
                    n_days=n_days,
                    seed=ep_seed,
                    mode=cfg["mode"],
                    ss_params=cfg["ss_params"],
                )
            )

    metrics = [
        "profit",
        "fill_rate",
        "delivery",
        "procurement",
        "holding",
        "stockout",
        "waste",
        "waste_qty",
        "revenue",
        "total_unmet",
        "n_transfers",
        "n_pos",
        "avg_store_inventory",
        "avg_warehouse_inventory",
    ]
    summary: dict[str, Any] = {}
    for name, samples in raw.items():
        summary[name] = {m: _summarize(samples, m) for m in metrics}

    baseline = summary["baseline_ss"]
    chall = summary[challenger_key]
    profit_gap = chall["profit"]["mean"] - baseline["profit"]["mean"]
    profit_gap_pct = (
        100.0 * profit_gap / abs(baseline["profit"]["mean"])
        if baseline["profit"]["mean"] != 0
        else 0.0
    )
    non_overlap = _ci_non_overlap(chall["profit"], baseline["profit"])
    chall_fill_ok = chall["fill_rate"]["mean"] >= MIN_FILL_RATE
    baseline_fill_ok = baseline["fill_rate"]["mean"] >= MIN_FILL_RATE
    higher_profit = chall["profit"]["mean"] > baseline["profit"]["mean"]

    # Beat the frozen baseline: higher profit + non-overlapping CIs + fill OK
    beaten = higher_profit and non_overlap and chall_fill_ok
    if beaten:
        gate_msg = (
            f"NETWORK BENCH PASS: challenger BEATS frozen (s,S) baseline "
            f"(${chall['profit']['mean']:,.0f} vs ${baseline['profit']['mean']:,.0f}, "
            f"+{profit_gap_pct:.1f}%, non-overlapping 95% CIs). "
            f"Fill {chall['fill_rate']['mean']:.1%}."
        )
        passed = True
    else:
        reasons = []
        if not higher_profit:
            reasons.append("profit not higher than baseline")
        if not non_overlap:
            reasons.append("profit 95% CIs overlap")
        if not chall_fill_ok:
            reasons.append(
                f"fill {chall['fill_rate']['mean']:.1%} < {MIN_FILL_RATE:.0%}"
            )
        gate_msg = (
            f"NETWORK BENCH FAIL: challenger did not beat frozen (s,S) - "
            + "; ".join(reasons)
            + f". Baseline ${baseline['profit']['mean']:,.0f} "
            f"(fill {baseline['fill_rate']['mean']:.1%}), "
            f"challenger ${chall['profit']['mean']:,.0f} "
            f"(fill {chall['fill_rate']['mean']:.1%})."
        )
        passed = False

    return {
        "n_episodes": n_episodes,
        "n_days": n_days,
        "seed": seed,
        "economics": _economics_dict(),
        "baseline": {
            "source": "config/network_ss_baseline.json",
            "checkpoint": baseline_doc.get("checkpoint"),
            "params": baseline_params,
            "recorded_ss_profit_mean": (baseline_doc.get("bench") or {}).get(
                "ss_profit_mean"
            ),
        },
        "challenger": challenger_key,
        "retuned_ss": retuned,
        "summary": summary,
        "comparison": {
            "profit_gap_challenger_minus_baseline": profit_gap,
            "profit_gap_pct": profit_gap_pct,
            "profit_ci_non_overlapping": non_overlap,
            "challenger_higher_profit": higher_profit,
            "challenger_fill_ok": chall_fill_ok,
            "baseline_fill_ok": baseline_fill_ok,
            "delivery_baseline": baseline["delivery"]["mean"],
            "delivery_challenger": chall["delivery"]["mean"],
            "n_transfers_baseline": baseline["n_transfers"]["mean"],
            "n_transfers_challenger": chall["n_transfers"]["mean"],
        },
        "gate": {
            "passed": passed,
            "beaten_baseline": beaten,
            "message": gate_msg,
            "criteria": {
                "min_fill_rate": MIN_FILL_RATE,
                "require_higher_profit": True,
                "require_non_overlapping_profit_ci": True,
            },
        },
    }


def _plot_benchmark(result: dict[str, Any], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    chall_key = result["challenger"]
    names = ["baseline_ss", chall_key]
    labels = ["Frozen (s,S)", "Challenger"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    means = [result["summary"][n]["profit"]["mean"] for n in names]
    lo = [
        result["summary"][n]["profit"]["mean"] - result["summary"][n]["profit"]["ci95_lower"]
        for n in names
    ]
    hi = [
        result["summary"][n]["profit"]["ci95_upper"] - result["summary"][n]["profit"]["mean"]
        for n in names
    ]
    axes[0].bar(labels, means, yerr=[lo, hi], color=["#3fb950", "#58a6ff"], capsize=4)
    axes[0].set_title("Profit / episode ($)")
    axes[0].axhline(0, color="#30363d", linewidth=0.8)

    fmeans = [result["summary"][n]["fill_rate"]["mean"] for n in names]
    flo = [
        result["summary"][n]["fill_rate"]["mean"]
        - result["summary"][n]["fill_rate"]["ci95_lower"]
        for n in names
    ]
    fhi = [
        result["summary"][n]["fill_rate"]["ci95_upper"]
        - result["summary"][n]["fill_rate"]["mean"]
        for n in names
    ]
    axes[1].bar(labels, fmeans, yerr=[flo, fhi], color=["#3fb950", "#58a6ff"], capsize=4)
    axes[1].set_ylim(0, 1.05)
    axes[1].axhline(0.95, color="#f85149", linestyle="--", linewidth=1, label="95%")
    axes[1].set_title("Fill rate")
    axes[1].legend(fontsize=8)

    x = np.arange(2)
    deliv = [result["summary"][n]["delivery"]["mean"] for n in names]
    axes[2].bar(x - 0.2, deliv, width=0.4, label="Delivery $", color="#a371f7")
    ax2 = axes[2].twinx()
    xfers = [result["summary"][n]["n_transfers"]["mean"] for n in names]
    ax2.bar(x + 0.2, xfers, width=0.4, label="Transfers", color="#d29922")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_title("Delivery cost vs # transfers")
    axes[2].legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)

    params = result["baseline"]["params"]
    fig.suptitle(
        f"Challenger vs frozen (s,S) — store ({params['store_s']},{params['store_S']}) "
        f"wh ({params['warehouse_s']},{params['warehouse_S']}) | "
        f"{result['n_episodes']} ep x {result['n_days']}d",
        fontsize=10,
    )
    fig.tight_layout()
    plot_path = out_dir / "benchmark_comparison.png"
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    return [str(plot_path)]


def run_full_benchmark(
    *,
    n_episodes: int = DEFAULT_EPISODES,
    n_days: int = DEFAULT_DAYS,
    seed: int = RANDOM_SEED,
    retune: bool = False,
    update_baseline: bool = False,
) -> dict[str, Any]:
    challenger = "retuned_ss" if retune else "rules"
    result = run_benchmark(
        n_episodes=n_episodes,
        n_days=n_days,
        seed=seed,
        challenger=challenger,
        retune=retune,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_paths = _plot_benchmark(result, RESULTS_DIR)
    result["plot_paths"] = plot_paths

    if update_baseline:
        if not retune or not result.get("retuned_ss"):
            raise ValueError("--update-baseline requires --retune with a new (s,S)")
        if not result["gate"]["beaten_baseline"]:
            raise ValueError(
                "Refusing to update baseline: challenger did not beat frozen (s,S)"
            )
        prev = load_ss_baseline()
        new_params = result["retuned_ss"]["params"]
        chall = result["summary"][result["challenger"]]
        base = result["summary"]["baseline_ss"]
        baseline_doc = {
            "policy": "tuned_ss",
            "phase": "network_bread",
            "checkpoint": prev.get("checkpoint", "network-ss-baseline"),
            "params": new_params,
            "economics": result["economics"],
            "bench": {
                "n_episodes": n_episodes,
                "n_days": n_days,
                "seed": seed,
                "ss_profit_mean": chall["profit"]["mean"],
                "ss_fill_rate_mean": chall["fill_rate"]["mean"],
                "previous_baseline_profit_mean": base["profit"]["mean"],
                "previous_baseline_params": result["baseline"]["params"],
                "gate": result["gate"]["message"],
            },
            "future_goals": prev.get("future_goals", []),
        }
        baseline_path = save_ss_baseline(baseline_doc)
        result["baseline_path"] = str(baseline_path)
        result["baseline_updated"] = True
    else:
        result["baseline_updated"] = False

    out = RESULTS_DIR / "benchmark.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    result["results_path"] = str(out)
    return result
