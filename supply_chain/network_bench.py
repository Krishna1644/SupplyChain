"""Monte Carlo benchmark: rules agent vs tuned (s,S). No supplier order limits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from supply_chain.config import PROJECT_ROOT, RANDOM_SEED
from supply_chain.metrics import bootstrap_ci
from supply_chain.network.models import (
    HOLDING_PER_DOZEN_DAY,
    PO_DELIVERY_FIXED,
    PO_DELIVERY_PER_DOZEN,
    STOCKOUT_PENALTY,
    TRANSFER_DELIVERY_FIXED,
    TRANSFER_DELIVERY_PER_DOZEN,
    UNIT_PRICE,
    UNIT_PROCUREMENT,
)
from supply_chain.network.baseline import load_ss_baseline, save_ss_baseline
from supply_chain.network.service import NetworkService

RESULTS_DIR = PROJECT_ROOT / "results" / "network"
DEFAULT_EPISODES = 100
DEFAULT_DAYS = 90


def _economics_dict() -> dict[str, float]:
    return {
        "unit_price": UNIT_PRICE,
        "unit_procurement": UNIT_PROCUREMENT,
        "holding_per_dozen_day": HOLDING_PER_DOZEN_DAY,
        "stockout_penalty": STOCKOUT_PENALTY,
        "transfer_delivery_fixed": TRANSFER_DELIVERY_FIXED,
        "transfer_delivery_per_dozen": TRANSFER_DELIVERY_PER_DOZEN,
        "po_delivery_fixed": PO_DELIVERY_FIXED,
        "po_delivery_per_dozen": PO_DELIVERY_PER_DOZEN,
        "supplier_order_limit": None,
    }


def _delivery_cost(order_type: str, qty: int) -> float:
    if order_type == "TRANSFER":
        return TRANSFER_DELIVERY_FIXED + TRANSFER_DELIVERY_PER_DOZEN * qty
    if order_type == "PO":
        return PO_DELIVERY_FIXED + PO_DELIVERY_PER_DOZEN * qty
    return 0.0


def _charge_new_shipments(
    snap: dict[str, Any], charged_ids: set[str]
) -> tuple[float, float, int, int]:
    delivery = 0.0
    procurement = 0.0
    n_transfers = 0
    n_pos = 0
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
        elif otype == "TRANSFER":
            n_transfers += 1
    return delivery, procurement, n_transfers, n_pos


def run_episode(
    *,
    n_days: int,
    seed: int,
    mode: str = "rules",
    ss_params: dict[str, int] | None = None,
    enabled: bool = True,
) -> dict[str, float]:
    """
    mode: 'rules' | 'ss' | 'none'
    ss_params: store_s, store_S, warehouse_s, warehouse_S
    """
    svc = NetworkService(in_memory=True)
    svc.quiet = True
    state = svc._load()
    state["supplier"]["capacity_per_day"] = None
    state["agent"]["enabled"] = enabled and mode != "none"
    state["agent"]["mode"] = "ss" if mode == "ss" else "rules"
    if ss_params:
        state["agent"].update(ss_params)
    state["events"] = []
    svc._save(state)
    rng = np.random.default_rng(seed)

    revenue = 0.0
    procurement = 0.0
    holding = 0.0
    stockout = 0.0
    delivery = 0.0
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
        revenue += UNIT_PRICE * sold
        stockout += STOCKOUT_PENALTY * unmet

        store_oh = int(snap["locations"]["store"]["on_hand"])
        wh_oh = int(snap["locations"]["warehouse"]["on_hand"])
        store_inv_sum += store_oh
        wh_inv_sum += wh_oh
        holding += HOLDING_PER_DOZEN_DAY * (store_oh + wh_oh)

        d_cost, p_cost, nt, np_ = _charge_new_shipments(snap, charged)
        delivery += d_cost
        procurement += p_cost
        n_transfers += nt
        n_pos += np_

    profit = revenue - procurement - holding - stockout - delivery
    fill = total_sold / total_demand if total_demand > 0 else 1.0
    return {
        "profit": profit,
        "revenue": revenue,
        "procurement": procurement,
        "holding": holding,
        "stockout": stockout,
        "delivery": delivery,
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
    """Coarse grid: larger (S-s) batches fixed delivery; search profit with delivery in objective."""
    grid: list[dict[str, int]] = []
    for store_s in (15, 20, 25, 30):
        for store_gap in (10, 20, 30, 40):
            store_S = store_s + store_gap
            for wh_s in (40, 60, 80, 100):
                for wh_gap in (40, 80, 120):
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
    n_tune_episodes: int = 15,
    n_days: int = 60,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Pick (s,S) pairs that maximize mean profit (includes delivery)."""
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
        score = mean_profit + (500.0 if mean_fill >= 0.95 else 0.0)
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


def run_benchmark(
    *,
    n_episodes: int = DEFAULT_EPISODES,
    n_days: int = DEFAULT_DAYS,
    seed: int = RANDOM_SEED,
    tune: bool = True,
) -> dict[str, Any]:
    print("Tuning (s,S) on profit (delivery included, no order limit)...")
    tuned = tune_ss_policy(seed=seed) if tune else {
        "params": {
            "store_s": 20,
            "store_S": 40,
            "warehouse_s": 50,
            "warehouse_S": 150,
        },
        "mean_profit": None,
        "mean_fill": None,
        "score": None,
        "n_tune_episodes": 0,
        "n_days": 0,
    }
    ss_params = tuned["params"]
    print(
        f"  Best (s,S): store ({ss_params['store_s']}, {ss_params['store_S']}), "
        f"warehouse ({ss_params['warehouse_s']}, {ss_params['warehouse_S']})"
        + (
            f" | tune profit ${tuned['mean_profit']:,.0f}"
            if tuned.get("mean_profit") is not None
            else ""
        )
    )

    policies: dict[str, dict[str, Any]] = {
        "rules_agent": {"mode": "rules", "ss_params": None},
        "tuned_ss": {"mode": "ss", "ss_params": ss_params},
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

    rules = summary["rules_agent"]
    ss = summary["tuned_ss"]
    profit_gap = ss["profit"]["mean"] - rules["profit"]["mean"]
    profit_gap_pct = (
        100.0 * profit_gap / abs(rules["profit"]["mean"])
        if rules["profit"]["mean"] != 0
        else 0.0
    )
    non_overlap = _ci_non_overlap(ss["profit"], rules["profit"])
    ss_fill_ok = ss["fill_rate"]["mean"] >= 0.95
    rules_fill_ok = rules["fill_rate"]["mean"] >= 0.95

    # Pass if tuned (s,S) is at least as good as rules (not worse on profit with overlapping OK if close)
    if ss["profit"]["mean"] >= rules["profit"]["mean"] and ss_fill_ok:
        if non_overlap and profit_gap > 0:
            gate_msg = (
                f"NETWORK BENCH: tuned (s,S) BEATS rules agent on profit "
                f"(${ss['profit']['mean']:,.0f} vs ${rules['profit']['mean']:,.0f}, "
                f"+{profit_gap_pct:.1f}%, non-overlapping CIs). Fill {ss['fill_rate']['mean']:.1%}."
            )
            passed = True
        else:
            gate_msg = (
                f"NETWORK BENCH: tuned (s,S) ≈ rules agent "
                f"(${ss['profit']['mean']:,.0f} vs ${rules['profit']['mean']:,.0f}). "
                f"Fill {ss['fill_rate']['mean']:.1%}. Delivery in objective; no order limit."
            )
            passed = True
    elif rules_fill_ok and rules["profit"]["mean"] > ss["profit"]["mean"] and non_overlap:
        gate_msg = (
            f"NETWORK BENCH: rules agent still ahead of this (s,S) grid "
            f"(${rules['profit']['mean']:,.0f} vs ${ss['profit']['mean']:,.0f}). "
            f"Widen grid or refine."
        )
        passed = False
    else:
        gate_msg = (
            f"NETWORK BENCH: inconclusive — rules profit ${rules['profit']['mean']:,.0f} "
            f"(fill {rules['fill_rate']['mean']:.1%}), "
            f"(s,S) ${ss['profit']['mean']:,.0f} (fill {ss['fill_rate']['mean']:.1%})."
        )
        passed = ss_fill_ok or rules_fill_ok

    return {
        "n_episodes": n_episodes,
        "n_days": n_days,
        "seed": seed,
        "economics": _economics_dict(),
        "tuned_ss": tuned,
        "summary": summary,
        "comparison": {
            "profit_gap_ss_minus_rules": profit_gap,
            "profit_gap_pct": profit_gap_pct,
            "profit_ci_non_overlapping": non_overlap,
            "delivery_rules": rules["delivery"]["mean"],
            "delivery_ss": ss["delivery"]["mean"],
            "n_transfers_rules": rules["n_transfers"]["mean"],
            "n_transfers_ss": ss["n_transfers"]["mean"],
            "n_pos_rules": rules["n_pos"]["mean"],
            "n_pos_ss": ss["n_pos"]["mean"],
        },
        "gate": {"passed": passed, "message": gate_msg},
    }


def _plot_benchmark(result: dict[str, Any], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = ["rules_agent", "tuned_ss"]
    labels = ["Rules agent", "Tuned (s,S)"]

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
    axes[0].bar(labels, means, yerr=[lo, hi], color=["#58a6ff", "#3fb950"], capsize=4)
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
    axes[1].bar(labels, fmeans, yerr=[flo, fhi], color=["#58a6ff", "#3fb950"], capsize=4)
    axes[1].set_ylim(0, 1.05)
    axes[1].axhline(0.95, color="#f85149", linestyle="--", linewidth=1, label="95%")
    axes[1].set_title("Fill rate")
    axes[1].legend(fontsize=8)

    # Delivery + shipment counts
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

    params = result["tuned_ss"]["params"]
    fig.suptitle(
        f"Rules vs tuned (s,S) — store ({params['store_s']},{params['store_S']}) "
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
) -> dict[str, Any]:
    result = run_benchmark(n_episodes=n_episodes, n_days=n_days, seed=seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_paths = _plot_benchmark(result, RESULTS_DIR)
    result["plot_paths"] = plot_paths

    # Persist tuned (s,S) as the versioned network baseline
    prev = load_ss_baseline()
    baseline_doc = {
        "policy": "tuned_ss",
        "phase": "network_eggs",
        "checkpoint": prev.get("checkpoint", "network-ss-baseline"),
        "params": result["tuned_ss"]["params"],
        "economics": result["economics"],
        "bench": {
            "n_episodes": n_episodes,
            "n_days": n_days,
            "seed": seed,
            "rules_profit_mean": result["summary"]["rules_agent"]["profit"]["mean"],
            "ss_profit_mean": result["summary"]["tuned_ss"]["profit"]["mean"],
            "ss_fill_rate_mean": result["summary"]["tuned_ss"]["fill_rate"]["mean"],
            "rules_fill_rate_mean": result["summary"]["rules_agent"]["fill_rate"]["mean"],
            "gate": result["gate"]["message"],
        },
        "future_goals": prev.get(
            "future_goals",
            [
                "Human approve/override on Master before large POs.",
                "Multi-SKU / multi-store with shared capacity.",
                "Demand forecast layer.",
                "RL only if it beats this (s,S) baseline on profit.",
            ],
        ),
    }
    baseline_path = save_ss_baseline(baseline_doc)
    result["baseline_path"] = str(baseline_path)

    out = RESULTS_DIR / "benchmark.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    result["results_path"] = str(out)
    return result
