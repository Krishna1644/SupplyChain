"""Generate evaluation plots for G0 and G1."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from supply_chain.config import FIXED_ORDER_COST, RESULTS_DIR
from supply_chain.phase import Phase


def generate_evaluation_plots(
    results: dict,
    output_dir: Path | None = None,
    phase: Phase = "g0",
) -> list[Path]:
    output_dir = output_dir or RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    phase_label = phase.upper()
    agent_label = results.get("rl", {}).get("label", "Agent")
    if agent_label == "ppo":
        agent_label = "BC Agent"

    sns.set_theme(style="whitegrid", context="talk")

    # 1. Cost boxplot
    fig, ax = plt.subplots(figsize=(8, 5))
    data = [
        results["baseline"]["costs"],
        results["rl"]["costs"],
    ]
    ax.boxplot(data, tick_labels=["(s, S) Baseline", agent_label])
    ax.set_ylabel("Total Cost ($)")
    ax.set_title(f"{phase_label} — Total Operational Cost ({results.get('n_episodes', 1000):,} episodes)")
    path = output_dir / "cost_boxplot.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # 2. Service level scatter
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        results["baseline"]["costs"],
        results["baseline"]["fill_rates"],
        alpha=0.35,
        s=18,
        label="(s, S) Baseline",
        color="#e45756",
    )
    ax.scatter(
        results["rl"]["costs"],
        results["rl"]["fill_rates"],
        alpha=0.35,
        s=18,
        label=agent_label,
        color="#4c78a8",
    )
    ax.axhline(0.95, color="gray", linestyle="--", linewidth=1, label="95% fill target")
    ax.set_xlabel("Total Cost ($)")
    ax.set_ylabel("Fill Rate")
    ax.set_title(f"{phase_label} — Cost vs Service Level Trade-off")
    ax.legend()
    path = output_dir / "service_level_scatter.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # 3. Sample inventory trajectory
    rl_traj = results["rl"]["sample_trajectory"]
    base_traj = results["baseline"]["sample_trajectory"]
    days = np.arange(len(rl_traj["inventories"]))

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(days, base_traj["inventories"], label="On-hand inventory", color="#e45756")
    axes[0].plot(days, base_traj["orders"], label="Order quantity", color="#f58518", alpha=0.8)
    axes[0].set_ylabel("Units")
    axes[0].set_title(f"{phase_label} — Sample Episode: (s, S) Baseline")
    axes[0].legend(loc="upper right")

    axes[1].plot(days, rl_traj["inventories"], label="On-hand inventory", color="#4c78a8")
    axes[1].plot(days, rl_traj["orders"], label="Order quantity", color="#72b7b2", alpha=0.8)
    axes[1].set_xlabel("Day")
    axes[1].set_ylabel("Units")
    axes[1].set_title(f"{phase_label} — Sample Episode: {agent_label}")
    axes[1].legend(loc="upper right")

    path = output_dir / "inventory_tracking.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # 4. Profit distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(results["baseline"]["profits"], bins=40, alpha=0.55, label="(s, S) profit", color="#e45756")
    ax.hist(results["rl"]["profits"], bins=40, alpha=0.55, label=f"{agent_label} profit", color="#4c78a8")
    ax.set_xlabel("Total Profit ($)")
    ax.set_ylabel("Episode count")
    ax.set_title(f"{phase_label} — Profit Distribution")
    ax.legend()
    path = output_dir / "reward_distribution.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # 5. Order frequency (periods with a non-zero order)
    if "n_orders" in results["baseline"]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.boxplot(
            [
                results["baseline"]["n_orders"],
                results["rl"]["n_orders"],
            ],
            tick_labels=["(s, S) Baseline", agent_label],
        )
        ax.set_ylabel("Non-zero orders per episode")
        ax.set_title(f"{phase_label} — Order Frequency (K=${FIXED_ORDER_COST:.0f} fixed cost per order)")
        path = output_dir / "order_frequency.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

    return saved
