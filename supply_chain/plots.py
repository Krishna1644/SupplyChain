"""Generate evaluation plots for Phase 1."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from supply_chain.config import RESULTS_DIR


def generate_evaluation_plots(results: dict, output_dir: Path | None = None) -> list[Path]:
    output_dir = output_dir or RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    sns.set_theme(style="whitegrid", context="talk")

    # 1. Cost boxplot
    fig, ax = plt.subplots(figsize=(8, 5))
    data = [
        results["baseline"]["costs"],
        results["rl"]["costs"],
    ]
    ax.boxplot(data, tick_labels=["(s, S) Baseline", "PPO Agent"])
    ax.set_ylabel("Total Cost ($)")
    ax.set_title("Phase 1 — Total Operational Cost (1,000 episodes)")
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
        label="PPO Agent",
        color="#4c78a8",
    )
    ax.axhline(0.95, color="gray", linestyle="--", linewidth=1, label="95% fill target")
    ax.set_xlabel("Total Cost ($)")
    ax.set_ylabel("Fill Rate")
    ax.set_title("Cost vs Service Level Trade-off")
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
    axes[0].set_title("Sample Episode — (s, S) Baseline")
    axes[0].legend(loc="upper right")

    axes[1].plot(days, rl_traj["inventories"], label="On-hand inventory", color="#4c78a8")
    axes[1].plot(days, rl_traj["orders"], label="Order quantity", color="#72b7b2", alpha=0.8)
    axes[1].set_xlabel("Day")
    axes[1].set_ylabel("Units")
    axes[1].set_title("Sample Episode — PPO Agent")
    axes[1].legend(loc="upper right")

    path = output_dir / "inventory_tracking.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    # 4. Reward distribution (negative cost proxy)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(results["baseline"]["profits"], bins=40, alpha=0.55, label="(s, S) profit", color="#e45756")
    ax.hist(results["rl"]["profits"], bins=40, alpha=0.55, label="PPO profit", color="#4c78a8")
    ax.set_xlabel("Total Profit ($)")
    ax.set_ylabel("Episode count")
    ax.set_title("Profit Distribution")
    ax.legend()
    path = output_dir / "reward_distribution.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(path)

    return saved
