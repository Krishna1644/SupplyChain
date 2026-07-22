"""CLI for Phase 1 RL Supply Chain Optimizer."""

from __future__ import annotations

import argparse
import json
import sys

from supply_chain.baselines import load_ss_policy, tune_ss_policy
from supply_chain.config import MODEL_DIR as G0_MODEL_DIR, RESULTS_DIR as G0_RESULTS
from supply_chain import g1_config
from supply_chain.phase import normalize_phase


def _paths(phase: str):
    phase = normalize_phase(phase)
    if phase == "g1":
        return g1_config.MODEL_DIR, g1_config.RESULTS_DIR, "ppo_g1.zip", "ss_baseline_g1.json"
    return G0_MODEL_DIR, G0_RESULTS, "ppo_phase1.zip", "ss_baseline.json"


def cmd_tune(args: argparse.Namespace) -> None:
    phase = normalize_phase(args.phase)
    print(f"Tuning (s, S) baseline for {phase.upper()}...")
    policy, stats = tune_ss_policy(phase=phase)
    print(f"Best policy: s={policy.s:.0f}, S={policy.S:.0f}")
    print(
        f"Mean profit: ${stats.get('mean_profit', -stats['mean_cost']):,.2f}, "
        f"fill rate: {stats['mean_fill_rate']:.1%}, "
        f"mean orders/episode: {stats.get('mean_n_orders', 0):.1f}"
    )


def cmd_train(args: argparse.Namespace) -> None:
    from supply_chain.train import train

    train(
        phase=normalize_phase(args.phase),
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        use_bc_warmstart=not args.no_bc,
        bc_only=args.bc_only,
    )


def cmd_evaluate(args: argparse.Namespace) -> None:
    from supply_chain.evaluate import run_full_evaluation

    phase = normalize_phase(args.phase)
    print(f"Running Monte Carlo evaluation [{phase.upper()}] ({args.episodes} episodes)...")
    results = run_full_evaluation(phase=phase, n_episodes=args.episodes)
    print(results["gate"]["message"])
    _, results_dir, _, _ = _paths(phase)
    print(f"Results saved to {results_dir}")
    for path in results.get("plot_paths", []):
        print(f"  plot: {path}")


def cmd_recommend(args: argparse.Namespace) -> None:
    from supply_chain.recommend import recommend_order

    result = recommend_order(
        on_hand=args.on_hand,
        pipeline=args.pipeline,
        backlog=args.backlog,
        period=args.period,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))


def cmd_status(args: argparse.Namespace) -> None:
    phase = normalize_phase(args.phase)
    model_dir, results_dir, model_name, ss_name = _paths(phase)
    ss_path = model_dir / ss_name
    model_path = model_dir / model_name
    eval_path = results_dir / "evaluation_results.json"

    print(f"Status — {phase.upper()}")
    print("-" * 40)
    print(f"Baseline tuned:     {'yes' if ss_path.exists() else 'no'}")
    print(f"PPO model trained:  {'yes' if model_path.exists() else 'no'}")
    print(f"Evaluation run:     {'yes' if eval_path.exists() else 'no'}")
    if eval_path.exists():
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        print(f"Gate result:        {data['gate']['message']}")


def cmd_network_bench(args: argparse.Namespace) -> None:
    from supply_chain.network_bench import run_full_benchmark

    print(
        f"Running bread network bench ({args.episodes} episodes x {args.days} days)..."
    )
    print(
        "  Opponent: frozen tuned (s,S) from config/network_ss_baseline.json | "
        "delivery in profit | beat = higher profit + non-overlapping CIs + fill>=95%"
    )
    if args.retune:
        print("  Challenger: retuned (s,S) grid search")
    else:
        print("  Challenger: hand rules agent")
    result = run_full_benchmark(
        n_episodes=args.episodes,
        n_days=args.days,
        seed=args.seed,
        retune=args.retune,
        update_baseline=args.update_baseline,
    )
    print(result["gate"]["message"])
    bp = result["baseline"]["params"]
    print(
        f"  Baseline (s,S): store ({bp['store_s']}, {bp['store_S']}), "
        f"warehouse ({bp['warehouse_s']}, {bp['warehouse_S']})"
    )
    base = result["summary"]["baseline_ss"]
    chall_key = result["challenger"]
    chall = result["summary"][chall_key]
    print(
        f"  Baseline profit ${base['profit']['mean']:,.0f}  "
        f"fill {base['fill_rate']['mean']:.1%}  "
        f"delivery ${base['delivery']['mean']:,.0f}  "
        f"transfers {base['n_transfers']['mean']:.1f}"
    )
    print(
        f"  Challenger ({chall_key}) profit ${chall['profit']['mean']:,.0f}  "
        f"fill {chall['fill_rate']['mean']:.1%}  "
        f"delivery ${chall['delivery']['mean']:,.0f}  "
        f"transfers {chall['n_transfers']['mean']:.1f}"
    )
    print(f"Results: {result['results_path']}")
    if result.get("baseline_updated"):
        print(f"Baseline UPDATED: {result['baseline_path']}")
    for path in result.get("plot_paths", []):
        print(f"  plot: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL Supply Chain Optimizer")
    parser.add_argument(
        "--phase",
        choices=["g0", "g1"],
        default="g0",
        help="g0 = stationary/fixed lead time; g1 = stochastic lead times + capacity",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("tune", help="Grid-search tune (s, S) baseline")
    sub.add_parser("status", help="Show pipeline status")

    p_train = sub.add_parser("train", help="Train PPO agent")
    p_train.add_argument("--timesteps", type=int, default=None)
    p_train.add_argument("--n-envs", type=int, default=4)
    p_train.add_argument("--no-bc", action="store_true", help="Skip BC warm-start")
    p_train.add_argument(
        "--bc-only",
        action="store_true",
        help="BC warm-start only; skip PPO fine-tuning (recommended for G1)",
    )

    p_hpo = sub.add_parser("hpo", help="Optuna HPO + full train (G1 only)")
    p_hpo.add_argument("--trials", type=int, default=30)
    p_hpo.add_argument("--trial-steps", type=int, default=200_000)
    p_hpo.add_argument("--full-steps", type=int, default=1_000_000)
    p_hpo.add_argument("--n-envs", type=int, default=8)
    p_hpo.add_argument("--study-name", type=str, default="g1_ppo_hpo")
    p_hpo.add_argument("--skip-hpo", action="store_true", help="Train best trial only")
    p_hpo.add_argument("--no-bc", action="store_true", help="Skip BC warm-start")

    p_eval = sub.add_parser("evaluate", help="Monte Carlo eval + gate")
    p_eval.add_argument("--episodes", type=int, default=1000)

    p_rec = sub.add_parser("recommend", help="Get order recommendation for planner")
    p_rec.add_argument("--on-hand", type=float, required=True, help="Current on-hand inventory")
    p_rec.add_argument(
        "--pipeline",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("D1", "D2", "D3"),
        help="Pipeline arrivals for next 3 days (lead time=3)",
    )
    p_rec.add_argument("--backlog", type=float, default=0.0)
    p_rec.add_argument("--period", type=int, default=0)
    p_rec.add_argument("--seed", type=int, default=42)

    sub.add_parser("dashboard", help="Start bread network + planner dashboards")

    p_net = sub.add_parser(
        "network-bench",
        help="Challenge frozen tuned (s,S) baseline (delivery costs; beat = profit+CIs+fill)",
    )
    p_net.add_argument("--episodes", type=int, default=100)
    p_net.add_argument("--days", type=int, default=90)
    p_net.add_argument("--seed", type=int, default=42)
    p_net.add_argument(
        "--retune",
        action="store_true",
        help="Grid-search a new (s,S) as challenger instead of the rules agent",
    )
    p_net.add_argument(
        "--update-baseline",
        action="store_true",
        help="If --retune challenger beats frozen baseline, write new config/network_ss_baseline.json",
    )

    args = parser.parse_args(argv)

    if args.command == "tune":
        cmd_tune(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "hpo":
        if normalize_phase(args.phase) != "g1":
            print("HPO is only supported for --phase g1")
            return 1
        from supply_chain.hpo import run_hpo_pipeline

        out = run_hpo_pipeline(
            n_trials=args.trials,
            trial_timesteps=args.trial_steps,
            full_timesteps=args.full_steps,
            n_envs=args.n_envs,
            study_name=args.study_name,
            skip_hpo=args.skip_hpo,
            use_bc_warmstart=not args.no_bc,
        )
        print(out["gate"]["message"])
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "recommend":
        cmd_recommend(args)
    elif args.command == "status":
        cmd_status(args)
    elif args.command == "dashboard":
        from supply_chain.dashboard.app import run_dashboard

        run_dashboard()
    elif args.command == "network-bench":
        cmd_network_bench(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
