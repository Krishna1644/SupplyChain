"""Optuna hyperparameter search for G1 PPO — optimizes held-out eval profit."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import optuna
from optuna.trial import TrialState

from supply_chain import g1_config
from supply_chain.evaluate import evaluate_ppo
from supply_chain.train import DEFAULT_HYPERPARAMS, PPOHyperparams, train


def _study_dir(study_name: str) -> Path:
    return g1_config.MODEL_DIR / "hpo" / study_name


def hyperparams_from_dict(params: dict) -> PPOHyperparams:
    merged = asdict(DEFAULT_HYPERPARAMS)
    merged.update({k: v for k, v in params.items() if k in merged})
    return PPOHyperparams(**merged)


def suggest_hyperparams(trial: optuna.Trial) -> PPOHyperparams:
    return PPOHyperparams(
        learning_rate=trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
        n_steps=trial.suggest_categorical("n_steps", [512, 1024, 2048, 4096]),
        batch_size=trial.suggest_categorical("batch_size", [64, 128, 256]),
        n_epochs=trial.suggest_int("n_epochs", 5, 15),
        gamma=trial.suggest_float("gamma", 0.95, 0.999),
        gae_lambda=trial.suggest_float("gae_lambda", 0.9, 0.99),
        clip_range=trial.suggest_float("clip_range", 0.1, 0.3),
        ent_coef=trial.suggest_float("ent_coef", 0.001, 0.1, log=True),
        norm_reward=trial.suggest_categorical("norm_reward", [True, False]),
    )


def _save_trial_record(
    study_dir: Path,
    trial_number: int,
    hyperparams: PPOHyperparams,
    mean_profit: float,
    mean_fill_rate: float,
) -> None:
    record = {
        "trial_number": trial_number,
        "hyperparams": asdict(hyperparams),
        "mean_profit": mean_profit,
        "mean_fill_rate": mean_fill_rate,
    }
    path = study_dir / f"trial_{trial_number:03d}.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def export_best_trial(study_name: str = "g1_ppo_hpo") -> dict[str, Any] | None:
    """Write best_trial.json from completed trials in the Optuna DB (recovery / early exit)."""
    study_dir = _study_dir(study_name)
    db_path = study_dir / "optuna.db"
    if not db_path.exists():
        return None

    storage = f"sqlite:///{db_path}"
    study = optuna.load_study(study_name=study_name, storage=storage)
    completed = [
        t for t in study.trials if t.state == TrialState.COMPLETE and t.value is not None
    ]
    if not completed:
        return None

    best = study.best_trial
    best_hp = hyperparams_from_dict(best.params)
    summary = {
        "study_name": study_name,
        "best_trial_number": best.number,
        "best_mean_profit": best.value,
        "hyperparams": asdict(best_hp),
        "n_trials_completed": len(completed),
        "n_trials_total": len(study.trials),
        "note": "Exported from Optuna DB — study may still be in progress.",
    }
    best_path = study_dir / "best_trial.json"
    best_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def hpo_status(study_name: str = "g1_ppo_hpo") -> dict[str, Any]:
    """Summarize HPO progress for Colab status checks."""
    study_dir = _study_dir(study_name)
    db_path = study_dir / "optuna.db"
    out: dict[str, Any] = {
        "study_dir": str(study_dir),
        "optuna_db": db_path.exists(),
        "best_trial_json": (study_dir / "best_trial.json").exists(),
        "trial_json_files": len(list(study_dir.glob("trial_*.json"))),
    }
    if not db_path.exists():
        return out

    storage = f"sqlite:///{db_path}"
    study = optuna.load_study(study_name=study_name, storage=storage)
    completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
    running = [t for t in study.trials if t.state == TrialState.RUNNING]
    failed = [t for t in study.trials if t.state == TrialState.FAIL]

    out.update(
        {
            "trials_total": len(study.trials),
            "trials_complete": len(completed),
            "trials_running": len(running),
            "trials_failed": len(failed),
        }
    )
    if completed:
        best = study.best_trial
        out["best_so_far"] = {"trial": best.number, "profit": best.value}
    return out


def run_optuna_study(
    n_trials: int = 30,
    trial_timesteps: int = 200_000,
    n_envs: int = 8,
    eval_episodes: int = 150,
    use_bc_warmstart: bool = True,
    study_name: str = "g1_ppo_hpo",
    seed: int = g1_config.RANDOM_SEED,
) -> dict[str, Any]:
    """Run Optuna search; objective = mean eval profit on held-out episodes."""
    study_dir = _study_dir(study_name)
    study_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{study_dir / 'optuna.db'}"

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
    )

    already = len(study.trials)
    remaining = max(0, n_trials - already)
    if remaining == 0:
        print(f"HPO already has {already} trials — finalizing best_trial.json")
        summary = export_best_trial(study_name)
        if summary is None:
            raise RuntimeError("No completed Optuna trials — check logs for failures.")
        print(json.dumps(summary, indent=2))
        return summary

    print(f"Resuming HPO: {already} trials done, running {remaining} more (target {n_trials} total)")

    def objective(trial: optuna.Trial) -> float:
        hp = suggest_hyperparams(trial)
        trial_dir = study_dir / f"trial_{trial.number:03d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        model_stem = trial_dir / "ppo_g1"
        stats_path = trial_dir / "vec_normalize.pkl"

        print(f"\n{'=' * 60}")
        print(f"Trial {trial.number} — {asdict(hp)}")
        print(f"{'=' * 60}")

        train(
            phase="g1",
            total_timesteps=trial_timesteps,
            n_envs=n_envs,
            seed=seed + trial.number,
            use_bc_warmstart=use_bc_warmstart,
            hyperparams=hp,
            model_path=model_stem,
            stats_path=stats_path,
            log_dir=trial_dir / "csv_logs",
            verbose=0,
        )

        eval_result = evaluate_ppo(
            phase="g1",
            n_episodes=eval_episodes,
            seed=seed + 10_000 + trial.number,
            model_path=Path(f"{model_stem}.zip"),
            stats_path=stats_path,
        )
        mean_profit = float(np.mean(eval_result["profits"]))
        mean_fill = float(np.mean(eval_result["fill_rates"]))
        _save_trial_record(study_dir, trial.number, hp, mean_profit, mean_fill)

        print(f"Trial {trial.number} -> profit=${mean_profit:,.1f}, fill={mean_fill:.1%}")
        export_best_trial(study_name)  # checkpoint best-so-far to Drive after each trial
        return mean_profit

    study.optimize(objective, n_trials=remaining, show_progress_bar=True)

    summary = export_best_trial(study_name)
    if summary is None:
        raise RuntimeError("No completed Optuna trials — check logs for failures.")

    print(f"\nBest trial #{summary['best_trial_number']}: profit=${summary['best_mean_profit']:,.1f}")
    print(f"Saved -> {study_dir / 'best_trial.json'}")
    return summary


def load_best_hyperparams(study_name: str = "g1_ppo_hpo") -> PPOHyperparams:
    best_path = _study_dir(study_name) / "best_trial.json"
    if not best_path.exists():
        export_best_trial(study_name)
    if not best_path.exists():
        raise FileNotFoundError(
            f"Missing {best_path}. Run HPO first (section 4) and wait for trials to complete."
        )
    data = json.loads(best_path.read_text(encoding="utf-8"))
    return hyperparams_from_dict(data["hyperparams"])


def train_best_trial(
    study_name: str = "g1_ppo_hpo",
    total_timesteps: int = 1_000_000,
    n_envs: int = 8,
    use_bc_warmstart: bool = True,
    seed: int = g1_config.RANDOM_SEED,
) -> Path:
    """Train production model with best HPO hyperparameters."""
    hp = load_best_hyperparams(study_name)
    best_path = _study_dir(study_name) / "best_trial.json"
    print(f"Training with best trial from {best_path}")
    print(json.dumps(asdict(hp), indent=2))

    model_path = g1_config.MODEL_DIR / "ppo_g1"
    stats_path = g1_config.MODEL_DIR / "vec_normalize.pkl"
    g1_config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train(
        phase="g1",
        total_timesteps=total_timesteps,
        n_envs=n_envs,
        seed=seed,
        use_bc_warmstart=use_bc_warmstart,
        hyperparams=hp,
        model_path=model_path,
        stats_path=stats_path,
        log_dir=g1_config.MODEL_DIR / "csv_logs",
        verbose=1,
    )

    # Copy best-trial metadata alongside production model for audit trail
    manifest = json.loads(best_path.read_text(encoding="utf-8"))
    manifest["full_train_timesteps"] = total_timesteps
    out = g1_config.MODEL_DIR / "production_train_config.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return model_path


def run_hpo_pipeline(
    n_trials: int = 30,
    trial_timesteps: int = 200_000,
    full_timesteps: int = 1_000_000,
    n_envs: int = 8,
    hpo_eval_episodes: int = 150,
    final_eval_episodes: int = 1_000,
    use_bc_warmstart: bool = True,
    study_name: str = "g1_ppo_hpo",
    skip_hpo: bool = False,
    seed: int = g1_config.RANDOM_SEED,
) -> dict[str, Any]:
    """End-to-end: HPO -> full train -> gate evaluation."""
    from supply_chain.evaluate import run_full_evaluation

    hpo_summary = None
    if not skip_hpo:
        hpo_summary = run_optuna_study(
            n_trials=n_trials,
            trial_timesteps=trial_timesteps,
            n_envs=n_envs,
            eval_episodes=hpo_eval_episodes,
            use_bc_warmstart=use_bc_warmstart,
            study_name=study_name,
            seed=seed,
        )
    else:
        hpo_summary = json.loads(
            (_study_dir(study_name) / "best_trial.json").read_text(encoding="utf-8")
        )

    train_best_trial(
        study_name=study_name,
        total_timesteps=full_timesteps,
        n_envs=n_envs,
        use_bc_warmstart=use_bc_warmstart,
        seed=seed,
    )
    results = run_full_evaluation(phase="g1", n_episodes=final_eval_episodes, seed=seed)
    return {"hpo_summary": hpo_summary, "gate": results["gate"], "results": results}
