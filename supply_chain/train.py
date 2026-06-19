"""Train PPO agent for G0 or G1 inventory control."""

from __future__ import annotations

import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from supply_chain.config import MODEL_DIR as G0_MODEL_DIR, RANDOM_SEED, TOTAL_TIMESTEPS
from supply_chain import g1_config
from supply_chain.bc_warmstart import warmstart_ppo
from supply_chain.phase import Phase, make_training_env, normalize_phase


@dataclass
class PPOHyperparams:
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.05
    norm_reward: bool = True


DEFAULT_HYPERPARAMS = PPOHyperparams()


class ProgressCallback(BaseCallback):
    def __init__(self, log_freq: int = 25_000):
        super().__init__()
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        if self.num_timesteps % self.log_freq == 0:
            infos = self.locals.get("infos", [{}])
            ep_rewards = [info["episode"]["r"] for info in infos if "episode" in info]
            if ep_rewards:
                print(f"  [{self.num_timesteps:>7,} steps] mean_ep_reward = {np.mean(ep_rewards):,.0f}")
        return True


def _paths(phase: Phase) -> tuple[Path, Path, Path, int]:
    if phase == "g1":
        g1_config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        return (
            g1_config.MODEL_DIR,
            g1_config.MODEL_DIR / "ppo_g1",
            g1_config.MODEL_DIR / "vec_normalize.pkl",
            g1_config.TOTAL_TIMESTEPS,
        )
    return G0_MODEL_DIR, G0_MODEL_DIR / "ppo_phase1", G0_MODEL_DIR / "vec_normalize.pkl", TOTAL_TIMESTEPS


def train(
    phase: Phase = "g0",
    total_timesteps: int | None = None,
    n_envs: int = 4,
    seed: int = RANDOM_SEED,
    use_bc_warmstart: bool = True,
    hyperparams: PPOHyperparams | None = None,
    model_path: Path | None = None,
    stats_path: Path | None = None,
    log_dir: Path | None = None,
    verbose: int = 1,
    bc_episodes: int = 300,
    bc_epochs: int = 15,
) -> Path:
    phase = normalize_phase(phase)
    hp = hyperparams or DEFAULT_HYPERPARAMS
    model_dir, default_model_path, default_stats_path, default_steps = _paths(phase)
    total_timesteps = total_timesteps or default_steps
    model_path = model_path or default_model_path
    stats_path = stats_path or default_stats_path
    log_dir = log_dir or (model_dir / "csv_logs")
    model_dir.mkdir(parents=True, exist_ok=True)

    def _make_monitored_env(s: int):
        def _init():
            return Monitor(make_training_env(phase=phase, seed=s))

        return _init

    if n_envs > 1 and sys.platform != "win32":
        vec_env = SubprocVecEnv([_make_monitored_env(seed + i) for i in range(n_envs)])
    else:
        if n_envs > 1:
            print("Note: using DummyVecEnv on Windows (SubprocVecEnv is unreliable).")
        vec_env = DummyVecEnv([_make_monitored_env(seed + i) for i in range(n_envs)])

    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=hp.norm_reward,
        clip_obs=10.0,
        gamma=hp.gamma,
    )

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=hp.learning_rate,
        n_steps=hp.n_steps,
        batch_size=hp.batch_size,
        n_epochs=hp.n_epochs,
        gamma=hp.gamma,
        gae_lambda=hp.gae_lambda,
        clip_range=hp.clip_range,
        ent_coef=hp.ent_coef,
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=None,
        verbose=verbose,
        seed=seed,
    )

    os.makedirs(log_dir, exist_ok=True)
    model.set_logger(configure(str(log_dir), ["stdout", "csv"]))

    print("=" * 60)
    print(f"Training PPO [{phase.upper()}] — {total_timesteps:,} timesteps, {n_envs} envs")
    print(f"  Obs: {vec_env.observation_space.shape}, Act: {vec_env.action_space.shape}")
    print(f"  norm_reward={hp.norm_reward}, ent_coef={hp.ent_coef}, lr={hp.learning_rate}")
    print("=" * 60)

    if use_bc_warmstart:
        warmstart_ppo(model, phase=phase, n_episodes=bc_episodes, epochs=bc_epochs)

    callback = ProgressCallback() if verbose else None
    model.learn(total_timesteps=total_timesteps, callback=callback)
    model.save(str(model_path))
    with open(stats_path, "wb") as f:
        pickle.dump(vec_env, f)

    vec_env.close()
    print(f"\nModel saved -> {model_path}.zip")
    print(f"VecNormalize saved -> {stats_path}")
    return model_path
