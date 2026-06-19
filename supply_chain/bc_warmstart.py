"""Behavioral cloning warm-start from the tuned (s, S) baseline."""

from __future__ import annotations

import numpy as np
import torch as th
from stable_baselines3 import PPO

from supply_chain.baselines import load_ss_policy
from supply_chain.config import MAX_ORDER_QTY
from supply_chain import g1_config
from supply_chain.phase import Phase, make_training_env, normalize_phase


def _unwrap_base(env):
    base = env.unwrapped
    while hasattr(base, "unwrapped") and base.unwrapped is not base:
        base = base.unwrapped
    return base


def collect_expert_demonstrations(
    phase: Phase = "g0",
    n_episodes: int = 300,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    phase = normalize_phase(phase)
    policy = load_ss_policy(phase=phase)
    max_order = g1_config.MAX_ORDER_QTY if phase == "g1" else MAX_ORDER_QTY
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []

    for ep in range(n_episodes):
        env = make_training_env(phase=phase, seed=seed + ep)
        obs, _ = env.reset(seed=seed + ep)
        done = False
        period = 0
        while not done:
            base = _unwrap_base(env)
            if phase == "g1":
                order = float(policy.get_action_g1(base)[0])
            else:
                order = float(policy.get_action_g0(base, period)[0])
            expert_action = np.array([order / max_order], dtype=np.float32)
            observations.append(np.asarray(obs, dtype=np.float32))
            actions.append(expert_action)
            obs, _, terminated, truncated, _ = env.step(expert_action)
            done = terminated or truncated
            period += 1

    return np.asarray(observations), np.asarray(actions)


def warmstart_ppo(
    model: PPO,
    phase: Phase = "g0",
    n_episodes: int = 300,
    epochs: int = 15,
    batch_size: int = 256,
) -> None:
    """Imitate (s, S) actions before RL fine-tuning."""
    obs, acts = collect_expert_demonstrations(phase=phase, n_episodes=n_episodes)
    device = model.device
    optimizer = th.optim.Adam(model.policy.parameters(), lr=3e-4)
    loss_fn = th.nn.MSELoss()

    n = len(obs)
    print(f"BC warm-start [{phase}]: {n:,} transitions from {n_episodes} expert episodes")

    for epoch in range(epochs):
        perm = np.random.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            batch_obs = th.as_tensor(obs[idx], device=device)
            batch_acts = th.as_tensor(acts[idx], device=device)

            distribution = model.policy.get_distribution(batch_obs)
            pred = distribution.distribution.mean
            loss = loss_fn(pred, batch_acts)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            batches += 1

        if (epoch + 1) % 5 == 0:
            print(f"  BC epoch {epoch + 1}/{epochs}, loss = {epoch_loss / batches:.6f}")
