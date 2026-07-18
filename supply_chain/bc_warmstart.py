"""Behavioral cloning warm-start from the tuned (s, S) baseline."""

from __future__ import annotations

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from supply_chain.baselines import SSPolicy, load_ss_policy
from supply_chain.config import MAX_ORDER_QTY
from supply_chain import g1_config
from supply_chain.phase import Phase, normalize_phase


def _unwrap_base(env):
    base = env.unwrapped
    while hasattr(base, "unwrapped") and base.unwrapped is not base:
        base = base.unwrapped
    return base


def _reset_vec_env(vec_env: VecNormalize, seed: int) -> np.ndarray:
    """Reset VecNormalize; seed sub-envs first (SB3 wrappers reject ``seed=`` on reset)."""
    venv = vec_env.venv
    if hasattr(venv, "seed"):
        venv.seed(seed)
    return vec_env.reset()


def _expert_unit_actions(
    vec_env: VecNormalize,
    policy: SSPolicy,
    phase: Phase,
    periods: list[int],
    n_envs: int,
    action_dim: int,
) -> np.ndarray:
    """Expert (s, S) actions for each sub-env; works with DummyVecEnv and SubprocVecEnv."""
    step_actions = np.zeros((n_envs, action_dim), dtype=np.float32)
    venv = vec_env.venv

    if hasattr(venv, "envs"):
        for i in range(n_envs):
            base = _unwrap_base(venv.envs[i])
            if phase == "g1":
                step_actions[i, 0] = policy.unit_action_g1(base.on_hand, base.pipeline, base.backlog)
            else:
                step_actions[i, 0] = policy.unit_action_g0(base, periods[i])
        return step_actions

    if phase == "g1":
        on_hands = venv.get_attr("on_hand")
        pipelines = venv.get_attr("pipeline")
        backlogs = venv.get_attr("backlog")
        for i in range(n_envs):
            step_actions[i, 0] = policy.unit_action_g1(on_hands[i], pipelines[i], backlogs[i])
        return step_actions

    # G0 + SubprocVecEnv: read CoreEnv state from worker processes
    x_list = venv.get_attr("X")
    y_list = venv.get_attr("Y")
    u_list = venv.get_attr("U")
    network_list = venv.get_attr("network")
    for i in range(n_envs):
        node = network_list[i].main_nodes[0]
        node_idx = network_list[i].node_map[node]
        period = periods[i]
        on_hand = float(x_list[i][period, node_idx])
        in_transit = float(np.sum(y_list[i][period, :]))
        backlog = float(np.sum(u_list[i][period - 1, :])) if period > 0 else 0.0
        inv_pos = on_hand + in_transit - backlog
        if inv_pos < policy.s:
            order = min(max(0.0, policy.S - inv_pos), policy.max_order)
        else:
            order = 0.0
        step_actions[i, 0] = float(order / policy.max_order)
    return step_actions


def _compute_mc_returns(rewards: list[float], gamma: float) -> list[float]:
    """Monte Carlo returns G_t using rewards in the scale PPO observes."""
    returns: list[float] = []
    running = 0.0
    for reward in reversed(rewards):
        running = reward + gamma * running
        returns.append(running)
    returns.reverse()
    return returns


def collect_expert_demonstrations(
    vec_env: VecNormalize,
    phase: Phase = "g0",
    n_episodes: int = 300,
    seed: int = 0,
    gamma: float = 0.99,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll out (s, S) expert trajectories through the training VecNormalize wrapper."""
    phase = normalize_phase(phase)
    policy = load_ss_policy(phase=phase)

    vec_env.training = True
    n_envs = vec_env.num_envs
    action_dim = vec_env.action_space.shape[0]

    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    returns: list[float] = []

    ep_rewards: list[list[float]] = [[] for _ in range(n_envs)]
    ep_obs: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
    ep_acts: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
    periods = [0] * n_envs
    episodes_done = 0

    obs = _reset_vec_env(vec_env, seed=seed)

    while episodes_done < n_episodes:
        step_actions = _expert_unit_actions(vec_env, policy, phase, periods, n_envs, action_dim)
        new_obs, rewards, dones, _ = vec_env.step(step_actions)

        for i in range(n_envs):
            ep_obs[i].append(obs[i].copy())
            ep_acts[i].append(step_actions[i].copy())
            ep_rewards[i].append(float(rewards[i]))

            if dones[i]:
                mc = _compute_mc_returns(ep_rewards[i], gamma)
                observations.extend(ep_obs[i])
                actions.extend(ep_acts[i])
                returns.extend(mc)
                episodes_done += 1
                ep_obs[i], ep_acts[i], ep_rewards[i] = [], [], []
                periods[i] = 0
            else:
                periods[i] += 1

        obs = new_obs

    return (
        np.asarray(observations, dtype=np.float32),
        np.asarray(actions, dtype=np.float32),
        np.asarray(returns, dtype=np.float32),
    )


def warmstart_ppo(
    model: PPO,
    vec_env: VecNormalize,
    phase: Phase = "g0",
    n_episodes: int = 300,
    epochs: int = 15,
    batch_size: int = 256,
    seed: int = 0,
    value_loss_coef: float = 0.5,
) -> None:
    """Imitate (s, S) actions and pretrain the critic on expert Monte Carlo returns."""
    gamma = float(model.gamma)
    obs, acts, rets = collect_expert_demonstrations(
        vec_env,
        phase=phase,
        n_episodes=n_episodes,
        seed=seed,
        gamma=gamma,
    )
    device = model.device
    optimizer = th.optim.Adam(model.policy.parameters(), lr=3e-4)
    loss_fn = th.nn.MSELoss()

    n = len(obs)
    print(
        f"BC warm-start [{phase}]: {n:,} transitions from {n_episodes} expert episodes "
        f"(VecNormalize-aligned, joint actor+critic)"
    )

    for epoch in range(epochs):
        perm = np.random.permutation(n)
        epoch_action_loss = 0.0
        epoch_value_loss = 0.0
        batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            batch_obs = th.as_tensor(obs[idx], device=device)
            batch_acts = th.as_tensor(acts[idx], device=device)
            batch_rets = th.as_tensor(rets[idx], device=device)

            distribution = model.policy.get_distribution(batch_obs)
            pred_actions = distribution.distribution.mean
            action_loss = loss_fn(pred_actions, batch_acts)

            pred_values = model.policy.predict_values(batch_obs).flatten()
            value_loss = loss_fn(pred_values, batch_rets)

            loss = action_loss + value_loss_coef * value_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_action_loss += float(action_loss.item())
            epoch_value_loss += float(value_loss.item())
            batches += 1

        if (epoch + 1) % 5 == 0:
            print(
                f"  BC epoch {epoch + 1}/{epochs}, "
                f"action_loss = {epoch_action_loss / batches:.6f}, "
                f"value_loss = {epoch_value_loss / batches:.6f}"
            )
