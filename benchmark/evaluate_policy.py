"""
Policy Evaluation Suite
========================
Rigorous evaluation of imitation learning policies.

Functions:
    evaluate_policy          — Success rate, mean return, episode length
    compare_policies         — Side-by-side comparison table
    compute_compounding_error — BC error accumulation over horizon
    compute_state_coverage   — 2D state space coverage
"""

import numpy as np
from typing import Dict, Callable, Optional


def evaluate_policy(agent, env, n_episodes=100, max_steps=500,
                    render=False) -> Dict:
    """
    Evaluate an agent over multiple episodes.

    Args:
        agent      : Object with .predict(state) -> action.
        env        : Environment with reset() / step().
        n_episodes : Number of evaluation episodes.
        max_steps  : Maximum steps per episode.
        render     : Call env.render_ascii() if True.

    Returns:
        dict with keys:
            mean_return        (float): Average episode return.
            std_return         (float): Std dev of episode returns.
            success_rate       (float): % of episodes reaching max_steps.
            mean_episode_length (float)
            returns            (list[float])
    """
    returns = []
    lengths = []
    successes = 0

    for _ in range(n_episodes):
        state = env.reset()
        ep_return = 0.0
        t = 0
        done = False

        while not done and t < max_steps:
            action = agent.predict(state)
            if hasattr(action, "__iter__"):
                action_val = float(action[0]) if len(action) == 1 else action
            else:
                action_val = float(action)
            state, reward, done, _ = env.step(action_val)
            ep_return += reward
            t += 1
            if render:
                try:
                    env.render_ascii()
                except AttributeError:
                    pass

        returns.append(ep_return)
        lengths.append(t)
        if t >= max_steps:
            successes += 1

    return {
        "mean_return":         float(np.mean(returns)),
        "std_return":          float(np.std(returns)),
        "success_rate":        100.0 * successes / n_episodes,
        "mean_episode_length": float(np.mean(lengths)),
        "returns":             returns,
    }


def compare_policies(policies_dict: Dict, env, n_episodes: int = 100,
                     max_steps: int = 500) -> Dict:
    """
    Evaluate and compare multiple policies side by side.

    Args:
        policies_dict : {name: agent} mapping.
        env           : Shared environment.
        n_episodes    : Eval episodes per policy.
        max_steps     : Max steps per episode.

    Returns:
        results dict {name: metrics_dict}
    """
    results = {}
    width = max(len(n) for n in policies_dict) + 2

    print(f"\n{'Policy':<{width}} {'Success%':>10} {'Mean Return':>13} "
          f"{'Std Return':>12} {'Mean Length':>13}")
    print("-" * (width + 52))

    for name, agent in policies_dict.items():
        metrics = evaluate_policy(agent, env, n_episodes=n_episodes,
                                  max_steps=max_steps)
        results[name] = metrics
        print(f"{name:<{width}} {metrics['success_rate']:>9.1f}% "
              f"{metrics['mean_return']:>13.2f} "
              f"{metrics['std_return']:>12.2f} "
              f"{metrics['mean_episode_length']:>13.1f}")

    return results


def compute_compounding_error(bc_agent, expert_fn: Callable,
                              env, n_steps: int = 1000,
                              n_seeds: int = 10) -> Dict:
    """
    Quantify how BC error compounds over a long horizon.

    For each seed, both BC and expert are run from the same initial state.
    Compounding error = ||s_t^BC - s_t^expert||_2 at each timestep t.

    Args:
        bc_agent  : Trained BehaviorCloningAgent.
        expert_fn : Callable(state) -> action.
        env       : Environment.
        n_steps   : Horizon to evaluate.
        n_seeds   : Number of seeds for averaging.

    Returns:
        dict:
            'horizon'           (np.ndarray): [n_steps]
            'bc_error'          (np.ndarray): Mean state divergence per step.
            'bc_cumulative_error' (np.ndarray): Cumulative divergence.
    """
    all_errors = []

    for seed in range(n_seeds):
        np.random.seed(seed)
        state_bc     = env.reset()
        state_expert = state_bc.copy()

        errors = []
        for _ in range(n_steps):
            # Expert step (in parallel simulation)
            a_expert = expert_fn(state_expert)
            if not hasattr(a_expert, "__iter__"):
                a_expert = [a_expert]
            _, _, done_e, _ = env.step(float(a_expert[0]))

            # BC step
            a_bc = bc_agent.predict(state_bc)
            if hasattr(a_bc, "__iter__"):
                a_bc_val = float(a_bc[0])
            else:
                a_bc_val = float(a_bc)

            # Step BC in same env — use a separate state tracker
            # (re-simulate independently)
            next_bc = _simulate_step(env, state_bc, a_bc_val)
            next_ex = _simulate_step(env, state_expert, float(a_expert[0]))

            error = float(np.linalg.norm(next_bc - next_ex))
            errors.append(error)

            state_bc     = next_bc
            state_expert = next_ex

            if done_e:
                errors.extend([errors[-1]] * (n_steps - len(errors)))
                break

        errors = errors[:n_steps]
        all_errors.append(errors)

    all_errors = np.array(all_errors)  # [n_seeds, n_steps]
    mean_error = all_errors.mean(axis=0)

    return {
        "horizon":               np.arange(n_steps),
        "bc_error":              mean_error,
        "bc_cumulative_error":   np.cumsum(mean_error),
    }


def _simulate_step(env, state, action):
    """
    Simulate one physics step without modifying env state.
    Temporary: resets env and fast-forwards. Works for simple envs.
    """
    # For ContinuousCartPoleEnv: directly compute next state
    if hasattr(env, "m_cart"):
        x, x_dot, theta, theta_dot = state
        force = float(np.clip(action, -1.0, 1.0)) * env.force_mag
        sin_th = np.sin(theta)
        cos_th = np.cos(theta)
        m_total = env.m_cart + env.m_pole

        theta_acc = (
            env.g * sin_th
            + cos_th * (-force - env.m_pole * env.l * theta_dot ** 2 * sin_th) / m_total
        ) / (env.l * (4.0 / 3.0 - env.m_pole * cos_th ** 2 / m_total))
        x_acc = (
            force + env.m_pole * env.l * (theta_dot ** 2 * sin_th - theta_acc * cos_th)
        ) / m_total

        return np.array([
            x     + env.dt * (x_dot     + env.dt * x_acc),
            x_dot + env.dt * x_acc,
            theta + env.dt * (theta_dot + env.dt * theta_acc),
            theta_dot + env.dt * theta_acc,
        ], dtype=np.float32)
    # Fallback: just return current state (safe)
    return state.copy()


def compute_state_coverage(agent, env, n_episodes: int = 50,
                           max_steps: int = 500,
                           state_indices: tuple = (0, 2)) -> np.ndarray:
    """
    Compute 2D state space coverage of a policy.

    Collects all visited states and bins them into a 2D histogram
    using two specified state dimensions.

    Args:
        agent         : Policy agent with .predict() method.
        env           : Environment.
        n_episodes    : Number of rollouts.
        max_steps     : Steps per rollout.
        state_indices : Which two state dims to project onto. Default (0, 2).

    Returns:
        coverage (np.ndarray): 2D histogram [50, 50] — normalised to [0,1].
    """
    visited_x = []
    visited_y = []

    for _ in range(n_episodes):
        state = env.reset()
        for _ in range(max_steps):
            visited_x.append(float(state[state_indices[0]]))
            visited_y.append(float(state[state_indices[1]]))

            action = agent.predict(state)
            if hasattr(action, "__iter__"):
                action_val = float(action[0]) if len(action) == 1 else action
            else:
                action_val = float(action)
            state, _, done, _ = env.step(action_val)
            if done:
                break

    hist, _, _ = np.histogram2d(visited_x, visited_y, bins=50)
    coverage = hist / (hist.max() + 1e-9)
    return coverage
