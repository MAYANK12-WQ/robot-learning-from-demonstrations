"""
DAgger — Dataset Aggregation
==============================
Online imitation learning that eliminates covariate shift.

At each iteration i:
    1. Execute mixture policy: pi_i = beta_i * pi_expert + (1 - beta_i) * pi_hat_i
    2. Collect rollout trajectory tau_i ~ pi_i
    3. Label every visited state with the expert: a* = pi_expert(s) for s in tau_i
    4. Aggregate: D <- D ∪ {(s, a*)}
    5. Retrain BC policy pi_hat_{i+1} on full D

Error bound (Ross et al., ICML 2011):
    J(pi_hat_N) - J(pi*) <= epsilon_N * T
    where epsilon_N = (1/N) sum_i E_{s~d_i}[1[pi_hat(s) != pi*(s)]]

This is LINEAR in horizon T, versus QUADRATIC for naive BC.

Reference:
    Ross, S., Gordon, G. & Bagnell, J.A.
    "A Reduction of Imitation Learning and Structured Prediction to No-Regret
    Online Learning." AISTATS 2011.
"""

import numpy as np
from typing import Callable, Dict, List, Optional


class DAggerAgent:
    """
    DAgger: Dataset Aggregation for imitation learning.

    Wraps a BehaviorCloningAgent and iteratively improves it by collecting
    data on-policy and querying the expert for labels.

    Args:
        bc_agent       : BehaviorCloningAgent instance to train.
        expert_fn      : Callable(state) -> action. The expert oracle.
        beta_schedule  : 'linear' | 'exponential' | 'constant'.
                         Controls expert mixing rate per iteration.
        beta_init      : Initial beta (default: 1.0 = pure expert at start).
        beta_decay     : Decay factor for exponential schedule, or step for linear.
        n_iterations   : Total DAgger iterations.
        rollout_steps  : Steps per rollout per iteration.
        train_epochs   : BC training epochs per iteration.
        train_batch    : Mini-batch size for BC training.
    """

    def __init__(
        self,
        bc_agent,
        expert_fn: Callable,
        beta_schedule: str = "linear",
        beta_init: float = 1.0,
        beta_decay: float = 0.1,
        n_iterations: int = 10,
        rollout_steps: int = 500,
        train_epochs: int = 20,
        train_batch: int = 256,
    ):
        self.bc_agent      = bc_agent
        self.expert_fn     = expert_fn
        self.beta_schedule = beta_schedule
        self.beta_init     = beta_init
        self.beta_decay    = beta_decay
        self.n_iterations  = n_iterations
        self.rollout_steps = rollout_steps
        self.train_epochs  = train_epochs
        self.train_batch   = train_batch

        # Aggregated dataset (all labeled transitions)
        from algorithms.behavioral_cloning import DemonstrationBuffer
        self.dataset = DemonstrationBuffer()

    def _get_beta(self, iteration: int) -> float:
        """
        Compute expert mixing probability beta at given iteration.

        Schedules:
            linear:      beta_i = max(0, beta_init - beta_decay * i)
            exponential: beta_i = beta_init * (1 - beta_decay)^i
            constant:    beta_i = beta_init
        """
        if self.beta_schedule == "linear":
            return max(0.0, self.beta_init - self.beta_decay * iteration)
        elif self.beta_schedule == "exponential":
            return self.beta_init * ((1.0 - self.beta_decay) ** iteration)
        elif self.beta_schedule == "constant":
            return self.beta_init
        else:
            raise ValueError(f"Unknown beta schedule: {self.beta_schedule}")

    def _collect_rollout(self, env, beta: float):
        """
        Execute mixture policy pi = beta * pi_expert + (1-beta) * pi_hat.

        At each step:
          - With probability beta: use expert action (but record state)
          - With probability 1-beta: use learned policy action
          - Always label the state with the expert action for the dataset

        Args:
            env  : Environment with reset() and step(action) methods.
            beta : Expert mixing probability.

        Returns:
            states  (list): Visited states.
            actions (list): Expert actions at those states (for labeling).
            rollout_return (float): Total reward collected.
        """
        state = env.reset()
        visited_states  = []
        expert_labels   = []
        total_return    = 0.0

        for _ in range(self.rollout_steps):
            visited_states.append(state.copy())

            # Expert always labels (even if not executed)
            expert_action = np.asarray(self.expert_fn(state), dtype=np.float32)
            expert_labels.append(expert_action.copy())

            # Decide which action to execute
            if np.random.rand() < beta:
                execute_action = expert_action
            else:
                execute_action = np.asarray(
                    self.bc_agent.predict(state), dtype=np.float32
                )
                if execute_action.ndim == 0:
                    execute_action = execute_action.reshape(1)

            next_state, reward, done, _ = env.step(float(execute_action.item())
                                                    if execute_action.size == 1
                                                    else execute_action)
            total_return += reward
            state = next_state

            if done:
                break

        return visited_states, expert_labels, total_return

    def _train_bc(self) -> List[float]:
        """
        Train BC policy on the aggregated dataset for train_epochs epochs.

        Returns:
            losses (list[float]): Per-epoch average loss.
        """
        n = len(self.dataset)
        if n == 0:
            return []

        losses = []
        for _ in range(self.train_epochs):
            states, actions = self.dataset.sample(min(self.train_batch, n))
            loss = self.bc_agent.train_step(states, actions)
            losses.append(loss)
        return losses

    def run_iteration(self, env, iteration: int) -> Dict:
        """
        Execute one DAgger iteration.

        Args:
            env       : Environment instance.
            iteration : Current iteration index (0-based).

        Returns:
            dict with keys: beta, n_new, dataset_size, train_loss, rollout_return
        """
        beta = self._get_beta(iteration)

        # 1. Collect rollout with mixture policy
        states, expert_actions, rollout_return = self._collect_rollout(env, beta)

        # 2. Aggregate labeled transitions into dataset
        n_new = len(states)
        for s, a in zip(states, expert_actions):
            self.dataset.add(s, a)

        # 3. Retrain BC on full aggregated dataset
        losses = self._train_bc()
        avg_loss = float(np.mean(losses)) if losses else float("nan")

        return {
            "iteration": iteration,
            "beta": beta,
            "n_new": n_new,
            "dataset_size": len(self.dataset),
            "train_loss": avg_loss,
            "rollout_return": rollout_return,
        }

    def train(self, env, n_iterations: Optional[int] = None) -> Dict:
        """
        Full DAgger training loop.

        Args:
            env          : Environment with reset()/step() interface.
            n_iterations : Override self.n_iterations if provided.

        Returns:
            history (dict): Keys: 'train_loss', 'rollout_return', 'dataset_size',
                             'beta', 'success_rate' (if env provides success info).
        """
        n_iter = n_iterations or self.n_iterations
        history = {
            "train_loss":     [],
            "rollout_return": [],
            "dataset_size":   [],
            "beta":           [],
            "success_rate":   [],
        }

        print(f"DAgger training: {n_iter} iterations, "
              f"beta_schedule={self.beta_schedule}, "
              f"rollout_steps={self.rollout_steps}")
        print("-" * 60)

        for i in range(n_iter):
            result = self.run_iteration(env, i)

            history["train_loss"].append(result["train_loss"])
            history["rollout_return"].append(result["rollout_return"])
            history["dataset_size"].append(result["dataset_size"])
            history["beta"].append(result["beta"])

            # Evaluate success rate (quick 10-episode eval)
            success = self._quick_eval(env, n_episodes=10)
            history["success_rate"].append(success)

            print(f"Iter {i:3d} | beta={result['beta']:.2f} | "
                  f"new={result['n_new']:4d} | D={result['dataset_size']:5d} | "
                  f"loss={result['train_loss']:.4f} | "
                  f"return={result['rollout_return']:.1f} | "
                  f"success={success:.0f}%")

        return history

    def _quick_eval(self, env, n_episodes: int = 10, max_steps: int = 500) -> float:
        """Quick evaluation: returns success rate (%) over n_episodes."""
        successes = 0
        for _ in range(n_episodes):
            state = env.reset()
            total_steps = 0
            done = False
            while not done and total_steps < max_steps:
                action = np.asarray(self.bc_agent.predict(state), dtype=np.float32)
                if action.ndim == 0:
                    action = action.reshape(1)
                state, _, done, info = env.step(float(action.item())
                                                if action.size == 1 else action)
                total_steps += 1
            # Success: survived until max_steps
            if total_steps >= max_steps:
                successes += 1
        return 100.0 * successes / n_episodes
