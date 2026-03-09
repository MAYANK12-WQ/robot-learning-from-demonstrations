"""
Expert Policies for Imitation Learning Environments
=====================================================
Deterministic model-based controllers used as the expert oracle.

CartPoleExpert: PD controller tuned for ContinuousCartPoleEnv.
PendulumExpert: Energy-shaping controller for PendulumEnv.
"""

import numpy as np


class CartPoleExpert:
    """
    PD expert controller for ContinuousCartPoleEnv.

    Control law (cascaded PD):
        u = kp_theta * theta + kd_theta * theta_dot
            + kp_x * x + kd_x * x_dot
        u = clip(u / force_scale, -1, 1)

    Tuned to achieve >95% success rate on 500-step episodes.

    Args:
        kp_theta (float): Proportional gain for pole angle.
        kd_theta (float): Derivative gain for pole angular velocity.
        kp_x     (float): Proportional gain for cart position.
        kd_x     (float): Derivative gain for cart velocity.
    """

    def __init__(self, kp_theta=25.0, kd_theta=5.0, kp_x=0.5, kd_x=2.0):
        self.kp_theta = kp_theta
        self.kd_theta = kd_theta
        self.kp_x     = kp_x
        self.kd_x     = kd_x
        self.force_scale = 10.0

    def predict(self, state):
        """
        Compute expert action for a given state.

        Args:
            state (np.ndarray): [x, x_dot, theta, theta_dot]

        Returns:
            action (float): Force in [-1, 1].
        """
        x, x_dot, theta, theta_dot = state[:4]
        u = (
            self.kp_theta * theta
            + self.kd_theta * theta_dot
            + self.kp_x  * x
            + self.kd_x  * x_dot
        )
        return float(np.clip(-u / self.force_scale, -1.0, 1.0))

    def collect_demonstrations(self, env, n_episodes=100, max_steps=500):
        """
        Roll out expert policy to collect a demonstration buffer.

        Args:
            env        : ContinuousCartPoleEnv instance.
            n_episodes : Number of episodes to collect.
            max_steps  : Maximum steps per episode.

        Returns:
            DemonstrationBuffer with (state, action) pairs.
        """
        from algorithms.behavioral_cloning import DemonstrationBuffer

        buf = DemonstrationBuffer()
        returns = []
        success_count = 0

        for ep in range(n_episodes):
            state = env.reset()
            ep_return = 0.0
            ep_len = 0

            for _ in range(max_steps):
                action = self.predict(state)
                buf.add(state, np.array([action], dtype=np.float32))
                next_state, reward, done, _ = env.step(action)
                ep_return += reward
                ep_len += 1
                state = next_state
                if done:
                    break

            returns.append(ep_return)
            if ep_len >= max_steps:
                success_count += 1

        success_rate = 100.0 * success_count / n_episodes
        print(f"CartPoleExpert | {n_episodes} episodes | "
              f"transitions={len(buf)} | "
              f"avg_return={np.mean(returns):.1f} | "
              f"success_rate={success_rate:.1f}%")
        return buf


class PendulumExpert:
    """
    Energy-shaping + PD expert for PendulumEnv.

    Strategy:
        - When pole energy below target: swing-up using energy shaping
        - When near upright: PD balance control

    Control law:
        E_target = m * g * l  (energy at upright equilibrium)
        u_swing  = k_e * (E - E_target) * sin(theta) * theta_dot / |theta_dot|
        u_balance = -(kp * theta + kd * theta_dot)   (near upright)
        u = clip(u_swing + u_balance * blend, -max_torque, max_torque)
    """

    def __init__(self, kp=10.0, kd=2.0, k_energy=2.0):
        self.kp       = kp
        self.kd       = kd
        self.k_energy = k_energy
        self.m = 1.0
        self.g = 9.8
        self.l = 1.0
        self.max_torque = 2.0
        self.E_target = self.m * self.g * self.l  # energy at top = mgl

    def _compute_energy(self, theta, theta_dot):
        """Compute total mechanical energy of pendulum."""
        E_kinetic  = 0.5 * self.m * (self.l * theta_dot) ** 2
        E_potential = self.m * self.g * self.l * (1 - np.cos(theta))
        return E_kinetic + E_potential

    def predict(self, state):
        """
        Compute expert torque.

        Args:
            state (np.ndarray): [cos(theta), sin(theta), theta_dot]

        Returns:
            action (float): Torque in [-2, 2].
        """
        cos_th, sin_th, theta_dot = state
        theta = np.arctan2(sin_th, cos_th)

        E = self._compute_energy(theta, theta_dot)
        delta_E = E - self.E_target

        # Energy-shaping swing-up
        u_swing = self.k_energy * delta_E * np.sign(theta_dot * np.cos(theta))

        # PD balance (blend in near upright)
        near_top = abs(theta) < 0.5
        u_pd = -(self.kp * theta + self.kd * theta_dot)

        if near_top:
            u = 0.3 * u_swing + 0.7 * u_pd
        else:
            u = u_swing

        return float(np.clip(u, -self.max_torque, self.max_torque))

    def collect_demonstrations(self, env, n_episodes=50, max_steps=200):
        """
        Collect pendulum demonstrations.

        Args:
            env        : PendulumEnv instance.
            n_episodes : Number of rollouts.
            max_steps  : Steps per rollout.

        Returns:
            DemonstrationBuffer
        """
        from algorithms.behavioral_cloning import DemonstrationBuffer

        buf = DemonstrationBuffer()
        returns = []

        for _ in range(n_episodes):
            state = env.reset()
            ep_return = 0.0
            for _ in range(max_steps):
                action = self.predict(state)
                buf.add(state, np.array([action], dtype=np.float32))
                state, reward, done, _ = env.step(action)
                ep_return += reward
                if done:
                    break
            returns.append(ep_return)

        print(f"PendulumExpert | {n_episodes} episodes | "
              f"transitions={len(buf)} | "
              f"avg_return={np.mean(returns):.1f}")
        return buf
