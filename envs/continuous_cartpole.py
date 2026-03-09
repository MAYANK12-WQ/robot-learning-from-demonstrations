"""
Custom Environments for Imitation Learning
===========================================
Physics-based environments with no external dependencies (no gym required).

Environments:
    ContinuousCartPoleEnv  — Cart-pole with continuous force action
    PendulumEnv            — Simple pendulum with torque control
"""

import numpy as np


class ContinuousCartPoleEnv:
    """
    Continuous-action CartPole.

    State:  [x, x_dot, theta, theta_dot]
            x        — cart position (m)
            x_dot    — cart velocity (m/s)
            theta    — pole angle from vertical (rad, positive = right)
            theta_dot — pole angular velocity (rad/s)

    Action: scalar force in [-1, 1] mapped to [-10, 10] N applied to cart.

    Physics parameters (classic values from Barto et al., 1983):
        cart mass    = 1.0 kg
        pole mass    = 0.1 kg
        pole length  = 0.5 m (half-length l = 0.5)
        gravity      = 9.8 m/s^2
        dt           = 0.02 s

    Episode terminates when:
        |x|     > 2.4 m
        |theta| > 12 degrees (0.2095 rad)
        t       > 500 steps

    Reward: Dense shaping reward to encourage upright balance:
        r = 1.0 - 0.5 * |theta| / theta_max - 0.1 * |x| / x_max
    """

    def __init__(self):
        self.m_cart = 1.0
        self.m_pole = 0.1
        self.l      = 0.5     # half-pole length
        self.g      = 9.8
        self.dt     = 0.02
        self.force_mag  = 10.0

        self.x_threshold     = 2.4
        self.theta_threshold = 12.0 * np.pi / 180.0  # ~0.2095 rad
        self.max_steps       = 500

        self._state = None
        self._t     = 0

    @property
    def observation_space_dim(self):
        return 4

    @property
    def action_space_dim(self):
        return 1

    def reset(self):
        """Reset to small random state near upright equilibrium."""
        self._state = np.random.uniform(-0.05, 0.05, size=(4,)).astype(np.float32)
        self._t = 0
        return self._state.copy()

    def step(self, action):
        """
        Advance physics by one timestep.

        Args:
            action (float): Force in [-1, 1].

        Returns:
            next_state (np.ndarray): [4]
            reward     (float)
            done       (bool)
            info       (dict)
        """
        action = float(np.clip(action, -1.0, 1.0))
        force  = action * self.force_mag

        x, x_dot, theta, theta_dot = self._state

        sin_th = np.sin(theta)
        cos_th = np.cos(theta)
        m_total = self.m_cart + self.m_pole

        # Cart-pole equations of motion (Euler integration)
        theta_acc = (
            self.g * sin_th
            + cos_th * (-force - self.m_pole * self.l * theta_dot ** 2 * sin_th) / m_total
        ) / (self.l * (4.0 / 3.0 - self.m_pole * cos_th ** 2 / m_total))

        x_acc = (
            force
            + self.m_pole * self.l * (theta_dot ** 2 * sin_th - theta_acc * cos_th)
        ) / m_total

        x_dot     = x_dot     + self.dt * x_acc
        x         = x         + self.dt * x_dot
        theta_dot = theta_dot + self.dt * theta_acc
        theta     = theta     + self.dt * theta_dot

        self._state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        self._t += 1

        done = bool(
            abs(x)     > self.x_threshold
            or abs(theta) > self.theta_threshold
            or self._t >= self.max_steps
        )

        reward = float(
            1.0
            - 0.5 * abs(theta) / self.theta_threshold
            - 0.1 * abs(x)     / self.x_threshold
        )

        info = {"t": self._t, "x": x, "theta": float(np.degrees(theta))}
        return self._state.copy(), reward, done, info

    def render_ascii(self):
        """ASCII visualisation of pole angle."""
        if self._state is None:
            return
        theta_deg = float(np.degrees(self._state[2]))
        bar = "=" * 30
        marker_pos = int(15 + self._state[0] * 5)
        marker_pos = max(0, min(29, marker_pos))
        cart = list(bar)
        cart[marker_pos] = "^"
        print("".join(cart) + f"  theta={theta_deg:+.1f}°  x={self._state[0]:+.2f}m")


class PendulumEnv:
    """
    Simple pendulum with torque control.

    State:  [cos(theta), sin(theta), theta_dot]
            Represents angle as unit vector to avoid angle discontinuity.

    Action: torque in [-2, 2] N·m.

    Physics:
        m = 1 kg, l = 1 m, g = 9.8 m/s², dt = 0.05 s

    Reward (classic OpenAI Gym formulation):
        r = -(theta^2 + 0.1*theta_dot^2 + 0.001*action^2)
        theta normalised to [-pi, pi]

    Goal: balance pole upright (theta = 0, theta_dot = 0).
    Episode length: 200 steps (fixed, no terminal condition).
    """

    def __init__(self):
        self.m    = 1.0
        self.l    = 1.0
        self.g    = 9.8
        self.dt   = 0.05
        self.max_torque = 2.0
        self.max_speed  = 8.0
        self.max_steps  = 200

        self._theta     = None
        self._theta_dot = None
        self._t         = 0

    @property
    def observation_space_dim(self):
        return 3

    @property
    def action_space_dim(self):
        return 1

    def reset(self):
        """Reset to random angle and low angular velocity."""
        self._theta     = np.random.uniform(-np.pi, np.pi)
        self._theta_dot = np.random.uniform(-1.0, 1.0)
        self._t = 0
        return self._get_obs()

    def _get_obs(self):
        return np.array([
            np.cos(self._theta),
            np.sin(self._theta),
            self._theta_dot
        ], dtype=np.float32)

    def step(self, action):
        """
        Advance pendulum physics.

        Args:
            action (float): Torque in [-2, 2].

        Returns:
            obs (np.ndarray): [3]
            reward (float)
            done (bool)
            info (dict)
        """
        torque = float(np.clip(action, -self.max_torque, self.max_torque))

        # Pendulum equation: theta_ddot = (g/l)*sin(theta) + tau/(m*l^2)
        theta_acc = (
            self.g / self.l * np.sin(self._theta)
            + torque / (self.m * self.l ** 2)
        )

        self._theta_dot = np.clip(
            self._theta_dot + self.dt * theta_acc,
            -self.max_speed, self.max_speed
        )
        self._theta = self._angle_normalize(self._theta + self.dt * self._theta_dot)
        self._t += 1

        reward = float(
            -(self._theta ** 2
              + 0.1 * self._theta_dot ** 2
              + 0.001 * torque ** 2)
        )
        done = self._t >= self.max_steps
        info = {"t": self._t, "theta_deg": float(np.degrees(self._theta))}
        return self._get_obs(), reward, done, info

    @staticmethod
    def _angle_normalize(theta):
        """Normalise angle to [-pi, pi]."""
        return ((theta + np.pi) % (2 * np.pi)) - np.pi
