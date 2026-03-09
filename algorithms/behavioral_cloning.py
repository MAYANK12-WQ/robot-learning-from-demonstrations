"""
Behavioral Cloning (BC)
========================
Imitation learning by supervised learning on expert demonstrations.

Objective:
    min_theta  E_{(s,a) ~ D} [ -log pi_theta(a | s) ]

For continuous actions: MSE loss on action regression.
For discrete actions:   Cross-entropy loss on action classification.

Reference:
    Pomerleau, D.A. "ALVINN: An Autonomous Land Vehicle In a Neural Network."
    NeurIPS 1989.

    Ross, S. & Bagnell, J.A. "Efficient Reductions for Imitation Learning."
    AISTATS 2010.
"""

import numpy as np
import pickle
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim


# ─────────────────────────────────────────────────────────────────────────────
# Policy Network
# ─────────────────────────────────────────────────────────────────────────────

class PolicyNetwork(nn.Module):
    """
    Multi-layer perceptron policy network.

    Architecture: Linear(state_dim→h1) → ReLU → ... → Linear(h_n→action_dim)
    Output activation:
        Continuous: tanh * action_scale  (bounded action space)
        Discrete:   none                 (logits for cross-entropy)

    Args:
        state_dim    (int): Dimension of state observation.
        action_dim   (int): Dimension of action output.
        hidden_dims  (list[int]): Sizes of hidden layers.
        action_type  (str): 'continuous' or 'discrete'.
        action_scale (float): Scale for tanh output in continuous mode.
    """

    def __init__(self, state_dim, action_dim, hidden_dims=(256, 256),
                 action_type="continuous", action_scale=1.0):
        super().__init__()
        self.action_type  = action_type
        self.action_scale = action_scale

        dims = [state_dim] + list(hidden_dims) + [action_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

        # Kaiming init for ReLU network
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        out = self.net(x)
        if self.action_type == "continuous":
            return torch.tanh(out) * self.action_scale
        return out  # logits for discrete


# ─────────────────────────────────────────────────────────────────────────────
# Demonstration Buffer
# ─────────────────────────────────────────────────────────────────────────────

class DemonstrationBuffer:
    """
    Fixed-size replay buffer storing (state, action) demonstration pairs.

    Usage:
        buf = DemonstrationBuffer()
        buf.add(state, action)
        states, actions = buf.sample(batch_size=256)
    """

    def __init__(self):
        self._states  = []
        self._actions = []

    def add(self, state, action):
        """Add a single (state, action) pair."""
        self._states.append(np.asarray(state, dtype=np.float32))
        self._actions.append(np.asarray(action, dtype=np.float32))

    def add_batch(self, states, actions):
        """Add a batch of (state, action) pairs."""
        for s, a in zip(states, actions):
            self.add(s, a)

    def sample(self, batch_size):
        """
        Sample a random mini-batch without replacement (with replacement if
        batch_size > len(buffer)).

        Returns:
            states  (np.ndarray): [batch_size, state_dim]
            actions (np.ndarray): [batch_size, action_dim] or [batch_size]
        """
        n = len(self._states)
        replace = batch_size > n
        idx = np.random.choice(n, size=min(batch_size, n), replace=replace)
        states  = np.stack([self._states[i]  for i in idx])
        actions = np.stack([self._actions[i] for i in idx])
        return states, actions

    def save_to_file(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"states": self._states, "actions": self._actions}, f)

    def load_from_file(self, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._states  = data["states"]
        self._actions = data["actions"]

    def __len__(self):
        return len(self._states)

    def __repr__(self):
        return f"DemonstrationBuffer({len(self)} transitions)"


# ─────────────────────────────────────────────────────────────────────────────
# Behavioral Cloning Agent
# ─────────────────────────────────────────────────────────────────────────────

class BehaviorCloningAgent:
    """
    Behavioral Cloning agent — trains a policy network on expert demonstrations
    using supervised learning.

    Continuous actions: MSE loss on regressed action.
    Discrete  actions: Cross-entropy loss on action class.

    Args:
        state_dim    (int):    Dimension of state input.
        action_dim   (int):    Dimension of action output (or num classes if discrete).
        hidden_dims  (list):   Hidden layer sizes. Default: [256, 256].
        lr           (float):  Adam learning rate. Default: 1e-3.
        action_type  (str):    'continuous' or 'discrete'.
        action_scale (float):  Tanh output scale for continuous actions.
        device       (str):    'cpu' or 'cuda'.
    """

    def __init__(self, state_dim, action_dim, hidden_dims=(256, 256),
                 lr=1e-3, action_type="continuous", action_scale=1.0,
                 device="cpu"):
        self.state_dim   = state_dim
        self.action_dim  = action_dim
        self.action_type = action_type
        self.device      = torch.device(device)

        self.policy = PolicyNetwork(
            state_dim, action_dim, hidden_dims, action_type, action_scale
        ).to(self.device)

        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        if action_type == "continuous":
            self.loss_fn = nn.MSELoss()
        else:
            self.loss_fn = nn.CrossEntropyLoss()

    def train_step(self, states, actions):
        """
        Single gradient update on a mini-batch.

        Args:
            states  (np.ndarray): [batch, state_dim]
            actions (np.ndarray): [batch, action_dim] (continuous) or [batch] (discrete)

        Returns:
            loss (float): Scalar loss value.
        """
        self.policy.train()
        states_t  = torch.FloatTensor(states).to(self.device)

        if self.action_type == "continuous":
            actions_t = torch.FloatTensor(actions).to(self.device)
            if actions_t.ndim == 1:
                actions_t = actions_t.unsqueeze(-1)
        else:
            actions_t = torch.LongTensor(actions.astype(np.int64)).to(self.device)

        pred = self.policy(states_t)
        loss = self.loss_fn(pred, actions_t)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optimizer.step()

        return float(loss.item())

    def predict(self, state):
        """
        Predict action for a single state.

        Args:
            state (np.ndarray): [state_dim]

        Returns:
            action (np.ndarray): [action_dim] (continuous) or scalar (discrete)
        """
        self.policy.eval()
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            out = self.policy(s)
            if self.action_type == "discrete":
                return int(out.argmax(dim=-1).item())
            return out.squeeze(0).cpu().numpy()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "action_type": self.action_type,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(ckpt["policy_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    def __repr__(self):
        return (f"BehaviorCloningAgent("
                f"state={self.state_dim}, action={self.action_dim}, "
                f"type={self.action_type})")
