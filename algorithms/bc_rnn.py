"""
BC-RNN — Recurrent Behavioral Cloning
=======================================
Extends BC with an LSTM encoder for tasks requiring temporal context —
partial observability, multi-step skill primitives, or contact-rich manipulation.

Architecture:
    state sequence [s_{t-L}, ..., s_t]
    -> LSTM(hidden_size=256, num_layers=2)
    -> FC head
    -> action a_t

Trained with Truncated Backpropagation Through Time (TBPTT) over sequences
of length L (seq_len), allowing training on long demonstration episodes.

Motivation:
    Standard BC processes each state independently. In partially observable
    environments, the optimal action depends on state *history*. A recurrent
    policy maintains a hidden state h_t that summarises {s_0, ..., s_t}.

Reference:
    Rahmatizadeh, R. et al.
    "From Virtual Demonstration to Real-World Manipulation Using LSTM and
    Modality Pre-Training." AAAI 2018.

    Chi, C. et al. "Diffusion Policy: Visuomotor Policy Learning via Action
    Diffusion." RSS 2023. (BC-RNN as baseline)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Sequence Buffer
# ─────────────────────────────────────────────────────────────────────────────

class SequenceBuffer:
    """
    Buffer storing full demonstration episodes for sequence training.

    Episodes are stored as (states, actions) arrays and sampled as
    fixed-length windows for TBPTT.

    Usage:
        buf = SequenceBuffer()
        buf.add_episode(states, actions)   # states: [T, state_dim]
        s_seqs, a_seqs = buf.sample_sequences(batch_size=32, seq_len=20)
    """

    def __init__(self):
        self._episodes = []  # list of {'states': [T,D], 'actions': [T,A]}

    def add_episode(self, states, actions):
        """
        Add a complete demonstration episode.

        Args:
            states  (np.ndarray): [T, state_dim]
            actions (np.ndarray): [T, action_dim]
        """
        self._episodes.append({
            "states":  np.asarray(states,  dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
        })

    def sample_sequences(self, batch_size, seq_len):
        """
        Sample random contiguous sequences of length seq_len.

        Args:
            batch_size (int): Number of sequences per batch.
            seq_len    (int): Length of each sequence window.

        Returns:
            state_seqs  (np.ndarray): [batch, seq_len, state_dim]
            action_seqs (np.ndarray): [batch, seq_len, action_dim]
        """
        valid_episodes = [ep for ep in self._episodes if len(ep["states"]) >= seq_len]
        if not valid_episodes:
            raise ValueError(f"No episodes long enough for seq_len={seq_len}")

        state_seqs  = []
        action_seqs = []

        for _ in range(batch_size):
            ep  = valid_episodes[np.random.randint(len(valid_episodes))]
            T   = len(ep["states"])
            t0  = np.random.randint(0, T - seq_len + 1)
            state_seqs.append(ep["states"][t0: t0 + seq_len])
            action_seqs.append(ep["actions"][t0: t0 + seq_len])

        return np.stack(state_seqs), np.stack(action_seqs)

    def total_transitions(self):
        return sum(len(ep["states"]) for ep in self._episodes)

    def __len__(self):
        return len(self._episodes)


# ─────────────────────────────────────────────────────────────────────────────
# Recurrent Policy Network
# ─────────────────────────────────────────────────────────────────────────────

class RecurrentPolicyNetwork(nn.Module):
    """
    LSTM-based policy network.

    Input:  state sequence  [batch, seq_len, state_dim]
    Output: action sequence [batch, seq_len, action_dim]
            hidden state    (h_n, c_n) for autoregressive inference

    Args:
        state_dim    (int): Observation dimension.
        action_dim   (int): Action dimension.
        hidden_size  (int): LSTM hidden units. Default: 256.
        num_layers   (int): Number of stacked LSTM layers. Default: 2.
        action_scale (float): Tanh output scale. Default: 1.0.
    """

    def __init__(self, state_dim, action_dim, hidden_size=256,
                 num_layers=2, action_scale=1.0):
        super().__init__()
        self.hidden_size  = hidden_size
        self.num_layers   = num_layers
        self.action_scale = action_scale

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
        )

        # LSTM backbone
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )

        # Action output head
        self.action_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, action_dim),
        )

        self._init_weights()

    def forward(self, x, hidden=None):
        """
        Forward pass through LSTM policy.

        Args:
            x      (Tensor): [batch, seq_len, state_dim]
            hidden (tuple):  (h_0, c_0) each [num_layers, batch, hidden_size]
                             or None to use zeros.

        Returns:
            actions (Tensor): [batch, seq_len, action_dim]  (tanh scaled)
            hidden  (tuple):  (h_n, c_n) — carry for next step
        """
        proj = self.input_proj(x)              # [batch, seq_len, hidden_size]
        out, hidden = self.lstm(proj, hidden)  # [batch, seq_len, hidden_size]
        actions = torch.tanh(self.action_head(out)) * self.action_scale
        return actions, hidden

    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0.0)
                # Forget gate bias = 1 (helps remember long-term dependencies)
                n = param.size(0)
                nn.init.constant_(param[n // 4: n // 2], 1.0)

        for m in self.action_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.constant_(m.bias, 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# BC-RNN Agent
# ─────────────────────────────────────────────────────────────────────────────

class BCRNNAgent:
    """
    Recurrent Behavioral Cloning agent.

    Trains a RecurrentPolicyNetwork on demonstration sequences using
    Truncated Backpropagation Through Time (TBPTT).

    Args:
        state_dim      (int):   State observation dimension.
        action_dim     (int):   Action dimension.
        hidden_size    (int):   LSTM hidden units.
        num_lstm_layers (int):  Number of LSTM layers.
        seq_len        (int):   TBPTT sequence length.
        lr             (float): Learning rate.
        action_scale   (float): Tanh output scale.
        device         (str):   'cpu' or 'cuda'.
    """

    def __init__(self, state_dim, action_dim, hidden_size=256,
                 num_lstm_layers=2, seq_len=20, lr=1e-3,
                 action_scale=1.0, device="cpu"):
        self.state_dim  = state_dim
        self.action_dim = action_dim
        self.seq_len    = seq_len
        self.device     = torch.device(device)

        self.policy = RecurrentPolicyNetwork(
            state_dim, action_dim, hidden_size, num_lstm_layers, action_scale
        ).to(self.device)

        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.loss_fn   = nn.MSELoss()
        self._hidden   = None  # inference hidden state

    def train_step(self, state_sequences, action_sequences):
        """
        Single TBPTT gradient update.

        Args:
            state_sequences  (np.ndarray): [batch, seq_len, state_dim]
            action_sequences (np.ndarray): [batch, seq_len, action_dim]

        Returns:
            loss (float): MSE loss over all timesteps in the batch.
        """
        self.policy.train()
        s = torch.FloatTensor(state_sequences).to(self.device)
        a = torch.FloatTensor(action_sequences).to(self.device)
        if a.ndim == 2:
            a = a.unsqueeze(-1)  # [batch, seq_len, 1]

        pred_actions, _ = self.policy(s)
        loss = self.loss_fn(pred_actions, a)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optimizer.step()

        return float(loss.item())

    def predict(self, state, hidden=None):
        """
        Predict action for a single state, carrying LSTM hidden state.

        Args:
            state  (np.ndarray): [state_dim]
            hidden (tuple):      Previous (h, c) or None.

        Returns:
            action (np.ndarray): [action_dim]
            hidden (tuple):      Updated (h_n, c_n) for next call.
        """
        self.policy.eval()
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0).to(self.device)
            action_seq, new_hidden = self.policy(s, hidden)
            action = action_seq.squeeze(0).squeeze(0).cpu().numpy()
        return action, new_hidden

    def reset_hidden(self):
        """Reset LSTM hidden state (call at episode start)."""
        self._hidden = None

    def predict_episode(self, env, max_steps=500):
        """
        Run a full episode with recurrent hidden state carried between steps.

        Returns:
            total_return (float), trajectory_length (int)
        """
        state = env.reset()
        self.reset_hidden()
        total_return = 0.0
        for t in range(max_steps):
            action, self._hidden = self.predict(state, self._hidden)
            state, reward, done, _ = env.step(float(action.item())
                                              if action.size == 1 else action)
            total_return += reward
            if done:
                return total_return, t + 1
        return total_return, max_steps

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.policy.state_dict(), path)

    def load(self, path):
        self.policy.load_state_dict(
            torch.load(path, map_location=self.device)
        )

    def __repr__(self):
        return (f"BCRNNAgent(state={self.state_dim}, action={self.action_dim}, "
                f"seq_len={self.seq_len})")
