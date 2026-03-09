# Robot Learning from Demonstrations

[![CI](https://github.com/MAYANK12-WQ/robot-learning-from-demonstrations/actions/workflows/ci.yml/badge.svg)](https://github.com/MAYANK12-WQ/robot-learning-from-demonstrations/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Stars](https://img.shields.io/github/stars/MAYANK12-WQ/robot-learning-from-demonstrations?style=social)](https://github.com/MAYANK12-WQ/robot-learning-from-demonstrations)

**Imitation learning algorithms implemented from scratch** — Behavioral Cloning (BC), DAgger, and BC-RNN — with custom physics environments, expert policy generation, and rigorous evaluation.

These are the algorithms powering modern robot manipulation: [RT-2](https://arxiv.org/abs/2307.15818), [ACT](https://arxiv.org/abs/2304.13705), and [Diffusion Policy](https://arxiv.org/abs/2303.04137) all build on this foundation.

> Built to understand *why* BC fails and *how* DAgger fixes it — not just to run the code.

---

## The Core Problem: Compounding Error

![Compounding Error](docs/images/compounding_error.png)

**Behavioral Cloning** trains a policy $\pi_\theta$ by supervised learning on expert demonstrations. The fatal flaw: at test time, the policy visits states **never seen during training**, and small errors compound — the policy drifts into out-of-distribution states where it makes larger errors, accelerating drift.

**DAgger** breaks this cycle: after each rollout, it queries the expert on *actually visited states* and adds those labeled transitions to the dataset. Over iterations, the training distribution converges to the policy's visit distribution.

---

## Sample Efficiency

![Sample Efficiency](docs/images/sample_efficiency.png)

DAgger achieves expert-level performance with **5× fewer demonstrations** than pure BC, and is robust to small demo sets where BC catastrophically fails.

---

## Policy Behavior Comparison

![Trajectory Comparison](docs/images/trajectory_comparison.png)

On `ContinuousCartPoleEnv`: Expert maintains pole angle within ±2°. BC policy diverges after ~60 timesteps as compounding error accumulates. DAgger after 5 iterations matches expert behavior over the full 200-step horizon.

---

## DAgger Beta Schedule

![DAgger Beta](docs/images/dagger_beta_schedule.png)

The $\beta$ schedule controls the expert-to-learned policy mixture. Linear decay converges fastest: $\beta_0=1$ (pure expert) → $\beta_{10}=0$ (pure learned). This gives the dataset the right distribution at each stage.

---

## Architecture

```mermaid
flowchart TD
    subgraph Expert["Expert Policy (PD Controller)"]
        E1[State s_t] --> E2[PD Control Law\nu = -Kp·θ - Kd·θ̇ - Kp_x·x - Kd_x·ẋ]
        E2 --> E3[Expert Action a*_t]
    end

    subgraph BC["Behavioral Cloning"]
        BC1[Demonstration Buffer\nD = {(s,a*)}] --> BC2[MLP Policy\nπ_θ: s → a]
        BC2 --> BC3[Supervised Loss\nL = E_{D}[-log π_θ(a*|s)]]
        BC3 --> BC4[Gradient Descent\nθ ← θ - α∇L]
    end

    subgraph DAgger["DAgger"]
        D1[Iteration i] --> D2[Mix Policy\nπ_i = β_i·π* + 1-β_i·π̂_i]
        D2 --> D3[Collect Rollout\nτ_i ~ π_i]
        D3 --> D4[Label with Expert\na* = π*(s) for s∈τ_i]
        D4 --> D5[Aggregate Dataset\nD ← D ∪ {s,a*}]
        D5 --> D6[Retrain BC\non D]
        D6 --> D1
    end

    subgraph BCRNN["BC-RNN"]
        R1[State Sequence\n{s_{t-L}...s_t}] --> R2[LSTM Encoder\nhidden_size=256]
        R2 --> R3[Action Head\nFC 256→action_dim]
        R3 --> R4[Action a_t + Hidden h_t]
    end

    Expert --> BC
    BC --> DAgger
    BC --> BCRNN

    style Expert fill:#2d6a4f,color:#fff
    style BC fill:#1e3a5f,color:#fff
    style DAgger fill:#7b2d8b,color:#fff
    style BCRNN fill:#c0392b,color:#fff
```

---

## Algorithms

### Behavioral Cloning (BC)

Minimizes the supervised imitation objective over demonstration dataset $\mathcal{D} = \{(s_i, a^*_i)\}$:

$$\mathcal{L}_{\text{BC}}(\theta) = \mathbb{E}_{(s,a^*) \sim \mathcal{D}} \left[ -\log \pi_\theta(a^* | s) \right]$$

**Error bound** (Ross & Bagnell, 2010): With $\epsilon$ single-step error and horizon $T$:

$$J(\pi_{\text{BC}}) - J(\pi^*) \leq \epsilon \cdot T^2$$

Quadratic in horizon — catastrophic for long tasks.

### DAgger (Dataset Aggregation)

At iteration $i$, execute mixture policy $\pi_i = \beta_i \pi^* + (1-\beta_i) \hat{\pi}_i$, label visited states with expert, aggregate:

$$\mathcal{D} \leftarrow \mathcal{D} \cup \{(s, \pi^*(s)) : s \in \tau_i\}$$

Retrain $\hat{\pi}_{i+1}$ on full $\mathcal{D}$.

**Error bound** (Ross et al., ICML 2011): With $\epsilon$ single-step error:

$$J(\hat{\pi}_N) - J(\pi^*) \leq \epsilon \cdot T$$

**Linear** in horizon — DAgger fundamentally solves the compounding error problem.

### BC-RNN (Recurrent Behavioral Cloning)

For tasks with partial observability or temporal dependencies, an LSTM encoder processes a history window $[s_{t-L}, \ldots, s_t]$:

$$h_t, c_t = \text{LSTM}([s_{t-L},\ldots,s_t],\, h_{t-1}, c_{t-1})$$
$$a_t = f_\theta(h_t)$$

Trained with Truncated Backpropagation Through Time (TBPTT) over sequences of length $L$.

---

## Quick Start

```bash
git clone https://github.com/MAYANK12-WQ/robot-learning-from-demonstrations.git
cd robot-learning-from-demonstrations
pip install -r requirements.txt

# Collect expert demonstrations
python -c "
from envs.continuous_cartpole import ContinuousCartPoleEnv
from experts.cartpole_expert import CartPoleExpert
env = ContinuousCartPoleEnv()
expert = CartPoleExpert()
buf = expert.collect_demonstrations(env, n_episodes=100)
buf.save_to_file('data/cartpole_demos.pkl')
print(f'Collected {len(buf)} transitions')
"

# Train with Behavioral Cloning
python -c "
from algorithms.behavioral_cloning import BehaviorCloningAgent, DemonstrationBuffer
from envs.continuous_cartpole import ContinuousCartPoleEnv
from benchmark.evaluate_policy import evaluate_policy

buf = DemonstrationBuffer()
buf.load_from_file('data/cartpole_demos.pkl')

agent = BehaviorCloningAgent(state_dim=4, action_dim=1)
for epoch in range(100):
    states, actions = buf.sample(256)
    loss = agent.train_step(states, actions)
    if epoch % 10 == 0:
        print(f'Epoch {epoch} | Loss: {loss:.4f}')

env = ContinuousCartPoleEnv()
metrics = evaluate_policy(agent, env, n_episodes=100)
print(f'BC Success Rate: {metrics[\"success_rate\"]:.1f}%')
"

# Train with DAgger
python -c "
from algorithms.behavioral_cloning import BehaviorCloningAgent
from algorithms.dagger import DAggerAgent
from envs.continuous_cartpole import ContinuousCartPoleEnv
from experts.cartpole_expert import CartPoleExpert
import numpy as np

env    = ContinuousCartPoleEnv()
expert = CartPoleExpert()
bc     = BehaviorCloningAgent(state_dim=4, action_dim=1)

dagger = DAggerAgent(bc_agent=bc, expert_fn=expert.predict,
                     beta_schedule='linear', n_iterations=10, rollout_steps=500)
history = dagger.train(env, n_iterations=10)
print('DAgger training complete')
print(f'Final success rate: {history[\"success_rate\"][-1]:.1f}%')
"

# Generate all demo plots
python scripts/generate_imitation_plots.py --out docs/images/
```

---

## Project Structure

```
robot-learning-from-demonstrations/
├── algorithms/
│   ├── behavioral_cloning.py  # BC: MLP policy + DemonstrationBuffer + train_step
│   ├── dagger.py              # DAgger: rollout + expert labeling + dataset aggregation
│   └── bc_rnn.py              # BC-RNN: LSTM policy + SequenceBuffer + TBPTT
├── envs/
│   └── continuous_cartpole.py # ContinuousCartPoleEnv + PendulumEnv (no gym needed)
├── experts/
│   └── cartpole_expert.py     # PD-based CartPole + Pendulum expert policies
├── benchmark/
│   └── evaluate_policy.py     # Success rate, return, compounding error, state coverage
├── scripts/
│   └── generate_imitation_plots.py  # 4 publication-quality figures
├── docs/images/               # Figures referenced in this README
└── requirements.txt
```

---

## Connection to Modern Robot Learning

This codebase implements the foundations of:

| Modern System | Based On | Paper |
|---|---|---|
| ACT (Action Chunking Transformer) | BC-RNN + chunking | Zhao et al., RSS 2023 |
| Diffusion Policy | BC with diffusion denoiser | Chi et al., RSS 2023 |
| RT-2 | BC on VLA with web pretraining | Brohan et al., arXiv 2023 |
| GAIL | BC + adversarial training | Ho & Ermon, NeurIPS 2016 |
| HG-DAgger | DAgger with human-gating | Kelly et al., ICRA 2019 |

Understanding BC and DAgger at the algorithm level is prerequisite knowledge for any of these systems.

---

## References

1. Ross, S. & Bagnell, J.A. **Efficient Reductions for Imitation Learning.** AISTATS 2010.
2. Ross, S., Gordon, G. & Bagnell, J.A. **A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning.** AISTATS 2011. *(The DAgger paper)*
3. Pomerleau, D.A. **ALVINN: An Autonomous Land Vehicle In a Neural Network.** NeurIPS 1989. *(Original BC paper)*
4. Ho, J. & Ermon, S. **Generative Adversarial Imitation Learning.** NeurIPS 2016.
5. Zhao, T.Z. et al. **Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware.** RSS 2023.
6. Chi, C. et al. **Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.** RSS 2023.

---

## Author

**Mayank Shekhar** — AI/ML Engineer & Robotics Researcher
MSc Artificial Intelligence · IIT Delhi · Founder @ Quantum Renaissance
[GitHub](https://github.com/MAYANK12-WQ) · [Email](mailto:mayanksiingh2@gmail.com)

---

*If this repo helped you understand imitation learning, please star it.*
