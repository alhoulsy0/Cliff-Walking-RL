# Cliff Walking — Modular Q-Learning Reinforcement Learning

[![CI](https://github.com/alhoulsy0/Cliff-Walking-RL/actions/workflows/ci.yml/badge.svg)](https://github.com/alhoulsy0/Cliff-Walking-RL/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A clean, deterministic Python implementation of the classic **Cliff Walking** reinforcement learning benchmark (Sutton & Barto, *Reinforcement Learning: An Introduction*, Example 6.6) using off-policy **Tabular Q-Learning** with automated unit/convergence testing and GitHub Actions CI.

---

## Architecture

```mermaid
flowchart LR
    A[QLearningAgent] -->|action a_t| B[CliffWalkingEnv 4x12]
    B -->|next_state s_t+1, reward r_t, done| A
    A -->|Bellman TD Update| C[Q-Table 48x4]
    C -->|Epsilon-Greedy / Greedy Eval| A
```

### Technical Highlights

- **Algorithm**: Off-policy Tabular Q-Learning (`Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))`)
- **State Space**: 48 discrete states (`4 x 12` gridworld, Start `(0, 3)` -> Goal `(11, 3)`)
- **Reward Structure**: `-1` per step, `-100` for stepping into the cliff (`row 3, cols 1..10`) with immediate reset to Start
- **Exploration**: Multiplicatively decayed epsilon-greedy policy with reproducible RNG seeding
- **Optimal Convergence**: Converges deterministically to the **13-step optimal cliff-edge policy** (greedy return `-13.0`)

---

## Quick Start

```bash
git clone https://github.com/alhoulsy0/Cliff-Walking-RL.git
cd Cliff-Walking-RL
pip install -r requirements.txt
python -m src.main --episodes 500 --seed 42
```

### CLI Options

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--episodes` | `500` | Number of training episodes |
| `--alpha` | `0.5` | TD learning rate |
| `--gamma` | `0.99` | Future reward discount factor |
| `--epsilon` | `0.1` | Initial exploration probability |
| `--seed` | `42` | Random seed for deterministic runs |
| `--quiet` | `False` | Suppress training logs |

---

## Testing & Linting

```bash
ruff check src tests
pytest -v
```

---

## License

Licensed under the [MIT License](LICENSE).
