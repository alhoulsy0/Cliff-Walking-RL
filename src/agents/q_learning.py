"""Tabular Q-Learning agent with epsilon-greedy exploration."""

from __future__ import annotations

from typing import Optional, Sequence
import numpy as np


class QLearningAgent:
    """Off-policy Temporal-Difference (Q-Learning) control agent."""

    def __init__(
        self,
        state_count: int,
        action_count: int,
        alpha: float = 0.5,
        gamma: float = 0.99,
        epsilon: float = 0.1,
        epsilon_min: float = 0.01,
        seed: Optional[int] = None,
    ) -> None:
        if state_count <= 0 or action_count <= 0:
            raise ValueError("state_count and action_count must be positive integers.")
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1].")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1].")

        self.state_count = state_count
        self.action_count = action_count
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min

        self.q_table: np.ndarray = np.zeros((state_count, action_count), dtype=np.float64)
        self._rng = np.random.default_rng(seed)

    def choose_action(self, state: int, action_space: Sequence[int]) -> int:
        """Select an action using an epsilon-greedy policy."""
        if self._rng.random() < self.epsilon:
            return int(self._rng.choice(action_space))
        return self.greedy_action(state)

    def greedy_action(self, state: int) -> int:
        """Select the highest-value action for the given state (random tie-breaking)."""
        q_values = self.q_table[state]
        max_val = np.max(q_values)
        best_actions = np.flatnonzero(np.isclose(q_values, max_val))
        return int(self._rng.choice(best_actions))

    def learn(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool = False,
    ) -> float:
        """Apply one Bellman optimality update and return the TD error."""
        best_next_q = 0.0 if done else float(np.max(self.q_table[next_state]))
        td_target = reward + self.gamma * best_next_q
        td_error = td_target - float(self.q_table[state, action])
        self.q_table[state, action] += self.alpha * td_error
        return td_error

    def decay_epsilon(self, decay_rate: float = 0.01) -> float:
        """Multiplicatively decay exploration rate down to epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * (1.0 - decay_rate))
        return self.epsilon
