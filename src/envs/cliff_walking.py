"""Sutton & Barto Cliff Walking 4x12 gridworld environment."""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np


class CliffWalkingEnv:
    """Classic 4x12 Cliff Walking environment (Sutton & Barto, Example 6.6).

    Grid layout (row 0 is top, row 3 is bottom):
        - Start (S): (x=0, y=3)  -> state 36
        - Goal  (G): (x=11, y=3) -> state 47
        - Cliff (X): (x=1..10, y=3) -> penalty -100 and instant reset to Start

    Actions:
        0: Left
        1: Right
        2: Up
        3: Down
    """

    ACTION_LEFT = 0
    ACTION_RIGHT = 1
    ACTION_UP = 2
    ACTION_DOWN = 3

    def __init__(self, height: int = 4, width: int = 12, seed: Optional[int] = None) -> None:
        self.height = height
        self.width = width
        self.start_pos = (0, height - 1)
        self.goal_pos = (width - 1, height - 1)

        self.pos_x, self.pos_y = self.start_pos
        self.action_space: List[int] = [
            self.ACTION_LEFT,
            self.ACTION_RIGHT,
            self.ACTION_UP,
            self.ACTION_DOWN,
        ]
        self.state_count: int = self.height * self.width
        self.action_count: int = len(self.action_space)
        self.fell_off_cliff: bool = False
        self._rng = np.random.default_rng(seed)

    def _encode_state(self, x: int, y: int) -> int:
        return self.width * y + x

    def is_cliff(self, x: int, y: int) -> bool:
        """Return True if (x, y) lies in the cliff region."""
        return y == self.height - 1 and 0 < x < self.width - 1

    def reset(self) -> int:
        """Reset agent to the start cell and return the initial state index."""
        self.pos_x, self.pos_y = self.start_pos
        self.fell_off_cliff = False
        return self._encode_state(self.pos_x, self.pos_y)

    def step(self, action: int) -> Tuple[int, float, bool]:
        """Apply an action and return (next_state, reward, done)."""
        if action not in self.action_space:
            raise ValueError(f"Invalid action {action!r}. Expected one of {self.action_space}.")

        if action == self.ACTION_LEFT and self.pos_x > 0:
            self.pos_x -= 1
        elif action == self.ACTION_RIGHT and self.pos_x < self.width - 1:
            self.pos_x += 1
        elif action == self.ACTION_UP and self.pos_y > 0:
            self.pos_y -= 1
        elif action == self.ACTION_DOWN and self.pos_y < self.height - 1:
            self.pos_y += 1

        if self.is_cliff(self.pos_x, self.pos_y):
            self.fell_off_cliff = True
            reward = -100.0
            self.pos_x, self.pos_y = self.start_pos
        else:
            self.fell_off_cliff = False
            reward = -1.0

        done = (self.pos_x, self.pos_y) == self.goal_pos
        next_state = self._encode_state(self.pos_x, self.pos_y)
        return next_state, reward, done

    def random_action(self) -> int:
        """Sample a uniform random action."""
        return int(self._rng.choice(self.action_space))

    def render_to_string(self, path: Optional[List[int]] = None) -> str:
        """Return an ASCII visualization of the gridworld."""
        path_set = set(path) if path else set()
        rows: List[str] = []
        for y in range(self.height):
            cells: List[str] = []
            for x in range(self.width):
                state = self._encode_state(x, y)
                if (x, y) == (self.pos_x, self.pos_y):
                    cells.append("O")
                elif (x, y) == self.goal_pos:
                    cells.append("G")
                elif self.is_cliff(x, y):
                    cells.append("X")
                elif state in path_set:
                    cells.append("*")
                else:
                    cells.append(".")
            rows.append(" ".join(cells))
        return "\n".join(rows)

    def render(self, path: Optional[List[int]] = None) -> None:
        """Print the ASCII gridworld to stdout."""
        print(self.render_to_string(path=path))


# Backwards-compatible alias
Env = CliffWalkingEnv
