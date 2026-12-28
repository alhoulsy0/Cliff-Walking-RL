"""Unit and convergence tests for Cliff Walking Q-Learning."""

import numpy as np
import pytest

from src.agents.q_learning import QLearningAgent
from src.envs.cliff_walking import CliffWalkingEnv
from src.main import run_simulation


def test_environment_dimensions_and_reset():
    env = CliffWalkingEnv()
    assert env.state_count == 48
    assert env.action_count == 4

    start_state = env.reset()
    assert start_state == 36
    assert (env.pos_x, env.pos_y) == (0, 3)
    assert env.fell_off_cliff is False


def test_boundary_clamping():
    env = CliffWalkingEnv()
    env.reset()

    # Moving left or down from bottom-left corner stays at start
    state, reward, done = env.step(CliffWalkingEnv.ACTION_LEFT)
    assert state == 36
    assert reward == -1.0
    assert done is False

    state, reward, done = env.step(CliffWalkingEnv.ACTION_DOWN)
    assert state == 36
    assert reward == -1.0
    assert done is False


def test_cliff_penalty_resets_to_start():
    env = CliffWalkingEnv()
    env.reset()

    # Moving right from (0, 3) enters cliff at (1, 3)
    state, reward, done = env.step(CliffWalkingEnv.ACTION_RIGHT)
    assert env.fell_off_cliff is True
    assert reward == -100.0
    assert state == 36
    assert done is False


def test_optimal_path_reaches_goal():
    env = CliffWalkingEnv()
    env.reset()

    # Optimal cliff-edge path: Up once, Right 11 times, Down once (13 steps, -13 return)
    actions = (
        [CliffWalkingEnv.ACTION_UP]
        + [CliffWalkingEnv.ACTION_RIGHT] * 11
        + [CliffWalkingEnv.ACTION_DOWN]
    )
    total_reward = 0.0
    done = False
    for action in actions:
        _, reward, done = env.step(action)
        total_reward += reward

    assert done is True
    assert total_reward == -13.0


def test_invalid_action_raises():
    env = CliffWalkingEnv()
    env.reset()
    with pytest.raises(ValueError):
        env.step(99)


def test_q_learning_bellman_update():
    agent = QLearningAgent(state_count=4, action_count=2, alpha=0.5, gamma=0.9, seed=0)
    agent.q_table[1, 0] = 10.0

    td_error = agent.learn(state=0, action=1, reward=-1.0, next_state=1, done=False)
    expected_q = 0.5 * (-1.0 + 0.9 * 10.0)
    assert np.isclose(agent.q_table[0, 1], expected_q)
    assert np.isclose(td_error, 8.0)


def test_q_learning_converges_to_optimal_return():
    result = run_simulation(episodes=400, seed=42, verbose=False)
    assert result["reached_goal"] is True
    assert result["eval_reward"] == -13.0
    assert len(result["trajectory"]) == 14
