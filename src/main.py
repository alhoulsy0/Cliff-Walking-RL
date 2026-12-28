"""CLI entry point for training and evaluating the Q-Learning Cliff Walking agent."""

from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

from src.agents.q_learning import QLearningAgent
from src.envs.cliff_walking import CliffWalkingEnv


def evaluate_greedy_policy(
    env: CliffWalkingEnv,
    agent: QLearningAgent,
    max_steps: int = 100,
) -> Tuple[List[int], float, bool]:
    """Roll out the learned greedy policy without exploration."""
    state = env.reset()
    trajectory = [state]
    total_reward = 0.0
    done = False

    for _ in range(max_steps):
        action = agent.greedy_action(state)
        next_state, reward, done = env.step(action)
        total_reward += reward
        trajectory.append(next_state)
        state = next_state
        if done:
            break

    return trajectory, total_reward, done


def run_simulation(
    episodes: int = 500,
    alpha: float = 0.5,
    gamma: float = 0.99,
    epsilon: float = 0.1,
    epsilon_decay: float = 0.005,
    max_steps_per_episode: int = 500,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, object]:
    """Train a Q-Learning agent on Cliff Walking and evaluate the learned policy."""
    env = CliffWalkingEnv(seed=seed)
    agent = QLearningAgent(
        state_count=env.state_count,
        action_count=env.action_count,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        seed=seed,
    )

    episode_rewards: List[float] = []

    if verbose:
        print(f"Starting Q-Learning training for {episodes} episodes (seed={seed})...")

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0.0
        done = False

        for _ in range(max_steps_per_episode):
            action = agent.choose_action(state, env.action_space)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state, done=done)
            state = next_state
            total_reward += reward
            if done:
                break

        agent.decay_epsilon(epsilon_decay)
        episode_rewards.append(total_reward)

        if verbose and (ep + 1) % max(1, episodes // 10) == 0:
            window = episode_rewards[-50:]
            avg_reward = sum(window) / len(window)
            print(
                f"Episode {ep + 1:>4}/{episodes} | "
                f"Return: {total_reward:>6.1f} | "
                f"Rolling Avg(50): {avg_reward:>6.2f} | "
                f"Epsilon: {agent.epsilon:.4f}"
            )

    trajectory, eval_reward, reached_goal = evaluate_greedy_policy(env, agent)

    if verbose:
        print("\nTraining complete.")
        print(
            f"Greedy Evaluation -> Reached Goal: {reached_goal} | "
            f"Steps: {len(trajectory) - 1} | Total Return: {eval_reward:.1f}"
        )
        env.reset()
        print("\nLearned Optimal Trajectory (* = path, X = cliff, G = goal):")
        env.render(path=trajectory)

    return {
        "episode_rewards": episode_rewards,
        "trajectory": trajectory,
        "eval_reward": eval_reward,
        "reached_goal": reached_goal,
        "agent": agent,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Q-Learning agent on Cliff Walking.")
    parser.add_argument("--episodes", type=int, default=500, help="Number of training episodes.")
    parser.add_argument("--alpha", type=float, default=0.5, help="Learning rate.")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor.")
    parser.add_argument("--epsilon", type=float, default=0.1, help="Initial exploration rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--quiet", action="store_true", help="Suppress console output.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_simulation(
        episodes=args.episodes,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=args.epsilon,
        seed=args.seed,
        verbose=not args.quiet,
    )
