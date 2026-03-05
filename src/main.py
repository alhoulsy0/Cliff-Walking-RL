import time
from src.envs.cliff_walking import CliffWalkingEnv
from src.agents.q_learning import QLearningAgent

def run_simulation(episodes=500):
    env = CliffWalkingEnv()
    agent = QLearningAgent(env.state_count, len(env.action_space))
    
    print("🚀 Starting Training...")
    
    for ep in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.choose_action(state, env.action_space)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state)
            
            state = next_state
            total_reward += reward

        agent.decay_epsilon(0.01) # Gradually move from exploration to exploitation
        
        if (ep + 1) % 50 == 0:
            print(f"Episode {ep+1}: Total Reward = {total_reward}")

    print("\n✅ Training Complete. Final Optimal Path:")
    state = env.reset()
    env.render() # Show the final state

if __name__ == "__main__":
    run_simulation()