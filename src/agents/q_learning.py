# Import from the specific cliff environment module 
from abua0028_lab2_cliff_env import Env 
import numpy as np
import time
import os

env = Env()

# QTable initialized with random values for 48 states and 4 actions
qtable = np.random.rand(env.stateCount, env.actionCount).tolist()

# Hyperparameters 
episodes = 50  # number of trials for training the agent
gamma = 0.1     # Higher gamma values future rewards more , this is the discount factor,  however setting this to 0 means the agent worry about the next state reward only
epsilon = 0.1   # Exploration raet 10% of the time, the agent will ignore its brain and try a completely random move
decay = 0.08    # to adjust the epsilon value :less mean reducing the exploration rate slowly over time for each episod run

# Training loop
for i in range(episodes):
    state, reward, done = env.reset()
    steps = 0
    total_reward = 0 # Track the Return (accumulated reward) 

    while not done: # ididnt reach teh goal
        os.system('clear')
        print("Episode #", i+1, "/", episodes)
        env.render()
        time.sleep(0.01)

        steps += 1

        # Epsilon-greedy action selection (balancing Explitationa nd exploration)
        if np.random.uniform() < epsilon: # if teh random number ( 0-1) is less than epsilon (0.1) then explore
            action = env.randomAction()
        else:
            action = qtable[state].index(max(qtable[state]))

        # Perform action and get feedback
        next_state, reward, done = env.step(action)
        total_reward += reward # Sum rewards for the Return 

        # Q-learning update (Bellman Equation)
        qtable[state][action] = reward + gamma * max(qtable[next_state])
        
        state = next_state

    # Decay exploration as the agent learns
    epsilon -= decay * epsilon

    # Print results for the demonstration 
    print(f"\nEpisode {i+1} complete")
    print(f"Steps: {steps}")
    print(f"Return (Total Accumulated Reward): {total_reward}") 
    time.sleep(0.5)
