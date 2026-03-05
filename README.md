# 🧗 Cliff Walking: Q-Learning Reinforcement Learning

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An implementation of the classic **Cliff Walking** reinforcement learning problem from the Sutton & Barto textbook. This project demonstrates an agent's ability to navigate a grid-world while avoiding a high-penalty "cliff" using the **Q-Learning** algorithm.



## 🧠 Technical Highlights
* **Algorithm:** Q-Learning (Off-policy TD Control).
* **State Space:** 48 discrete states (4x12 grid).
* **Reward Structure:** -1 per step, -100 for falling off the cliff.
* **Exploration:** Epsilon-Greedy strategy with linear decay.

## 🛠️ Installation & Usage
1. Clone the repo: `git clone https://github.com/alhoulsy0/Cliff-Walking-RL.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the agent: `python main.py`

## 📊 Results
The agent successfully learns to take the "safe" path (the top row) rather than the "optimal" path (the row right above the cliff) to maximize its long-term reward and minimize the risk of falling.
