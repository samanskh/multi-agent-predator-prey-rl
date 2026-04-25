# Multi-Agent Predator-Prey RL (Q-Learning, Cooperation Analysis)
A multi-agent reinforcement learning project where multiple predator agents learn to capture prey in a gridworld using independent Q-learning.
The project explores cooperation vs selfish behavior, non-stationary environments, and how design choices affect emergent strategies.

## Key Concepts
- Multi-Agent Reinforcement Learning (MARL)
- Independent Q-Learning
- Non-Stationary Environments
- Emergent Cooperative Behavior
- Reward Design & Exploration Strategies

## Features
Environment
  - Configurable grid size
  - Multiple predators and multiple prey
  - Two boundary types:
    - Wall (blocked edges)
    - Torus (wrap-around world)
  - Prey behaviors:
    - Random movement
    - Escape from nearest predator

Learning
- Independent Q-table per agent
- Epsilon-greedy action selection
- Configurable exploration:
  - Fixed epsilon
  - Decaying epsilon (decay_value)
- Customizable reward design:
  - step_reward (time penalty)
  - Capture reward

Scenarios & Experiments
- Cooperative vs Selfish rewards
- Varying:
  - Grid size
  - Number of agents
  - Number of prey
  - Max steps per episode
  - Training episodes (num_training_episodes)
  - Test episodes (num_test_episodes)
- Prey type:
  - Random vs escaping
- State representation:
  - Local (is_local)
  - Global

Baselines
- Random policy
- Greedy baseline (greedy_baseline)

Persistence
- Save and load trained models:
  - qtables.npz

## Evaluation Metrics
- Success Rate (capture rate)
- Average Steps to Capture
- Average Reward
- Stability across multiple runs

## Experiments
The project includes multiple experiments analyzing:

- Effect of cooperation vs selfish reward design
- Impact of number of agents on performance
- Influence of environment size on learning speed
- Difficulty changes with smarter prey behavior
- Exploration strategy (epsilon decay vs fixed)

## How to Run
Run experiments (Notebook)
notebooks/experiments.ipynb

## Project Structure
.
├── src/              # Core logic (environment, agent)
├── notebooks/        # Experiments and visualization
├── qtables/          # Saved Q-tables
├── README.md

## Highlights
- Designed a scalable state representation to control Q-table size
- Handled non-stationarity in a multi-agent setting
- Demonstrated emergent cooperation without explicit communication
- Compared learned policies with baseline strategies

## Author
Saman Khajeamiri
