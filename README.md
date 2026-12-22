# Multi-Agent Predator–Prey RL

A Python gridworld experiment that compares independent tabular Q-learning with random and greedy predator policies. Change the reward scheme, observation representation, boundary type, and prey policy to see how they affect capture performance.

## Quick start

From the repository root, use Python 3.11 or 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.experiment --seed 42
```

The default comparison trains the Q-learning policy for 300 episodes, then evaluates all three policies on the same initial conditions with exploration disabled for the learned policy. Training and evaluation use separate random streams. Each evaluation episode starts with newly sampled positions, and Q-tables stay fixed.

![Bar charts comparing capture rate and steps to capture for the three policies](docs/policy-comparison.png)

For this seed and configuration, Q-learning captured the prey in **98 of 100** episodes, compared with **79** for random movement and **100** for the greedy baseline. The greedy policy uses the exact direction to the nearest prey, while the default learner uses a coarser observation. These numbers describe one configuration and seed.

To try a selfish reward, wrapping boundaries, and escaping prey:

```powershell
.\.venv\Scripts\python.exe -m src.experiment --seed 42 --walls torus --prey-policy escape --reward selfish
```

Use `--help` for grid size, predator and prey counts, local or global observations, training duration, and other settings.

## How it works

- Each predator has its own sparse Q-table and learns with epsilon-greedy exploration. Local observations use the nearest prey and coarse information about teammates. Global observations include all positions. The number of possible global observations still grows quickly with grid size and the number of entities.
- Predators earn a shared capture reward in cooperative mode. In selfish mode, each predator occupying a captured prey's cell receives its own reward. Capture rate counts an episode only when all prey are caught before or on the final step. Mean steps to capture uses successful episodes, and return is averaged per predator.
- Hard walls block movement at the edge. A torus wraps coordinates. Prey can move randomly or choose a step that increases its distance from the nearest predator.

## Notebook and tests

The [experiment notebook](notebooks%28experiments%29/experiments.ipynb) contains scenario comparisons, a visitation heatmap, and a sample rollout animation. To launch it:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv\Scripts\python.exe -m notebook "notebooks(experiments)/experiments.ipynb"
```

Run the regression tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests`.

The [original Q-table snapshots](qtables) are historical artifacts from the earlier experiment code. The current CLI and notebook train fresh policies without loading those files.

## Author

Saman Khajeamiri
