import argparse
import math
import random
from dataclasses import dataclass
from statistics import mean

import numpy as np

from .agent import Agent
from .env import GridWorld, RewardScenario, WallType


POLICIES = ("q-learning", "random", "greedy")


@dataclass(frozen=True)
class ExperimentConfig:
    grid_size: int = 6
    predators: int = 2
    prey: int = 1
    max_steps: int = 50
    training_episodes: int = 300
    evaluation_episodes: int = 100
    observation: str = "local"
    prey_policy: str = "random"
    walls: WallType = WallType.HARD
    reward_scenario: RewardScenario = RewardScenario.COOPERATIVE
    step_reward: float = -1.0
    epsilon_decay: float = 0.99
    seed: int = 42

    def validate(self):
        if self.grid_size < 2:
            raise ValueError("Grid size must be at least 2.")
        if min(self.predators, self.prey, self.max_steps, self.evaluation_episodes) < 1:
            raise ValueError("Predators, prey, max steps, and evaluation episodes must be positive.")
        if self.training_episodes < 0:
            raise ValueError("Training episodes cannot be negative.")
        if self.observation not in ("local", "global") or self.prey_policy not in ("random", "escape"):
            raise ValueError("Choose local/global observation and a random/escape prey policy.")
        if not math.isfinite(self.step_reward):
            raise ValueError("Step reward must be finite.")
        if not 0 < self.epsilon_decay <= 1:
            raise ValueError("Epsilon decay must be above 0 and at most 1.")


@dataclass
class ExperimentResult:
    policy: str
    capture_rate: float
    mean_steps_to_capture: float | None
    mean_episode_steps: float
    mean_return_per_predator: float
    visits: np.ndarray
    rollout: list


def run_episode(env, *, learn, visits=None, rollout=None):
    total = 0.0
    while not env.done:
        reward, _ = env.step(learn=learn)
        total += mean(reward) if isinstance(reward, list) else reward
        if visits is not None:
            for agent in env.agents:
                x, y = agent.position
                visits[y, x] += 1
        if rollout is not None:
            rollout.append(([agent.position[:] for agent in env.agents], [prey[:] for prey in env.preys]))
    return total


def run_experiment(config, policy="q-learning"):
    config.validate()
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")

    rng = random.Random(config.seed)
    is_local = config.observation == "local"
    agents = [
        Agent(config.grid_size, config.predators, config.prey, is_local, config.grid_size,
              policy == "greedy", rng=random.Random(rng.getrandbits(64)))
        for _ in range(config.predators)
    ]
    env = GridWorld(
        config.grid_size, config.max_steps, agents, is_local, config.prey_policy == "random",
        config.prey, config.step_reward, config.reward_scenario,
        walls=config.walls, rng=random.Random(config.seed),
    )

    if policy == "q-learning":
        for _ in range(config.training_episodes):
            env.reset()
            run_episode(env, learn=True)
            for agent in agents:
                agent.dec_epsilon(config.epsilon_decay)

    # Reuse evaluation seeds across policies even when their episode lengths differ.
    evaluation_seeds = random.Random(config.seed + 1)
    for i, agent in enumerate(agents):
        agent.epsilon = 1.0 if policy == "random" else 0.0
        agent.rng.seed(config.seed + 2 + i)

    visits = np.zeros((config.grid_size, config.grid_size), dtype=int)
    rollout = []
    steps, captured_steps, returns = [], [], []
    for episode in range(config.evaluation_episodes):
        env.rng.seed(evaluation_seeds.getrandbits(64))
        env.reset()
        returns.append(run_episode(env, learn=False, visits=visits, rollout=rollout if episode == 0 else None))
        steps.append(env.steps)
        if env.captured == config.prey:
            captured_steps.append(env.steps)

    return ExperimentResult(
        policy=policy,
        capture_rate=len(captured_steps) / config.evaluation_episodes,
        mean_steps_to_capture=mean(captured_steps) if captured_steps else None,
        mean_episode_steps=mean(steps),
        mean_return_per_predator=mean(returns),
        visits=visits,
        rollout=rollout,
    )


def main():
    parser = argparse.ArgumentParser(description="Compare predator policies in a seeded gridworld.")
    parser.add_argument("--policy", choices=("all", *POLICIES), default="all")
    parser.add_argument("--grid-size", type=int, default=6)
    parser.add_argument("--predators", type=int, default=2)
    parser.add_argument("--prey", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--training-episodes", type=int, default=300)
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    parser.add_argument("--observation", choices=("local", "global"), default="local")
    parser.add_argument("--prey-policy", choices=("random", "escape"), default="random")
    parser.add_argument("--walls", choices=("hard", "torus"), default="hard")
    parser.add_argument("--reward", choices=("cooperative", "selfish"), default="cooperative")
    parser.add_argument("--step-reward", type=float, default=-1.0)
    parser.add_argument("--epsilon-decay", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = ExperimentConfig(
        grid_size=args.grid_size, predators=args.predators, prey=args.prey, max_steps=args.max_steps,
        training_episodes=args.training_episodes, evaluation_episodes=args.evaluation_episodes,
        observation=args.observation, prey_policy=args.prey_policy, walls=WallType[args.walls.upper()],
        reward_scenario=RewardScenario[args.reward.upper()], step_reward=args.step_reward,
        epsilon_decay=args.epsilon_decay, seed=args.seed,
    )
    try:
        config.validate()
    except ValueError as error:
        parser.error(str(error))

    policies = POLICIES if args.policy == "all" else (args.policy,)
    print(f"Seed {config.seed} | {config.evaluation_episodes} evaluation episodes per policy")
    print(f"{'Policy':<12} {'Capture rate':>12} {'Steps to capture':>16} {'Steps/episode':>14} {'Return/predator':>16}")
    for policy in policies:
        result = run_experiment(config, policy)
        steps = "-" if result.mean_steps_to_capture is None else f"{result.mean_steps_to_capture:.2f}"
        print(f"{policy:<12} {result.capture_rate:>11.1%} {steps:>16} "
              f"{result.mean_episode_steps:>14.2f} {result.mean_return_per_predator:>16.2f}")


if __name__ == "__main__":
    main()
