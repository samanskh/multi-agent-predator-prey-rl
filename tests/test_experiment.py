import random
import unittest

import numpy as np

from src.agent import Agent, state_to_index
from src.env import GridWorld, RewardScenario, WallType
from src.experiment import ExperimentConfig, run_experiment


def hunters(size=6, prey=1, is_local=True):
    return [Agent(size, 2, prey, is_local, size, True, rng=random.Random(seed)) for seed in range(2)]


class GridWorldTests(unittest.TestCase):
    def make_env(self, agents=None, **options):
        arguments = {
            "size": 6, "max_steps": 10, "agents": agents or hunters(), "is_local": True,
            "is_random_prey": True, "num_preys": 1, "step_reward": -1,
            "selfishOrCoop": RewardScenario.COOPERATIVE, "rng": random.Random(12),
        }
        return GridWorld(**(arguments | options))

    def test_reset_restores_predator_positions_and_episode_counters(self):
        env = self.make_env()
        for agent in env.agents:
            agent.position = [-1, -1]
        env.steps, env.captured, env.done = 10, 1, True
        env.reset()
        self.assertTrue(all(0 <= coordinate < 6 for agent in env.agents for coordinate in agent.position))
        self.assertEqual((env.steps, env.captured, env.done), (0, 0, False))

    def test_two_predators_score_a_single_capture_once(self):
        env = self.make_env()
        for agent in env.agents:
            agent.position = [2, 1]
        env.preys = [[2, 2]]
        env.prey_move = lambda prey: 4
        reward, done = env.step(learn=False)
        self.assertTrue(done)
        self.assertEqual(env.captured, 1)
        self.assertEqual(reward, 99)

    def test_selfish_capture_rewards_only_the_capturing_predator(self):
        env = self.make_env(selfishOrCoop=RewardScenario.SELFISH)
        env.agents[0].position, env.agents[1].position = [2, 1], [4, 4]
        env.preys = [[2, 2]]
        env.prey_move = lambda prey: 4
        rewards, done = env.step(learn=False)
        self.assertTrue(done)
        self.assertEqual(rewards, [99, -1])

    def test_evaluation_leaves_q_tables_unchanged(self):
        agent = Agent(6, 1, 1, True, 6, False, rng=random.Random(12))
        agent.epsilon = 0
        agent.Q[(0, 0, 0, 0, 0)] = np.ones(5)
        env = self.make_env([agent], max_steps=2)
        before = {key: values.copy() for key, values in agent.Q.items()}
        while not env.done:
            env.step(learn=False)
        self.assertEqual(agent.Q.keys(), before.keys())
        for key in before:
            np.testing.assert_array_equal(agent.Q[key], before[key])

    def test_terminal_q_update_does_not_bootstrap(self):
        agent = Agent(6, 1, 1, True, 6, False)
        key = (0, 0, 0, 0, 0)
        agent.Q[key] = np.full(5, 50.0)
        agent.update(key, 0, 100, None)
        self.assertAlmostEqual(agent.Q[key][0], 55.0)

    def test_global_state_uses_grid_size_and_a_captured_prey_slot(self):
        size = 4
        env = self.make_env(hunters(size, 2, False), size=size, num_preys=2, is_local=False)
        full = env.get_state(0)
        env.preys = env.preys[:1]
        env.captured = 1
        partial = env.get_state(0)
        self.assertEqual(len(full), len(partial))
        self.assertEqual(partial[-2:], (-1, -1))
        self.assertNotEqual(state_to_index(full, False, size, num_preys=2),
                            state_to_index(partial, False, size, num_preys=2))
        self.assertEqual(state_to_index((0, 0, 3, 3), False, size), 15)

    def test_torus_wraps_and_greedy_takes_the_wrapped_step(self):
        env = self.make_env(walls=WallType.TORUS)
        env.agents[0].position = [0, 2]
        env.preys = [[5, 2]]
        action = env.agents[0].choose_action(env.closest_prey_offset(0))
        self.assertEqual(env.move(env.agents[0].position, action), [5, 2])


class ExperimentTests(unittest.TestCase):
    def test_repeated_seed_reproduces_evaluation(self):
        config = ExperimentConfig(training_episodes=20, evaluation_episodes=10)
        first = run_experiment(config)
        second = run_experiment(config)
        self.assertEqual((first.capture_rate, first.mean_episode_steps, first.mean_return_per_predator),
                         (second.capture_rate, second.mean_episode_steps, second.mean_return_per_predator))
        np.testing.assert_array_equal(first.visits, second.visits)
        self.assertEqual(first.rollout, second.rollout)
