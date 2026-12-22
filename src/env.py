import random
from enum import Enum

from .agent import ACTION_COUNT


class RewardScenario(Enum):
    COOPERATIVE = "Cooperative"
    SELFISH = "Selfish"


class WallType(Enum):
    TORUS = "Torus"
    HARD = "Hard"


MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0), (0, 0))


class GridWorld:
    def __init__(
        self, size, max_steps, agents, is_local, is_random_prey, num_preys, step_reward, selfishOrCoop,
        *, walls=WallType.HARD, rng=None,
    ):
        self.size = size
        self.max_steps = max_steps
        self.agents = agents
        self.num_preys = num_preys
        self.is_local = is_local
        self.reward_scenario = selfishOrCoop
        self.WINNING_REWARD = 100
        self.walls = walls
        self.is_random_prey = is_random_prey
        self.step_reward = step_reward
        self.rng = rng if rng is not None else random
        self.reset()

    def reset(self):
        for agent in self.agents:
            agent.position = [self.rng.randrange(self.size), self.rng.randrange(self.size)]
        self.preys = [[self.rng.randrange(self.size), self.rng.randrange(self.size)]
                      for _ in range(self.num_preys)]
        self.steps = 0
        self.captured = 0
        self.done = False

    def offset(self, start, end):
        dx, dy = start[0] - end[0], start[1] - end[1]
        if self.walls == WallType.TORUS:
            half = self.size // 2
            dx = (dx + half) % self.size - half
            dy = (dy + half) % self.size - half
        return dx, dy

    def distance(self, start, end):
        dx, dy = self.offset(start, end)
        return abs(dx) + abs(dy)

    def closest_prey_offset(self, agent_idx):
        position = self.agents[agent_idx].position
        if not self.preys:
            return 0, 0
        prey = min(self.preys, key=lambda prey: self.distance(position, prey))
        return self.offset(position, prey)

    def get_local_state(self, agent_idx):
        position = self.agents[agent_idx].position
        dx, dy = self.closest_prey_offset(agent_idx)

        def bucket(value):
            if abs(value) < 2:
                return 0
            scale = 1 if abs(value) < 4 else 2
            return scale if value > 0 else -scale

        same_row, same_col = 0, 0
        directions = [0, 0, 0, 0]
        for i, other in enumerate(self.agents):
            if i == agent_idx:
                continue
            other_dx, other_dy = self.offset(other.position, position)
            same_row |= int(other_dy == 0)
            same_col |= int(other_dx == 0)
            if abs(other_dx) > abs(other_dy):
                directions[1 if other_dx > 0 else 3] += 1
            elif other_dy != 0:
                directions[2 if other_dy > 0 else 0] += 1

        direction = max(range(4), key=directions.__getitem__)
        return bucket(dx), bucket(dy), same_row, same_col, direction

    def get_state(self, agent_idx):
        if self.is_local:
            return self.get_local_state(agent_idx)

        positions = [agent.position for agent in self.agents] + self.preys
        if self.num_preys > 1:
            positions += [(-1, -1)] * self.captured
        return tuple(coordinate for position in positions for coordinate in position)

    def move(self, pos, action):
        dx, dy = MOVES[action]
        x, y = pos[0] + dx, pos[1] + dy
        if self.walls == WallType.TORUS:
            return [x % self.size, y % self.size]
        if 0 <= x < self.size and 0 <= y < self.size:
            return [x, y]
        return list(pos)

    def prey_move(self, prey):
        if self.is_random_prey:
            return self.rng.randrange(ACTION_COUNT)

        nearest = min(self.agents, key=lambda agent: self.distance(agent.position, prey))
        distances = [self.distance(self.move(prey, action), nearest.position) for action in range(ACTION_COUNT)]
        best = max(distances)
        return self.rng.choice([action for action, distance in enumerate(distances) if distance == best])

    def step(self, *, learn=True):
        selfish = self.reward_scenario == RewardScenario.SELFISH
        if self.done:
            return ([0] * len(self.agents) if selfish else 0), True

        states = [self.closest_prey_offset(i) if agent.greedy_baseline else self.get_state(i)
                  for i, agent in enumerate(self.agents)]
        actions = [agent.choose_action(state) for agent, state in zip(self.agents, states)]

        self.steps += 1
        self.preys = [self.move(prey, self.prey_move(prey)) for prey in self.preys]
        for agent, action in zip(self.agents, actions):
            agent.position = self.move(agent.position, action)

        survivors = []
        captures_by_agent = [0] * len(self.agents)
        for prey in self.preys:
            winners = [i for i, agent in enumerate(self.agents) if agent.position == prey]
            if winners:
                self.captured += 1
                for i in winners:
                    captures_by_agent[i] += 1
            else:
                survivors.append(prey)

        captures_this_step = len(self.preys) - len(survivors)
        self.preys = survivors
        self.done = not self.preys or self.steps >= self.max_steps

        if selfish:
            rewards = [self.step_reward + count * self.WINNING_REWARD for count in captures_by_agent]
        else:
            rewards = [self.step_reward + captures_this_step * self.WINNING_REWARD] * len(self.agents)

        if learn:
            for i, agent in enumerate(self.agents):
                next_state = None if self.done else self.get_state(i)
                agent.update(states[i], actions[i], rewards[i], next_state)

        return (rewards if selfish else rewards[0]), self.done
