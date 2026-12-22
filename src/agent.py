import random

import numpy as np


ACTION_COUNT = 5
ZERO_VALUES = np.zeros(ACTION_COUNT)


def state_to_index(state, is_local, gridSize=6, *, num_preys=1):
    if is_local:
        return state

    cell_count = gridSize * gridSize
    base = cell_count + (num_preys > 1)
    index = 0
    for x, y in zip(state[::2], state[1::2]):
        # A captured prey occupies a reserved digit in multi-prey states.
        digit = cell_count if (x, y) == (-1, -1) else int(x) + gridSize * int(y)
        index = index * base + digit
    return index


class Agent:
    def __init__(self, size, numAgents, numPreys, isLocal, gridSize, greedy_baseline, *, rng=None):
        self.size = size
        self.isLocal = isLocal
        self.grid_size = gridSize
        self.num_preys = numPreys
        self.Q = {}
        self.epsilon = 1.0
        self.alpha = 0.1
        self.gamma = 0.9
        self.rng = rng if rng is not None else random
        self.position = [self.rng.randrange(size), self.rng.randrange(size)]
        self.greedy_baseline = greedy_baseline

    def dec_epsilon(self, factor):
        self.epsilon = max(0.05, self.epsilon * factor)

    def state_key(self, state):
        return state_to_index(state, self.isLocal, self.grid_size, num_preys=self.num_preys)

    def choose_action(self, state):
        if self.greedy_baseline:
            dx, dy = state[:2]
            if dx > 0:
                return 3
            if dx < 0:
                return 1
            if dy > 0:
                return 0
            if dy < 0:
                return 2
            return 4

        if self.epsilon > 0 and self.rng.random() < self.epsilon:
            return self.rng.randrange(ACTION_COUNT)

        return int(np.argmax(self.Q.get(self.state_key(state), ZERO_VALUES)))

    def update(self, state, action, reward, next_state):
        if self.greedy_baseline:
            return

        index = self.state_key(state)
        if index not in self.Q:
            self.Q[index] = np.zeros(ACTION_COUNT)
        values = self.Q[index]
        future = 0.0 if next_state is None else np.max(self.Q.get(self.state_key(next_state), ZERO_VALUES))
        values[action] += self.alpha * (reward + self.gamma * future - values[action])
