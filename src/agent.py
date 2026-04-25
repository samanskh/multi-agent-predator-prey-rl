import numpy as np
import random
import copy
from collections import defaultdict

def state_to_index(state,is_local,gridSize = 6):
    # x1, y1, x2, y2, x3, y3, xp, yp = state
    if is_local == True:
        return state
    pos = 0
    poses = []
    for i in range(len(state)):
        if i % 2 == 0:
            pos += state[i]
        else:
            pos += gridSize * state[i]
            poses.append(pos)
            pos = 0
    # pos_h1 = x1 + 6*y1
    # pos_h2 = x2 + 6*y2
    # pos_h3 = x3 + 6*y3
    # pos_p  = xp + 6*yp
    pow = 0
    index = 0
    base = gridSize * gridSize  #36
    for i in reversed(poses):
        index += i*((base)**pow)
        pow += 1

    return index
class Agent:
    def __init__(self, size, numAgents,numPreys,isLocal,gridSize, greedy_baseline):
        self.size = size
        self.isLocal = isLocal
        if isLocal:
            self.Q = defaultdict(lambda: np.zeros(5))
        else:
            NUM_STATES = (gridSize * gridSize) ** (numAgents + numPreys)
            self.Q = np.zeros((NUM_STATES, 5))

        self.epsilon = 1
        self.alpha = 0.1
        self.gamma = 0.9
        self.position = [random.randint(0, self.size-1), random.randint(0, self.size-1)]
        self.greedy_baseline = greedy_baseline

    def dec_epsilon(self, x):
        if self.epsilon * x >= 0.05:
          self.epsilon = self.epsilon * x

    def choose_action(self, state):
        index = state_to_index(state,is_local=self.isLocal)
        if not self.greedy_baseline:
            if np.random.rand() < self.epsilon:
                return np.random.randint(0, 5)
            else:
                return np.argmax(self.Q[index])
        else:
            dx, dy, _, _, _ = state
            if dx > 0:
                return 3  # LEFT
            elif dx < 0:
                return 1  # RIGHT
            elif dy > 0:
                return 0  # UP
            elif dy < 0:
                return 2  # DOWN
            else:
                return 4  # STAY if already on prey


    def update(self, state, action, reward, next_state):
        index = state_to_index(state,is_local=self.isLocal)
        next_index = state_to_index(next_state,is_local=self.isLocal)
        if self.greedy_baseline:
            return
        self.Q[index][action] += self.alpha * (
            reward + self.gamma * np.max(self.Q[next_index]) - self.Q[index][action]
        )
