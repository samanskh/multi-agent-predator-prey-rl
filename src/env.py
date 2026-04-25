import numpy as np
import random
import copy
from collections import defaultdict
from enum import Enum

class RewardScenario(Enum):
    COOPERATIVE = "Cooperative"
    SELFISH = "Selfish"

class WallType(Enum):
    TORUS = "Torus"
    HARD = "Hard"
class GridWorld:
    def __init__(self, size, max_steps, agents, is_local, is_random_prey, num_preys, step_reward,selfishOrCoop):
        self.size = size
        self.max_steps = max_steps
        self.num_agents = len(agents)
        self.agents = agents
        self.num_preys = num_preys
        self.reset()
        self.is_local = is_local
        self.rewardSenario = selfishOrCoop #Selfish
        self.WINNING_REWARD = 100
        self.walls = WallType.HARD #Hard
        self.is_random_prey = is_random_prey
        self.step_reward = step_reward



    def reset(self):
        self.preys = [
        np.array([random.randint(0, self.size-1),
                random.randint(0, self.size-1)])
                for _ in range(self.num_preys)]
        
        self.steps = 0
        self.done = False
        return None

    def get_local_state(self, agent_idx):
        agent1 = self.agents[agent_idx]
        closest_prey = None
        closest_distance = float('inf')
        for prey in self.preys:
            if self.walls == WallType.TORUS:
                dx = abs(prey[0] - agent1.position[0])
                dy = abs(prey[1] - agent1.position[1])
                dx = min(dx, self.size - dx)
                dy = min(dy, self.size - dy)
                distance = dx + dy
            else:
                distance = abs(prey[0] - agent1.position[0]) + abs(prey[1] - agent1.position[1])
                
            if distance < closest_distance:
                closest_distance = distance
                closest_prey = prey

        if not self.preys:
            dx = 0
            dy = 0
        else:
            if self.walls == WallType.TORUS:
                dx = (agent1.position[0] - closest_prey[0]) % self.size
                if dx > self.size // 2:
                    dx -= self.size
                dy = (agent1.position[1] - closest_prey[1]) % self.size
                if dy > self.size // 2:
                    dy -= self.size
            else:
                dx = agent1.position[0] - closest_prey[0]
                dy = agent1.position[1] - closest_prey[1]

        if(dx == 0):
            x_direction = 0
        else:
            x_direction = dx // abs(dx)
        if(dy == 0):
            y_direction = 0
        else:
            y_direction = dy // abs(dy) 

        if(abs(dx) < 2):
            dx = 0
        elif(abs(dx) < 4):
            dx = 1 * x_direction
        else:
            dx = 2 * x_direction

        if(abs(dy) < 2):
            dy = 0
        elif(abs(dy) < 4):
            dy = 1 * y_direction
        else:
            dy = 2 * y_direction
        
        same_row = 0
        same_col = 0

        # direction histogram: [up, right, down, left]
        agent_dirs = [0, 0, 0, 0]

        for i, other in enumerate(self.agents):
            if i == agent_idx:
                continue

            dx_a = other.position[0] - agent1.position[0]
            dy_a = other.position[1] - agent1.position[1]

            # Same row / column (ANY agent)
            if dx_a == 0:
                same_row = 1
            if dy_a == 0:
                same_col = 1

            # Approximate direction
            if abs(dx_a) > abs(dy_a):
                if dx_a > 0:
                    agent_dirs[1] += 1  # right
                else:
                    agent_dirs[3] += 1  # left
            else:
                if dy_a > 0:
                    agent_dirs[2] += 1  # down
                else:
                    agent_dirs[0] += 1  # up
        
        direction = np.argmax(agent_dirs)

        return(dx, dy, same_row, same_col, direction)
    def get_state(self, agent_idx): 
        if (self.is_local):
            return self.get_local_state(agent_idx)
        else:
            state = []
            for agent in self.agents:
                state.extend(agent.position)
            for prey in self.preys:##
                state.extend(prey)
            return tuple(state)



    def move(self, pos, action):
        x, y = pos
        nx, ny = x, y   # proposed next position

        if action == 0:      # UP
            ny -= 1
        elif action == 1:    # RIGHT
            nx += 1
        elif action == 2:    # DOWN
            ny += 1
        elif action == 3:    # LEFT
            nx -= 1
        elif action == 4:    # STAY
            pass

        if self.walls == WallType.TORUS:
            nx %= self.size
            ny %= self.size
        else:  # Hard walls
            if not (0 <= nx < self.size and 0 <= ny < self.size):
                nx, ny = x, y  # cancel move

        return [nx, ny]
    
    def prey_move(self, prey):
        if (self.is_random_prey):
            return random.randint(0, 4)
        others = [a for i, a in enumerate(self.agents)]
        nearest_agent = None
        if self.walls == WallType.HARD:
            nearest_agent = min(
            others,
            key=lambda a: abs(a.position[0] - prey[0]) +
                        abs(a.position[1] - prey[1])
            ) 
        else: # torus
            nearest_agent = min(
                others,
                key=lambda a: (
                    min(abs(a.position[0] - prey[0]), self.size - abs(a.position[0] - prey[0])) +
                    min(abs(a.position[1] - prey[1]), self.size - abs(a.position[1] - prey[1]))
                )
            )

        
        # print("nearest: ",nearest_agent.position)
        dx = prey[0] - nearest_agent.position[0]
        dy = prey[1] - nearest_agent.position[1]
        if self.walls == WallType.TORUS:
            if abs(dx) > self.size // 2:
                dx -= np.sign(dx) * self.size
            if abs(dy) > self.size // 2:
                dy -= np.sign(dy) * self.size

        if (abs(dx) < abs(dy)):
            if dx > 0:
                return 1
            else:
                return 3
        else:
            if dy > 0:
                return 2
            else:
                return 0

    def step(self):
        if self.done:
            return  0, True
        # print("prey position: ", self.prey)
        self.steps += 1
        reward = self.step_reward  # negative reward per step
        if self.rewardSenario == RewardScenario.SELFISH:
            rewards = [self.step_reward for _ in range(len(self.agents))]

        states = []
        actions = []

        for i, agent in enumerate(self.agents):
            state = self.get_state(i)
            action = agent.choose_action(state)
            states.append(state)
            actions.append(action)

        for i in range(len(self.preys)):
            action = self.prey_move(self.preys[i])
            self.preys[i] = self.move(self.preys[i], action)

        for i in range(len(self.agents)):
            self.agents[i].position = self.move(
                self.agents[i].position,
                actions[i]
            )

        winners = set()
        captured_preys = []

        for i, agent in enumerate(self.agents):
            for prey in self.preys:
                if np.array_equal(agent.position, prey):
                    winners.add(i)
                    captured_preys.append(prey)
    
        self.preys = [
            prey for prey in self.preys
            if not any(np.array_equal(prey, cp) for cp in captured_preys)
        ]

        if len(self.preys) == 0:
            self.done = True


        if self.rewardSenario == RewardScenario.COOPERATIVE:
            reward += len(captured_preys) * self.WINNING_REWARD
            for j in range(len(self.agents)):
                next_state = self.get_state(j) 
                self.agents[j].update(states[j], actions[j], reward, next_state)
        elif self.rewardSenario == RewardScenario.SELFISH:
            for j in range(len(self.agents)):
                next_state = self.get_state(j) 
                if j in winners:
                    count = sum(
                        1 for prey in captured_preys
                        if np.array_equal(self.agents[j].position, prey)
                    )    
                    rewards[j] +=  count * self.WINNING_REWARD         
                self.agents[j].update(states[j], actions[j], rewards[j], next_state)                    
                # else:
                #     self.agents[j].update(states[j], actions[j], reward, next_state) 


        if self.steps >= self.max_steps:
            self.done = True

        if self.rewardSenario == RewardScenario.SELFISH:
            return rewards, self.done   # rewards = list per agent
        else:
            return reward, self.done