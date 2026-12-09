# SYDE 572 Assignment 5, Problem 2
# Counts how the episodes end (goal, lava or the 200 step limit) for the
# settings I tried in q_learning_viz_example.py -m agent.
# Same grid, agents, 60 episodes and 200 steps as the demo, but 20 instances.

import random
import numpy as np
from simple_rl.agents import QLearningAgent, RandomAgent
from simple_rl.tasks import GridWorldMDP

random.seed(0)
np.random.seed(0)

# default grid of q_learning_viz_example.py
walls = [(2, 1), (3, 1), (4, 1), (10, 1), (6, 2), (7, 2), (8, 2), (9, 2),
         (10, 2), (1, 3), (2, 3), (4, 3), (1, 4), (2, 4), (4, 4), (5, 4),
         (6, 4), (10, 4), (1, 5), (4, 5), (5, 5), (6, 5), (7, 5), (9, 5),
         (10, 5), (1, 6), (4, 6), (5, 6), (6, 6), (7, 6), (8, 6), (9, 6),
         (10, 6), (1, 7), (7, 7), (8, 7), (9, 7), (10, 7), (4, 8), (5, 8),
         (7, 8), (1, 9), (2, 9), (3, 9), (4, 9), (5, 9), (7, 9), (9, 9),
         (10, 9), (1, 10), (2, 10), (3, 10), (9, 10), (10, 10)]
lava = [(9, 1), (8, 5), (2, 5), (8, 3), (1, 8)]
goal = [(10, 8)]

instances = 20
episodes = 60
steps = 200


def q_agent(eps=0.1, alpha=0.2, explore='uniform'):
    return lambda actions: QLearningAgent(actions, epsilon=eps, alpha=alpha,
                                          gamma=0.95, explore=explore)


def run(name, make_agent):
    ends = np.zeros((instances, episodes))   # 0 step limit, 1 goal, 2 lava
    rew = np.zeros((instances, episodes))
    length = np.zeros((instances, episodes))
    for i in range(instances):
        mdp = GridWorldMDP(width=10, height=10, init_loc=(1, 1), goal_locs=goal,
                           lava_locs=lava, gamma=0.95, walls=walls,
                           slip_prob=0.05, lava_cost=1.0, step_cost=0.1)
        agent = make_agent(mdp.get_actions())
        for e in range(episodes):
            # same loop as run_single_agent_on_mdp in simple_rl
            state = mdp.get_init_state()
            reward = 0
            for t in range(steps):
                action = agent.act(state, reward)
                if state.is_terminal():
                    break
                reward, state = mdp.execute_agent_action(action)
                rew[i, e] += reward
                length[i, e] += 1
            if state.is_terminal():
                if (state.x, state.y) in goal:
                    ends[i, e] = 1
                else:
                    ends[i, e] = 2
            mdp.reset()
            agent.end_of_episode()

    first = ends[:, :20]
    last = ends[:, 40:]
    print(name)
    print('  cumulative reward after 60 episodes:', round(rew.sum(axis=1).mean(), 1))
    print('  episodes 1-20   goal', round((first == 1).mean(), 2),
          ' lava', round((first == 2).mean(), 2),
          ' limit', round((first == 0).mean(), 2),
          ' steps', round(length[:, :20].mean(), 1))
    print('  episodes 41-60  goal', round((last == 1).mean(), 2),
          ' lava', round((last == 2).mean(), 2),
          ' limit', round((last == 0).mean(), 2),
          ' steps', round(length[:, 40:].mean(), 1))


run('Random agent', lambda actions: RandomAgent(actions=actions))
run('Q-learning default (epsilon 0.1, alpha 0.2, uniform)', q_agent())

# ----- epsilon
for eps in [0.01, 0.5, 0.99, 1, 0]:
    run('Q-learning epsilon ' + str(eps), q_agent(eps=eps))

# --- alpha
for alpha in [0.01, 0.5, 0.99]:
    run('Q-learning alpha ' + str(alpha), q_agent(alpha=alpha))

# -------- softmax
run('Q-learning softmax', q_agent(explore='softmax'))
