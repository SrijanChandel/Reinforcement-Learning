import numpy as np

from environment.gridworld import GridWorld


def generate_observations(goal, q_table, max_steps=3):

    env = GridWorld(goal)

    state = env.reset()

    observations = []

    done = False

    while not done and len(observations) < max_steps:

        action = np.argmax(q_table[state])

        observations.append((state, action))

        state, reward, done = env.step(action)

    return observations