import numpy as np

from environment.gridworld import GridWorld
from rl.q_learning import QLearningAgent


def train(goal, episodes=5000):

    env = GridWorld(goal)

    agent = QLearningAgent(
        state_size=25,
        action_size=4
    )

    rewards = []

    for episode in range(episodes):

        state = env.reset()

        done = False

        total_reward = 0

        while not done:

            action = agent.choose_action(state)

            next_state, reward, done = env.step(action)

            agent.update_q_table(
                state,
                action,
                reward,
                next_state
            )

            state = next_state

            total_reward += reward

        agent.decay_epsilon()

        rewards.append(total_reward)

    return agent.q_table, rewards