from environment.gridworld import GridWorld

env = GridWorld(goal=(0, 4))

state = env.reset()

print("Initial State:", state)

env.render()

next_state, reward, done = env.step(3)   # Move Right

print("Next State:", next_state)
print("Reward:", reward)
print("Done:", done)

env.render()