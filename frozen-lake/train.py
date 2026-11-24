import gymnasium as gym
import numpy as np

env = gym.make("FrozenLake-v1", is_slippery=False)

q_table = np.zeros((env.observation_space.n, env.action_space.n))

episodes = 100_000
learning_rate = 0.8
discount_factor = 0.95
epsilon = 1.0
epsilon_decay = 0.9995
min_epsilon = 0.01

for episode in range(episodes):
    state, info = env.reset()
    done = False

    while not done:
        if np.random.random() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        old_value = q_table[state, action]
        next_max = np.max(q_table[next_state])

        q_table[state, action] = old_value + learning_rate * (
            reward + discount_factor * next_max - old_value
        )

        state = next_state

    epsilon = max(min_epsilon, epsilon * epsilon_decay)

np.save("frozenlake_qtable.npy", q_table)

print("Training finished!")
print(q_table)

env.close()
