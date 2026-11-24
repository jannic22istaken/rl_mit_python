import gymnasium as gym
import numpy as np
import time

env = gym.make(
    "FrozenLake-v1",
    render_mode="human",
    is_slippery=False
)

# Load trained knowledge
q_table = np.load("frozenlake_qtable.npy")

def run_agent(trained):
    state, info = env.reset()
    done = False

    while not done:
        if trained:
            action = np.argmax(q_table[state])
        else:
            action = env.action_space.sample()

        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        time.sleep(0.5)

    print("Reward:", reward)
    time.sleep(2)


print("UNTRAINED AGENT")
run_agent(trained=False)

print("TRAINED AGENT")
run_agent(trained=True)

env.close()
