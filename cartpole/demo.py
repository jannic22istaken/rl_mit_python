import gymnasium as gym
import time

from stable_baselines3 import DQN

# Create graphical environment
env = gym.make(
    "CartPole-v1",
    render_mode="human"
)

# Load trained model
model = DQN.load("cartpole_dqn")


def run_agent(trained, episodes=3):
    rewards = []

    for episode in range(episodes):
        obs, info = env.reset()
        total_reward = 0
        done = False

        while not done:
            if trained:
                # Use neural network to predict action
                action, _ = model.predict(
                    obs,
                    deterministic=True
                )
            else:
                # Random action
                action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            done = terminated or truncated

            time.sleep(0.01)

        rewards.append(total_reward)

        print(f"Episode {episode + 1}: {total_reward} steps")
        time.sleep(1)

    print(f"Average reward: {sum(rewards) / len(rewards):.2f}")


print("UNTRAINED AGENT")
run_agent(trained=False)

time.sleep(2)

print("TRAINED AGENT")
run_agent(trained=True)

env.close()
