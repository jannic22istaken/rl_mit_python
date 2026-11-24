import gymnasium as gym
import numpy as np

from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy

# Create environment (no graphical rendering during training)
env = gym.make("CartPole-v1")

# Create DQN model
model = DQN(
    "MlpPolicy",
    env,
    learning_rate=0.001,
    buffer_size=50_000,
    learning_starts=1_000,
    batch_size=64,
    gamma=0.99,
    exploration_fraction=0.2,
    exploration_final_eps=0.05,
    verbose=1
)

# Train the agent
print("Starting training...")

model.learn(
    total_timesteps=500_000,
    log_interval=10
)

# Evaluate the trained agent
mean_reward, std_reward = evaluate_policy(
    model,
    env,
    n_eval_episodes=10
)

print(f"Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")

# Save the model
model.save("cartpole_dqn")

print("Model saved!")

env.close()
