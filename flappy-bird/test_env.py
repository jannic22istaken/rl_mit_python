import gymnasium as gym
from flappy_env import FlappyBirdEnv

env = FlappyBirdEnv(render_mode="human")

observation, info = env.reset()

print("Initial observation:", observation)

for episode in range(3):
    observation, info = env.reset()

    terminated = False
    truncated = False

    while not terminated and not truncated:
        # Choose a random action.
        action = env.action_space.sample()

        observation, reward, terminated, truncated, info = env.step(action)

    print(
        f"Episode {episode + 1}: "
        f"Score = {info['score']}"
    )

env.close()
