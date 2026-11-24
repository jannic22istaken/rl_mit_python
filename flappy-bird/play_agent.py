import time

from stable_baselines3 import DQN
from flappy_env import FlappyBirdEnv


# Load the trained model.
model = DQN.load("models/best_model")

# Create a visible environment.
env = FlappyBirdEnv(render_mode="human")

observation, info = env.reset()

episode = 1

try:
    while True:
        # Let the neural network choose an action.
        action, _ = model.predict(
            observation,
            deterministic=True
        )

        # Advance the game.
        observation, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            print(
                f"Episode {episode} | "
                f"Score: {info['score']}"
            )

            episode += 1
            observation, info = env.reset()

            time.sleep(1)

except KeyboardInterrupt:
    print("Stopped.")

finally:
    env.close()
