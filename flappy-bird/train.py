from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env

from flappy_env import FlappyBirdEnv


# Create training environment.
env = make_vec_env(
    lambda: Monitor(FlappyBirdEnv()),
    n_envs=1
)

# Separate environment for evaluating the agent.
eval_env = Monitor(FlappyBirdEnv())


# Create DQN model.
model = DQN(
    policy="MlpPolicy",
    env=env,

    learning_rate=0.0001,

    buffer_size=100_000,
    learning_starts=5_000,

    batch_size=64,

    gamma=0.99,

    train_freq=4,
    gradient_steps=1,

    exploration_fraction=0.3,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,

    policy_kwargs={
        "net_arch": [128, 128]
    },

    verbose=1,
    tensorboard_log="./tensorboard/"
)


# Evaluate periodically and save the best model.
eval_callback = EvalCallback(
    eval_env,
    best_model_save_path="./models/",
    log_path="./logs/",
    eval_freq=10_000,
    n_eval_episodes=10,
    deterministic=True
)


# Start training.
model.learn(
    total_timesteps=1_000_000,
    callback=eval_callback,
    progress_bar=True
)


# Save final model.
model.save("flappy_dqn")

env.close()
eval_env.close()
