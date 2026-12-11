"""Train DQN with different reward functions and log pipes passed over time.

Usage: python experiment.py <variant> <timesteps>
Variants:
  baseline  : +0.01 per frame, +1 per pipe, -1 on crash (original)
  survival  : +0.01 per frame, no pipe reward, -1 on crash
  no_crash  : +0.01 per frame, +1 per pipe, no crash penalty
  flap      : original + 0.05 per flap
"""
import os, sys, json
os.environ["SDL_VIDEODRIVER"] = "dummy"
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from flappy_env import FlappyBirdEnv

torch.set_num_threads(1)
MAX_FRAMES = 5000  # cap episode length (~83 s of play) so evaluation always ends


class RewardVariantEnv(FlappyBirdEnv):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.frames = 0
        self.flaps = 0

    def reset(self, seed=None, options=None):
        self.frames = 0
        self.flaps = 0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        pipes_passed = self.game.update(self.dt, int(action))
        self.frames += 1
        self.flaps += int(action)
        terminated = self.game.game_over
        truncated = self.frames >= MAX_FRAMES and not terminated

        v = self.variant
        reward = 0.01
        if v != "survival":
            reward += pipes_passed * 1.0
        if terminated and v != "no_crash":
            reward -= 1.0
        if v == "flap" and action == 1:
            reward += 0.05

        obs = np.array(self.game.get_observation(), dtype=np.float32)
        info = {"score": self.game.score, "frames": self.frames, "flaps": self.flaps}
        return obs, reward, terminated, truncated, info


def evaluate(model, variant, n=5, seed0=10_000):
    env = RewardVariantEnv(variant)
    scores, frames, flap_rates, deaths = [], [], [], {"ceiling": 0, "ground": 0, "pipe": 0, "survived": 0}
    for i in range(n):
        obs, _ = env.reset(seed=seed0 + i)
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        scores.append(info["score"]); frames.append(info["frames"])
        flap_rates.append(info["flaps"] / info["frames"])
        b = env.game.bird
        if trunc:
            deaths["survived"] += 1
        elif b.y - b.height // 2 <= 0:
            deaths["ceiling"] += 1
        elif b.y + b.height // 2 >= 640 - 80:
            deaths["ground"] += 1
        else:
            deaths["pipe"] += 1
    return dict(score=float(np.mean(scores)), score_max=int(np.max(scores)),
                frames=float(np.mean(frames)), flap_rate=float(np.mean(flap_rates)), deaths=deaths)


class EvalLog(BaseCallback):
    def __init__(self, variant, every, out):
        super().__init__()
        self.variant, self.every, self.out, self.rows = variant, every, out, []

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            row = {"timesteps": self.num_timesteps, **evaluate(self.model, self.variant)}
            self.rows.append(row)
            json.dump(self.rows, open(self.out, "w"))
            print(self.variant, row, flush=True)
        return True


if __name__ == "__main__":
    variant, total = sys.argv[1], int(sys.argv[2])
    os.makedirs("results", exist_ok=True)
    env = RewardVariantEnv(variant)
    model = DQN("MlpPolicy", env, learning_rate=1e-4, buffer_size=100_000, learning_starts=5_000,
                batch_size=64, gamma=0.99, train_freq=4, gradient_steps=1,
                exploration_fraction=0.3, exploration_initial_eps=1.0, exploration_final_eps=0.05,
                policy_kwargs={"net_arch": [128, 128]}, seed=42, verbose=0)
    model.learn(total_timesteps=total, callback=EvalLog(variant, 25_000, f"results/{variant}.json"))
    model.save(f"results/model_{variant}")
