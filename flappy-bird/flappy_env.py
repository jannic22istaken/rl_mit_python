import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import random

from flappy_game import Game, WIDTH, HEIGHT


class FlappyBirdEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, render_mode=None):
        super().__init__()

        self.render_mode = render_mode

        # Two possible actions:
        # 0 = do nothing
        # 1 = flap
        self.action_space = spaces.Discrete(2)

        # [bird_y, bird_velocity, pipe_distance, gap_center]
        self.observation_space = spaces.Box(
            low=np.array([0.0, -1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.5, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        self.game = Game()

        self.dt = 1 / 60

        self.screen = None
        self.clock = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            random.seed(seed)

        self.game.reset()

        observation = np.array(
            self.game.get_observation(),
            dtype=np.float32
        )

        info = {
            "score": self.game.score
        }

        return observation, info

    def step(self, action):
        # Advance the simulation by exactly one frame.
        pipes_passed = self.game.update(self.dt, int(action))

        # Reward for surviving this frame.
        reward = 0.01

        # Additional reward for passing a pipe.
        reward += pipes_passed * 1.0

        terminated = self.game.game_over
        truncated = False

        # Penalty for dying.
        if terminated:
            reward -= 1.0

        observation = np.array(
            self.game.get_observation(),
            dtype=np.float32
        )

        info = {
            "score": self.game.score
        }

        if self.render_mode == "human":
            self.render()

        return observation, reward, terminated, truncated, info

    def render(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption("Flappy Bird - RL Agent")
            self.clock = pygame.time.Clock()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        self.game.draw(self.screen)
        pygame.display.flip()

        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.screen is not None:
            pygame.display.quit()
            self.screen = None
            self.clock = None
