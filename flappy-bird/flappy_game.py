import pygame
import random

WIDTH = 480
HEIGHT = 640
GROUND_HEIGHT = 80

GRAVITY = 1500
FLAP_STRENGTH = -450
PIPE_SPEED = 180

PIPE_WIDTH = 70
PIPE_GAP = 170
PIPE_SPAWN_INTERVAL = 1.5

SKY = (105, 190, 235)
GREEN = (70, 190, 80)
DARK_GREEN = (45, 150, 55)
YELLOW = (255, 220, 40)
WHITE = (255, 255, 255)
BLACK = (30, 30, 30)
GROUND = (220, 195, 140)


class Bird:
    def __init__(self):
        self.x = 100
        self.y = HEIGHT // 2
        self.velocity = 0
        self.width = 34
        self.height = 26

    @property
    def rect(self):
        return pygame.Rect(
            self.x - self.width // 2,
            self.y - self.height // 2,
            self.width,
            self.height
        )

    def flap(self):
        self.velocity = FLAP_STRENGTH

    def update(self, dt):
        self.velocity += GRAVITY * dt
        self.y += self.velocity * dt

    def draw(self, surface):
        pygame.draw.ellipse(surface, YELLOW, self.rect)

        pygame.draw.circle(
            surface, WHITE,
            (int(self.x + 8), int(self.y - 5)), 6
        )

        pygame.draw.circle(
            surface, BLACK,
            (int(self.x + 10), int(self.y - 5)), 3
        )

        pygame.draw.polygon(
            surface,
            (255, 130, 30),
            [
                (int(self.x + 14), int(self.y)),
                (int(self.x + 27), int(self.y + 4)),
                (int(self.x + 14), int(self.y + 8))
            ]
        )


class Pipe:
    def __init__(self, x):
        self.x = x
        self.gap_y = random.randint(
            180,
            HEIGHT - GROUND_HEIGHT - 180
        )
        self.passed = False

    def get_rects(self):
        top_height = self.gap_y - PIPE_GAP // 2
        bottom_y = self.gap_y + PIPE_GAP // 2

        top = pygame.Rect(
            self.x, 0, PIPE_WIDTH, top_height
        )

        bottom = pygame.Rect(
            self.x,
            bottom_y,
            PIPE_WIDTH,
            HEIGHT - GROUND_HEIGHT - bottom_y
        )

        return top, bottom

    def update(self, dt):
        self.x -= PIPE_SPEED * dt

    def draw(self, surface):
        top, bottom = self.get_rects()

        pygame.draw.rect(surface, GREEN, top)
        pygame.draw.rect(surface, GREEN, bottom)

        pygame.draw.rect(
            surface,
            DARK_GREEN,
            (top.x - 5, top.bottom - 15, PIPE_WIDTH + 10, 15)
        )

        pygame.draw.rect(
            surface,
            DARK_GREEN,
            (bottom.x - 5, bottom.y, PIPE_WIDTH + 10, 15)
        )


class Game:
    def __init__(self):
        self.reset()

    def reset(self):
        self.bird = Bird()

        # Put the first pipe off-screen, just like the original game.
        self.pipes = [Pipe(WIDTH)]
        self.spawn_timer = 0

        self.score = 0
        self.game_over = False

    def update(self, dt, action=0):
        if self.game_over:
            return 0

        # Action 1 means flap. Action 0 means do nothing.
        if action == 1:
            self.bird.flap()

        self.bird.update(dt)

        # Spawn new pipes.
        self.spawn_timer += dt

        if self.spawn_timer >= PIPE_SPAWN_INTERVAL:
            self.spawn_timer -= PIPE_SPAWN_INTERVAL
            self.pipes.append(Pipe(WIDTH))

        # Move pipes.
        for pipe in self.pipes:
            pipe.update(dt)

        # Remove pipes that have left the screen.
        self.pipes = [
            pipe for pipe in self.pipes
            if pipe.x + PIPE_WIDTH > 0
        ]

        score_before = self.score
        bird_rect = self.bird.rect

        # Ceiling and ground collision.
        if self.bird.y - self.bird.height // 2 <= 0:
            self.game_over = True

        if self.bird.y + self.bird.height // 2 >= HEIGHT - GROUND_HEIGHT:
            self.game_over = True

        # Pipe collision and scoring.
        for pipe in self.pipes:
            top, bottom = pipe.get_rects()

            if bird_rect.colliderect(top) or bird_rect.colliderect(bottom):
                self.game_over = True

            if not pipe.passed and pipe.x + PIPE_WIDTH < self.bird.x:
                pipe.passed = True
                self.score += 1

        return self.score - score_before

    def get_observation(self):
        # Find the next pipe the bird has not passed.
        next_pipe = next(
            (
                pipe for pipe in self.pipes
                if not pipe.passed and pipe.x + PIPE_WIDTH >= self.bird.x
            ),
            None
        )

        if next_pipe is None:
            pipe_distance = 1.0
            gap_center = 0.5
        else:
            pipe_distance = (
                next_pipe.x - self.bird.x
            ) / WIDTH

            gap_center = next_pipe.gap_y / HEIGHT

        # Normalize values to make them suitable for a neural network.
        bird_y = self.bird.y / HEIGHT
        bird_velocity = self.bird.velocity / 600

        return [
            max(0.0, min(1.0, bird_y)),
            max(-1.0, min(1.0, bird_velocity)),
            max(0.0, min(1.5, pipe_distance)),
            max(0.0, min(1.0, gap_center))
        ]

    def draw(self, surface):
        surface.fill(SKY)

        for pipe in self.pipes:
            pipe.draw(surface)

        pygame.draw.rect(
            surface,
            GROUND,
            (0, HEIGHT - GROUND_HEIGHT, WIDTH, GROUND_HEIGHT)
        )

        pygame.draw.line(
            surface,
            DARK_GREEN,
            (0, HEIGHT - GROUND_HEIGHT),
            (WIDTH, HEIGHT - GROUND_HEIGHT),
            5
        )

        self.bird.draw(surface)

        if not pygame.font.get_init():
            pygame.font.init()

        font = pygame.font.Font(None, 40)
        big_font = pygame.font.Font(None, 64)

        score_text = font.render(str(self.score), True, WHITE)

        surface.blit(
            score_text,
            (WIDTH // 2 - score_text.get_width() // 2, 40)
        )

        if self.game_over:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 120))
            surface.blit(overlay, (0, 0))

            title = big_font.render("GAME OVER", True, WHITE)
            score = font.render(f"Score: {self.score}", True, WHITE)
            restart = font.render("Press R to restart", True, WHITE)

            surface.blit(
                title,
                (WIDTH // 2 - title.get_width() // 2, 230)
            )
            surface.blit(
                score,
                (WIDTH // 2 - score.get_width() // 2, 300)
            )
            surface.blit(
                restart,
                (WIDTH // 2 - restart.get_width() // 2, 370)
            )
