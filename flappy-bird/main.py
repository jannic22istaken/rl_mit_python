import pygame
import sys

from flappy_game import Game, WIDTH, HEIGHT

pygame.init()

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Flappy Bird")

clock = pygame.time.Clock()
game = Game()

running = True

while running:
    dt = min(clock.tick(60) / 1000, 0.05)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False

            if event.key == pygame.K_SPACE and not game.game_over:
                game.bird.flap()

            if event.key == pygame.K_r and game.game_over:
                game.reset()

    game.update(dt)
    game.draw(screen)

    pygame.display.flip()

pygame.quit()
sys.exit()
