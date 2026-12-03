"""Wizualizacja planszy: matplotlib (rysunki do raportu) i pygame (podglad gry)."""
import numpy as np

WALL, FLOOR, DOT, PAC = "#1f3f8e", "#0b0b0b", "#f0efec", "#eda100"
GHOST, SCARED, PATH = "#e34948", "#3987e5", "#1baf7a"


# Kierunek "pyska" Pac-Mana dla akcji (os y skierowana w dol): gora, dol, lewo, prawo
MOUTH_ANGLE = {0: 270, 1: 90, 2: 180, 3: 0}


def draw_board(ax, env, path=None, title=None, direction=3, title_color="black", agents=True):
    """Rysuje aktualny stan srodowiska oraz (opcjonalnie) trajektorie Pac-Mana.

    agents=False rysuje sama plansze, bez Pac-Mana i duchow.
    """
    import matplotlib.patches as patches
    ax.set_xlim(0, env.width)
    ax.set_ylim(env.height, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(patches.Rectangle((0, 0), env.width, env.height, color=WALL))
    for i, (x, y) in enumerate(env.cells):
        ax.add_patch(patches.Rectangle((x, y), 1, 1, color=FLOOR))
        if env.food[i]:
            r = 0.25 if env.is_pellet[i] else 0.1
            ax.add_patch(patches.Circle((x + .5, y + .5), r, color=DOT))
    if path is not None and len(path) > 1:
        xy = np.array([env.cells[c] for c in path]) + 0.5
        ax.plot(xy[:, 0], xy[:, 1], color=PATH, linewidth=1.6, alpha=0.85)
    if not agents:
        if title:
            ax.set_title(title, fontsize=9, color=title_color)
        return
    x, y = env.cells[env.pac]
    c = MOUTH_ANGLE[direction]
    ax.add_patch(patches.Wedge((x + .5, y + .5), .4, c + 30, c + 330, color=PAC))
    # duchy rysowane na wierzchu - przy zlapaniu widac ducha na polu Pac-Mana
    for g, pos in enumerate(env.ghosts):
        x, y = env.cells[pos]
        ax.add_patch(patches.FancyBboxPatch((x + .18, y + .18), .64, .64, boxstyle="round,pad=0.02",
                                            color=SCARED if env.scared[g] else GHOST))
        for ex in (.37, .63):   # oczy ducha
            ax.add_patch(patches.Circle((x + ex, y + .42), .09, color="white"))
    if title:
        ax.set_title(title, fontsize=9, color=title_color)


def play_pygame(env, agent, seed=0, fps=8, cell=40, episodes=3):
    """Podglad gry w oknie pygame (wymaga: pip install pygame)."""
    import math
    import pygame
    pygame.init()
    bar = 34
    screen = pygame.display.set_mode((max(env.width * cell, 380), env.height * cell + bar))
    pygame.display.set_caption(f"PacManAI - mapa {env.map_name} - agent {agent.name}")
    font = pygame.font.SysFont("consolas", 18, bold=True)
    big = pygame.font.SysFont("consolas", 34, bold=True)
    clock = pygame.time.Clock()
    hexc = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))

    def draw(total, direction, message=None):
        screen.fill(hexc(WALL))
        for i, (x, y) in enumerate(env.cells):
            rect = pygame.Rect(x * cell, y * cell, cell, cell)
            pygame.draw.rect(screen, hexc(FLOOR), rect)
            if env.food[i]:
                rad = cell // 4 if env.is_pellet[i] else cell // 10
                pygame.draw.circle(screen, hexc(DOT), rect.center, rad)
        # Pac-Man z animowanym pyskiem skierowanym zgodnie z ostatnim ruchem
        x, y = env.cells[env.pac]
        cx, cy, R = x * cell + cell // 2, y * cell + cell // 2, cell // 2 - 3
        pygame.draw.circle(screen, hexc(PAC), (cx, cy), R)
        if env.t % 2 == 0:
            c = math.radians(MOUTH_ANGLE[direction])
            pts = [(cx, cy)] + [(cx + (R + 2) * math.cos(c + d), cy + (R + 2) * math.sin(c + d))
                                for d in (-0.6, 0.6)]
            pygame.draw.polygon(screen, hexc(FLOOR), pts)
        # duchy z oczami (niebieskie = przestraszone)
        for g, pos in enumerate(env.ghosts):
            x, y = env.cells[pos]
            rect = pygame.Rect(x * cell + 5, y * cell + 5, cell - 10, cell - 10)
            pygame.draw.rect(screen, hexc(SCARED if env.scared[g] else GHOST), rect, border_radius=8)
            for ex in (0.36, 0.64):
                pygame.draw.circle(screen, (255, 255, 255), (x * cell + int(ex * cell), y * cell + int(0.42 * cell)), cell // 9)
        txt = f"krok {env.t}   wynik {total:.0f}   kropki {int(env.food.sum())}"
        screen.blit(font.render(txt, True, (240, 240, 240)), (8, env.height * cell + 8))
        if message:
            label = big.render(message, True, hexc(PAC))
            screen.blit(label, label.get_rect(center=(screen.get_width() // 2, env.height * cell // 2)))
        pygame.display.flip()

    for ep in range(episodes):
        s, done, info, total, direction = env.reset(seed=seed + ep), False, {}, 0.0, 3
        draw(total, direction, f"Epizod {ep + 1}")
        pygame.time.wait(1000)
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
            direction = agent.act(s, greedy=True)
            s, r, term, trunc, info = env.step(direction)
            total += r
            done = term or trunc
            draw(total, direction)
            clock.tick(fps)
        result = "WYGRANA!" if info.get("win") else ("ZLAPANY!" if info.get("death") else "LIMIT KROKOW")
        draw(total, direction, result)
        print(f"Epizod {ep + 1}: {result}, wynik {total:.0f}, krokow {env.t}")
        pygame.time.wait(1500)
    pygame.quit()
