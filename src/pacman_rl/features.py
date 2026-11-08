"""Ekstrakcja cech stanu dla agenta tabelarycznego (Q-learning).

Pelny stan gry (pozycje Pac-Mana, duchow i wszystkich kropek) ma zbyt wiele
wariantow, aby przechowac go w Q-tablicy. Agent obserwuje wiec zwarty wektor
cech lokalnych:

    dot_dir    (4 wartosci)  - kierunek pierwszego kroku najkrotszej drogi do najblizszej kropki
    danger     (16 wartosci) - 4 bity: czy ruch w danym kierunku zbliza do aktywnego ducha
    walls      (16 wartosci) - 4 bity: czy w danym kierunku jest sciana
    scared_dir (5 wartosci)  - kierunek do najblizszego przestraszonego ducha lub 4 = brak

Liczba stanow: 4 * 16 * 16 * 5 = 5120.
"""
import numpy as np

N_DOT_DIR, N_DANGER, N_WALLS, N_SCARED = 4, 16, 16, 5
N_STATES = N_DOT_DIR * N_DANGER * N_WALLS * N_SCARED
SCARED_RADIUS = 8   # przestraszony duch dalej niz 8 pol jest ignorowany


def _best_direction(env, targets):
    """Kierunek pierwszego kroku najkrotszej drogi od Pac-Mana do zbioru pol."""
    best_a, best_d = 0, None
    for a, n in enumerate(env.neighbor[env.pac]):
        if n < 0:
            continue
        d = env.dist[n, targets].min()
        if best_d is None or d < best_d:
            best_a, best_d = a, d
    return best_a, best_d


def extract(env):
    pac = env.pac
    nbs = env.neighbor[pac]

    # 1. Kierunek do najblizszej kropki
    food = np.flatnonzero(env.food)
    dot_dir = _best_direction(env, food)[0] if len(food) else 0

    # 2. Zagrozenie: ruch w kierunku a jest niebezpieczny, jesli prowadzi na pole
    #    sasiadujace z aktywnym duchem albo zbliza do ducha oddalonego o <= danger_radius
    active = [g for g, s in zip(env.ghosts, env.scared) if not s]
    danger = 0
    for a, n in enumerate(nbs):
        if n < 0:
            continue
        for g in active:
            d_now, d_next = env.dist[pac, g], env.dist[n, g]
            if d_next <= 1 or (d_now <= env.danger_radius and d_next < d_now):
                danger |= 1 << a
                break

    # 3. Sciany wokol Pac-Mana
    walls = sum(1 << a for a, n in enumerate(nbs) if n < 0)

    # 4. Kierunek do najblizszego przestraszonego ducha (jesli jest blisko)
    scared = [g for g, s in zip(env.ghosts, env.scared) if s]
    scared_dir = 4
    if scared:
        a, d = _best_direction(env, scared)
        if d is not None and d < SCARED_RADIUS:
            scared_dir = a

    return dot_dir, danger, walls, scared_dir


def encode(f):
    dot_dir, danger, walls, scared_dir = f
    return ((dot_dir * N_DANGER + danger) * N_WALLS + walls) * N_SCARED + scared_dir


def decode(s):
    s, scared_dir = divmod(s, N_SCARED)
    s, walls = divmod(s, N_WALLS)
    dot_dir, danger = divmod(s, N_DANGER)
    return dot_dir, danger, walls, scared_dir
