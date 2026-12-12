"""Ekstrakcja cech stanu dla agenta tabelarycznego (Q-learning).

Pelny stan gry (pozycje Pac-Mana, duchow i wszystkich kropek) ma zbyt wiele
wariantow, aby przechowac go w Q-tablicy. Agent obserwuje wiec zwarty wektor
cech lokalnych:

    dot_dir    (4 wartosci)  - kierunek pierwszego kroku najkrotszej drogi do najblizszej kropki
    danger     (16 wartosci) - 4 bity: czy ruch w danym kierunku zbliza do aktywnego ducha
    walls      (16 wartosci) - 4 bity: czy w danym kierunku jest sciana
    scared_dir (5 wartosci)  - kierunek do najblizszego przestraszonego ducha lub 4 = brak
    trap       (16 wartosci) - 4 bity: czy ruch w danym kierunku prowadzi w pulapke
                               (wlaczona domyslnie; parametr escape=False srodowiska
                               ja wylacza, wtedy trap = 0 - obserwacja podstawowa)

Liczba stanow: 4 * 16 * 16 * 5 = 5120 (bez cechy trap) lub 5120 * 16 = 81920 (z cecha trap).
Indeksy obserwacji bez cechy trap sa identyczne w obu wariantach.
"""
from collections import deque

import numpy as np

N_DOT_DIR, N_DANGER, N_WALLS, N_SCARED, N_TRAP = 4, 16, 16, 5, 16
N_BASE = N_DOT_DIR * N_DANGER * N_WALLS * N_SCARED
N_STATES = N_BASE * N_TRAP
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

    # 5. Pulapki (opcjonalnie): czy po ruchu w kierunku a istnieje droga ucieczki
    trap = trap_bits(env) if env.escape else 0

    return dot_dir, danger, walls, scared_dir, trap


def trap_bits(env):
    """Bit a = 1, jesli z pola w kierunku a Pac-Man moze dotrzec (przed duchami)
    do mniej niz env.escape_min pol. Pole jest "bezpieczne", jesli Pac-Man dociera
    do niego wczesniej niz najblizszy aktywny duch; przeszukiwanie BFS przechodzi
    wylacznie przez pola bezpieczne i konczy sie po znalezieniu escape_min pol."""
    active = [g for g, s in zip(env.ghosts, env.scared) if not s]
    if not active:
        return 0
    ghost_d = env.dist[active].min(axis=0)       # czas dotarcia najblizszego ducha do kazdego pola
    trap = 0
    for a, n in enumerate(env.neighbor[env.pac]):
        if n < 0:
            continue
        if not 1 < ghost_d[n]:                     # pole docelowe zajete przez ducha
            trap |= 1 << a
            continue
        seen, queue = {n: 1}, deque([n])
        while queue and len(seen) < env.escape_min:
            c = queue.popleft()
            for nb in env.neighbor[c]:
                t = seen[c] + 1
                if nb >= 0 and nb not in seen and nb != env.pac and t < ghost_d[nb]:
                    seen[nb] = t
                    queue.append(nb)
        if len(seen) < env.escape_min:
            trap |= 1 << a
    return trap


def encode(f):
    dot_dir, danger, walls, scared_dir, trap = f
    base = ((dot_dir * N_DANGER + danger) * N_WALLS + walls) * N_SCARED + scared_dir
    return trap * N_BASE + base


def decode(s):
    trap, s = divmod(s, N_BASE)
    s, scared_dir = divmod(s, N_SCARED)
    s, walls = divmod(s, N_WALLS)
    dot_dir, danger = divmod(s, N_DANGER)
    return dot_dir, danger, walls, scared_dir, trap
