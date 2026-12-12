"""Srodowisko gry Pac-Man na siatce 2D (bez grafiki, szybkie do uczenia).

Interfejs wzorowany na bibliotece Gymnasium:
    state = env.reset(seed)
    state, reward, terminated, truncated, info = env.step(action)
"""
from collections import deque

import numpy as np

from .maps import MAPS, MAX_STEPS
from . import features

# Akcje agenta: przesuniecie (dx, dy) na siatce
ACTIONS = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}
ACTION_NAMES = ["gora", "dol", "lewo", "prawo"]
N_ACTIONS = 4

# Domyslna funkcja nagrody (wartosci uzasadnione w raporcie, rozdz. 3.4)
DEFAULT_REWARDS = {
    "step": -1.0,     # kara za kazdy krok - zacheca do szybkiego zbierania kropek
    "wall": 0.0,      # dodatkowa kara za wejscie w sciane (domyslnie brak)
    "dot": 10.0,      # zjedzenie kropki
    "pellet": 50.0,   # zjedzenie duzej kropki (power pellet)
    "ghost": 200.0,   # zjedzenie przestraszonego ducha
    "death": -500.0,  # zlapanie przez ducha
    "win": 500.0,     # zebranie wszystkich kropek
}


class PacmanEnv:
    def __init__(self, map_name="small", rewards=None, max_steps=None,
                 chase_prob=0.7, frightened_steps=20, danger_radius=4,
                 escape=False, escape_min=6):
        self.map_name = map_name
        self.rewards = dict(DEFAULT_REWARDS)
        if rewards:
            self.rewards.update(rewards)
        self.max_steps = max_steps or MAX_STEPS[map_name]
        self.chase_prob = chase_prob            # prawdop. ruchu duch w strone Pac-Mana
        self.frightened_steps = frightened_steps  # czas dzialania power pelletu
        self.danger_radius = danger_radius      # promien wykrywania zagrozenia (cecha stanu)
        self.escape = escape                    # czy obserwacja zawiera bity pulapek
        self.escape_min = escape_min            # min. liczba pol ucieczki (cecha trap)
        self._parse_map(MAPS[map_name])
        self._compute_distances()
        self.rng = np.random.default_rng()

    # ------------------------------------------------------------------
    # Przygotowanie mapy
    # ------------------------------------------------------------------
    def _parse_map(self, rows):
        self.height, self.width = len(rows), len(rows[0])
        self.cells = []            # lista wspolrzednych (x, y) wolnych pol
        self.index = {}            # (x, y) -> indeks pola
        dots, pellets, ghosts = [], [], []
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                if ch == "#":
                    continue
                self.index[(x, y)] = len(self.cells)
                self.cells.append((x, y))
                if ch == ".":
                    dots.append((x, y))
                elif ch == "o":
                    pellets.append((x, y))
                elif ch == "P":
                    self.pac_start = self.index[(x, y)]
                elif ch == "G":
                    ghosts.append(self.index[(x, y)])
        self.n_cells = len(self.cells)
        self.dot_cells = [self.index[c] for c in dots]
        self.pellet_cells = [self.index[c] for c in pellets]
        self.ghost_starts = ghosts
        self.n_food = len(dots) + len(pellets)
        # neighbor[i, a] = indeks pola po wykonaniu akcji a z pola i (-1 = sciana)
        self.neighbor = -np.ones((self.n_cells, N_ACTIONS), dtype=int)
        for i, (x, y) in enumerate(self.cells):
            for a, (dx, dy) in ACTIONS.items():
                self.neighbor[i, a] = self.index.get((x + dx, y + dy), -1)

    def _compute_distances(self):
        """Odleglosci najkrotszych sciezek (BFS) miedzy wszystkimi parami pol."""
        n = self.n_cells
        self.dist = np.full((n, n), 10 ** 6, dtype=int)
        for src in range(n):
            self.dist[src, src] = 0
            queue = deque([src])
            while queue:
                c = queue.popleft()
                for nb in self.neighbor[c]:
                    if nb >= 0 and self.dist[src, nb] > self.dist[src, c] + 1:
                        self.dist[src, nb] = self.dist[src, c] + 1
                        queue.append(nb)
        if (self.dist >= 10 ** 6).any():
            raise ValueError(f"Mapa {self.map_name} zawiera nieosiagalne pola")

    # ------------------------------------------------------------------
    # Interfejs RL
    # ------------------------------------------------------------------
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.pac = self.pac_start
        self.ghosts = list(self.ghost_starts)
        self.ghost_prev = list(self.ghost_starts)
        self.scared = [False] * len(self.ghosts)
        self.fright_timer = 0
        self.food = np.zeros(self.n_cells, dtype=bool)
        self.food[self.dot_cells] = True
        self.food[self.pellet_cells] = True
        self.is_pellet = np.zeros(self.n_cells, dtype=bool)
        self.is_pellet[self.pellet_cells] = True
        self.t = 0
        self.score = 0.0
        return self.observe()

    def observe(self):
        """Obserwacja agenta: zakodowany wektor cech (indeks w Q-tablicy)."""
        return features.encode(features.extract(self))

    def step(self, action):
        R = self.rewards
        reward = R["step"]
        info = {"death": False, "win": False, "ate_ghost": 0}
        self.t += 1

        # 1. Ruch Pac-Mana (wejscie w sciane = pozostanie w miejscu)
        nxt = self.neighbor[self.pac, action]
        if nxt < 0:
            reward += R["wall"]
        else:
            self.pac = nxt

        # 2. Zjedzenie kropki / power pelletu
        if self.food[self.pac]:
            self.food[self.pac] = False
            if self.is_pellet[self.pac]:
                reward += R["pellet"]
                self.fright_timer = self.frightened_steps
                self.scared = [True] * len(self.ghosts)
            else:
                reward += R["dot"]

        # 3. Kolizja po ruchu Pac-Mana
        reward += self._collisions(info)
        terminated = info["death"]

        # 4. Wygrana - zebrano wszystkie kropki
        if not terminated and not self.food.any():
            reward += R["win"]
            info["win"] = True
            terminated = True

        # 5. Ruch duchow i ponowne sprawdzenie kolizji
        if not terminated:
            self._move_ghosts()
            reward += self._collisions(info)
            terminated = info["death"]

        # 6. Odliczanie czasu dzialania power pelletu
        if self.fright_timer > 0:
            self.fright_timer -= 1
            if self.fright_timer == 0:
                self.scared = [False] * len(self.ghosts)

        truncated = (not terminated) and self.t >= self.max_steps
        self.score += reward
        info["food_left"] = int(self.food.sum())
        return self.observe(), reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Logika duchow
    # ------------------------------------------------------------------
    def _collisions(self, info):
        reward = 0.0
        for g, pos in enumerate(self.ghosts):
            if pos != self.pac:
                continue
            if self.scared[g]:
                reward += self.rewards["ghost"]
                info["ate_ghost"] += 1
                self.ghosts[g] = self.ghost_starts[g]   # duch wraca na start
                self.ghost_prev[g] = self.ghost_starts[g]
                self.scared[g] = False
            elif not info["death"]:
                reward += self.rewards["death"]
                info["death"] = True
        return reward

    def _move_ghosts(self):
        for g, pos in enumerate(self.ghosts):
            # przestraszone duchy poruszaja sie co drugi krok (sa wolniejsze)
            if self.scared[g] and self.t % 2 == 0:
                continue
            options = [n for n in self.neighbor[pos] if n >= 0]
            # duch nie zawraca, chyba ze jest w slepym zaulku
            if len(options) > 1 and self.ghost_prev[g] in options:
                options.remove(self.ghost_prev[g])
            if self.rng.random() < self.chase_prob:
                d = [self.dist[n, self.pac] for n in options]
                best = max(d) if self.scared[g] else min(d)
                options = [n for n, dn in zip(options, d) if dn == best]
            self.ghost_prev[g] = pos
            self.ghosts[g] = options[self.rng.integers(len(options))]

    # ------------------------------------------------------------------
    # Wizualizacja tekstowa
    # ------------------------------------------------------------------
    def render_ascii(self):
        grid = [["#"] * self.width for _ in range(self.height)]
        for i, (x, y) in enumerate(self.cells):
            grid[y][x] = ("o" if self.is_pellet[i] else ".") if self.food[i] else " "
        for g, pos in enumerate(self.ghosts):
            x, y = self.cells[pos]
            grid[y][x] = "g" if self.scared[g] else "G"
        x, y = self.cells[self.pac]
        grid[y][x] = "P"
        return "\n".join("".join(r) for r in grid)
