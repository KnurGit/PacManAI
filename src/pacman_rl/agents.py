"""Agenci: losowy i heurystyczny (bazowe) oraz Q-learning (uczacy sie)."""
import numpy as np

from . import features
from .env import N_ACTIONS


class RandomAgent:
    """Baseline 1: wybiera akcje z rozkladu jednostajnego, ignorujac stan."""
    name = "losowy"

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, state, greedy=True):
        return int(self.rng.integers(N_ACTIONS))


class HeuristicAgent:
    """Baseline 2: reguly reczne oparte na tych samych cechach, co agent RL.

    Kolejnosc regul:
      1. goni przestraszonego ducha, jesli ruch jest bezpieczny,
      2. idzie do najblizszej kropki, jesli ruch jest bezpieczny,
      3. wybiera losowy bezpieczny ruch (bez sciany i zagrozenia),
      4. wybiera losowy ruch bez sciany.
    """
    name = "heurystyczny"

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, state, greedy=True):
        dot_dir, danger, walls, scared_dir = features.decode(state)
        blocked = lambda a: (walls >> a) & 1
        unsafe = lambda a: (danger >> a) & 1
        if scared_dir != 4 and not unsafe(scared_dir):
            return scared_dir
        if not unsafe(dot_dir):
            return dot_dir
        safe = [a for a in range(N_ACTIONS) if not blocked(a) and not unsafe(a)]
        if safe:
            return int(self.rng.choice(safe))
        free = [a for a in range(N_ACTIONS) if not blocked(a)]
        return int(self.rng.choice(free))


class QLearningAgent:
    """Tabelaryczny Q-learning z polityka epsilon-zachlanna.

    Regula aktualizacji (off-policy, Watkins 1989):
        Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]
    Dla stanu terminalnego (smierc/wygrana) wartosc s' wynosi 0.
    Przy obcieciu epizodu limitem krokow (truncated) bootstrap jest zachowany.
    """
    name = "Q-learning"

    def __init__(self, n_states=features.N_STATES, alpha=0.01, gamma=0.95,
                 eps_start=1.0, eps_min=0.01, eps_decay=0.998, seed=None):
        self.Q = np.zeros((n_states, N_ACTIONS))
        self.visits = np.zeros(n_states, dtype=np.int64)
        self.alpha, self.gamma = alpha, gamma
        self.eps_start, self.eps_min, self.eps_decay = eps_start, eps_min, eps_decay
        self.epsilon = eps_start
        self.rng = np.random.default_rng(seed)

    def act(self, state, greedy=False):
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        q = self.Q[state]
        best = np.flatnonzero(q == q.max())          # losowe rozstrzyganie remisow
        return int(self.rng.choice(best))

    def update(self, s, a, r, s_next, terminated):
        target = r if terminated else r + self.gamma * self.Q[s_next].max()
        td_error = target - self.Q[s, a]
        self.Q[s, a] += self.alpha * td_error
        self.visits[s] += 1
        return td_error

    def end_episode(self):
        """Wykladniczy spadek epsilon po kazdym epizodzie."""
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)
