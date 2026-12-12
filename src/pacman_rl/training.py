"""Petla uczenia i ewaluacji agentow."""
import time

import numpy as np

from .env import PacmanEnv
from .agents import QLearningAgent, SarsaAgent

AGENTS = {"q": QLearningAgent, "sarsa": SarsaAgent}

EVAL_SEED_OFFSET = 100_000   # ziarna epizodow testowych, rozne od treningowych


def run_episode(env, agent, seed, learn=False, greedy=True):
    """Rozgrywa jeden epizod. Zwraca slownik z metrykami epizodu."""
    s = env.reset(seed=seed)
    total, done, info, ghosts = 0.0, False, {}, 0
    a = agent.act(s, greedy=greedy)
    while not done:
        s_next, r, terminated, truncated, info = env.step(a)
        done = terminated or truncated
        on_policy = getattr(agent, "on_policy", False)
        # SARSA potrzebuje nastepnej akcji przed aktualizacja; Q-learning wybiera ja
        # po aktualizacji (dzieki temu Q-learning dziala dokladnie jak wczesniej)
        a_next = agent.act(s_next, greedy=greedy) if on_policy and not done else None
        if learn:
            agent.update(s, a, r, s_next, terminated, a_next)
        if not on_policy and not done:
            a_next = agent.act(s_next, greedy=greedy)
        total += r
        ghosts += info["ate_ghost"]
        s, a = s_next, a_next
    return {
        "return": total,
        "length": env.t,
        "win": bool(info.get("win", False)),
        "death": bool(info.get("death", False)),
        "food_eaten": 1.0 - info.get("food_left", 0) / env.n_food,
        "ghosts_eaten": ghosts,
    }


def evaluate(env, agent, n_episodes=100, seed_offset=EVAL_SEED_OFFSET):
    """Ocena polityki zachlannej (bez eksploracji i bez uczenia).

    Stan generatora losowego agenta jest zapamietywany i przywracany, aby
    ewaluacja w trakcie uczenia nie zmieniala dalszego przebiegu uczenia.
    """
    rng_state = agent.rng.bit_generator.state
    eps = [run_episode(env, agent, seed_offset + i, learn=False, greedy=True)
           for i in range(n_episodes)]
    agent.rng.bit_generator.state = rng_state
    return summarize(eps)


def summarize(eps):
    ret = np.array([e["return"] for e in eps])
    return {
        "mean_return": float(ret.mean()),
        "std_return": float(ret.std()),
        "win_rate": float(np.mean([e["win"] for e in eps])),
        "death_rate": float(np.mean([e["death"] for e in eps])),
        "mean_length": float(np.mean([e["length"] for e in eps])),
        "mean_food_eaten": float(np.mean([e["food_eaten"] for e in eps])),
        "mean_ghosts_eaten": float(np.mean([e["ghosts_eaten"] for e in eps])),
        "n_episodes": len(eps),
    }


def train(config):
    """Uczy agenta Q-learning wg slownika konfiguracji.

    Zwraca (agent, history), gdzie history zawiera metryki kazdego epizodu
    treningowego oraz wyniki okresowych ewaluacji polityki zachlannej.
    """
    c = config
    env = PacmanEnv(c["map"], rewards=c.get("rewards"), chase_prob=c["chase_prob"],
                    frightened_steps=c["frightened_steps"], danger_radius=c["danger_radius"],
                    escape=c.get("escape", False), escape_min=c.get("escape_min", 6))
    agent = AGENTS[c.get("agent", "q")](alpha=c["alpha"], gamma=c["gamma"], eps_start=c["eps_start"],
                           eps_min=c["eps_min"], eps_decay=c["eps_decay"], seed=c["seed"])
    seed_rng = np.random.default_rng(c["seed"])
    history = {k: [] for k in ["return", "length", "win", "death", "food_eaten", "epsilon"]}
    history["eval"] = []

    t0 = time.perf_counter()
    for ep in range(1, c["episodes"] + 1):
        res = run_episode(env, agent, int(seed_rng.integers(2**31)), learn=True, greedy=False)
        for k in ["return", "length", "win", "death", "food_eaten"]:
            history[k].append(res[k])
        history["epsilon"].append(agent.epsilon)
        agent.end_episode()
        if c["eval_every"] and (ep % c["eval_every"] == 0 or ep == 1):
            ev = evaluate(env, agent, c["eval_episodes"])
            ev["episode"] = ep
            history["eval"].append(ev)
    history["train_time_s"] = time.perf_counter() - t0
    history["visited_states"] = int((agent.visits > 0).sum())
    return agent, history


DEFAULT_CONFIG = {
    "map": "small",
    "episodes": 3000,
    "seed": 0,
    "alpha": 0.01,
    "gamma": 0.95,
    "eps_start": 1.0,
    "eps_min": 0.01,
    "eps_decay": 0.998,
    "chase_prob": 0.7,
    "frightened_steps": 20,
    "danger_radius": 4,
    "agent": "q",             # "q" (Q-learning) lub "sarsa"
    "escape": True,           # cecha pulapek w obserwacji (False = obserwacja podstawowa)
    "escape_min": 6,
    "rewards": None,          # None = DEFAULT_REWARDS z env.py
    "eval_every": 100,
    "eval_episodes": 50,
}
