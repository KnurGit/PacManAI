"""Porownanie agenta Q-learning z agentami bazowymi (losowym i heurystycznym).

Kazdy agent rozgrywa te same epizody testowe (te same ziarna losowe duchow).
Dla agenta Q-learning wynik jest srednia po wszystkich nauczonych Q-tablicach
(models/q_<mapa>_seed*.npy), czyli po wszystkich ziarnach uczenia.

Przyklad:
    python experiments/evaluate.py --maps small medium --episodes 200
"""
import argparse
import glob
import os

import numpy as np

from common import MODELS_DIR, save_json
from pacman_rl.agents import HeuristicAgent, QLearningAgent, RandomAgent
from pacman_rl.env import PacmanEnv
from pacman_rl.training import evaluate

KEYS = ["mean_return", "win_rate", "death_rate", "mean_length", "mean_food_eaten",
        "mean_ghosts_eaten"]


def load_q_agents(map_name):
    agents = []
    for path in sorted(glob.glob(os.path.join(MODELS_DIR, f"q_{map_name}_seed*.npy"))):
        ag = QLearningAgent(seed=0)
        ag.Q = np.load(path)
        agents.append(ag)
    return agents


def average(results):
    out = {k: float(np.mean([r[k] for r in results])) for k in KEYS}
    out.update({k + "_std": float(np.std([r[k] for r in results])) for k in KEYS})
    out["n_models"] = len(results)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--maps", nargs="+", default=["small", "medium", "classic"])
    p.add_argument("--episodes", type=int, default=200)
    a = p.parse_args()

    table = {}
    for m in a.maps:
        env = PacmanEnv(m)
        table[m] = {
            "losowy": evaluate(env, RandomAgent(seed=0), a.episodes),
            "heurystyczny": evaluate(env, HeuristicAgent(seed=0), a.episodes),
        }
        q_agents = load_q_agents(m)
        if q_agents:
            table[m]["Q-learning"] = average([evaluate(env, q, a.episodes) for q in q_agents])
        else:
            print(f"Brak modeli dla mapy {m} - najpierw uruchom train.py --map {m}")

        print(f"\nMapa: {m} ({a.episodes} epizodow testowych)")
        print(f"{'Agent':<14}{'Sr. zwrot':>11}{'Wygrane':>10}{'Smierci':>10}{'Dl. ep.':>9}{'Kropki':>9}{'Duchy':>8}")
        for name, r in table[m].items():
            print(f"{name:<14}{r['mean_return']:>11.1f}{r['win_rate']:>10.1%}"
                  f"{r['death_rate']:>10.1%}{r['mean_length']:>9.1f}{r['mean_food_eaten']:>9.1%}"
                  f"{r['mean_ghosts_eaten']:>8.2f}")

    save_json({"episodes": a.episodes, "results": table}, "comparison.json")


if __name__ == "__main__":
    main()
