"""Porownanie agenta Q-learning z agentami bazowymi (losowym i heurystycznym).

Kazdy agent rozgrywa te same epizody testowe (te same ziarna losowe duchow).
Dla agenta Q-learning wynik jest srednia po wszystkich nauczonych Q-tablicach
(models/q_<mapa>_seed*.npy), czyli po wszystkich ziarnach uczenia.

Domyslnie epizody testowe maja ziarna od 500000 wzwyz - inne niz epizody
ewaluacji okresowych w trakcie uczenia (od 100000), na ktorych porownywano
warianty parametrow w eksperymentach E3-E6. Dzieki temu koncowe porownanie
agentow nie jest dokonywane na tych samych rozgrywkach, na ktorych dobierano
parametry.

Przyklad:
    python experiments/evaluate.py --maps small medium classic --episodes 200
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


# Wartosci krytyczne rozkladu t-Studenta dla dwustronnego testu na poziomie 0.05
T_CRIT_005 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
              7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def average(results):
    out = {k: float(np.mean([r[k] for r in results])) for k in KEYS}
    out.update({k + "_std": float(np.std([r[k] for r in results])) for k in KEYS})
    out["n_models"] = len(results)
    out["per_model"] = {k: [float(r[k]) for r in results] for k in KEYS}
    return out


def t_test(values, reference):
    """Test t dla jednej proby: czy srednia wynikow modeli Q-learning (po ziarnach)
    rozni sie od wyniku agenta heurystycznego. Zwraca statystyke t i decyzje
    na poziomie istotnosci 0.05 (dwustronnie)."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    s = v.std(ddof=1)
    if n < 2 or s == 0:
        return {"t": None, "df": n - 1, "significant": None}
    t = (v.mean() - reference) / (s / np.sqrt(n))
    crit = T_CRIT_005.get(n - 1)
    return {"t": float(t), "df": n - 1, "t_crit": crit,
            "significant": bool(abs(t) > crit) if crit else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--maps", nargs="+", default=["small", "medium", "classic"])
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed_offset", type=int, default=500_000,
                   help="ziarno pierwszego epizodu testowego")
    p.add_argument("--out", default="comparison.json", help="nazwa pliku wynikowego")
    a = p.parse_args()

    table = {}
    for m in a.maps:
        env = PacmanEnv(m)                     # obserwacja domyslna (z cecha pulapek)
        env_base = PacmanEnv(m, escape=False)  # obserwacja podstawowa
        table[m] = {
            "losowy": evaluate(env, RandomAgent(seed=0), a.episodes, a.seed_offset),
            "heurystyczny": evaluate(env_base, HeuristicAgent(seed=0), a.episodes, a.seed_offset),
            "heur. + pułapki": evaluate(env, HeuristicAgent(seed=0), a.episodes, a.seed_offset),
        }
        q_agents = load_q_agents(m)
        if q_agents:
            q = average([evaluate(env, q, a.episodes, a.seed_offset) for q in q_agents])
            # porownanie z lepszym z dwoch wariantow agenta heurystycznego (wg wygranych)
            h_name = max(("heurystyczny", "heur. + pułapki"), key=lambda n: table[m][n]["win_rate"])
            h = table[m][h_name]
            q["t_test_reference"] = h_name
            q["t_test_vs_heuristic"] = {k: t_test(q["per_model"][k], h[k])
                                        for k in ("win_rate", "mean_food_eaten")}
            table[m]["Q-learning"] = q
        else:
            print(f"Brak modeli dla mapy {m} - najpierw uruchom train.py --map {m}")

        print(f"\nMapa: {m} ({a.episodes} epizodow testowych, ziarna od {a.seed_offset})")
        print(f"{'Agent':<14}{'Sr. zwrot':>11}{'Wygrane':>10}{'Smierci':>10}{'Dl. ep.':>9}{'Kropki':>9}{'Duchy':>8}")
        for name, r in table[m].items():
            print(f"{name:<14}{r['mean_return']:>11.1f}{r['win_rate']:>10.1%}"
                  f"{r['death_rate']:>10.1%}{r['mean_length']:>9.1f}{r['mean_food_eaten']:>9.1%}"
                  f"{r['mean_ghosts_eaten']:>8.2f}")
        for k, tt in table[m].get("Q-learning", {}).get("t_test_vs_heuristic", {}).items():
            if tt["t"] is not None:
                verdict = "istotna" if tt["significant"] else "nieistotna"
                ref = table[m]["Q-learning"]["t_test_reference"]
                print(f"  test t (Q-learning vs {ref}, {k}): t = {tt['t']:.2f}, "
                      f"df = {tt['df']}, t_kr = {tt['t_crit']} -> roznica {verdict} (poziom istotnosci 0.05)")

    save_json({"episodes": a.episodes, "seed_offset": a.seed_offset, "results": table}, a.out)


if __name__ == "__main__":
    main()
