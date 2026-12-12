"""Eksperyment E8: proby poprawy agenta.

Porownywane warianty (na tej samej mapie, przy parametrach domyslnych):
    Q-learning                 - agent z rozdzialu 4 (punkt odniesienia),
    Q-learning + pulapki       - obserwacja rozszerzona o bity pulapek (features.trap_bits),
    SARSA                      - algorytm on-policy na obecnej obserwacji,
    SARSA + pulapki            - SARSA na rozszerzonej obserwacji.
Agent heurystyczny jest oceniany z cecha pulapek i bez niej, aby porownanie
pozostalo uczciwe (ta sama obserwacja co agent uczacy sie).

Kazdy wariant uczony jest dla 5 ziaren, a oceniany na 200 osobnych epizodach
testowych (ziarna od 500000), tak jak w evaluate.py.

Przyklad:
    python experiments/exp_improvements.py --map medium --episodes 10000
Wyniki:
    results/improvements_<mapa>.json, report/figures/improvements_<mapa>.png
"""
import argparse
import os
import time

import numpy as np

from common import FIG_DIR, plot_variants, save_json
from evaluate import t_test
from pacman_rl.agents import HeuristicAgent
from pacman_rl.env import PacmanEnv
from pacman_rl.training import DEFAULT_CONFIG, evaluate, train

VARIANTS = {
    "Q-learning": {"escape": False},
    "Q-learning + pułapki": {"escape": True},
    "SARSA": {"agent": "sarsa", "escape": False},
    "SARSA + pułapki": {"agent": "sarsa", "escape": True},
}


def _run(task):
    label, cfg = task
    agent, hist = train(cfg)
    env = PacmanEnv(cfg["map"], escape=cfg["escape"], escape_min=cfg["escape_min"])
    final = evaluate(env, agent, 200, 500_000)
    return label, hist, final


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", default="medium", choices=["small", "medium", "classic"])
    p.add_argument("--episodes", type=int, default=10000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--escape_min", type=int, default=6)
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    a = p.parse_args()

    base = dict(DEFAULT_CONFIG, map=a.map, episodes=a.episodes, escape_min=a.escape_min)
    tasks = [(label, dict(base, **change, seed=s)) for label, change in VARIANTS.items() for s in a.seeds]

    t0 = time.perf_counter()
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            out = pool.map(_run, tasks)
    else:
        out = [_run(t) for t in tasks]
    total = time.perf_counter() - t0

    results = {label: {"config": dict(base, **change), "runs": [], "final": []}
               for label, change in VARIANTS.items()}
    for label, hist, final in out:
        results[label]["runs"].append(hist)
        results[label]["final"].append(final)

    heur = {}
    for name, esc in [("heurystyczny", False), ("heurystyczny + pułapki", True)]:
        env = PacmanEnv(a.map, escape=esc, escape_min=a.escape_min)
        heur[name] = evaluate(env, HeuristicAgent(seed=0), 200, 500_000)

    print(f"\nMapa {a.map}, {len(a.seeds)} ziaren, {a.episodes} epizodow, "
          f"escape_min {a.escape_min}, czas {total:.0f} s")
    print(f"{'Agent':<26}{'Wygrane':>10}{'Smierci':>10}{'Kropki':>9}{'Dl. ep.':>9}")
    for name, r in heur.items():
        print(f"{name:<26}{r['win_rate']:>10.1%}{r['death_rate']:>10.1%}"
              f"{r['mean_food_eaten']:>9.1%}{r['mean_length']:>9.1f}")
    summary = {}
    for label, r in results.items():
        f = r["final"]
        s = {k: float(np.mean([x[k] for x in f])) for k in
             ("win_rate", "death_rate", "mean_food_eaten", "mean_length")}
        s["win_rate_std"] = float(np.std([x["win_rate"] for x in f]))
        ref = heur["heurystyczny + pułapki" if r["config"]["escape"] else "heurystyczny"]
        s["t_test_vs_heuristic"] = {k: t_test([x[k] for x in f], ref[k])
                                    for k in ("win_rate", "mean_food_eaten")}
        s["visited_states"] = float(np.mean([h["visited_states"] for h in r["runs"]]))
        summary[label] = s
        print(f"{label:<26}{s['win_rate']:>10.1%}{s['death_rate']:>10.1%}"
              f"{s['mean_food_eaten']:>9.1%}{s['mean_length']:>9.1f}"
              f"   (+/- {s['win_rate_std']:.1%} wygranych, t = "
              f"{s['t_test_vs_heuristic']['win_rate']['t'] or 0:.2f})")

    tag = f"improvements_{a.map}"
    save_json({"base_config": base, "seeds": a.seeds, "total_time_s": total,
               "heuristic": heur, "summary": summary,
               "results": {k: {"config": v["config"], "runs": v["runs"], "final": v["final"]}
                           for k, v in results.items()}}, f"{tag}.json")
    plot_variants(results, f"Próby poprawy agenta (mapa {a.map})",
                  os.path.join(FIG_DIR, f"{tag}.png"))


if __name__ == "__main__":
    main()
