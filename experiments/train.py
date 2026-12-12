"""Uczenie agenta Q-learning na wybranej mapie dla kilku ziaren losowych.

Przyklad:
    python experiments/train.py --map small --episodes 3000 --seeds 0 1 2 3 4

Wyniki:
    results/train_<mapa>.json         - konfiguracja, metryki epizodow, ewaluacje, czasy
    models/q_<mapa>_seed<N>.npy       - nauczona Q-tablica dla kazdego ziarna
    report/figures/train_<mapa>.png   - krzywe uczenia (srednia +/- odch. std. po ziarnach)
"""
import argparse
import os
import time

import numpy as np

from common import (COLORS, FIG_DIR, MODELS_DIR, eval_curve, moving_average,
                    save_json, setup_plot_style)
from pacman_rl.training import DEFAULT_CONFIG, train


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--map", default=DEFAULT_CONFIG["map"], choices=["small", "medium", "classic"])
    p.add_argument("--episodes", type=int, default=DEFAULT_CONFIG["episodes"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    for k in ["alpha", "gamma", "eps_decay", "eps_min", "chase_prob"]:
        p.add_argument(f"--{k}", type=float, default=DEFAULT_CONFIG[k])
    p.add_argument("--escape", type=int, default=int(DEFAULT_CONFIG["escape"]),
                   help="1 = obserwacja z cecha pulapek (domyslnie), 0 = obserwacja podstawowa")
    p.add_argument("--jobs", type=int, default=os.cpu_count(),
                   help="liczba procesow (ziarna uczone rownolegle)")
    p.add_argument("--eval_every", type=int, default=DEFAULT_CONFIG["eval_every"])
    p.add_argument("--eval_episodes", type=int, default=DEFAULT_CONFIG["eval_episodes"])
    return p.parse_args()


def plot_learning(runs, name, title):
    plt = setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    # Lewy wykres: zwrot w epizodach treningowych (srednia kroczaca, 100 epizodow)
    curves = np.array([moving_average(h["return"], 100) for h in runs])
    x = np.arange(100, 100 + curves.shape[1])
    m, s = curves.mean(axis=0), curves.std(axis=0)
    axes[0].plot(x, m, color=COLORS[0])
    axes[0].fill_between(x, m - s, m + s, color=COLORS[0], alpha=0.18, linewidth=0)
    axes[0].set_xlabel("Epizod uczenia")
    axes[0].set_ylabel("Zwrot (średnia krocząca 100)")
    axes[0].set_title("Zwrot w trakcie uczenia (z eksploracją)")

    # Prawy wykres: skutecznosc polityki zachlannej w okresowych ewaluacjach
    ep, _ = eval_curve(runs[0], "win_rate")
    wins = np.array([eval_curve(h, "win_rate")[1] for h in runs]) * 100
    food = np.array([eval_curve(h, "mean_food_eaten")[1] for h in runs]) * 100
    for vals, label, col in [(wins, "Wygrane [%]", COLORS[0]), (food, "Zebrane kropki [%]", COLORS[1])]:
        mv, sv = vals.mean(axis=0), vals.std(axis=0)
        axes[1].plot(ep, mv, color=col, label=label, marker="o", markersize=3)
        axes[1].fill_between(ep, mv - sv, mv + sv, color=col, alpha=0.18, linewidth=0)
    axes[1].set_ylim(0, 105)
    axes[1].set_xlabel("Epizod uczenia")
    axes[1].set_ylabel("%")
    axes[1].set_title("Ewaluacja polityki zachłannej")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.suptitle(title, y=1.02)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path)
    print(f"Zapisano wykres: {path}")


def main():
    a = parse_args()
    config = dict(DEFAULT_CONFIG, map=a.map, episodes=a.episodes, alpha=a.alpha, gamma=a.gamma,
                  eps_decay=a.eps_decay, eps_min=a.eps_min, chase_prob=a.chase_prob,
                  eval_every=a.eval_every, eval_episodes=a.eval_episodes, escape=bool(a.escape))
    runs, t0 = [], time.perf_counter()
    cfgs = [dict(config, seed=seed) for seed in a.seeds]
    if a.jobs > 1:
        # ziarna sa niezalezne, wiec uczenie rownolegle daje identyczne wyniki
        from multiprocessing import Pool
        with Pool(min(a.jobs, len(cfgs))) as pool:
            trained = pool.map(train, cfgs)
    else:
        trained = [train(cfg) for cfg in cfgs]
    for seed, (agent, hist) in zip(a.seeds, trained):
        np.save(os.path.join(MODELS_DIR, f"q_{a.map}_seed{seed}.npy"), agent.Q)
        last = hist["eval"][-1]
        print(f"[{a.map} | ziarno {seed}] czas {hist['train_time_s']:.1f} s, "
              f"wygrane {last['win_rate']:.0%}, zwrot {last['mean_return']:.0f}, "
              f"odwiedzone stany {hist['visited_states']}")
        runs.append(hist)

    final = [h["eval"][-1] for h in runs]
    summary = {k: float(np.mean([f[k] for f in final])) for k in
               ["mean_return", "win_rate", "death_rate", "mean_length", "mean_food_eaten"]}
    summary.update({k + "_std": float(np.std([f[k] for f in final])) for k in ["mean_return", "win_rate"]})
    save_json({
        "config": config,
        "seeds": a.seeds,
        "summary_final_eval": summary,
        "total_time_s": time.perf_counter() - t0,
        "runs": runs,
    }, f"train_{a.map}.json")
    plot_learning(runs, f"train_{a.map}.png",
                  f"Q-learning, mapa {a.map}, {len(a.seeds)} ziaren")


if __name__ == "__main__":
    main()
