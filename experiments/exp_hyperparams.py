"""Badanie wplywu hiperparametrow Q-learning (alpha, gamma, tempo spadku i minimum epsilon).

Kazdy parametr jest zmieniany niezaleznie od pozostalych - wszystkie inne
wartosci pozostaja rowne konfiguracji domyslnej (DEFAULT_CONFIG).

Przyklad:
    python experiments/exp_hyperparams.py --param alpha --map medium --episodes 10000
"""
import argparse
import os
import time

from common import FIG_DIR, plot_variants, run_variants, save_json, summarize_variant
from pacman_rl.training import DEFAULT_CONFIG

GRID = {
    "alpha": [0.01, 0.02, 0.05, 0.1, 0.2],
    "gamma": [0.5, 0.8, 0.9, 0.95, 0.99],
    "eps_decay": [0.99, 0.995, 0.998, 0.999, 0.9995],
    "eps_min": [0.001, 0.01, 0.05, 0.1],
}
SYMBOL = {"alpha": "α", "gamma": "γ", "eps_decay": "spadek ε", "eps_min": "ε_min"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--param", required=True, choices=list(GRID))
    p.add_argument("--values", type=float, nargs="+", default=None)
    p.add_argument("--map", default="medium", choices=["small", "medium", "classic"])
    p.add_argument("--episodes", type=int, default=DEFAULT_CONFIG["episodes"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--alpha", type=float, default=DEFAULT_CONFIG["alpha"],
                   help="alpha konfiguracji bazowej (E3-E6 przeprowadzono przy 0.05)")
    p.add_argument("--escape", type=int, default=int(DEFAULT_CONFIG["escape"]),
                   help="cecha pulapek w obserwacji (E3-E6 przeprowadzono przy 0)")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    a = p.parse_args()

    values = a.values or GRID[a.param]
    base = dict(DEFAULT_CONFIG, map=a.map, episodes=a.episodes, alpha=a.alpha,
                escape=bool(a.escape))
    variants = {f"{SYMBOL[a.param]} = {v}": {a.param: v} for v in values}

    t0 = time.perf_counter()
    results = run_variants(base, variants, a.seeds, a.jobs)
    total = time.perf_counter() - t0

    print(f"\nParametr: {a.param}, mapa {a.map}, {len(a.seeds)} ziaren, czas {total:.1f} s")
    summary = {}
    for label, r in results.items():
        s = summarize_variant(r["runs"])
        summary[label] = s
        print(f"  {label:<18} wygrane {s['win_rate']:6.1%} (+/- {s['win_rate_std']:.1%})  "
              f"zwrot {s['mean_return']:7.1f}  kropki {s['mean_food_eaten']:6.1%}")

    tag = f"hp_{a.param}_{a.map}"
    save_json({"param": a.param, "values": values, "base_config": base, "seeds": a.seeds,
               "total_time_s": total, "summary": summary, "results": results}, f"{tag}.json")
    plot_variants(results, f"Wpływ parametru {SYMBOL[a.param]} (mapa {a.map})",
                  os.path.join(FIG_DIR, f"{tag}.png"))


if __name__ == "__main__":
    main()
