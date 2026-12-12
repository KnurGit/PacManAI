"""Badanie wplywu ksztaltu funkcji nagrody na zachowanie agenta.

Kazdy wariant zmienia jeden element nagrody wzgledem DEFAULT_REWARDS (env.py).

Przyklad:
    python experiments/exp_rewards.py --map medium --episodes 10000
"""
import argparse
import os
import time

from common import FIG_DIR, plot_variants, run_variants, save_json, summarize_variant
from pacman_rl.training import DEFAULT_CONFIG

VARIANTS = {
    "domyślna": {},
    "bez kary za krok": {"step": 0.0},
    "mała kara za śmierć (-100)": {"death": -100.0},
    "duża kara za śmierć (-1000)": {"death": -1000.0},
    "bez nagrody za wygraną": {"win": 0.0},
    "kara za ścianę (-5)": {"wall": -5.0},
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", default="medium", choices=["small", "medium", "classic"])
    p.add_argument("--episodes", type=int, default=DEFAULT_CONFIG["episodes"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--alpha", type=float, default=DEFAULT_CONFIG["alpha"],
                   help="alpha konfiguracji bazowej (E3-E6 przeprowadzono przy 0.05)")
    p.add_argument("--escape", type=int, default=int(DEFAULT_CONFIG["escape"]),
                   help="cecha pulapek w obserwacji (E3-E6 przeprowadzono przy 0)")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    a = p.parse_args()

    base = dict(DEFAULT_CONFIG, map=a.map, episodes=a.episodes, alpha=a.alpha,
                escape=bool(a.escape))
    variants = {label: {"rewards": change} for label, change in VARIANTS.items()}

    t0 = time.perf_counter()
    results = run_variants(base, variants, a.seeds, a.jobs)
    total = time.perf_counter() - t0

    print(f"\nWarianty nagrody, mapa {a.map}, {len(a.seeds)} ziaren, czas {total:.1f} s")
    summary = {}
    for label, r in results.items():
        s = summarize_variant(r["runs"])
        summary[label] = s
        print(f"  {label:<28} wygrane {s['win_rate']:6.1%}  smierci {s['death_rate']:6.1%}  "
              f"dl. ep. {s['mean_length']:6.1f}  kropki {s['mean_food_eaten']:6.1%}")

    tag = f"rewards_{a.map}"
    save_json({"variants": VARIANTS, "base_config": base, "seeds": a.seeds,
               "total_time_s": total, "summary": summary, "results": results}, f"{tag}.json")
    plot_variants(results, f"Wpływ funkcji nagrody (mapa {a.map})",
                  os.path.join(FIG_DIR, f"{tag}.png"))


if __name__ == "__main__":
    main()
