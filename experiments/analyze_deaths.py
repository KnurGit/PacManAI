"""Analiza epizodow zakonczonych smiercia (eksperyment E7).

Dla kazdej smierci agenta badana jest obserwacja z ostatniego kroku (przed
ruchem, po ktorym Pac-Man zostal zlapany) i smierc jest przypisywana do
jednej z kategorii:

    osaczenie            - kazdy mozliwy ruch (bez sciany) mial ustawiony bit zagrozenia,
    ryzykowny ruch       - agent wybral ruch oznaczony jako niebezpieczny, choc mial ruch bezpieczny,
    wejscie w pulapke    - wybrany ruch nie byl niebezpieczny, ale prowadzil w pulapke
                           (bit cechy trap), choc istnial ruch bezpieczny i bez pulapki,
    niewykryte zagrozenie - pozostale przypadki (cechy nie przewidzialy zagrozenia).
Bity pulapek sa liczone dla kazdego agenta, rowniez gdy jego obserwacja ich
nie zawiera (agent heurystyczny z obserwacja podstawowa).

Analiza jest wykonywana dla agenta Q-learning (wszystkie nauczone Q-tablice)
oraz dla agenta heurystycznego, na tych samych epizodach testowych.

Przyklad:
    python experiments/analyze_deaths.py --maps medium classic --episodes 200
Wyniki:
    results/deaths.json, report/figures/deaths_categories.png,
    report/figures/deaths_map_<mapa>.png
"""
import argparse
import os
from collections import Counter

import numpy as np

from common import COLORS, FIG_DIR, save_json, setup_plot_style
from evaluate import load_q_agents
from pacman_rl import features
from pacman_rl.agents import HeuristicAgent
from pacman_rl.env import PacmanEnv
from pacman_rl.render import draw_board

CATEGORIES = ["osaczenie", "ryzykowny ruch", "wejście w pułapkę", "niewykryte zagrożenie"]


def classify(state, action, trap):
    """Kategoria smierci na podstawie obserwacji i akcji z ostatniego kroku."""
    _, danger, walls, _, _ = features.decode(state)
    free = [a for a in range(4) if not (walls >> a) & 1]
    safe = [a for a in free if not (danger >> a) & 1]
    if not safe:
        return "osaczenie"
    if (danger >> action) & 1:
        return "ryzykowny ruch"
    if (trap >> action) & 1 and any(not (trap >> a) & 1 for a in safe):
        return "wejście w pułapkę"
    return "niewykryte zagrożenie"


def analyze(env, agent, n_episodes, seed_offset):
    """Rozgrywa epizody testowe i zbiera informacje o kazdej smierci."""
    deaths = []
    for i in range(n_episodes):
        s, done, info = env.reset(seed=seed_offset + i), False, {}
        while not done:
            a = agent.act(s, greedy=True)
            prev_state, prev_trap = s, features.trap_bits(env)
            s, r, term, trunc, info = env.step(a)
            done = term or trunc
        if info.get("death"):
            deaths.append({
                "category": classify(prev_state, a, prev_trap),
                "cell": int(env.pac),
                "step": env.t,
                "food_eaten": 1.0 - info["food_left"] / env.n_food,
            })
    return deaths


def summarize(deaths, n_episodes):
    cnt = Counter(d["category"] for d in deaths)
    n = max(len(deaths), 1)
    return {
        "episodes": n_episodes,
        "deaths": len(deaths),
        "categories": {c: cnt.get(c, 0) / n for c in CATEGORIES},
        "mean_step_of_death": float(np.mean([d["step"] for d in deaths])) if deaths else None,
        "mean_food_eaten_at_death": float(np.mean([d["food_eaten"] for d in deaths])) if deaths else None,
    }


def plot_categories(summary, path):
    plt = setup_plot_style()
    labels, rows = [], []
    for m, agents in summary.items():
        for name, s in agents.items():
            labels.append(f"{m}\n{name}")
            rows.append([s["categories"][c] * 100 for c in CATEGORIES])
    rows = np.array(rows)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    left = np.zeros(len(labels))
    for j, c in enumerate(CATEGORIES):
        ax.barh(labels, rows[:, j], left=left, color=COLORS[j], label=c,
                edgecolor="white", linewidth=1.5)
        left += rows[:, j]
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Udział wśród epizodów zakończonych śmiercią [%]")
    ax.set_title("Przyczyny śmierci agenta")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.savefig(path)
    print(f"Zapisano wykres: {path}")


def plot_death_map(env, deaths, title, path):
    """Plansza z zaznaczona liczba smierci na kazdym polu."""
    plt = setup_plot_style()
    env.reset(seed=0)
    env.food[:] = False                      # pusta plansza - widac tylko miejsca smierci
    fig, ax = plt.subplots(figsize=(0.45 * env.width + 1.6, 0.45 * env.height + 0.6))
    draw_board(ax, env, title=title, agents=False)
    counts = Counter(d["cell"] for d in deaths)
    if counts:
        top = max(counts.values())
        for cell, k in counts.items():
            x, y = env.cells[cell]
            ax.add_patch(plt.Circle((x + .5, y + .5), 0.15 + 0.3 * k / top,
                                    color="#e34948", alpha=0.75, zorder=5))
        ax.text(0, env.height + 0.6, f"Największe koło: {top} śmierci na jednym polu "
                f"(łącznie {len(deaths)} śmierci)", fontsize=8, va="top")
    fig.savefig(path)
    print(f"Zapisano wykres: {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--maps", nargs="+", default=["medium", "classic"])
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed_offset", type=int, default=500_000)
    a = p.parse_args()

    summary, raw = {}, {}
    for m in a.maps:
        env = PacmanEnv(m)
        q_deaths = []
        for q in load_q_agents(m):
            q_deaths += analyze(env, q, a.episodes, a.seed_offset)
        n_q = a.episodes * len(load_q_agents(m))
        # agent heurystyczny z obserwacja podstawowa (lepszy z jego dwoch wariantow)
        h_deaths = analyze(PacmanEnv(m, escape=False), HeuristicAgent(seed=0), a.episodes, a.seed_offset)
        summary[m] = {"Q-learning": summarize(q_deaths, n_q),
                      "heurystyczny": summarize(h_deaths, a.episodes)}
        raw[m] = {"Q-learning": q_deaths, "heurystyczny": h_deaths}
        for name, s in summary[m].items():
            cats = ", ".join(f"{c} {v:.0%}" for c, v in s["categories"].items())
            print(f"[{m} | {name}] smierci {s['deaths']}/{s['episodes']}: {cats}; "
                  f"sredni krok smierci {s['mean_step_of_death']:.0f}, "
                  f"zebrane kropki przy smierci {s['mean_food_eaten_at_death']:.0%}")
        plot_death_map(env, q_deaths, f"Miejsca śmierci agenta Q-learning ({m})",
                       os.path.join(FIG_DIR, f"deaths_map_{m}.png"))

    save_json({"episodes": a.episodes, "seed_offset": a.seed_offset,
               "summary": summary, "deaths": raw}, "deaths.json")
    plot_categories(summary, os.path.join(FIG_DIR, "deaths_categories.png"))


if __name__ == "__main__":
    main()
