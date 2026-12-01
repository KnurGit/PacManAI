"""Zachowanie agenta w kolejnych iteracjach uczenia.

Agent jest uczony, a w wybranych punktach kontrolnych (po N epizodach) rozgrywa
jeden epizod testowy polityka zachlanna. Rysowana jest trasa Pac-Mana oraz stan
planszy w chwili zakonczenia epizodu. Wszystkie punkty kontrolne graja ten sam
epizod testowy (to samo ziarno), wiec roznice wynikaja wylacznie z uczenia.

Przyklad:
    python experiments/trajectories.py --map small --checkpoints 0 100 500 1000 3000
"""
import argparse
import os

from common import FIG_DIR, save_json, setup_plot_style
from pacman_rl.agents import QLearningAgent
from pacman_rl.env import PacmanEnv
from pacman_rl.render import draw_board
from pacman_rl.training import DEFAULT_CONFIG, run_episode

import numpy as np


def greedy_rollout(env, agent, seed):
    s, done, path, total, info = env.reset(seed=seed), False, [env.pac], 0.0, {}
    while not done:
        s, r, term, trunc, info = env.step(agent.act(s, greedy=True))
        path.append(env.pac)
        total += r
        done = term or trunc
    outcome = "wygrana" if info.get("win") else "śmierć" if info.get("death") else "limit kroków"
    return path, total, outcome


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", default="small", choices=["small", "medium", "classic"])
    p.add_argument("--checkpoints", type=int, nargs="+", default=[0, 100, 500, 1000, 3000])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test_seed", type=int, default=7)
    a = p.parse_args()

    c = dict(DEFAULT_CONFIG, map=a.map, seed=a.seed)
    env = PacmanEnv(a.map)
    agent = QLearningAgent(alpha=c["alpha"], gamma=c["gamma"], eps_start=c["eps_start"],
                           eps_min=c["eps_min"], eps_decay=c["eps_decay"], seed=a.seed)
    seed_rng = np.random.default_rng(a.seed)

    plt = setup_plot_style()
    n = len(a.checkpoints)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.6 * env.height / env.width + 0.6))
    axes = np.atleast_1d(axes)
    log, done_eps = [], 0
    for ax, cp in zip(axes, sorted(a.checkpoints)):
        while done_eps < cp:   # douczenie do kolejnego punktu kontrolnego
            run_episode(env, agent, int(seed_rng.integers(2**31)), learn=True, greedy=False)
            agent.end_episode()
            done_eps += 1
        rng_state = agent.rng.bit_generator.state   # rozgrywka testowa nie zmienia dalszego uczenia
        path, total, outcome = greedy_rollout(env, agent, a.test_seed)
        agent.rng.bit_generator.state = rng_state
        draw_board(ax, env, path, f"po {cp} ep.: {outcome}\nzwrot {total:.0f}, {env.t} kroków")
        log.append({"episodes": cp, "return": total, "outcome": outcome, "steps": env.t})
        print(log[-1])

    path = os.path.join(FIG_DIR, f"trajectories_{a.map}.png")
    fig.savefig(path)
    print(f"Zapisano wykres: {path}")
    save_json({"config": c, "test_seed": a.test_seed, "checkpoints": log},
              f"trajectories_{a.map}.json")


if __name__ == "__main__":
    main()
