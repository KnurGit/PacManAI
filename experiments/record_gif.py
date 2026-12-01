"""Animacja GIF: ten sam epizod testowy rozegrany przez agenta po roznej liczbie
epizodow uczenia (obok siebie), aby pokazac postep nauki.

Przyklad:
    python experiments/record_gif.py --map small --checkpoints 0 100 500 3000
Wynik:
    report/figures/learning_<mapa>.gif
"""
import argparse
import os

import numpy as np
from PIL import Image

from common import FIG_DIR, setup_plot_style
from pacman_rl.agents import QLearningAgent
from pacman_rl.env import PacmanEnv
from pacman_rl.render import draw_board
from pacman_rl.training import DEFAULT_CONFIG, run_episode


def snapshot(env, action):
    return {"pac": env.pac, "ghosts": list(env.ghosts), "scared": list(env.scared),
            "food": env.food.copy(), "t": env.t, "dir": action}


def record_episode(env, agent, seed):
    """Rozgrywa epizod polityka zachlanna i zapisuje stan planszy w kazdym kroku."""
    s, done, total, info = env.reset(seed=seed), False, 0.0, {}
    frames = [dict(snapshot(env, 3), score=0.0)]
    while not done:
        a = agent.act(s, greedy=True)
        s, r, term, trunc, info = env.step(a)
        total += r
        done = term or trunc
        frames.append(dict(snapshot(env, a), score=total))
    outcome = "WYGRANA" if info.get("win") else "ŚMIERĆ" if info.get("death") else "LIMIT"
    return frames, outcome


def restore(env, f):
    env.pac, env.ghosts, env.scared, env.food, env.t = f["pac"], f["ghosts"], f["scared"], f["food"], f["t"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", default="small", choices=["small", "medium", "classic"])
    p.add_argument("--checkpoints", type=int, nargs="+", default=[0, 100, 500, 3000])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test_seed", type=int, default=7)
    p.add_argument("--fps", type=int, default=6)
    a = p.parse_args()

    c = dict(DEFAULT_CONFIG, map=a.map)
    env = PacmanEnv(a.map)
    agent = QLearningAgent(alpha=c["alpha"], gamma=c["gamma"], eps_start=c["eps_start"],
                           eps_min=c["eps_min"], eps_decay=c["eps_decay"], seed=a.seed)
    seed_rng = np.random.default_rng(a.seed)

    # 1. Uczenie z zapisem epizodu testowego w kazdym punkcie kontrolnym
    episodes, done_eps = [], 0
    for cp in sorted(a.checkpoints):
        while done_eps < cp:
            run_episode(env, agent, int(seed_rng.integers(2**31)), learn=True, greedy=False)
            agent.end_episode()
            done_eps += 1
        rng_state = agent.rng.bit_generator.state   # rozgrywka testowa nie zmienia dalszego uczenia
        frames, outcome = record_episode(env, agent, a.test_seed)
        agent.rng.bit_generator.state = rng_state
        episodes.append((cp, frames, outcome))
        print(f"po {cp} epizodach: {outcome}, {len(frames) - 1} krokow")

    # 2. Rysowanie klatek: wszystkie panele graja rownolegle, zakonczone panele stoja
    plt = setup_plot_style()
    n = len(episodes)
    fig, axes = plt.subplots(1, n, figsize=(2.8 * n, 2.8 * env.height / env.width + 0.9), dpi=90)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.72, wspace=0.06)
    fig.suptitle(f"Q-learning – postęp uczenia (mapa {a.map})", fontsize=12, y=0.97)
    longest = max(len(f) for _, f, _ in episodes)
    images = []
    for k in range(longest + a.fps * 2):          # +2 s pauzy na koncu
        for ax, (cp, frames, outcome) in zip(np.atleast_1d(axes), episodes):
            f = frames[min(k, len(frames) - 1)]
            ax.clear()
            restore(env, f)
            end = k >= len(frames) - 1
            label = f"po {cp} epizodach uczenia\n" + (outcome if end else f"krok {f['t']}, wynik {f['score']:.0f}")
            color = ("#008300" if outcome == "WYGRANA" else "#d03b3b") if end else "black"
            draw_board(ax, env, title=label, direction=f["dir"], title_color=color)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))

    path = os.path.join(FIG_DIR, f"learning_{a.map}.gif")
    images[0].save(path, save_all=True, append_images=images[1:], duration=1000 // a.fps, loop=0)
    print(f"Zapisano animacje: {path}")


if __name__ == "__main__":
    main()
