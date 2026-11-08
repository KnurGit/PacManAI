"""Podglad gry wybranego agenta (okno pygame albo tryb tekstowy w terminalu).

Przyklady:
    python experiments/play.py --map small --agent q
    python experiments/play.py --map medium --agent heuristic --ascii
"""
import argparse
import os
import time

import numpy as np

from common import MODELS_DIR
from pacman_rl.agents import HeuristicAgent, QLearningAgent, RandomAgent
from pacman_rl.env import PacmanEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", default="small", choices=["small", "medium", "classic"])
    p.add_argument("--agent", default="q", choices=["q", "heuristic", "random"])
    p.add_argument("--model", default=None, help="sciezka do Q-tablicy .npy (domyslnie ziarno 0)")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--ascii", action="store_true", help="tryb tekstowy zamiast pygame")
    a = p.parse_args()

    env = PacmanEnv(a.map)
    if a.agent == "q":
        agent = QLearningAgent(seed=a.seed)
        agent.Q = np.load(a.model or os.path.join(MODELS_DIR, f"q_{a.map}_seed0.npy"))
    elif a.agent == "heuristic":
        agent = HeuristicAgent(seed=a.seed)
    else:
        agent = RandomAgent(seed=a.seed)

    if not a.ascii:
        try:
            from pacman_rl.render import play_pygame
            play_pygame(env, agent, a.seed, a.fps, episodes=a.episodes)
            return
        except ImportError:
            print("Brak biblioteki pygame - przechodze w tryb tekstowy (pip install pygame)")

    for ep in range(a.episodes):
        s, done, total, info = env.reset(seed=a.seed + ep), False, 0.0, {}
        while not done:
            s, r, term, trunc, info = env.step(agent.act(s, greedy=True))
            total += r
            done = term or trunc
            print("\033[H\033[J" + env.render_ascii() + f"\nkrok {env.t}  zwrot {total:.0f}")
            time.sleep(1 / a.fps)
        print("WYGRANA" if info.get("win") else "SMIERC" if info.get("death") else "LIMIT KROKOW")
        time.sleep(1)


if __name__ == "__main__":
    main()
