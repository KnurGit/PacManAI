"""Rysunek map w stanie poczatkowym (rysunek do raportu).

Przyklad:
    python experiments/draw_maps.py
Wynik:
    report/figures/boards.png
"""
import os

from common import FIG_DIR, setup_plot_style
from pacman_rl.env import PacmanEnv
from pacman_rl.maps import MAPS
from pacman_rl.render import draw_board


def main():
    plt = setup_plot_style()
    names = list(MAPS)
    widths = [len(MAPS[m][0]) for m in names]   # szerokosc paneli proporcjonalna do map
    fig, axes = plt.subplots(1, len(names), figsize=(11, 3.3),
                             gridspec_kw={"width_ratios": widths})
    for ax, m in zip(axes, names):
        env = PacmanEnv(m)
        env.reset(seed=0)
        draw_board(ax, env, title=m)
    path = os.path.join(FIG_DIR, "boards.png")
    fig.savefig(path)
    print(f"Zapisano wykres: {path}")


if __name__ == "__main__":
    main()
