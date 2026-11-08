"""Funkcje pomocnicze wspolne dla skryptow eksperymentow."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

RESULTS_DIR = os.path.join(ROOT, "results")
MODELS_DIR = os.path.join(ROOT, "models")
FIG_DIR = os.path.join(ROOT, "report", "figures")
for d in (RESULTS_DIR, MODELS_DIR, FIG_DIR):
    os.makedirs(d, exist_ok=True)


# Stala kolejnosc kolorow serii na wszystkich wykresach (czytelna dla daltonistow)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]


def setup_plot_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
        "axes.edgecolor": "#8a8984", "lines.linewidth": 1.8,
        "legend.frameon": False,
    })
    return plt


def save_json(obj, name):
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"Zapisano: {os.path.relpath(path, ROOT)}")
    return path


def load_json(name):
    with open(os.path.join(RESULTS_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def moving_average(x, window=100):
    """Srednia kroczaca (wygladzenie krzywej uczenia); i-ty element = epizody i..i+window-1."""
    x = np.asarray(x, dtype=float)
    if len(x) < window:
        window = max(1, len(x))
    c = np.cumsum(np.insert(x, 0, 0.0))
    return (c[window:] - c[:-window]) / window   # dlugosc: len(x) - window + 1


def _train_one(cfg):
    from pacman_rl.training import train
    _, hist = train(cfg)
    return hist


def run_variants(base_config, variants, seeds, jobs=1):
    """Uczy agenta dla kazdego wariantu konfiguracji i kazdego ziarna.

    variants: slownik {etykieta: {klucz: wartosc, ...}} - zmiany wzgledem base_config.
    Kazdy wariant startuje z tej samej konfiguracji bazowej (zmieniany jest
    tylko jeden czynnik naraz - badanie niezalezne, a nie sekwencyjne).
    Zwraca {etykieta: {"config": ..., "runs": [historia dla kazdego ziarna]}}.
    """
    tasks, keys = [], []
    for label, change in variants.items():
        for seed in seeds:
            tasks.append(dict(base_config, **change, seed=seed))
            keys.append(label)
    if jobs > 1:
        from multiprocessing import Pool
        with Pool(jobs) as pool:
            hists = pool.map(_train_one, tasks)
    else:
        hists = [_train_one(t) for t in tasks]
    out = {label: {"config": dict(base_config, **change), "runs": []}
           for label, change in variants.items()}
    for label, h in zip(keys, hists):
        out[label]["runs"].append(h)
    return out


def summarize_variant(runs):
    """Srednia i odchylenie metryk koncowej ewaluacji po ziarnach."""
    final = [h["eval"][-1] for h in runs]
    res = {}
    for k in ["mean_return", "win_rate", "death_rate", "mean_length", "mean_food_eaten"]:
        v = [f[k] for f in final]
        res[k], res[k + "_std"] = float(np.mean(v)), float(np.std(v))
    res["train_time_s"] = float(np.mean([h["train_time_s"] for h in runs]))
    return res


def plot_variants(results, title, path):
    """Krzywe skutecznosci polityki zachlannej dla kazdego wariantu."""
    plt = setup_plot_style()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, (label, r) in enumerate(results.items()):
        ep, _ = eval_curve(r["runs"][0], "win_rate")
        w = np.array([eval_curve(h, "win_rate")[1] for h in r["runs"]]) * 100
        ax.plot(ep, w.mean(axis=0), color=COLORS[i % len(COLORS)], label=label)
        ax.fill_between(ep, w.mean(axis=0) - w.std(axis=0), w.mean(axis=0) + w.std(axis=0),
                        color=COLORS[i % len(COLORS)], alpha=0.12, linewidth=0)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Epizod uczenia")
    ax.set_ylabel("Wygrane polityki zachłannej [%]")
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(path)
    print(f"Zapisano wykres: {path}")


def eval_curve(history, key):
    """Wyciaga (epizody, wartosci) z okresowych ewaluacji polityki zachlannej."""
    ev = history["eval"]
    return np.array([e["episode"] for e in ev]), np.array([e[key] for e in ev])
