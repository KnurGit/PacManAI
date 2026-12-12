# PacManAI – agent Q-learning uczący się gry w Pac-Mana

Projekt z przedmiotu **Uczenie się ze wzmocnieniem** (WEiI PRz, 2026/2027), poziom średni (gra 2D).

Agent uczy się grać w uproszczoną wersję gry Pac-Man na siatce 2D metodą
tabelarycznego **Q-learningu**. Wyniki porównujemy z dwoma agentami bazowymi:
losowym i heurystycznym, na trzech mapach o rosnącej trudności.

![Postęp uczenia agenta](report/figures/learning_small.gif)

*Ten sam epizod testowy rozegrany przez agenta po 0, 100, 500 i 3000 epizodach uczenia.*

| Mapa      | Rozmiar | Duchy | Kropki | Limit kroków |
|-----------|---------|-------|--------|--------------|
| `small` (mapa testowa) | 9 × 7 | 1 | 25 | 200 |
| `medium`  | 13 × 11 | 2     | 66     | 500          |
| `classic` | 19 × 13 | 3     | 120    | 800          |

## Struktura repozytorium

```
PacManAI/
|-- src/pacman_rl/
|   |-- maps.py        # definicje map (tekstowo)
|   |-- env.py         # srodowisko: reset(), step(), duchy, nagrody
|   |-- features.py    # cechy stanu -> indeks Q-tablicy (5120 stanow)
|   |-- agents.py      # agent losowy, heurystyczny, Q-learning
|   |-- training.py    # petla uczenia, ewaluacja, konfiguracja domyslna
|   `-- render.py      # rysowanie planszy (matplotlib) i podglad gry (pygame)
|-- experiments/
|   |-- train.py           # uczenie na wybranej mapie dla kilku ziaren
|   |-- evaluate.py        # porownanie z agentami bazowymi
|   |-- trajectories.py    # zachowanie agenta w kolejnych iteracjach uczenia
|   |-- exp_hyperparams.py # wplyw alpha, gamma, parametrow epsilon
|   |-- exp_rewards.py     # wplyw ksztaltu funkcji nagrody
|   |-- record_gif.py      # animacja GIF postepu uczenia
|   |-- draw_maps.py       # rysunek map do raportu
|   |-- analyze_deaths.py  # analiza przyczyn smierci agenta (E7)
|   |-- exp_improvements.py # proby poprawy agenta: cecha pulapek, SARSA (E8)
|   `-- play.py            # podglad gry (pygame lub terminal)
|-- results/   # wyniki eksperymentow (JSON: pelna konfiguracja, metryki, czasy)
|-- models/    # nauczone Q-tablice (.npy)
`-- report/    # raport LaTeX + wykresy (report/figures)
```

## Uruchomienie

Wymagany Python 3.10+.

```bash
git clone https://github.com/KnurGit/PacManAI.git
cd PacManAI
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

### Odtworzenie eksperymentów

```bash
# 1. Uczenie (5 ziaren) + krzywe uczenia -> results/train_<mapa>.json, report/figures/train_<mapa>.png
python experiments/train.py --map small --episodes 3000
python experiments/train.py --map medium --episodes 10000
python experiments/train.py --map classic --episodes 20000

# 2. Porownanie z agentami bazowymi -> results/comparison.json
python experiments/evaluate.py --maps small medium classic --episodes 200

# 3. Zachowanie agenta po 0, 100, 500, 1000, 3000 epizodach -> report/figures/trajectories_<mapa>.png
python experiments/trajectories.py --map small

# 4. Hiperparametry i funkcja nagrody (mapa medium, 5 ziaren; przeprowadzone przy alpha 0.05
#    i obserwacji podstawowej, bez cechy pulapek)
python experiments/exp_hyperparams.py --param alpha --map medium --episodes 10000 --alpha 0.05 --escape 0
python experiments/exp_hyperparams.py --param gamma --map medium --episodes 10000 --alpha 0.05 --escape 0
python experiments/exp_hyperparams.py --param eps_decay --map medium --episodes 10000 --alpha 0.05 --escape 0
python experiments/exp_hyperparams.py --param eps_min --map medium --episodes 10000 --alpha 0.05 --escape 0
python experiments/exp_rewards.py --map medium --episodes 10000 --alpha 0.05 --escape 0

# 5. Podglad gry nauczonego agenta
python experiments/play.py --map small --agent q          # okno pygame
python experiments/play.py --map medium --agent heuristic # agent heurystyczny
python experiments/play.py --map small --agent q --ascii  # w terminalu

# 6. Animacja GIF postepu uczenia -> report/figures/learning_<mapa>.gif
python experiments/record_gif.py --map small --checkpoints 0 100 500 3000

# 7. Rysunek map -> report/figures/boards.png
python experiments/draw_maps.py

# 8. Proby poprawy agenta (E8): cecha pulapek i SARSA -> results/improvements_<mapa>.json
python experiments/exp_improvements.py --map medium --episodes 10000
python experiments/exp_improvements.py --map classic --episodes 20000

# 9. Analiza epizodow zakonczonych smiercia (E7) -> results/deaths.json, report/figures/deaths_*.png
python experiments/analyze_deaths.py --maps medium classic --episodes 200
```

Wszystkie skrypty są deterministyczne dla podanych ziaren losowych.

## Raport

Źródło raportu: `report/raport.tex` (kompilacja: `pdflatex raport.tex` dwukrotnie, w katalogu `report/`).
