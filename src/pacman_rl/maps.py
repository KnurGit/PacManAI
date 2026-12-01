"""Definicje map gry Pac-Man w postaci tekstowej.

Oznaczenia:
    #  - sciana
    .  - kropka (dot)
    o  - duza kropka (power pellet), po zjedzeniu duchy staja sie przestraszone
    P  - pozycja startowa Pac-Mana
    G  - pozycja startowa ducha
    (spacja) - puste pole bez kropki
"""

MAPS = {
    # Mapa mala: 1 duch, 25 pol do zebrania - poziom latwy
    "small": [
        "#########",
        "#P.....o#",
        "#.##.##.#",
        "#.......#",
        "#.##.##.#",
        "#o.....G#",
        "#########",
    ],
    # Mapa srednia: 2 duchy, korytarze i slepe zaulki - poziom sredni
    "medium": [
        "#############",
        "#o.........o#",
        "#.##.###.##.#",
        "#.#...G...#.#",
        "#.#.##.##.#.#",
        "#......G....#",
        "#.#.##.##.#.#",
        "#.#.......#.#",
        "#.##.###.##.#",
        "#o....P....o#",
        "#############",
    ],
    # Mapa klasyczna (uproszczona): 3 duchy - poziom trudny; jak w oryginale duchy
    # startuja w gornej czesci planszy, a Pac-Man na dole
    "classic": [
        "###################",
        "#o.......#.......o#",
        "#.##.###.#.###.##.#",
        "#........G........#",
        "#.##.#.#####.#.##.#",
        "#....#.G.#.G.#....#",
        "####.###.#.###.####",
        "#.................#",
        "#.##.#.#####.#.##.#",
        "#o...#.......#...o#",
        "#.##.###.#.###.##.#",
        "#........P........#",
        "###################",
    ],
}

# Domyslny limit krokow w epizodzie dla kazdej mapy
MAX_STEPS = {"small": 200, "medium": 500, "classic": 800}
