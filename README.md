# Random Walk Dungeon

A tile-based dungeon explorer and planning test bed in C++20, drawn with [raylib](https://www.raylib.com/).
The look follows an earlier Java project built on StdDraw: 16-pixel character
tiles on black, with an info panel on the right.

![A cave with monsters, potions, gold and an exit, and the info panel on the right](docs/screenshot.png)

## Build and run

You need CMake 3.24 or newer, Ninja, Git and a C++20 compiler. The first
configure downloads raylib 6.2.

```
cmake --preset release
cmake --build --preset release
ctest --preset release
build/dungeon
```

Pass a seed to replay a dungeon: `build/dungeon 12345`.

## Controls

| Key | Action |
| --- | --- |
| WASD or arrow keys | Move (hold to keep walking) |
| R | Restart the same level |
| N | New dungeon with a random seed |
| Esc | Quit |

Point the mouse at a tile to see its effects and leaving costs.

## Tile legend

| Symbol | Meaning |
| --- | --- |
| `@` | Adventurer |
| `E` | Exit (black on orange) |
| `M` | Monster (one-time damage, red) |
| `+` | Potion (one-time healing, green) |
| `$` | Gold (one-time pickup, yellow) |
| Top-right yellow square | Gold on a tile with a monster or potion |
| Dark red background | Hazard (damage on every entry) |
| Dark green background | Spring (healing on every entry) |
| Orange edge triangle | One-way passage pointing in the open direction |

## The planning problem

The goal is to reach the exit alive, within the time limit, with the most gold.
The adventurer knows the whole map and all numbers.

- Time is spent only by moves. All quantities are integers.
- Moves are up, down, left and right. There is no wait action.
- Each open passage costs at least 1 time. Costs can differ by direction.
- `kImpassable` (`-` in the HUD) means that direction is closed.
- The environment applies on every entry to a tile, including re-entry.
- Encounters (monster or potion) and gold apply on the first entry only.
  A potion is used up even at full health.
- Health is capped at `maxHealth`. Health at or below 0 means dead (stored as 0).
- The start tile counts as visited and has no contents. The exit has no contents.
- An illegal move (wall, closed direction or finished episode) changes nothing.

Order of events in one move:

1. If illegal, stop with nothing changed.
2. If cost exceeds time left, time left becomes 0, position stays unchanged, and status becomes `Collapsed`. Stop.
3. Pay the time cost and move.
4. If this is the exit, status becomes `Escaped`. Stop. (Arriving with 0 time left succeeds.)
5. If time left is 0, status becomes `Collapsed`. Stop. No tile effects apply.
6. Apply the environment, clamp to `maxHealth`, and stop as `Dead` if health reaches 0.
7. If unvisited, mark visited, apply the encounter, clamp, stop as `Dead` if health reaches 0, then collect the gold.

Score is the gold carried when `status == Status::Escaped`, otherwise 0.

## Using the engine from code

```cpp
#include "sim/LevelGenerator.h"

Level level = generateLevel(12345);
State state = level.initialState();
for (Direction move : level.legalMoves(state)) {
    State branch = state;
    level.step(branch, move);
    int value = score(branch);
}
```

## How dungeons are made

A series of random walkers carve floor out of solid ground. Each one starts on
the carved floor nearest to a random point of the map, so every floor tile is
connected and the caves spread over the whole map. Walls are then placed around
the floor. Layout settings are in `RandomWalkConfig` in
`src/world/RandomWalkGenerator.h`. Level tuning (health, costs, hazards,
springs, monsters, potions, gold and time slack) is in `LevelConfig` in
`src/sim/LevelGenerator.h`.

To see the layout generator's output as text:

```
build/dungeon_tests --print <seed> [floorFraction stepsPerWalker turnChance]
```

## Layout

- `src/world`: the tile grid, deterministic RNG and cave generator
- `src/sim`: headless rules, safe route search and level generator (no raylib)
- `src/render`: tile and text drawing, the only place that knows how tiles look
- `src/game`: input, camera and info panel
- `tests`: checks that run without a window
