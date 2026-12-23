# Random Walk Dungeon

A tile-based dungeon explorer and planning test bed in C++20, drawn with [raylib](https://www.raylib.com/).
The map shows monster damage, potion healing, gold, environment effects, and
move costs directly on the tiles, with a side panel and minimap on the right.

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

| Input | Action |
| --- | --- |
| WASD or arrow keys | Move (hold to keep walking) |
| Mouse wheel over map | Zoom between 16, 24, 32, 48, and 64 px tiles |
| Left or right drag on map | Pan the camera |
| Click minimap | Jump the camera there |
| Tab | Toggle whole-map overview |
| C | Zoom in and show the leaving costs of every tile |
| R | Restart the same level |
| N | New dungeon with a random seed |
| Esc | Quit |

Point the mouse at a floor tile to see its details and leaving costs.

## Tile legend

| Visual | Meaning |
| --- | --- |
| Cyan disc | Adventurer |
| Orange door (`EXIT` at 48 px+) | Exit |
| Red creature icon and `-N` | Monster (damage once) |
| Green bottle icon and `+N` | Potion (healing once) |
| Yellow coin icon and `N` | Gold (pickup once) |
| Dark red tint and repeat icon | Hazard (damage on every entry) |
| Dark green tint and repeat icon | Spring (healing on every entry) |
| Orange edge arrow | One-way passage pointing in the open direction |
| White edge pill | Time cost of moving there from the adventurer's tile |
| Dim edge pill | Leaving cost from the hovered tile |

Below 32 px, tiles drop icons and show colored numbers (with a top-right yellow
pip when a tile also holds gold). Below 12 px, values draw as colored squares.

## The planning problem

The goal is to reach the exit alive, within the time limit, with the most gold.
The adventurer knows the whole map and all numbers.

- Time is spent only by moves. All quantities are integers.
- Moves are up, down, left and right. There is no wait action.
- Each open passage costs at least 1 time. Costs can differ by direction.
- The time limit is 5 times the fastest route that escapes alive (`timeSlack`).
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
- `src/render`: theme colors, font loading, shape icons, map view, and side panel/HUD
- `src/game`: input handling, game state, and window loop
- `tests`: checks that run without a window
