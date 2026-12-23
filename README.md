# Random Walk Dungeon

A tile-based dungeon explorer in C++20, drawn with [raylib](https://www.raylib.com/).
The look follows an earlier Java project built on StdDraw: 16-pixel character
tiles on black, with an info panel on the right.

![A cave drawn with character tiles, the adventurer in the middle](docs/screenshot.png)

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
| N | New dungeon with a random seed |
| Esc | Quit |

Point the mouse at a tile to see what it is.

## How dungeons are made

A series of random walkers carve floor out of solid ground. Each one starts on
the carved floor nearest to a random point of the map, so every floor tile is
connected and the caves spread over the whole map. Walls are then placed around
the floor. Settings are in `RandomWalkConfig` in
`src/world/RandomWalkGenerator.h`. To see their effect as text:

```
build/dungeon_tests --print <seed> [floorFraction stepsPerWalker turnChance]
```

## Layout

- `src/world`: the tile grid and the generator
- `src/entities`: the adventurer
- `src/render`: tile and text drawing, the only place that knows how tiles look
- `src/game`: input, camera and info panel
- `tests`: checks that run without a window
