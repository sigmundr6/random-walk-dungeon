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
| 1 / 2 | Buy time or health while standing on a shop |
| R | Restart the same level |
| N | New dungeon with a random seed |
| Esc | Quit |

Point the mouse at a floor tile to see its details and leaving costs.

## Web demo

Play in the browser or watch the trained agent side by side against the greedy player
using the same C++ dungeon rules and checkpoints.

Set up the demo environment once (using `uv`):

```
uv venv demo/.venv --python 3.12
uv pip install --python demo/.venv/Scripts/python.exe -r demo/requirements.txt
```

Build the project so `build/dungeon_env.dll` exists, then run:

```
demo/.venv/Scripts/python.exe demo/app.py
```

Pass `--no-browser` to avoid opening a browser tab automatically.
Use `DUNGEON_DEMO_CHECKPOINT` (default `runs/shops/last.pt`), `DUNGEON_DEMO_DEVICE`
(default `cpu`, which is as fast as `cuda` for one game at a time), or
`GRADIO_SERVER_PORT` (default `7860`) to override defaults.

Run the demo checks with:

```
demo/.venv/Scripts/python.exe demo/test_demo.py
demo/.venv/Scripts/python.exe demo/test_hosted.py
node demo/board/test_rules.mjs
```

### Hosting

To assemble a self-contained Hugging Face ZeroGPU Space folder in `build/space`
(using `runs/shops/last.pt` by default, stripped to weights and config only):

```
demo/.venv/Scripts/python.exe demo/make_space.py
```

Pass `--checkpoint <path>` to export a different checkpoint. In hosted mode
(`SPACES_ZERO_GPU=true` or `DUNGEON_DEMO_HOSTED=1`), the quick agent stays on
CPU, look-ahead runs through a Gradio event on tiny through large dungeons, and
`demo/build_engine.py` compiles `build/libdungeon_env.so` automatically on Linux.

## Tile legend

| Visual | Meaning |
| --- | --- |
| Cyan disc | Adventurer |
| Orange door (`EXIT` at 48 px+) | Exit |
| Violet market stall (`SHOP` at 48 px+, dimmed when sold out) | Shop (buy time or health for gold) |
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
  A potion entered at or above `maxHealth` is used up for nothing.
- Potions and springs heal only when below `maxHealth` (capped at `maxHealth`) and never lower
  health that is above `maxHealth`. Only shop health purchases may exceed `maxHealth`.
- Damage subtracts from actual health, including above `maxHealth`. Health at or below 0 means
  dead (stored as 0).
- The start tile counts as visited and has no contents. The exit has no contents.
- An illegal move (wall, closed direction or finished episode) changes nothing.

Order of events in one move:

1. If illegal, stop with nothing changed.
2. If cost exceeds time left, time left becomes 0, position stays unchanged, and status becomes `Collapsed`. Stop.
3. Pay the time cost and move.
4. If this is the exit, status becomes `Escaped`. Stop. (Arriving with 0 time left succeeds.)
5. If time left is 0, status becomes `Collapsed`. Stop. No tile effects apply.
6. Apply the environment (healing only below `maxHealth` and capped there; damage from actual health), and stop as `Dead` if health reaches 0.
7. If unvisited, mark visited, apply the encounter the same way, stop as `Dead` if health reaches 0, then collect the gold.
8. If no legal move leaves this tile, time left becomes 0 and status becomes `Collapsed`.

Score is `gold + kEscapeBonus` (`gold + 1`) when `status == Status::Escaped`, otherwise 0.

### Shops

A shop sits on an empty floor tile (never the start or exit) and sells limited stock of extra
time and health for gold. Purchases happen only while exploring and standing on the shop tile,
spend no time, and are never automatic: arriving at a shop with 0 time left still collapses
before anything can be bought. Each offer has a starting price, a `priceStep` added after each
unit bought, and a stock limit (up to 8). Health purchases are added in full and may push
`health` above `maxHealth` (even when already at or above `maxHealth`, saturating at `INT_MAX`);
time purchases may push `timeLeft` above `timeLimit`. Spent gold is removed from the final score.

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
`src/sim/LevelGenerator.h`. Optional shops are configured in `ShopConfig` on
`LevelConfig::shops` (disabled by default in `generateLevel`; enabled by
`gameLevelConfig()` for the playable game). Shops use their own seeded random
stream so enabling them leaves the rest of the dungeon unchanged.

To see the layout generator's output as text:

```
build/dungeon_tests --print <seed> [floorFraction stepsPerWalker turnChance]
```

## Learning agents

`src/agent` validates the rules and reward design on tiny 7x7 dungeons
(`floorFraction = 0.5`, seeds 0..99) before introducing neural networks:

- **Reward** (`src/agent/Reward.h`): defines `value(s)` as carried gold while
  `Exploring` and `score(s)` once finished; step reward is `value(after) - value(before)`.
  Without discounting, episode rewards telescope directly to `score(final)`.
- **Exact solver** (`src/agent/ExactSolver.h`): `solveExactly` runs label search
  grouped by `(tile, used-up mask)` with dominance over `(timeLeft, health, gold)`
  and reverse-Dijkstra time-to-exit pruning. `bestScoreBruteForce` is an independent
  memoized check with no pruning or dominance.
- **Tabular Q-learning** (`src/agent/QLearning.h`): exact state keys `(tile,
  timeLeft, health, gold, used-up mask)`, no discounting,
  `learningRate = 1.0`, epsilon decaying linearly from `1.0` to `0.0` over `50000`
  episodes, and backward per-episode updates. Untried moves start at `-gold`, the worst
  possible outcome; starting at 0 made them tie with a known escape, and the player
  wandered off. A Q-table belongs to one dungeon and does not transfer to another.
- **Benchmark** (`src/tools/TinyBenchmark.cpp`): compares Q-learning against the
  exact solver and a uniformly random baseline (100 episodes per level) across the
  tiny seeds in parallel, exiting 0 when at least 95% match the optimum.

```
build/dungeon_tiny_benchmark [levels=100] [episodes=50000]
```

Measured with the default settings. Seeds 0..99 were used for tuning, seeds 100..1099
were not (`dungeon_tiny_benchmark 1100`):

| | Seeds 0..99 | Seeds 100..1099 |
| --- | --- | --- |
| Best possible score reached | 100/100 | 991/1000 |
| Share of the best possible score | 100.0% | 99.8% |

A uniformly random player reaches about 18% of the best possible score. Escaping with
no gold scores `kEscapeBonus` (1), so escaping always beats dying or collapsing (0).

For larger and unseen dungeons, `src/agent` also provides a safe gold-seeking greedy
baseline (`GreedyPlayer`), fixed-shape map-size-independent observations (`Observation`),
a multi-threaded batched environment (`BatchEnv`), and a C shared library (`dungeon_env`)
with a thin Python wrapper (`learn/dungeon_env.py`). Measured with `learn/test_env.py`
at `N = 512`: ~1.83M env steps/sec on `tiny` and ~95k env steps/sec on `full` (80x55).

### Training and evaluation (PPO)

Using `C:/Users/Hector/ml-env/Scripts/python.exe` (PyTorch with CUDA, NumPy):

```
# Tests
C:/Users/Hector/ml-env/Scripts/python.exe learn/test_env.py
C:/Users/Hector/ml-env/Scripts/python.exe learn/test_learn.py

# Train with the default curriculum (tiny -> full)
C:/Users/Hector/ml-env/Scripts/python.exe learn/train.py --name main --total-steps 50000000

# Train with safe-move masking and a fading greedy teacher
C:/Users/Hector/ml-env/Scripts/python.exe learn/train.py --name teacher --safe-mask --teacher-frac 0.03 --teacher-coef 0.1 --teacher-until 0.6 --total-steps 50000000

# Resume an interrupted or finished run
C:/Users/Hector/ml-env/Scripts/python.exe learn/train.py --name main --resume --total-steps 100000000

# Tiny-only sanity run
C:/Users/Hector/ml-env/Scripts/python.exe learn/train.py --name tiny_check --stage-weights 1 0 0 0 0 --eval-stages tiny --total-steps 10000000

# Evaluate a checkpoint (seeds 0..999 are held out for final tests)
C:/Users/Hector/ml-env/Scripts/python.exe learn/evaluate.py runs/main/best.pt --levels 1000
C:/Users/Hector/ml-env/Scripts/python.exe learn/evaluate.py runs/main/best.pt --stages full deadly --levels 1000 --safe-mask
C:/Users/Hector/ml-env/Scripts/python.exe learn/evaluate.py runs/main/best.pt --stages tiny small medium large full --levels 1000 --csv runs/main/eval_final.csv
```

Run outputs (`config.json`, `log.csv`, `eval.csv`, `last.pt`, `best.pt`) are written to
`runs/<name>/` (git-ignored). Quick evaluation during training uses seeds `10000+`,
training uses seeds `1000000+`, and final evaluation uses seeds `0..999`.

#### Results after 50 million steps

One network, 1000 unseen levels per stage (seeds 0..999), always taking the most likely move.
The learning rate was lowered by hand once, at 11 million steps: the run was stopped and
continued with `--resume --lr 1.4e-4 --lr-end 2e-5`, because most updates were stopping early.

| Stage | Network | Greedy player | Network / greedy | Escapes |
| --- | ---: | ---: | ---: | ---: |
| tiny (7x7) | 14.3 | 15.1 | 95% | 98.8% |
| small (12x12) | 43.7 | 48.8 | 89% | 97.3% |
| medium (20x16) | 86.3 | 99.2 | 87% | 96.4% |
| large (40x28) | 218.1 | 256.8 | 85% | 93.6% |
| full (80x55) | 463.1 | 548.7 | 84% | 90.4% |
| *never trained on:* | | | | |
| tight (half the time) | 247.0 | 293.0 | 84% | 90.9% |
| loose (1.6 times the time) | 577.9 | 811.0 | 71% | 87.8% |
| deadly (more monsters and hazards) | 252.4 | 517.2 | 49% | 63.6% |
| huge (120x80) | 636.1 | 833.5 | 76% | 85.9% |

On tiny levels the network reaches 94.1% of the best possible score. It does not beat the
greedy player on average on any stage. Sampling moves (`--sample`) scores higher on eight of
the nine stages, most clearly on loose (657.4) and huge (678.4).

#### Results after a second round with varied conditions

The first network continued for 45 million steps with `--grow-from` and `--vary-conditions`,
which draws the time limit and the share of monsters and hazards anew for every dungeon. Same 1000 levels
per stage. `--safe-mask` only offers moves that leave a verified safe way out in time.

| Stage | Network | With `--safe-mask` | Greedy player | Masked / greedy | Escapes without / with mask |
| --- | ---: | ---: | ---: | ---: | ---: |
| tiny (7x7) | 14.7 | 14.8 | 15.1 | 98% | 99.2% / 100.0% |
| small (12x12) | 45.7 | 46.7 | 48.8 | 96% | 98.0% / 100.0% |
| medium (20x16) | 92.3 | 94.9 | 99.2 | 96% | 97.2% / 100.0% |
| large (40x28) | 242.5 | 252.4 | 256.8 | 98% | 95.5% / 100.0% |
| full (80x55) | 512.0 | 558.5 | 548.7 | 102% | 90.5% / 100.0% |
| tight (half the time) | 277.2 | 303.0 | 293.0 | 103% | 91.4% / 100.0% |
| loose (1.6 times the time) | 668.7 | 736.5 | 811.0 | 91% | 89.3% / 100.0% |
| deadly (more monsters and hazards) | 292.7 | 428.5 | 517.2 | 83% | 64.6% / 100.0% |
| huge (120x80) | 723.1 | 843.0 | 833.5 | 101% | 84.9% / 100.0% |

With the mask the network beats the greedy player on full, tight and huge. The lead on huge
(9.6 points, standard error 5.7) is within the noise. The time limits of tight now fall inside the
training range; loose, deadly and huge remain outside it.

#### Results after a third round with the safe mask and the greedy teacher

The second network continued for 45 million steps with `--vary-conditions --safe-mask
--teacher-frac 0.031 --teacher-coef 0.1 --teacher-until 0.6`. Same 1000 levels per stage,
evaluated with `--safe-mask`. Every level ends in an escape.

| Stage | Network | Greedy player | Difference (standard error) | Network / greedy |
| --- | ---: | ---: | ---: | ---: |
| tiny (7x7) | 15.1 | 15.1 | +0.0 (0.0) | 100% |
| small (12x12) | 49.1 | 48.8 | +0.3 (0.2) | 101% |
| medium (20x16) | 102.2 | 99.2 | +3.0 (0.4) | 103% |
| large (40x28) | 279.5 | 256.8 | +22.7 (1.6) | 109% |
| full (80x55) | 639.8 | 548.7 | +91.1 (3.6) | 117% |
| tight (half the time) | 346.4 | 293.0 | +53.4 (1.7) | 118% |
| loose (1.6 times the time) | 869.1 | 811.0 | +58.1 (6.3) | 107% |
| deadly (more monsters and hazards) | 532.1 | 517.2 | +14.8 (5.1) | 103% |
| huge (120x80) | 966.7 | 833.5 | +133.3 (6.0) | 116% |

On tiny levels the network reaches 99.5% of the best possible score. It has to be used with
`--safe-mask`: without it, it escapes only 20% of full levels, because it was never trained to
stay safe on its own.

#### Destination choice (separate experiment)

A separate experiment lets the network pick a destination (exit, gold tile, or potion tile)
instead of a single move, while the engine walks the fastest verified safe route:

```
# Tests
C:/Users/Hector/ml-env/Scripts/python.exe learn/test_dest.py

# Train DestNet starting from a move-by-move checkpoint
C:/Users/Hector/ml-env/Scripts/python.exe learn/train_dest.py --name dest_run --total-steps 5000000 --vary-conditions --eval-at-start

# Resume a destination-choice run
C:/Users/Hector/ml-env/Scripts/python.exe learn/train_dest.py --name dest_run --resume --total-steps 10000000

# Evaluate a DestNet checkpoint or the destination-level greedy policy
C:/Users/Hector/ml-env/Scripts/python.exe learn/evaluate_dest.py runs/dest_run/best.pt --levels 1000
C:/Users/Hector/ml-env/Scripts/python.exe learn/evaluate_dest.py --policy greedy --levels 1000
```

##### Results of the destination-choice network

Trained for 8 million decisions, starting from the third-round network, with
`train_dest.py --base <third-round checkpoint> --vary-conditions --total-steps 8000000 --lr 4e-4 --lr-end 2e-5`.
Same 1000 levels per stage as above. Every level ends in an escape.

| Stage | Destination choice | Third round | Greedy player | Difference to greedy (standard error) | Destination choice / greedy |
| --- | ---: | ---: | ---: | ---: | ---: |
| tiny (7x7) | 15.2 | 15.1 | 15.1 | +0.1 (0.0) | 100% |
| small (12x12) | 50.1 | 49.1 | 48.8 | +1.3 (0.1) | 103% |
| medium (20x16) | 105.9 | 102.2 | 99.2 | +6.7 (0.4) | 107% |
| large (40x28) | 298.6 | 279.5 | 256.8 | +41.9 (1.2) | 116% |
| full (80x55) | 685.0 | 639.8 | 548.7 | +136.3 (2.5) | 125% |
| tight (half the time) | 359.3 | 346.4 | 293.0 | +66.3 (1.6) | 123% |
| loose (1.6 times the time) | 996.7 | 869.1 | 811.0 | +185.7 (3.6) | 123% |
| deadly (more monsters and hazards) | 647.9 | 532.1 | 517.2 | +130.7 (2.7) | 125% |
| huge (120x80) | 1052.3 | 966.7 | 833.5 | +218.8 (3.8) | 126% |

On tiny levels it reaches 99.8% of the best possible score. It beats the third-round network on
every stage, but tiny is close to a tie. The largest gains are on loose and deadly, which are
outside the training range. The comparison is not at equal training: this network had 8 million
decisions on top of the third-round network's training.

#### Look-ahead search on top of destination choice

Because the rules are known and moves are deterministic, `DestSearch` can run batched Gumbel
AlphaZero tree search on top of a trained `DestNet` checkpoint (no extra training required):

```
# Tests
DUNGEON_ENV_LIB=$PWD/build/next/dungeon_env.dll C:/Users/Hector/ml-env/Scripts/python.exe learn/test_search.py

# Evaluate with look-ahead search (--sims 0 runs plain argmax)
DUNGEON_ENV_LIB=$PWD/build/next/dungeon_env.dll C:/Users/Hector/ml-env/Scripts/python.exe learn/evaluate_search.py runs/dest/step2_dest.pt --stages small large full --levels 1000 --seed-start 0 --sims 32 --top 16 --leaf playout --backup max --games-parallel 256 --num-threads 8 --csv runs/search_eval.csv
```

#### Training on search results

`learn/train_search.py` runs expert iteration (Gumbel AlphaZero style) on top of a `DestNet`
checkpoint, fitting the policy head to the search's improved policy and the value head to the
episode's final return:

```
# Tests
DUNGEON_ENV_LIB=$PWD/build/dungeon_env.dll C:/Users/Hector/ml-env/Scripts/python.exe learn/test_search_train.py

# Train starting from step2_dest.pt
DUNGEON_ENV_LIB=$PWD/build/dungeon_env.dll C:/Users/Hector/ml-env/Scripts/python.exe learn/train_search.py --name search_train --init runs/dest/step2_dest.pt --vary-conditions --sims 32 --top 16 --leaf value --backup mean --gumbel 1.0 --num-games 512 --num-threads 8 --max-nodes 4096

# Resume an interrupted or time-limited run (replay window refills before learning)
DUNGEON_ENV_LIB=$PWD/build/dungeon_env.dll C:/Users/Hector/ml-env/Scripts/python.exe learn/train_search.py --name search_train --vary-conditions --resume
```

#### Shops in learning and evaluation

Nine shop stages mirror the plain stages in the same order with shops enabled (`shop_tiny`,
`shop_small`, `shop_medium`, `shop_large`, `shop_full`, `shop_tight`, `shop_loose`, `shop_deadly`,
`shop_huge`). On the same seed, a shop stage generates the same dungeon plus shops.

- **Training with shops**: pass `--shop-fraction <0..1>` to `learn/train_search.py` to enable shops
  on that fraction of training episodes (when `--vary-conditions` is set, `priceScale` is drawn
  log-uniformly in `[0.4, 2.0]` and the amounts, stock and number of shops vary too, so the shop
  settings can be tuned without training again). `--eval-stages` accepts shop stages; quick eval prints mean
  purchases per game (`buy=`) on shop stages.
- **Shop balance overrides (eval only)**: `learn/evaluate_dest.py` and `learn/evaluate_search.py`
  accept `--shop-set KEY=VALUE [KEY=VALUE ...]` (fields of `ShopOverrides`, e.g. `price_scale`,
  `time_rate_scale`, `health_rate_scale`, `time_amount_fraction`, `health_amount_fraction`,
  `time_stock`, `health_stock`, `floor_per_shop`, `price_growth`, `buying_disabled`) and
  `--no-buying` (keeps shops visible while disabling purchase candidates).
- **Per-level CSV**: `learn/evaluate_dest.py` and `learn/evaluate_search.py` accept
  `--per-level-csv <file>` to write per-level `stage, seed, score, greedy, time_units,
  health_units, gold_spent, damage_taken, final_health, guarded_gold` for paired comparisons (e.g.
  `full` vs `shop_full`). Both scripts also print per-stage shop and survival means when evaluating.
- **Growing old checkpoints**: `build_dest_model_from_checkpoint` automatically grows older
  `DestNet` checkpoints (via `DestNet.grow_from`) when channel or candidate feature names differ
  from the current library, initializing new input channels and candidate features to zero weights.
  `train_search.py --init` may grow an older checkpoint; `train_search.py --resume` requires an
  exact match because of optimizer state.

```
# Evaluate on plain and shop stages with per-level CSV output
DUNGEON_ENV_LIB=$PWD/build/dungeon_env.dll C:/Users/Hector/ml-env/Scripts/python.exe learn/evaluate_dest.py runs/search_train/step3_dest.pt --stages full shop_full --levels 200 --per-level-csv runs/paired.csv

# Train with shops enabled on 70% of episodes
DUNGEON_ENV_LIB=$PWD/build/dungeon_env.dll C:/Users/Hector/ml-env/Scripts/python.exe learn/train_search.py --name shop_run --init runs/search_train/step3_dest.pt --vary-conditions --shop-fraction 0.7 --eval-stages full shop_full
```

##### Shop balance

The default shop settings were chosen so that a strong player buys in most full-size dungeons but
not all, and ends with about 5% more gold on average. Each shop sells up to 2 time packs of 40% of
the fastest safe time to the exit, for 0.2 to 0.8 gold per unit of time, and up to 2 health packs of
40% of `maxHealth`, for 0.125 to 0.375 gold per point. Each price rises by a quarter per pack
bought. Time prices differ widely between shops on purpose, so some shops are bargains and some
are best skipped.

The agent was trained for 10 hours (5.0 million choices) from the network below, with shops in 70%
of dungeons and widely varied prices. Prices were picked on practice levels (seeds from 10,000).
The table uses levels kept out of that choice (seeds from 0): the same dungeons with and without
shops, "+-" is one standard error.

| Stage | Alone: gain | Alone: buys in | Levels | With search: gain | With search: buys in | Levels |
|---|---|---|---|---|---|---|
| small | +0.3% +- 0.1 | 2% | 1,000 | | | |
| medium | +0.1% +- 0.2 | 4% | 1,000 | +0.1% +- 0.1 | 4% | 300 |
| large | +0.5% +- 0.2 | 34% | 1,000 | +0.9% +- 0.2 | 35% | 300 |
| full | +2.5% +- 0.2 | 78% | 1,000 | +4.7% +- 0.4 | 81% | 200 |
| tight | +9.0% +- 0.4 | 72% | 1,000 | +14.7% +- 0.7 | 88% | 300 |
| deadly | +2.0% +- 0.3 | 68% | 1,000 | +4.0% +- 0.5 | 73% | 100 |
| loose | +0.6% +- 0.2 | 83% | 1,000 | +2.0% +- 0.3 | 80% | 100 |
| huge | +8.3% +- 0.7 | 93% | 200 | | | |

- Shops that are visible but closed (`--no-buying`) changed the average score by at most 0.3%, so the
  gains come from buying.
- Shops matter most when time is short and hardly at all on small maps, where the time limit
  already allows nearly all the gold to be collected.
- Health is a side purchase: 22% of full-size dungeons with search. Its price is not the reason.
  On 300 full-size practice dungeons, starting with 8 extra health for free raised the
  score by less than 1% (without search).
- On full-size dungeons with search, shops raised damage taken from 101 to 119 and gold collected
  from monster tiles or damaging tiles from 102 to 117, while health left at the exit stayed at 9.
  So the extra resources are spent on guarded gold.
- On dungeons without shops the new network scores as well as or better than the old one on every
  stage above (full: 702.8 against 693.2, 1,000 levels, no search).

##### Results of look-ahead search and of training on it

The network was trained for 10 hours (5.7 million destination choices) on what the search found,
starting from the destination-choice network. The table compares both networks, each playing alone
and with search. Scores are total score as a percentage of the greedy player's on the same unseen
levels (seeds from 0). Search uses 4 look-aheads per choice (`--sims 4 --top 4 --leaf playout
--backup max`), a setting picked on separate practice levels.

| Stage | Levels | Old network | Old + search | New network | New + search |
|---|---|---|---|---|---|
| tiny | 1,000 | 100.4% | 100.7% | 99.8% | 100.7% |
| small | 1,000 | 102.6% | 104.0% | 102.8% | 104.0% |
| medium | 1,000 | 106.7% | 110.3% | 107.9% | 110.8% |
| large | 1,000 | 116.3% | 124.7% | 120.4% | 127.3% |
| full | 200 | 124.8% | 136.8% | 131.5% | 141.1% |
| tight (half the time) | 200 | 121.5% | 133.3% | 128.3% | 137.7% |
| deadly (never trained) | 200 | 125.0% | 140.0% | 133.5% | 146.3% |
| loose (never trained) | 200 | 121.2% | 131.8% | 126.8% | 135.8% |
| huge (never trained) | 200 | 124.5% | 138.6% | 131.2% | 143.3% |

- Every run escaped alive. On tiny levels, where the exact solver gives the best possible score,
  both networks with search matched its total over the 1,000 levels.
- On small levels, training made no difference once search was used (50.78 before, 50.74 after).
- Playing alone, the new network was slightly worse than the old one on tiny levels (99.1% of the
  best possible score, down from 99.8%).
- Thinking time per choice, one game at a time on an RTX 5080, measured with the old network
  (the network trained with shops takes the same time, but 1.7 s on full with shops):
  about 0.01 s without search; with search 0.02 s on tiny, 0.07 s on small, 0.14 s on medium,
  0.42 s on large and tight, and 0.9 s on full and deadly. Loose and huge were not timed.

## Layout

- `src/world`: the tile grid, deterministic RNG and cave generator
- `src/sim`: headless rules, safe route search and level generator (no raylib)
- `src/agent`: reward shaping, exact solver, tabular Q-learning, greedy player, observations, stages, batched env, and C API (`dungeon_env`)
- `src/tools`: command-line benchmark executable (`dungeon_tiny_benchmark`)
- `src/render`: theme colors, font loading, shape icons, map view, and side panel/HUD
- `src/game`: input handling, game state, and window loop
- `learn`: Python `ctypes` wrapper (`dungeon_env.py`), `DungeonNet` (`model.py`), PPO (`ppo.py`), training CLI (`train.py`), evaluator (`evaluate.py`), tests (`test_env.py`, `test_learn.py`), and search-based training (`dest_search.py`, `train_search.py`, `test_search_train.py`)
- `demo`: Gradio web demo (`app.py`, `engine.py`, `runner.py`, `test_demo.py`) and browser board (`board/`)
- `tests`: checks that run without a window (`dungeon_tests`, `agent_tests`, `env_tests`)
