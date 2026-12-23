// Headless checks for generation, rules, safe routing, and level generation.
// To print a dungeon as text instead, for tuning the generator:
//   dungeon_tests --print <seed> [floorFraction stepsPerWalker turnChance]
#include "sim/Level.h"
#include "sim/LevelGenerator.h"
#include "sim/SafeRoute.h"
#include "world/RandomWalkGenerator.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAILED: " << message << '\n';
    }
}

template <typename Fn>
void checkInvalid(Fn&& fn, const std::string& message) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, message);
}

std::string toText(const Dungeon& d) {
    std::string text;
    for (int y = 0; y < d.height(); ++y) {
        for (int x = 0; x < d.width(); ++x) {
            const Position p{x, y};
            const Tile t = d.at(p);
            text += p == d.spawn() ? '@' : t == Tile::Wall ? '#' : t == Tile::Floor ? '.' : ' ';
        }
        text += '\n';
    }
    return text;
}

int countFloor(const Dungeon& d) {
    int count = 0;
    for (int y = 0; y < d.height(); ++y) {
        for (int x = 0; x < d.width(); ++x) {
            count += d.isWalkable({x, y});
        }
    }
    return count;
}

// Counts the floor reachable on foot from the spawn point.
int countReachable(const Dungeon& d) {
    std::vector<bool> seen(static_cast<std::size_t>(d.width()) * d.height());
    std::vector<Position> pending{d.spawn()};
    seen[static_cast<std::size_t>(d.spawn().y) * d.width() + d.spawn().x] = true;
    int count = 0;
    while (!pending.empty()) {
        const Position p = pending.back();
        pending.pop_back();
        ++count;
        for (const Direction dir : kAllDirections) {
            const Position n = neighbor(p, dir);
            if (!d.isWalkable(n)) continue;
            const std::size_t i = static_cast<std::size_t>(n.y) * d.width() + n.x;
            if (!seen[i]) {
                seen[i] = true;
                pending.push_back(n);
            }
        }
    }
    return count;
}

void checkDungeon(std::uint64_t seed, const RandomWalkConfig& config) {
    const std::string name = "seed " + std::to_string(seed) + " at " +
                             std::to_string(config.width) + "x" + std::to_string(config.height);
    const Dungeon d = generateRandomWalkDungeon(seed, config);
    const int floor = countFloor(d);
    const int interior = (config.width - 2) * (config.height - 2);

    check(d.isWalkable(d.spawn()), name + ": spawn is floor");
    check(floor == static_cast<int>(interior * config.floorFraction) + 1, name + ": floor amount");
    check(countReachable(d) == floor, name + ": all floor is reachable");

    bool enclosed = true;
    for (int y = 0; y < d.height(); ++y) {
        for (int x = 0; x < d.width(); ++x) {
            if (!d.isWalkable({x, y})) continue;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    enclosed = enclosed && d.at({x + dx, y + dy}) != Tile::Nothing;
                }
            }
        }
    }
    check(enclosed, name + ": floor is enclosed by walls");
}

bool levelsEqual(const Level& a, const Level& b) {
    const Dungeon& da = a.dungeon();
    const Dungeon& db = b.dungeon();
    if (da.width() != db.width() || da.height() != db.height()) return false;
    if (a.start() != b.start() || a.exit() != b.exit()) return false;
    if (a.maxHealth() != b.maxHealth() || a.timeLimit() != b.timeLimit()) return false;

    for (int y = 0; y < da.height(); ++y) {
        for (int x = 0; x < da.width(); ++x) {
            const Position p{x, y};
            if (da.at(p) != db.at(p)) return false;
            if (a.contents(p) != b.contents(p)) return false;
            for (const Direction d : kAllDirections) {
                if (a.travelTime(p, d) != b.travelTime(p, d)) return false;
            }
        }
    }
    return true;
}

Level makeCorridor(int length, Position start = {0, 0}) {
    Dungeon d(length, 1);
    for (int x = 0; x < length; ++x) d.set({x, 0}, Tile::Floor);
    d.setSpawn(start);
    Level level(std::move(d));
    level.setMaxHealth(10);
    level.setTimeLimit(50);
    return level;
}

void testLevelRules() {
    // Environment repeats; encounter and gold happen once; potion is consumed even at full health.
    {
        Level level = makeCorridor(3);
        level.setExit({2, 0});
        level.setContents({1, 0}, TileContents{-2, 4, 7});
        State s = level.initialState();
        check(s.visited[level.index({0, 0})], "start counts as visited");
        check(level.contents({0, 0}) == TileContents{}, "start has empty contents");

        check(level.step(s, Direction::Right), "first entry succeeds");
        check(s.health == 10 && s.gold == 7, "hazard then capped potion and gold on first entry");
        check(s.visited[level.index({1, 0})], "tile marked visited");

        check(level.step(s, Direction::Left), "return to start");
        check(s.health == 10 && s.gold == 7, "start applies no effects");

        check(level.step(s, Direction::Right), "re-enter tile");
        check(s.health == 8 && s.gold == 7, "environment repeats; encounter and gold do not");

        // Spring also repeats and caps at maxHealth.
        Level springLevel = makeCorridor(3);
        springLevel.setExit({2, 0});
        springLevel.setContents({1, 0}, TileContents{5, -7, 0});
        State ss = springLevel.initialState();
        check(springLevel.step(ss, Direction::Right), "enter spring+monster");
        check(ss.health == 3, "spring capped before monster hits");
        check(springLevel.step(ss, Direction::Left), "leave spring+monster");
        check(springLevel.step(ss, Direction::Right), "re-enter spring+monster");
        check(ss.health == 8, "spring heals again; monster is gone");

        // Potion used up even when entering at full health.
        Level potionLevel = makeCorridor(4);
        potionLevel.setExit({3, 0});
        potionLevel.setContents({1, 0}, TileContents{0, 6, 0});
        potionLevel.setContents({2, 0}, TileContents{0, -6, 0});
        State sp = potionLevel.initialState();
        potionLevel.step(sp, Direction::Right);
        check(sp.health == 10, "potion caps at maxHealth");
        potionLevel.step(sp, Direction::Right);
        check(sp.health == 4, "monster drops health");
        potionLevel.step(sp, Direction::Left);
        check(sp.health == 4, "used potion does not heal on revisit");
    }

    // Death by environment does not apply encounter or collect gold.
    {
        Level level = makeCorridor(3);
        level.setExit({2, 0});
        level.setContents({1, 0}, TileContents{-10, 5, 9});
        State s = level.initialState();
        check(level.step(s, Direction::Right), "fatal environment step is legal");
        check(s.status == Status::Dead && s.health == 0 && s.gold == 0,
              "death by environment clamps HP to 0 and skips gold/encounter");
        check(score(s) == 0, "score is 0 when dead");
        check(level.legalMoves(s).empty(), "no legal moves after death");
        const State after = s;
        check(!level.step(s, Direction::Left) && s == after, "step after death changes nothing");
    }

    // Death by encounter clamps HP to 0 and does not collect gold on that tile.
    {
        Level level = makeCorridor(3);
        level.setExit({2, 0});
        level.setContents({1, 0}, TileContents{-2, -8, 12});
        State s = level.initialState();
        check(level.step(s, Direction::Right), "fatal encounter step is legal");
        check(s.status == Status::Dead && s.health == 0 && s.gold == 0,
              "death by encounter clamps HP to 0 and skips gold");
        check(score(s) == 0, "score is 0 after encounter death");
    }

    // Asymmetric cost and one-way passage.
    {
        Level level = makeCorridor(3);
        level.setExit({2, 0});
        level.setTravelTime({0, 0}, Direction::Right, 4);
        level.setTravelTime({1, 0}, Direction::Left, 2);
        level.setTravelTime({2, 0}, Direction::Left, kImpassable);
        State s = level.initialState();
        check(level.step(s, Direction::Right), "move right cost 4");
        check(s.timeLeft == 46, "asymmetric forward cost applied");
        check(level.step(s, Direction::Left), "move left cost 2");
        check(s.timeLeft == 44, "asymmetric return cost applied");
        check(level.travelTime({1, 0}, Direction::Right) == 1, "one-way stays open forward");
        check(level.travelTime({2, 0}, Direction::Left) == kImpassable,
              "one-way blocks reverse direction only");

        // Verify blocked one-way move changes nothing.
        Level trap = makeCorridor(3, {1, 0});
        trap.setExit({2, 0});
        trap.setTravelTime({1, 0}, Direction::Left, kImpassable);
        State st = trap.initialState();
        const auto moves = trap.legalMoves(st);
        check(moves.size() == 1 && moves[0] == Direction::Right,
              "legalMoves omits closed one-way direction");
        const State before = st;
        check(!trap.step(st, Direction::Left) && st == before,
              "closed one-way move is illegal and changes nothing");
    }

    // Illegal moves (wall, empty space) change nothing.
    {
        Dungeon d(5, 5);
        d.set({2, 2}, Tile::Floor);
        d.set({3, 2}, Tile::Floor);
        d.set({1, 2}, Tile::Wall);
        d.setSpawn({2, 2});
        Level level(std::move(d));
        level.setExit({3, 2});
        level.setMaxHealth(10);
        level.setTimeLimit(10);
        State s = level.initialState();
        const State before = s;
        check(!level.step(s, Direction::Left) && s == before, "wall blocks and changes nothing");
        check(!level.step(s, Direction::Up) && s == before, "empty space blocks and changes nothing");
    }

    // Collapse in transit (cost > timeLeft).
    {
        Level level = makeCorridor(3);
        level.setExit({2, 0});
        level.setTimeLimit(3);
        level.setTravelTime({0, 0}, Direction::Right, 5);
        State s = level.initialState();
        check(level.step(s, Direction::Right), "move costing more than timeLeft is legal");
        check(s.status == Status::Collapsed && s.timeLeft == 0 && s.position == Position{0, 0},
              "collapse in transit sets timeLeft 0 and leaves position unchanged");
        check(score(s) == 0 && level.legalMoves(s).empty(),
              "collapse in transit scores 0 and leaves no legal moves");
    }

    // Collapse on arrival at 0 away from the exit: no tile effects applied.
    {
        Level level = makeCorridor(3);
        level.setExit({2, 0});
        level.setTimeLimit(3);
        level.setTravelTime({0, 0}, Direction::Right, 3);
        level.setContents({1, 0}, TileContents{-5, -5, 9});
        State s = level.initialState();
        check(level.step(s, Direction::Right), "move arriving at 0 away from exit");
        check(s.status == Status::Collapsed && s.timeLeft == 0 && s.position == Position{1, 0},
              "arriving at 0 away from exit collapses");
        check(s.health == 10 && s.gold == 0 && !s.visited[level.index({1, 0})],
              "no tile effects applied on collapse arrival");
        check(score(s) == 0 && level.legalMoves(s).empty(),
              "collapse on arrival scores 0 and ends episode");
    }

    // Escape at exactly 0 time left succeeds and scores carried gold.
    {
        Level level = makeCorridor(3);
        level.setExit({2, 0});
        level.setTimeLimit(4);
        level.setTravelTime({0, 0}, Direction::Right, 2);
        level.setTravelTime({1, 0}, Direction::Right, 2);
        level.setContents({1, 0}, TileContents{0, 0, 15});
        State s = level.initialState();
        check(level.step(s, Direction::Right) && s.gold == 15, "collect gold before exit");
        check(score(s) == 0, "score is 0 while still exploring");
        check(level.step(s, Direction::Right), "step onto exit at timeLeft 0");
        check(s.status == Status::Escaped && s.timeLeft == 0 && s.position == Position{2, 0},
              "escape at exactly 0 succeeds");
        check(score(s) == 15 + kEscapeBonus, "score equals carried gold + escape bonus");
        check(level.legalMoves(s).empty(), "no legal moves after escape");
        const State after = s;
        check(!level.step(s, Direction::Left) && s == after, "step after escape changes nothing");
    }

    // Escaping with zero gold still receives the escape bonus.
    {
        Level level = makeCorridor(2);
        level.setExit({1, 0});
        State s = level.initialState();
        check(level.step(s, Direction::Right), "move straight to exit");
        check(s.status == Status::Escaped && s.gold == 0, "escaped with zero gold");
        check(score(s) == kEscapeBonus && kEscapeBonus == 1,
              "escaping with 0 gold scores kEscapeBonus (1)");
    }

    // Stuck on a tile with no legal moves: tile effects apply first, then timeLeft=0 and Collapsed.
    {
        Level level = makeCorridor(3);
        level.setExit({2, 0});
        level.setTravelTime({1, 0}, Direction::Left, kImpassable);
        level.setTravelTime({1, 0}, Direction::Right, kImpassable);
        level.setContents({1, 0}, TileContents{-2, 0, 11});
        State s = level.initialState();
        check(level.step(s, Direction::Right), "step onto trapped tile is legal");
        check(s.position == Position{1, 0}, "adventurer moved onto trapped tile");
        check(s.health == 8 && s.gold == 11 && s.visited[level.index({1, 0})],
              "tile effects apply before stuck collapse");
        check(s.timeLeft == 0 && s.status == Status::Collapsed,
              "stuck tile sets timeLeft to 0 and status to Collapsed");
        check(score(s) == 0 && level.legalMoves(s).empty(),
              "stuck collapse scores 0 and leaves no legal moves");
    }

    // Dying on a stuck tile stays Dead (not overwritten by Collapsed).
    {
        Level level = makeCorridor(3);
        level.setExit({2, 0});
        level.setTravelTime({1, 0}, Direction::Left, kImpassable);
        level.setTravelTime({1, 0}, Direction::Right, kImpassable);
        level.setContents({1, 0}, TileContents{-10, 0, 11});
        State s = level.initialState();
        check(level.step(s, Direction::Right), "fatal step onto trapped tile is legal");
        check(s.status == Status::Dead && s.health == 0 && s.gold == 0,
              "fatal trapped tile stays Dead without collecting gold");
        check(score(s) == 0, "score is 0 when dead on trapped tile");
    }
}

void testSafeRoute() {
    // Shortest route is deadly; longer route is safe.
    {
        Dungeon d(5, 3);
        for (int x = 0; x < 5; ++x) d.set({x, 0}, Tile::Floor);
        d.set({0, 1}, Tile::Floor);
        d.set({4, 1}, Tile::Floor);
        for (int x = 0; x < 5; ++x) d.set({x, 2}, Tile::Floor);
        d.setSpawn({0, 1});
        Level level(std::move(d));
        level.setExit({4, 1});
        level.setMaxHealth(10);
        level.setTimeLimit(50);

        // Top route is fast (cost 1 each) but has a fatal monster.
        level.setContents({2, 0}, TileContents{0, -10, 0});
        // Bottom route is slower (cost 3 on middle tile) but safe.
        level.setTravelTime({2, 2}, Direction::Right, 3);

        const auto route = fastestSafeRoute(level);
        check(route.has_value(), "safe route exists around deadly shortcut");
        if (route) {
            State s = level.initialState();
            for (const Direction dir : *route) {
                check(level.step(s, dir), "safe route step is legal");
            }
            check(s.status == Status::Escaped, "replaying safe route escapes");
            check(s.timeLeft == 42, "safe route uses slower path of cost 8");
        }
        const auto arrivals = safeArrivalTimes(level);
        check(arrivals[level.index({4, 1})] == 8, "earliest safe arrival takes slower safe route");
    }

    // Clamp-sensitive case: spring + monster looks survivable without clamping, but kills.
    {
        Dungeon d(5, 3);
        for (int x = 0; x < 5; ++x) d.set({x, 0}, Tile::Floor);
        d.set({0, 1}, Tile::Floor);
        d.set({4, 1}, Tile::Floor);
        for (int x = 0; x < 5; ++x) d.set({x, 2}, Tile::Floor);
        d.setSpawn({0, 1});
        Level level(std::move(d));
        level.setExit({4, 1});
        level.setMaxHealth(10);
        level.setTimeLimit(50);

        // At 10 HP, +5 spring clamps to 10, then -10 monster kills.
        level.setContents({2, 0}, TileContents{5, -10, 0});
        level.setTravelTime({2, 2}, Direction::Right, 2);

        const auto route = fastestSafeRoute(level);
        check(route.has_value(), "safe route avoids clamping-fatal spring+monster");
        if (route) {
            State s = level.initialState();
            for (const Direction dir : *route) {
                check(level.step(s, dir), "clamp-safe route step is legal");
            }
            check(s.status == Status::Escaped, "replaying clamp-safe route escapes");
            check(s.timeLeft == 43, "clamp-safe route uses bottom path of cost 7");
        }
    }

    // No safe route exists.
    {
        Level level = makeCorridor(3);
        level.setExit({2, 0});
        level.setContents({1, 0}, TileContents{-10, 0, 0});
        check(!fastestSafeRoute(level).has_value(), "no safe route when only path is fatal");
        check(!safeArrivalTimes(level)[level.index({2, 0})].has_value(),
              "exit arrival time is nullopt when unreachable safely");
    }
}

void checkGeneratedLevel(std::uint64_t seed, const LevelConfig& config) {
    const std::string name = "level seed " + std::to_string(seed) + " at " +
                             std::to_string(config.layout.width) + "x" +
                             std::to_string(config.layout.height);
    const Level level = generateLevel(seed, config);
    const Level copy = generateLevel(seed, config);
    check(levelsEqual(level, copy), name + ": same seed gives identical level");
    check(level.dungeon().isWalkable(level.exit()), name + ": exit is floor");
    check(level.exit() != level.start(), name + ": exit differs from start");

    const auto route = fastestSafeRoute(level);
    check(route.has_value(), name + ": fastestSafeRoute exists");
    if (!route) return;

    State s = level.initialState();
    for (const Direction dir : *route) {
        check(level.step(s, dir), name + ": route step is legal");
    }
    check(s.status == Status::Escaped, name + ": replaying fastestSafeRoute escapes");
    const int travelCost = level.timeLimit() - s.timeLeft;
    const int expectedLimit =
        static_cast<int>(std::ceil(static_cast<double>(travelCost) * config.timeSlack));
    check(level.timeLimit() == expectedLimit, name + ": timeLimit matches ceil(T * timeSlack)");
}

void testInvalidConfigsAndSetters() {
    checkInvalid(
        [] {
            RandomWalkConfig config;
            config.floorFraction = 1.5;
            generateRandomWalkDungeon(1, config);
        },
        "impossible floor fraction is rejected");

    checkInvalid(
        [] {
            LevelConfig c;
            c.maxHealth = 0;
            generateLevel(1, c);
        },
        "maxHealth 0 rejected");
    checkInvalid(
        [] {
            LevelConfig c;
            c.minTravelTime = 0;
            generateLevel(1, c);
        },
        "minTravelTime 0 rejected");
    checkInvalid(
        [] {
            LevelConfig c;
            c.minTravelTime = 5;
            c.maxTravelTime = 3;
            generateLevel(1, c);
        },
        "inverted travel time range rejected");
    checkInvalid(
        [] {
            LevelConfig c;
            c.oneWayChance = 1.1;
            generateLevel(1, c);
        },
        "oneWayChance > 1 rejected");
    checkInvalid(
        [] {
            LevelConfig c;
            c.hazardChance = 0.7;
            c.springChance = 0.4;
            generateLevel(1, c);
        },
        "hazard + spring > 1 rejected");
    checkInvalid(
        [] {
            LevelConfig c;
            c.monsterChance = 0.6;
            c.potionChance = 0.5;
            generateLevel(1, c);
        },
        "monster + potion > 1 rejected");
    checkInvalid(
        [] {
            LevelConfig c;
            c.minEnvironment = 0;
            generateLevel(1, c);
        },
        "minEnvironment 0 rejected");
    checkInvalid(
        [] {
            LevelConfig c;
            c.minEncounter = 4;
            c.maxEncounter = 2;
            generateLevel(1, c);
        },
        "inverted encounter range rejected");
    checkInvalid(
        [] {
            LevelConfig c;
            c.goldChance = -0.1;
            generateLevel(1, c);
        },
        "negative goldChance rejected");
    checkInvalid(
        [] {
            LevelConfig c;
            c.minGold = 0;
            generateLevel(1, c);
        },
        "minGold 0 rejected");
    checkInvalid(
        [] {
            LevelConfig c;
            c.timeSlack = 0.9;
            generateLevel(1, c);
        },
        "timeSlack < 1 rejected");

    // Setters validation.
    Dungeon d(4, 2);
    d.set({0, 0}, Tile::Floor);
    d.set({1, 0}, Tile::Floor);
    d.set({2, 0}, Tile::Wall);
    d.setSpawn({0, 0});
    Level level(std::move(d));
    level.setContents({1, 0}, TileContents{-1, -2, 3});
    level.setExit({1, 0});
    check(level.contents({1, 0}) == TileContents{}, "setExit clears contents");

    checkInvalid([&] { level.setContents({2, 0}, {}); }, "contents on wall rejected");
    checkInvalid([&] { level.setContents({3, 1}, {}); }, "contents on nothing rejected");
    checkInvalid([&] { level.setContents({0, 0}, {0, 0, 1}); }, "non-empty contents on start rejected");
    checkInvalid([&] { level.setContents({1, 0}, {1, 0, 0}); }, "non-empty contents on exit rejected");
    checkInvalid([&] { level.setContents({1, 0}, {0, 0, -1}); }, "negative gold rejected");
    checkInvalid([&] { level.setTravelTime({0, 0}, Direction::Down, 1); },
                 "travel time to non-floor rejected");
    checkInvalid([&] { level.setTravelTime({2, 0}, Direction::Left, 1); },
                 "travel time from wall rejected");
    checkInvalid([&] { level.setTravelTime({0, 0}, Direction::Right, 0); },
                 "travel time 0 rejected");
    checkInvalid([&] { level.setExit({2, 0}); }, "exit on wall rejected");
    checkInvalid([&] { level.setExit({0, 0}); }, "exit on start rejected");
    checkInvalid([&] { level.setMaxHealth(0); }, "maxHealth 0 setter rejected");
    checkInvalid([&] { level.setTimeLimit(0); }, "timeLimit 0 setter rejected");
    level.setContents({0, 0}, {});  // empty on start is allowed
}

}  // namespace

int main(int argc, char** argv) {
    if ((argc == 3 || argc == 6) && std::string(argv[1]) == "--print") {
        RandomWalkConfig config;
        if (argc == 6) {
            config.floorFraction = std::stod(argv[3]);
            config.stepsPerWalker = std::stoi(argv[4]);
            config.turnChance = std::stod(argv[5]);
        }
        std::cout << toText(generateRandomWalkDungeon(std::stoull(argv[2]), config));
        return 0;
    }

    RandomWalkConfig large;
    large.width = 160;
    large.height = 110;
    RandomWalkConfig tiny;
    tiny.width = 5;
    tiny.height = 5;

    LevelConfig defaultLevel;
    LevelConfig tinyLevel;
    tinyLevel.layout = tiny;

    for (std::uint64_t seed = 0; seed < 200; ++seed) {
        checkDungeon(seed, {});
        checkDungeon(seed, large);
        checkDungeon(seed, tiny);
        checkGeneratedLevel(seed, defaultLevel);
        checkGeneratedLevel(seed, tinyLevel);
    }

    check(toText(generateRandomWalkDungeon(7)) == toText(generateRandomWalkDungeon(7)),
          "same seed gives the same dungeon");
    check(toText(generateRandomWalkDungeon(7)) != toText(generateRandomWalkDungeon(8)),
          "different seeds give different dungeons");
    check(!levelsEqual(generateLevel(7), generateLevel(8)),
          "different seeds give different levels");

    testLevelRules();
    testSafeRoute();
    testInvalidConfigsAndSetters();

    if (failures == 0) std::cout << "All tests passed\n";
    return failures == 0 ? 0 : 1;
}
