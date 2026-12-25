// Headless checks for generation, rules, safe routing, and level generation.
// To print a dungeon as text instead, for tuning the generator:
//   dungeon_tests --print <seed> [floorFraction stepsPerWalker turnChance]
#include "sim/Level.h"
#include "sim/LevelGenerator.h"
#include "sim/SafeRoute.h"
#include "world/RandomWalkGenerator.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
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

std::vector<std::int64_t> minTimeToExitForTest(const Level& level) {
    const Dungeon& dungeon = level.dungeon();
    const int width = dungeon.width();
    const std::size_t tileCount = static_cast<std::size_t>(width) * dungeon.height();
    constexpr std::int64_t kInf = std::numeric_limits<std::int64_t>::max();
    std::vector<std::int64_t> dist(tileCount, kInf);
    if (!dungeon.isWalkable(level.exit())) return dist;

    auto opposite = [](Direction d) {
        switch (d) {
            case Direction::Up: return Direction::Down;
            case Direction::Down: return Direction::Up;
            case Direction::Left: return Direction::Right;
            case Direction::Right: return Direction::Left;
        }
        return d;
    };

    const std::size_t exitIdx = level.index(level.exit());
    dist[exitIdx] = 0;
    struct Node {
        std::int64_t time;
        std::size_t idx;
    };
    struct Worse {
        bool operator()(const Node& a, const Node& b) const { return a.time > b.time; }
    };
    std::priority_queue<Node, std::vector<Node>, Worse> q;
    q.push({0, exitIdx});
    while (!q.empty()) {
        const Node cur = q.top();
        q.pop();
        if (cur.time != dist[cur.idx]) continue;
        const Position to{static_cast<int>(cur.idx % width), static_cast<int>(cur.idx / width)};
        for (const Direction d : kAllDirections) {
            const Position from = neighbor(to, d);
            if (!dungeon.isWalkable(from)) continue;
            const int cost = level.travelTime(from, opposite(d));
            if (cost == kImpassable) continue;
            const std::size_t fromIdx = level.index(from);
            const std::int64_t cand = cur.time + cost;
            if (cand < dist[fromIdx]) {
                dist[fromIdx] = cand;
                q.push({cand, fromIdx});
            }
        }
    }
    return dist;
}

Shop makeTestShop(Position pos, ShopOffer timeOffer = {5, 3, 2, 2},
                  ShopOffer healthOffer = {4, 4, 1, 2}) {
    Shop s;
    s.position = pos;
    s.offers[static_cast<std::size_t>(ShopItem::Time)] = timeOffer;
    s.offers[static_cast<std::size_t>(ShopItem::Health)] = healthOffer;
    return s;
}

void testShopRules() {
    // addShop validation.
    {
        Dungeon d(6, 3);
        for (int y = 0; y < 3; ++y) {
            for (int x = 0; x < 6; ++x) d.set({x, y}, Tile::Floor);
        }
        d.set({5, 2}, Tile::Wall);
        d.setSpawn({0, 0});
        Level level(std::move(d));
        level.setExit({4, 0});
        level.setMaxHealth(10);
        level.setTimeLimit(50);
        level.setContents({1, 0}, TileContents{0, 0, 5});

        check(level.shopAt({2, 0}) == -1, "empty tile has shopAt -1");
        check(level.shopAt({-1, 0}) == -1, "out of bounds tile has shopAt -1");
        checkInvalid([&] { level.addShop(makeTestShop({5, 2})); }, "shop on wall rejected");
        checkInvalid([&] { level.addShop(makeTestShop({9, 9})); }, "shop out of bounds rejected");
        checkInvalid([&] { level.addShop(makeTestShop({0, 0})); }, "shop on start rejected");
        checkInvalid([&] { level.addShop(makeTestShop({4, 0})); }, "shop on exit rejected");
        checkInvalid([&] { level.addShop(makeTestShop({1, 0})); }, "shop on non-empty tile rejected");

        checkInvalid([&] { level.addShop(makeTestShop({2, 0}, {0, 3, 0, 1}, {0, 0, 0, 0})); },
                     "time amount < 1 rejected");
        checkInvalid([&] { level.addShop(makeTestShop({2, 0}, {5, 0, 0, 1}, {0, 0, 0, 0})); },
                     "time price < 1 rejected");
        checkInvalid([&] { level.addShop(makeTestShop({2, 0}, {5, 3, -1, 1}, {0, 0, 0, 0})); },
                     "time priceStep < 0 rejected");
        checkInvalid([&] { level.addShop(makeTestShop({2, 0}, {0, 0, 0, 0}, {0, 3, 0, 1})); },
                     "health amount < 1 rejected");
        checkInvalid([&] { level.addShop(makeTestShop({2, 0}, {0, 0, 0, 0}, {5, 0, 0, 1})); },
                     "health price < 1 rejected");
        checkInvalid([&] { level.addShop(makeTestShop({2, 0}, {0, 0, 0, 0}, {5, 3, -1, 1})); },
                     "health priceStep < 0 rejected");
        checkInvalid([&] { level.addShop(makeTestShop({2, 0}, {5, 3, 0, -1}, {0, 0, 0, 0})); },
                     "stock < 0 rejected");
        checkInvalid([&] { level.addShop(makeTestShop({2, 0}, {5, 3, 0, 9}, {0, 0, 0, 0})); },
                     "stock > 8 rejected");

        // stock == 0 allows zero/negative amount, price, priceStep.
        level.addShop(makeTestShop({2, 0}, {0, 0, -5, 0}, {4, 3, 1, 8}));
        check(level.shopAt({2, 0}) == 0, "shopAt returns index 0");
        checkInvalid([&] { level.addShop(makeTestShop({2, 0})); }, "duplicate shop tile rejected");
        checkInvalid([&] { level.setContents({2, 0}, {0, 0, 1}); },
                     "non-empty contents on shop rejected");
        checkInvalid([&] { level.setContents({2, 0}, {-1, 0, 0}); },
                     "environment on shop rejected");
        checkInvalid([&] { level.setContents({2, 0}, {0, 2, 0}); },
                     "encounter on shop rejected");
        level.setContents({2, 0}, {});  // empty contents on shop is allowed
        checkInvalid([&] { level.setExit({2, 0}); }, "exit on shop rejected");

        // Max shops = kMaxShops.
        int added = 1;
        for (int y = 0; y < 3 && added < kMaxShops; ++y) {
            for (int x = 0; x < 6 && added < kMaxShops; ++x) {
                const Position p{x, y};
                if (p == level.start() || p == level.exit() || p == Position{1, 0} ||
                    p == Position{5, 2} || level.shopAt(p) >= 0) {
                    continue;
                }
                level.addShop(makeTestShop(p));
                ++added;
            }
        }
        check(static_cast<int>(level.shops().size()) == kMaxShops, "added kMaxShops shops");
        checkInvalid([&] { level.addShop(makeTestShop({4, 2})); }, "more than kMaxShops rejected");
    }

    // Purchase mechanics: price growth, sold out, health above maxHealth, time above limit,
    // no time cost, restart resets stock, score reflects spent gold, refusals leave state unchanged.
    {
        Level level = makeCorridor(5);
        level.setExit({4, 0});
        level.setMaxHealth(10);
        level.setTimeLimit(20);
        level.setContents({1, 0}, TileContents{0, -6, 30});
        level.addShop(makeTestShop({2, 0}, {10, 5, 3, 2}, {7, 4, 0, 2}));

        State s = level.initialState();
        // Not on a shop.
        {
            const State before = s;
            check(!level.canBuy(s, ShopItem::Time), "cannot buy when not on shop");
            check(!level.buy(s, ShopItem::Time) && s == before, "buy off shop changes nothing");
        }

        check(level.step(s, Direction::Right), "collect gold and take damage");
        check(s.health == 4 && s.gold == 30 && s.timeLeft == 19, "arrived before shop");
        check(level.step(s, Direction::Right), "step onto shop");
        check(s.position == Position{2, 0} && s.gold == 30 && s.timeLeft == 18,
              "entering shop is automatic-free and costs 1 move time");

        check(level.nextPrice(s, 0, ShopItem::Time) == 5, "initial time price is 5");
        check(level.buy(s, ShopItem::Time), "buy first time unit");
        check(s.gold == 25 && s.timeLeft == 28 && s.timeLeft > level.timeLimit(),
              "time purchase increases timeLeft above timeLimit with no time cost");
        check(s.purchases[0] == 1, "purchases incremented");
        check(level.nextPrice(s, 0, ShopItem::Time) == 8, "second time price grew by step 3");

        check(level.buy(s, ShopItem::Time), "buy second time unit");
        check(s.gold == 17 && s.timeLeft == 38, "second time purchase applied");
        check(level.nextPrice(s, 0, ShopItem::Time) == 0, "sold out nextPrice is 0");
        {
            const State before = s;
            check(!level.canBuy(s, ShopItem::Time), "sold out cannot buy");
            check(!level.buy(s, ShopItem::Time) && s == before, "sold out buy changes nothing");
        }

        // Health purchase adds in full (may exceed maxHealth); priceStep 0 stays flat.
        check(level.nextPrice(s, 0, ShopItem::Health) == 4, "first health price is 4");
        check(level.buy(s, ShopItem::Health), "buy health unit");
        check(s.gold == 13 && s.health == 11 && s.timeLeft == 38,
              "health purchase exceeds maxHealth and costs no time");
        check(level.nextPrice(s, 0, ShopItem::Health) == 4, "flat priceStep keeps price 4");
        // Second purchase stacks above maxHealth.
        check(level.canBuy(s, ShopItem::Health), "can buy health again above maxHealth");
        check(level.buy(s, ShopItem::Health), "buy second health unit above maxHealth");
        check(s.gold == 9 && s.health == 18 && s.timeLeft == 38,
              "two health purchases stack above maxHealth");
        check(level.nextPrice(s, 0, ShopItem::Health) == 0, "health sold out nextPrice is 0");
        {
            const State before = s;
            check(!level.canBuy(s, ShopItem::Health), "cannot buy sold-out health");
            check(!level.buy(s, ShopItem::Health) && s == before,
                  "buying sold-out health changes nothing");
        }

        // Escape: spent gold is gone from score.
        check(level.step(s, Direction::Right), "leave shop");
        check(level.step(s, Direction::Right), "reach exit");
        check(score(s) == 9 + kEscapeBonus, "score reflects spent gold");
        {
            const State before = s;
            check(!level.canBuy(s, ShopItem::Time), "cannot buy after Escaped");
            check(!level.buy(s, ShopItem::Time) && s == before,
                  "buy after Escaped changes nothing");
        }

        // Restart gives full stock.
        const State restarted = level.initialState();
        check(restarted.purchases[0] == 0 && restarted.purchases[1] == 0,
              "initialState resets shop stock");
        check(level.nextPrice(restarted, 0, ShopItem::Time) == 5,
              "initialState restores initial price");
    }

    // Not enough gold, stock 0, saturation at INT_MAX, and zero time on arrival.
    {
        Level level = makeCorridor(4);
        level.setExit({3, 0});
        level.setMaxHealth(10);
        level.setTimeLimit(5);
        level.setContents({1, 0}, TileContents{0, 0, 4});
        level.addShop(makeTestShop({2, 0}, {std::numeric_limits<int>::max(), 5, 0, 1},
                                   {0, 0, 0, 0}));

        State s = level.initialState();
        level.step(s, Direction::Right);  // gold 4, time 4
        level.step(s, Direction::Right);  // on shop, gold 4, time 3
        {
            const State before = s;
            check(!level.canBuy(s, ShopItem::Time), "insufficient gold rejected");
            check(!level.buy(s, ShopItem::Time) && s == before,
                  "insufficient gold changes nothing");
            check(!level.canBuy(s, ShopItem::Health), "stock 0 item cannot be bought");
            check(!level.buy(s, ShopItem::Health) && s == before,
                  "stock 0 buy changes nothing");
        }
        s.gold = 5;
        check(level.buy(s, ShopItem::Time), "buy huge time unit");
        check(s.timeLeft == std::numeric_limits<int>::max(), "timeLeft saturates at INT_MAX");

        // Zero time on arrival collapses before anything can be bought.
        Level tight = makeCorridor(3);
        tight.setExit({2, 0});
        tight.setTimeLimit(1);
        tight.addShop(makeTestShop({1, 0}, {5, 1, 0, 1}, {0, 0, 0, 0}));
        State ts = tight.initialState();
        ts.gold = 10;
        check(tight.step(ts, Direction::Right), "move onto shop with 0 time left");
        check(ts.status == Status::Collapsed && ts.timeLeft == 0,
              "arriving on shop with 0 time left collapses before buying");
        check(!tight.canBuy(ts, ShopItem::Time), "cannot buy after collapsing on shop");
        check(!tight.buy(ts, ShopItem::Time), "buy fails after collapsing on shop");
    }

    // Over-maxHealth rules: potion/spring above max unchanged, potion still consumed,
    // damage subtracts above max, healing resumes normally once below max, INT_MAX saturation.
    {
        // Corridor: start(0) - shop(1) - potion(2) - spring(3) - monster(4) - potion(5) - exit(6)
        Level level = makeCorridor(7);
        level.setExit({6, 0});
        level.setMaxHealth(10);
        level.setTimeLimit(30);
        level.addShop(makeTestShop({1, 0}, {0, 0, 0, 0}, {6, 2, 0, 2}));
        level.setContents({2, 0}, TileContents{0, 5, 0});    // potion +5
        level.setContents({3, 0}, TileContents{4, 0, 0});    // spring +4
        level.setContents({4, 0}, TileContents{0, -16, 0});  // monster -16
        level.setContents({5, 0}, TileContents{0, 3, 0});    // potion +3

        State s = level.initialState();
        s.gold = 20;
        check(level.step(s, Direction::Right), "step onto shop");
        check(level.canBuy(s, ShopItem::Health), "can buy health at full maxHealth");
        check(level.buy(s, ShopItem::Health), "buy first +6 HP above max");
        check(s.health == 16 && s.gold == 18, "health rose from 10 to 16");
        check(level.buy(s, ShopItem::Health), "buy second +6 HP stacking");
        check(s.health == 22 && s.gold == 16, "two purchases stack to 22");

        // Potion entered above maxHealth is consumed and leaves health at 22.
        check(level.step(s, Direction::Right), "step onto potion above max");
        check(s.health == 22 && s.visited[level.index({2, 0})],
              "potion above maxHealth changes nothing and is marked visited");

        // Spring entered above maxHealth leaves health at 22.
        check(level.step(s, Direction::Right), "step onto spring above max");
        check(s.health == 22, "spring above maxHealth changes nothing");

        // Monster deals damage from actual health above maxHealth: 22 - 16 = 6.
        check(level.step(s, Direction::Right), "step onto monster from above max");
        check(s.health == 6, "damage above maxHealth subtracts from actual health");

        // Back below maxHealth: potion heals normally (6 + 3 = 9).
        check(level.step(s, Direction::Right), "step onto potion below max");
        check(s.health == 9, "potion below maxHealth heals normally");

        // Back onto spring below maxHealth: heals and caps at maxHealth (9 + 4 -> 10).
        check(level.step(s, Direction::Left), "leave potion");
        check(level.step(s, Direction::Left), "re-enter spring below max");
        check(s.health == 10, "spring below maxHealth heals and caps at maxHealth");
    }
    {
        // Verify consumed potion while above maxHealth cannot be reused after dropping below max.
        Level level = makeCorridor(5);
        level.setExit({4, 0});
        level.setMaxHealth(10);
        level.setTimeLimit(30);
        level.addShop(makeTestShop({1, 0}, {0, 0, 0, 0}, {5, 1, 0, 1}));
        level.setContents({2, 0}, TileContents{0, 6, 0});   // potion
        level.setContents({3, 0}, TileContents{0, -8, 0});  // monster: 15 -> 7

        State s = level.initialState();
        s.gold = 10;
        check(level.step(s, Direction::Right), "enter shop");
        check(level.buy(s, ShopItem::Health), "buy to 15 HP");
        check(level.step(s, Direction::Right), "enter potion at 15 HP");
        check(s.health == 15, "potion does not alter 15 HP");
        check(level.step(s, Direction::Right), "enter monster (-8)");
        check(s.health == 7, "15 - 8 = 7");
        check(level.step(s, Direction::Left), "re-enter consumed potion at 7 HP");
        check(s.health == 7, "consumed potion stays used up");
    }
    {
        // Health purchase saturates at INT_MAX.
        Level level = makeCorridor(3);
        level.setExit({2, 0});
        level.setMaxHealth(10);
        level.addShop(makeTestShop({1, 0}, {0, 0, 0, 0},
                                   {std::numeric_limits<int>::max(), 1, 0, 1}));
        State s = level.initialState();
        s.gold = 1;
        check(level.step(s, Direction::Right), "enter shop for huge health");
        check(level.buy(s, ShopItem::Health), "buy huge health unit");
        check(s.health == std::numeric_limits<int>::max(), "health saturates at INT_MAX");

        // At INT_MAX, potion and spring leave health unchanged; damage subtracts cleanly.
        Level post = makeCorridor(4);
        post.setExit({3, 0});
        post.setMaxHealth(10);
        post.setContents({1, 0}, TileContents{5, 5, 0});
        post.setContents({2, 0}, TileContents{-100, 0, 0});
        State ps = post.initialState();
        ps.health = std::numeric_limits<int>::max();
        check(post.step(ps, Direction::Right), "spring+potion at INT_MAX");
        check(ps.health == std::numeric_limits<int>::max(), "INT_MAX unchanged by heals");
        check(post.step(ps, Direction::Right), "damage from INT_MAX");
        check(ps.health == std::numeric_limits<int>::max() - 100, "INT_MAX minus damage");
    }
}

void testShopGenerator() {
    check(gameLevelConfig().shops.enabled, "gameLevelConfig enables shops");
    check(generateLevel(0).shops().empty(), "default generateLevel stays shop-free");

    // Disabled ShopConfig is not validated.
    {
        LevelConfig disabled;
        disabled.shops.enabled = false;
        disabled.shops.floorPerShop = 0;
        disabled.shops.timeStock = 99;
        disabled.shops.priceScale = -1.0;
        const Level lvl = generateLevel(1, disabled);
        check(lvl.shops().empty(), "disabled invalid ShopConfig does not throw");
    }

    // Enabled ShopConfig rejects invalid fields.
    checkInvalid([] { LevelConfig c; c.shops.enabled = true; c.shops.floorPerShop = 0; generateLevel(1, c); }, "floorPerShop 0 rejected");
    checkInvalid([] { LevelConfig c; c.shops.enabled = true; c.shops.timeAmountFraction = 0.0; generateLevel(1, c); }, "timeAmountFraction 0 rejected");
    checkInvalid([] { LevelConfig c; c.shops.enabled = true; c.shops.minTimeRate = -0.1; generateLevel(1, c); }, "negative minTimeRate rejected");
    checkInvalid([] { LevelConfig c; c.shops.enabled = true; c.shops.minTimeRate = 1.0; c.shops.maxTimeRate = 0.5; generateLevel(1, c); }, "inverted time rates rejected");
    checkInvalid([] { LevelConfig c; c.shops.enabled = true; c.shops.timeStock = 9; generateLevel(1, c); }, "timeStock > 8 rejected");
    checkInvalid([] { LevelConfig c; c.shops.enabled = true; c.shops.timeStock = -1; generateLevel(1, c); }, "timeStock < 0 rejected");
    checkInvalid([] { LevelConfig c; c.shops.enabled = true; c.shops.healthAmountFraction = -0.5; generateLevel(1, c); }, "negative healthAmountFraction rejected");
    checkInvalid([] { LevelConfig c; c.shops.enabled = true; c.shops.minHealthRate = 2.0; c.shops.maxHealthRate = 1.0; generateLevel(1, c); }, "inverted health rates rejected");
    checkInvalid([] { LevelConfig c; c.shops.enabled = true; c.shops.healthStock = 9; generateLevel(1, c); }, "healthStock > 8 rejected");
    checkInvalid([] { LevelConfig c; c.shops.enabled = true; c.shops.priceGrowth = -0.1; generateLevel(1, c); }, "negative priceGrowth rejected");
    checkInvalid([] { LevelConfig c; c.shops.enabled = true; c.shops.priceScale = 0.0; generateLevel(1, c); }, "priceScale 0 rejected");

    // 200 seeds over several sizes: dungeon identical with and without shops, determinism,
    // placement rules, prices in range, timeAmount independent of timeSlack.
    LevelConfig defOff;
    LevelConfig defOn = gameLevelConfig();
    LevelConfig medOff;
    medOff.layout.width = 24;
    medOff.layout.height = 18;
    LevelConfig medOn = medOff;
    medOn.shops.enabled = true;
    medOn.shops.floorPerShop = 100;
    LevelConfig tinyOff;
    tinyOff.layout.width = 5;
    tinyOff.layout.height = 5;
    LevelConfig tinyOn = tinyOff;
    tinyOn.shops.enabled = true;

    const std::vector<std::pair<LevelConfig, LevelConfig>> configs{
        {defOff, defOn}, {medOff, medOn}, {tinyOff, tinyOn}};

    bool sawMultipleShops = false;
    for (const auto& [cfgOff, cfgOn] : configs) {
        for (std::uint64_t seed = 0; seed < 200; ++seed) {
            const Level off = generateLevel(seed, cfgOff);
            const Level on = generateLevel(seed, cfgOn);
            const Level on2 = generateLevel(seed, cfgOn);
            const std::string tag = "shops seed " + std::to_string(seed) + " at " +
                                    std::to_string(cfgOff.layout.width) + "x" +
                                    std::to_string(cfgOff.layout.height);

            check(levelsEqual(off, on), tag + ": dungeon identical with and without shops");
            check(on.shops() == on2.shops(), tag + ": shop generation is deterministic");
            check(static_cast<int>(on.shops().size()) <= kMaxShops, tag + ": at most kMaxShops");

            const int floor = countFloor(on.dungeon());
            const int expectedMax = std::clamp(
                static_cast<int>(std::lround(static_cast<double>(floor) / cfgOn.shops.floorPerShop)),
                1, kMaxShops);
            check(static_cast<int>(on.shops().size()) <= expectedMax,
                  tag + ": shop count does not exceed target");
            if (on.shops().size() >= 2) sawMultipleShops = true;

            const auto arrivals = safeArrivalTimes(on);
            const auto minToExit = minTimeToExitForTest(on);
            const int fastestExit = *arrivals[on.index(on.exit())];
            const int expectedTimeAmt = std::max(
                1, static_cast<int>(std::round(cfgOn.shops.timeAmountFraction * fastestExit)));
            const int expectedHpAmt = std::max(
                1, static_cast<int>(std::round(cfgOn.shops.healthAmountFraction * on.maxHealth())));
            const int minTimePrice = std::max(
                1, static_cast<int>(std::round(cfgOn.shops.minTimeRate * cfgOn.shops.priceScale *
                                               expectedTimeAmt)));
            const int maxTimePrice = std::max(
                1, static_cast<int>(std::round(cfgOn.shops.maxTimeRate * cfgOn.shops.priceScale *
                                               expectedTimeAmt)));
            const int minHpPrice = std::max(
                1, static_cast<int>(std::round(cfgOn.shops.minHealthRate * cfgOn.shops.priceScale *
                                               expectedHpAmt)));
            const int maxHpPrice = std::max(
                1, static_cast<int>(std::round(cfgOn.shops.maxHealthRate * cfgOn.shops.priceScale *
                                               expectedHpAmt)));

            for (std::size_t i = 0; i < on.shops().size(); ++i) {
                const Shop& s = on.shops()[i];
                const std::size_t idx = on.index(s.position);
                check(on.dungeon().isWalkable(s.position), tag + ": shop on floor");
                check(s.position != on.start() && s.position != on.exit(),
                      tag + ": shop not on start/exit");
                check(on.contents(s.position) == TileContents{}, tag + ": shop tile empty");
                check(on.shopAt(s.position) == static_cast<int>(i), tag + ": shopAt matches index");
                check(arrivals[idx].has_value(), tag + ": shop safely reachable");
                check(minToExit[idx] != std::numeric_limits<std::int64_t>::max(),
                      tag + ": shop can reach exit");
                if (arrivals[idx] && minToExit[idx] != std::numeric_limits<std::int64_t>::max()) {
                    check(static_cast<double>(static_cast<std::int64_t>(*arrivals[idx]) +
                                              minToExit[idx]) <=
                              0.75 * static_cast<double>(on.timeLimit()),
                          tag + ": shop satisfies a + e <= 0.75 * timeLimit");
                }

                const ShopOffer& to = s.offers[0];
                const ShopOffer& ho = s.offers[1];
                check(to.amount == expectedTimeAmt, tag + ": time amount matches formula");
                check(ho.amount == expectedHpAmt, tag + ": health amount matches formula");
                check(to.price >= minTimePrice && to.price <= maxTimePrice,
                      tag + ": time price in range");
                check(ho.price >= minHpPrice && ho.price <= maxHpPrice,
                      tag + ": health price in range");
                check(to.stock == cfgOn.shops.timeStock && ho.stock == cfgOn.shops.healthStock,
                      tag + ": stocks match config");
                const int expectedTimeStep = std::max(
                    1, static_cast<int>(std::round(to.price * cfgOn.shops.priceGrowth)));
                check(to.priceStep == expectedTimeStep, tag + ": time priceStep matches growth");
            }
        }
    }
    check(sawMultipleShops, "observed levels with multiple shops");

    // timeAmount does not change when timeSlack changes; priceGrowth 0 gives step 0.
    {
        LevelConfig c1 = defOn;
        c1.timeSlack = 2.0;
        c1.shops.priceGrowth = 0.0;
        LevelConfig c2 = c1;
        c2.timeSlack = 8.0;
        const Level l1 = generateLevel(12, c1);
        const Level l2 = generateLevel(12, c2);
        check(!l1.shops().empty() && !l2.shops().empty(), "slack test produced shops");
        if (!l1.shops().empty() && !l2.shops().empty()) {
            check(l1.shops()[0].offers[0].amount == l2.shops()[0].offers[0].amount,
                  "time amount is independent of timeSlack");
            check(l1.shops()[0].offers[0].priceStep == 0 &&
                      l1.shops()[0].offers[1].priceStep == 0,
                  "priceGrowth 0 gives priceStep 0");
        }
    }

    // Very small map (5x5 with minimal floorFraction) never throws.
    {
        LevelConfig tiny5;
        tiny5.layout.width = 5;
        tiny5.layout.height = 5;
        tiny5.layout.floorFraction = 0.2;
        tiny5.shops.enabled = true;
        const Level lvl = generateLevel(0, tiny5);
        check(lvl.shops().size() <= 1, "tiny 5x5 shop level succeeds without throwing");
    }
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
    testShopRules();
    testShopGenerator();

    if (failures == 0) std::cout << "All tests passed\n";
    return failures == 0 ? 0 : 1;
}
