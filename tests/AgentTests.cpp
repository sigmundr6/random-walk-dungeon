// Headless checks for reward shaping, exact solver, brute-force oracle, and tabular Q-learning.
#include "agent/ExactSolver.h"
#include "agent/QLearning.h"
#include "agent/Reward.h"
#include "agent/TinyLevels.h"
#include "sim/Level.h"
#include "sim/LevelGenerator.h"
#include "world/Random.h"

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

Level makeGrid(int width, int height, Position start, Position exit, int maxHealth, int timeLimit) {
    Dungeon d(width, height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            d.set({x, y}, Tile::Floor);
        }
    }
    d.setSpawn(start);
    Level level(std::move(d));
    level.setExit(exit);
    level.setMaxHealth(maxHealth);
    level.setTimeLimit(timeLimit);
    return level;
}

State replayMoves(const Level& level, const std::vector<Direction>& moves, bool& allLegal) {
    State s = level.initialState();
    allLegal = true;
    for (const Direction d : moves) {
        if (!level.step(s, d)) {
            allLegal = false;
            break;
        }
    }
    return s;
}

void testRewardsTelescope() {
    LevelConfig config = tinyLevelConfig();
    config.hazardChance = 0.25;
    config.monsterChance = 0.20;
    config.goldChance = 0.40;
    config.timeSlack = 2.0;

    Random rng(42);
    int escaped = 0;
    int dead = 0;
    int collapsed = 0;

    for (std::uint64_t seed = 0; seed < 120; ++seed) {
        const Level level = generateLevel(seed, config);
        for (int ep = 0; ep < 5; ++ep) {
            State s = level.initialState();
            int sum = 0;
            while (s.status == Status::Exploring) {
                const std::vector<Direction> moves = level.legalMoves(s);
                if (moves.empty()) break;
                const Direction d = moves[rng.below(moves.size())];
                State next = s;
                level.step(next, d);
                sum += reward(s, next);
                s = std::move(next);
            }
            const std::string label =
                "seed " + std::to_string(seed) + " ep " + std::to_string(ep);
            check(s.status != Status::Exploring, label + ": episode always terminates");
            if (s.status == Status::Escaped) ++escaped;
            if (s.status == Status::Dead) ++dead;
            if (s.status == Status::Collapsed) ++collapsed;
            check(sum == score(s), label + ": rewards telescope to score(final)");
        }
    }

    // Ensure the random episodes actually exercised all three terminal outcomes.
    check(escaped > 0, "reward test observed Escaped episodes");
    check(dead > 0, "reward test observed Dead episodes");
    check(collapsed > 0, "reward test observed Collapsed episodes");
}

void verifyHandBuilt(const std::string& name, const Level& level, int expectedScore,
                     bool expectEscape, const QLearningConfig& qConfig) {
    const int brute = bestScoreBruteForce(level);
    const Solution exact = solveExactly(level);
    check(brute == expectedScore, name + ": brute force matches expected " + std::to_string(expectedScore));
    check(exact.bestScore == expectedScore,
          name + ": exact solver matches expected " + std::to_string(expectedScore));

    if (expectEscape) {
        bool allLegal = false;
        const State s = replayMoves(level, exact.moves, allLegal);
        check(allLegal, name + ": exact route moves are all legal");
        check(s.status == Status::Escaped, name + ": exact route escapes");
        check(score(s) == exact.bestScore, name + ": exact route replay matches bestScore");
    } else {
        check(exact.moves.empty(), name + ": no escape yields empty moves");
    }

    const QTable table = trainQLearning(level, qConfig);
    const State qs = playGreedy(level, table);
    const int qScore = score(qs);
    check(qScore <= exact.bestScore, name + ": Q-learning does not exceed optimum");
    check(qScore == expectedScore, name + ": Q-learning reaches optimum");
}

void testHandBuiltLevels() {
    QLearningConfig qConfig;
    qConfig.episodes = 5000;
    qConfig.endEpsilon = 0.05;
    qConfig.seed = 7;

    // 1. Detour for gold that fits the time limit.
    {
        // (0,1) -> (2,1) costs 2; detour up to (1,0) and back costs 4.
        Dungeon d(3, 2);
        d.set({0, 1}, Tile::Floor);
        d.set({1, 1}, Tile::Floor);
        d.set({2, 1}, Tile::Floor);
        d.set({1, 0}, Tile::Floor);
        d.setSpawn({0, 1});
        Level level(std::move(d));
        level.setExit({2, 1});
        level.setMaxHealth(10);
        level.setTimeLimit(4);
        level.setContents({1, 0}, TileContents{0, 0, 12});
        verifyHandBuilt("detour fits time", level, 12 + kEscapeBonus, true, qConfig);
    }

    // 2. Same detour, one unit of time too long.
    {
        Dungeon d(3, 2);
        d.set({0, 1}, Tile::Floor);
        d.set({1, 1}, Tile::Floor);
        d.set({2, 1}, Tile::Floor);
        d.set({1, 0}, Tile::Floor);
        d.setSpawn({0, 1});
        Level level(std::move(d));
        level.setExit({2, 1});
        level.setMaxHealth(10);
        level.setTimeLimit(3);
        level.setContents({1, 0}, TileContents{0, 0, 12});
        verifyHandBuilt("detour one unit too long", level, kEscapeBonus, true, qConfig);
    }

    // 3. Arriving at the exit with exactly 0 time left succeeds.
    {
        Level level = makeGrid(3, 1, {0, 0}, {2, 0}, 10, 4);
        level.setTravelTime({0, 0}, Direction::Right, 2);
        level.setTravelTime({1, 0}, Direction::Right, 2);
        level.setContents({1, 0}, TileContents{0, 0, 9});
        verifyHandBuilt("escape with zero time left", level, 9 + kEscapeBonus, true, qConfig);
    }

    // 4. Fatal monster guarding gold.
    {
        Dungeon d(4, 2);
        for (int x = 0; x < 4; ++x) d.set({x, 0}, Tile::Floor);
        d.set({1, 1}, Tile::Floor);
        d.setSpawn({0, 0});
        Level level(std::move(d));
        level.setExit({3, 0});
        level.setMaxHealth(10);
        level.setTimeLimit(12);
        level.setContents({1, 1}, TileContents{0, -10, 50});
        level.setContents({2, 0}, TileContents{0, 0, 5});
        verifyHandBuilt("fatal monster guarding gold", level, 5 + kEscapeBonus, true, qConfig);
    }

    // 5. Potion worth fetching before fighting a monster guarding gold.
    {
        // Straight: (0,0)->(1,0) HP 4 -> (2,0) dies.
        // With potion: (0,0)->(1,0) HP 4 -> (1,1) HP 10 -> (1,0) cleared -> (2,0) HP 4, gold 25 -> exit.
        Dungeon d(4, 2);
        for (int x = 0; x < 4; ++x) d.set({x, 0}, Tile::Floor);
        d.set({1, 1}, Tile::Floor);
        d.setSpawn({0, 0});
        Level level(std::move(d));
        level.setExit({3, 0});
        level.setMaxHealth(10);
        level.setTimeLimit(10);
        level.setContents({1, 0}, TileContents{0, -6, 0});
        level.setContents({1, 1}, TileContents{0, 6, 0});
        level.setContents({2, 0}, TileContents{0, -6, 25});
        verifyHandBuilt("potion worth fetching first", level, 25 + kEscapeBonus, true, qConfig);
    }

    // 6. Spring worth re-entering before passing through a monster twice.
    {
        // Start (0,0), HP 10.
        // (1,0): monster -6 (once).
        // (0,1): spring +3 (repeatable).
        // (2,0): monster -9 + gold 40 (once).
        // Exit (3,0).
        // Going straight: (0,0)->(1,0) HP 4 -> (2,0) dies.
        // Going back to spring once: (0,0)->(1,0) HP 4 -> (0,0) HP 4 -> (0,1) HP 7 -> (0,0) -> (1,0) HP 7 -> (2,0) dies.
        // Going back to spring TWICE: HP 7 -> (0,0) -> (0,1) HP 10 -> (0,0) -> (1,0) HP 10 -> (2,0) HP 1, gold 40 -> exit!
        Dungeon d(4, 2);
        for (int x = 0; x < 4; ++x) d.set({x, 0}, Tile::Floor);
        d.set({0, 1}, Tile::Floor);
        d.setSpawn({0, 0});
        Level level(std::move(d));
        level.setExit({3, 0});
        level.setMaxHealth(10);
        level.setTimeLimit(14);
        level.setContents({1, 0}, TileContents{0, -6, 0});
        level.setContents({0, 1}, TileContents{3, 0, 0});
        level.setContents({2, 0}, TileContents{0, -9, 40});
        verifyHandBuilt("spring worth re-entering", level, 40 + kEscapeBonus, true, qConfig);
    }

    // 7. One-way passage forces detour away from dead-end gold trap.
    {
        // (1,0) holds gold 30 but has no outgoing edges; only the bottom row reaches exit.
        Dungeon d(3, 2);
        for (int x = 0; x < 3; ++x) {
            d.set({x, 0}, Tile::Floor);
            d.set({x, 1}, Tile::Floor);
        }
        d.setSpawn({0, 0});
        Level level(std::move(d));
        level.setExit({2, 0});
        level.setMaxHealth(10);
        level.setTimeLimit(10);
        level.setContents({1, 0}, TileContents{0, 0, 30});
        level.setTravelTime({1, 0}, Direction::Left, kImpassable);
        level.setTravelTime({1, 0}, Direction::Right, kImpassable);
        level.setTravelTime({1, 0}, Direction::Down, kImpassable);
        // Bottom gold (1,1) = 8 is reachable and leads to exit.
        level.setContents({1, 1}, TileContents{0, 0, 8});
        // Also close (1,1)->(1,0) so you can't reach (1,0) from bottom either.
        level.setTravelTime({1, 1}, Direction::Up, kImpassable);
        verifyHandBuilt("one-way trap avoided", level, 8 + kEscapeBonus, true, qConfig);
    }

    // 8. One-way passage where gold is reachable only via the open direction.
    {
        Dungeon d(3, 2);
        for (int x = 0; x < 3; ++x) {
            d.set({x, 0}, Tile::Floor);
            d.set({x, 1}, Tile::Floor);
        }
        d.setSpawn({0, 0});
        Level level(std::move(d));
        level.setExit({2, 0});
        level.setMaxHealth(10);
        level.setTimeLimit(8);
        level.setContents({1, 1}, TileContents{0, 0, 11});
        // Going directly (0,0)->(1,0)->(2,0) is fine, OR (0,0)->(0,1)->(1,1)->(2,1)->(2,0).
        // Make (1,1)->(0,1) impassable and (1,0)->(1,1) impassable; only way into (1,1) is (0,1)->(1,1).
        level.setTravelTime({1, 1}, Direction::Left, kImpassable);
        level.setTravelTime({1, 0}, Direction::Down, kImpassable);
        level.setTravelTime({2, 1}, Direction::Left, kImpassable);
        verifyHandBuilt("one-way passage for gold", level, 11 + kEscapeBonus, true, qConfig);
    }

    // 9. Level where the only escape has zero gold (scores escape bonus).
    {
        Level level = makeGrid(3, 1, {0, 0}, {2, 0}, 10, 5);
        verifyHandBuilt("only escape scores bonus", level, kEscapeBonus, true, qConfig);
    }

    // 10. No route escapes alive (fatal tile blocking corridor).
    {
        Level level = makeGrid(3, 1, {0, 0}, {2, 0}, 5, 10);
        level.setContents({1, 0}, TileContents{-10, 0, 20});
        verifyHandBuilt("no escape alive", level, 0, false, qConfig);
    }

    // 10b. Trapped tile collapses after collecting gold; reward telescopes to 0.
    {
        Level level = makeGrid(3, 1, {0, 0}, {2, 0}, 10, 10);
        level.setContents({1, 0}, TileContents{0, 0, 15});
        level.setTravelTime({1, 0}, Direction::Left, kImpassable);
        level.setTravelTime({1, 0}, Direction::Right, kImpassable);
        State s0 = level.initialState();
        State s1 = s0;
        check(level.step(s1, Direction::Right), "step onto stuck tile");
        check(s1.status == Status::Collapsed && s1.timeLeft == 0 && s1.gold == 15,
              "stuck tile collects gold then collapses");
        check(reward(s0, s1) == score(s1) && score(s1) == 0,
              "reward onto stuck tile telescopes to 0");
    }

    // 11. > 32 relevant tiles throws std::invalid_argument.
    {
        Level level = makeGrid(7, 7, {0, 0}, {6, 6}, 20, 50);
        int placed = 0;
        for (int y = 0; y < 7 && placed < 33; ++y) {
            for (int x = 0; x < 7 && placed < 33; ++x) {
                const Position p{x, y};
                if (p == level.start() || p == level.exit()) continue;
                level.setContents(p, TileContents{0, 0, 1});
                ++placed;
            }
        }
        checkInvalid([&] { (void)solveExactly(level); }, "solveExactly rejects >32 relevant tiles");
        checkInvalid([&] { (void)bestScoreBruteForce(level); },
                     "bestScoreBruteForce rejects >32 relevant tiles");
        checkInvalid([&] { (void)trainQLearning(level, qConfig); },
                     "trainQLearning rejects >32 relevant tiles");
    }
}

void compareSolvers(const std::string& label, const LevelConfig& config, std::uint64_t seedCount) {
    for (std::uint64_t seed = 0; seed < seedCount; ++seed) {
        const Level level = generateLevel(seed, config);
        const Solution exact = solveExactly(level);
        const int brute = bestScoreBruteForce(level);
        const std::string name = label + " seed " + std::to_string(seed);
        check(exact.bestScore == brute, name + ": exact (" + std::to_string(exact.bestScore) +
                                            ") == brute (" + std::to_string(brute) + ")");
        if (!exact.moves.empty()) {
            bool allLegal = false;
            const State s = replayMoves(level, exact.moves, allLegal);
            check(allLegal, name + ": exact moves all legal");
            check(s.status == Status::Escaped, name + ": exact moves escape");
            check(score(s) == exact.bestScore, name + ": exact moves replay to bestScore");
        } else {
            check(exact.bestScore == 0, name + ": empty moves implies bestScore 0");
        }
    }
}

void testSolverAgreement() {
    compareSolvers("tiny", tinyLevelConfig(), 100);

    LevelConfig tight1 = tinyLevelConfig();
    tight1.timeSlack = 1.0;
    compareSolvers("tight1.0", tight1, 50);

    LevelConfig tight15 = tinyLevelConfig();
    tight15.timeSlack = 1.5;
    compareSolvers("tight1.5", tight15, 50);

    LevelConfig tight20 = tinyLevelConfig();
    tight20.timeSlack = 2.0;
    compareSolvers("tight2.0", tight20, 50);

    LevelConfig lethal = tinyLevelConfig();
    lethal.maxHealth = 8;
    lethal.hazardChance = 0.25;
    lethal.monsterChance = 0.25;
    lethal.springChance = 0.15;
    lethal.potionChance = 0.15;
    lethal.timeSlack = 2.0;
    compareSolvers("lethal", lethal, 50);
}

void testQLearningProperties() {
    // Determinism for the same seed and upper bound against exact optimum.
    const LevelConfig config = tinyLevelConfig();
    QLearningConfig qConfig;
    qConfig.episodes = 2000;
    qConfig.endEpsilon = 0.05;
    qConfig.seed = 12345;

    for (std::uint64_t seed = 0; seed < 20; ++seed) {
        const Level level = generateLevel(seed, config);
        const Solution exact = solveExactly(level);
        const QTable t1 = trainQLearning(level, qConfig);
        const QTable t2 = trainQLearning(level, qConfig);
        const State s1 = playGreedy(level, t1);
        const State s2 = playGreedy(level, t2);
        const std::string name = "q-learning seed " + std::to_string(seed);
        check(t1.size() == t2.size(), name + ": same seed gives same table size");
        check(s1 == s2, name + ": same seed gives identical greedy rollout");
        check(score(s1) <= exact.bestScore, name + ": never exceeds exact optimum");
    }

    // Seed 92 needs untried moves to start at -gold. Starting at 0 ties them with a
    // known escape, and the greedy player wanders off until it dies.
    {
        const Level tied = generateLevel(92, config);
        const QTable table = trainQLearning(tied, qConfig);
        check(score(playGreedy(tied, table)) == solveExactly(tied).bestScore,
              "q-learning escapes with the gold instead of trying unknown moves");
    }

    // playGreedy on an unseen/empty QTable terminates and breaks ties by lowest direction.
    const Level level = generateLevel(0, config);
    const QTable empty(level);
    check(empty.size() == 0, "empty QTable has size 0");
    const State s = level.initialState();
    const std::vector<Direction> moves = level.legalMoves(s);
    check(!moves.empty(), "initial state has legal moves");
    if (!moves.empty()) {
        Direction lowest = moves[0];
        for (const Direction d : moves) {
            if (static_cast<int>(d) < static_cast<int>(lowest)) lowest = d;
        }
        check(empty.greedyAction(s, moves) == lowest,
              "unseen state breaks ties by lowest direction");
    }
    const State played = playGreedy(level, empty);
    check(played.status != Status::Exploring || level.legalMoves(played).empty(),
          "playGreedy terminates on empty QTable");
}

}  // namespace

int main() {
    testRewardsTelescope();
    testHandBuiltLevels();
    testSolverAgreement();
    testQLearningProperties();

    if (failures == 0) std::cout << "All tests passed\n";
    return failures == 0 ? 0 : 1;
}
