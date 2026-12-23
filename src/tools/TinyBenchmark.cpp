#include "agent/ExactSolver.h"
#include "agent/QLearning.h"
#include "agent/TinyLevels.h"
#include "sim/LevelGenerator.h"
#include "world/Random.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

int countFloorTiles(const Dungeon& d) {
    int count = 0;
    for (int y = 0; y < d.height(); ++y) {
        for (int x = 0; x < d.width(); ++x) {
            count += d.isWalkable({x, y});
        }
    }
    return count;
}

int countRelevantTiles(const Level& level) {
    const Dungeon& d = level.dungeon();
    int count = 0;
    for (int y = 0; y < d.height(); ++y) {
        for (int x = 0; x < d.width(); ++x) {
            const Position p{x, y};
            if (!d.isWalkable(p)) continue;
            const TileContents& c = level.contents(p);
            if (c.encounter != 0 || c.gold > 0) ++count;
        }
    }
    return count;
}

double meanRandomScore(const Level& level, std::uint64_t seed, int episodes) {
    Random rng(seed);
    double total = 0.0;
    for (int ep = 0; ep < episodes; ++ep) {
        State s = level.initialState();
        while (s.status == Status::Exploring) {
            const std::vector<Direction> moves = level.legalMoves(s);
            if (moves.empty()) break;
            level.step(s, moves[rng.below(moves.size())]);
        }
        total += score(s);
    }
    return total / episodes;
}

struct BenchmarkRow {
    std::uint64_t seed = 0;
    int floorTiles = 0;
    int relevantTiles = 0;
    int timeLimit = 0;
    int optimalScore = 0;
    int qScore = 0;
    bool qEscaped = false;
    std::size_t tableEntries = 0;
    double trainSeconds = 0.0;
    double randomMeanScore = 0.0;
};

}  // namespace

int main(int argc, char** argv) {
    int levels = 100;
    QLearningConfig qConfig;
    if (argc >= 2) levels = std::stoi(argv[1]);
    if (argc >= 3) qConfig.episodes = std::stoi(argv[2]);
    if (levels <= 0 || qConfig.episodes < 0) {
        std::cerr << "Usage: dungeon_tiny_benchmark [levels=100] [episodes="
                  << QLearningConfig{}.episodes << "]\n";
        return 1;
    }

    const LevelConfig levelConfig = tinyLevelConfig();
    std::vector<BenchmarkRow> rows(static_cast<std::size_t>(levels));
    std::atomic<int> nextSeed{0};

    const unsigned int hw = std::thread::hardware_concurrency();
    const unsigned int threadCount = std::max(1u, std::min<unsigned int>(hw == 0 ? 1u : hw,
                                                                         static_cast<unsigned int>(levels)));

    auto worker = [&]() {
        for (;;) {
            const int i = nextSeed.fetch_add(1, std::memory_order_relaxed);
            if (i >= levels) break;

            const std::uint64_t seed = static_cast<std::uint64_t>(i);
            const Level level = generateLevel(seed, levelConfig);
            const Solution optimal = solveExactly(level);

            const auto start = std::chrono::steady_clock::now();
            const QTable table = trainQLearning(level, qConfig);
            const auto end = std::chrono::steady_clock::now();

            const State finalState = playGreedy(level, table);
            BenchmarkRow row;
            row.seed = seed;
            row.floorTiles = countFloorTiles(level.dungeon());
            row.relevantTiles = countRelevantTiles(level);
            row.timeLimit = level.timeLimit();
            row.optimalScore = optimal.bestScore;
            row.qScore = score(finalState);
            row.qEscaped = finalState.status == Status::Escaped;
            row.tableEntries = table.size();
            row.trainSeconds = std::chrono::duration<double>(end - start).count();
            row.randomMeanScore = meanRandomScore(level, seed ^ 0x9E3779B97F4A7C15ULL, 100);
            rows[static_cast<std::size_t>(i)] = row;
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(threadCount);
    for (unsigned int t = 0; t < threadCount; ++t) {
        threads.emplace_back(worker);
    }
    for (std::thread& t : threads) {
        t.join();
    }

    std::cout << "seed  floor  rel  time   opt     q   gap   entries   seconds\n";
    int matched = 0;
    int escaped = 0;
    int totalOptimalGold = 0;
    int totalQGold = 0;
    double totalRandomScore = 0.0;
    double totalSeconds = 0.0;
    int exceeded = 0;
    std::vector<BenchmarkRow> misses;

    for (const BenchmarkRow& row : rows) {
        const int gap = row.optimalScore - row.qScore;
        if (row.qScore == row.optimalScore) {
            ++matched;
        } else {
            misses.push_back(row);
        }
        if (row.qScore > row.optimalScore) ++exceeded;
        if (row.qEscaped) ++escaped;
        totalOptimalGold += row.optimalScore;
        totalQGold += row.qScore;
        totalRandomScore += row.randomMeanScore;
        totalSeconds += row.trainSeconds;

        std::cout << std::setw(4) << row.seed << ' ' << std::setw(6) << row.floorTiles << ' '
                  << std::setw(4) << row.relevantTiles << ' ' << std::setw(5) << row.timeLimit
                  << ' ' << std::setw(5) << row.optimalScore << ' ' << std::setw(5) << row.qScore
                  << ' ' << std::setw(5) << gap << ' ' << std::setw(9) << row.tableEntries << ' '
                  << std::setw(9) << std::fixed << std::setprecision(3) << row.trainSeconds << '\n';
    }

    const double goldShare =
        totalOptimalGold > 0 ? (100.0 * totalQGold / totalOptimalGold) : 100.0;
    const double randomMean = totalRandomScore / levels;
    const double randomShare =
        totalOptimalGold > 0 ? (100.0 * totalRandomScore / totalOptimalGold) : 0.0;

    std::cout << "\nSummary (" << levels << " levels, " << qConfig.episodes
              << " episodes, endEpsilon=" << std::setprecision(3) << qConfig.endEpsilon
              << ", threads=" << threadCount << "):\n"
              << "  matched optimum: " << matched << '/' << levels << " (" << std::setprecision(1)
              << (100.0 * matched / levels) << "%)\n"
              << "  score reached:   " << totalQGold << '/' << totalOptimalGold << " ("
              << goldShare << "%)\n"
              << "  escaped alive:   " << escaped << '/' << levels << '\n'
              << "  random baseline: " << std::setprecision(2) << randomMean
              << " mean score/level (" << std::setprecision(1) << randomShare
              << "% of optimal)\n"
              << "  total train CPU: " << std::setprecision(2) << totalSeconds << " s\n";

    if (exceeded > 0) {
        std::cout << "  ERROR: exceeded optimum on " << exceeded << " level(s)!\n";
    }

    if (misses.empty()) {
        std::cout << "  misses:          none\n";
    } else {
        std::cout << "  misses (" << misses.size() << "):";
        for (const BenchmarkRow& m : misses) {
            std::cout << ' ' << m.seed << "(opt=" << m.optimalScore << ",q=" << m.qScore << ')';
        }
        std::cout << '\n';
    }

    return (matched * 100 >= levels * 95 && exceeded == 0) ? 0 : 1;
}
