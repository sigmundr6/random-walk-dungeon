#include "sim/LevelGenerator.h"

#include "sim/SafeRoute.h"
#include "world/Random.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr std::uint64_t kContentsSeedMask = 0x9E3779B97F4A7C15ULL;
constexpr int kMaxAttempts = 1000;

void validateChance(double value, const char* message) {
    if (!(value >= 0.0 && value <= 1.0)) {
        throw std::invalid_argument(message);
    }
}

void validateRange(int minValue, int maxValue, const char* message) {
    if (minValue < 1 || maxValue < minValue) {
        throw std::invalid_argument(message);
    }
}

void validate(const LevelConfig& c) {
    if (c.maxHealth < 1) {
        throw std::invalid_argument("maxHealth must be at least 1");
    }
    validateRange(c.minTravelTime, c.maxTravelTime, "travel time range must be positive and ordered");
    validateChance(c.oneWayChance, "oneWayChance must be in [0, 1]");
    validateChance(c.hazardChance, "hazardChance must be in [0, 1]");
    validateChance(c.springChance, "springChance must be in [0, 1]");
    if (!(c.hazardChance + c.springChance <= 1.0)) {
        throw std::invalid_argument("hazardChance + springChance must be at most 1");
    }
    validateRange(c.minEnvironment, c.maxEnvironment, "environment range must be positive and ordered");
    validateChance(c.monsterChance, "monsterChance must be in [0, 1]");
    validateChance(c.potionChance, "potionChance must be in [0, 1]");
    if (!(c.monsterChance + c.potionChance <= 1.0)) {
        throw std::invalid_argument("monsterChance + potionChance must be at most 1");
    }
    validateRange(c.minEncounter, c.maxEncounter, "encounter range must be positive and ordered");
    validateChance(c.goldChance, "goldChance must be in [0, 1]");
    validateRange(c.minGold, c.maxGold, "gold range must be positive and ordered");
    if (!(std::isfinite(c.timeSlack) && c.timeSlack >= 1.0)) {
        throw std::invalid_argument("timeSlack must be finite and at least 1");
    }
}

// Samples one of two mutually exclusive outcomes using conditional probabilities.
int sampleExclusive(Random& random, double negativeChance, double positiveChance, int minSize,
                    int maxSize) {
    if (random.chance(negativeChance)) {
        return -random.between(minSize, maxSize);
    }
    if (negativeChance < 1.0 && random.chance(positiveChance / (1.0 - negativeChance))) {
        return random.between(minSize, maxSize);
    }
    return 0;
}

int countFloor(const Dungeon& dungeon) {
    int count = 0;
    for (int y = 0; y < dungeon.height(); ++y) {
        for (int x = 0; x < dungeon.width(); ++x) {
            count += dungeon.isWalkable({x, y});
        }
    }
    return count;
}

struct ReachableTile {
    Position pos;
    std::size_t index;
    int time;
};

}  // namespace

Level generateLevel(std::uint64_t seed, const LevelConfig& config) {
    validate(config);
    const Dungeon dungeon = generateRandomWalkDungeon(seed, config.layout);
    const int floorCount = countFloor(dungeon);

    Random random(seed ^ kContentsSeedMask);

    for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
        Level level(dungeon);
        level.setMaxHealth(config.maxHealth);

        for (int y = 0; y < dungeon.height(); ++y) {
            for (int x = 0; x < dungeon.width(); ++x) {
                const Position p{x, y};
                if (!dungeon.isWalkable(p)) continue;

                // Visit each adjacent floor pair once via right and down neighbors.
                for (const Direction d : {Direction::Right, Direction::Down}) {
                    const Position q = neighbor(p, d);
                    if (!dungeon.isWalkable(q)) continue;
                    const Direction back = d == Direction::Right ? Direction::Left : Direction::Up;

                    int forwardTime = random.between(config.minTravelTime, config.maxTravelTime);
                    int backTime = random.between(config.minTravelTime, config.maxTravelTime);
                    if (random.chance(config.oneWayChance)) {
                        if (random.below(2) == 0) {
                            forwardTime = kImpassable;
                        } else {
                            backTime = kImpassable;
                        }
                    }
                    level.setTravelTime(p, d, forwardTime);
                    level.setTravelTime(q, back, backTime);
                }

                if (p == level.start()) continue;

                TileContents contents;
                contents.environment = sampleExclusive(
                    random, config.hazardChance, config.springChance, config.minEnvironment,
                    config.maxEnvironment);
                contents.encounter = sampleExclusive(
                    random, config.monsterChance, config.potionChance, config.minEncounter,
                    config.maxEncounter);
                if (random.chance(config.goldChance)) {
                    contents.gold = random.between(config.minGold, config.maxGold);
                }
                level.setContents(p, contents);
            }
        }

        const std::vector<std::optional<int>> arrivals = safeArrivalTimes(level);
        std::vector<ReachableTile> candidates;
        int reachableCount = 0;

        for (int y = 0; y < dungeon.height(); ++y) {
            for (int x = 0; x < dungeon.width(); ++x) {
                const Position p{x, y};
                const std::size_t idx = level.index(p);
                if (!arrivals[idx]) continue;
                ++reachableCount;
                if (p != level.start()) {
                    candidates.push_back(ReachableTile{p, idx, *arrivals[idx]});
                }
            }
        }

        if (reachableCount < 2 || reachableCount * 2 < floorCount) {
            continue;
        }

        std::ranges::sort(candidates, [](const ReachableTile& a, const ReachableTile& b) {
            return a.time != b.time ? a.time < b.time : a.index < b.index;
        });

        const std::size_t quarter = std::max<std::size_t>(1, candidates.size() / 4);
        const std::size_t first = candidates.size() - quarter;
        const ReachableTile& exitTile = candidates[first + random.below(quarter)];

        level.setExit(exitTile.pos);
        // Clearing the exit's contents can open a faster safe arrival than before setExit.
        const auto exitTime = safeArrivalTimes(level)[exitTile.index];
        const double scaled = std::ceil(static_cast<double>(*exitTime) * config.timeSlack);
        const int timeLimit =
            scaled >= static_cast<double>(std::numeric_limits<int>::max())
                ? std::numeric_limits<int>::max()
                : std::max(1, static_cast<int>(scaled));
        level.setTimeLimit(timeLimit);
        return level;
    }

    throw std::runtime_error("Failed to generate a playable level after 1000 attempts");
}
