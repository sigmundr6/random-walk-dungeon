#include "sim/LevelGenerator.h"

#include "sim/SafeRoute.h"
#include "world/Random.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <queue>
#include <stdexcept>
#include <vector>

namespace {

constexpr std::uint64_t kContentsSeedMask = 0x9E3779B97F4A7C15ULL;
constexpr std::uint64_t kShopsSeedMask = 0x5A8C3F7E91D2B46DULL;
constexpr int kMaxAttempts = 1000;
constexpr std::int64_t kInfTime = std::numeric_limits<std::int64_t>::max();

Direction opposite(Direction d) {
    switch (d) {
        case Direction::Up: return Direction::Down;
        case Direction::Down: return Direction::Up;
        case Direction::Left: return Direction::Right;
        case Direction::Right: return Direction::Left;
    }
    return d;
}

double uniformDouble(Random& random, double low, double high) {
    if (low >= high) return low;
    constexpr std::size_t kFractionBound = static_cast<std::size_t>(1) << 30;
    const double u = static_cast<double>(random.below(kFractionBound)) /
                     static_cast<double>(kFractionBound);
    return low + u * (high - low);
}

void validateShopConfig(const ShopConfig& s) {
    if (s.floorPerShop < 1) {
        throw std::invalid_argument("shops.floorPerShop must be at least 1");
    }
    if (!(std::isfinite(s.timeAmountFraction) && s.timeAmountFraction > 0.0)) {
        throw std::invalid_argument("shops.timeAmountFraction must be finite and positive");
    }
    if (!(std::isfinite(s.minTimeRate) && std::isfinite(s.maxTimeRate) && s.minTimeRate >= 0.0 &&
          s.maxTimeRate >= s.minTimeRate)) {
        throw std::invalid_argument("shops time rate range must be finite, non-negative, and ordered");
    }
    if (s.timeStock < 0 || s.timeStock > 8) {
        throw std::invalid_argument("shops.timeStock must be in [0, 8]");
    }
    if (!(std::isfinite(s.healthAmountFraction) && s.healthAmountFraction > 0.0)) {
        throw std::invalid_argument("shops.healthAmountFraction must be finite and positive");
    }
    if (!(std::isfinite(s.minHealthRate) && std::isfinite(s.maxHealthRate) &&
          s.minHealthRate >= 0.0 && s.maxHealthRate >= s.minHealthRate)) {
        throw std::invalid_argument(
            "shops health rate range must be finite, non-negative, and ordered");
    }
    if (s.healthStock < 0 || s.healthStock > 8) {
        throw std::invalid_argument("shops.healthStock must be in [0, 8]");
    }
    if (!(std::isfinite(s.priceGrowth) && s.priceGrowth >= 0.0)) {
        throw std::invalid_argument("shops.priceGrowth must be finite and non-negative");
    }
    if (!(std::isfinite(s.priceScale) && s.priceScale > 0.0)) {
        throw std::invalid_argument("shops.priceScale must be finite and positive");
    }
}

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
    if (c.shops.enabled) {
        validateShopConfig(c.shops);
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

// Minimum travel time to exit from every tile, ignoring health and respecting direction.
std::vector<std::int64_t> reverseDijkstraToExit(const Level& level) {
    const Dungeon& dungeon = level.dungeon();
    const int width = dungeon.width();
    const std::size_t tileCount = static_cast<std::size_t>(width) * dungeon.height();
    std::vector<std::int64_t> dist(tileCount, kInfTime);

    const Position exit = level.exit();
    if (!dungeon.isWalkable(exit)) return dist;

    const std::size_t exitIdx = level.index(exit);
    dist[exitIdx] = 0;

    struct Node {
        std::int64_t time = 0;
        std::size_t idx = 0;
    };
    struct WorseNode {
        bool operator()(const Node& a, const Node& b) const {
            return a.time != b.time ? a.time > b.time : a.idx > b.idx;
        }
    };

    std::priority_queue<Node, std::vector<Node>, WorseNode> queue;
    queue.push(Node{0, exitIdx});

    while (!queue.empty()) {
        const Node cur = queue.top();
        queue.pop();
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
                queue.push(Node{cand, fromIdx});
            }
        }
    }
    return dist;
}

int computePrice(double rate, double priceScale, int amount) {
    const double raw = std::round(rate * priceScale * static_cast<double>(amount));
    if (raw >= static_cast<double>(std::numeric_limits<int>::max())) {
        return std::numeric_limits<int>::max();
    }
    return std::max(1, static_cast<int>(raw));
}

int computePriceStep(int price, double priceGrowth) {
    if (priceGrowth == 0.0) return 0;
    const double raw = std::round(static_cast<double>(price) * priceGrowth);
    if (raw >= static_cast<double>(std::numeric_limits<int>::max())) {
        return std::numeric_limits<int>::max();
    }
    return std::max(1, static_cast<int>(raw));
}

int computeOfferAmount(double fraction, int base) {
    const double raw = std::round(fraction * static_cast<double>(base));
    if (raw >= static_cast<double>(std::numeric_limits<int>::max())) {
        return std::numeric_limits<int>::max();
    }
    return std::max(1, static_cast<int>(raw));
}

void placeShops(Level& level, std::uint64_t seed, const ShopConfig& cfg, int floorCount,
                const std::vector<std::optional<int>>& arrivals, int fastestExitTime,
                int timeLimit) {
    const int rawCount =
        static_cast<int>(std::lround(static_cast<double>(floorCount) / cfg.floorPerShop));
    const int targetCount = std::clamp(rawCount, 1, kMaxShops);

    const Dungeon& dungeon = level.dungeon();
    const std::vector<std::int64_t> minToExit = reverseDijkstraToExit(level);
    const TileContents kEmpty{};
    const double maxTotal = 0.75 * static_cast<double>(timeLimit);
    const double minArrival = 0.3 * static_cast<double>(fastestExitTime);

    std::vector<Position> strictCandidates;
    std::vector<Position> fallbackCandidates;
    for (int y = 0; y < dungeon.height(); ++y) {
        for (int x = 0; x < dungeon.width(); ++x) {
            const Position p{x, y};
            if (!dungeon.isWalkable(p) || p == level.start() || p == level.exit()) continue;
            if (level.contents(p) != kEmpty) continue;
            const std::size_t idx = level.index(p);
            if (!arrivals[idx] || minToExit[idx] == kInfTime) continue;
            const std::int64_t a = *arrivals[idx];
            if (static_cast<double>(a + minToExit[idx]) > maxTotal) continue;
            fallbackCandidates.push_back(p);
            if (static_cast<double>(a) >= minArrival) {
                strictCandidates.push_back(p);
            }
        }
    }

    std::vector<Position>& candidates =
        !strictCandidates.empty() ? strictCandidates : fallbackCandidates;
    if (candidates.empty()) return;

    Random shopRandom(seed ^ kShopsSeedMask);
    const int timeAmount = computeOfferAmount(cfg.timeAmountFraction, fastestExitTime);
    const int healthAmount = computeOfferAmount(cfg.healthAmountFraction, level.maxHealth());

    std::vector<Position> chosen;
    while (static_cast<int>(chosen.size()) < targetCount && !candidates.empty()) {
        std::size_t pickIdx = 0;
        if (chosen.empty()) {
            pickIdx = shopRandom.below(candidates.size());
        } else {
            int bestDist = -1;
            for (int trial = 0; trial < 8; ++trial) {
                const std::size_t candIdx = shopRandom.below(candidates.size());
                const Position p = candidates[candIdx];
                int nearest = std::numeric_limits<int>::max();
                for (const Position existing : chosen) {
                    const int dist = std::abs(p.x - existing.x) + std::abs(p.y - existing.y);
                    nearest = std::min(nearest, dist);
                }
                if (nearest > bestDist) {
                    bestDist = nearest;
                    pickIdx = candIdx;
                }
            }
        }

        const Position pos = candidates[pickIdx];
        candidates.erase(candidates.begin() + static_cast<std::ptrdiff_t>(pickIdx));
        chosen.push_back(pos);

        const double timeRate = uniformDouble(shopRandom, cfg.minTimeRate, cfg.maxTimeRate);
        const int timePrice = computePrice(timeRate, cfg.priceScale, timeAmount);
        const int timeStep = computePriceStep(timePrice, cfg.priceGrowth);

        const double healthRate = uniformDouble(shopRandom, cfg.minHealthRate, cfg.maxHealthRate);
        const int healthPrice = computePrice(healthRate, cfg.priceScale, healthAmount);
        const int healthStep = computePriceStep(healthPrice, cfg.priceGrowth);

        Shop shop;
        shop.position = pos;
        shop.offers[static_cast<std::size_t>(ShopItem::Time)] =
            ShopOffer{timeAmount, timePrice, timeStep, cfg.timeStock};
        shop.offers[static_cast<std::size_t>(ShopItem::Health)] =
            ShopOffer{healthAmount, healthPrice, healthStep, cfg.healthStock};
        level.addShop(shop);
    }
}

}  // namespace

LevelConfig gameLevelConfig() {
    LevelConfig config;
    config.shops.enabled = true;
    return config;
}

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
        const std::vector<std::optional<int>> afterExitArrivals = safeArrivalTimes(level);
        const auto exitTime = afterExitArrivals[exitTile.index];
        const double scaled = std::ceil(static_cast<double>(*exitTime) * config.timeSlack);
        const int timeLimit =
            scaled >= static_cast<double>(std::numeric_limits<int>::max())
                ? std::numeric_limits<int>::max()
                : std::max(1, static_cast<int>(scaled));
        level.setTimeLimit(timeLimit);
        if (config.shops.enabled) {
            placeShops(level, seed, config.shops, floorCount, afterExitArrivals, *exitTime,
                       timeLimit);
        }
        return level;
    }

    throw std::runtime_error("Failed to generate a playable level after 1000 attempts");
}
