#pragma once

#include "sim/Level.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

struct QLearningConfig {
    int episodes = 50000;
    double learningRate = 1.0;  // transitions are deterministic
    double startEpsilon = 1.0;
    double endEpsilon = 0.0;
    std::uint64_t seed = 1;
};

struct QKey {
    std::size_t tile = 0;
    int timeLeft = 0;
    int health = 0;
    int gold = 0;
    std::uint32_t mask = 0;
    bool operator==(const QKey&) const = default;
};

struct QKeyHash {
    std::size_t operator()(const QKey& k) const {
        auto mix = [](std::size_t seed, std::size_t value) {
            seed ^= value + 0x9E3779B97F4A7C15ULL + (seed << 6) + (seed >> 2);
            return seed;
        };
        std::size_t h = k.tile;
        h = mix(h, static_cast<std::size_t>(static_cast<std::uint32_t>(k.timeLeft)));
        h = mix(h, static_cast<std::size_t>(static_cast<std::uint32_t>(k.health)));
        h = mix(h, static_cast<std::size_t>(static_cast<std::uint32_t>(k.gold)));
        h = mix(h, static_cast<std::size_t>(k.mask));
        return h;
    }
};

class QTable {
public:
    QTable() = default;
    explicit QTable(const Level& level);

    std::size_t size() const { return entries_.size(); }
    double value(const State& state, Direction action) const;
    Direction greedyAction(const State& state, const std::vector<Direction>& legalMoves) const;
    Direction greedyAction(const Level& level, const State& state) const;

    QKey makeKey(const State& state) const;
    int relevantBit(std::size_t tileIdx) const { return relevantBit_[tileIdx]; }
    const std::array<double, 4>* findEntry(const QKey& key) const;
    std::array<double, 4>& ensureEntry(const QKey& key);

private:
    int width_ = 0;
    std::vector<int> relevantBit_;
    std::vector<std::size_t> relevantTiles_;
    std::unordered_map<QKey, std::array<double, 4>, QKeyHash> entries_;
};

QTable trainQLearning(const Level& level, const QLearningConfig& config = {});
State playGreedy(const Level& level, const QTable& table);
