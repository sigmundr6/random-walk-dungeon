#pragma once

#include "sim/Level.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

inline constexpr int kNearSize = 25;
inline constexpr int kNearRadius = kNearSize / 2;  // 12
inline constexpr int kNearChannels = 21;
inline constexpr std::size_t kNearElements =
    static_cast<std::size_t>(kNearChannels) * kNearSize * kNearSize;

inline constexpr int kFarCellSize = 5;
inline constexpr int kFarSize = 33;
inline constexpr int kFarRadius = kFarSize / 2;  // 16
inline constexpr int kFarHalfSpan = kFarRadius * kFarCellSize + kFarCellSize / 2;  // 82
inline constexpr int kFarChannels = 10;
inline constexpr std::size_t kFarElements =
    static_cast<std::size_t>(kFarChannels) * kFarSize * kFarSize;

inline constexpr int kNumberFeatures = 13;
inline constexpr int kNumActions = 4;

inline constexpr float kSquashScale = 30.0f;
inline constexpr float kGoldSquashScale = 100.0f;

// Learners divide a level's rewards by sqrt(25 + total gold) so that a tiny and a full
// dungeon give returns of similar size. It is constant within an episode, so it does not
// change which play is best. The last number feature is this scale / kRewardScaleUnit.
inline constexpr float kRewardScaleUnit = 50.0f;
inline constexpr std::int32_t kUnreachableTime = std::numeric_limits<std::int32_t>::max() / 4;

inline constexpr std::array<const char*, kNearChannels> kNearChannelNames = {
    "floor",
    "open_up",
    "open_down",
    "open_left",
    "open_right",
    "cost_up",
    "cost_down",
    "cost_left",
    "cost_right",
    "environment",
    "monster_damage",
    "potion_healing",
    "gold",
    "exit",
    "visited",
    "reachable_in_time",
    "time_from_here",
    "time_to_exit",
    "slack",
    "shop_time_value",
    "shop_health_value",
};

inline constexpr std::array<const char*, kFarChannels> kFarChannelNames = {
    "floor_count",
    "remaining_gold",
    "reachable_gold",
    "remaining_monster_damage",
    "remaining_healing",
    "environment_sum",
    "contains_exit",
    "min_time_from_here",
    "max_slack",
    "shop_count",
};

inline constexpr std::array<const char*, kNumberFeatures> kNumberFeatureNames = {
    "time_left_squashed",
    "time_left_scaled",
    "health_scaled",
    "health_fraction",
    "max_health_scaled",
    "gold_scaled",
    "time_to_exit_squashed",
    "exit_slack_squashed",
    "reachable_gold_squashed",
    "gold_collected_fraction",
    "reward_scale",
    "time_buyable_squashed",
    "health_above_max",
};

inline float squashTime(int t) {
    if (t < 0 || t >= kUnreachableTime) return 1.0f;
    const float f = static_cast<float>(t);
    return f / (f + kSquashScale);
}

inline float signedSquash(int t) {
    const float f = static_cast<float>(t);
    const float absF = f < 0.0f ? -f : f;
    return f / (absF + kSquashScale);
}

// Precomputed, immutable per-level layout and reverse-Dijkstra travel times to the exit.
struct LevelCache {
    int width = 0;
    int height = 0;
    std::size_t tileCount = 0;
    std::int32_t exitIdx = -1;
    Position exitPos{-1, -1};
    std::int32_t totalGold = 0;
    int maxHealth = 1;
    int maxEdgeCost = 1;

    std::vector<std::uint8_t> isFloor;
    std::vector<std::array<std::int32_t, 4>> cost;  // 0 when closed, else >= 1
    std::vector<std::int16_t> env;
    std::vector<std::int16_t> encounter;
    std::vector<std::int16_t> gold;
    std::vector<std::int8_t> shopAt;  // shop index or -1
    std::vector<Shop> shops;
    std::vector<std::int32_t> distToExit;  // kUnreachableTime when unreachable
    std::vector<std::int32_t> floorTiles;  // indices of walkable tiles

    void build(const Level& level);
};

// Reusable per-environment scratch buffers for fast zero-allocation Dijkstra.
class ObservationBuilder {
public:
    void prepare(const LevelCache& cache);

    // Writes CHW near [kNearChannels, kNearSize, kNearSize], far [kFarChannels, kFarSize, kFarSize],
    // numbers [kNumberFeatures].
    // Non-floor and out-of-map tiles are all zeros in near.
    // Travel times ignore health and respect direction/one-way; exit ends the run.
    void write(const LevelCache& cache, const State& state, float* nearOut, float* farOut,
               float* numbersOut);

private:
    std::vector<std::int32_t> distFromHere_;
    std::array<std::vector<std::int32_t>, 64> buckets_;
};

// Convenience helper for single-shot observation computation (tests, tools).
void computeObservation(const Level& level, const State& state, float* nearOut, float* farOut,
                        float* numbersOut);
