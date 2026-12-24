#pragma once

#include "sim/Level.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

struct SafeSearchResult {
    static constexpr std::size_t kNoParent = std::numeric_limits<std::size_t>::max();

    struct Label {
        int time = 0;
        int health = 0;
        Position tile;
        std::size_t parent = kNoParent;
        Direction move = Direction::Up;
    };

    std::vector<std::optional<int>> arrivalTimes;  // earliest safe arrival per tile (Level::index)
    std::vector<std::size_t> arrivalLabel;         // label id for arrivalTimes[tile], or kNoParent
    std::vector<Label> labels;

    std::optional<std::vector<Direction>> routeTo(const Level& level, Position target) const;
    std::vector<Direction> routeToLabel(std::size_t labelId) const;
};

// Earliest arrival time at every tile (by Level::index) for an adventurer who
// must stay alive; nullopt if never. Ignores the time limit.
std::vector<std::optional<int>> safeArrivalTimes(const Level& level);

// Moves of a fastest such route from start to exit, or nullopt.
std::optional<std::vector<Direction>> fastestSafeRoute(const Level& level);

// Conservative safe search from an arbitrary Exploring state. A monster already
// defeated (visited) deals no damage; environment still repeats and potions are
// ignored. Ignores the time limit. Tiles reached only after maxTime are left out.
SafeSearchResult safeSearchFrom(const Level& level, const State& state,
                                int maxTime = std::numeric_limits<int>::max());

// Moves of a fastest safe route from an arbitrary Exploring state to the exit, or nullopt.
std::optional<std::vector<Direction>> fastestSafeRouteFrom(const Level& level, const State& state);
