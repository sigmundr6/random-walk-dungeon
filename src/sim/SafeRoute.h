#pragma once

#include "sim/Level.h"

#include <optional>
#include <vector>

// Earliest arrival time at every tile (by Level::index) for an adventurer who
// must stay alive; nullopt if never. Ignores the time limit.
std::vector<std::optional<int>> safeArrivalTimes(const Level& level);

// Moves of a fastest such route from start to exit, or nullopt.
std::optional<std::vector<Direction>> fastestSafeRoute(const Level& level);
