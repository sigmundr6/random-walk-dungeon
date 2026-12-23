#pragma once

#include "sim/Level.h"

#include <cstddef>
#include <vector>

// Safe gold-seeking baseline player. Caches its current verified route and only
// replans once the route is exhausted.
class GreedyPlayer {
public:
    void reset();
    Direction nextMove(const Level& level, const State& state);

private:
    const Level* level_ = nullptr;
    std::vector<Direction> plan_;
    std::size_t cursor_ = 0;
    Position expectedPos_{-1, -1};
    int expectedTime_ = -1;
    int expectedHealth_ = -1;
};

// Stateless single-step helper using GreedyPlayer planning.
Direction greedyMove(const Level& level, const State& state);
