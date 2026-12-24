#pragma once

#include "agent/Observation.h"
#include "sim/Level.h"

#include <cstddef>
#include <vector>

// Safe gold-seeking baseline player. Caches its current verified route and only
// replans once the route is exhausted.
class GreedyPlayer {
public:
    void reset();
    Direction nextMove(const Level& level, const State& state);
    // Plays from `state` until the episode finishes (or `maxMoves` is reached),
    // caching the level's reverse-Dijkstra distances across replans.
    // Returns the first move and updates `state` in place to the final state.
    // With a LevelCache the escape checks are much faster; the moves are the same.
    Direction playout(const Level& level, State& state, int maxMoves,
                      const LevelCache* levelCache = nullptr);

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
