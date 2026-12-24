#pragma once

#include "agent/Observation.h"
#include "sim/Level.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

// Reusable scratch buffers and last verified safe route for fast safeMoves queries.
// One instance can be kept per BatchEnv slot to eliminate per-step allocations.
struct SafeMoveCache {
    struct HeapNode {
        std::int32_t f = 0;  // g + distToExit
        std::int32_t g = 0;
        int health = 0;
        std::int32_t tile = 0;
        std::int32_t labelId = -1;
    };

    struct Label {
        std::int32_t parent = -1;
        std::int32_t tile = 0;
        std::int32_t g = 0;
        int health = 0;
        std::uint8_t move = 0;
    };

    std::vector<int> bestHealth;
    std::vector<std::uint32_t> stamp;
    std::uint32_t curStamp = 0;
    std::vector<HeapNode> heap;
    std::vector<Label> labels;

    // Last verified safe route from the slot's current state (if activeValid is true).
    const Level* activeLevel = nullptr;
    std::vector<Direction> activeRoute;
    std::size_t activeCursor = 0;
    Position activePos{-1, -1};
    int activeTime = -1;
    int activeHealth = -1;
    bool activeValid = false;

    // Per-direction verified routes starting immediately after taking direction d.
    std::array<std::vector<Direction>, 4> pendingRoutes;
    std::array<bool, 4> hasPendingRoute{};

    void resetEpisode();
    void onStep(const Level& level, Direction taken, const State& after);
};

// Whether an Exploring state has a safe route (as in fastestSafeRouteFrom) that reaches the
// exit in time. Gives the same answer as replaying that route, but much faster.
bool hasSafeEscape(const Level& level, const LevelCache& levelCache, const State& state,
                   SafeMoveCache& scratch);

// Plain reference definition of safe moves: a legal move is safe iff after Level::step
// the state is Escaped, or it is Exploring and fastestSafeRouteFrom gives a route that,
// replayed with Level::step, ends in Escaped. If no legal move is safe, returns the
// plain legal moves (never an empty mask for an Exploring state with legal moves).
std::array<bool, 4> safeMovesReference(const Level& level, const State& state);

// Fast exact equivalent of safeMovesReference using distToExit pruning, single-move
// shortcut, generation-stamped A*, and optional per-slot route reuse.
std::array<bool, 4> safeMoves(const Level& level, const State& state,
                              const LevelCache* levelCache = nullptr,
                              SafeMoveCache* cache = nullptr);
