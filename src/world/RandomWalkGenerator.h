#pragma once

#include "world/Dungeon.h"

#include <cstdint>

struct RandomWalkConfig {
    int width = 160;
    int height = 110;
    // Share of the map to carve into floor before stopping.
    double floorFraction = 0.36;
    // Steps each walker takes before a new one starts elsewhere.
    int stepsPerWalker = 120;
    // Chance per step of picking a new direction. Lower values give longer,
    // straighter passages; 1.0 gives round, blobby caves.
    double turnChance = 0.4;
};

// Carves a cave with a series of random walks. Each walker starts on the carved
// floor nearest to a random point of the map. Starting on floor keeps the whole
// cave connected; the random point spreads it over the map instead of wearing
// one big hole in the middle. The same seed and config always give the same dungeon.
Dungeon generateRandomWalkDungeon(std::uint64_t seed, const RandomWalkConfig& config = {});
