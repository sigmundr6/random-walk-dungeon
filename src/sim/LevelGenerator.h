#pragma once

#include "sim/Level.h"
#include "world/RandomWalkGenerator.h"

#include <cstdint>

struct LevelConfig {
    RandomWalkConfig layout;
    int maxHealth = 20;
    int minTravelTime = 1, maxTravelTime = 5;           // sampled separately per direction
    double oneWayChance = 0.05;                         // per pair of adjacent floor tiles
    double hazardChance = 0.10, springChance = 0.05;    // environment, exclusive
    int minEnvironment = 1, maxEnvironment = 3;         // size of the health change
    double monsterChance = 0.06, potionChance = 0.04;   // encounter, exclusive
    int minEncounter = 2, maxEncounter = 8;
    double goldChance = 0.25;
    int minGold = 1, maxGold = 10;
    // Time limit = ceil(slack * fastest safe time to the exit). Loose enough to
    // explore, tight enough that collecting everything is out of reach.
    double timeSlack = 5.0;
};

Level generateLevel(std::uint64_t seed, const LevelConfig& config = {});
