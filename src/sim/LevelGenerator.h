#pragma once

#include "sim/Level.h"
#include "world/RandomWalkGenerator.h"

#include <cstdint>

struct ShopConfig {
    bool enabled = false;
    int floorPerShop = 500;            // shops = clamp(round(floor / floorPerShop), 1, kMaxShops)
    double timeAmountFraction = 0.4;   // amount = max(1, round(fraction * fastest safe time to the exit)), so slack does not change it
    double minTimeRate = 0.2, maxTimeRate = 0.8;     // gold per unit of time, first unit, uniform per shop
    int timeStock = 2;
    double healthAmountFraction = 0.4; // of maxHealth, at least 1
    double minHealthRate = 0.125, maxHealthRate = 0.375; // gold per HP, uniform per shop
    int healthStock = 2;
    double priceGrowth = 0.25;         // priceStep = max(1, round(price * priceGrowth)); 0 growth -> step 0
    double priceScale = 1.0;           // multiplies both rates
};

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
    ShopConfig shops;
};

LevelConfig gameLevelConfig();
Level generateLevel(std::uint64_t seed, const LevelConfig& config = {});
