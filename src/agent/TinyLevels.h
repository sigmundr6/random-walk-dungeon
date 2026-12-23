#pragma once

#include "sim/LevelGenerator.h"

inline LevelConfig tinyLevelConfig() {
    LevelConfig config;
    config.layout.width = 7;
    config.layout.height = 7;
    config.layout.floorFraction = 0.5;
    return config;
}
