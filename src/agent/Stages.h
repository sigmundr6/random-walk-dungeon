#pragma once

#include "agent/TinyLevels.h"
#include "sim/LevelGenerator.h"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string_view>

enum class Stage {
    Tiny = 0,
    Small,
    Medium,
    Large,
    Full,
    // Extra stages for transfer evaluation only.
    Tight,
    Loose,
    Deadly,
    Huge,
    Count,
};

inline constexpr std::size_t kStageCount = static_cast<std::size_t>(Stage::Count);
inline constexpr std::size_t kBaseStageCount = 5;

struct StageInfo {
    const char* name;
    LevelConfig config;
    bool isBase;
};

inline LevelConfig makeStageConfig(Stage stage) {
    LevelConfig c;
    switch (stage) {
        case Stage::Tiny: return tinyLevelConfig();
        case Stage::Small:
            c.layout.width = 12;
            c.layout.height = 12;
            c.layout.floorFraction = 0.4;
            return c;
        case Stage::Medium:
            c.layout.width = 20;
            c.layout.height = 16;
            return c;
        case Stage::Large:
            c.layout.width = 40;
            c.layout.height = 28;
            return c;
        case Stage::Full: return c;
        case Stage::Tight: c.timeSlack = 2.5; return c;
        case Stage::Loose: c.timeSlack = 8.0; return c;
        case Stage::Deadly:
            c.monsterChance = 0.12;
            c.hazardChance = 0.15;
            return c;
        case Stage::Huge:
            c.layout.width = 120;
            c.layout.height = 80;
            return c;
        case Stage::Count: break;
    }
    throw std::invalid_argument("Invalid stage");
}

inline const std::array<StageInfo, kStageCount>& allStages() {
    static const std::array<StageInfo, kStageCount> kStages = {{
        {"tiny", makeStageConfig(Stage::Tiny), true},
        {"small", makeStageConfig(Stage::Small), true},
        {"medium", makeStageConfig(Stage::Medium), true},
        {"large", makeStageConfig(Stage::Large), true},
        {"full", makeStageConfig(Stage::Full), true},
        {"tight", makeStageConfig(Stage::Tight), false},
        {"loose", makeStageConfig(Stage::Loose), false},
        {"deadly", makeStageConfig(Stage::Deadly), false},
        {"huge", makeStageConfig(Stage::Huge), false},
    }};
    return kStages;
}

inline const StageInfo& stageInfo(int stageIndex) {
    if (stageIndex < 0 || static_cast<std::size_t>(stageIndex) >= kStageCount) {
        throw std::invalid_argument("Stage index out of range");
    }
    return allStages()[static_cast<std::size_t>(stageIndex)];
}

inline const char* stageName(int stageIndex) { return stageInfo(stageIndex).name; }

inline const LevelConfig& stageConfig(int stageIndex) { return stageInfo(stageIndex).config; }

inline int findStageIndex(std::string_view name) {
    const auto& stages = allStages();
    for (std::size_t i = 0; i < stages.size(); ++i) {
        if (name == stages[i].name) return static_cast<int>(i);
    }
    return -1;
}
