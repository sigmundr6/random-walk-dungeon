#pragma once

#include "agent/TinyLevels.h"
#include "sim/LevelGenerator.h"
#include "world/Random.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
    // Same nine stages with shops enabled (same seed -> same dungeon + shops).
    ShopTiny,
    ShopSmall,
    ShopMedium,
    ShopLarge,
    ShopFull,
    ShopTight,
    ShopLoose,
    ShopDeadly,
    ShopHuge,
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
        case Stage::ShopTiny:
            c = makeStageConfig(Stage::Tiny);
            c.shops.enabled = true;
            return c;
        case Stage::ShopSmall:
            c = makeStageConfig(Stage::Small);
            c.shops.enabled = true;
            return c;
        case Stage::ShopMedium:
            c = makeStageConfig(Stage::Medium);
            c.shops.enabled = true;
            return c;
        case Stage::ShopLarge:
            c = makeStageConfig(Stage::Large);
            c.shops.enabled = true;
            return c;
        case Stage::ShopFull:
            c = makeStageConfig(Stage::Full);
            c.shops.enabled = true;
            return c;
        case Stage::ShopTight:
            c = makeStageConfig(Stage::Tight);
            c.shops.enabled = true;
            return c;
        case Stage::ShopLoose:
            c = makeStageConfig(Stage::Loose);
            c.shops.enabled = true;
            return c;
        case Stage::ShopDeadly:
            c = makeStageConfig(Stage::Deadly);
            c.shops.enabled = true;
            return c;
        case Stage::ShopHuge:
            c = makeStageConfig(Stage::Huge);
            c.shops.enabled = true;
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
        {"shop_tiny", makeStageConfig(Stage::ShopTiny), false},
        {"shop_small", makeStageConfig(Stage::ShopSmall), false},
        {"shop_medium", makeStageConfig(Stage::ShopMedium), false},
        {"shop_large", makeStageConfig(Stage::ShopLarge), false},
        {"shop_full", makeStageConfig(Stage::ShopFull), false},
        {"shop_tight", makeStageConfig(Stage::ShopTight), false},
        {"shop_loose", makeStageConfig(Stage::ShopLoose), false},
        {"shop_deadly", makeStageConfig(Stage::ShopDeadly), false},
        {"shop_huge", makeStageConfig(Stage::ShopHuge), false},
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

// The same stage with its own time limit and danger, fixed by the level seed. The ranges stay
// inside the loose and deadly stages, so those two still test conditions never trained on.
inline LevelConfig variedConfig(LevelConfig config, std::uint64_t levelSeed) {
    Random random(levelSeed ^ 0xD1B54A32D192ED03ULL);
    const auto uniform = [&random](double low, double high) {
        return low + (high - low) * static_cast<double>(random.below(1'000'001)) / 1e6;
    };
    config.timeSlack = uniform(2.0, 7.0);
    config.monsterChance = uniform(0.0, 0.10);
    config.hazardChance = uniform(0.03, 0.13);
    return config;
}

// Training level config: optionally varies conditions, then with probability `shopFraction`
// (drawn from its own Random stream so other draws are unchanged) enables shops and, when
// `vary` is true, draws `priceScale` log-uniformly in [0.4, 2.0] and varies the amounts,
// stock and number of shops.
inline LevelConfig trainingConfig(int stage, std::uint64_t levelSeed, bool vary,
                                  double shopFraction) {
    LevelConfig config = vary ? variedConfig(stageConfig(stage), levelSeed) : stageConfig(stage);
    if (shopFraction > 0.0) {
        Random shopRandom(levelSeed ^ 0x94D049BB133111EBULL);
        const double u = static_cast<double>(shopRandom.below(1'000'000)) / 1e6;
        if (shopFraction >= 1.0 || u < shopFraction) {
            config.shops.enabled = true;
            if (vary) {
                const double logMin = std::log(0.4);
                const double logMax = std::log(2.0);
                const double p = static_cast<double>(shopRandom.below(1'000'001)) / 1e6;
                config.shops.priceScale = std::exp(logMin + (logMax - logMin) * p);
                // Also vary what shops sell and how many there are, so those numbers can be
                // tuned later without training again.
                const auto uniform = [&](double low, double high) {
                    return low + (high - low) *
                                     static_cast<double>(shopRandom.below(1'000'001)) / 1e6;
                };
                config.shops.timeAmountFraction = uniform(0.2, 0.6);
                config.shops.healthAmountFraction = uniform(0.20, 0.70);
                config.shops.timeStock = 1 + static_cast<int>(shopRandom.below(3));
                config.shops.healthStock = 1 + static_cast<int>(shopRandom.below(3));
                config.shops.floorPerShop = 300 + static_cast<int>(shopRandom.below(601));
            }
        }
    }
    return config;
}

// Evaluation-only shop overrides for balance tuning without rebuilding.
// Defaults are derived directly from a default ShopConfig.
struct ShopOverrides {
    double priceScale = ShopConfig{}.priceScale;
    double timeRateScale = 1.0;
    double healthRateScale = 1.0;
    double timeAmountFraction = ShopConfig{}.timeAmountFraction;
    double healthAmountFraction = ShopConfig{}.healthAmountFraction;
    int timeStock = ShopConfig{}.timeStock;
    int healthStock = ShopConfig{}.healthStock;
    int floorPerShop = ShopConfig{}.floorPerShop;
    double priceGrowth = ShopConfig{}.priceGrowth;
    bool buyingDisabled = false;
};

inline void validateShopOverrides(const ShopOverrides& o) {
    if (o.floorPerShop < 1) {
        throw std::invalid_argument("shop overrides: floorPerShop must be at least 1");
    }
    if (!(std::isfinite(o.timeAmountFraction) && o.timeAmountFraction > 0.0)) {
        throw std::invalid_argument(
            "shop overrides: timeAmountFraction must be finite and positive");
    }
    if (!(std::isfinite(o.timeRateScale) && o.timeRateScale >= 0.0)) {
        throw std::invalid_argument(
            "shop overrides: timeRateScale must be finite and non-negative");
    }
    if (o.timeStock < 0 || o.timeStock > 8) {
        throw std::invalid_argument("shop overrides: timeStock must be in [0, 8]");
    }
    if (!(std::isfinite(o.healthAmountFraction) && o.healthAmountFraction > 0.0)) {
        throw std::invalid_argument(
            "shop overrides: healthAmountFraction must be finite and positive");
    }
    if (!(std::isfinite(o.healthRateScale) && o.healthRateScale >= 0.0)) {
        throw std::invalid_argument(
            "shop overrides: healthRateScale must be finite and non-negative");
    }
    if (o.healthStock < 0 || o.healthStock > 8) {
        throw std::invalid_argument("shop overrides: healthStock must be in [0, 8]");
    }
    if (!(std::isfinite(o.priceGrowth) && o.priceGrowth >= 0.0)) {
        throw std::invalid_argument("shop overrides: priceGrowth must be finite and non-negative");
    }
    if (!(std::isfinite(o.priceScale) && o.priceScale > 0.0)) {
        throw std::invalid_argument("shop overrides: priceScale must be finite and positive");
    }
}

inline void applyShopOverrides(LevelConfig& config, const ShopOverrides& o) {
    validateShopOverrides(o);
    if (!config.shops.enabled) return;
    config.shops.priceScale = o.priceScale;
    config.shops.minTimeRate *= o.timeRateScale;
    config.shops.maxTimeRate *= o.timeRateScale;
    config.shops.minHealthRate *= o.healthRateScale;
    config.shops.maxHealthRate *= o.healthRateScale;
    config.shops.timeAmountFraction = o.timeAmountFraction;
    config.shops.healthAmountFraction = o.healthAmountFraction;
    config.shops.timeStock = o.timeStock;
    config.shops.healthStock = o.healthStock;
    config.shops.floorPerShop = o.floorPerShop;
    config.shops.priceGrowth = o.priceGrowth;
}

// Evaluation-only condition overrides (negative = keep the stage's value).
struct ConditionOverrides {
    double timeSlack = -1.0;
    double monsterChance = -1.0;
    double hazardChance = -1.0;
};

inline void validateConditionOverrides(const ConditionOverrides& o) {
    if (!std::isfinite(o.timeSlack)) {
        throw std::invalid_argument("condition overrides: timeSlack must be finite");
    }
    if (o.timeSlack >= 0.0 && o.timeSlack < 1.0) {
        throw std::invalid_argument("condition overrides: timeSlack must be at least 1");
    }
    if (!std::isfinite(o.monsterChance)) {
        throw std::invalid_argument("condition overrides: monsterChance must be finite");
    }
    if (o.monsterChance >= 0.0 && o.monsterChance > 1.0) {
        throw std::invalid_argument("condition overrides: monsterChance must be in [0, 1]");
    }
    if (!std::isfinite(o.hazardChance)) {
        throw std::invalid_argument("condition overrides: hazardChance must be finite");
    }
    if (o.hazardChance >= 0.0 && o.hazardChance > 1.0) {
        throw std::invalid_argument("condition overrides: hazardChance must be in [0, 1]");
    }
}

inline void applyConditionOverrides(LevelConfig& config, const ConditionOverrides& o) {
    validateConditionOverrides(o);
    if (o.timeSlack >= 0.0) config.timeSlack = o.timeSlack;
    if (o.monsterChance >= 0.0) config.monsterChance = o.monsterChance;
    if (o.hazardChance >= 0.0) config.hazardChance = o.hazardChance;
    if (!(config.monsterChance + config.potionChance <= 1.0)) {
        throw std::invalid_argument(
            "condition overrides: monsterChance + potionChance must be at most 1");
    }
    if (!(config.hazardChance + config.springChance <= 1.0)) {
        throw std::invalid_argument(
            "condition overrides: hazardChance + springChance must be at most 1");
    }
}

inline int findStageIndex(std::string_view name) {
    const auto& stages = allStages();
    for (std::size_t i = 0; i < stages.size(); ++i) {
        if (name == stages[i].name) return static_cast<int>(i);
    }
    return -1;
}
