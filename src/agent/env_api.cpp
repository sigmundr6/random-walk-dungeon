#include "agent/env_api.h"

#include "agent/BatchEnv.h"
#include "agent/DestEnv.h"
#include "agent/DestSearch.h"
#include "agent/ExactSolver.h"
#include "agent/GreedyPlayer.h"
#include "agent/Observation.h"
#include "agent/Stages.h"
#include "sim/LevelGenerator.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <string>
#include <thread>
#include <vector>

struct DungeonBatchEnv {
    BatchEnv impl;

    DungeonBatchEnv(int numEnvs, int numThreads, std::uint64_t seed,
                    const std::vector<float>& weights)
        : impl(numEnvs, numThreads, seed, weights) {}

    DungeonBatchEnv(int numEnvs, int numThreads, const std::vector<EvalEpisodeSpec>& specs)
        : impl(numEnvs, numThreads, specs) {}
};

struct DungeonDestEnv {
    DestEnv impl;

    DungeonDestEnv(int numEnvs, int numThreads, std::uint64_t seed,
                   const std::vector<float>& weights)
        : impl(numEnvs, numThreads, seed, weights) {}

    DungeonDestEnv(int numEnvs, int numThreads, const std::vector<EvalEpisodeSpec>& specs)
        : impl(numEnvs, numThreads, specs) {}
};

struct DungeonDestSearch {
    DestSearch impl;

    DungeonDestSearch(int numGames, int numThreads, const DestSearchConfig& cfg,
                      const std::vector<float>& weights)
        : impl(numGames, numThreads, cfg, weights) {}

    DungeonDestSearch(int numGames, int numThreads, const DestSearchConfig& cfg,
                      const std::vector<EvalEpisodeSpec>& specs)
        : impl(numGames, numThreads, cfg, specs) {}
};

namespace {

thread_local std::string g_lastError;
thread_local std::string g_levelJson;

void setError(const std::string& msg) { g_lastError = msg; }
void clearError() { g_lastError.clear(); }

ConditionOverrides convertConditionOverrides(const DungeonConditions* c) {
    ConditionOverrides out;
    if (!c) return out;
    out.timeSlack = c->time_slack;
    out.monsterChance = c->monster_chance;
    out.hazardChance = c->hazard_chance;
    return out;
}

Level generateWithConditions(int stage, std::uint64_t seed, const DungeonConditions* conditions) {
    LevelConfig cfg = stageConfig(stage);
    if (conditions) {
        applyConditionOverrides(cfg, convertConditionOverrides(conditions));
    }
    return generateLevel(seed, cfg);
}

void writeTraceRow(int32_t* dst, const State& s) {
    dst[0] = static_cast<int32_t>(s.position.x);
    dst[1] = static_cast<int32_t>(s.position.y);
    dst[2] = static_cast<int32_t>(s.timeLeft);
    dst[3] = static_cast<int32_t>(s.health);
    dst[4] = static_cast<int32_t>(s.gold);
    dst[5] = static_cast<int32_t>(s.status);
}

std::string serializeLevelJson(const Level& level) {
    const Dungeon& d = level.dungeon();
    const int w = d.width();
    const int h = d.height();
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);

    int64_t totalGold = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const Position p{x, y};
            if (d.isWalkable(p)) {
                totalGold += level.contents(p).gold;
            }
        }
    }

    std::string out;
    out.reserve(n * 16 + 256);
    out += "{\"width\":";
    out += std::to_string(w);
    out += ",\"height\":";
    out += std::to_string(h);
    out += ",\"start\":[";
    out += std::to_string(level.start().x);
    out += ',';
    out += std::to_string(level.start().y);
    out += "],\"exit\":[";
    out += std::to_string(level.exit().x);
    out += ',';
    out += std::to_string(level.exit().y);
    out += "],\"maxHealth\":";
    out += std::to_string(level.maxHealth());
    out += ",\"timeLimit\":";
    out += std::to_string(level.timeLimit());
    out += ",\"totalGold\":";
    out += std::to_string(totalGold);

    out += ",\"tiles\":[";
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (x != 0 || y != 0) out += ',';
            const Tile t = d.at({x, y});
            const int code = (t == Tile::Wall) ? 1 : (t == Tile::Floor ? 2 : 0);
            out += static_cast<char>('0' + code);
        }
    }

    out += "],\"env\":[";
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (x != 0 || y != 0) out += ',';
            out += std::to_string(level.contents({x, y}).environment);
        }
    }

    out += "],\"enc\":[";
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (x != 0 || y != 0) out += ',';
            out += std::to_string(level.contents({x, y}).encounter);
        }
    }

    out += "],\"gold\":[";
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (x != 0 || y != 0) out += ',';
            out += std::to_string(level.contents({x, y}).gold);
        }
    }

    out += "],\"cost\":[";
    bool firstCost = true;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const Position p{x, y};
            for (const Direction dir : kAllDirections) {
                if (!firstCost) out += ',';
                firstCost = false;
                const int c = level.travelTime(p, dir);
                out += (c == kImpassable) ? "-1" : std::to_string(c);
            }
        }
    }

    out += "],\"shops\":[";
    const auto& shops = level.shops();
    for (std::size_t s = 0; s < shops.size(); ++s) {
        if (s != 0) out += ',';
        const Shop& shop = shops[s];
        out += "{\"x\":";
        out += std::to_string(shop.position.x);
        out += ",\"y\":";
        out += std::to_string(shop.position.y);
        out += ",\"offers\":[";
        for (int i = 0; i < kShopItems; ++i) {
            if (i != 0) out += ',';
            const ShopOffer& offer = shop.offers[static_cast<std::size_t>(i)];
            out += "{\"amount\":";
            out += std::to_string(offer.amount);
            out += ",\"price\":";
            out += std::to_string(offer.price);
            out += ",\"priceStep\":";
            out += std::to_string(offer.priceStep);
            out += ",\"stock\":";
            out += std::to_string(offer.stock);
            out += '}';
        }
        out += "]}";
    }
    out += "]}";
    return out;
}

int runGreedyOnLevel(int stage, std::uint64_t seed) {
    const Level level = generateLevel(seed, stageConfig(stage));
    State state = level.initialState();
    GreedyPlayer player;
    while (state.status == Status::Exploring) {
        const Direction move = player.nextMove(level, state);
        if (!level.step(state, move)) break;
    }
    return score(state);
}

int runOptimalOnLevel(int stage, std::uint64_t seed) {
    const Level level = generateLevel(seed, stageConfig(stage));
    const Dungeon& dungeon = level.dungeon();
    int oneTimeCount = 0;
    for (int y = 0; y < dungeon.height(); ++y) {
        for (int x = 0; x < dungeon.width(); ++x) {
            const Position p{x, y};
            if (!dungeon.isWalkable(p)) continue;
            const TileContents& c = level.contents(p);
            if (c.encounter != 0 || c.gold > 0) {
                if (++oneTimeCount > 32) return -1;
            }
        }
    }
    for (const Shop& shop : level.shops()) {
        for (const ShopOffer& offer : shop.offers) {
            if (offer.stock > 0) {
                oneTimeCount += offer.stock;
                if (oneTimeCount > 32) return -1;
            }
        }
    }
    return solveExactly(level).bestScore;
}

template <typename Fn>
int runScoreBatch(int count, const int32_t* stages, const uint64_t* seeds, int numThreads,
                  int32_t* outScores, Fn&& fn) {
    clearError();
    if (count < 0) {
        setError("count must be non-negative");
        return -1;
    }
    if (count == 0) return 0;
    if (!stages || !seeds || !outScores) {
        setError("stages, seeds, and out_scores must not be null");
        return -1;
    }
    try {
        for (int i = 0; i < count; ++i) {
            (void)stageInfo(stages[i]);
        }
        int threads = numThreads;
        if (threads <= 0) {
            const unsigned int hw = std::thread::hardware_concurrency();
            threads = hw == 0 ? 1 : static_cast<int>(hw);
        }
        threads = std::max(1, std::min(threads, count));

        std::atomic<int> nextIdx{0};
        std::atomic<bool> failed{false};
        std::string errMsg;
        std::mutex errMutex;

        auto worker = [&]() {
            for (;;) {
                const int i = nextIdx.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                try {
                    outScores[i] = fn(stages[i], seeds[i]);
                } catch (const std::exception& e) {
                    if (!failed.exchange(true)) {
                        std::lock_guard<std::mutex> lock(errMutex);
                        errMsg = e.what();
                    }
                    break;
                }
            }
        };

        if (threads == 1) {
            worker();
        } else {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<std::size_t>(threads - 1));
            for (int t = 1; t < threads; ++t) pool.emplace_back(worker);
            worker();
            for (std::thread& t : pool) t.join();
        }

        if (failed.load()) {
            setError(errMsg);
            return -1;
        }
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

}  // namespace

extern "C" {

DUNGEON_API int dungeon_near_size(void) { return kNearSize; }
DUNGEON_API int dungeon_near_channels(void) { return kNearChannels; }
DUNGEON_API int dungeon_far_size(void) { return kFarSize; }
DUNGEON_API int dungeon_far_channels(void) { return kFarChannels; }
DUNGEON_API int dungeon_num_features(void) { return kNumberFeatures; }
DUNGEON_API int dungeon_num_actions(void) { return kNumActions; }
DUNGEON_API int dungeon_stage_count(void) { return static_cast<int>(kStageCount); }
DUNGEON_API int dungeon_base_stage_count(void) { return static_cast<int>(kBaseStageCount); }

DUNGEON_API const char* dungeon_stage_name(int stage) {
    if (stage < 0 || static_cast<std::size_t>(stage) >= kStageCount) return nullptr;
    return allStages()[static_cast<std::size_t>(stage)].name;
}

DUNGEON_API const char* dungeon_near_channel_name(int ch) {
    if (ch < 0 || ch >= kNearChannels) return nullptr;
    return kNearChannelNames[static_cast<std::size_t>(ch)];
}

DUNGEON_API const char* dungeon_far_channel_name(int ch) {
    if (ch < 0 || ch >= kFarChannels) return nullptr;
    return kFarChannelNames[static_cast<std::size_t>(ch)];
}

DUNGEON_API const char* dungeon_number_name(int idx) {
    if (idx < 0 || idx >= kNumberFeatures) return nullptr;
    return kNumberFeatureNames[static_cast<std::size_t>(idx)];
}

DUNGEON_API const char* dungeon_last_error(void) { return g_lastError.c_str(); }

DUNGEON_API DungeonBatchEnv* dungeon_env_create_train(int num_envs, int num_threads, uint64_t seed,
                                                      const float* stage_weights, int num_weights) {
    clearError();
    try {
        std::vector<float> weights;
        if (stage_weights && num_weights > 0) {
            weights.assign(stage_weights, stage_weights + num_weights);
        } else if (stage_weights && num_weights <= 0) {
            setError("num_weights must be positive when stage_weights is provided");
            return nullptr;
        }
        return new DungeonBatchEnv(num_envs, num_threads, seed, weights);
    } catch (const std::exception& e) {
        setError(e.what());
        return nullptr;
    }
}

DUNGEON_API DungeonBatchEnv* dungeon_env_create_eval(int num_envs, int num_threads,
                                                     const int32_t* stages, const uint64_t* seeds) {
    clearError();
    try {
        if (num_envs <= 0 || !stages || !seeds) {
            setError("Invalid arguments to dungeon_env_create_eval");
            return nullptr;
        }
        std::vector<EvalEpisodeSpec> specs(static_cast<std::size_t>(num_envs));
        for (int i = 0; i < num_envs; ++i) {
            specs[static_cast<std::size_t>(i)] = EvalEpisodeSpec{stages[i], seeds[i]};
        }
        return new DungeonBatchEnv(num_envs, num_threads, specs);
    } catch (const std::exception& e) {
        setError(e.what());
        return nullptr;
    }
}

DUNGEON_API void dungeon_env_destroy(DungeonBatchEnv* env) { delete env; }

DUNGEON_API int dungeon_env_set_stage_weights(DungeonBatchEnv* env, const float* weights,
                                              int count) {
    clearError();
    if (!env) {
        setError("env is null");
        return -1;
    }
    try {
        env->impl.setStageWeights(weights, count);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_env_set_vary_conditions(DungeonBatchEnv* env, int vary) {
    clearError();
    if (!env) {
        setError("env is null");
        return -1;
    }
    try {
        env->impl.setVaryConditions(vary != 0);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_env_set_safe_mask(DungeonBatchEnv* env, int enabled) {
    clearError();
    if (!env) {
        setError("env is null");
        return -1;
    }
    try {
        env->impl.setSafeMask(enabled != 0);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_env_teacher(DungeonBatchEnv* env, const uint8_t* select,
                                    int32_t* action_out, float* return_out) {
    clearError();
    if (!env) {
        setError("env is null");
        return -1;
    }
    try {
        env->impl.teacher(select, action_out, return_out);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_env_reset(DungeonBatchEnv* env, float* near_out, float* far_out,
                                  float* numbers_out, uint8_t* legal_mask_out) {
    clearError();
    if (!env) {
        setError("env is null");
        return -1;
    }
    try {
        env->impl.reset(near_out, far_out, numbers_out, legal_mask_out);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_env_step(DungeonBatchEnv* env, const int32_t* actions, float* near_out,
                                 float* far_out, float* numbers_out, uint8_t* legal_mask_out,
                                 float* reward_out, uint8_t* done_out, int32_t* score_out,
                                 int32_t* gold_out, int32_t* status_out, int32_t* moves_out,
                                 uint64_t* seed_out, int32_t* stage_out, int32_t* total_gold_out) {
    clearError();
    if (!env) {
        setError("env is null");
        return -1;
    }
    try {
        StepBuffers buffers;
        buffers.nearOut = near_out;
        buffers.farOut = far_out;
        buffers.numbersOut = numbers_out;
        buffers.legalMask = legal_mask_out;
        buffers.rewards = reward_out;
        buffers.dones = done_out;
        buffers.infoScore = score_out;
        buffers.infoGold = gold_out;
        buffers.infoStatus = status_out;
        buffers.infoMoves = moves_out;
        buffers.infoSeed = seed_out;
        buffers.infoStage = stage_out;
        buffers.infoTotalGold = total_gold_out;
        env->impl.step(actions, buffers);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_greedy_score(int stage, uint64_t seed) {
    clearError();
    try {
        return runGreedyOnLevel(stage, seed);
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_optimal_score(int stage, uint64_t seed) {
    clearError();
    try {
        return runOptimalOnLevel(stage, seed);
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_greedy_scores_batch(int count, const int32_t* stages,
                                            const uint64_t* seeds, int num_threads,
                                            int32_t* out_scores) {
    return runScoreBatch(count, stages, seeds, num_threads, out_scores, runGreedyOnLevel);
}

DUNGEON_API int dungeon_optimal_scores_batch(int count, const int32_t* stages,
                                             const uint64_t* seeds, int num_threads,
                                             int32_t* out_scores) {
    return runScoreBatch(count, stages, seeds, num_threads, out_scores, runOptimalOnLevel);
}

DUNGEON_API int dungeon_dest_slots(void) { return kDestSlots; }
DUNGEON_API int dungeon_dest_features(void) { return kDestFeatures; }

DUNGEON_API const char* dungeon_dest_feature_name(int idx) {
    if (idx < 0 || idx >= kDestFeatures) return nullptr;
    return kDestFeatureNames[static_cast<std::size_t>(idx)];
}

DUNGEON_API DungeonDestEnv* dungeon_dest_create_train(int num_envs, int num_threads, uint64_t seed,
                                                      const float* stage_weights, int num_weights) {
    clearError();
    try {
        std::vector<float> weights;
        if (stage_weights && num_weights > 0) {
            weights.assign(stage_weights, stage_weights + num_weights);
        } else if (stage_weights && num_weights <= 0) {
            setError("num_weights must be positive when stage_weights is provided");
            return nullptr;
        }
        return new DungeonDestEnv(num_envs, num_threads, seed, weights);
    } catch (const std::exception& e) {
        setError(e.what());
        return nullptr;
    }
}

DUNGEON_API DungeonDestEnv* dungeon_dest_create_eval(int num_envs, int num_threads,
                                                     const int32_t* stages, const uint64_t* seeds) {
    clearError();
    try {
        if (num_envs <= 0 || !stages || !seeds) {
            setError("Invalid arguments to dungeon_dest_create_eval");
            return nullptr;
        }
        std::vector<EvalEpisodeSpec> specs(static_cast<std::size_t>(num_envs));
        for (int i = 0; i < num_envs; ++i) {
            specs[static_cast<std::size_t>(i)] = EvalEpisodeSpec{stages[i], seeds[i]};
        }
        return new DungeonDestEnv(num_envs, num_threads, specs);
    } catch (const std::exception& e) {
        setError(e.what());
        return nullptr;
    }
}

DUNGEON_API void dungeon_dest_destroy(DungeonDestEnv* env) { delete env; }

DUNGEON_API int dungeon_dest_set_stage_weights(DungeonDestEnv* env, const float* weights,
                                               int count) {
    clearError();
    if (!env) {
        setError("env is null");
        return -1;
    }
    try {
        env->impl.setStageWeights(weights, count);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_dest_set_vary_conditions(DungeonDestEnv* env, int vary) {
    clearError();
    if (!env) {
        setError("env is null");
        return -1;
    }
    try {
        env->impl.setVaryConditions(vary != 0);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

namespace {

ShopOverrides convertShopOverrides(const DungeonShopOverrides* o) {
    if (!o) {
        throw std::invalid_argument("shop overrides pointer is null");
    }
    ShopOverrides out;
    out.priceScale = o->price_scale;
    out.timeRateScale = o->time_rate_scale;
    out.healthRateScale = o->health_rate_scale;
    out.timeAmountFraction = o->time_amount_fraction;
    out.healthAmountFraction = o->health_amount_fraction;
    out.timeStock = o->time_stock;
    out.healthStock = o->health_stock;
    out.floorPerShop = o->floor_per_shop;
    out.priceGrowth = o->price_growth;
    out.buyingDisabled = (o->buying_disabled != 0);
    return out;
}

}  // namespace

DUNGEON_API int dungeon_dest_set_shop_fraction(DungeonDestEnv* env, double fraction) {
    clearError();
    if (!env) {
        setError("env is null");
        return -1;
    }
    try {
        env->impl.setShopFraction(fraction);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API void dungeon_default_shop_overrides(DungeonShopOverrides* out) {
    if (!out) return;
    const ShopOverrides d;
    out->price_scale = d.priceScale;
    out->time_rate_scale = d.timeRateScale;
    out->health_rate_scale = d.healthRateScale;
    out->time_amount_fraction = d.timeAmountFraction;
    out->health_amount_fraction = d.healthAmountFraction;
    out->time_stock = d.timeStock;
    out->health_stock = d.healthStock;
    out->floor_per_shop = d.floorPerShop;
    out->price_growth = d.priceGrowth;
    out->buying_disabled = d.buyingDisabled ? 1 : 0;
}

DUNGEON_API int dungeon_dest_set_shop_overrides(DungeonDestEnv* env,
                                                const DungeonShopOverrides* overrides) {
    clearError();
    if (!env) {
        setError("env is null");
        return -1;
    }
    try {
        env->impl.setShopOverrides(convertShopOverrides(overrides));
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_dest_reset(DungeonDestEnv* env, float* near_out, float* far_out,
                                   float* numbers_out, uint8_t* mask_out, float* cand_out,
                                   float* pair_out, int32_t* cell_out) {
    clearError();
    if (!env) {
        setError("env is null");
        return -1;
    }
    try {
        env->impl.reset(near_out, far_out, numbers_out, mask_out, cand_out, pair_out, cell_out);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_dest_step(DungeonDestEnv* env, const int32_t* actions, float* near_out,
                                  float* far_out, float* numbers_out, uint8_t* mask_out,
                                  float* cand_out, float* pair_out, int32_t* cell_out,
                                  float* reward_out, uint8_t* done_out, int32_t* score_out,
                                  int32_t* gold_out, int32_t* status_out, int32_t* moves_out,
                                  int32_t* decisions_out, uint64_t* seed_out, int32_t* stage_out,
                                  int32_t* total_gold_out, int32_t* time_units_bought_out,
                                  int32_t* health_units_bought_out, int32_t* gold_spent_out,
                                  int32_t* damage_taken_out, int32_t* final_health_out,
                                  int32_t* guarded_gold_out) {
    clearError();
    if (!env) {
        setError("env is null");
        return -1;
    }
    try {
        DestStepBuffers buffers;
        buffers.nearOut = near_out;
        buffers.farOut = far_out;
        buffers.numbersOut = numbers_out;
        buffers.maskOut = mask_out;
        buffers.candOut = cand_out;
        buffers.pairOut = pair_out;
        buffers.cellOut = cell_out;
        buffers.rewards = reward_out;
        buffers.dones = done_out;
        buffers.infoScore = score_out;
        buffers.infoGold = gold_out;
        buffers.infoStatus = status_out;
        buffers.infoMoves = moves_out;
        buffers.infoDecisions = decisions_out;
        buffers.infoSeed = seed_out;
        buffers.infoStage = stage_out;
        buffers.infoTotalGold = total_gold_out;
        buffers.infoTimeUnitsBought = time_units_bought_out;
        buffers.infoHealthUnitsBought = health_units_bought_out;
        buffers.infoGoldSpent = gold_spent_out;
        buffers.infoDamageTaken = damage_taken_out;
        buffers.infoFinalHealth = final_health_out;
        buffers.infoGuardedGold = guarded_gold_out;
        env->impl.step(actions, buffers);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

namespace {

DestSearchConfig convertSearchOptions(const DungeonSearchOptions* opts) {
    DestSearchConfig cfg;
    if (!opts) return cfg;
    cfg.sims = opts->sims;
    cfg.topM = opts->top_m;
    if (opts->leaf_mode == 0) {
        cfg.leafMode = DestLeafMode::Value;
    } else if (opts->leaf_mode == 1) {
        cfg.leafMode = DestLeafMode::Playout;
    } else {
        throw std::invalid_argument("leaf_mode must be 0 (value) or 1 (playout)");
    }
    if (opts->backup_mode == 0) {
        cfg.backupMode = DestBackupMode::Mean;
    } else if (opts->backup_mode == 1) {
        cfg.backupMode = DestBackupMode::Max;
    } else {
        throw std::invalid_argument("backup_mode must be 0 (mean) or 1 (max)");
    }
    cfg.gumbelScale = opts->gumbel_scale;
    cfg.maxVisitInit = opts->max_visit_init;
    cfg.valueScale = opts->value_scale;
    cfg.maxNodes = opts->max_nodes;
    cfg.seed = opts->seed;
    cfg.varyConditions = (opts->vary_conditions != 0);
    return cfg;
}

}  // namespace

DUNGEON_API DungeonDestSearch* dungeon_search_create_train(
    int num_games, int num_threads, const DungeonSearchOptions* opts,
    const float* stage_weights, int num_weights) {
    clearError();
    try {
        std::vector<float> weights;
        if (stage_weights && num_weights > 0) {
            weights.assign(stage_weights, stage_weights + num_weights);
        } else if (stage_weights && num_weights <= 0) {
            setError("num_weights must be positive when stage_weights is provided");
            return nullptr;
        }
        return new DungeonDestSearch(num_games, num_threads, convertSearchOptions(opts), weights);
    } catch (const std::exception& e) {
        setError(e.what());
        return nullptr;
    }
}

DUNGEON_API DungeonDestSearch* dungeon_search_create_eval(
    int num_games, int num_threads, const DungeonSearchOptions* opts,
    const int32_t* stages, const uint64_t* seeds) {
    clearError();
    try {
        if (num_games <= 0 || !stages || !seeds) {
            setError("Invalid arguments to dungeon_search_create_eval");
            return nullptr;
        }
        std::vector<EvalEpisodeSpec> specs(static_cast<std::size_t>(num_games));
        for (int i = 0; i < num_games; ++i) {
            specs[static_cast<std::size_t>(i)] = EvalEpisodeSpec{stages[i], seeds[i]};
        }
        return new DungeonDestSearch(num_games, num_threads, convertSearchOptions(opts), specs);
    } catch (const std::exception& e) {
        setError(e.what());
        return nullptr;
    }
}

DUNGEON_API void dungeon_search_destroy(DungeonDestSearch* search) { delete search; }

DUNGEON_API int dungeon_search_set_stage_weights(DungeonDestSearch* search,
                                                 const float* weights, int count) {
    clearError();
    if (!search) {
        setError("search is null");
        return -1;
    }
    try {
        search->impl.setStageWeights(weights, count);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_search_set_vary_conditions(DungeonDestSearch* search, int vary) {
    clearError();
    if (!search) {
        setError("search is null");
        return -1;
    }
    try {
        search->impl.setVaryConditions(vary != 0);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_search_set_shop_fraction(DungeonDestSearch* search, double fraction) {
    clearError();
    if (!search) {
        setError("search is null");
        return -1;
    }
    try {
        search->impl.setShopFraction(fraction);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_search_set_shop_overrides(DungeonDestSearch* search,
                                                  const DungeonShopOverrides* overrides) {
    clearError();
    if (!search) {
        setError("search is null");
        return -1;
    }
    try {
        search->impl.setShopOverrides(convertShopOverrides(overrides));
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_search_set_conditions(DungeonDestSearch* search,
                                              const DungeonConditions* conditions) {
    clearError();
    if (!search) {
        setError("search is null");
        return -1;
    }
    try {
        search->impl.setConditionOverrides(convertConditionOverrides(conditions));
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_search_set_record_actions(DungeonDestSearch* search, int enabled) {
    clearError();
    if (!search) {
        setError("search is null");
        return -1;
    }
    try {
        search->impl.setRecordActions(enabled != 0);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_search_actions(DungeonDestSearch* search, int game, int32_t* out,
                                       int capacity) {
    clearError();
    if (!search) {
        setError("search is null");
        return -1;
    }
    if (game < 0 || game >= search->impl.numGames()) {
        setError("game index out of range");
        return -1;
    }
    if (capacity < 0) {
        setError("capacity must be non-negative");
        return -1;
    }
    if (capacity > 0 && !out) {
        setError("out must not be null when capacity > 0");
        return -1;
    }
    try {
        const auto& log = search->impl.gameActions(game);
        const int total = static_cast<int>(log.size());
        const int n = std::min(total, capacity);
        if (n > 0) {
            std::memcpy(out, log.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
        }
        return total;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_search_decision_ends(DungeonDestSearch* search, int game, int32_t* out,
                                             int capacity) {
    clearError();
    if (!search) {
        setError("search is null");
        return -1;
    }
    if (game < 0 || game >= search->impl.numGames()) {
        setError("game index out of range");
        return -1;
    }
    if (capacity < 0) {
        setError("capacity must be non-negative");
        return -1;
    }
    if (capacity > 0 && !out) {
        setError("out must not be null when capacity > 0");
        return -1;
    }
    try {
        const auto& ends = search->impl.gameDecisionEnds(game);
        const int total = static_cast<int>(ends.size());
        const int n = std::min(total, capacity);
        if (n > 0) {
            std::memcpy(out, ends.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
        }
        return total;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API const char* dungeon_level_json(int stage, uint64_t seed,
                                           const DungeonConditions* conditions) {
    clearError();
    try {
        const Level level = generateWithConditions(stage, seed, conditions);
        g_levelJson = serializeLevelJson(level);
        return g_levelJson.c_str();
    } catch (const std::exception& e) {
        setError(e.what());
        return nullptr;
    }
}

DUNGEON_API int dungeon_greedy_actions(int stage, uint64_t seed,
                                       const DungeonConditions* conditions, int32_t* out,
                                       int capacity) {
    clearError();
    if (capacity < 0) {
        setError("capacity must be non-negative");
        return -1;
    }
    if (capacity > 0 && !out) {
        setError("out must not be null when capacity > 0");
        return -1;
    }
    try {
        const Level level = generateWithConditions(stage, seed, conditions);
        State state = level.initialState();
        GreedyPlayer player;
        std::vector<int32_t> actions;
        while (state.status == Status::Exploring) {
            const Direction move = player.nextMove(level, state);
            if (!level.step(state, move)) break;
            actions.push_back(static_cast<int32_t>(move));
        }
        const int total = static_cast<int>(actions.size());
        const int n = std::min(total, capacity);
        if (n > 0) {
            std::memcpy(out, actions.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
        }
        return total;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_replay(int stage, uint64_t seed, const DungeonConditions* conditions,
                               const int32_t* actions, int count, int32_t* trace_out) {
    clearError();
    if (count < 0) {
        setError("count must be non-negative");
        return -1;
    }
    if (count > 0 && !actions) {
        setError("actions must not be null when count > 0");
        return -1;
    }
    if (!trace_out) {
        setError("trace_out must not be null");
        return -1;
    }
    try {
        const Level level = generateWithConditions(stage, seed, conditions);
        State state = level.initialState();
        writeTraceRow(trace_out, state);
        int applied = 0;
        for (int i = 0; i < count; ++i) {
            const int32_t a = actions[i];
            bool ok = false;
            if (a >= 0 && a <= 3) {
                ok = level.step(state, static_cast<Direction>(a));
            } else if (a == 4) {
                ok = level.buy(state, ShopItem::Time);
            } else if (a == 5) {
                ok = level.buy(state, ShopItem::Health);
            }
            if (!ok) break;
            ++applied;
            writeTraceRow(trace_out + static_cast<std::size_t>(applied) * 6, state);
        }
        return applied;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_search_reset(DungeonDestSearch* search) {
    clearError();
    if (!search) {
        setError("search is null");
        return -1;
    }
    try {
        search->impl.reset();
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int dungeon_search_advance(
    DungeonDestSearch* search,
    int prev_count, const float* prev_logits, const float* prev_values,
    int32_t* eval_count_out, int32_t* eval_game_ids_out,
    float* eval_near_out, float* eval_far_out, float* eval_numbers_out,
    uint8_t* eval_mask_out, float* eval_cand_out, float* eval_pair_out,
    int32_t* eval_cell_out,
    int32_t* done_count_out, int32_t* done_game_ids_out,
    int32_t* done_score_out, int32_t* done_gold_out, int32_t* done_status_out,
    int32_t* done_moves_out, int32_t* done_decisions_out,
    uint64_t* done_seed_out, int32_t* done_stage_out,
    int32_t* done_total_gold_out, int32_t* done_init_playout_score_out,
    int32_t* dec_count_out, int32_t* dec_game_ids_out,
    float* dec_near_out, float* dec_far_out, float* dec_numbers_out,
    uint8_t* dec_mask_out, float* dec_cand_out, float* dec_pair_out,
    int32_t* dec_cell_out, float* dec_policy_out, int32_t* dec_action_out,
    int32_t* dec_gold_out, float* dec_scale_out,
    int32_t* done_time_units_bought_out, int32_t* done_health_units_bought_out,
    int32_t* done_gold_spent_out, int32_t* done_damage_taken_out,
    int32_t* done_final_health_out, int32_t* done_guarded_gold_out) {
    clearError();
    if (!search) {
        setError("search is null");
        return -1;
    }
    try {
        DestSearchBuffers b;
        b.evalCount = eval_count_out;
        b.evalGameIds = eval_game_ids_out;
        b.evalNear = eval_near_out;
        b.evalFar = eval_far_out;
        b.evalNumbers = eval_numbers_out;
        b.evalMask = eval_mask_out;
        b.evalCand = eval_cand_out;
        b.evalPair = eval_pair_out;
        b.evalCell = eval_cell_out;
        b.doneCount = done_count_out;
        b.doneGameIds = done_game_ids_out;
        b.doneScore = done_score_out;
        b.doneGold = done_gold_out;
        b.doneStatus = done_status_out;
        b.doneMoves = done_moves_out;
        b.doneDecisions = done_decisions_out;
        b.doneSeed = done_seed_out;
        b.doneStage = done_stage_out;
        b.doneTotalGold = done_total_gold_out;
        b.doneInitialPlayoutScore = done_init_playout_score_out;
        b.doneTimeUnitsBought = done_time_units_bought_out;
        b.doneHealthUnitsBought = done_health_units_bought_out;
        b.doneGoldSpent = done_gold_spent_out;
        b.doneDamageTaken = done_damage_taken_out;
        b.doneFinalHealth = done_final_health_out;
        b.doneGuardedGold = done_guarded_gold_out;
        b.decCount = dec_count_out;
        b.decGameIds = dec_game_ids_out;
        b.decNear = dec_near_out;
        b.decFar = dec_far_out;
        b.decNumbers = dec_numbers_out;
        b.decMask = dec_mask_out;
        b.decCand = dec_cand_out;
        b.decPair = dec_pair_out;
        b.decCell = dec_cell_out;
        b.decPolicy = dec_policy_out;
        b.decAction = dec_action_out;
        b.decGold = dec_gold_out;
        b.decScale = dec_scale_out;
        search->impl.advance(prev_count, prev_logits, prev_values, b);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

DUNGEON_API int64_t dungeon_search_total_net_evals(DungeonDestSearch* search) {
    if (!search) return -1;
    return search->impl.totalNetEvals();
}

DUNGEON_API int64_t dungeon_search_total_decisions(DungeonDestSearch* search) {
    if (!search) return -1;
    return search->impl.totalDecisions();
}

DUNGEON_API int32_t dungeon_search_game_max_nodes(DungeonDestSearch* search, int game_idx) {
    if (!search || game_idx < 0 || game_idx >= search->impl.numGames()) return -1;
    return static_cast<int32_t>(search->impl.gameMaxNodeCount(game_idx));
}

}  // extern "C"
