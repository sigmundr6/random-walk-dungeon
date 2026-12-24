#include "agent/env_api.h"

#include "agent/BatchEnv.h"
#include "agent/DestEnv.h"
#include "agent/ExactSolver.h"
#include "agent/GreedyPlayer.h"
#include "agent/Observation.h"
#include "agent/Stages.h"
#include "sim/LevelGenerator.h"

#include <algorithm>
#include <atomic>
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

namespace {

thread_local std::string g_lastError;

void setError(const std::string& msg) { g_lastError = msg; }
void clearError() { g_lastError.clear(); }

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
                                  int32_t* total_gold_out) {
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
        env->impl.step(actions, buffers);
        return 0;
    } catch (const std::exception& e) {
        setError(e.what());
        return -1;
    }
}

}  // extern "C"
