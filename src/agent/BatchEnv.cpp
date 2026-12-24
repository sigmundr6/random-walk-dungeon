#include "agent/BatchEnv.h"

#include "agent/GreedyPlayer.h"
#include "agent/Reward.h"
#include "sim/LevelGenerator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

std::uint64_t splitMix64(std::uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double uniform01(std::uint64_t& state) {
    return static_cast<double>(splitMix64(state) >> 11) * 0x1.0p-53;
}

std::vector<double> buildCdf(const float* weights, int count) {
    if (!weights || count <= 0) {
        throw std::invalid_argument("Stage weights must be non-empty");
    }
    if (static_cast<std::size_t>(count) > kStageCount) {
        throw std::invalid_argument("Too many stage weights");
    }
    double sum = 0.0;
    std::vector<double> cdf(kStageCount, 0.0);
    for (int i = 0; i < count; ++i) {
        const float w = weights[i];
        if (!(std::isfinite(w) && w >= 0.0f)) {
            throw std::invalid_argument("Stage weights must be finite and non-negative");
        }
        sum += static_cast<double>(w);
        cdf[static_cast<std::size_t>(i)] = sum;
    }
    if (!(sum > 0.0)) {
        throw std::invalid_argument("At least one stage weight must be positive");
    }
    for (int i = count; i < static_cast<int>(kStageCount); ++i) {
        cdf[static_cast<std::size_t>(i)] = sum;
    }
    for (double& v : cdf) v /= sum;
    cdf.back() = 1.0;
    return cdf;
}

int resolveThreadCount(int requested, int numEnvs) {
    int count = requested;
    if (count <= 0) {
        const unsigned int hw = std::thread::hardware_concurrency();
        count = hw == 0 ? 1 : static_cast<int>(hw);
    }
    return std::max(1, std::min(count, std::max(1, numEnvs)));
}

}  // namespace

BatchEnv::BatchEnv(int numEnvs, int numThreads, std::uint64_t seed,
                   const std::vector<float>& stageWeights)
    : numEnvs_(numEnvs), numThreads_(resolveThreadCount(numThreads, numEnvs)), evalMode_(false) {
    if (numEnvs_ <= 0) {
        throw std::invalid_argument("numEnvs must be positive");
    }

    if (stageWeights.empty()) {
        std::vector<float> defaults(kBaseStageCount, 1.0f);
        stageCdf_ = buildCdf(defaults.data(), static_cast<int>(defaults.size()));
    } else {
        stageCdf_ = buildCdf(stageWeights.data(), static_cast<int>(stageWeights.size()));
    }

    envs_.resize(static_cast<std::size_t>(numEnvs_));
    for (int i = 0; i < numEnvs_; ++i) {
        std::uint64_t s = seed ^ (static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
        // Store the hash, not the advanced state: nearby environments would otherwise walk
        // the same sequence a few steps apart and replay each other's levels.
        envs_[static_cast<std::size_t>(i)].rngState = splitMix64(s);
    }

    workers_.reserve(static_cast<std::size_t>(numThreads_ - 1));
    for (int t = 1; t < numThreads_; ++t) {
        workers_.emplace_back(&BatchEnv::workerLoop, this);
    }
}

BatchEnv::BatchEnv(int numEnvs, int numThreads, const std::vector<EvalEpisodeSpec>& evalSpecs)
    : numEnvs_(numEnvs),
      numThreads_(resolveThreadCount(numThreads, numEnvs)),
      evalMode_(true),
      evalSpecs_(evalSpecs) {
    if (numEnvs_ <= 0) {
        throw std::invalid_argument("numEnvs must be positive");
    }
    if (static_cast<int>(evalSpecs_.size()) != numEnvs_) {
        throw std::invalid_argument("evalSpecs size must equal numEnvs");
    }
    for (const EvalEpisodeSpec& spec : evalSpecs_) {
        (void)stageInfo(spec.stage);
    }

    envs_.resize(static_cast<std::size_t>(numEnvs_));
    workers_.reserve(static_cast<std::size_t>(numThreads_ - 1));
    for (int t = 1; t < numThreads_; ++t) {
        workers_.emplace_back(&BatchEnv::workerLoop, this);
    }
}

BatchEnv::~BatchEnv() {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lock(poolMutex_);
            stopPool_ = true;
            ++jobGeneration_;
        }
        workCv_.notify_all();
        for (std::thread& w : workers_) {
            if (w.joinable()) w.join();
        }
    }
}

void BatchEnv::setStageWeights(const float* weights, int count) {
    if (evalMode_) {
        throw std::invalid_argument("Cannot set stage weights in evaluation mode");
    }
    stageCdf_ = buildCdf(weights, count);
}

void BatchEnv::setVaryConditions(bool vary) {
    if (evalMode_) {
        throw std::invalid_argument("Cannot vary conditions in evaluation mode");
    }
    varyConditions_ = vary;
}

void BatchEnv::setSafeMask(bool enabled) {
    if (hasReset_) {
        throw std::invalid_argument("Cannot change safe mask after reset()");
    }
    safeMask_ = enabled;
}

void BatchEnv::teacher(const std::uint8_t* select, std::int32_t* actionOut,
                       float* returnOut) const {
    if (evalMode_) {
        throw std::invalid_argument("teacher() is only available in training mode");
    }
    if (!hasReset_) {
        throw std::invalid_argument("Must call reset() before teacher()");
    }
    if (!select || !actionOut || !returnOut) {
        throw std::invalid_argument("teacher() buffers must not be null");
    }

    parallelFor([&](int i) {
        if (select[i] == 0) {
            actionOut[i] = -1;
            returnOut[i] = 0.0f;
            return;
        }
        const EnvSlot& slot = envs_[static_cast<std::size_t>(i)];
        if (slot.state.status != Status::Exploring) {
            actionOut[i] = -1;
            returnOut[i] = 0.0f;
            return;
        }
        State sim = slot.state;
        const int maxMoves = std::max(1, sim.timeLeft) + 1;
        GreedyPlayer player;
        const Direction firstMove = player.playout(slot.level, sim, maxMoves, &slot.cache);
        actionOut[i] = static_cast<std::int32_t>(firstMove);
        returnOut[i] = static_cast<float>(reward(slot.state, sim));
    });
}

std::uint64_t BatchEnv::nextSeed(EnvSlot& slot) {
    constexpr std::uint64_t kSpan =
        std::numeric_limits<std::uint64_t>::max() - kMinTrainSeed;
    return kMinTrainSeed + (splitMix64(slot.rngState) % kSpan);
}

std::int32_t BatchEnv::sampleStage(EnvSlot& slot, const std::vector<double>& cdf) {
    const double u = uniform01(slot.rngState);
    for (std::size_t i = 0; i < cdf.size(); ++i) {
        if (u < cdf[i]) return static_cast<std::int32_t>(i);
    }
    return static_cast<std::int32_t>(cdf.size() - 1);
}

void BatchEnv::startEpisode(EnvSlot& slot, std::int32_t stage, std::uint64_t levelSeed) {
    slot.stage = stage;
    slot.levelSeed = levelSeed;
    const LevelConfig& config = stageConfig(stage);
    slot.level =
        generateLevel(levelSeed, varyConditions_ ? variedConfig(config, levelSeed) : config);
    slot.state = slot.level.initialState();
    slot.cache.build(slot.level);
    slot.safeCache.resetEpisode();
    slot.obsBuilder.prepare(slot.cache);
    slot.moves = 0;
    slot.initialized = true;
    slot.evalFinished = false;
}

void BatchEnv::writeLegalMask(EnvSlot& slot, std::uint8_t* maskOut) const {
    if (evalMode_ && slot.evalFinished) {
        maskOut[0] = 1;
        maskOut[1] = 0;
        maskOut[2] = 0;
        maskOut[3] = 0;
        return;
    }
    if (safeMask_) {
        const auto safe = safeMoves(slot.level, slot.state, &slot.cache, &slot.safeCache);
        for (int d = 0; d < 4; ++d) {
            maskOut[d] = safe[d] ? 1 : 0;
        }
        return;
    }
    const std::size_t idx =
        static_cast<std::size_t>(slot.state.position.y) * slot.cache.width + slot.state.position.x;
    const auto& costs = slot.cache.cost[idx];
    for (int d = 0; d < 4; ++d) {
        maskOut[d] = (slot.state.status == Status::Exploring && costs[d] > 0) ? 1 : 0;
    }
}

void BatchEnv::writeInfo(const EpisodeInfo& info, int envIdx, const StepBuffers& out) const {
    if (out.infoScore) out.infoScore[envIdx] = info.score;
    if (out.infoGold) out.infoGold[envIdx] = info.gold;
    if (out.infoStatus) out.infoStatus[envIdx] = info.status;
    if (out.infoMoves) out.infoMoves[envIdx] = info.moves;
    if (out.infoSeed) out.infoSeed[envIdx] = info.seed;
    if (out.infoStage) out.infoStage[envIdx] = info.stage;
    if (out.infoTotalGold) out.infoTotalGold[envIdx] = info.totalGold;
}

void BatchEnv::workerLoop() {
    std::uint64_t seenGen = 0;
    for (;;) {
        std::function<void(int)> task;
        {
            std::unique_lock<std::mutex> lock(poolMutex_);
            workCv_.wait(lock, [&] { return jobGeneration_ != seenGen; });
            if (stopPool_) return;
            seenGen = jobGeneration_;
            task = currentTask_;
        }

        for (;;) {
            const int i = nextIndex_.fetch_add(1, std::memory_order_relaxed);
            if (i >= numEnvs_) break;
            task(i);
        }

        {
            std::lock_guard<std::mutex> lock(poolMutex_);
            if (--activeWorkers_ == 0) {
                doneCv_.notify_one();
            }
        }
    }
}

void BatchEnv::parallelFor(const std::function<void(int)>& fn) const {
    if (numThreads_ <= 1 || workers_.empty()) {
        for (int i = 0; i < numEnvs_; ++i) fn(i);
        return;
    }

    nextIndex_.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        currentTask_ = fn;
        activeWorkers_ = static_cast<int>(workers_.size());
        ++jobGeneration_;
    }
    workCv_.notify_all();

    for (;;) {
        const int i = nextIndex_.fetch_add(1, std::memory_order_relaxed);
        if (i >= numEnvs_) break;
        fn(i);
    }

    std::unique_lock<std::mutex> lock(poolMutex_);
    doneCv_.wait(lock, [&] { return activeWorkers_ == 0; });
}

void BatchEnv::reset(float* nearOut, float* farOut, float* numbersOut,
                     std::uint8_t* legalMaskOut) {
    if (!nearOut || !farOut || !numbersOut || !legalMaskOut) {
        throw std::invalid_argument("Output buffers must not be null");
    }

    const std::vector<double> cdf = stageCdf_;
    parallelFor([&](int i) {
        EnvSlot& slot = envs_[static_cast<std::size_t>(i)];
        if (evalMode_) {
            const EvalEpisodeSpec& spec = evalSpecs_[static_cast<std::size_t>(i)];
            startEpisode(slot, spec.stage, spec.seed);
        } else {
            const std::int32_t stage = sampleStage(slot, cdf);
            const std::uint64_t levelSeed = nextSeed(slot);
            startEpisode(slot, stage, levelSeed);
        }
        slot.obsBuilder.write(slot.cache, slot.state,
                              nearOut + static_cast<std::size_t>(i) * kNearElements,
                              farOut + static_cast<std::size_t>(i) * kFarElements,
                              numbersOut + static_cast<std::size_t>(i) * kNumberFeatures);
        writeLegalMask(slot, legalMaskOut + static_cast<std::size_t>(i) * kNumActions);
    });
    hasReset_ = true;
}

void BatchEnv::step(const std::int32_t* actions, const StepBuffers& out) {
    if (!hasReset_) {
        throw std::invalid_argument("Must call reset() before step()");
    }
    if (!actions || !out.nearOut || !out.farOut || !out.numbersOut || !out.legalMask ||
        !out.rewards || !out.dones) {
        throw std::invalid_argument("Required step buffers must not be null");
    }

    // Validate all actions upfront so an illegal action leaves the entire batch untouched.
    for (int i = 0; i < numEnvs_; ++i) {
        const std::int32_t a = actions[i];
        if (a < 0 || a >= kNumActions) {
            throw std::invalid_argument("Action out of range [0, 3] at env " +
                                        std::to_string(i));
        }
        const EnvSlot& slot = envs_[static_cast<std::size_t>(i)];
        if (evalMode_ && slot.evalFinished) {
            if (a != 0) {
                throw std::invalid_argument(
                    "Illegal action on finished evaluation env " + std::to_string(i));
            }
            continue;
        }
        const std::size_t idx =
            static_cast<std::size_t>(slot.state.position.y) * slot.cache.width +
            slot.state.position.x;
        if (slot.state.status != Status::Exploring || slot.cache.cost[idx][a] == 0) {
            throw std::invalid_argument("Illegal action " + std::to_string(a) + " at env " +
                                        std::to_string(i));
        }
    }

    const std::vector<double> cdf = stageCdf_;
    parallelFor([&](int i) {
        EnvSlot& slot = envs_[static_cast<std::size_t>(i)];
        float* nearPtr = out.nearOut + static_cast<std::size_t>(i) * kNearElements;
        float* farPtr = out.farOut + static_cast<std::size_t>(i) * kFarElements;
        float* numPtr = out.numbersOut + static_cast<std::size_t>(i) * kNumberFeatures;
        std::uint8_t* maskPtr = out.legalMask + static_cast<std::size_t>(i) * kNumActions;

        if (evalMode_ && slot.evalFinished) {
            out.rewards[i] = 0.0f;
            out.dones[i] = 1;
            writeLegalMask(slot, maskPtr);
            writeInfo(slot.lastInfo, i, out);
            slot.obsBuilder.write(slot.cache, slot.state, nearPtr, farPtr, numPtr);
            return;
        }

        const State before = slot.state;
        const Direction dir = static_cast<Direction>(actions[i]);
        slot.level.step(slot.state, dir);
        if (safeMask_) {
            slot.safeCache.onStep(slot.level, dir, slot.state);
        }
        ++slot.moves;

        const int r = reward(before, slot.state);
        out.rewards[i] = static_cast<float>(r);

        if (slot.state.status != Status::Exploring) {
            slot.lastInfo = EpisodeInfo{
                score(slot.state),
                slot.state.gold,
                static_cast<std::int32_t>(slot.state.status),
                slot.moves,
                slot.levelSeed,
                slot.stage,
                slot.cache.totalGold,
            };
            out.dones[i] = 1;
            writeInfo(slot.lastInfo, i, out);

            if (evalMode_) {
                slot.evalFinished = true;
            } else {
                const std::int32_t nextStage = sampleStage(slot, cdf);
                const std::uint64_t nextLevelSeed = nextSeed(slot);
                startEpisode(slot, nextStage, nextLevelSeed);
            }
        } else {
            out.dones[i] = 0;
        }

        slot.obsBuilder.write(slot.cache, slot.state, nearPtr, farPtr, numPtr);
        writeLegalMask(slot, maskPtr);
    });
}
