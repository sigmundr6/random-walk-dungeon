#pragma once

#include "agent/Observation.h"
#include "agent/SafeMoves.h"
#include "agent/Stages.h"
#include "sim/Level.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

struct StepBuffers {
    float* nearOut = nullptr;         // [N, kNearChannels, kNearSize, kNearSize]
    float* farOut = nullptr;          // [N, kFarChannels, kFarSize, kFarSize]
    float* numbersOut = nullptr;      // [N, kNumberFeatures]
    std::uint8_t* legalMask = nullptr;  // [N, kNumActions]
    float* rewards = nullptr;         // [N]
    std::uint8_t* dones = nullptr;    // [N]

    // Optional finished-episode info arrays (length N; may be null).
    std::int32_t* infoScore = nullptr;
    std::int32_t* infoGold = nullptr;
    std::int32_t* infoStatus = nullptr;
    std::int32_t* infoMoves = nullptr;
    std::uint64_t* infoSeed = nullptr;
    std::int32_t* infoStage = nullptr;
    std::int32_t* infoTotalGold = nullptr;
};

struct EvalEpisodeSpec {
    std::int32_t stage = 0;
    std::uint64_t seed = 0;
};

class BatchEnv {
public:
    static constexpr std::uint64_t kMinTrainSeed = 1'000'000ULL;

    // Training mode: fresh seeds >= 1,000,000 from per-env streams.
    // If stageWeights is empty, defaults to uniform over the base stages.
    BatchEnv(int numEnvs, int numThreads, std::uint64_t seed,
             const std::vector<float>& stageWeights);

    // Evaluation mode: each env plays its fixed (stage, seed) level once.
    BatchEnv(int numEnvs, int numThreads, const std::vector<EvalEpisodeSpec>& evalSpecs);

    ~BatchEnv();

    BatchEnv(const BatchEnv&) = delete;
    BatchEnv& operator=(const BatchEnv&) = delete;

    int numEnvs() const { return numEnvs_; }
    int numThreads() const { return numThreads_; }
    bool isEval() const { return evalMode_; }

    // Updates stage sampling weights for future episodes in training mode.
    void setStageWeights(const float* weights, int count);

    // Gives every future training episode its own time limit and danger (see variedConfig).
    void setVaryConditions(bool vary);

    // When enabled, legal masks only offer moves with a verified safe route to the exit in time
    // (falling back to plain legal moves if none are safe). Works in train and eval mode;
    // must be called before reset().
    void setSafeMask(bool enabled);

    // Training mode only, after reset() and before step(): for every env with select[i] != 0,
    // plays GreedyPlayer from a copy of the slot's current state to the end without mutating the
    // slot, writing greedy's first move and unscaled return-to-go value(final) - value(now).
    // For unselected envs writes -1 and 0.
    void teacher(const std::uint8_t* select, std::int32_t* actionOut, float* returnOut) const;

    void reset(float* nearOut, float* farOut, float* numbersOut, std::uint8_t* legalMaskOut);
    void step(const std::int32_t* actions, const StepBuffers& out);

private:
    struct EpisodeInfo {
        std::int32_t score = 0;
        std::int32_t gold = 0;
        std::int32_t status = 0;
        std::int32_t moves = 0;
        std::uint64_t seed = 0;
        std::int32_t stage = 0;
        std::int32_t totalGold = 0;
    };

    struct EnvSlot {
        std::uint64_t rngState = 0;
        std::int32_t stage = 0;
        std::uint64_t levelSeed = 0;
        std::int32_t moves = 0;
        bool initialized = false;
        bool evalFinished = false;
        EpisodeInfo lastInfo;

        Level level{Dungeon(1, 1)};
        State state;
        LevelCache cache;
        SafeMoveCache safeCache;
        ObservationBuilder obsBuilder;
    };

    std::uint64_t nextSeed(EnvSlot& slot);
    std::int32_t sampleStage(EnvSlot& slot, const std::vector<double>& cdf);
    void startEpisode(EnvSlot& slot, std::int32_t stage, std::uint64_t levelSeed);
    void writeLegalMask(EnvSlot& slot, std::uint8_t* maskOut) const;
    void writeInfo(const EpisodeInfo& info, int envIdx, const StepBuffers& out) const;
    void parallelFor(const std::function<void(int)>& fn) const;
    void workerLoop();

    int numEnvs_ = 0;
    int numThreads_ = 1;
    bool evalMode_ = false;
    bool hasReset_ = false;
    bool varyConditions_ = false;
    bool safeMask_ = false;

    std::vector<double> stageCdf_;
    std::vector<EvalEpisodeSpec> evalSpecs_;
    std::vector<EnvSlot> envs_;

    // Persistent thread pool (numThreads_ - 1 worker threads; calling thread runs too).
    std::vector<std::thread> workers_;
    mutable std::mutex poolMutex_;
    mutable std::condition_variable workCv_;
    mutable std::condition_variable doneCv_;
    mutable std::function<void(int)> currentTask_;
    mutable std::atomic<int> nextIndex_{0};
    mutable std::uint64_t jobGeneration_ = 0;
    mutable int activeWorkers_ = 0;
    bool stopPool_ = false;
};
