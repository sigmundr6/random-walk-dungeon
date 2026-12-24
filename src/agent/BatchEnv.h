#pragma once

#include "agent/Observation.h"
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
    float* nearOut = nullptr;         // [N, 19, 25, 25]
    float* farOut = nullptr;          // [N, 9, 33, 33]
    float* numbersOut = nullptr;      // [N, 10]
    std::uint8_t* legalMask = nullptr;  // [N, 4]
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
        ObservationBuilder obsBuilder;
    };

    std::uint64_t nextSeed(EnvSlot& slot);
    std::int32_t sampleStage(EnvSlot& slot, const std::vector<double>& cdf);
    void startEpisode(EnvSlot& slot, std::int32_t stage, std::uint64_t levelSeed);
    void writeLegalMask(const EnvSlot& slot, std::uint8_t* maskOut) const;
    void writeInfo(const EpisodeInfo& info, int envIdx, const StepBuffers& out) const;
    void parallelFor(const std::function<void(int)>& fn);
    void workerLoop();

    int numEnvs_ = 0;
    int numThreads_ = 1;
    bool evalMode_ = false;
    bool hasReset_ = false;
    bool varyConditions_ = false;

    std::vector<double> stageCdf_;
    std::vector<EvalEpisodeSpec> evalSpecs_;
    std::vector<EnvSlot> envs_;

    // Persistent thread pool (numThreads_ - 1 worker threads; calling thread runs too).
    std::vector<std::thread> workers_;
    std::mutex poolMutex_;
    std::condition_variable workCv_;
    std::condition_variable doneCv_;
    std::function<void(int)> currentTask_;
    std::atomic<int> nextIndex_{0};
    std::uint64_t jobGeneration_ = 0;
    int activeWorkers_ = 0;
    bool stopPool_ = false;
};
