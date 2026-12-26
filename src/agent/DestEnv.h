#pragma once

#include "agent/BatchEnv.h"
#include "agent/Observation.h"
#include "agent/SafeMoves.h"
#include "agent/Stages.h"
#include "sim/Level.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

inline constexpr int kDestSlots = 33;
inline constexpr int kDestMaxGoldFirst = 16;
inline constexpr int kDestMaxShops = 8;
inline constexpr int kDestFeatures = 24;
inline constexpr std::size_t kDestCandElements =
    static_cast<std::size_t>(kDestSlots) * kDestFeatures;
inline constexpr std::size_t kDestPairElements =
    static_cast<std::size_t>(kDestSlots) * kDestSlots;
inline constexpr std::size_t kDestCellElements =
    static_cast<std::size_t>(kDestSlots) * 2;

inline constexpr std::array<const char*, kDestFeatures> kDestFeatureNames = {
    "valid",
    "is_exit",
    "is_greedy",
    "tile_gold",
    "tile_healing_frac",
    "gold_gained_on_route",
    "health_change_on_route",
    "health_after_frac",
    "travel_time",
    "travel_time_frac",
    "time_left_after",
    "time_to_exit_after",
    "exit_slack_after",
    "gold_per_time",
    "dx",
    "dy",
    "nearby_gold_10",
    "nearby_gold_25",
    "is_shop",
    "price",
    "price_of_gold_carried",
    "time_bought",
    "health_bought_frac",
    "units_left_after",
};

struct DestStepBuffers {
    float* nearOut = nullptr;          // [N, kNearChannels, kNearSize, kNearSize]
    float* farOut = nullptr;           // [N, kFarChannels, kFarSize, kFarSize]
    float* numbersOut = nullptr;       // [N, kNumberFeatures]
    std::uint8_t* maskOut = nullptr;   // [N, kDestSlots]
    float* candOut = nullptr;          // [N, kDestSlots, kDestFeatures]
    float* pairOut = nullptr;          // [N, kDestSlots, kDestSlots]
    std::int32_t* cellOut = nullptr;   // [N, kDestSlots, 2]
    float* rewards = nullptr;          // [N]
    std::uint8_t* dones = nullptr;     // [N]

    // Optional finished-episode info arrays (length N; may be null).
    std::int32_t* infoScore = nullptr;
    std::int32_t* infoGold = nullptr;
    std::int32_t* infoStatus = nullptr;
    std::int32_t* infoMoves = nullptr;
    std::int32_t* infoDecisions = nullptr;
    std::uint64_t* infoSeed = nullptr;
    std::int32_t* infoStage = nullptr;
    std::int32_t* infoTotalGold = nullptr;
    std::int32_t* infoTimeUnitsBought = nullptr;
    std::int32_t* infoHealthUnitsBought = nullptr;
    std::int32_t* infoGoldSpent = nullptr;
    std::int32_t* infoDamageTaken = nullptr;
    std::int32_t* infoFinalHealth = nullptr;
    std::int32_t* infoGuardedGold = nullptr;
};

struct DestEpisodeStats {
    std::int32_t timeUnitsBought = 0;
    std::int32_t healthUnitsBought = 0;
    std::int32_t goldSpent = 0;
    std::int32_t finalHealth = 0;
    std::int32_t guardedGold = 0;
};

struct DestSlotSummary {
    bool valid = false;
    std::int32_t tile = -1;
    std::int8_t item = -1;  // -1 = walk only, else ShopItem
    int walkGold = 0;
    int walkHealth = 0;
    int walkTimeLeft = 0;
    int afterGold = 0;
    int afterHealth = 0;
    int afterTimeLeft = 0;
    std::int32_t afterDistToExit = kUnreachableTime;
    int price = 0;
    int unitsLeftAfter = 0;
};

// Reusable per-game unit owning a level, its caches, and scratch buffers for observation
// writing and candidate building at arbitrary states of that level.
struct DestSlot {
    Level level{Dungeon(1, 1)};
    LevelCache cache;
    SafeMoveCache safeCache;
    ObservationBuilder obsBuilder;
    bool buyingDisabled = false;

    // Candidate routes and validity populated by the most recent buildCandidates() call.
    std::array<std::uint8_t, kDestSlots> validMask{};
    std::array<std::int32_t, kDestSlots> slotTile{};
    std::array<std::int8_t, kDestSlots> slotItem{};  // -1 = walk only, else ShopItem
    std::array<std::vector<Direction>, kDestSlots> routes{};
    std::array<DestSlotSummary, kDestSlots> summaries{};

    struct SafeLabel {
        std::int32_t time = 0;
        int health = 0;
        std::int32_t tile = 0;
        std::int32_t parent = -1;
        std::uint8_t move = 0;
    };

    struct SafeQueueEntry {
        std::int32_t time = 0;
        int health = 0;
        std::int32_t id = 0;
    };

    struct CandidateItem {
        std::int32_t idx = 0;
        int gold = 0;
        int time = 0;
        double ratio = 0.0;
    };

    struct SafeTileState {
        std::uint32_t stamp = 0;
        int bestHealth = 0;
        std::int32_t arrivalTime = -1;
        std::int32_t arrivalLabel = -1;
    };

    // Reusable scratch for conservative safe search (matches SafeRoute.cpp tie-breaking).
    std::vector<SafeTileState> safeTiles;
    std::uint32_t safeCurStamp = 0;
    std::vector<SafeLabel> safeLabels;
    std::vector<SafeQueueEntry> safeHeap;
    std::array<std::vector<SafeQueueEntry>, 64> safeBuckets;
    std::vector<std::int32_t> visitedTiles;
    std::vector<std::uint8_t> visitedByte;
    std::vector<std::int32_t> revMinTime;
    std::vector<std::int32_t> revMinTimeHp;
    std::vector<std::int32_t> revMinHp;
    std::vector<std::int32_t> revMinHpDist;
    struct ShopCandidateItem {
        std::int32_t tile = 0;
        std::int32_t labelId = -1;
        int time = 0;
        int shopIdx = 0;
        std::int8_t item = 0;
    };

    std::vector<CandidateItem> goldCands;
    std::vector<CandidateItem> restCands;
    std::vector<ShopCandidateItem> shopCands;
    std::vector<Direction> scratchRoute;
    State scratchState;
    State scratchBuyState;

    // Reusable scratch for per-candidate Dijkstra (pair matrix + nearby gold).
    std::vector<std::int32_t> dijkDist;
    std::vector<std::uint32_t> dijkStamp;
    std::uint32_t dijkCurStamp = 0;
    std::array<std::vector<std::int32_t>, 64> dijkBuckets;
    std::vector<std::int32_t> slotHeadOfTile;
    std::array<std::int8_t, kDestSlots> slotNext{};
    std::vector<std::uint32_t> slotStamp;
    std::uint32_t slotCurStamp = 0;

    // Generates and caches a level (returns initial state).
    State loadLevel(std::int32_t stage, std::uint64_t levelSeed, bool varyConditions,
                    double shopFraction = 0.0, const ShopOverrides* shopOverrides = nullptr,
                    const ConditionOverrides* conditionOverrides = nullptr);

    // Writes near/far/numbers observations for any state of the currently loaded level.
    void writeObservation(const State& state, float* nearOut, float* farOut, float* numbersOut);

    // Computes and caches validMask, slotTile, slotItem, routes, and summaries for `state`, and
    // writes mask/cand/pair/cell arrays (any of the output pointers may be null if not needed).
    void buildCandidates(const State& state, std::uint8_t* maskOut, float* candOut,
                         float* pairOut, std::int32_t* cellOut);

    void writeEvalFinished(const State& state, float* nearOut, float* farOut, float* numbersOut,
                           std::uint8_t* maskOut, float* candOut, float* pairOut,
                           std::int32_t* cellOut);

    bool replayRoute(const State& start, const std::vector<Direction>& route, State& out) const;

    // Applies a slot's route and optional shop purchase to `state`.
    // Returns moves executed; if damageTaken is non-null, adds health lost on the walk.
    int applySlot(const std::vector<Direction>& route, std::int8_t item, State& state,
                  std::int32_t* damageTaken = nullptr) const;
    int applyPackedSlot(const std::uint8_t* routeBytes, std::size_t routeLen, std::int8_t item,
                        State& state, std::int32_t* damageTaken = nullptr) const;

    DestEpisodeStats computeEpisodeStats(const State& finalState) const;

private:
    void runSafeSearch(const State& state, int maxTime);
    void computeReverseSafeEscape(const State& state);
    void reconstructSafeRoute(std::int32_t labelId, std::vector<Direction>& out) const;
    bool fastHasSafeEscape(const State& after);
};

class DestEnv {
public:
    static constexpr std::uint64_t kMinTrainSeed = 1'000'000ULL;

    // Training mode: fresh seeds >= 1,000,000 from per-env streams.
    DestEnv(int numEnvs, int numThreads, std::uint64_t seed,
            const std::vector<float>& stageWeights);

    // Evaluation mode: each env plays its fixed (stage, seed) level once.
    DestEnv(int numEnvs, int numThreads, const std::vector<EvalEpisodeSpec>& evalSpecs);

    ~DestEnv();

    DestEnv(const DestEnv&) = delete;
    DestEnv& operator=(const DestEnv&) = delete;

    int numEnvs() const { return numEnvs_; }
    int numThreads() const { return numThreads_; }
    bool isEval() const { return evalMode_; }

    void setStageWeights(const float* weights, int count);
    void setVaryConditions(bool vary);
    void setShopFraction(double fraction);
    void setShopOverrides(const ShopOverrides& overrides);

    void reset(float* nearOut, float* farOut, float* numbersOut, std::uint8_t* maskOut,
               float* candOut, float* pairOut, std::int32_t* cellOut);
    void step(const std::int32_t* actions, const DestStepBuffers& out);

    // Read-only accessors for testing/inspection.
    const Level& envLevel(int envIdx) const {
        return envs_[static_cast<std::size_t>(envIdx)].core.level;
    }
    const State& envState(int envIdx) const { return envs_[static_cast<std::size_t>(envIdx)].state; }
    const LevelCache& envCache(int envIdx) const {
        return envs_[static_cast<std::size_t>(envIdx)].core.cache;
    }
    std::int32_t envSlotTile(int envIdx, int slot) const {
        return envs_[static_cast<std::size_t>(envIdx)].core.slotTile[static_cast<std::size_t>(slot)];
    }
    std::int8_t envSlotItem(int envIdx, int slot) const {
        return envs_[static_cast<std::size_t>(envIdx)].core.slotItem[static_cast<std::size_t>(slot)];
    }
    const std::vector<Direction>& envSlotRoute(int envIdx, int slot) const {
        return envs_[static_cast<std::size_t>(envIdx)].core.routes[static_cast<std::size_t>(slot)];
    }

private:
    struct EpisodeInfo {
        std::int32_t score = 0;
        std::int32_t gold = 0;
        std::int32_t status = 0;
        std::int32_t moves = 0;
        std::int32_t decisions = 0;
        std::uint64_t seed = 0;
        std::int32_t stage = 0;
        std::int32_t totalGold = 0;
        std::int32_t timeUnitsBought = 0;
        std::int32_t healthUnitsBought = 0;
        std::int32_t goldSpent = 0;
        std::int32_t damageTaken = 0;
        std::int32_t finalHealth = 0;
        std::int32_t guardedGold = 0;
    };

    struct EnvSlot {
        std::uint64_t rngState = 0;
        std::int32_t stage = 0;
        std::uint64_t levelSeed = 0;
        std::int32_t moves = 0;
        std::int32_t decisions = 0;
        std::int32_t damageTaken = 0;
        bool evalFinished = false;
        EpisodeInfo lastInfo;
        State state;
        DestSlot core;
    };

    std::uint64_t nextSeed(EnvSlot& slot);
    std::int32_t sampleStage(EnvSlot& slot, const std::vector<double>& cdf);
    void startEpisode(EnvSlot& slot, std::int32_t stage, std::uint64_t levelSeed);
    void writeInfo(const EpisodeInfo& info, int envIdx, const DestStepBuffers& out) const;
    void parallelFor(const std::function<void(int)>& fn) const;
    void workerLoop();

    int numEnvs_ = 0;
    int numThreads_ = 1;
    bool evalMode_ = false;
    bool hasReset_ = false;
    bool varyConditions_ = false;
    double shopFraction_ = 0.0;
    ShopOverrides shopOverrides_{};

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
