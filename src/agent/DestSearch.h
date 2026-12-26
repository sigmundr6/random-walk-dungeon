#pragma once

#include "agent/BatchEnv.h"
#include "agent/DestEnv.h"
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

enum class DestLeafMode : std::int32_t {
    Value = 0,
    Playout = 1,
};

enum class DestBackupMode : std::int32_t {
    Mean = 0,
    Max = 1,
};

struct DestSearchConfig {
    int sims = 32;                    // New simulations per root decision (0 = plain argmax)
    int topM = 16;                    // Max considered root slots for sequential halving
    DestLeafMode leafMode = DestLeafMode::Value;
    DestBackupMode backupMode = DestBackupMode::Mean;
    float gumbelScale = 0.0f;         // 0 for eval (deterministic), 1 for training
    float maxVisitInit = 50.0f;       // mctx qtransform_completed_by_mix_value
    float valueScale = 0.1f;          // mctx qtransform_completed_by_mix_value
    std::int32_t maxNodes = 65536;    // Hard node cap per game tree
    std::uint64_t seed = 1;           // RNG seed (training seeds and Gumbel noise)
    bool varyConditions = false;      // Training mode varied conditions
    double shopFraction = 0.0;        // Training mode probability of enabling shops per episode
};

struct DestSearchBuffers {
    // Compact evaluation batch (capacity >= numGames rows).
    std::int32_t* evalCount = nullptr;
    std::int32_t* evalGameIds = nullptr;
    float* evalNear = nullptr;         // [numGames, kNearChannels, kNearSize, kNearSize]
    float* evalFar = nullptr;          // [numGames, kFarChannels, kFarSize, kFarSize]
    float* evalNumbers = nullptr;      // [numGames, kNumberFeatures]
    std::uint8_t* evalMask = nullptr;  // [numGames, kDestSlots]
    float* evalCand = nullptr;         // [numGames, kDestSlots, kDestFeatures]
    float* evalPair = nullptr;         // [numGames, kDestSlots, kDestSlots]
    std::int32_t* evalCell = nullptr;  // [numGames, kDestSlots, 2]

    // Compact finished-episode batch (capacity >= numGames rows; optional).
    std::int32_t* doneCount = nullptr;
    std::int32_t* doneGameIds = nullptr;
    std::int32_t* doneScore = nullptr;
    std::int32_t* doneGold = nullptr;
    std::int32_t* doneStatus = nullptr;
    std::int32_t* doneMoves = nullptr;
    std::int32_t* doneDecisions = nullptr;
    std::uint64_t* doneSeed = nullptr;
    std::int32_t* doneStage = nullptr;
    std::int32_t* doneTotalGold = nullptr;
    std::int32_t* doneInitialPlayoutScore = nullptr;
    std::int32_t* doneTimeUnitsBought = nullptr;
    std::int32_t* doneHealthUnitsBought = nullptr;
    std::int32_t* doneGoldSpent = nullptr;
    std::int32_t* doneDamageTaken = nullptr;
    std::int32_t* doneFinalHealth = nullptr;
    std::int32_t* doneGuardedGold = nullptr;

    // Compact finished-decision batch for training mode (capacity >= numGames rows; optional).
    std::int32_t* decCount = nullptr;
    std::int32_t* decGameIds = nullptr;
    float* decNear = nullptr;          // [numGames, kNearChannels, kNearSize, kNearSize]
    float* decFar = nullptr;           // [numGames, kFarChannels, kFarSize, kFarSize]
    float* decNumbers = nullptr;       // [numGames, kNumberFeatures]
    std::uint8_t* decMask = nullptr;   // [numGames, kDestSlots]
    float* decCand = nullptr;          // [numGames, kDestSlots, kDestFeatures]
    float* decPair = nullptr;          // [numGames, kDestSlots, kDestSlots]
    std::int32_t* decCell = nullptr;   // [numGames, kDestSlots, 2]
    float* decPolicy = nullptr;        // [numGames, kDestSlots]
    std::int32_t* decAction = nullptr; // [numGames]
    std::int32_t* decGold = nullptr;   // [numGames]
    float* decScale = nullptr;         // [numGames]
};

class DestSearch {
public:
    static constexpr std::uint64_t kMinTrainSeed = DestEnv::kMinTrainSeed;

    // Training mode: fresh seeds >= 1,000,000 from per-game streams, auto-restart.
    DestSearch(int numGames, int numThreads, const DestSearchConfig& config,
               const std::vector<float>& stageWeights);

    // Evaluation mode: fixed (stage, seed) list, each played once.
    DestSearch(int numGames, int numThreads, const DestSearchConfig& config,
               const std::vector<EvalEpisodeSpec>& evalSpecs);

    ~DestSearch();

    DestSearch(const DestSearch&) = delete;
    DestSearch& operator=(const DestSearch&) = delete;

    int numGames() const { return numGames_; }
    int numThreads() const { return numThreads_; }
    bool isEval() const { return evalMode_; }
    const DestSearchConfig& config() const { return config_; }

    void setStageWeights(const float* weights, int count);
    void setVaryConditions(bool vary);
    void setShopFraction(double fraction);
    void setShopOverrides(const ShopOverrides& overrides);
    void setConditionOverrides(const ConditionOverrides& overrides);
    void setRecordActions(bool enabled);

    void reset();

    // Applies network outputs for the games requested by the previous advance() call,
    // then runs all games in parallel until each needs a network evaluation, finishes
    // (eval mode), or emits a training decision (train mode).
    void advance(int prevCount, const float* prevLogits, const float* prevValues,
                 const DestSearchBuffers& out);

    // Read-only diagnostics for testing.
    std::int64_t totalNetEvals() const { return totalNetEvals_; }
    std::int64_t totalDecisions() const { return totalDecisions_; }
    std::size_t gameNodeCount(int gameIdx) const;
    std::size_t gameMaxNodeCount(int gameIdx) const;
    std::int32_t gameLastDecisionSims(int gameIdx) const;
    std::int32_t gameInitialPlayoutScore(int gameIdx) const;
    std::int32_t gameFinalScore(int gameIdx) const;
    bool gameFinished(int gameIdx) const;
    std::int32_t gameTotalGold(int gameIdx) const;
    const Level& gameLevel(int gameIdx) const;
    const State& gameRootState(int gameIdx) const;
    const std::uint8_t* gameRootValidMask(int gameIdx) const;
    std::vector<Direction> gameRootRoute(int gameIdx, int slot) const;
    std::int8_t gameRootSlotItem(int gameIdx, int slot) const;
    const LevelCache& gameCache(int gameIdx) const;
    const std::vector<std::int32_t>& gameActions(int gameIdx) const;
    const std::vector<std::int32_t>& gameDecisionEnds(int gameIdx) const;

private:
    enum class Phase : std::uint8_t {
        NeedStart = 0,
        NeedRootEval,
        InitialPlayout,
        Deciding,
        SimPlayout,
        EvalFinished,
    };

    struct EpisodeInfo {
        std::int32_t score = 0;
        std::int32_t gold = 0;
        std::int32_t status = 0;
        std::int32_t moves = 0;
        std::int32_t decisions = 0;
        std::uint64_t seed = 0;
        std::int32_t stage = 0;
        std::int32_t totalGold = 0;
        std::int32_t initialPlayoutScore = 0;
        std::int32_t timeUnitsBought = 0;
        std::int32_t healthUnitsBought = 0;
        std::int32_t goldSpent = 0;
        std::int32_t damageTaken = 0;
        std::int32_t finalHealth = 0;
        std::int32_t guardedGold = 0;
        bool varyConditions = false;
        double shopFraction = 0.0;
    };

    struct TreeNode {
        State state;
        bool expanded = false;
        bool candidatesReady = false;
        float netValue = 0.0f;
        float value = 0.0f;

        bool hasCompleted = false;
        std::int32_t bestCompletedScore = 0;

        std::uint8_t validCount = 0;
        std::array<std::uint8_t, kDestSlots> validMask{};
        std::array<std::int8_t, kDestSlots> slotItem{};
        std::array<float, kDestSlots> logits{};

        // Packed routes stored inside GameState::routeBytes.
        std::array<std::uint32_t, kDestSlots> routeOffset{};
        std::array<std::uint16_t, kDestSlots> routeLen{};

        // childIdx[s]: -1 = unexpanded, -2 = terminal, >= 0 = node index.
        std::array<std::int32_t, kDestSlots> childIdx{};
        std::array<std::int32_t, kDestSlots> visits{};
        std::array<double, kDestSlots> sumReturn{};
        std::array<float, kDestSlots> bestReturn{};
        std::array<float, kDestSlots> reward{};
        std::array<std::int32_t, kDestSlots> edgeReward{};
        std::array<std::uint8_t, kDestSlots> hasReward{};
        std::array<std::uint8_t, kDestSlots> hasBestScore{};
        std::array<std::int32_t, kDestSlots> bestSlotScore{};

        TreeNode() {
            slotItem.fill(-1);
            childIdx.fill(-1);
        }
    };

    struct PathStep {
        std::int32_t nodeIdx = -1;
        std::int32_t slot = -1;
    };

    struct GameState {
        std::uint64_t rngState = 0;
        std::uint64_t gumbelRngState = 0;
        std::int32_t stage = 0;
        std::uint64_t levelSeed = 0;
        float rewardScale = 1.0f;
        bool episodeVaryConditions = false;
        double episodeShopFraction = 0.0;

        std::int32_t moves = 0;
        std::int32_t decisions = 0;
        std::int32_t damageTaken = 0;
        std::int32_t initialPlayoutScore = 0;
        bool initialPlayoutDone = false;
        bool evalFinished = false;
        Phase phase = Phase::NeedStart;

        DestSlot core;

        // Compact tree storage.
        std::vector<TreeNode> nodes;
        std::vector<std::uint8_t> routeBytes;
        std::vector<TreeNode> compactNodes;
        std::vector<std::uint8_t> compactRouteBytes;
        std::vector<std::int32_t> remap;
        std::vector<std::int32_t> bfsQueue;
        std::int32_t rootIdx = -1;
        std::size_t maxObservedNodes = 0;

        // Pending eval metadata.
        bool needsEval = false;
        bool evalIsScratchPlayout = false;
        std::int32_t evalNodeIdx = -1;
        State scratchPlayoutState;
        std::array<std::uint8_t, kDestSlots> scratchMask{};
        std::array<std::int8_t, kDestSlots> scratchSlotItem{};
        std::array<float, kDestSlots> scratchLogits{};
        std::array<std::uint32_t, kDestSlots> scratchRouteOffset{};
        std::array<std::uint16_t, kDestSlots> scratchRouteLen{};
        std::vector<std::uint8_t> scratchRouteBytes;
        bool scratchHasEval = false;

        // Sequential halving state at the current root decision.
        bool shInitialized = false;
        std::array<float, kDestSlots> rootGumbel{};
        std::array<std::int32_t, kDestSlots> shDecisionVisits{};
        std::array<std::int32_t, kDestSlots> shPhaseVisits{};
        std::vector<std::int32_t> shActive;
        std::int32_t shNumPhases = 0;
        std::int32_t shPhase = 0;
        std::int32_t shBudgetRemaining = 0;
        std::int32_t shTargetPerActive = 0;
        std::int32_t shSimsUsedThisDecision = 0;
        std::int32_t lastCompletedDecisionSims = 0;

        // In-flight simulation / playout paths.
        std::vector<PathStep> simPath;
        std::vector<PathStep> playoutPath;
        std::int32_t playoutCurNode = -1;
        std::int32_t playoutLeafNode = -1;

        // Per-call output flags & saved records for deterministic batch writing.
        bool hasDone = false;
        EpisodeInfo lastDoneInfo;
        bool hasDecision = false;
        State lastDecState;
        std::array<float, kDestSlots> lastDecPolicy{};
        std::int32_t lastDecAction = 0;
        std::int32_t lastDecGold = 0;
        float lastDecScale = 1.0f;

        // Per-game diagnostics.
        std::int64_t netEvals = 0;
        std::int64_t totalDecisions = 0;

        // Recorded low-level action log (when setRecordActions(true) in eval mode).
        std::vector<std::int32_t> actionLog;
        std::vector<std::int32_t> decisionEnds;
    };

    std::uint64_t nextSeed(GameState& g);
    std::int32_t sampleStage(GameState& g, const std::vector<double>& cdf);
    float sampleGumbel(GameState& g);
    void startEpisode(GameState& g, std::int32_t stage, std::uint64_t levelSeed);
    std::int32_t allocateNode(GameState& g, const State& state);
    void storeCandidates(GameState& g, TreeNode& node);
    void storeScratchCandidates(GameState& g);
    void replayNodeEdge(GameState& g, std::int32_t nodeIdx, std::int32_t slot,
                        State& outAfter, std::int32_t& outEdgeReward, float& outScaledReward,
                        std::int32_t* damageTaken = nullptr) const;
    void replayScratchEdge(GameState& g, std::int32_t slot, State& outAfter) const;

    void computeCompletedQAndSigma(const GameState& g, const TreeNode& node,
                                   std::array<float, kDestSlots>& outSigma,
                                   std::array<float, kDestSlots>& outCompletedQ) const;
    void computeImprovedPolicy(const GameState& g, const TreeNode& node,
                               const std::array<float, kDestSlots>& sigma,
                               std::array<float, kDestSlots>& outPolicy) const;
    std::int32_t selectInteriorSlot(const GameState& g, const TreeNode& node) const;
    void initSequentialHalving(GameState& g);
    std::int32_t selectRootSimSlot(GameState& g);
    void onRootSimCompleted(GameState& g, std::int32_t slot);
    std::int32_t chooseRootAction(GameState& g, std::array<float, kDestSlots>& outPolicy);

    void updateNodeValueFromChildren(GameState& g, TreeNode& node) const;
    void backupValueSim(GameState& g, std::int32_t leafNodeIdx);
    void backupPlayoutScore(GameState& g, std::int32_t finalScore);
    void advancePlayout(GameState& g);
    void recordCommittedSlot(GameState& g, const TreeNode& root, std::size_t cu);
    void commitRootAction(GameState& g, std::int32_t chosen,
                          const std::array<float, kDestSlots>& policy,
                          bool emitDecision, const std::vector<double>& cdf);
    void compactTreeFrom(GameState& g, std::int32_t newRootIdx);

    void applyEvalOutput(GameState& g, const float* logits, float value);
    void stepGame(GameState& g, bool emitDecision, bool pauseAfterDecision,
                  const std::vector<double>& cdf);

    void parallelFor(int count, const std::function<void(int)>& fn) const;
    void workerLoop();

    int numGames_ = 0;
    int numThreads_ = 1;
    bool evalMode_ = false;
    bool hasReset_ = false;
    DestSearchConfig config_;
    ShopOverrides shopOverrides_{};
    ConditionOverrides conditionOverrides_{};
    bool recordActions_ = false;

    std::vector<double> stageCdf_;
    std::vector<EvalEpisodeSpec> evalSpecs_;
    std::vector<GameState> games_;
    std::vector<std::int32_t> lastEvalGameIds_;
    std::vector<std::int32_t> evalIndices_;
    std::vector<std::int32_t> doneIndices_;
    std::vector<std::int32_t> decIndices_;

    std::int64_t totalNetEvals_ = 0;
    std::int64_t totalDecisions_ = 0;

    // Persistent thread pool (numThreads_ - 1 worker threads; calling thread runs too).
    std::vector<std::thread> workers_;
    mutable std::mutex poolMutex_;
    mutable std::condition_variable workCv_;
    mutable std::condition_variable doneCv_;
    mutable std::function<void(int)> currentTask_;
    mutable std::atomic<int> nextIndex_{0};
    mutable int taskCount_ = 0;
    mutable std::uint64_t jobGeneration_ = 0;
    mutable int activeWorkers_ = 0;
    bool stopPool_ = false;
};
