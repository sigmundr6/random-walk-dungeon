#include "agent/DestSearch.h"

#include "agent/Reward.h"

#include <algorithm>
#include <cmath>
#include <cstring>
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

int resolveThreadCount(int requested, int numGames) {
    int count = requested;
    if (count <= 0) {
        const unsigned int hw = std::thread::hardware_concurrency();
        count = hw == 0 ? 1 : static_cast<int>(hw);
    }
    return std::max(1, std::min(count, std::max(1, numGames)));
}

int ceilLog2(int n) {
    int p = 0;
    int v = 1;
    while (v < n) {
        v <<= 1;
        ++p;
    }
    return p;
}

void validateConfig(const DestSearchConfig& cfg) {
    if (cfg.sims < 0) {
        throw std::invalid_argument("sims must be non-negative");
    }
    if (cfg.topM <= 0) {
        throw std::invalid_argument("topM must be positive");
    }
    if (!(std::isfinite(cfg.gumbelScale) && cfg.gumbelScale >= 0.0f)) {
        throw std::invalid_argument("gumbelScale must be finite and non-negative");
    }
    if (!(std::isfinite(cfg.maxVisitInit) && cfg.maxVisitInit >= 0.0f)) {
        throw std::invalid_argument("maxVisitInit must be finite and non-negative");
    }
    if (!(std::isfinite(cfg.valueScale) && cfg.valueScale >= 0.0f)) {
        throw std::invalid_argument("valueScale must be finite and non-negative");
    }
    if (cfg.maxNodes < 1) {
        throw std::invalid_argument("maxNodes must be at least 1");
    }
}

int argmaxValid(const std::array<std::uint8_t, kDestSlots>& mask,
                const std::array<float, kDestSlots>& scores) {
    int best = -1;
    float bestScore = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < kDestSlots; ++s) {
        if (!mask[static_cast<std::size_t>(s)]) continue;
        const float v = scores[static_cast<std::size_t>(s)];
        if (best < 0 || v > bestScore) {
            best = s;
            bestScore = v;
        }
    }
    return best;
}

int firstValidSlot(const std::array<std::uint8_t, kDestSlots>& mask) {
    for (int s = 0; s < kDestSlots; ++s) {
        if (mask[static_cast<std::size_t>(s)]) return s;
    }
    return -1;
}

}  // namespace

DestSearch::DestSearch(int numGames, int numThreads, const DestSearchConfig& config,
                       const std::vector<float>& stageWeights)
    : numGames_(numGames),
      numThreads_(resolveThreadCount(numThreads, numGames)),
      evalMode_(false),
      config_(config) {
    if (numGames_ <= 0) {
        throw std::invalid_argument("numGames must be positive");
    }
    validateConfig(config_);

    if (stageWeights.empty()) {
        std::vector<float> defaults(kBaseStageCount, 1.0f);
        stageCdf_ = buildCdf(defaults.data(), static_cast<int>(defaults.size()));
    } else {
        stageCdf_ = buildCdf(stageWeights.data(), static_cast<int>(stageWeights.size()));
    }

    games_.resize(static_cast<std::size_t>(numGames_));
    for (int i = 0; i < numGames_; ++i) {
        std::uint64_t s = config_.seed ^ (static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
        games_[static_cast<std::size_t>(i)].rngState = splitMix64(s);
        std::uint64_t gs =
            (config_.seed ^ 0xD1B54A32D192ED03ULL) ^
            (static_cast<std::uint64_t>(i) * 0xBF58476D1CE4E5B9ULL);
        games_[static_cast<std::size_t>(i)].gumbelRngState = splitMix64(gs);
    }

    evalIndices_.reserve(static_cast<std::size_t>(numGames_));
    doneIndices_.reserve(static_cast<std::size_t>(numGames_));
    decIndices_.reserve(static_cast<std::size_t>(numGames_));
    lastEvalGameIds_.reserve(static_cast<std::size_t>(numGames_));

    workers_.reserve(static_cast<std::size_t>(numThreads_ - 1));
    for (int t = 1; t < numThreads_; ++t) {
        workers_.emplace_back(&DestSearch::workerLoop, this);
    }
}

DestSearch::DestSearch(int numGames, int numThreads, const DestSearchConfig& config,
                       const std::vector<EvalEpisodeSpec>& evalSpecs)
    : numGames_(numGames),
      numThreads_(resolveThreadCount(numThreads, numGames)),
      evalMode_(true),
      config_(config),
      evalSpecs_(evalSpecs) {
    if (numGames_ <= 0) {
        throw std::invalid_argument("numGames must be positive");
    }
    if (static_cast<int>(evalSpecs_.size()) != numGames_) {
        throw std::invalid_argument("evalSpecs size must equal numGames");
    }
    validateConfig(config_);
    for (const EvalEpisodeSpec& spec : evalSpecs_) {
        (void)stageInfo(spec.stage);
    }

    games_.resize(static_cast<std::size_t>(numGames_));
    for (int i = 0; i < numGames_; ++i) {
        std::uint64_t gs =
            (config_.seed ^ 0xD1B54A32D192ED03ULL) ^
            (static_cast<std::uint64_t>(i) * 0xBF58476D1CE4E5B9ULL);
        games_[static_cast<std::size_t>(i)].gumbelRngState = splitMix64(gs);
    }

    evalIndices_.reserve(static_cast<std::size_t>(numGames_));
    doneIndices_.reserve(static_cast<std::size_t>(numGames_));
    decIndices_.reserve(static_cast<std::size_t>(numGames_));
    lastEvalGameIds_.reserve(static_cast<std::size_t>(numGames_));

    workers_.reserve(static_cast<std::size_t>(numThreads_ - 1));
    for (int t = 1; t < numThreads_; ++t) {
        workers_.emplace_back(&DestSearch::workerLoop, this);
    }
}

DestSearch::~DestSearch() {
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

void DestSearch::setStageWeights(const float* weights, int count) {
    if (evalMode_) {
        throw std::invalid_argument("Cannot set stage weights in evaluation mode");
    }
    stageCdf_ = buildCdf(weights, count);
}

void DestSearch::setVaryConditions(bool vary) {
    if (evalMode_) {
        throw std::invalid_argument("Cannot vary conditions in evaluation mode");
    }
    config_.varyConditions = vary;
}

void DestSearch::setShopFraction(double fraction) {
    if (evalMode_) {
        throw std::invalid_argument("Cannot set shop fraction in evaluation mode");
    }
    if (!(std::isfinite(fraction) && fraction >= 0.0 && fraction <= 1.0)) {
        throw std::invalid_argument("shopFraction must be finite and in [0, 1]");
    }
    config_.shopFraction = fraction;
}

void DestSearch::setShopOverrides(const ShopOverrides& overrides) {
    if (!evalMode_) {
        throw std::invalid_argument("Cannot set shop overrides outside evaluation mode");
    }
    if (hasReset_) {
        throw std::invalid_argument("Cannot set shop overrides after reset");
    }
    validateShopOverrides(overrides);
    shopOverrides_ = overrides;
}

void DestSearch::setConditionOverrides(const ConditionOverrides& overrides) {
    if (!evalMode_) {
        throw std::invalid_argument("Cannot set condition overrides outside evaluation mode");
    }
    if (hasReset_) {
        throw std::invalid_argument("Cannot set condition overrides after reset");
    }
    validateConditionOverrides(overrides);
    for (const EvalEpisodeSpec& spec : evalSpecs_) {
        LevelConfig cfg = stageConfig(spec.stage);
        applyConditionOverrides(cfg, overrides);
    }
    conditionOverrides_ = overrides;
}

void DestSearch::setRecordActions(bool enabled) {
    if (!evalMode_) {
        throw std::invalid_argument("Cannot record actions outside evaluation mode");
    }
    if (hasReset_) {
        throw std::invalid_argument("Cannot set record actions after reset");
    }
    recordActions_ = enabled;
}

std::uint64_t DestSearch::nextSeed(GameState& g) {
    constexpr std::uint64_t kSpan = std::numeric_limits<std::uint64_t>::max() - kMinTrainSeed;
    return kMinTrainSeed + (splitMix64(g.rngState) % kSpan);
}

std::int32_t DestSearch::sampleStage(GameState& g, const std::vector<double>& cdf) {
    const double u = uniform01(g.rngState);
    for (std::size_t i = 0; i < cdf.size(); ++i) {
        if (u < cdf[i]) return static_cast<std::int32_t>(i);
    }
    return static_cast<std::int32_t>(cdf.size() - 1);
}

float DestSearch::sampleGumbel(GameState& g) {
    if (config_.gumbelScale == 0.0f) return 0.0f;
    constexpr double kEps = 1e-12;
    const double u = std::clamp(uniform01(g.gumbelRngState), kEps, 1.0 - kEps);
    return config_.gumbelScale * static_cast<float>(-std::log(-std::log(u)));
}

void DestSearch::startEpisode(GameState& g, std::int32_t stage, std::uint64_t levelSeed) {
    g.stage = stage;
    g.levelSeed = levelSeed;
    const bool vary = !evalMode_ && config_.varyConditions;
    const double shopFrac = evalMode_ ? 0.0 : config_.shopFraction;
    g.episodeVaryConditions = vary;
    g.episodeShopFraction = shopFrac;
    const ShopOverrides* overrides = evalMode_ ? &shopOverrides_ : nullptr;
    const ConditionOverrides* condOverrides = evalMode_ ? &conditionOverrides_ : nullptr;
    const State initial = g.core.loadLevel(stage, levelSeed, vary, shopFrac, overrides, condOverrides);
    g.rewardScale = std::sqrt(25.0f + static_cast<float>(g.core.cache.totalGold));
    g.actionLog.clear();
    g.decisionEnds.clear();
    g.moves = 0;
    g.decisions = 0;
    g.damageTaken = 0;
    g.initialPlayoutScore = 0;
    g.initialPlayoutDone = false;
    g.evalFinished = false;
    g.needsEval = false;
    g.evalIsScratchPlayout = false;
    g.evalNodeIdx = -1;
    g.scratchHasEval = false;
    g.shInitialized = false;
    g.shActive.clear();
    g.shBudgetRemaining = 0;
    g.shSimsUsedThisDecision = 0;
    g.simPath.clear();
    g.playoutPath.clear();
    g.playoutCurNode = -1;
    g.playoutLeafNode = -1;

    g.nodes.clear();
    g.routeBytes.clear();
    g.rootIdx = allocateNode(g, initial);
    g.phase = Phase::NeedRootEval;
}

std::int32_t DestSearch::allocateNode(GameState& g, const State& state) {
    if (static_cast<std::int32_t>(g.nodes.size()) >= config_.maxNodes) {
        return -1;
    }
    const std::int32_t idx = static_cast<std::int32_t>(g.nodes.size());
    g.nodes.emplace_back();
    g.nodes.back().state = state;
    if (g.nodes.size() > g.maxObservedNodes) {
        g.maxObservedNodes = g.nodes.size();
    }
    return idx;
}

void DestSearch::storeCandidates(GameState& g, TreeNode& node) {
    node.validMask = g.core.validMask;
    node.slotItem = g.core.slotItem;
    node.validCount = 0;
    for (int s = 0; s < kDestSlots; ++s) {
        const std::size_t su = static_cast<std::size_t>(s);
        if (node.validMask[su]) {
            ++node.validCount;
            const auto& r = g.core.routes[su];
            node.routeOffset[su] = static_cast<std::uint32_t>(g.routeBytes.size());
            node.routeLen[su] = static_cast<std::uint16_t>(r.size());
            for (const Direction d : r) {
                g.routeBytes.push_back(static_cast<std::uint8_t>(d));
            }
        } else {
            node.routeOffset[su] = 0;
            node.routeLen[su] = 0;
            node.slotItem[su] = -1;
        }
        node.childIdx[su] = -1;
        node.visits[su] = 0;
        node.sumReturn[su] = 0.0;
        node.bestReturn[su] = 0.0f;
        node.reward[su] = 0.0f;
        node.edgeReward[su] = 0;
        node.hasReward[su] = 0;
        node.hasBestScore[su] = 0;
        node.bestSlotScore[su] = 0;
    }
    node.candidatesReady = true;
}

void DestSearch::storeScratchCandidates(GameState& g) {
    g.scratchMask = g.core.validMask;
    g.scratchSlotItem = g.core.slotItem;
    g.scratchRouteBytes.clear();
    for (int s = 0; s < kDestSlots; ++s) {
        const std::size_t su = static_cast<std::size_t>(s);
        if (g.scratchMask[su]) {
            const auto& r = g.core.routes[su];
            g.scratchRouteOffset[su] = static_cast<std::uint32_t>(g.scratchRouteBytes.size());
            g.scratchRouteLen[su] = static_cast<std::uint16_t>(r.size());
            for (const Direction d : r) {
                g.scratchRouteBytes.push_back(static_cast<std::uint8_t>(d));
            }
        } else {
            g.scratchRouteOffset[su] = 0;
            g.scratchRouteLen[su] = 0;
            g.scratchSlotItem[su] = -1;
        }
    }
}

void DestSearch::replayNodeEdge(GameState& g, std::int32_t nodeIdx, std::int32_t slot,
                                State& outAfter, std::int32_t& outEdgeReward,
                                float& outScaledReward, std::int32_t* damageTaken) const {
    const TreeNode& node = g.nodes[static_cast<std::size_t>(nodeIdx)];
    const std::size_t su = static_cast<std::size_t>(slot);
    outAfter = node.state;
    const std::uint32_t off = node.routeOffset[su];
    const std::uint16_t len = node.routeLen[su];
    const std::uint8_t* ptr = len > 0 ? (g.routeBytes.data() + off) : nullptr;
    (void)g.core.applyPackedSlot(ptr, len, node.slotItem[su], outAfter, damageTaken);
    outEdgeReward = reward(node.state, outAfter);
    outScaledReward = static_cast<float>(outEdgeReward) / g.rewardScale;
}

void DestSearch::replayScratchEdge(GameState& g, std::int32_t slot, State& outAfter) const {
    const std::size_t su = static_cast<std::size_t>(slot);
    outAfter = g.scratchPlayoutState;
    const std::uint32_t off = g.scratchRouteOffset[su];
    const std::uint16_t len = g.scratchRouteLen[su];
    const std::uint8_t* ptr = len > 0 ? (g.scratchRouteBytes.data() + off) : nullptr;
    (void)g.core.applyPackedSlot(ptr, len, g.scratchSlotItem[su], outAfter, nullptr);
}

void DestSearch::computeCompletedQAndSigma(const GameState& g, const TreeNode& node,
                                           std::array<float, kDestSlots>& outSigma,
                                           std::array<float, kDestSlots>& outCompletedQ) const {
    outSigma.fill(0.0f);
    outCompletedQ.fill(0.0f);

    // 1. Masked softmax prior probabilities over valid slots.
    float maxLogit = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < kDestSlots; ++s) {
        if (!node.validMask[static_cast<std::size_t>(s)]) continue;
        maxLogit = std::max(maxLogit, node.logits[static_cast<std::size_t>(s)]);
    }
    std::array<double, kDestSlots> probs{};
    double probSum = 0.0;
    for (int s = 0; s < kDestSlots; ++s) {
        const std::size_t su = static_cast<std::size_t>(s);
        if (!node.validMask[su]) continue;
        const double e = std::exp(static_cast<double>(node.logits[su] - maxLogit));
        probs[su] = e;
        probSum += e;
    }
    if (probSum > 0.0) {
        const double inv = 1.0 / probSum;
        for (int s = 0; s < kDestSlots; ++s) probs[static_cast<std::size_t>(s)] *= inv;
    }

    // 2. Empirical Q-values and mctx mixed value completion.
    std::int32_t sumVisits = 0;
    std::int32_t maxVisits = 0;
    double visitedProbSum = 0.0;
    std::array<double, kDestSlots> empQ{};
    for (int s = 0; s < kDestSlots; ++s) {
        const std::size_t su = static_cast<std::size_t>(s);
        if (!node.validMask[su]) continue;
        const std::int32_t n = node.visits[su];
        sumVisits += n;
        if (n > maxVisits) maxVisits = n;
        if (n > 0) {
            visitedProbSum += probs[su];
            if (config_.backupMode == DestBackupMode::Max) {
                empQ[su] = static_cast<double>(node.bestReturn[su]);
            } else {
                empQ[su] = node.sumReturn[su] / static_cast<double>(n);
            }
        }
    }

    double weightedQ = 0.0;
    if (visitedProbSum > 0.0) {
        for (int s = 0; s < kDestSlots; ++s) {
            const std::size_t su = static_cast<std::size_t>(s);
            if (!node.validMask[su] || node.visits[su] <= 0) continue;
            weightedQ += (probs[su] * empQ[su]) / visitedProbSum;
        }
    }
    const double rawValue = static_cast<double>(node.netValue);
    const double mixedValue =
        (rawValue + static_cast<double>(sumVisits) * weightedQ) /
        (static_cast<double>(sumVisits) + 1.0);

    float minQ = std::numeric_limits<float>::infinity();
    float maxQ = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < kDestSlots; ++s) {
        const std::size_t su = static_cast<std::size_t>(s);
        if (!node.validMask[su]) continue;
        const float q = static_cast<float>(node.visits[su] > 0 ? empQ[su] : mixedValue);
        outCompletedQ[su] = q;
        if (q < minQ) minQ = q;
        if (q > maxQ) maxQ = q;
    }

    // 3. Min-max rescale over valid slots and scale by (maxvisit_init + max_visits) * value_scale.
    constexpr float kEps = 1e-8f;
    const float denom = std::max(maxQ - minQ, kEps);
    const float scale = (config_.maxVisitInit + static_cast<float>(maxVisits)) * config_.valueScale;
    for (int s = 0; s < kDestSlots; ++s) {
        const std::size_t su = static_cast<std::size_t>(s);
        if (!node.validMask[su]) continue;
        const float rescaled = (outCompletedQ[su] - minQ) / denom;
        outSigma[su] = scale * rescaled;
    }
    (void)g;
}

void DestSearch::computeImprovedPolicy(const GameState& g, const TreeNode& node,
                                       const std::array<float, kDestSlots>& sigma,
                                       std::array<float, kDestSlots>& outPolicy) const {
    outPolicy.fill(0.0f);
    float maxVal = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < kDestSlots; ++s) {
        const std::size_t su = static_cast<std::size_t>(s);
        if (!node.validMask[su]) continue;
        maxVal = std::max(maxVal, node.logits[su] + sigma[su]);
    }
    double sum = 0.0;
    std::array<double, kDestSlots> exps{};
    for (int s = 0; s < kDestSlots; ++s) {
        const std::size_t su = static_cast<std::size_t>(s);
        if (!node.validMask[su]) continue;
        const double e = std::exp(static_cast<double>(node.logits[su] + sigma[su] - maxVal));
        exps[su] = e;
        sum += e;
    }
    if (sum > 0.0) {
        const double inv = 1.0 / sum;
        for (int s = 0; s < kDestSlots; ++s) {
            const std::size_t su = static_cast<std::size_t>(s);
            if (!node.validMask[su]) continue;
            outPolicy[su] = static_cast<float>(exps[su] * inv);
        }
    }
    (void)g;
}

std::int32_t DestSearch::selectInteriorSlot(const GameState& g, const TreeNode& node) const {
    if (node.validCount <= 1) {
        return firstValidSlot(node.validMask);
    }
    std::array<float, kDestSlots> sigma{};
    std::array<float, kDestSlots> completedQ{};
    std::array<float, kDestSlots> piImproved{};
    computeCompletedQAndSigma(g, node, sigma, completedQ);
    computeImprovedPolicy(g, node, sigma, piImproved);

    std::int32_t totalVisits = 0;
    for (int s = 0; s < kDestSlots; ++s) {
        if (node.validMask[static_cast<std::size_t>(s)]) {
            totalVisits += node.visits[static_cast<std::size_t>(s)];
        }
    }
    const float invDenom = 1.0f / (1.0f + static_cast<float>(totalVisits));
    int best = -1;
    float bestScore = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < kDestSlots; ++s) {
        const std::size_t su = static_cast<std::size_t>(s);
        if (!node.validMask[su]) continue;
        const float score = piImproved[su] - static_cast<float>(node.visits[su]) * invDenom;
        if (best < 0 || score > bestScore) {
            best = s;
            bestScore = score;
        }
    }
    return best;
}

void DestSearch::initSequentialHalving(GameState& g) {
    const TreeNode& root = g.nodes[static_cast<std::size_t>(g.rootIdx)];
    g.shInitialized = true;
    g.shDecisionVisits.fill(0);
    g.shPhaseVisits.fill(0);
    g.shSimsUsedThisDecision = 0;
    g.shActive.clear();
    g.rootGumbel.fill(0.0f);

    if (root.validCount <= 1 || config_.sims == 0) {
        g.shBudgetRemaining = 0;
        g.shNumPhases = 0;
        g.shPhase = 0;
        g.shTargetPerActive = 0;
        return;
    }

    for (int s = 0; s < kDestSlots; ++s) {
        const std::size_t su = static_cast<std::size_t>(s);
        if (!root.validMask[su]) continue;
        g.rootGumbel[su] = sampleGumbel(g);
        g.shActive.push_back(s);
    }

    std::sort(g.shActive.begin(), g.shActive.end(), [&](int a, int b) {
        const float sa = g.rootGumbel[static_cast<std::size_t>(a)] +
                         root.logits[static_cast<std::size_t>(a)];
        const float sb = g.rootGumbel[static_cast<std::size_t>(b)] +
                         root.logits[static_cast<std::size_t>(b)];
        if (sa != sb) return sa > sb;
        return a < b;
    });

    const int m = std::min(config_.topM, static_cast<int>(g.shActive.size()));
    g.shActive.resize(static_cast<std::size_t>(m));
    g.shNumPhases = std::max(1, ceilLog2(m));
    g.shPhase = 0;
    g.shBudgetRemaining = config_.sims;
    g.shTargetPerActive =
        std::max(1, config_.sims / (g.shNumPhases * static_cast<int>(g.shActive.size())));
}

std::int32_t DestSearch::selectRootSimSlot(GameState& g) {
    const TreeNode& root = g.nodes[static_cast<std::size_t>(g.rootIdx)];
    std::array<float, kDestSlots> sigma{};
    std::array<float, kDestSlots> completedQ{};
    computeCompletedQAndSigma(g, root, sigma, completedQ);

    int best = g.shActive.front();
    int minPhaseVisits = std::numeric_limits<int>::max();
    float bestScore = -std::numeric_limits<float>::infinity();
    for (const int s : g.shActive) {
        const std::size_t su = static_cast<std::size_t>(s);
        const int pv = g.shPhaseVisits[su];
        const float sc = g.rootGumbel[su] + root.logits[su] + sigma[su];
        if (pv < minPhaseVisits || (pv == minPhaseVisits && (sc > bestScore || (sc == bestScore && s < best)))) {
            minPhaseVisits = pv;
            bestScore = sc;
            best = s;
        }
    }
    return best;
}

void DestSearch::onRootSimCompleted(GameState& g, std::int32_t slot) {
    const std::size_t su = static_cast<std::size_t>(slot);
    ++g.shDecisionVisits[su];
    ++g.shPhaseVisits[su];
    ++g.shSimsUsedThisDecision;
    --g.shBudgetRemaining;

    if (g.shBudgetRemaining <= 0) return;

    bool phaseDone = true;
    for (const int s : g.shActive) {
        if (g.shPhaseVisits[static_cast<std::size_t>(s)] < g.shTargetPerActive) {
            phaseDone = false;
            break;
        }
    }
    if (!phaseDone) return;

    const TreeNode& root = g.nodes[static_cast<std::size_t>(g.rootIdx)];
    std::array<float, kDestSlots> sigma{};
    std::array<float, kDestSlots> completedQ{};
    computeCompletedQAndSigma(g, root, sigma, completedQ);

    if (g.shActive.size() > 1 && g.shPhase + 1 < g.shNumPhases) {
        std::sort(g.shActive.begin(), g.shActive.end(), [&](int a, int b) {
            const float sa = g.rootGumbel[static_cast<std::size_t>(a)] +
                             root.logits[static_cast<std::size_t>(a)] +
                             sigma[static_cast<std::size_t>(a)];
            const float sb = g.rootGumbel[static_cast<std::size_t>(b)] +
                             root.logits[static_cast<std::size_t>(b)] +
                             sigma[static_cast<std::size_t>(b)];
            if (sa != sb) return sa > sb;
            return a < b;
        });
        const std::size_t nextK = (g.shActive.size() + 1) / 2;
        g.shActive.resize(nextK);
        ++g.shPhase;
        g.shPhaseVisits.fill(0);
        g.shTargetPerActive =
            std::max(1, config_.sims / (g.shNumPhases * static_cast<int>(g.shActive.size())));
    } else if (g.shActive.size() > 1) {
        // All phases completed with leftover budget: continue on the top winner.
        std::sort(g.shActive.begin(), g.shActive.end(), [&](int a, int b) {
            const float sa = g.rootGumbel[static_cast<std::size_t>(a)] +
                             root.logits[static_cast<std::size_t>(a)] +
                             sigma[static_cast<std::size_t>(a)];
            const float sb = g.rootGumbel[static_cast<std::size_t>(b)] +
                             root.logits[static_cast<std::size_t>(b)] +
                             sigma[static_cast<std::size_t>(b)];
            if (sa != sb) return sa > sb;
            return a < b;
        });
        g.shActive.resize(1);
        g.shPhaseVisits.fill(0);
        g.shTargetPerActive = g.shBudgetRemaining;
    } else {
        g.shTargetPerActive += g.shBudgetRemaining;
    }
}

std::int32_t DestSearch::chooseRootAction(GameState& g, std::array<float, kDestSlots>& outPolicy) {
    const TreeNode& root = g.nodes[static_cast<std::size_t>(g.rootIdx)];
    if (root.validCount <= 1) {
        const int s = firstValidSlot(root.validMask);
        outPolicy.fill(0.0f);
        if (s >= 0) outPolicy[static_cast<std::size_t>(s)] = 1.0f;
        g.lastCompletedDecisionSims = 0;
        return s;
    }
    if (config_.sims == 0) {
        const int s = argmaxValid(root.validMask, root.logits);
        outPolicy.fill(0.0f);
        if (s >= 0) outPolicy[static_cast<std::size_t>(s)] = 1.0f;
        g.lastCompletedDecisionSims = 0;
        return s;
    }

    std::array<float, kDestSlots> sigma{};
    std::array<float, kDestSlots> completedQ{};
    computeCompletedQAndSigma(g, root, sigma, completedQ);
    computeImprovedPolicy(g, root, sigma, outPolicy);

    // Sequential halving winner score = gumbel + logits + sigma(completed_q).
    int shWinner = g.shActive.empty() ? firstValidSlot(root.validMask) : g.shActive.front();
    float shWinnerScore = -std::numeric_limits<float>::infinity();
    for (const int s : g.shActive) {
        const std::size_t su = static_cast<std::size_t>(s);
        const float sc = g.rootGumbel[su] + root.logits[su] + sigma[su];
        if (sc > shWinnerScore || (sc == shWinnerScore && s < shWinner)) {
            shWinnerScore = sc;
            shWinner = s;
        }
    }

    g.lastCompletedDecisionSims = g.shSimsUsedThisDecision;

    if (config_.leafMode == DestLeafMode::Playout) {
        int bestSlot = -1;
        std::int32_t bestFinalScore = std::numeric_limits<std::int32_t>::min();
        float bestTieScore = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < kDestSlots; ++s) {
            const std::size_t su = static_cast<std::size_t>(s);
            if (!root.validMask[su] || !root.hasBestScore[su]) continue;
            const std::int32_t fs = root.bestSlotScore[su];
            const float tie = g.rootGumbel[su] + root.logits[su] + sigma[su];
            if (bestSlot < 0 || fs > bestFinalScore ||
                (fs == bestFinalScore && (tie > bestTieScore || (tie == bestTieScore && s < bestSlot)))) {
                bestSlot = s;
                bestFinalScore = fs;
                bestTieScore = tie;
            }
        }
        if (bestSlot >= 0) return bestSlot;
    }

    return shWinner;
}

void DestSearch::updateNodeValueFromChildren(GameState& g, TreeNode& node) const {
    if (config_.backupMode == DestBackupMode::Max) {
        bool any = false;
        float best = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < kDestSlots; ++s) {
            const std::size_t su = static_cast<std::size_t>(s);
            if (!node.validMask[su] || node.visits[su] <= 0) continue;
            if (!any || node.bestReturn[su] > best) {
                best = node.bestReturn[su];
                any = true;
            }
        }
        if (config_.leafMode == DestLeafMode::Playout && node.hasCompleted) {
            const float completedReturn =
                static_cast<float>(node.bestCompletedScore - node.state.gold) / g.rewardScale;
            if (!any || completedReturn > best) {
                best = completedReturn;
                any = true;
            }
        }
        node.value = any ? best : node.netValue;
    } else if (config_.leafMode == DestLeafMode::Playout && node.hasCompleted) {
        node.value = static_cast<float>(node.bestCompletedScore - node.state.gold) / g.rewardScale;
    }
}

void DestSearch::backupValueSim(GameState& g, std::int32_t leafNodeIdx) {
    float childVal =
        (leafNodeIdx >= 0) ? g.nodes[static_cast<std::size_t>(leafNodeIdx)].value : 0.0f;
    for (int k = static_cast<int>(g.simPath.size()) - 1; k >= 0; --k) {
        const PathStep step = g.simPath[static_cast<std::size_t>(k)];
        TreeNode& node = g.nodes[static_cast<std::size_t>(step.nodeIdx)];
        const std::size_t su = static_cast<std::size_t>(step.slot);
        const float edgeReturn = node.reward[su] + childVal;

        ++node.visits[su];
        node.sumReturn[su] += static_cast<double>(edgeReturn);
        if (config_.backupMode == DestBackupMode::Max) {
            node.bestReturn[su] = edgeReturn;
            updateNodeValueFromChildren(g, node);
            childVal = node.value;
        } else {
            if (!node.hasBestScore[su] || edgeReturn > node.bestReturn[su]) {
                node.bestReturn[su] = edgeReturn;
            }
            childVal = edgeReturn;
        }
    }
    const std::int32_t rootSlot = g.simPath.front().slot;
    g.simPath.clear();
    onRootSimCompleted(g, rootSlot);
}

void DestSearch::backupPlayoutScore(GameState& g, std::int32_t finalScore) {
    // 1. Update bestCompletedScore along playout steps WITHOUT adding tree visits.
    for (int k = static_cast<int>(g.playoutPath.size()) - 1; k >= 0; --k) {
        const PathStep step = g.playoutPath[static_cast<std::size_t>(k)];
        TreeNode& node = g.nodes[static_cast<std::size_t>(step.nodeIdx)];
        const std::size_t su = static_cast<std::size_t>(step.slot);
        if (!node.hasBestScore[su] || finalScore > node.bestSlotScore[su]) {
            node.bestSlotScore[su] = finalScore;
            node.hasBestScore[su] = 1;
        }
        if (!node.hasCompleted || finalScore > node.bestCompletedScore) {
            node.bestCompletedScore = finalScore;
            node.hasCompleted = true;
        }
        updateNodeValueFromChildren(g, node);
    }
    g.playoutPath.clear();
    g.playoutCurNode = -1;
    g.playoutLeafNode = -1;
    g.scratchHasEval = false;

    if (g.phase == Phase::InitialPlayout) {
        g.initialPlayoutScore = finalScore;
        g.initialPlayoutDone = true;
        g.phase = Phase::Deciding;
        return;
    }

    // 2. Back up along simPath, updating visits, sumReturn, bestReturn, and bestCompletedScore.
    for (int k = static_cast<int>(g.simPath.size()) - 1; k >= 0; --k) {
        const PathStep step = g.simPath[static_cast<std::size_t>(k)];
        TreeNode& node = g.nodes[static_cast<std::size_t>(step.nodeIdx)];
        const std::size_t su = static_cast<std::size_t>(step.slot);
        const float edgeReturn =
            static_cast<float>(finalScore - node.state.gold) / g.rewardScale;

        ++node.visits[su];
        node.sumReturn[su] += static_cast<double>(edgeReturn);
        if (!node.hasBestScore[su] || finalScore > node.bestSlotScore[su]) {
            node.bestSlotScore[su] = finalScore;
            node.hasBestScore[su] = 1;
        }
        if (!node.hasCompleted || finalScore > node.bestCompletedScore) {
            node.bestCompletedScore = finalScore;
            node.hasCompleted = true;
        }
        if (config_.backupMode == DestBackupMode::Max) {
            const std::int32_t cidx = node.childIdx[su];
            if (cidx >= 0) {
                node.bestReturn[su] =
                    node.reward[su] + g.nodes[static_cast<std::size_t>(cidx)].value;
            } else {
                node.bestReturn[su] = edgeReturn;
            }
        } else {
            node.bestReturn[su] =
                static_cast<float>(node.bestSlotScore[su] - node.state.gold) / g.rewardScale;
        }
        updateNodeValueFromChildren(g, node);
    }

    const std::int32_t rootSlot = g.simPath.front().slot;
    g.simPath.clear();
    g.phase = Phase::Deciding;
    onRootSimCompleted(g, rootSlot);
}

void DestSearch::advancePlayout(GameState& g) {
    for (;;) {
        // Scratch-playout continuation (only when tree hit maxNodes).
        if (g.playoutCurNode < 0) {
            if (!g.scratchHasEval) {
                g.needsEval = true;
                g.evalIsScratchPlayout = true;
                g.evalNodeIdx = -1;
                return;
            }
            const int s = argmaxValid(g.scratchMask, g.scratchLogits);
            State after;
            replayScratchEdge(g, s, after);
            if (after.status != Status::Exploring) {
                backupPlayoutScore(g, score(after));
                return;
            }
            g.scratchPlayoutState = after;
            g.scratchHasEval = false;
            g.needsEval = true;
            g.evalIsScratchPlayout = true;
            g.evalNodeIdx = -1;
            return;
        }

        TreeNode& node = g.nodes[static_cast<std::size_t>(g.playoutCurNode)];
        if (!node.expanded) {
            g.needsEval = true;
            g.evalIsScratchPlayout = false;
            g.evalNodeIdx = g.playoutCurNode;
            return;
        }

        // Reuse an already-completed subtree result if available (never re-evaluate).
        if (node.hasCompleted && g.phase == Phase::SimPlayout) {
            backupPlayoutScore(g, node.bestCompletedScore);
            return;
        }

        const int s = argmaxValid(node.validMask, node.logits);
        const std::size_t su = static_cast<std::size_t>(s);
        g.playoutPath.push_back(PathStep{g.playoutCurNode, s});

        const std::int32_t cidx = node.childIdx[su];
        if (cidx == -2) {
            const std::int32_t finalScore = node.state.gold + node.edgeReward[su];
            backupPlayoutScore(g, finalScore);
            return;
        }
        if (cidx >= 0) {
            g.playoutCurNode = cidx;
            continue;
        }

        State after;
        std::int32_t edgeRew = 0;
        float scaledRew = 0.0f;
        replayNodeEdge(g, g.playoutCurNode, s, after, edgeRew, scaledRew);
        node.edgeReward[su] = edgeRew;
        node.reward[su] = scaledRew;
        node.hasReward[su] = 1;

        if (after.status != Status::Exploring) {
            node.childIdx[su] = -2;
            backupPlayoutScore(g, score(after));
            return;
        }

        const std::int32_t newIdx = allocateNode(g, after);
        if (newIdx >= 0) {
            g.nodes[static_cast<std::size_t>(g.playoutCurNode)].childIdx[su] = newIdx;
            g.playoutCurNode = newIdx;
            g.needsEval = true;
            g.evalIsScratchPlayout = false;
            g.evalNodeIdx = newIdx;
            return;
        }

        // Tree hit maxNodes: continue playout without adding more nodes.
        g.playoutCurNode = -1;
        g.scratchPlayoutState = after;
        g.scratchHasEval = false;
        g.needsEval = true;
        g.evalIsScratchPlayout = true;
        g.evalNodeIdx = -1;
        return;
    }
}

void DestSearch::compactTreeFrom(GameState& g, std::int32_t newRootIdx) {
    g.compactNodes.clear();
    g.compactRouteBytes.clear();
    g.remap.assign(g.nodes.size(), -1);
    g.bfsQueue.clear();

    g.remap[static_cast<std::size_t>(newRootIdx)] = 0;
    g.bfsQueue.push_back(newRootIdx);

    std::size_t qHead = 0;
    while (qHead < g.bfsQueue.size()) {
        const std::int32_t oldIdx = g.bfsQueue[qHead++];
        TreeNode& src = g.nodes[static_cast<std::size_t>(oldIdx)];
        g.compactNodes.push_back(std::move(src));
        TreeNode& dst = g.compactNodes.back();

        for (int s = 0; s < kDestSlots; ++s) {
            const std::size_t su = static_cast<std::size_t>(s);
            if (dst.validMask[su] && dst.routeLen[su] > 0) {
                const std::uint32_t newOff =
                    static_cast<std::uint32_t>(g.compactRouteBytes.size());
                g.compactRouteBytes.insert(
                    g.compactRouteBytes.end(),
                    g.routeBytes.begin() + dst.routeOffset[su],
                    g.routeBytes.begin() + dst.routeOffset[su] + dst.routeLen[su]);
                dst.routeOffset[su] = newOff;
            } else {
                dst.routeOffset[su] = 0;
            }

            const std::int32_t oldChild = dst.childIdx[su];
            if (oldChild >= 0) {
                std::int32_t& mapped = g.remap[static_cast<std::size_t>(oldChild)];
                if (mapped < 0) {
                    mapped = static_cast<std::int32_t>(g.bfsQueue.size());
                    g.bfsQueue.push_back(oldChild);
                }
                dst.childIdx[su] = mapped;
            }
        }
    }

    g.nodes.swap(g.compactNodes);
    g.routeBytes.swap(g.compactRouteBytes);
    g.rootIdx = 0;
}

void DestSearch::recordCommittedSlot(GameState& g, const TreeNode& root, std::size_t cu) {
    if (!recordActions_) return;
    const std::uint32_t off = root.routeOffset[cu];
    const std::uint16_t len = root.routeLen[cu];
    State sim = root.state;
    for (std::uint16_t i = 0; i < len; ++i) {
        const std::uint8_t d = g.routeBytes[off + i];
        if (!g.core.level.step(sim, static_cast<Direction>(d))) break;
        g.actionLog.push_back(static_cast<std::int32_t>(d));
        if (sim.status != Status::Exploring) break;
    }
    const std::int8_t item = root.slotItem[cu];
    if (item >= 0 && sim.status == Status::Exploring) {
        if (g.core.level.buy(sim, static_cast<ShopItem>(item))) {
            g.actionLog.push_back(4 + static_cast<std::int32_t>(item));
        }
    }
    g.decisionEnds.push_back(static_cast<std::int32_t>(g.actionLog.size()));
}

void DestSearch::commitRootAction(GameState& g, std::int32_t chosen,
                                  const std::array<float, kDestSlots>& policy,
                                  bool emitDecision, const std::vector<double>& cdf) {
    const TreeNode& root = g.nodes[static_cast<std::size_t>(g.rootIdx)];
    const std::size_t cu = static_cast<std::size_t>(chosen);

    if (emitDecision) {
        g.hasDecision = true;
        g.lastDecState = root.state;
        g.lastDecPolicy = policy;
        g.lastDecAction = chosen;
        g.lastDecGold = root.state.gold;
        g.lastDecScale = g.rewardScale;
    }

    // Record low-level actions before any branch clears or compacts nodes/routeBytes.
    recordCommittedSlot(g, root, cu);

    const std::uint16_t routeLen = root.routeLen[cu];
    g.moves += static_cast<std::int32_t>(routeLen);
    ++g.decisions;
    ++g.totalDecisions;
    g.shInitialized = false;

    const std::int32_t existingChild = root.childIdx[cu];
    if (existingChild == -2) {
        State after;
        std::int32_t edgeRew = 0;
        float scaledRew = 0.0f;
        replayNodeEdge(g, g.rootIdx, chosen, after, edgeRew, scaledRew, &g.damageTaken);
        const DestEpisodeStats stats = g.core.computeEpisodeStats(after);
        g.hasDone = true;
        g.lastDoneInfo = EpisodeInfo{
            score(after),
            after.gold,
            static_cast<std::int32_t>(after.status),
            g.moves,
            g.decisions,
            g.levelSeed,
            g.stage,
            g.core.cache.totalGold,
            g.initialPlayoutScore,
            stats.timeUnitsBought,
            stats.healthUnitsBought,
            stats.goldSpent,
            g.damageTaken,
            stats.finalHealth,
            stats.guardedGold,
            g.episodeVaryConditions,
            g.episodeShopFraction,
        };
        if (evalMode_) {
            g.evalFinished = true;
            g.phase = Phase::EvalFinished;
            g.nodes.clear();
            g.routeBytes.clear();
            g.rootIdx = -1;
        } else {
            const std::int32_t nextStage = sampleStage(g, cdf);
            const std::uint64_t nextLevelSeed = nextSeed(g);
            startEpisode(g, nextStage, nextLevelSeed);
        }
        return;
    }

    if (existingChild >= 0) {
        // Track damage from the committed root move before compacting away the old root.
        State tmpAfter;
        std::int32_t edgeRew = 0;
        float scaledRew = 0.0f;
        replayNodeEdge(g, g.rootIdx, chosen, tmpAfter, edgeRew, scaledRew, &g.damageTaken);
        compactTreeFrom(g, existingChild);
        g.phase = g.nodes[0].expanded ? Phase::Deciding : Phase::NeedRootEval;
        return;
    }

    State after;
    std::int32_t edgeRew = 0;
    float scaledRew = 0.0f;
    replayNodeEdge(g, g.rootIdx, chosen, after, edgeRew, scaledRew, &g.damageTaken);
    if (after.status != Status::Exploring) {
        const DestEpisodeStats stats = g.core.computeEpisodeStats(after);
        g.hasDone = true;
        g.lastDoneInfo = EpisodeInfo{
            score(after),
            after.gold,
            static_cast<std::int32_t>(after.status),
            g.moves,
            g.decisions,
            g.levelSeed,
            g.stage,
            g.core.cache.totalGold,
            g.initialPlayoutScore,
            stats.timeUnitsBought,
            stats.healthUnitsBought,
            stats.goldSpent,
            g.damageTaken,
            stats.finalHealth,
            stats.guardedGold,
            g.episodeVaryConditions,
            g.episodeShopFraction,
        };
        if (evalMode_) {
            g.evalFinished = true;
            g.phase = Phase::EvalFinished;
            g.nodes.clear();
            g.routeBytes.clear();
            g.rootIdx = -1;
        } else {
            const std::int32_t nextStage = sampleStage(g, cdf);
            const std::uint64_t nextLevelSeed = nextSeed(g);
            startEpisode(g, nextStage, nextLevelSeed);
        }
        return;
    }

    g.nodes.clear();
    g.routeBytes.clear();
    g.rootIdx = allocateNode(g, after);
    g.phase = Phase::NeedRootEval;
}

void DestSearch::applyEvalOutput(GameState& g, const float* logits, float value) {
    ++g.netEvals;
    g.needsEval = false;

    if (g.evalIsScratchPlayout) {
        std::memcpy(g.scratchLogits.data(), logits, kDestSlots * sizeof(float));
        g.scratchHasEval = true;
        g.evalIsScratchPlayout = false;
        return;
    }

    TreeNode& node = g.nodes[static_cast<std::size_t>(g.evalNodeIdx)];
    std::memcpy(node.logits.data(), logits, kDestSlots * sizeof(float));
    node.netValue = value;
    node.value = value;
    node.expanded = true;

    const std::int32_t appliedIdx = g.evalNodeIdx;
    g.evalNodeIdx = -1;

    if (g.phase == Phase::NeedRootEval) {
        if (config_.leafMode == DestLeafMode::Playout && config_.sims > 0 &&
            !g.initialPlayoutDone) {
            g.phase = Phase::InitialPlayout;
            g.playoutCurNode = g.rootIdx;
            g.playoutPath.clear();
        } else {
            g.phase = Phase::Deciding;
        }
        return;
    }

    if (g.phase == Phase::InitialPlayout || g.phase == Phase::SimPlayout) {
        return;
    }

    // Value mode leaf evaluation completed.
    if (g.phase == Phase::Deciding && !g.simPath.empty()) {
        backupValueSim(g, appliedIdx);
    }
}

void DestSearch::stepGame(GameState& g, bool emitDecision, bool pauseAfterDecision,
                          const std::vector<double>& cdf) {
    for (;;) {
        if (g.needsEval || g.phase == Phase::EvalFinished) return;

        if (g.phase == Phase::NeedStart) {
            // Only reached before reset (unreachable after reset).
            return;
        }

        if (g.phase == Phase::NeedRootEval) {
            TreeNode& root = g.nodes[static_cast<std::size_t>(g.rootIdx)];
            if (root.expanded) {
                if (config_.leafMode == DestLeafMode::Playout && config_.sims > 0 &&
                    !g.initialPlayoutDone) {
                    g.phase = Phase::InitialPlayout;
                    g.playoutCurNode = g.rootIdx;
                    g.playoutPath.clear();
                    continue;
                }
                g.phase = Phase::Deciding;
                continue;
            }
            g.needsEval = true;
            g.evalIsScratchPlayout = false;
            g.evalNodeIdx = g.rootIdx;
            return;
        }

        if (g.phase == Phase::InitialPlayout || g.phase == Phase::SimPlayout) {
            advancePlayout(g);
            if (g.needsEval) return;
            continue;
        }

        // Phase::Deciding
        if (!g.shInitialized) {
            initSequentialHalving(g);
        }

        if (g.shBudgetRemaining <= 0) {
            std::array<float, kDestSlots> policy{};
            const std::int32_t chosen = chooseRootAction(g, policy);
            commitRootAction(g, chosen, policy, emitDecision, cdf);
            if (g.phase == Phase::EvalFinished) return;
            if (pauseAfterDecision && g.hasDecision) {
                // Still queue eval right away if the new root needs one!
                if (g.phase == Phase::NeedRootEval &&
                    !g.nodes[static_cast<std::size_t>(g.rootIdx)].expanded) {
                    g.needsEval = true;
                    g.evalIsScratchPlayout = false;
                    g.evalNodeIdx = g.rootIdx;
                }
                return;
            }
            continue;
        }

        // Run one simulation starting from the root.
        g.simPath.clear();
        std::int32_t curNodeIdx = g.rootIdx;
        bool isRoot = true;
        for (;;) {
            const std::int32_t slot =
                isRoot ? selectRootSimSlot(g)
                       : selectInteriorSlot(g, g.nodes[static_cast<std::size_t>(curNodeIdx)]);
            isRoot = false;
            g.simPath.push_back(PathStep{curNodeIdx, slot});
            const std::size_t su = static_cast<std::size_t>(slot);
            const std::int32_t cidx = g.nodes[static_cast<std::size_t>(curNodeIdx)].childIdx[su];

            if (cidx == -2) {
                if (config_.leafMode == DestLeafMode::Playout) {
                    const TreeNode& pnode = g.nodes[static_cast<std::size_t>(curNodeIdx)];
                    backupPlayoutScore(g, pnode.state.gold + pnode.edgeReward[su]);
                } else {
                    backupValueSim(g, -2);
                }
                break;
            }

            if (cidx == -1) {
                State after;
                std::int32_t edgeRew = 0;
                float scaledRew = 0.0f;
                replayNodeEdge(g, curNodeIdx, slot, after, edgeRew, scaledRew);
                TreeNode& pnode = g.nodes[static_cast<std::size_t>(curNodeIdx)];
                pnode.edgeReward[su] = edgeRew;
                pnode.reward[su] = scaledRew;
                pnode.hasReward[su] = 1;

                if (after.status != Status::Exploring) {
                    pnode.childIdx[su] = -2;
                    if (config_.leafMode == DestLeafMode::Playout) {
                        backupPlayoutScore(g, score(after));
                    } else {
                        backupValueSim(g, -2);
                    }
                    break;
                }

                const std::int32_t newIdx = allocateNode(g, after);
                if (newIdx < 0) {
                    // Tree hit maxNodes: avoid unbounded growth.
                    if (config_.leafMode == DestLeafMode::Playout) {
                        g.phase = Phase::SimPlayout;
                        g.playoutCurNode = -1;
                        g.scratchPlayoutState = after;
                        g.scratchHasEval = false;
                        g.needsEval = true;
                        g.evalIsScratchPlayout = true;
                        g.evalNodeIdx = -1;
                        return;
                    }
                    backupValueSim(g, -2);
                    break;
                }

                g.nodes[static_cast<std::size_t>(curNodeIdx)].childIdx[su] = newIdx;
                if (config_.leafMode == DestLeafMode::Playout) {
                    g.phase = Phase::SimPlayout;
                    g.playoutCurNode = newIdx;
                    g.playoutLeafNode = newIdx;
                    g.playoutPath.clear();
                }
                g.needsEval = true;
                g.evalIsScratchPlayout = false;
                g.evalNodeIdx = newIdx;
                return;
            }

            // Edge already has a child node.
            if (g.nodes[static_cast<std::size_t>(curNodeIdx)].visits[su] == 0) {
                // Node was already created during a previous playout: never re-evaluate it.
                if (config_.leafMode == DestLeafMode::Playout) {
                    TreeNode& child = g.nodes[static_cast<std::size_t>(cidx)];
                    if (child.expanded && child.hasCompleted) {
                        backupPlayoutScore(g, child.bestCompletedScore);
                    } else {
                        g.phase = Phase::SimPlayout;
                        g.playoutCurNode = cidx;
                        g.playoutLeafNode = cidx;
                        g.playoutPath.clear();
                        advancePlayout(g);
                        if (g.needsEval) return;
                    }
                    break;
                }
            }

            curNodeIdx = cidx;
        }
    }
}

void DestSearch::reset() {
    const std::vector<double> cdf = stageCdf_;
    totalNetEvals_ = 0;
    totalDecisions_ = 0;
    lastEvalGameIds_.clear();

    parallelFor(numGames_, [&](int i) {
        GameState& g = games_[static_cast<std::size_t>(i)];
        g.netEvals = 0;
        g.totalDecisions = 0;
        g.hasDone = false;
        g.hasDecision = false;
        if (evalMode_) {
            const EvalEpisodeSpec& spec = evalSpecs_[static_cast<std::size_t>(i)];
            startEpisode(g, spec.stage, spec.seed);
        } else {
            const std::int32_t stage = sampleStage(g, cdf);
            const std::uint64_t levelSeed = nextSeed(g);
            startEpisode(g, stage, levelSeed);
        }
    });
    hasReset_ = true;
}

void DestSearch::advance(int prevCount, const float* prevLogits, const float* prevValues,
                         const DestSearchBuffers& out) {
    if (!hasReset_) {
        throw std::invalid_argument("Must call reset() before advance()");
    }
    if (!out.evalCount || !out.evalGameIds || !out.evalNear || !out.evalFar ||
        !out.evalNumbers || !out.evalMask || !out.evalCand || !out.evalPair || !out.evalCell) {
        throw std::invalid_argument("Required eval output buffers must not be null");
    }
    if (prevCount != static_cast<int>(lastEvalGameIds_.size())) {
        throw std::invalid_argument("prevCount (" + std::to_string(prevCount) +
                                    ") does not match pending eval count (" +
                                    std::to_string(lastEvalGameIds_.size()) + ")");
    }
    if (prevCount > 0 && (!prevLogits || !prevValues)) {
        throw std::invalid_argument("prevLogits and prevValues must not be null when prevCount > 0");
    }

    const bool emitDecision = !evalMode_ && out.decCount != nullptr;
    const bool pauseAfterDecision = emitDecision;
    const std::vector<double> cdf = stageCdf_;

    // 1. Apply network outputs from the previous batch (unique game IDs).
    if (prevCount > 0) {
        parallelFor(prevCount, [&](int r) {
            const std::int32_t gid = lastEvalGameIds_[static_cast<std::size_t>(r)];
            applyEvalOutput(games_[static_cast<std::size_t>(gid)],
                            prevLogits + static_cast<std::size_t>(r) * kDestSlots,
                            prevValues[r]);
        });
        totalNetEvals_ += prevCount;
    }
    lastEvalGameIds_.clear();

    // 2. Clear per-call flags and run all games independently in parallel.
    parallelFor(numGames_, [&](int i) {
        GameState& g = games_[static_cast<std::size_t>(i)];
        g.hasDone = false;
        g.hasDecision = false;
        stepGame(g, emitDecision, pauseAfterDecision, cdf);
    });

    // 3. Gather indices in deterministic ascending game-id order.
    evalIndices_.clear();
    doneIndices_.clear();
    decIndices_.clear();
    for (int i = 0; i < numGames_; ++i) {
        const GameState& g = games_[static_cast<std::size_t>(i)];
        if (g.hasDecision) decIndices_.push_back(i);
        if (g.hasDone) doneIndices_.push_back(i);
        if (g.needsEval) evalIndices_.push_back(i);
    }

    // 4. Write finished-episode info.
    if (out.doneCount) {
        *out.doneCount = static_cast<std::int32_t>(doneIndices_.size());
        for (std::size_t r = 0; r < doneIndices_.size(); ++r) {
            const std::int32_t gid = doneIndices_[r];
            const EpisodeInfo& info = games_[static_cast<std::size_t>(gid)].lastDoneInfo;
            if (out.doneGameIds) out.doneGameIds[r] = gid;
            if (out.doneScore) out.doneScore[r] = info.score;
            if (out.doneGold) out.doneGold[r] = info.gold;
            if (out.doneStatus) out.doneStatus[r] = info.status;
            if (out.doneMoves) out.doneMoves[r] = info.moves;
            if (out.doneDecisions) out.doneDecisions[r] = info.decisions;
            if (out.doneSeed) out.doneSeed[r] = info.seed;
            if (out.doneStage) out.doneStage[r] = info.stage;
            if (out.doneTotalGold) out.doneTotalGold[r] = info.totalGold;
            if (out.doneInitialPlayoutScore) {
                out.doneInitialPlayoutScore[r] = info.initialPlayoutScore;
            }
            if (out.doneTimeUnitsBought) out.doneTimeUnitsBought[r] = info.timeUnitsBought;
            if (out.doneHealthUnitsBought) out.doneHealthUnitsBought[r] = info.healthUnitsBought;
            if (out.doneGoldSpent) out.doneGoldSpent[r] = info.goldSpent;
            if (out.doneDamageTaken) out.doneDamageTaken[r] = info.damageTaken;
            if (out.doneFinalHealth) out.doneFinalHealth[r] = info.finalHealth;
            if (out.doneGuardedGold) out.doneGuardedGold[r] = info.guardedGold;
        }
    }

    // 5. Write training decision records (must happen before eval write so each game's DestSlot
    //    is only touched by one thread at a time; both passes run in separate parallelFor calls).
    std::int64_t decSum = 0;
    for (int i = 0; i < numGames_; ++i) {
        decSum += games_[static_cast<std::size_t>(i)].totalDecisions;
    }
    totalDecisions_ = decSum;
    if (emitDecision) {
        *out.decCount = static_cast<std::int32_t>(decIndices_.size());
        if (!decIndices_.empty()) {
            parallelFor(static_cast<int>(decIndices_.size()), [&](int r) {
                const std::int32_t gid = decIndices_[static_cast<std::size_t>(r)];
                GameState& g = games_[static_cast<std::size_t>(gid)];
                const std::size_t ur = static_cast<std::size_t>(r);
                if (out.decGameIds) out.decGameIds[ur] = gid;
                if (out.decPolicy) {
                    std::memcpy(out.decPolicy + ur * kDestSlots, g.lastDecPolicy.data(),
                                kDestSlots * sizeof(float));
                }
                if (out.decAction) out.decAction[ur] = g.lastDecAction;
                if (out.decGold) out.decGold[ur] = g.lastDecGold;
                if (out.decScale) out.decScale[ur] = g.lastDecScale;

                if (out.decNear || out.decFar || out.decNumbers || out.decMask || out.decCand ||
                    out.decPair || out.decCell) {
                    // If the game already moved on to a new level (g.hasDone), load the finished
                    // episode's level into a temporary DestSlot to rebuild the root obs accurately.
                    if (g.hasDone) {
                        DestSlot tmp;
                        (void)tmp.loadLevel(g.lastDoneInfo.stage, g.lastDoneInfo.seed,
                                            g.lastDoneInfo.varyConditions,
                                            g.lastDoneInfo.shopFraction);
                        if (out.decNear && out.decFar && out.decNumbers) {
                            tmp.writeObservation(g.lastDecState,
                                                 out.decNear + ur * kNearElements,
                                                 out.decFar + ur * kFarElements,
                                                 out.decNumbers + ur * kNumberFeatures);
                        }
                        tmp.buildCandidates(
                            g.lastDecState,
                            out.decMask ? out.decMask + ur * kDestSlots : nullptr,
                            out.decCand ? out.decCand + ur * kDestCandElements : nullptr,
                            out.decPair ? out.decPair + ur * kDestPairElements : nullptr,
                            out.decCell ? out.decCell + ur * kDestCellElements : nullptr);
                    } else {
                        if (out.decNear && out.decFar && out.decNumbers) {
                            g.core.writeObservation(g.lastDecState,
                                                    out.decNear + ur * kNearElements,
                                                    out.decFar + ur * kFarElements,
                                                    out.decNumbers + ur * kNumberFeatures);
                        }
                        g.core.buildCandidates(
                            g.lastDecState,
                            out.decMask ? out.decMask + ur * kDestSlots : nullptr,
                            out.decCand ? out.decCand + ur * kDestCandElements : nullptr,
                            out.decPair ? out.decPair + ur * kDestPairElements : nullptr,
                            out.decCell ? out.decCell + ur * kDestCellElements : nullptr);
                    }
                }
            });
        }
    }

    // 6. Write compact eval batch and store node candidates.
    const int evalCount = static_cast<int>(evalIndices_.size());
    *out.evalCount = evalCount;
    lastEvalGameIds_ = evalIndices_;
    if (evalCount > 0) {
        parallelFor(evalCount, [&](int r) {
            const std::int32_t gid = evalIndices_[static_cast<std::size_t>(r)];
            GameState& g = games_[static_cast<std::size_t>(gid)];
            const std::size_t ur = static_cast<std::size_t>(r);
            out.evalGameIds[ur] = gid;

            const State& evalState = g.evalIsScratchPlayout
                                         ? g.scratchPlayoutState
                                         : g.nodes[static_cast<std::size_t>(g.evalNodeIdx)].state;
            g.core.writeObservation(evalState,
                                    out.evalNear + ur * kNearElements,
                                    out.evalFar + ur * kFarElements,
                                    out.evalNumbers + ur * kNumberFeatures);
            g.core.buildCandidates(evalState,
                                   out.evalMask + ur * kDestSlots,
                                   out.evalCand + ur * kDestCandElements,
                                   out.evalPair + ur * kDestPairElements,
                                   out.evalCell + ur * kDestCellElements);
            if (g.evalIsScratchPlayout) {
                storeScratchCandidates(g);
            } else {
                TreeNode& node = g.nodes[static_cast<std::size_t>(g.evalNodeIdx)];
                if (!node.candidatesReady) {
                    storeCandidates(g, node);
                }
            }
        });
    }
}

void DestSearch::workerLoop() {
    std::uint64_t seenGen = 0;
    for (;;) {
        std::function<void(int)> task;
        int count = 0;
        {
            std::unique_lock<std::mutex> lock(poolMutex_);
            workCv_.wait(lock, [&] { return jobGeneration_ != seenGen; });
            if (stopPool_) return;
            seenGen = jobGeneration_;
            task = currentTask_;
            count = taskCount_;
        }

        for (;;) {
            const int i = nextIndex_.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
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

void DestSearch::parallelFor(int count, const std::function<void(int)>& fn) const {
    if (count <= 0) return;
    if (numThreads_ <= 1 || workers_.empty() || count == 1) {
        for (int i = 0; i < count; ++i) fn(i);
        return;
    }

    nextIndex_.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(poolMutex_);
        currentTask_ = fn;
        taskCount_ = count;
        activeWorkers_ = static_cast<int>(workers_.size());
        ++jobGeneration_;
    }
    workCv_.notify_all();

    for (;;) {
        const int i = nextIndex_.fetch_add(1, std::memory_order_relaxed);
        if (i >= count) break;
        fn(i);
    }

    std::unique_lock<std::mutex> lock(poolMutex_);
    doneCv_.wait(lock, [&] { return activeWorkers_ == 0; });
}

std::size_t DestSearch::gameNodeCount(int gameIdx) const {
    return games_[static_cast<std::size_t>(gameIdx)].nodes.size();
}

std::size_t DestSearch::gameMaxNodeCount(int gameIdx) const {
    return games_[static_cast<std::size_t>(gameIdx)].maxObservedNodes;
}

std::int32_t DestSearch::gameLastDecisionSims(int gameIdx) const {
    return games_[static_cast<std::size_t>(gameIdx)].lastCompletedDecisionSims;
}

std::int32_t DestSearch::gameInitialPlayoutScore(int gameIdx) const {
    return games_[static_cast<std::size_t>(gameIdx)].initialPlayoutScore;
}

std::int32_t DestSearch::gameFinalScore(int gameIdx) const {
    return games_[static_cast<std::size_t>(gameIdx)].lastDoneInfo.score;
}

bool DestSearch::gameFinished(int gameIdx) const {
    return games_[static_cast<std::size_t>(gameIdx)].evalFinished;
}

std::int32_t DestSearch::gameTotalGold(int gameIdx) const {
    return games_[static_cast<std::size_t>(gameIdx)].core.cache.totalGold;
}

const Level& DestSearch::gameLevel(int gameIdx) const {
    return games_[static_cast<std::size_t>(gameIdx)].core.level;
}

const State& DestSearch::gameRootState(int gameIdx) const {
    const GameState& g = games_[static_cast<std::size_t>(gameIdx)];
    return g.nodes[static_cast<std::size_t>(g.rootIdx)].state;
}

const std::uint8_t* DestSearch::gameRootValidMask(int gameIdx) const {
    const GameState& g = games_[static_cast<std::size_t>(gameIdx)];
    return g.nodes[static_cast<std::size_t>(g.rootIdx)].validMask.data();
}

std::vector<Direction> DestSearch::gameRootRoute(int gameIdx, int slot) const {
    const GameState& g = games_[static_cast<std::size_t>(gameIdx)];
    const TreeNode& root = g.nodes[static_cast<std::size_t>(g.rootIdx)];
    const std::size_t su = static_cast<std::size_t>(slot);
    std::vector<Direction> out;
    out.reserve(root.routeLen[su]);
    for (std::uint16_t i = 0; i < root.routeLen[su]; ++i) {
        out.push_back(static_cast<Direction>(g.routeBytes[root.routeOffset[su] + i]));
    }
    return out;
}

std::int8_t DestSearch::gameRootSlotItem(int gameIdx, int slot) const {
    const GameState& g = games_[static_cast<std::size_t>(gameIdx)];
    const TreeNode& root = g.nodes[static_cast<std::size_t>(g.rootIdx)];
    return root.slotItem[static_cast<std::size_t>(slot)];
}

const LevelCache& DestSearch::gameCache(int gameIdx) const {
    return games_[static_cast<std::size_t>(gameIdx)].core.cache;
}

const std::vector<std::int32_t>& DestSearch::gameActions(int gameIdx) const {
    return games_[static_cast<std::size_t>(gameIdx)].actionLog;
}

const std::vector<std::int32_t>& DestSearch::gameDecisionEnds(int gameIdx) const {
    return games_[static_cast<std::size_t>(gameIdx)].decisionEnds;
}
