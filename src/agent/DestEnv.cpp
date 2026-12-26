#include "agent/DestEnv.h"

#include "agent/BatchEnv.h"  // for EvalEpisodeSpec
#include "agent/Reward.h"
#include "sim/LevelGenerator.h"
#include "sim/SafeRoute.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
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

float squashGold(int g) {
    if (g <= 0) return 0.0f;
    const float fg = static_cast<float>(g);
    return fg / (fg + kGoldSquashScale);
}

float squashRatio(double r) {
    if (r <= 0.0) return 0.0f;
    const float fr = static_cast<float>(r);
    return fr / (fr + 5.0f);
}

float clampOffset(int delta) {
    const float v = static_cast<float>(delta) * (1.0f / 60.0f);
    return std::max(-2.0f, std::min(2.0f, v));
}

struct HeapNode {
    std::int32_t dist;
    std::int32_t idx;
};

struct WorseHeapNode {
    bool operator()(const HeapNode& a, const HeapNode& b) const { return a.dist > b.dist; }
};

void bumpStamp(std::vector<std::uint32_t>& stamps, std::uint32_t& curStamp, std::size_t needed) {
    if (stamps.size() < needed) {
        stamps.assign(needed, 0u);
        curStamp = 0;
    }
    if (curStamp == std::numeric_limits<std::uint32_t>::max()) {
        std::fill(stamps.begin(), stamps.end(), 0u);
        curStamp = 0;
    }
    ++curStamp;
}

}  // namespace

DestEnv::DestEnv(int numEnvs, int numThreads, std::uint64_t seed,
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
        workers_.emplace_back(&DestEnv::workerLoop, this);
    }
}

DestEnv::DestEnv(int numEnvs, int numThreads, const std::vector<EvalEpisodeSpec>& evalSpecs)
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
        workers_.emplace_back(&DestEnv::workerLoop, this);
    }
}

DestEnv::~DestEnv() {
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

void DestEnv::setStageWeights(const float* weights, int count) {
    if (evalMode_) {
        throw std::invalid_argument("Cannot set stage weights in evaluation mode");
    }
    stageCdf_ = buildCdf(weights, count);
}

void DestEnv::setVaryConditions(bool vary) {
    if (evalMode_) {
        throw std::invalid_argument("Cannot vary conditions in evaluation mode");
    }
    varyConditions_ = vary;
}

void DestEnv::setShopFraction(double fraction) {
    if (evalMode_) {
        throw std::invalid_argument("Cannot set shop fraction in evaluation mode");
    }
    if (!(std::isfinite(fraction) && fraction >= 0.0 && fraction <= 1.0)) {
        throw std::invalid_argument("shopFraction must be finite and in [0, 1]");
    }
    shopFraction_ = fraction;
}

void DestEnv::setShopOverrides(const ShopOverrides& overrides) {
    if (!evalMode_) {
        throw std::invalid_argument("Cannot set shop overrides outside evaluation mode");
    }
    if (hasReset_) {
        throw std::invalid_argument("Cannot set shop overrides after reset");
    }
    validateShopOverrides(overrides);
    shopOverrides_ = overrides;
}

std::uint64_t DestEnv::nextSeed(EnvSlot& slot) {
    constexpr std::uint64_t kSpan =
        std::numeric_limits<std::uint64_t>::max() - kMinTrainSeed;
    return kMinTrainSeed + (splitMix64(slot.rngState) % kSpan);
}

std::int32_t DestEnv::sampleStage(EnvSlot& slot, const std::vector<double>& cdf) {
    const double u = uniform01(slot.rngState);
    for (std::size_t i = 0; i < cdf.size(); ++i) {
        if (u < cdf[i]) return static_cast<std::int32_t>(i);
    }
    return static_cast<std::int32_t>(cdf.size() - 1);
}

void DestEnv::startEpisode(EnvSlot& slot, std::int32_t stage, std::uint64_t levelSeed) {
    slot.stage = stage;
    slot.levelSeed = levelSeed;
    const bool vary = !evalMode_ && varyConditions_;
    const double shopFrac = evalMode_ ? 0.0 : shopFraction_;
    const ShopOverrides* overrides = evalMode_ ? &shopOverrides_ : nullptr;
    slot.state = slot.core.loadLevel(stage, levelSeed, vary, shopFrac, overrides);
    slot.moves = 0;
    slot.decisions = 0;
    slot.damageTaken = 0;
    slot.evalFinished = false;
}

State DestSlot::loadLevel(std::int32_t stage, std::uint64_t levelSeed, bool varyConditions,
                          double shopFraction, const ShopOverrides* shopOverrides,
                          const ConditionOverrides* conditionOverrides) {
    LevelConfig cfg = trainingConfig(stage, levelSeed, varyConditions, shopFraction);
    if (conditionOverrides) {
        applyConditionOverrides(cfg, *conditionOverrides);
    }
    if (shopOverrides) {
        applyShopOverrides(cfg, *shopOverrides);
        buyingDisabled = shopOverrides->buyingDisabled;
    } else {
        buyingDisabled = false;
    }
    level = generateLevel(levelSeed, cfg);
    State initial = level.initialState();
    cache.build(level);
    safeCache.resetEpisode();
    obsBuilder.prepare(cache);

    const std::size_t n = cache.tileCount;
    if (safeTiles.size() < n) {
        safeTiles.assign(n, SafeTileState{});
        safeCurStamp = 0;
    }
    if (visitedByte.size() < n) {
        visitedByte.assign(n, 0);
    }
    if (revMinTime.size() < n) {
        revMinTime.assign(n, kUnreachableTime);
        revMinTimeHp.assign(n, 0);
        revMinHp.assign(n, 0);
        revMinHpDist.assign(n, kUnreachableTime);
    }
    if (dijkDist.size() < n) {
        dijkDist.assign(n, kUnreachableTime);
        dijkStamp.assign(n, 0u);
        dijkCurStamp = 0;
    }
    if (slotHeadOfTile.size() < n) {
        slotHeadOfTile.assign(n, -1);
        slotStamp.assign(n, 0u);
        slotCurStamp = 0;
    }
    for (auto& b : safeBuckets) {
        if (b.capacity() < 32) b.reserve(32);
    }
    for (auto& b : dijkBuckets) {
        if (b.capacity() < 64) b.reserve(64);
    }
    return initial;
}

void DestSlot::writeObservation(const State& state, float* nearOut, float* farOut,
                                float* numbersOut) {
    obsBuilder.write(cache, state, nearOut, farOut, numbersOut);
}

void DestSlot::computeReverseSafeEscape(const State& state) {
    const LevelCache& lc = cache;
    const int w = lc.width;
    const int h = lc.height;
    const std::size_t n = lc.tileCount;
    const int maxHealth = lc.maxHealth;
    const int invalidHp = maxHealth + 1;
    const int timeLimit = state.timeLeft;
    const std::int32_t exitIdx = lc.exitIdx;

    if (revMinTime.size() < n) {
        revMinTime.assign(n, kUnreachableTime);
        revMinTimeHp.assign(n, invalidHp);
        revMinHp.assign(n, invalidHp);
        revMinHpDist.assign(n, kUnreachableTime);
    } else {
        std::fill_n(revMinTime.data(), n, kUnreachableTime);
        std::fill_n(revMinTimeHp.data(), n, invalidHp);
        std::fill_n(revMinHp.data(), n, invalidHp);
        std::fill_n(revMinHpDist.data(), n, kUnreachableTime);
    }
    if (exitIdx < 0 || static_cast<std::size_t>(exitIdx) >= n || !lc.isFloor[exitIdx]) return;

    const std::int32_t dirDelta[4] = {-w, w, -1, 1};
    const int dx[4] = {0, 0, -1, 1};
    const int dy[4] = {-1, 1, 0, 0};
    const int opp[4] = {1, 0, 3, 2};
    const std::uint8_t* vis = visitedByte.data();

    // Inverse of Level::step health transition (ignoring potions, charging unvisited monsters):
    // minimum health required before entering `to` to survive with at least `hpAfter`.
    // Limited to requirements <= maxHealth, which remains a valid SUFFICIENT shortcut for
    // safety even when actual health exceeds maxHealth:
    //   1. `hp = hpAfter - encVal` (with encVal <= 0). If mid-health >= hp, damage leaves >= hpAfter >= 1.
    //   2. We reject hp > maxHealth, so 1 <= hp <= maxHealth.
    //   3. For envVal <= 0, entering with h >= hp - envVal yields h + envVal >= hp for all h (even > maxHealth).
    //   4. For envVal > 0, hb = max(1, hp - envVal): if h <= maxHealth, min(maxHealth, h + envVal) >= hp
    //      since hp <= maxHealth; if h > maxHealth, applyHealthChange leaves h unchanged, and h > maxHealth >= hp.
    // Thus h >= requirement still implies surviving with >= hpAfter even above maxHealth.
    auto hpBeforeEnter = [&](std::int32_t to, int hpAfter) -> int {
        if (to == exitIdx) return 1;
        const std::size_t tu = static_cast<std::size_t>(to);
        int hp = hpAfter;
        if (!vis[tu] && lc.encounter[tu] < 0) {
            hp -= lc.encounter[tu];
        }
        if (hp > maxHealth) return invalidHp;
        const int envVal = lc.env[tu];
        if (envVal < 0) {
            hp -= envVal;
        } else if (envVal > 0) {
            hp = std::max(1, hp - envVal);
        }
        return hp > maxHealth ? invalidHp : hp;
    };

    // Pass 1: reverse Dijkstra minimizing travel time (pruning paths requiring > maxHealth).
    revMinTime[static_cast<std::size_t>(exitIdx)] = 0;
    revMinTimeHp[static_cast<std::size_t>(exitIdx)] = 1;
    if (lc.maxEdgeCost < 64) {
        for (auto& b : dijkBuckets) b.clear();
        dijkBuckets[0].push_back(exitIdx);
        std::size_t remaining = 1;
        std::int32_t curDist = 0;
        while (remaining > 0) {
            auto& bucket = dijkBuckets[static_cast<std::size_t>(curDist) & 63u];
            if (bucket.empty()) {
                ++curDist;
                continue;
            }
            const std::int32_t to = bucket.back();
            bucket.pop_back();
            --remaining;
            const std::size_t tu = static_cast<std::size_t>(to);
            if (curDist != revMinTime[tu]) continue;
            const int hb = hpBeforeEnter(to, revMinTimeHp[tu]);
            if (hb > maxHealth) continue;

            const int tx = to % w;
            const int ty = to / w;
            for (int d = 0; d < 4; ++d) {
                const int fx = tx + dx[d];
                const int fy = ty + dy[d];
                if (fx < 0 || fx >= w || fy < 0 || fy >= h) continue;
                const std::int32_t from = to + dirDelta[d];
                const std::size_t fu = static_cast<std::size_t>(from);
                if (!lc.isFloor[fu] || from == exitIdx) continue;
                const std::int32_t c = lc.cost[fu][opp[d]];
                if (c == 0) continue;
                const std::int32_t nd = curDist + c;
                if (nd > timeLimit) continue;
                if (nd < revMinTime[fu] ||
                    (nd == revMinTime[fu] && hb < revMinTimeHp[fu])) {
                    revMinTime[fu] = nd;
                    revMinTimeHp[fu] = hb;
                    dijkBuckets[static_cast<std::size_t>(nd) & 63u].push_back(from);
                    ++remaining;
                }
            }
        }
    } else {
        std::priority_queue<HeapNode, std::vector<HeapNode>, WorseHeapNode> pq;
        pq.push(HeapNode{0, exitIdx});
        while (!pq.empty()) {
            const HeapNode cur = pq.top();
            pq.pop();
            const std::size_t tu = static_cast<std::size_t>(cur.idx);
            if (cur.dist != revMinTime[tu]) continue;
            const int hb = hpBeforeEnter(cur.idx, revMinTimeHp[tu]);
            if (hb > maxHealth) continue;

            const int tx = cur.idx % w;
            const int ty = cur.idx / w;
            for (int d = 0; d < 4; ++d) {
                const int fx = tx + dx[d];
                const int fy = ty + dy[d];
                if (fx < 0 || fx >= w || fy < 0 || fy >= h) continue;
                const std::int32_t from = cur.idx + dirDelta[d];
                const std::size_t fu = static_cast<std::size_t>(from);
                if (!lc.isFloor[fu] || from == exitIdx) continue;
                const std::int32_t c = lc.cost[fu][opp[d]];
                if (c == 0) continue;
                const std::int64_t nd64 = static_cast<std::int64_t>(cur.dist) + c;
                if (nd64 <= timeLimit && nd64 < kUnreachableTime) {
                    const std::int32_t nd = static_cast<std::int32_t>(nd64);
                    if (nd < revMinTime[fu] ||
                        (nd == revMinTime[fu] && hb < revMinTimeHp[fu])) {
                        revMinTime[fu] = nd;
                        revMinTimeHp[fu] = hb;
                        pq.push(HeapNode{nd, from});
                    }
                }
            }
        }
    }

    // Pass 2: reverse Dijkstra minimizing (minStartingHealth, travelTime).
    revMinHp[static_cast<std::size_t>(exitIdx)] = 1;
    revMinHpDist[static_cast<std::size_t>(exitIdx)] = 0;
    using HpKey = std::pair<std::int64_t, std::int32_t>;
    std::priority_queue<HpKey, std::vector<HpKey>, std::greater<HpKey>> hpPq;
    hpPq.push({(std::int64_t{1} << 32), exitIdx});
    while (!hpPq.empty()) {
        const auto [key, to] = hpPq.top();
        hpPq.pop();
        const int hp = static_cast<int>(key >> 32);
        const std::int32_t dist = static_cast<std::int32_t>(key & 0xFFFFFFFFLL);
        const std::size_t tu = static_cast<std::size_t>(to);
        if (hp != revMinHp[tu] || dist != revMinHpDist[tu]) continue;
        const int hb = hpBeforeEnter(to, hp);
        if (hb > maxHealth) continue;

        const int tx = to % w;
        const int ty = to / w;
        for (int d = 0; d < 4; ++d) {
            const int fx = tx + dx[d];
            const int fy = ty + dy[d];
            if (fx < 0 || fx >= w || fy < 0 || fy >= h) continue;
            const std::int32_t from = to + dirDelta[d];
            const std::size_t fu = static_cast<std::size_t>(from);
            if (!lc.isFloor[fu] || from == exitIdx) continue;
            const std::int32_t c = lc.cost[fu][opp[d]];
            if (c == 0) continue;
            const std::int64_t nd64 = static_cast<std::int64_t>(dist) + c;
            if (nd64 > timeLimit || nd64 >= kUnreachableTime) continue;
            const std::int32_t nd = static_cast<std::int32_t>(nd64);
            if (hb < revMinHp[fu] ||
                (hb == revMinHp[fu] && nd < revMinHpDist[fu])) {
                revMinHp[fu] = hb;
                revMinHpDist[fu] = nd;
                hpPq.push({(std::int64_t{hb} << 32) | static_cast<std::uint32_t>(nd), from});
            }
        }
    }
}

void DestSlot::runSafeSearch(const State& state, int maxTime) {
    const LevelCache& lc = cache;
    const std::size_t n = lc.tileCount;
    if (safeTiles.size() < n) {
        safeTiles.assign(n, SafeTileState{});
        safeCurStamp = 0;
    }
    if (safeCurStamp == std::numeric_limits<std::uint32_t>::max()) {
        for (SafeTileState& ts : safeTiles) ts.stamp = 0u;
        safeCurStamp = 0;
    }
    ++safeCurStamp;

    safeLabels.clear();
    safeHeap.clear();
    visitedTiles.clear();

    if (state.status != Status::Exploring || state.health <= 0) return;

    const int w = lc.width;
    const std::int32_t startIdx =
        static_cast<std::int32_t>(state.position.y * w + state.position.x);
    if (startIdx < 0 || static_cast<std::size_t>(startIdx) >= n || !lc.isFloor[startIdx]) return;

    const std::int32_t exitIdx = lc.exitIdx;
    const int maxHealth = lc.maxHealth;
    const std::int32_t dirDelta[4] = {-w, w, -1, 1};
    const std::uint8_t* vis = visitedByte.data();
    const std::uint32_t st = safeCurStamp;

    auto worse = [](const SafeQueueEntry& a, const SafeQueueEntry& b) {
        if (a.time != b.time) return a.time > b.time;
        if (a.health != b.health) return a.health < b.health;
        return a.id > b.id;
    };

    const std::int32_t startDistExit = lc.distToExit[static_cast<std::size_t>(startIdx)];
    if (startDistExit >= kUnreachableTime || startDistExit > maxTime) return;

    safeLabels.push_back(SafeLabel{0, state.health, startIdx, -1, 0});

    auto processLabel = [&](const SafeQueueEntry& entry) {
        const SafeLabel cur = safeLabels[static_cast<std::size_t>(entry.id)];
        SafeTileState& ts = safeTiles[static_cast<std::size_t>(cur.tile)];
        const bool seen = (ts.stamp == st);
        const int prevBest = seen ? ts.bestHealth : 0;
        if (cur.health <= prevBest) return false;

        if (!seen) {
            ts.stamp = st;
            ts.arrivalTime = cur.time;
            ts.arrivalLabel = entry.id;
            visitedTiles.push_back(cur.tile);
        }
        ts.bestHealth = cur.health;

        return cur.tile != exitIdx;
    };

    if (lc.maxEdgeCost < 64) {
        for (auto& b : safeBuckets) b.clear();
        safeBuckets[0].push_back(SafeQueueEntry{0, state.health, 0});
        std::size_t remaining = 1;
        std::int32_t curTime = 0;

        while (remaining > 0) {
            auto& bucket = safeBuckets[static_cast<std::size_t>(curTime) & 63u];
            if (bucket.empty()) {
                ++curTime;
                continue;
            }
            // All edge costs >= 1, so no pushes land in curTime's bucket while draining it.
            // Sort once ascending by health (tie: id desc) so pop_back matches SafeRoute.cpp.
            if (bucket.size() > 1) {
                std::sort(bucket.begin(), bucket.end(),
                          [](const SafeQueueEntry& a, const SafeQueueEntry& b) {
                              if (a.health != b.health) return a.health < b.health;
                              return a.id > b.id;
                          });
            }

            while (!bucket.empty()) {
                const SafeQueueEntry entry = bucket.back();
                bucket.pop_back();
                --remaining;

                if (!processLabel(entry)) continue;

                const SafeLabel cur = safeLabels[static_cast<std::size_t>(entry.id)];
                const std::size_t tileIdx = static_cast<std::size_t>(cur.tile);
                const auto& edgeCosts = lc.cost[tileIdx];
                for (int d = 0; d < 4; ++d) {
                    const std::int32_t cost = edgeCosts[d];
                    if (cost == 0) continue;

                    const std::int64_t nextTime64 = static_cast<std::int64_t>(cur.time) + cost;
                    if (nextTime64 > maxTime) continue;

                    const std::int32_t nextIdx = cur.tile + dirDelta[d];
                    const std::size_t nextIdxU = static_cast<std::size_t>(nextIdx);
                    const std::int32_t nextDistExit = lc.distToExit[nextIdxU];
                    if (nextDistExit >= kUnreachableTime ||
                        nextTime64 + nextDistExit > maxTime) {
                        continue;
                    }

                    int nextHealth = cur.health;
                    if (nextIdx != exitIdx) {
                        nextHealth = applyHealthChange(nextHealth, lc.env[nextIdxU], maxHealth);
                        if (nextHealth <= 0) continue;
                        if (!vis[nextIdxU] && lc.encounter[nextIdxU] < 0) {
                            nextHealth =
                                applyHealthChange(nextHealth, lc.encounter[nextIdxU], maxHealth);
                            if (nextHealth <= 0) continue;
                        }
                    }

                    const SafeTileState& nts = safeTiles[nextIdxU];
                    if (nts.stamp == st && nextHealth <= nts.bestHealth) continue;

                    const std::int32_t nextTime = static_cast<std::int32_t>(nextTime64);
                    const std::int32_t nextId = static_cast<std::int32_t>(safeLabels.size());
                    safeLabels.push_back(SafeLabel{nextTime, nextHealth, nextIdx, entry.id,
                                                   static_cast<std::uint8_t>(d)});
                    safeBuckets[static_cast<std::size_t>(nextTime) & 63u].push_back(
                        SafeQueueEntry{nextTime, nextHealth, nextId});
                    ++remaining;
                }
            }
            ++curTime;
        }
        return;
    }

    safeHeap.push_back(SafeQueueEntry{0, state.health, 0});

    while (!safeHeap.empty()) {
        std::pop_heap(safeHeap.begin(), safeHeap.end(), worse);
        const SafeQueueEntry entry = safeHeap.back();
        safeHeap.pop_back();

        if (!processLabel(entry)) continue;

        const SafeLabel cur = safeLabels[static_cast<std::size_t>(entry.id)];
        const std::size_t tileIdx = static_cast<std::size_t>(cur.tile);
        const auto& edgeCosts = lc.cost[tileIdx];
        for (int d = 0; d < 4; ++d) {
            const std::int32_t cost = edgeCosts[d];
            if (cost == 0) continue;

            const std::int64_t nextTime64 = static_cast<std::int64_t>(cur.time) + cost;
            if (nextTime64 > maxTime) continue;

            const std::int32_t nextIdx = cur.tile + dirDelta[d];
            const std::size_t nextIdxU = static_cast<std::size_t>(nextIdx);
            const std::int32_t nextDistExit = lc.distToExit[nextIdxU];
            if (nextDistExit >= kUnreachableTime ||
                nextTime64 + nextDistExit > maxTime) {
                continue;
            }

            int nextHealth = cur.health;
            if (nextIdx != exitIdx) {
                nextHealth = applyHealthChange(nextHealth, lc.env[nextIdxU], maxHealth);
                if (nextHealth <= 0) continue;
                if (!vis[nextIdxU] && lc.encounter[nextIdxU] < 0) {
                    nextHealth =
                        applyHealthChange(nextHealth, lc.encounter[nextIdxU], maxHealth);
                    if (nextHealth <= 0) continue;
                }
            }

            const SafeTileState& nts = safeTiles[nextIdxU];
            if (nts.stamp == st && nextHealth <= nts.bestHealth) continue;

            const std::int32_t nextId = static_cast<std::int32_t>(safeLabels.size());
            safeLabels.push_back(SafeLabel{static_cast<std::int32_t>(nextTime64), nextHealth,
                                           nextIdx, entry.id, static_cast<std::uint8_t>(d)});
            safeHeap.push_back(
                SafeQueueEntry{static_cast<std::int32_t>(nextTime64), nextHealth, nextId});
            std::push_heap(safeHeap.begin(), safeHeap.end(), worse);
        }
    }
}

void DestSlot::reconstructSafeRoute(std::int32_t labelId, std::vector<Direction>& out) const {
    out.clear();
    for (std::int32_t id = labelId;
         id >= 0 && safeLabels[static_cast<std::size_t>(id)].parent >= 0;
         id = safeLabels[static_cast<std::size_t>(id)].parent) {
        out.push_back(static_cast<Direction>(safeLabels[static_cast<std::size_t>(id)].move));
    }
    std::reverse(out.begin(), out.end());
}

bool DestSlot::replayRoute(const State& start, const std::vector<Direction>& route,
                           State& out) const {
    out = start;
    for (const Direction d : route) {
        if (!level.step(out, d)) return false;
        if (out.status != Status::Exploring) break;
    }
    return true;
}

int DestSlot::applySlot(const std::vector<Direction>& route, std::int8_t item, State& state,
                        std::int32_t* damageTaken) const {
    int moves = 0;
    for (const Direction d : route) {
        const int prevHealth = state.health;
        if (!level.step(state, d)) break;
        ++moves;
        if (damageTaken && state.health < prevHealth) {
            *damageTaken += (prevHealth - state.health);
        }
        if (state.status != Status::Exploring) break;
    }
    if (item >= 0 && state.status == Status::Exploring) {
        level.buy(state, static_cast<ShopItem>(item));
    }
    return moves;
}

int DestSlot::applyPackedSlot(const std::uint8_t* routeBytes, std::size_t routeLen,
                              std::int8_t item, State& state, std::int32_t* damageTaken) const {
    int moves = 0;
    for (std::size_t i = 0; i < routeLen; ++i) {
        const int prevHealth = state.health;
        if (!level.step(state, static_cast<Direction>(routeBytes[i]))) break;
        ++moves;
        if (damageTaken && state.health < prevHealth) {
            *damageTaken += (prevHealth - state.health);
        }
        if (state.status != Status::Exploring) break;
    }
    if (item >= 0 && state.status == Status::Exploring) {
        level.buy(state, static_cast<ShopItem>(item));
    }
    return moves;
}

DestEpisodeStats DestSlot::computeEpisodeStats(const State& finalState) const {
    DestEpisodeStats stats;
    stats.finalHealth = finalState.health;

    const auto& shops = level.shops();
    for (std::size_t s = 0; s < shops.size(); ++s) {
        for (int itemIdx = 0; itemIdx < kShopItems; ++itemIdx) {
            const int bought =
                finalState.purchases[s * kShopItems + static_cast<std::size_t>(itemIdx)];
            if (bought <= 0) continue;
            if (itemIdx == static_cast<int>(ShopItem::Time)) {
                stats.timeUnitsBought += bought;
            } else {
                stats.healthUnitsBought += bought;
            }
            const ShopOffer& offer = shops[s].offers[static_cast<std::size_t>(itemIdx)];
            const std::int64_t spent =
                static_cast<std::int64_t>(bought) * offer.price +
                static_cast<std::int64_t>(offer.priceStep) * bought * (bought - 1) / 2;
            stats.goldSpent += static_cast<std::int32_t>(spent);
        }
    }

    const std::size_t visitedSize = finalState.visited.size();
    for (const std::int32_t idx : cache.floorTiles) {
        const std::size_t u = static_cast<std::size_t>(idx);
        if (u < visitedSize && finalState.visited[u] && cache.gold[u] > 0 &&
            (cache.encounter[u] < 0 || cache.env[u] < 0)) {
            stats.guardedGold += cache.gold[u];
        }
    }
    return stats;
}

bool DestSlot::fastHasSafeEscape(const State& after) {
    const LevelCache& lc = cache;
    const int w = lc.width;
    const std::int32_t cur = static_cast<std::int32_t>(after.position.y * w + after.position.x);
    if (cur < 0 || static_cast<std::size_t>(cur) >= lc.tileCount || lc.exitIdx < 0) return false;
    const std::size_t cu = static_cast<std::size_t>(cur);

    // Exact sufficient checks from precomputed reverse safe-escape passes (under state.visited,
    // which is a subset of after.visited, so any route safe then is guaranteed safe now).
    if (revMinTime[cu] <= after.timeLeft && after.health >= revMinTimeHp[cu]) {
        return true;
    }
    if (revMinHpDist[cu] <= after.timeLeft && after.health >= revMinHp[cu]) {
        return true;
    }

    return hasSafeEscape(level, lc, after, safeCache);
}

void DestSlot::buildCandidates(const State& state, std::uint8_t* maskOut, float* candOut,
                               float* pairOut, std::int32_t* cellOut) {
    const LevelCache& lc = cache;
    const int w = lc.width;
    const int h = lc.height;
    const int px = state.position.x;
    const int py = state.position.y;
    const int timeLeft = state.timeLeft;
    const int maxHealth = lc.maxHealth;

    // Unpack visited bitset once per decision for fast inner loops.
    if (visitedByte.size() < lc.tileCount) {
        visitedByte.assign(lc.tileCount, 0);
    }
    const std::size_t visitedSize = state.visited.size();
    for (const std::int32_t ft : lc.floorTiles) {
        const std::size_t u = static_cast<std::size_t>(ft);
        visitedByte[u] = (u < visitedSize && state.visited[u]) ? 1u : 0u;
    }
    const std::uint8_t* visByte = visitedByte.data();

    validMask.fill(0);
    slotTile.fill(-1);
    slotItem.fill(-1);
    for (auto& s : summaries) s = DestSlotSummary{};
    for (auto& r : routes) r.clear();

    // 1. Safe search from current state up to state.timeLeft + reverse safe-escape tables.
    runSafeSearch(state, timeLeft);
    computeReverseSafeEscape(state);
    const std::uint32_t safeSt = safeCurStamp;

    // 2. Slot 0: exit (verified safe route, else plain fastest route, else one legal move).
    bool exitReady = false;
    if (lc.exitIdx >= 0 && static_cast<std::size_t>(lc.exitIdx) < lc.tileCount &&
        safeTiles[static_cast<std::size_t>(lc.exitIdx)].stamp == safeSt) {
        const std::int32_t exitLabel =
            safeTiles[static_cast<std::size_t>(lc.exitIdx)].arrivalLabel;
        reconstructSafeRoute(exitLabel, routes[0]);
        if (!routes[0].empty() && replayRoute(state, routes[0], scratchState) &&
            scratchState.status == Status::Escaped) {
            exitReady = true;
            slotTile[0] = lc.exitIdx;
        }
    }
    if (!exitReady) {
        if (const auto toExit = fastestSafeRouteFrom(level, state)) {
            if (!toExit->empty() && replayRoute(state, *toExit, scratchState) &&
                scratchState.status == Status::Escaped) {
                routes[0] = *toExit;
                slotTile[0] = lc.exitIdx;
                exitReady = true;
            }
        }
    }
    if (!exitReady) {
        const std::size_t curIdx = static_cast<std::size_t>(py * w + px);
        const auto& costs = lc.cost[curIdx];
        for (int d = 0; d < 4; ++d) {
            if (costs[d] > 0) {
                routes[0].clear();
                routes[0].push_back(static_cast<Direction>(d));
                replayRoute(state, routes[0], scratchState);
                slotTile[0] =
                    static_cast<std::int32_t>(scratchState.position.y * w +
                                              scratchState.position.x);
                exitReady = true;
                break;
            }
        }
    }
    if (exitReady) {
        const std::int32_t afterIdx =
            static_cast<std::int32_t>(scratchState.position.y * w +
                                      scratchState.position.x);
        const std::int32_t afterDist =
            (afterIdx >= 0 && static_cast<std::size_t>(afterIdx) < lc.tileCount)
                ? lc.distToExit[static_cast<std::size_t>(afterIdx)]
                : kUnreachableTime;
        validMask[0] = 1;
        summaries[0] = DestSlotSummary{
            true,
            slotTile[0],
            -1,
            scratchState.gold,
            scratchState.health,
            scratchState.timeLeft,
            scratchState.gold,
            scratchState.health,
            scratchState.timeLeft,
            afterDist,
            0,
            0,
        };
    }

    // 3. Collect candidates from the tiles reached safely within timeLeft.
    goldCands.clear();
    restCands.clear();
    const bool injured = state.health < maxHealth;

    for (const std::int32_t idx : visitedTiles) {
        if (idx == lc.exitIdx) continue;
        const std::size_t u = static_cast<std::size_t>(idx);
        if (visByte[u]) continue;
        const int g = lc.gold[u];
        const int enc = lc.encounter[u];
        const bool isGold = g > 0;
        const bool isPotionOnly = (!isGold && enc > 0 && injured);
        if (!isGold && !isPotionOnly) continue;

        const int t = safeTiles[u].arrivalTime;
        if (t <= 0 || t > timeLeft) continue;
        const std::int32_t dExit = lc.distToExit[u];
        if (dExit >= kUnreachableTime || static_cast<std::int64_t>(t) + dExit > timeLeft) {
            continue;
        }

        if (isGold) {
            goldCands.push_back(
                CandidateItem{idx, g, t, static_cast<double>(g) / static_cast<double>(t)});
        } else {
            restCands.push_back(CandidateItem{idx, 0, t, 0.0});
        }
    }

    // Sort gold candidates in exact greedy order (matches bestGold in GreedyPlayer.cpp).
    std::sort(goldCands.begin(), goldCands.end(),
              [](const CandidateItem& a, const CandidateItem& b) {
                  if (a.ratio != b.ratio) return a.ratio > b.ratio;
                  if (a.gold != b.gold) return a.gold > b.gold;
                  return a.idx < b.idx;
              });

    auto verifyAndFill = [&](const CandidateItem& item, int slotIdx) -> bool {
        const std::int32_t labelId = safeTiles[static_cast<std::size_t>(item.idx)].arrivalLabel;
        if (labelId < 0) return false;
        reconstructSafeRoute(labelId, scratchRoute);
        if (scratchRoute.empty()) return false;
        if (!replayRoute(state, scratchRoute, scratchState)) return false;
        if (scratchState.status != Status::Exploring) return false;
        if (!fastHasSafeEscape(scratchState)) return false;

        routes[static_cast<std::size_t>(slotIdx)].swap(scratchRoute);
        slotTile[static_cast<std::size_t>(slotIdx)] = item.idx;
        slotItem[static_cast<std::size_t>(slotIdx)] = -1;
        validMask[static_cast<std::size_t>(slotIdx)] = 1;
        summaries[static_cast<std::size_t>(slotIdx)] = DestSlotSummary{
            true,
            item.idx,
            -1,
            scratchState.gold,
            scratchState.health,
            scratchState.timeLeft,
            scratchState.gold,
            scratchState.health,
            scratchState.timeLeft,
            lc.distToExit[static_cast<std::size_t>(item.idx)],
            0,
            0,
        };
        return true;
    };

    // Pass 1: up to 16 valid gold tiles in greedy order.
    int nextSlot = 1;
    std::size_t goldIdx = 0;
    while (goldIdx < goldCands.size() && nextSlot <= kDestMaxGoldFirst) {
        if (verifyAndFill(goldCands[goldIdx], nextSlot)) {
            ++nextSlot;
        }
        ++goldIdx;
    }

    // Any remaining *untested* gold candidates join restCands (already-rejected ones are skipped).
    for (; goldIdx < goldCands.size(); ++goldIdx) {
        restCands.push_back(goldCands[goldIdx]);
    }

    // Shop candidates: fill from slot 32 downward (at most kDestMaxShops, never slot 0 or 1).
    int shopFloor = kDestSlots;
    if (!buyingDisabled && !lc.shops.empty()) {
        shopCands.clear();
        const std::int32_t playerTile = static_cast<std::int32_t>(py * w + px);
        for (std::size_t si = 0; si < lc.shops.size(); ++si) {
            const Shop& shop = lc.shops[si];
            const std::int32_t tile =
                static_cast<std::int32_t>(shop.position.y * w + shop.position.x);
            int arrTime = -1;
            std::int32_t labelId = -1;
            if (tile == playerTile) {
                arrTime = 0;
                labelId = -1;
            } else if (tile >= 0 && static_cast<std::size_t>(tile) < lc.tileCount &&
                       safeTiles[static_cast<std::size_t>(tile)].stamp == safeSt) {
                arrTime = safeTiles[static_cast<std::size_t>(tile)].arrivalTime;
                labelId = safeTiles[static_cast<std::size_t>(tile)].arrivalLabel;
            } else {
                continue;
            }

            for (int itemIdx = 0; itemIdx < kShopItems; ++itemIdx) {
                const ShopOffer& offer = shop.offers[static_cast<std::size_t>(itemIdx)];
                const int bought =
                    state.purchases[si * kShopItems + static_cast<std::size_t>(itemIdx)];
                if (bought >= offer.stock) continue;
                shopCands.push_back(ShopCandidateItem{
                    tile, labelId, arrTime, static_cast<int>(si),
                    static_cast<std::int8_t>(itemIdx)});
            }
        }

        std::sort(shopCands.begin(), shopCands.end(),
                  [](const ShopCandidateItem& a, const ShopCandidateItem& b) {
                      if (a.time != b.time) return a.time < b.time;
                      if (a.shopIdx != b.shopIdx) return a.shopIdx < b.shopIdx;
                      return a.item < b.item;
                  });

        const int minShopSlot = std::max(2, kDestSlots - kDestMaxShops);
        int shopSlot = kDestSlots - 1;
        for (const ShopCandidateItem& sc : shopCands) {
            if (shopSlot < minShopSlot || shopSlot < nextSlot) break;
            if (sc.tile == playerTile) {
                scratchRoute.clear();
            } else {
                if (sc.labelId < 0) continue;
                reconstructSafeRoute(sc.labelId, scratchRoute);
                if (scratchRoute.empty()) continue;
            }
            if (!replayRoute(state, scratchRoute, scratchState)) continue;
            if (scratchState.status != Status::Exploring) continue;
            const ShopItem sItem = static_cast<ShopItem>(sc.item);
            if (!level.canBuy(scratchState, sItem)) continue;

            const int price = level.nextPrice(scratchState, sc.shopIdx, sItem);
            scratchBuyState = scratchState;
            if (!level.buy(scratchBuyState, sItem)) continue;
            if (!fastHasSafeEscape(scratchBuyState)) continue;

            const ShopOffer& offer =
                lc.shops[static_cast<std::size_t>(sc.shopIdx)].offers[static_cast<std::size_t>(sc.item)];
            const int boughtAfter =
                scratchBuyState.purchases[static_cast<std::size_t>(sc.shopIdx) * kShopItems +
                                          static_cast<std::size_t>(sc.item)];
            const std::size_t su = static_cast<std::size_t>(shopSlot);
            routes[su].swap(scratchRoute);
            slotTile[su] = sc.tile;
            slotItem[su] = sc.item;
            validMask[su] = 1;
            summaries[su] = DestSlotSummary{
                true,
                sc.tile,
                sc.item,
                scratchState.gold,
                scratchState.health,
                scratchState.timeLeft,
                scratchBuyState.gold,
                scratchBuyState.health,
                scratchBuyState.timeLeft,
                lc.distToExit[static_cast<std::size_t>(sc.tile)],
                price,
                offer.stock - boughtAfter,
            };
            shopFloor = shopSlot;
            --shopSlot;
        }
    }

    // Pass 2: fill upward stopping before shop slots, by arrival time ascending, ties by tile index.
    if (nextSlot < shopFloor && !restCands.empty()) {
        std::sort(restCands.begin(), restCands.end(),
                  [](const CandidateItem& a, const CandidateItem& b) {
                      if (a.time != b.time) return a.time < b.time;
                      return a.idx < b.idx;
                  });
        for (const CandidateItem& item : restCands) {
            if (nextSlot >= shopFloor) break;
            if (verifyAndFill(item, nextSlot)) {
                ++nextSlot;
            }
        }
    }

    if (maskOut) std::memcpy(maskOut, validMask.data(), kDestSlots);
    if (!candOut && !pairOut && !cellOut) {
        (void)h;
        return;
    }

    // 4. Write cell, cand (zeroed for invalid), and pair (1.0 invalid/unreach, 0 diag).
    if (candOut) std::memset(candOut, 0, kDestCandElements * sizeof(float));
    if (pairOut) std::fill_n(pairOut, kDestPairElements, 1.0f);
    if (cellOut) std::fill_n(cellOut, kDestCellElements, -1);

    // Map each valid slot tile to a linked list of all slot indices sharing that tile.
    if (slotHeadOfTile.size() < lc.tileCount) {
        slotHeadOfTile.assign(lc.tileCount, -1);
    }
    bumpStamp(slotStamp, slotCurStamp, lc.tileCount);
    const std::uint32_t slSt = slotCurStamp;
    slotNext.fill(-1);
    int numValidSlots = 0;
    for (int i = 0; i < kDestSlots; ++i) {
        if (!validMask[static_cast<std::size_t>(i)]) continue;
        ++numValidSlots;
        if (pairOut) {
            pairOut[static_cast<std::size_t>(i) * kDestSlots + static_cast<std::size_t>(i)] = 0.0f;
        }
        const std::int32_t tile = slotTile[static_cast<std::size_t>(i)];
        if (tile >= 0 && static_cast<std::size_t>(tile) < lc.tileCount) {
            const std::size_t tu = static_cast<std::size_t>(tile);
            if (slotStamp[tu] != slSt) {
                slotStamp[tu] = slSt;
                slotHeadOfTile[tu] = i;
                slotNext[static_cast<std::size_t>(i)] = -1;
            } else {
                slotNext[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(slotHeadOfTile[tu]);
                slotHeadOfTile[tu] = i;
            }
        }
    }

    // Fill slot features and coordinates (nearby_gold filled in the Dijkstra pass below).
    const float invMaxHealth = 1.0f / static_cast<float>(maxHealth);
    const float invTimeLeft = timeLeft > 0 ? 1.0f / static_cast<float>(timeLeft) : 0.0f;
    for (int i = 0; i < kDestSlots; ++i) {
        const DestSlotSummary& sm = summaries[static_cast<std::size_t>(i)];
        if (!sm.valid) continue;

        const std::int32_t tile = sm.tile;
        const int tx = tile % w;
        const int ty = tile / w;
        if (candOut) {
            const bool isExit = (i == 0);
            const bool isShop = (sm.item >= 0);
            const std::size_t tileU = static_cast<std::size_t>(tile);
            const int tileGold = (!isExit && !isShop && tile >= 0) ? lc.gold[tileU] : 0;
            const int tileEnc = (!isExit && !isShop && tile >= 0) ? lc.encounter[tileU] : 0;
            const int tileHeal = tileEnc > 0 ? tileEnc : 0;
            const bool isGreedy = (i == 1 && tileGold > 0);
            // For shop slots, route-only features describe the walk before buying.
            const int goldGained = sm.walkGold - state.gold;
            const int healthChange = sm.walkHealth - state.health;
            const int travelTime = timeLeft - sm.walkTimeLeft;
            const bool exitReach = sm.afterDistToExit < kUnreachableTime;
            const double goldRate =
                (tileGold > 0 && travelTime > 0)
                    ? static_cast<double>(tileGold) / static_cast<double>(travelTime)
                    : 0.0;

            float* f = candOut + static_cast<std::size_t>(i) * kDestFeatures;
            f[0] = 1.0f;
            f[1] = isExit ? 1.0f : 0.0f;
            f[2] = isGreedy ? 1.0f : 0.0f;
            f[3] = squashGold(tileGold);
            f[4] = static_cast<float>(tileHeal) * invMaxHealth;
            f[5] = squashGold(goldGained);
            f[6] = static_cast<float>(healthChange) * invMaxHealth;
            f[7] = static_cast<float>(sm.afterHealth) * invMaxHealth;
            f[8] = squashTime(travelTime);
            f[9] = static_cast<float>(travelTime) * invTimeLeft;
            f[10] = squashTime(sm.afterTimeLeft);
            f[11] = exitReach ? squashTime(sm.afterDistToExit) : 1.0f;
            f[12] = exitReach ? signedSquash(sm.afterTimeLeft - sm.afterDistToExit) : -1.0f;
            f[13] = squashRatio(goldRate);
            f[14] = clampOffset(tx - px);
            f[15] = clampOffset(ty - py);
            f[16] = 0.0f;  // nearby_gold_10
            f[17] = 0.0f;  // nearby_gold_25
            if (isShop) {
                const int timeBought = sm.afterTimeLeft - sm.walkTimeLeft;
                const int healthBought = sm.afterHealth - sm.walkHealth;
                f[18] = 1.0f;
                f[19] = squashGold(sm.price);
                f[20] = sm.walkGold > 0
                            ? static_cast<float>(sm.price) / static_cast<float>(sm.walkGold)
                            : 0.0f;
                f[21] = squashTime(timeBought);
                f[22] = static_cast<float>(healthBought) * invMaxHealth;
                f[23] = static_cast<float>(sm.unitsLeftAfter) * (1.0f / 8.0f);
            } else {
                f[18] = 0.0f;
                f[19] = 0.0f;
                f[20] = 0.0f;
                f[21] = 0.0f;
                f[22] = 0.0f;
                f[23] = 0.0f;
            }
        }

        if (cellOut) {
            // Coordinates matching ObservationBuilder::write exactly.
            const int nx = tx - px + kNearRadius;
            const int ny = ty - py + kNearRadius;
            cellOut[static_cast<std::size_t>(i) * 2] =
                (static_cast<unsigned>(nx) < static_cast<unsigned>(kNearSize) &&
                 static_cast<unsigned>(ny) < static_cast<unsigned>(kNearSize))
                    ? (ny * kNearSize + nx)
                    : -1;

            const int ox = tx - px + kFarHalfSpan;
            const int oy = ty - py + kFarHalfSpan;
            if (static_cast<unsigned>(ox) < static_cast<unsigned>(kFarSize * kFarCellSize) &&
                static_cast<unsigned>(oy) < static_cast<unsigned>(kFarSize * kFarCellSize)) {
                const int cx = ox / kFarCellSize;
                const int cy = oy / kFarCellSize;
                cellOut[static_cast<std::size_t>(i) * 2 + 1] = cy * kFarSize + cx;
            } else {
                cellOut[static_cast<std::size_t>(i) * 2 + 1] = -1;
            }
        }
    }

    if (!candOut && !pairOut) {
        (void)h;
        return;
    }

    // 5. One Dijkstra per valid non-exit candidate: computes pair row and nearby_gold_{10,25}.
    const std::int32_t dirDelta[4] = {-w, w, -1, 1};
    const std::int32_t exitIdx = lc.exitIdx;
    const std::size_t n = lc.tileCount;
    if (dijkDist.size() < n) {
        dijkDist.assign(n, kUnreachableTime);
    }
    const bool slot0IsExit =
        (validMask[0] != 0 && lc.exitIdx >= 0 && slotTile[0] == lc.exitIdx);
    const int targetSlots = slot0IsExit ? (numValidSlots - 1) : numValidSlots;

    for (int i = 1; i < kDestSlots; ++i) {
        if (!validMask[static_cast<std::size_t>(i)]) continue;
        const std::int32_t startIdx = slotTile[static_cast<std::size_t>(i)];
        if (startIdx < 0 || static_cast<std::size_t>(startIdx) >= n || !lc.isFloor[startIdx]) {
            continue;
        }

        bumpStamp(dijkStamp, dijkCurStamp, n);
        const std::uint32_t dSt = dijkCurStamp;
        dijkStamp[static_cast<std::size_t>(startIdx)] = dSt;
        dijkDist[static_cast<std::size_t>(startIdx)] = 0;

        int unsettledSlots = targetSlots;
        int near10 = 0;
        int near25 = 0;
        float* pairRow = pairOut ? (pairOut + static_cast<std::size_t>(i) * kDestSlots) : nullptr;
        if (pairRow && slot0IsExit) {
            pairRow[0] = squashTime(lc.distToExit[static_cast<std::size_t>(startIdx)]);
        }

        auto processSettled = [&](std::int32_t u, std::int32_t curDist) {
            const std::size_t uu = static_cast<std::size_t>(u);
            if (slotStamp[uu] == slSt) {
                for (int j = slotHeadOfTile[uu]; j >= 0;
                     j = slotNext[static_cast<std::size_t>(j)]) {
                    if (pairRow && j != i && !(slot0IsExit && j == 0)) {
                        pairRow[static_cast<std::size_t>(j)] = squashTime(curDist);
                    }
                    if (!(slot0IsExit && j == 0)) {
                        --unsettledSlots;
                    }
                }
            }
            if (candOut && u != startIdx && curDist <= 25 && !visByte[uu]) {
                const int g = lc.gold[uu];
                if (g > 0) {
                    near25 += g;
                    if (curDist <= 10) near10 += g;
                }
            }
        };

        if (lc.maxEdgeCost < 64) {
            for (auto& b : dijkBuckets) b.clear();
            dijkBuckets[0].push_back(startIdx);
            std::size_t remaining = 1;
            std::int32_t curDist = 0;

            while (remaining > 0) {
                if (curDist > 25 && (!pairRow || unsettledSlots == 0)) break;
                auto& bucket = dijkBuckets[static_cast<std::size_t>(curDist) & 63u];
                if (bucket.empty()) {
                    ++curDist;
                    continue;
                }
                const std::int32_t u = bucket.back();
                bucket.pop_back();
                --remaining;

                const std::size_t uu = static_cast<std::size_t>(u);
                if (curDist != dijkDist[uu]) continue;
                processSettled(u, curDist);
                if (u == exitIdx) continue;  // Exit ends the run; never traverse through it.

                const auto& edgeCosts = lc.cost[uu];
                for (int d = 0; d < 4; ++d) {
                    const std::int32_t c = edgeCosts[d];
                    if (c == 0) continue;
                    const std::int32_t v = u + dirDelta[d];
                    const std::size_t vu = static_cast<std::size_t>(v);
                    const std::int32_t nd = curDist + c;
                    if (dijkStamp[vu] != dSt || nd < dijkDist[vu]) {
                        dijkStamp[vu] = dSt;
                        dijkDist[vu] = nd;
                        dijkBuckets[static_cast<std::size_t>(nd) & 63u].push_back(v);
                        ++remaining;
                    }
                }
            }
        } else {
            std::priority_queue<HeapNode, std::vector<HeapNode>, WorseHeapNode> pq;
            pq.push(HeapNode{0, startIdx});
            while (!pq.empty()) {
                const HeapNode cur = pq.top();
                pq.pop();
                if (cur.dist > 25 && (!pairRow || unsettledSlots == 0)) break;
                const std::size_t uu = static_cast<std::size_t>(cur.idx);
                if (cur.dist != dijkDist[uu]) continue;
                processSettled(cur.idx, cur.dist);
                if (cur.idx == exitIdx) continue;

                const auto& edgeCosts = lc.cost[uu];
                for (int d = 0; d < 4; ++d) {
                    const std::int32_t c = edgeCosts[d];
                    if (c == 0) continue;
                    const std::int32_t v = cur.idx + dirDelta[d];
                    const std::size_t vu = static_cast<std::size_t>(v);
                    const std::int64_t nd64 = static_cast<std::int64_t>(cur.dist) + c;
                    if (nd64 < kUnreachableTime &&
                        (dijkStamp[vu] != dSt ||
                         static_cast<std::int32_t>(nd64) < dijkDist[vu])) {
                        const std::int32_t nd = static_cast<std::int32_t>(nd64);
                        dijkStamp[vu] = dSt;
                        dijkDist[vu] = nd;
                        pq.push(HeapNode{nd, v});
                    }
                }
            }
        }

        if (candOut) {
            float* f = candOut + static_cast<std::size_t>(i) * kDestFeatures;
            f[16] = squashGold(near10);
            f[17] = squashGold(near25);
        }
    }

    (void)h;
}

void DestSlot::writeEvalFinished(const State& state, float* nearOut, float* farOut,
                                 float* numbersOut, std::uint8_t* maskOut, float* candOut,
                                 float* pairOut, std::int32_t* cellOut) {
    obsBuilder.write(cache, state, nearOut, farOut, numbersOut);
    std::memset(maskOut, 0, kDestSlots);
    maskOut[0] = 1;
    std::memset(candOut, 0, kDestCandElements * sizeof(float));
    std::fill_n(pairOut, kDestPairElements, 1.0f);
    pairOut[0] = 0.0f;
    std::fill_n(cellOut, kDestCellElements, -1);
}

void DestEnv::writeInfo(const EpisodeInfo& info, int envIdx, const DestStepBuffers& out) const {
    if (out.infoScore) out.infoScore[envIdx] = info.score;
    if (out.infoGold) out.infoGold[envIdx] = info.gold;
    if (out.infoStatus) out.infoStatus[envIdx] = info.status;
    if (out.infoMoves) out.infoMoves[envIdx] = info.moves;
    if (out.infoDecisions) out.infoDecisions[envIdx] = info.decisions;
    if (out.infoSeed) out.infoSeed[envIdx] = info.seed;
    if (out.infoStage) out.infoStage[envIdx] = info.stage;
    if (out.infoTotalGold) out.infoTotalGold[envIdx] = info.totalGold;
    if (out.infoTimeUnitsBought) out.infoTimeUnitsBought[envIdx] = info.timeUnitsBought;
    if (out.infoHealthUnitsBought) out.infoHealthUnitsBought[envIdx] = info.healthUnitsBought;
    if (out.infoGoldSpent) out.infoGoldSpent[envIdx] = info.goldSpent;
    if (out.infoDamageTaken) out.infoDamageTaken[envIdx] = info.damageTaken;
    if (out.infoFinalHealth) out.infoFinalHealth[envIdx] = info.finalHealth;
    if (out.infoGuardedGold) out.infoGuardedGold[envIdx] = info.guardedGold;
}

void DestEnv::workerLoop() {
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

void DestEnv::parallelFor(const std::function<void(int)>& fn) const {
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

void DestEnv::reset(float* nearOut, float* farOut, float* numbersOut, std::uint8_t* maskOut,
                    float* candOut, float* pairOut, std::int32_t* cellOut) {
    if (!nearOut || !farOut || !numbersOut || !maskOut || !candOut || !pairOut || !cellOut) {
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
        const std::size_t ui = static_cast<std::size_t>(i);
        slot.core.writeObservation(slot.state,
                                   nearOut + ui * kNearElements,
                                   farOut + ui * kFarElements,
                                   numbersOut + ui * kNumberFeatures);
        slot.core.buildCandidates(slot.state,
                                  maskOut + ui * kDestSlots,
                                  candOut + ui * kDestCandElements,
                                  pairOut + ui * kDestPairElements,
                                  cellOut + ui * kDestCellElements);
    });
    hasReset_ = true;
}

void DestEnv::step(const std::int32_t* actions, const DestStepBuffers& out) {
    if (!hasReset_) {
        throw std::invalid_argument("Must call reset() before step()");
    }
    if (!actions || !out.nearOut || !out.farOut || !out.numbersOut || !out.maskOut ||
        !out.candOut || !out.pairOut || !out.cellOut || !out.rewards || !out.dones) {
        throw std::invalid_argument("Required step buffers must not be null");
    }

    // Validate all slots upfront so an invalid choice leaves the entire batch untouched.
    for (int i = 0; i < numEnvs_; ++i) {
        const std::int32_t a = actions[i];
        if (a < 0 || a >= kDestSlots) {
            throw std::invalid_argument("Destination slot out of range [0, 32] at env " +
                                        std::to_string(i));
        }
        const EnvSlot& slot = envs_[static_cast<std::size_t>(i)];
        if (evalMode_ && slot.evalFinished) {
            if (a != 0) {
                throw std::invalid_argument(
                    "Invalid slot on finished evaluation env " + std::to_string(i));
            }
            continue;
        }
        if (!slot.core.validMask[static_cast<std::size_t>(a)]) {
            throw std::invalid_argument("Invalid destination slot " + std::to_string(a) +
                                        " at env " + std::to_string(i));
        }
    }

    const std::vector<double> cdf = stageCdf_;
    parallelFor([&](int i) {
        EnvSlot& slot = envs_[static_cast<std::size_t>(i)];
        const std::size_t ui = static_cast<std::size_t>(i);
        float* nearPtr = out.nearOut + ui * kNearElements;
        float* farPtr = out.farOut + ui * kFarElements;
        float* numPtr = out.numbersOut + ui * kNumberFeatures;
        std::uint8_t* maskPtr = out.maskOut + ui * kDestSlots;
        float* candPtr = out.candOut + ui * kDestCandElements;
        float* pairPtr = out.pairOut + ui * kDestPairElements;
        std::int32_t* cellPtr = out.cellOut + ui * kDestCellElements;

        if (evalMode_ && slot.evalFinished) {
            out.rewards[i] = 0.0f;
            out.dones[i] = 1;
            writeInfo(slot.lastInfo, i, out);
            slot.core.writeEvalFinished(slot.state, nearPtr, farPtr, numPtr, maskPtr, candPtr,
                                        pairPtr, cellPtr);
            return;
        }

        const State before = slot.state;
        const std::size_t actIdx = static_cast<std::size_t>(actions[i]);
        const std::vector<Direction>& route = slot.core.routes[actIdx];
        const std::int8_t item = slot.core.slotItem[actIdx];
        slot.moves += slot.core.applySlot(route, item, slot.state, &slot.damageTaken);
        ++slot.decisions;

        out.rewards[i] = static_cast<float>(reward(before, slot.state));

        if (slot.state.status != Status::Exploring) {
            const DestEpisodeStats stats = slot.core.computeEpisodeStats(slot.state);
            slot.lastInfo = EpisodeInfo{
                score(slot.state),
                slot.state.gold,
                static_cast<std::int32_t>(slot.state.status),
                slot.moves,
                slot.decisions,
                slot.levelSeed,
                slot.stage,
                slot.core.cache.totalGold,
                stats.timeUnitsBought,
                stats.healthUnitsBought,
                stats.goldSpent,
                slot.damageTaken,
                stats.finalHealth,
                stats.guardedGold,
            };
            out.dones[i] = 1;
            writeInfo(slot.lastInfo, i, out);

            if (evalMode_) {
                slot.evalFinished = true;
                slot.core.writeEvalFinished(slot.state, nearPtr, farPtr, numPtr, maskPtr, candPtr,
                                            pairPtr, cellPtr);
                return;
            }
            const std::int32_t nextStage = sampleStage(slot, cdf);
            const std::uint64_t nextLevelSeed = nextSeed(slot);
            startEpisode(slot, nextStage, nextLevelSeed);
        } else {
            out.dones[i] = 0;
        }

        slot.core.writeObservation(slot.state, nearPtr, farPtr, numPtr);
        slot.core.buildCandidates(slot.state, maskPtr, candPtr, pairPtr, cellPtr);
    });
}
