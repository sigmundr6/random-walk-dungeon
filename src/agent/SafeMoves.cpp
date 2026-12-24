#include "agent/SafeMoves.h"

#include "sim/SafeRoute.h"

#include <algorithm>
#include <limits>

namespace {

constexpr int kDirDx[4] = {0, 0, -1, 1};
constexpr int kDirDy[4] = {-1, 1, 0, 0};

bool verifyEscapes(const Level& level, State state, const std::vector<Direction>& route) {
    for (const Direction d : route) {
        if (!level.step(state, d)) return false;
    }
    return state.status == Status::Escaped;
}

bool worseNode(const SafeMoveCache::HeapNode& a, const SafeMoveCache::HeapNode& b) {
    // std::push_heap / pop_heap builds a max-heap, so return true when `a` is worse than `b`.
    // Pop lowest f first, then highest health, then lowest g.
    if (a.f != b.f) return a.f > b.f;
    if (a.health != b.health) return a.health < b.health;
    return a.g > b.g;
}

void ensureScratch(SafeMoveCache& cache, std::size_t tileCount) {
    if (cache.bestHealth.size() < tileCount) {
        cache.bestHealth.assign(tileCount, 0);
        cache.stamp.assign(tileCount, 0);
        cache.curStamp = 0;
    }
    if (cache.curStamp == std::numeric_limits<std::uint32_t>::max()) {
        std::fill(cache.stamp.begin(), cache.stamp.end(), 0u);
        cache.curStamp = 0;
    }
    ++cache.curStamp;
    cache.heap.clear();
    cache.labels.clear();
}

// Conservative A* from (startIdx, startHealth) with heuristic distToExit and strict time cutoff.
// Equivalent to: exists conservative safe route to exit with total cost <= timeLeft.
bool findSafeRouteAStar(const LevelCache& lc,
                        const std::vector<bool>& visited, std::size_t newlyVisitedIdx,
                        std::int32_t startIdx, int startHealth, int timeLeft,
                        SafeMoveCache& scratch, std::vector<Direction>* routeOut) {
    const int width = lc.width;
    const std::int32_t exitIdx = lc.exitIdx;
    const int maxHealth = lc.maxHealth;
    const std::int32_t dirDelta[4] = {-width, width, -1, 1};

    if (exitIdx < 0 || startIdx < 0 || static_cast<std::size_t>(startIdx) >= lc.tileCount ||
        !lc.isFloor[startIdx] || startHealth <= 0) {
        return false;
    }

    const std::int32_t startH = lc.distToExit[startIdx];
    if (startH >= kUnreachableTime || startH > timeLeft) {
        return false;
    }

    ensureScratch(scratch, lc.tileCount);
    const std::uint32_t st = scratch.curStamp;
    auto& bestHealth = scratch.bestHealth;
    auto& stamp = scratch.stamp;
    auto& heap = scratch.heap;
    auto& labels = scratch.labels;

    const int clampedStart = std::min(startHealth, maxHealth);
    const bool recordRoute = routeOut != nullptr;
    std::int32_t rootLabel = -1;
    if (recordRoute) {
        rootLabel = static_cast<std::int32_t>(labels.size());
        labels.push_back(SafeMoveCache::Label{-1, startIdx, 0, clampedStart, 0});
    }

    heap.push_back(SafeMoveCache::HeapNode{startH, 0, clampedStart, startIdx, rootLabel});
    std::push_heap(heap.begin(), heap.end(), worseNode);

    const std::size_t visitedSize = visited.size();

    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), worseNode);
        const SafeMoveCache::HeapNode cur = heap.back();
        heap.pop_back();

        if (stamp[cur.tile] == st && cur.health <= bestHealth[cur.tile]) continue;
        stamp[cur.tile] = st;
        bestHealth[cur.tile] = cur.health;

        if (cur.tile == exitIdx) {
            if (recordRoute) {
                routeOut->clear();
                for (std::int32_t id = cur.labelId; id >= 0 && labels[id].parent >= 0;
                     id = labels[id].parent) {
                    routeOut->push_back(static_cast<Direction>(labels[id].move));
                }
                std::ranges::reverse(*routeOut);
            }
            return true;
        }

        const auto& edgeCosts = lc.cost[cur.tile];
        for (int d = 0; d < 4; ++d) {
            const std::int32_t c = edgeCosts[d];
            if (c == 0) continue;

            const std::int64_t nextG64 = static_cast<std::int64_t>(cur.g) + c;
            if (nextG64 > timeLeft) continue;

            const std::int32_t nextIdx = cur.tile + dirDelta[d];
            const std::int32_t nextH = lc.distToExit[nextIdx];
            if (nextH >= kUnreachableTime) continue;

            const std::int64_t nextF64 = nextG64 + nextH;
            if (nextF64 > timeLeft) continue;

            int nextHealth = cur.health;
            if (nextIdx != exitIdx) {
                std::int64_t h = static_cast<std::int64_t>(nextHealth) + lc.env[nextIdx];
                if (h <= 0) continue;
                nextHealth = h > maxHealth ? maxHealth : static_cast<int>(h);

                const bool isVis = static_cast<std::size_t>(nextIdx) == newlyVisitedIdx ||
                                   (static_cast<std::size_t>(nextIdx) < visitedSize &&
                                    visited[static_cast<std::size_t>(nextIdx)]);
                if (!isVis && lc.encounter[nextIdx] < 0) {
                    h = static_cast<std::int64_t>(nextHealth) + lc.encounter[nextIdx];
                    if (h <= 0) continue;
                    nextHealth = static_cast<int>(h);
                }
            }

            if (stamp[nextIdx] == st && nextHealth <= bestHealth[nextIdx]) continue;

            const std::int32_t nextG = static_cast<std::int32_t>(nextG64);
            const std::int32_t nextF = static_cast<std::int32_t>(nextF64);

            // Reaching exit within timeLeft proves a conservative safe route exists.
            // Because distToExit[exit] == 0 and nextG <= timeLeft, no later path can beat it
            // for feasibility; reconstruct immediately if requested.
            if (nextIdx == exitIdx) {
                if (recordRoute) {
                    routeOut->clear();
                    routeOut->push_back(static_cast<Direction>(d));
                    for (std::int32_t id = cur.labelId; id >= 0 && labels[id].parent >= 0;
                         id = labels[id].parent) {
                        routeOut->push_back(static_cast<Direction>(labels[id].move));
                    }
                    std::ranges::reverse(*routeOut);
                }
                return true;
            }

            std::int32_t nextLabelId = -1;
            if (recordRoute) {
                nextLabelId = static_cast<std::int32_t>(labels.size());
                labels.push_back(SafeMoveCache::Label{cur.labelId, nextIdx, nextG, nextHealth,
                                                      static_cast<std::uint8_t>(d)});
            }

            heap.push_back(SafeMoveCache::HeapNode{nextF, nextG, nextHealth, nextIdx, nextLabelId});
            std::push_heap(heap.begin(), heap.end(), worseNode);
        }
    }

    return false;
}

bool isMoveSafeFallback(const Level& level, const State& state, Direction dir) {
    State after = state;
    level.step(after, dir);
    if (after.status == Status::Escaped) return true;
    if (after.status != Status::Exploring) return false;
    if (const auto route = fastestSafeRouteFrom(level, after)) {
        return verifyEscapes(level, after, *route);
    }
    return false;
}

}  // namespace

void SafeMoveCache::resetEpisode() {
    activeLevel = nullptr;
    activeRoute.clear();
    activeCursor = 0;
    activePos = {-1, -1};
    activeTime = -1;
    activeHealth = -1;
    activeValid = false;
    hasPendingRoute.fill(false);
    for (auto& r : pendingRoutes) r.clear();
}

void SafeMoveCache::onStep(const Level& level, Direction taken, const State& after) {
    const int d = static_cast<int>(taken);
    if (activeValid && activeLevel == &level && activeCursor < activeRoute.size() &&
        activeRoute[activeCursor] == taken && after.status == Status::Exploring) {
        ++activeCursor;
        activePos = after.position;
        activeTime = after.timeLeft;
        activeHealth = after.health;
        activeValid = activeCursor < activeRoute.size();
    } else if (hasPendingRoute[d] && !pendingRoutes[d].empty() &&
               after.status == Status::Exploring) {
        activeRoute.swap(pendingRoutes[d]);
        activeCursor = 0;
        activeLevel = &level;
        activePos = after.position;
        activeTime = after.timeLeft;
        activeHealth = after.health;
        activeValid = true;
    } else {
        activeValid = false;
        activeRoute.clear();
        activeCursor = 0;
    }
    hasPendingRoute.fill(false);
}

bool hasSafeEscape(const Level& level, const LevelCache& levelCache, const State& state,
                   SafeMoveCache& scratch) {
    if (state.status != Status::Exploring) return false;
    if (state.timeLeft >= kUnreachableTime) {
        const auto route = fastestSafeRouteFrom(level, state);
        return route && verifyEscapes(level, state, *route);
    }
    return findSafeRouteAStar(levelCache, state.visited, static_cast<std::size_t>(-1),
                              static_cast<std::int32_t>(level.index(state.position)), state.health,
                              state.timeLeft, scratch, nullptr);
}

std::array<bool, 4> safeMovesReference(const Level& level, const State& state) {
    std::array<bool, 4> legal{false, false, false, false};
    std::array<bool, 4> safe{false, false, false, false};
    if (state.status != Status::Exploring) return legal;

    bool anySafe = false;
    for (int d = 0; d < 4; ++d) {
        const Direction dir = static_cast<Direction>(d);
        if (level.travelTime(state.position, dir) == kImpassable) continue;
        legal[d] = true;
        if (isMoveSafeFallback(level, state, dir)) {
            safe[d] = true;
            anySafe = true;
        }
    }
    return anySafe ? safe : legal;
}

std::array<bool, 4> safeMoves(const Level& level, const State& state,
                              const LevelCache* levelCache, SafeMoveCache* cache) {
    std::array<bool, 4> legal{false, false, false, false};
    if (state.status != Status::Exploring) return legal;

    int legalCount = 0;
    const Position pos = state.position;
    if (levelCache != nullptr) {
        const std::size_t idx =
            static_cast<std::size_t>(pos.y) * levelCache->width + pos.x;
        const auto& costs = levelCache->cost[idx];
        for (int d = 0; d < 4; ++d) {
            if (costs[d] > 0) {
                legal[d] = true;
                ++legalCount;
            }
        }
    } else {
        for (int d = 0; d < 4; ++d) {
            if (level.travelTime(pos, static_cast<Direction>(d)) != kImpassable) {
                legal[d] = true;
                ++legalCount;
            }
        }
    }

    if (legalCount <= 1) {
        if (cache) cache->hasPendingRoute.fill(false);
        return legal;
    }

    if (cache) cache->hasPendingRoute.fill(false);

    // Without a LevelCache, build a minimal fallback check using safeMovesReference.
    // (When called from BatchEnv, levelCache and cache are always provided.)
    if (levelCache == nullptr) {
        return safeMovesReference(level, state);
    }

    // Extreme synthetic time limits outside LevelCache's kUnreachableTime sentinel.
    if (state.timeLeft >= kUnreachableTime) {
        return safeMovesReference(level, state);
    }

    SafeMoveCache localScratch;
    SafeMoveCache& scratch = cache ? *cache : localScratch;

    const bool activeMatches = cache && cache->activeValid && cache->activeLevel == &level &&
                               cache->activeCursor < cache->activeRoute.size() &&
                               cache->activePos == pos && cache->activeTime == state.timeLeft &&
                               cache->activeHealth == state.health;
    const int activeDir = activeMatches ? static_cast<int>(cache->activeRoute[cache->activeCursor])
                                        : -1;

    const int width = levelCache->width;
    const int maxHealth = levelCache->maxHealth;
    const std::size_t curIdx = static_cast<std::size_t>(pos.y) * width + pos.x;
    const auto& curCosts = levelCache->cost[curIdx];
    const std::size_t visitedSize = state.visited.size();

    std::array<bool, 4> safe{false, false, false, false};
    bool anySafe = false;

    for (int d = 0; d < 4; ++d) {
        if (!legal[d]) continue;

        if (d == activeDir) {
            safe[d] = true;
            anySafe = true;
            continue;
        }

        const std::int32_t cost = curCosts[d];
        if (cost > state.timeLeft) continue;

        const int nx = pos.x + kDirDx[d];
        const int ny = pos.y + kDirDy[d];
        const std::int32_t nextIdx = static_cast<std::int32_t>(ny * width + nx);
        const int nextTime = state.timeLeft - cost;

        if (nextIdx == levelCache->exitIdx) {
            safe[d] = true;
            anySafe = true;
            continue;
        }

        if (nextTime == 0) continue;

        const std::int32_t dist = levelCache->distToExit[nextIdx];
        if (dist >= kUnreachableTime || dist > nextTime) continue;

        // Simulate Level::step effects without copying State / std::vector<bool>.
        std::int64_t h = static_cast<std::int64_t>(state.health) + levelCache->env[nextIdx];
        if (h <= 0) continue;
        int nextHealth = h > maxHealth ? maxHealth : static_cast<int>(h);

        const std::size_t nextIdxU = static_cast<std::size_t>(nextIdx);
        const bool alreadyVisited = nextIdxU < visitedSize && state.visited[nextIdxU];
        std::size_t newlyVisitedIdx = static_cast<std::size_t>(-1);
        if (!alreadyVisited) {
            newlyVisitedIdx = nextIdxU;
            h = static_cast<std::int64_t>(nextHealth) + levelCache->encounter[nextIdx];
            if (h <= 0) continue;
            nextHealth = h > maxHealth ? maxHealth : static_cast<int>(h);
        }

        std::vector<Direction>* routeOut = cache ? &cache->pendingRoutes[d] : nullptr;
        if (findSafeRouteAStar(*levelCache, state.visited, newlyVisitedIdx, nextIdx,
                               nextHealth, nextTime, scratch, routeOut)) {
            safe[d] = true;
            anySafe = true;
            if (cache) cache->hasPendingRoute[d] = !cache->pendingRoutes[d].empty();
        }
    }

    return anySafe ? safe : legal;
}
