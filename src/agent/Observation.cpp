#include "agent/Observation.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <queue>
#include <utility>

namespace {

constexpr int kDirDx[4] = {0, 0, -1, 1};
constexpr int kDirDy[4] = {-1, 1, 0, 0};
constexpr int kOppositeDir[4] = {1, 0, 3, 2};

struct HeapEntry {
    std::int32_t dist;
    std::int32_t idx;
};

struct WorseHeapEntry {
    bool operator()(const HeapEntry& a, const HeapEntry& b) const { return a.dist > b.dist; }
};

void runDijkstraFrom(const LevelCache& cache, std::int32_t startIdx, std::int32_t* dist,
                     std::array<std::vector<std::int32_t>, 64>& buckets) {
    const std::size_t n = cache.tileCount;
    std::fill_n(dist, n, kUnreachableTime);
    if (startIdx < 0 || static_cast<std::size_t>(startIdx) >= n || !cache.isFloor[startIdx]) {
        return;
    }

    const int w = cache.width;
    const std::int32_t dirDelta[4] = {-w, w, -1, 1};
    const std::int32_t exitIdx = cache.exitIdx;

    dist[startIdx] = 0;

    if (cache.maxEdgeCost < 64) {
        // Dial's bucket queue using a 64-slot ring buffer (costs are in 1..63).
        for (auto& b : buckets) b.clear();
        buckets[0].push_back(startIdx);
        std::size_t remaining = 1;
        std::int32_t curDist = 0;

        while (remaining > 0) {
            std::vector<std::int32_t>& bucket = buckets[static_cast<std::size_t>(curDist) & 63u];
            if (bucket.empty()) {
                ++curDist;
                continue;
            }
            const std::int32_t u = bucket.back();
            bucket.pop_back();
            --remaining;

            if (curDist != dist[u]) continue;
            if (u == exitIdx) continue;  // Exit ends the run; never traverse through it.

            const auto& edgeCosts = cache.cost[u];
            for (int d = 0; d < 4; ++d) {
                const std::int32_t c = edgeCosts[d];
                if (c == 0) continue;
                const std::int32_t v = u + dirDelta[d];
                const std::int32_t nd = curDist + c;
                if (nd < dist[v]) {
                    dist[v] = nd;
                    buckets[static_cast<std::size_t>(nd) & 63u].push_back(v);
                    ++remaining;
                }
            }
        }
    } else {
        std::priority_queue<HeapEntry, std::vector<HeapEntry>, WorseHeapEntry> pq;
        pq.push(HeapEntry{0, startIdx});
        while (!pq.empty()) {
            const HeapEntry cur = pq.top();
            pq.pop();
            if (cur.dist != dist[cur.idx]) continue;
            if (cur.idx == exitIdx) continue;

            const auto& edgeCosts = cache.cost[cur.idx];
            for (int d = 0; d < 4; ++d) {
                const std::int32_t c = edgeCosts[d];
                if (c == 0) continue;
                const std::int32_t v = cur.idx + dirDelta[d];
                const std::int64_t nd = static_cast<std::int64_t>(cur.dist) + c;
                if (nd < kUnreachableTime && nd < dist[v]) {
                    const std::int32_t nd32 = static_cast<std::int32_t>(nd);
                    dist[v] = nd32;
                    pq.push(HeapEntry{nd32, v});
                }
            }
        }
    }
}

void computeDistToExit(LevelCache& cache) {
    const std::size_t n = cache.tileCount;
    cache.distToExit.assign(n, kUnreachableTime);
    if (cache.exitIdx < 0 || !cache.isFloor[cache.exitIdx]) return;

    const int w = cache.width;
    const std::int32_t dirDelta[4] = {-w, w, -1, 1};
    cache.distToExit[cache.exitIdx] = 0;

    if (cache.maxEdgeCost < 64) {
        std::array<std::vector<std::int32_t>, 64> buckets;
        buckets[0].push_back(cache.exitIdx);
        std::size_t remaining = 1;
        std::int32_t curDist = 0;

        while (remaining > 0) {
            auto& bucket = buckets[static_cast<std::size_t>(curDist) & 63u];
            if (bucket.empty()) {
                ++curDist;
                continue;
            }
            const std::int32_t to = bucket.back();
            bucket.pop_back();
            --remaining;
            if (curDist != cache.distToExit[to]) continue;

            const int tx = to % w;
            const int ty = to / w;
            for (int d = 0; d < 4; ++d) {
                const int fx = tx + kDirDx[d];
                const int fy = ty + kDirDy[d];
                if (fx < 0 || fx >= cache.width || fy < 0 || fy >= cache.height) continue;
                const std::int32_t from = to + dirDelta[d];
                if (!cache.isFloor[from] || from == cache.exitIdx) continue;
                const std::int32_t c = cache.cost[from][kOppositeDir[d]];
                if (c == 0) continue;
                const std::int32_t nd = curDist + c;
                if (nd < cache.distToExit[from]) {
                    cache.distToExit[from] = nd;
                    buckets[static_cast<std::size_t>(nd) & 63u].push_back(from);
                    ++remaining;
                }
            }
        }
    } else {
        std::priority_queue<HeapEntry, std::vector<HeapEntry>, WorseHeapEntry> pq;
        pq.push(HeapEntry{0, cache.exitIdx});
        while (!pq.empty()) {
            const HeapEntry cur = pq.top();
            pq.pop();
            if (cur.dist != cache.distToExit[cur.idx]) continue;

            const int tx = cur.idx % w;
            const int ty = cur.idx / w;
            for (int d = 0; d < 4; ++d) {
                const int fx = tx + kDirDx[d];
                const int fy = ty + kDirDy[d];
                if (fx < 0 || fx >= cache.width || fy < 0 || fy >= cache.height) continue;
                const std::int32_t from = cur.idx + dirDelta[d];
                if (!cache.isFloor[from] || from == cache.exitIdx) continue;
                const std::int32_t c = cache.cost[from][kOppositeDir[d]];
                if (c == 0) continue;
                const std::int64_t nd = static_cast<std::int64_t>(cur.dist) + c;
                if (nd < kUnreachableTime && nd < cache.distToExit[from]) {
                    const std::int32_t nd32 = static_cast<std::int32_t>(nd);
                    cache.distToExit[from] = nd32;
                    pq.push(HeapEntry{nd32, from});
                }
            }
        }
    }
}

}  // namespace

void LevelCache::build(const Level& level) {
    const Dungeon& dungeon = level.dungeon();
    width = dungeon.width();
    height = dungeon.height();
    tileCount = static_cast<std::size_t>(width) * height;
    maxHealth = level.maxHealth();
    exitPos = level.exit();
    exitIdx = dungeon.isWalkable(exitPos) ? static_cast<std::int32_t>(level.index(exitPos)) : -1;
    totalGold = 0;
    maxEdgeCost = 1;

    isFloor.assign(tileCount, 0);
    cost.assign(tileCount, {0, 0, 0, 0});
    env.assign(tileCount, 0);
    encounter.assign(tileCount, 0);
    gold.assign(tileCount, 0);
    shopAt.assign(tileCount, -1);
    shops = level.shops();
    floorTiles.clear();
    floorTiles.reserve(tileCount / 2);

    for (std::size_t s = 0; s < shops.size(); ++s) {
        const Position sp = shops[s].position;
        if (dungeon.isWalkable(sp)) {
            shopAt[level.index(sp)] = static_cast<std::int8_t>(s);
        }
    }

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const Position p{x, y};
            if (!dungeon.isWalkable(p)) continue;
            const std::size_t idx = static_cast<std::size_t>(y) * width + x;
            isFloor[idx] = 1;
            floorTiles.push_back(static_cast<std::int32_t>(idx));

            const TileContents& c = level.contents(p);
            env[idx] = static_cast<std::int16_t>(c.environment);
            encounter[idx] = static_cast<std::int16_t>(c.encounter);
            gold[idx] = static_cast<std::int16_t>(c.gold);
            totalGold += c.gold;

            for (int d = 0; d < 4; ++d) {
                const int t = level.travelTime(p, static_cast<Direction>(d));
                if (t != kImpassable) {
                    cost[idx][d] = t;
                    if (t > maxEdgeCost) maxEdgeCost = t;
                }
            }
        }
    }

    computeDistToExit(*this);
}

void ObservationBuilder::prepare(const LevelCache& cache) {
    if (distFromHere_.size() < cache.tileCount) {
        distFromHere_.resize(cache.tileCount);
    }
    for (auto& b : buckets_) {
        if (b.capacity() < 64) b.reserve(64);
    }
}

void ObservationBuilder::write(const LevelCache& cache, const State& state, float* nearOut,
                               float* farOut, float* numbersOut) {
    prepare(cache);

    const int w = cache.width;
    const int h = cache.height;
    const int px = state.position.x;
    const int py = state.position.y;
    const std::int32_t playerIdx =
        (px >= 0 && px < w && py >= 0 && py < h) ? static_cast<std::int32_t>(py * w + px) : -1;

    runDijkstraFrom(cache, playerIdx, distFromHere_.data(), buckets_);

    const int timeLeft = state.timeLeft;
    const std::vector<bool>& visited = state.visited;

    // Zero near view completely (outside map and non-floor tiles stay 0).
    std::memset(nearOut, 0, kNearElements * sizeof(float));

    // Zero far view, then accumulate floor tiles in a single pass.
    std::memset(farOut, 0, kFarElements * sizeof(float));
    constexpr std::size_t kFarPlane = static_cast<std::size_t>(kFarSize) * kFarSize;
    std::array<std::int32_t, kFarSize * kFarSize> farMinTime;
    std::array<std::int32_t, kFarSize * kFarSize> farMaxSlack;
    farMinTime.fill(kUnreachableTime);
    farMaxSlack.fill(std::numeric_limits<std::int32_t>::min());

    const bool hasShops = !cache.shops.empty();
    std::int64_t buyableTimeTotal = 0;
    if (hasShops) {
        for (std::size_t s = 0; s < cache.shops.size(); ++s) {
            const ShopOffer& offer = cache.shops[s].offers[static_cast<std::size_t>(ShopItem::Time)];
            const int bought =
                state.purchases[s * kShopItems + static_cast<std::size_t>(ShopItem::Time)];
            if (bought < offer.stock) {
                buyableTimeTotal += static_cast<std::int64_t>(offer.stock - bought) * offer.amount;
            }
        }
    }

    auto shopItemValue = [&](int shopIdx, ShopItem item) -> float {
        const std::size_t itemIdx = static_cast<std::size_t>(item);
        const ShopOffer& offer = cache.shops[static_cast<std::size_t>(shopIdx)].offers[itemIdx];
        const int bought =
            state.purchases[static_cast<std::size_t>(shopIdx) * kShopItems + itemIdx];
        if (bought >= offer.stock) return 0.0f;
        const std::int64_t price64 = static_cast<std::int64_t>(offer.price) +
                                     static_cast<std::int64_t>(bought) * offer.priceStep;
        if (price64 <= 0) return 0.0f;
        const float rate = static_cast<float>(offer.amount) / static_cast<float>(price64);
        return rate / (rate + 1.0f);
    };

    std::int32_t reachableGoldTotal = 0;

    for (const std::int32_t idx : cache.floorTiles) {
        const int tx = idx % w;
        const int ty = idx / w;
        const int dHere = distFromHere_[idx];
        const int dExit = cache.distToExit[idx];
        const bool reachHere = dHere < kUnreachableTime;
        const bool reachExit = dExit < kUnreachableTime;
        const bool hasSlack = reachHere && reachExit;
        const int slack = hasSlack ? (timeLeft - dHere - dExit) : 0;

        const bool isVis = visited[static_cast<std::size_t>(idx)];
        const int envVal = cache.env[idx];
        const int encVal = isVis ? 0 : cache.encounter[idx];
        const int monsterDmg = encVal < 0 ? -encVal : 0;
        const int potionHeal = encVal > 0 ? encVal : 0;
        const int remGold = isVis ? 0 : cache.gold[idx];
        const bool isExit = idx == cache.exitIdx;
        const int shopIdx = hasShops ? static_cast<int>(cache.shopAt[static_cast<std::size_t>(idx)]) : -1;
        bool shopHasStock = false;
        if (shopIdx >= 0) {
            const Shop& sh = cache.shops[static_cast<std::size_t>(shopIdx)];
            const std::size_t base = static_cast<std::size_t>(shopIdx) * kShopItems;
            shopHasStock =
                (state.purchases[base] < sh.offers[0].stock) ||
                (state.purchases[base + 1] < sh.offers[1].stock);
        }

        if (hasSlack && slack >= 0) {
            reachableGoldTotal += remGold;
        }

        // Far view cell mapping: offset (tx - px) in [-82, 82] maps to [0, 32].
        const int ox = tx - px + kFarHalfSpan;
        const int oy = ty - py + kFarHalfSpan;
        if (static_cast<unsigned>(ox) < static_cast<unsigned>(kFarSize * kFarCellSize) &&
            static_cast<unsigned>(oy) < static_cast<unsigned>(kFarSize * kFarCellSize)) {
            const int cx = ox / kFarCellSize;
            const int cy = oy / kFarCellSize;
            const std::size_t cell = static_cast<std::size_t>(cy) * kFarSize + cx;

            farOut[0 * kFarPlane + cell] += 1.0f / 25.0f;
            if (remGold > 0) {
                const float g = static_cast<float>(remGold) * (1.0f / 50.0f);
                farOut[1 * kFarPlane + cell] += g;
                if (hasSlack && slack >= 0) {
                    farOut[2 * kFarPlane + cell] += g;
                }
            }
            if (monsterDmg > 0) {
                farOut[3 * kFarPlane + cell] += static_cast<float>(monsterDmg) * (1.0f / 50.0f);
            }
            if (potionHeal > 0) {
                farOut[4 * kFarPlane + cell] += static_cast<float>(potionHeal) * (1.0f / 50.0f);
            }
            if (envVal != 0) {
                farOut[5 * kFarPlane + cell] += static_cast<float>(envVal) * (1.0f / 50.0f);
            }
            if (isExit) {
                farOut[6 * kFarPlane + cell] = 1.0f;
            }
            if (reachHere && dHere < farMinTime[cell]) {
                farMinTime[cell] = dHere;
            }
            if (hasSlack && slack > farMaxSlack[cell]) {
                farMaxSlack[cell] = slack;
            }
            if (shopHasStock) {
                farOut[9 * kFarPlane + cell] += 0.5f;
            }
        }

        // Near view (25x25 centered on adventurer).
        const int nx = tx - px + kNearRadius;
        const int ny = ty - py + kNearRadius;
        if (static_cast<unsigned>(nx) < static_cast<unsigned>(kNearSize) &&
            static_cast<unsigned>(ny) < static_cast<unsigned>(kNearSize)) {
            constexpr std::size_t kNearPlane = static_cast<std::size_t>(kNearSize) * kNearSize;
            const std::size_t ncell = static_cast<std::size_t>(ny) * kNearSize + nx;

            nearOut[0 * kNearPlane + ncell] = 1.0f;
            const auto& edgeCosts = cache.cost[idx];
            if (edgeCosts[0] > 0) {
                nearOut[1 * kNearPlane + ncell] = 1.0f;
                nearOut[5 * kNearPlane + ncell] = static_cast<float>(edgeCosts[0]) * 0.2f;
            }
            if (edgeCosts[1] > 0) {
                nearOut[2 * kNearPlane + ncell] = 1.0f;
                nearOut[6 * kNearPlane + ncell] = static_cast<float>(edgeCosts[1]) * 0.2f;
            }
            if (edgeCosts[2] > 0) {
                nearOut[3 * kNearPlane + ncell] = 1.0f;
                nearOut[7 * kNearPlane + ncell] = static_cast<float>(edgeCosts[2]) * 0.2f;
            }
            if (edgeCosts[3] > 0) {
                nearOut[4 * kNearPlane + ncell] = 1.0f;
                nearOut[8 * kNearPlane + ncell] = static_cast<float>(edgeCosts[3]) * 0.2f;
            }
            nearOut[9 * kNearPlane + ncell] = static_cast<float>(envVal) * 0.1f;
            nearOut[10 * kNearPlane + ncell] = static_cast<float>(monsterDmg) * 0.1f;
            nearOut[11 * kNearPlane + ncell] = static_cast<float>(potionHeal) * 0.1f;
            nearOut[12 * kNearPlane + ncell] = static_cast<float>(remGold) * 0.1f;
            if (isExit) nearOut[13 * kNearPlane + ncell] = 1.0f;
            if (isVis) nearOut[14 * kNearPlane + ncell] = 1.0f;
            if (reachHere && dHere <= timeLeft) nearOut[15 * kNearPlane + ncell] = 1.0f;
            nearOut[16 * kNearPlane + ncell] = reachHere ? squashTime(dHere) : 1.0f;
            nearOut[17 * kNearPlane + ncell] = reachExit ? squashTime(dExit) : 1.0f;
            nearOut[18 * kNearPlane + ncell] = hasSlack ? signedSquash(slack) : -1.0f;
            if (shopIdx >= 0) {
                nearOut[19 * kNearPlane + ncell] = shopItemValue(shopIdx, ShopItem::Time);
                nearOut[20 * kNearPlane + ncell] = shopItemValue(shopIdx, ShopItem::Health);
            }
        }
    }

    // Finalize far view min-time (ch 7) and max-slack (ch 8).
    float* farTime = farOut + 7 * kFarPlane;
    float* farSlack = farOut + 8 * kFarPlane;
    for (std::size_t cell = 0; cell < kFarPlane; ++cell) {
        const std::int32_t mt = farMinTime[cell];
        farTime[cell] = mt < kUnreachableTime ? squashTime(mt) : 1.0f;
        const std::int32_t ms = farMaxSlack[cell];
        farSlack[cell] =
            ms > std::numeric_limits<std::int32_t>::min() ? signedSquash(ms) : -1.0f;
    }

    // Numbers (kNumberFeatures).
    const std::int32_t playerDistToExit =
        (playerIdx >= 0 && cache.isFloor[playerIdx]) ? cache.distToExit[playerIdx]
                                                     : kUnreachableTime;
    const bool exitReachable = playerDistToExit < kUnreachableTime;
    numbersOut[0] = squashTime(timeLeft);
    numbersOut[1] = static_cast<float>(timeLeft) * 0.001f;
    numbersOut[2] = static_cast<float>(state.health) * 0.05f;
    numbersOut[3] = static_cast<float>(state.health) / static_cast<float>(cache.maxHealth);
    numbersOut[4] = static_cast<float>(cache.maxHealth) * 0.05f;
    numbersOut[5] = static_cast<float>(state.gold) * 0.01f;
    numbersOut[6] = exitReachable ? squashTime(playerDistToExit) : 1.0f;
    numbersOut[7] = exitReachable ? signedSquash(timeLeft - playerDistToExit) : -1.0f;
    const float reachableGold = static_cast<float>(reachableGoldTotal);
    numbersOut[8] = reachableGold / (reachableGold + kGoldSquashScale);
    numbersOut[9] =
        cache.totalGold > 0 ? static_cast<float>(state.gold) / static_cast<float>(cache.totalGold)
                            : 0.0f;
    numbersOut[10] = std::sqrt(25.0f + static_cast<float>(cache.totalGold)) / kRewardScaleUnit;
    const int buyableTimeClamped =
        buyableTimeTotal > std::numeric_limits<int>::max()
            ? std::numeric_limits<int>::max()
            : static_cast<int>(buyableTimeTotal);
    numbersOut[11] = squashTime(buyableTimeClamped);
    numbersOut[12] = state.health > cache.maxHealth
                         ? static_cast<float>(state.health - cache.maxHealth) /
                               static_cast<float>(cache.maxHealth)
                         : 0.0f;
}

void computeObservation(const Level& level, const State& state, float* nearOut, float* farOut,
                        float* numbersOut) {
    LevelCache cache;
    cache.build(level);
    ObservationBuilder builder;
    builder.write(cache, state, nearOut, farOut, numbersOut);
}
