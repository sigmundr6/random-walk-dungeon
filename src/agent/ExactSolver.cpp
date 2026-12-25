#include "agent/ExactSolver.h"

#include "agent/Reward.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t kNoParent = std::numeric_limits<std::size_t>::max();
constexpr std::int64_t kInfTime = std::numeric_limits<std::int64_t>::max();

Direction opposite(Direction d) {
    switch (d) {
        case Direction::Up: return Direction::Down;
        case Direction::Down: return Direction::Up;
        case Direction::Left: return Direction::Right;
        case Direction::Right: return Direction::Left;
    }
    return d;
}

struct OfferBits {
    int shop = 0;
    ShopItem item = ShopItem::Time;
    int baseBit = 0;
    int stock = 0;
    int amount = 0;
};

struct MaskEncoding {
    std::vector<int> bitByTile;          // -1 if not relevant, else 0..31
    std::vector<std::size_t> tileByBit;  // tile index for each relevant bit
    std::vector<OfferBits> offers;       // active shop offers (stock > 0), unary encoded
    std::array<int, kMaxShops * kShopItems> offerIndex{};
};

MaskEncoding buildMaskEncoding(const Level& level) {
    const Dungeon& dungeon = level.dungeon();
    const std::size_t tileCount = static_cast<std::size_t>(dungeon.width()) * dungeon.height();
    MaskEncoding result;
    result.bitByTile.assign(tileCount, -1);
    result.offerIndex.fill(-1);

    std::size_t totalBits = 0;
    for (int y = 0; y < dungeon.height(); ++y) {
        for (int x = 0; x < dungeon.width(); ++x) {
            const Position p{x, y};
            if (!dungeon.isWalkable(p)) continue;
            const TileContents& c = level.contents(p);
            if (c.encounter != 0 || c.gold > 0) {
                if (totalBits >= 32) {
                    throw std::invalid_argument(
                        "Too many relevant tiles and shop units (maximum is 32)");
                }
                const std::size_t idx = level.index(p);
                result.bitByTile[idx] = static_cast<int>(totalBits++);
                result.tileByBit.push_back(idx);
            }
        }
    }

    const std::vector<Shop>& shops = level.shops();
    for (std::size_t s = 0; s < shops.size(); ++s) {
        for (int itemIdx = 0; itemIdx < kShopItems; ++itemIdx) {
            const ShopOffer& offer = shops[s].offers[static_cast<std::size_t>(itemIdx)];
            if (offer.stock <= 0) continue;
            if (totalBits + static_cast<std::size_t>(offer.stock) > 32) {
                throw std::invalid_argument(
                    "Too many relevant tiles and shop units (maximum is 32)");
            }
            const int idx = static_cast<int>(result.offers.size());
            result.offers.push_back(OfferBits{static_cast<int>(s), static_cast<ShopItem>(itemIdx),
                                              static_cast<int>(totalBits), offer.stock,
                                              offer.amount});
            result.offerIndex[s * kShopItems + static_cast<std::size_t>(itemIdx)] = idx;
            totalBits += static_cast<std::size_t>(offer.stock);
        }
    }
    return result;
}

int boughtCount(std::uint32_t mask, const OfferBits& ob) {
    if (ob.stock <= 0) return 0;
    const std::uint32_t field =
        (mask >> ob.baseBit) & ((std::uint32_t{1} << ob.stock) - 1u);
    return std::popcount(field);
}

std::int64_t remainingBuyableTime(std::uint32_t mask, const MaskEncoding& encoding) {
    std::int64_t total = 0;
    for (const OfferBits& ob : encoding.offers) {
        if (ob.item == ShopItem::Time) {
            const int remaining = ob.stock - boughtCount(mask, ob);
            total += static_cast<std::int64_t>(remaining) * ob.amount;
        }
    }
    return total;
}

constexpr std::array<ShopItem, kShopItems> kAllShopItems{ShopItem::Time, ShopItem::Health};

// Minimum travel time to exit from every tile, ignoring health and respecting direction.
std::vector<std::int64_t> reverseDijkstraToExit(const Level& level) {
    const Dungeon& dungeon = level.dungeon();
    const std::size_t tileCount = static_cast<std::size_t>(dungeon.width()) * dungeon.height();
    std::vector<std::int64_t> dist(tileCount, kInfTime);

    const Position exit = level.exit();
    if (!dungeon.isWalkable(exit)) return dist;

    const int width = dungeon.width();
    const std::size_t exitIdx = level.index(exit);
    dist[exitIdx] = 0;

    struct Node {
        std::int64_t time = 0;
        std::size_t tileIdx = 0;
    };
    struct WorseNode {
        bool operator()(const Node& a, const Node& b) const { return a.time > b.time; }
    };

    std::priority_queue<Node, std::vector<Node>, WorseNode> queue;
    queue.push(Node{0, exitIdx});

    while (!queue.empty()) {
        const Node cur = queue.top();
        queue.pop();
        if (cur.time != dist[cur.tileIdx]) continue;

        const Position to{static_cast<int>(cur.tileIdx % width),
                          static_cast<int>(cur.tileIdx / width)};
        for (const Direction d : kAllDirections) {
            const Position from = neighbor(to, d);
            if (!dungeon.isWalkable(from)) continue;
            const int cost = level.travelTime(from, opposite(d));
            if (cost == kImpassable) continue;

            const std::size_t fromIdx = level.index(from);
            const std::int64_t cand = cur.time + cost;
            if (cand < dist[fromIdx]) {
                dist[fromIdx] = cand;
                queue.push(Node{cand, fromIdx});
            }
        }
    }

    return dist;
}

struct GroupKey {
    std::size_t tileIdx = 0;
    std::uint32_t mask = 0;
    bool operator==(const GroupKey&) const = default;
};

struct GroupKeyHash {
    std::size_t operator()(const GroupKey& k) const {
        std::size_t h = k.tileIdx * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<std::size_t>(k.mask) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct Label {
    Position tile;
    std::size_t tileIdx = 0;
    std::uint32_t mask = 0;
    int timeLeft = 0;
    int health = 0;
    int gold = 0;
    std::size_t parent = kNoParent;
    SolverAction action = Direction::Up;
    bool isPurchase = false;
    bool dominated = false;
};

// Dominance remains valid when health exceeds maxHealth because more health is never worse:
// - applyHealthChange(health, delta, maxHealth) is non-decreasing in health both below and
//   above maxHealth (healing above maxHealth leaves health unchanged; damage subtracts from it).
// - Buying health adds offer.amount (saturating at INT_MAX), which is non-decreasing in health.
// - canBuy(Health) does not depend on current health, so higher health never disables a purchase.
bool dominates(const Label& a, const Label& b) {
    return a.timeLeft >= b.timeLeft && a.health >= b.health && a.gold >= b.gold;
}

struct QueueEntry {
    int timeLeft = 0;
    std::size_t id = 0;
};

// Pop highest timeLeft first; ties broken by earliest insertion id.
struct QueueOrder {
    bool operator()(const QueueEntry& a, const QueueEntry& b) const {
        if (a.timeLeft != b.timeLeft) return a.timeLeft < b.timeLeft;
        return a.id > b.id;
    }
};

struct BruteForceKey {
    std::size_t tileIdx = 0;
    int timeLeft = 0;
    int health = 0;
    int gold = 0;
    std::uint32_t mask = 0;
    bool operator==(const BruteForceKey&) const = default;
};

struct BruteForceKeyHash {
    std::size_t operator()(const BruteForceKey& k) const {
        auto mix = [](std::size_t seed, std::size_t value) {
            seed ^= value + 0x9E3779B97F4A7C15ULL + (seed << 6) + (seed >> 2);
            return seed;
        };
        std::size_t h = k.tileIdx;
        h = mix(h, static_cast<std::size_t>(static_cast<std::uint32_t>(k.timeLeft)));
        h = mix(h, static_cast<std::size_t>(static_cast<std::uint32_t>(k.health)));
        h = mix(h, static_cast<std::size_t>(static_cast<std::uint32_t>(k.gold)));
        h = mix(h, static_cast<std::size_t>(k.mask));
        return h;
    }
};

}  // namespace

Solution solveExactly(const Level& level) {
    const MaskEncoding encoding = buildMaskEncoding(level);
    const std::vector<std::int64_t> minTimeToExit = reverseDijkstraToExit(level);

    Solution solution;
    const State initial = level.initialState();
    if (initial.status != Status::Exploring) {
        solution.bestScore = score(initial);
        return solution;
    }

    const std::size_t startIdx = level.index(initial.position);
    if (minTimeToExit[startIdx] >
        static_cast<std::int64_t>(initial.timeLeft) + remainingBuyableTime(0, encoding)) {
        return solution;
    }

    std::vector<Label> labels;
    std::unordered_map<GroupKey, std::vector<std::size_t>, GroupKeyHash> groups;
    std::priority_queue<QueueEntry, std::vector<QueueEntry>, QueueOrder> queue;

    const Label startLabel{initial.position, startIdx,      0,             initial.timeLeft,
                           initial.health,   initial.gold,  kNoParent,     Direction::Up,
                           false,            false};
    labels.push_back(startLabel);
    groups[GroupKey{startIdx, 0}].push_back(0);
    queue.push(QueueEntry{startLabel.timeLeft, 0});

    bool foundEscape = false;
    std::size_t bestEscapeParent = kNoParent;
    Direction bestEscapeMove = Direction::Up;

    State scratch = initial;
    std::uint32_t scratchMask = 0;
    const auto syncState = [&](std::uint32_t targetMask) {
        const std::uint32_t changed = scratchMask ^ targetMask;
        for (std::size_t i = 0; i < encoding.tileByBit.size(); ++i) {
            if ((changed >> i) & 1u) {
                scratch.visited[encoding.tileByBit[i]] = ((targetMask >> i) & 1u) != 0;
            }
        }
        for (const OfferBits& ob : encoding.offers) {
            const std::size_t pIdx =
                static_cast<std::size_t>(ob.shop * kShopItems + static_cast<int>(ob.item));
            scratch.purchases[pIdx] = static_cast<std::uint8_t>(boughtCount(targetMask, ob));
        }
        scratchMask = targetMask;
    };

    const auto tryInsert = [&](const Label& cand) {
        std::vector<std::size_t>& frontier = groups[GroupKey{cand.tileIdx, cand.mask}];
        for (const std::size_t otherId : frontier) {
            if (dominates(labels[otherId], cand)) {
                return;
            }
        }

        std::size_t write = 0;
        for (std::size_t read = 0; read < frontier.size(); ++read) {
            const std::size_t otherId = frontier[read];
            if (dominates(cand, labels[otherId])) {
                labels[otherId].dominated = true;
            } else {
                frontier[write++] = otherId;
            }
        }
        frontier.resize(write);

        const std::size_t nextId = labels.size();
        labels.push_back(cand);
        frontier.push_back(nextId);
        queue.push(QueueEntry{cand.timeLeft, nextId});
    };

    while (!queue.empty()) {
        const QueueEntry entry = queue.top();
        queue.pop();

        const Label cur = labels[entry.id];
        if (cur.dominated) continue;
        ++solution.expanded;

        syncState(cur.mask);
        scratch.position = cur.tile;
        scratch.timeLeft = cur.timeLeft;
        scratch.health = cur.health;
        scratch.gold = cur.gold;
        scratch.status = Status::Exploring;

        const std::vector<Direction> moves = level.legalMoves(scratch);
        for (const Direction d : moves) {
            State next = scratch;
            if (!level.step(next, d)) continue;

            if (next.status == Status::Escaped) {
                const int escapedScore = score(next);
                if (!foundEscape || escapedScore > solution.bestScore) {
                    foundEscape = true;
                    solution.bestScore = escapedScore;
                    bestEscapeParent = entry.id;
                    bestEscapeMove = d;
                }
                continue;
            }
            if (next.status != Status::Exploring) continue;

            const std::size_t nextIdx = level.index(next.position);
            std::uint32_t nextMask = cur.mask;
            const int bit = encoding.bitByTile[nextIdx];
            if (bit >= 0 && next.visited[nextIdx]) {
                nextMask |= (std::uint32_t{1} << bit);
            }

            if (minTimeToExit[nextIdx] >
                static_cast<std::int64_t>(next.timeLeft) +
                    remainingBuyableTime(nextMask, encoding)) {
                continue;
            }

            const Label cand{next.position, nextIdx,   nextMask,  next.timeLeft, next.health,
                             next.gold,     entry.id,  d,         false,         false};
            tryInsert(cand);
        }

        const int shop = level.shopAt(cur.tile);
        if (shop >= 0) {
            for (const ShopItem item : kAllShopItems) {
                State next = scratch;
                if (!level.buy(next, item)) continue;

                const int offerIdx =
                    encoding.offerIndex[static_cast<std::size_t>(shop * kShopItems +
                                                                 static_cast<int>(item))];
                if (offerIdx < 0) continue;
                const OfferBits& ob = encoding.offers[static_cast<std::size_t>(offerIdx)];
                const int bought = boughtCount(cur.mask, ob);
                const std::uint32_t nextMask =
                    cur.mask | (std::uint32_t{1} << (ob.baseBit + bought));

                const Label cand{cur.tile,  cur.tileIdx, nextMask,  next.timeLeft, next.health,
                                 next.gold, entry.id,    item,      true,          false};
                tryInsert(cand);
            }
        }
    }

    if (foundEscape) {
        solution.actions.push_back(bestEscapeMove);
        solution.moves.push_back(bestEscapeMove);
        for (std::size_t id = bestEscapeParent; labels[id].parent != kNoParent;
             id = labels[id].parent) {
            solution.actions.push_back(labels[id].action);
            if (!labels[id].isPurchase) {
                solution.moves.push_back(std::get<Direction>(labels[id].action));
            }
        }
        std::ranges::reverse(solution.actions);
        std::ranges::reverse(solution.moves);
    }

    return solution;
}

int bestScoreBruteForce(const Level& level) {
    const MaskEncoding encoding = buildMaskEncoding(level);

    std::unordered_map<BruteForceKey, int, BruteForceKeyHash> memo;

    auto search = [&](auto& self, const State& s, std::uint32_t mask) -> int {
        if (s.status != Status::Exploring) return 0;

        const std::size_t idx = level.index(s.position);
        const BruteForceKey key{idx, s.timeLeft, s.health, s.gold, mask};
        const auto it = memo.find(key);
        if (it != memo.end()) return it->second;

        const std::vector<Direction> moves = level.legalMoves(s);
        int best = std::numeric_limits<int>::min();
        bool anyAction = false;

        for (const Direction d : moves) {
            anyAction = true;
            State next = s;
            level.step(next, d);
            std::uint32_t nextMask = mask;
            if (next.status == Status::Exploring) {
                const std::size_t nextIdx = level.index(next.position);
                const int bit = encoding.bitByTile[nextIdx];
                if (bit >= 0 && next.visited[nextIdx]) {
                    nextMask |= (std::uint32_t{1} << bit);
                }
            }
            const int total = reward(s, next) + self(self, next, nextMask);
            if (total > best) best = total;
        }

        const int shop = level.shopAt(s.position);
        if (shop >= 0) {
            for (const ShopItem item : kAllShopItems) {
                if (!level.canBuy(s, item)) continue;
                anyAction = true;
                State next = s;
                level.buy(next, item);
                const int offerIdx =
                    encoding.offerIndex[static_cast<std::size_t>(shop * kShopItems +
                                                                 static_cast<int>(item))];
                const OfferBits& ob = encoding.offers[static_cast<std::size_t>(offerIdx)];
                const int bought = boughtCount(mask, ob);
                const std::uint32_t nextMask = mask | (std::uint32_t{1} << (ob.baseBit + bought));
                const int total = reward(s, next) + self(self, next, nextMask);
                if (total > best) best = total;
            }
        }

        if (!anyAction) best = 0;
        memo.emplace(key, best);
        return best;
    };

    const State initial = level.initialState();
    return search(search, initial, 0);
}
