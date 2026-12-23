#include "agent/ExactSolver.h"

#include "agent/Reward.h"

#include <algorithm>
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

struct RelevantTiles {
    std::vector<int> bitByTile;          // -1 if not relevant, else 0..31
    std::vector<std::size_t> tileByBit;  // tile index for each relevant bit
};

RelevantTiles collectRelevantTiles(const Level& level) {
    const Dungeon& dungeon = level.dungeon();
    const std::size_t tileCount = static_cast<std::size_t>(dungeon.width()) * dungeon.height();
    RelevantTiles result;
    result.bitByTile.assign(tileCount, -1);

    for (int y = 0; y < dungeon.height(); ++y) {
        for (int x = 0; x < dungeon.width(); ++x) {
            const Position p{x, y};
            if (!dungeon.isWalkable(p)) continue;
            const TileContents& c = level.contents(p);
            if (c.encounter != 0 || c.gold > 0) {
                if (result.tileByBit.size() >= 32) {
                    throw std::invalid_argument("Too many relevant tiles (maximum is 32)");
                }
                const std::size_t idx = level.index(p);
                result.bitByTile[idx] = static_cast<int>(result.tileByBit.size());
                result.tileByBit.push_back(idx);
            }
        }
    }
    return result;
}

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
    Direction move = Direction::Up;
    bool dominated = false;
};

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
    const RelevantTiles relevant = collectRelevantTiles(level);
    const std::vector<std::int64_t> minTimeToExit = reverseDijkstraToExit(level);

    Solution solution;
    const State initial = level.initialState();
    if (initial.status != Status::Exploring) {
        solution.bestScore = score(initial);
        return solution;
    }

    const std::size_t startIdx = level.index(initial.position);
    if (minTimeToExit[startIdx] > initial.timeLeft) {
        return solution;
    }

    std::vector<Label> labels;
    std::unordered_map<GroupKey, std::vector<std::size_t>, GroupKeyHash> groups;
    std::priority_queue<QueueEntry, std::vector<QueueEntry>, QueueOrder> queue;

    const Label startLabel{initial.position, startIdx,        0,           initial.timeLeft,
                           initial.health,   initial.gold,    kNoParent,   Direction::Up,
                           false};
    labels.push_back(startLabel);
    groups[GroupKey{startIdx, 0}].push_back(0);
    queue.push(QueueEntry{startLabel.timeLeft, 0});

    bool foundEscape = false;
    std::size_t bestEscapeParent = kNoParent;
    Direction bestEscapeMove = Direction::Up;

    State scratch = initial;
    std::uint32_t scratchMask = 0;
    const auto syncVisited = [&](std::uint32_t targetMask) {
        const std::uint32_t changed = scratchMask ^ targetMask;
        for (std::size_t bit = 0; bit < relevant.tileByBit.size(); ++bit) {
            if ((changed >> bit) & 1u) {
                scratch.visited[relevant.tileByBit[bit]] = ((targetMask >> bit) & 1u) != 0;
            }
        }
        scratchMask = targetMask;
    };

    while (!queue.empty()) {
        const QueueEntry entry = queue.top();
        queue.pop();

        const Label cur = labels[entry.id];
        if (cur.dominated) continue;
        ++solution.expanded;

        syncVisited(cur.mask);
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
                if (!foundEscape || next.gold > solution.bestScore) {
                    foundEscape = true;
                    solution.bestScore = next.gold;
                    bestEscapeParent = entry.id;
                    bestEscapeMove = d;
                }
                continue;
            }
            if (next.status != Status::Exploring) continue;

            const std::size_t nextIdx = level.index(next.position);
            if (minTimeToExit[nextIdx] > next.timeLeft) continue;

            std::uint32_t nextMask = cur.mask;
            const int bit = relevant.bitByTile[nextIdx];
            if (bit >= 0 && next.visited[nextIdx]) {
                nextMask |= (std::uint32_t{1} << bit);
            }

            const Label cand{next.position, nextIdx,   nextMask,      next.timeLeft,
                             next.health,   next.gold, entry.id,      d,
                             false};

            std::vector<std::size_t>& frontier = groups[GroupKey{nextIdx, nextMask}];
            bool isDominated = false;
            for (const std::size_t otherId : frontier) {
                if (dominates(labels[otherId], cand)) {
                    isDominated = true;
                    break;
                }
            }
            if (isDominated) continue;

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
        }
    }

    if (foundEscape) {
        solution.moves.push_back(bestEscapeMove);
        for (std::size_t id = bestEscapeParent; labels[id].parent != kNoParent;
             id = labels[id].parent) {
            solution.moves.push_back(labels[id].move);
        }
        std::ranges::reverse(solution.moves);
    }

    return solution;
}

int bestScoreBruteForce(const Level& level) {
    const Dungeon& dungeon = level.dungeon();
    const std::size_t tileCount = static_cast<std::size_t>(dungeon.width()) * dungeon.height();
    std::vector<int> relevantBit(tileCount, -1);
    std::size_t relevantCount = 0;
    for (int y = 0; y < dungeon.height(); ++y) {
        for (int x = 0; x < dungeon.width(); ++x) {
            const Position p{x, y};
            if (!dungeon.isWalkable(p)) continue;
            const TileContents& c = level.contents(p);
            if (c.encounter != 0 || c.gold > 0) {
                if (relevantCount >= 32) {
                    throw std::invalid_argument("Too many relevant tiles (maximum is 32)");
                }
                relevantBit[level.index(p)] = static_cast<int>(relevantCount++);
            }
        }
    }

    std::unordered_map<BruteForceKey, int, BruteForceKeyHash> memo;

    auto search = [&](auto& self, const State& s, std::uint32_t mask) -> int {
        if (s.status != Status::Exploring) return 0;

        const std::size_t idx = level.index(s.position);
        const BruteForceKey key{idx, s.timeLeft, s.health, s.gold, mask};
        const auto it = memo.find(key);
        if (it != memo.end()) return it->second;

        const std::vector<Direction> moves = level.legalMoves(s);
        if (moves.empty()) {
            // Trapped without escaping loses carried gold.
            memo.emplace(key, -s.gold);
            return -s.gold;
        }

        int best = std::numeric_limits<int>::min();
        for (const Direction d : moves) {
            State next = s;
            level.step(next, d);
            std::uint32_t nextMask = mask;
            if (next.status == Status::Exploring) {
                const std::size_t nextIdx = level.index(next.position);
                const int bit = relevantBit[nextIdx];
                if (bit >= 0 && next.visited[nextIdx]) {
                    nextMask |= (std::uint32_t{1} << bit);
                }
            }
            const int total = reward(s, next) + self(self, next, nextMask);
            if (total > best) best = total;
        }

        memo.emplace(key, best);
        return best;
    };

    const State initial = level.initialState();
    return search(search, initial, 0);
}
