#include "agent/GreedyPlayer.h"

#include "sim/SafeRoute.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>

namespace {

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

// Minimum travel time to exit from every tile, ignoring health and respecting direction.
std::vector<std::int64_t> computeMinTimeToExit(const Level& level) {
    const Dungeon& dungeon = level.dungeon();
    const int width = dungeon.width();
    const std::size_t tileCount = static_cast<std::size_t>(width) * dungeon.height();
    std::vector<std::int64_t> dist(tileCount, kInfTime);

    const Position exit = level.exit();
    if (!dungeon.isWalkable(exit)) return dist;

    const std::size_t exitIdx = level.index(exit);
    dist[exitIdx] = 0;

    struct Node {
        std::int64_t time = 0;
        std::size_t idx = 0;
    };
    struct WorseNode {
        bool operator()(const Node& a, const Node& b) const {
            return a.time != b.time ? a.time > b.time : a.idx > b.idx;
        }
    };

    std::priority_queue<Node, std::vector<Node>, WorseNode> queue;
    queue.push(Node{0, exitIdx});

    while (!queue.empty()) {
        const Node cur = queue.top();
        queue.pop();
        if (cur.time != dist[cur.idx]) continue;

        const Position to{static_cast<int>(cur.idx % width), static_cast<int>(cur.idx / width)};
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

bool verifyEscapes(const Level& level, State state, const std::vector<Direction>& route) {
    for (const Direction d : route) {
        if (!level.step(state, d)) return false;
    }
    return state.status == Status::Escaped;
}

struct GoldCandidate {
    Position pos;
    std::size_t idx = 0;
    int gold = 0;
    int time = 0;
    double ratio = 0.0;
};

std::vector<Direction> planRoute(const Level& level, const State& state) {
    const SafeSearchResult safe = safeSearchFrom(level, state);
    const std::vector<std::int64_t> minToExit = computeMinTimeToExit(level);
    const Dungeon& dungeon = level.dungeon();

    std::vector<GoldCandidate> candidates;
    for (int y = 0; y < dungeon.height(); ++y) {
        for (int x = 0; x < dungeon.width(); ++x) {
            const Position p{x, y};
            if (!dungeon.isWalkable(p) || p == level.exit()) continue;
            const std::size_t idx = level.index(p);
            if (idx < state.visited.size() && state.visited[idx]) continue;
            const int gold = level.contents(p).gold;
            if (gold <= 0) continue;
            if (!safe.arrivalTimes[idx]) continue;
            const int time = *safe.arrivalTimes[idx];
            if (time <= 0 || time > state.timeLeft) continue;
            // Optimistic lower bound prune before expensive safe-route verification.
            if (minToExit[idx] == kInfTime ||
                static_cast<std::int64_t>(time) + minToExit[idx] > state.timeLeft) {
                continue;
            }
            candidates.push_back(GoldCandidate{
                p, idx, gold, time, static_cast<double>(gold) / static_cast<double>(time)});
        }
    }

    std::ranges::sort(candidates, [](const GoldCandidate& a, const GoldCandidate& b) {
        if (a.ratio != b.ratio) return a.ratio > b.ratio;
        if (a.gold != b.gold) return a.gold > b.gold;
        return a.idx < b.idx;
    });

    for (const GoldCandidate& cand : candidates) {
        const auto toGold = safe.routeTo(level, cand.pos);
        if (!toGold || toGold->empty()) continue;

        State afterGold = state;
        bool ok = true;
        for (const Direction d : *toGold) {
            if (!level.step(afterGold, d)) {
                ok = false;
                break;
            }
        }
        if (!ok || afterGold.status != Status::Exploring) continue;

        const auto toExit = fastestSafeRouteFrom(level, afterGold);
        if (!toExit) continue;
        if (verifyEscapes(level, afterGold, *toExit)) {
            return *toGold;
        }
    }

    if (const auto toExit = fastestSafeRouteFrom(level, state)) {
        if (!toExit->empty() && verifyEscapes(level, state, *toExit)) {
            return *toExit;
        }
    }

    const std::vector<Direction> legal = level.legalMoves(state);
    if (legal.empty()) {
        throw std::invalid_argument("GreedyPlayer cannot choose a move with no legal moves");
    }
    return {legal[0]};
}

}  // namespace

void GreedyPlayer::reset() {
    level_ = nullptr;
    plan_.clear();
    cursor_ = 0;
    expectedPos_ = {-1, -1};
    expectedTime_ = -1;
    expectedHealth_ = -1;
}

Direction GreedyPlayer::nextMove(const Level& level, const State& state) {
    if (state.status != Status::Exploring) {
        throw std::invalid_argument("GreedyPlayer called on a finished episode");
    }

    const bool planValid = level_ == &level && cursor_ < plan_.size() &&
                           state.position == expectedPos_ && state.timeLeft == expectedTime_ &&
                           state.health == expectedHealth_;
    if (!planValid) {
        plan_ = planRoute(level, state);
        cursor_ = 0;
        level_ = &level;
    }

    const Direction move = plan_[cursor_++];
    State next = state;
    if (!level.step(next, move)) {
        // Fallback if caller diverged unexpectedly.
        plan_ = planRoute(level, state);
        cursor_ = 0;
        level_ = &level;
        const Direction retry = plan_[cursor_++];
        next = state;
        level.step(next, retry);
        expectedPos_ = next.position;
        expectedTime_ = next.timeLeft;
        expectedHealth_ = next.health;
        return retry;
    }

    expectedPos_ = next.position;
    expectedTime_ = next.timeLeft;
    expectedHealth_ = next.health;
    return move;
}

Direction greedyMove(const Level& level, const State& state) {
    GreedyPlayer player;
    return player.nextMove(level, state);
}
