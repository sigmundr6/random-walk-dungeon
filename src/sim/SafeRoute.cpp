#include "sim/SafeRoute.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

namespace {

constexpr std::size_t kNoParent = SafeSearchResult::kNoParent;

struct QueueEntry {
    std::int64_t time = 0;
    int health = 0;
    std::size_t id = 0;
};

// Pop lowest time first, then highest health; break remaining ties by id for determinism.
struct WorseEntry {
    bool operator()(const QueueEntry& a, const QueueEntry& b) const {
        if (a.time != b.time) return a.time > b.time;
        if (a.health != b.health) return a.health < b.health;
        return a.id > b.id;
    }
};

struct SearchOutput {
    SafeSearchResult safe;
    std::optional<std::vector<Direction>> routeToExit;
};

// Conservative Dijkstra search: without tracking visited tiles (except when
// given an existing visited mask for defeated monsters), apply the environment
// on every entry, charge unvisited monsters on every entry, and ignore potions.
// Apply the environment (via applyHealthChange) before the monster hit to match
// Level::step. Hence replaying the returned route with Level::step is always at
// least as healthy as the search assumed.
SearchOutput search(const Level& level, Position start, int startHealth,
                    const std::vector<bool>* visitedMask, bool stopAtExit,
                    int maxTime = std::numeric_limits<int>::max()) {
    const Dungeon& dungeon = level.dungeon();
    const std::size_t tileCount = static_cast<std::size_t>(dungeon.width()) * dungeon.height();
    SearchOutput output;
    output.safe.arrivalTimes.assign(tileCount, std::nullopt);
    output.safe.arrivalLabel.assign(tileCount, kNoParent);

    if (!dungeon.isWalkable(start) || startHealth <= 0) {
        return output;
    }

    const Position exit = level.exit();
    const int maxHealth = level.maxHealth();

    std::vector<int> bestHealth(tileCount, 0);
    std::vector<SafeSearchResult::Label>& labels = output.safe.labels;
    std::priority_queue<QueueEntry, std::vector<QueueEntry>, WorseEntry> queue;

    labels.push_back(SafeSearchResult::Label{0, startHealth, start, kNoParent, Direction::Up});
    queue.push(QueueEntry{0, startHealth, 0});

    while (!queue.empty()) {
        const QueueEntry entry = queue.top();
        queue.pop();

        const SafeSearchResult::Label cur = labels[entry.id];
        const std::size_t tileIdx = level.index(cur.tile);
        // Skipping non-improving health bounds popped labels to maxHealth + 1 per tile:
        // healing never raises health above maxHealth, so a label with health >= maxHealth
        // cannot be improved by springs and is popped at most once per tile.
        if (cur.health <= bestHealth[tileIdx]) continue;
        bestHealth[tileIdx] = cur.health;

        if (!output.safe.arrivalTimes[tileIdx]) {
            output.safe.arrivalTimes[tileIdx] = cur.time;
            output.safe.arrivalLabel[tileIdx] = entry.id;
        }

        if (cur.tile == exit) {
            if (stopAtExit) {
                output.routeToExit = output.safe.routeToLabel(entry.id);
                return output;
            }
            continue;
        }

        for (const Direction d : kAllDirections) {
            const int cost = level.travelTime(cur.tile, d);
            if (cost == kImpassable) continue;

            const std::int64_t nextTime = static_cast<std::int64_t>(cur.time) + cost;
            if (nextTime > maxTime) continue;

            const Position nextTile = neighbor(cur.tile, d);
            const std::size_t nextIdx = level.index(nextTile);
            int nextHealth = cur.health;
            if (nextTile != exit) {
                const TileContents& c = level.contents(nextTile);
                nextHealth = applyHealthChange(nextHealth, c.environment, maxHealth);
                if (nextHealth <= 0) continue;
                const bool visited =
                    visitedMask && nextIdx < visitedMask->size() && (*visitedMask)[nextIdx];
                if (!visited && c.encounter < 0) {
                    nextHealth = applyHealthChange(nextHealth, c.encounter, maxHealth);
                    if (nextHealth <= 0) continue;
                }
            }

            if (nextHealth <= bestHealth[nextIdx]) continue;
            const std::size_t nextId = labels.size();
            labels.push_back(SafeSearchResult::Label{static_cast<int>(nextTime), nextHealth,
                                                     nextTile, entry.id, d});
            queue.push(QueueEntry{nextTime, nextHealth, nextId});
        }
    }

    return output;
}

}  // namespace

std::vector<Direction> SafeSearchResult::routeToLabel(std::size_t labelId) const {
    std::vector<Direction> path;
    for (std::size_t id = labelId; id != kNoParent && labels[id].parent != kNoParent;
         id = labels[id].parent) {
        path.push_back(labels[id].move);
    }
    std::ranges::reverse(path);
    return path;
}

std::optional<std::vector<Direction>> SafeSearchResult::routeTo(const Level& level,
                                                                Position target) const {
    if (!level.dungeon().contains(target)) return std::nullopt;
    const std::size_t idx = level.index(target);
    if (idx >= arrivalLabel.size() || arrivalLabel[idx] == kNoParent) return std::nullopt;
    return routeToLabel(arrivalLabel[idx]);
}

std::vector<std::optional<int>> safeArrivalTimes(const Level& level) {
    return search(level, level.start(), level.maxHealth(), nullptr, false).safe.arrivalTimes;
}

std::optional<std::vector<Direction>> fastestSafeRoute(const Level& level) {
    return search(level, level.start(), level.maxHealth(), nullptr, true).routeToExit;
}

SafeSearchResult safeSearchFrom(const Level& level, const State& state, int maxTime) {
    if (state.status != Status::Exploring) {
        SafeSearchResult empty;
        const std::size_t count =
            static_cast<std::size_t>(level.dungeon().width()) * level.dungeon().height();
        empty.arrivalTimes.assign(count, std::nullopt);
        empty.arrivalLabel.assign(count, kNoParent);
        return empty;
    }
    return search(level, state.position, state.health, &state.visited, false, maxTime).safe;
}

std::optional<std::vector<Direction>> fastestSafeRouteFrom(const Level& level, const State& state) {
    if (state.status != Status::Exploring) return std::nullopt;
    return search(level, state.position, state.health, &state.visited, true).routeToExit;
}
