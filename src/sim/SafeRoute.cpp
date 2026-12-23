#include "sim/SafeRoute.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

namespace {

constexpr std::size_t kNoParent = std::numeric_limits<std::size_t>::max();

struct Label {
    std::int64_t time = 0;
    int health = 0;
    Position tile;
    std::size_t parent = kNoParent;
    Direction move = Direction::Up;
};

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

struct SearchResult {
    std::vector<std::optional<int>> arrivalTimes;
    std::optional<std::vector<Direction>> routeToExit;
};

// Conservative Dijkstra search: without tracking visited tiles, apply the
// environment on every entry, charge monsters on every entry, and ignore
// potions. Apply environment clamping before the monster hit to match
// Level::step. Hence replaying the returned route with Level::step is always
// at least as healthy as the search assumed.
SearchResult search(const Level& level, bool stopAtExit) {
    const Dungeon& dungeon = level.dungeon();
    const std::size_t tileCount = static_cast<std::size_t>(dungeon.width()) * dungeon.height();
    SearchResult result;
    result.arrivalTimes.assign(tileCount, std::nullopt);

    const Position start = level.start();
    if (!dungeon.isWalkable(start)) {
        return result;
    }

    const Position exit = level.exit();
    const int maxHealth = level.maxHealth();

    std::vector<int> bestHealth(tileCount, 0);
    std::vector<Label> labels;
    std::priority_queue<QueueEntry, std::vector<QueueEntry>, WorseEntry> queue;

    labels.push_back(Label{0, maxHealth, start, kNoParent, Direction::Up});
    queue.push(QueueEntry{0, maxHealth, 0});

    while (!queue.empty()) {
        const QueueEntry entry = queue.top();
        queue.pop();

        const Label cur = labels[entry.id];
        const std::size_t tileIdx = level.index(cur.tile);
        // Skipping non-improving health bounds popped labels to maxHealth per tile.
        if (cur.health <= bestHealth[tileIdx]) continue;
        bestHealth[tileIdx] = cur.health;

        if (!result.arrivalTimes[tileIdx]) {
            result.arrivalTimes[tileIdx] = static_cast<int>(cur.time);
        }

        if (cur.tile == exit) {
            if (stopAtExit) {
                std::vector<Direction> path;
                for (std::size_t id = entry.id; labels[id].parent != kNoParent;
                     id = labels[id].parent) {
                    path.push_back(labels[id].move);
                }
                std::ranges::reverse(path);
                result.routeToExit = std::move(path);
                return result;
            }
            continue;
        }

        for (const Direction d : kAllDirections) {
            const int cost = level.travelTime(cur.tile, d);
            if (cost == kImpassable) continue;

            const std::int64_t nextTime = cur.time + cost;
            if (nextTime > std::numeric_limits<int>::max()) continue;

            const Position nextTile = neighbor(cur.tile, d);
            int nextHealth = cur.health;
            if (nextTile != exit) {
                const TileContents& c = level.contents(nextTile);
                std::int64_t h = static_cast<std::int64_t>(nextHealth) + c.environment;
                if (h <= 0) continue;
                nextHealth = h > maxHealth ? maxHealth : static_cast<int>(h);
                if (c.encounter < 0) {
                    h = static_cast<std::int64_t>(nextHealth) + c.encounter;
                    if (h <= 0) continue;
                    nextHealth = static_cast<int>(h);
                }
            }

            if (nextHealth <= bestHealth[level.index(nextTile)]) continue;
            const std::size_t nextId = labels.size();
            labels.push_back(Label{nextTime, nextHealth, nextTile, entry.id, d});
            queue.push(QueueEntry{nextTime, nextHealth, nextId});
        }
    }

    return result;
}

}  // namespace

std::vector<std::optional<int>> safeArrivalTimes(const Level& level) {
    return search(level, false).arrivalTimes;
}

std::optional<std::vector<Direction>> fastestSafeRoute(const Level& level) {
    return search(level, true).routeToExit;
}
