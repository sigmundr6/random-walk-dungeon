#include "agent/QLearning.h"

#include "agent/Reward.h"
#include "world/Random.h"

#include <limits>
#include <stdexcept>

namespace {

std::size_t directionIndex(Direction d) { return static_cast<std::size_t>(d); }

// Untried actions start at the worst possible outcome: losing the gold carried.
// Starting at 0 would make an untried move look as good as a known escape
// (worth 0 once the gold is in hand), so the greedy player would wander off.
double initialValue(int gold) { return -static_cast<double>(gold); }

double actionValue(const std::array<double, 4>* entry, Direction d, int gold) {
    return entry ? (*entry)[directionIndex(d)] : initialValue(gold);
}

double maxActionValue(const std::array<double, 4>* entry,
                      const std::array<Direction, 4>& legal,
                      std::uint8_t legalCount, int gold) {
    double best = -std::numeric_limits<double>::infinity();
    for (std::uint8_t i = 0; i < legalCount; ++i) {
        const double q = actionValue(entry, legal[i], gold);
        if (q > best) best = q;
    }
    return best;
}

struct Transition {
    QKey key;
    Direction action = Direction::Up;
    int rewardValue = 0;
    QKey nextKey;
    bool nextFinished = false;
    std::array<Direction, 4> nextLegal{};
    std::uint8_t nextLegalCount = 0;
};

}  // namespace

QTable::QTable(const Level& level) : width_(level.dungeon().width()) {
    const Dungeon& dungeon = level.dungeon();
    const std::size_t tileCount = static_cast<std::size_t>(dungeon.width()) * dungeon.height();
    relevantBit_.assign(tileCount, -1);

    for (int y = 0; y < dungeon.height(); ++y) {
        for (int x = 0; x < dungeon.width(); ++x) {
            const Position p{x, y};
            if (!dungeon.isWalkable(p)) continue;
            const TileContents& c = level.contents(p);
            if (c.encounter != 0 || c.gold > 0) {
                if (relevantTiles_.size() >= 32) {
                    throw std::invalid_argument("Too many relevant tiles (maximum is 32)");
                }
                const std::size_t idx = level.index(p);
                relevantBit_[idx] = static_cast<int>(relevantTiles_.size());
                relevantTiles_.push_back(idx);
            }
        }
    }
}

QKey QTable::makeKey(const State& state) const {
    const std::size_t tile = static_cast<std::size_t>(state.position.y) * width_ + state.position.x;
    std::uint32_t mask = 0;
    for (std::size_t bit = 0; bit < relevantTiles_.size(); ++bit) {
        const std::size_t idx = relevantTiles_[bit];
        if (idx < state.visited.size() && state.visited[idx]) {
            mask |= (std::uint32_t{1} << bit);
        }
    }
    return QKey{tile, state.timeLeft, state.health, state.gold, mask};
}

const std::array<double, 4>* QTable::findEntry(const QKey& key) const {
    const auto it = entries_.find(key);
    return it == entries_.end() ? nullptr : &it->second;
}

std::array<double, 4>& QTable::ensureEntry(const QKey& key) {
    const double initial = initialValue(key.gold);
    return entries_.try_emplace(key, std::array<double, 4>{initial, initial, initial, initial})
        .first->second;
}

double QTable::value(const State& state, Direction action) const {
    return actionValue(findEntry(makeKey(state)), action, state.gold);
}

Direction QTable::greedyAction(const State& state,
                               const std::vector<Direction>& legalMoves) const {
    if (legalMoves.empty()) {
        throw std::invalid_argument("Cannot choose an action when no moves are legal");
    }
    const std::array<double, 4>* entry = findEntry(makeKey(state));
    Direction bestDir = legalMoves[0];
    double bestQ = actionValue(entry, bestDir, state.gold);
    for (std::size_t i = 1; i < legalMoves.size(); ++i) {
        const Direction d = legalMoves[i];
        const double q = actionValue(entry, d, state.gold);
        if (q > bestQ || (q == bestQ && static_cast<int>(d) < static_cast<int>(bestDir))) {
            bestQ = q;
            bestDir = d;
        }
    }
    return bestDir;
}

Direction QTable::greedyAction(const Level& level, const State& state) const {
    return greedyAction(state, level.legalMoves(state));
}

QTable trainQLearning(const Level& level, const QLearningConfig& config) {
    QTable table(level);
    Random rng(config.seed);

    const State initial = level.initialState();
    const std::vector<Direction> initialMoves = level.legalMoves(initial);
    const QKey initialKey = table.makeKey(initial);

    std::vector<Transition> episode;
    episode.reserve(static_cast<std::size_t>(level.timeLimit()));

    for (int ep = 0; ep < config.episodes; ++ep) {
        const double fraction = config.episodes <= 1
                                    ? 1.0
                                    : static_cast<double>(ep) / static_cast<double>(config.episodes - 1);
        const double epsilon =
            config.startEpsilon + fraction * (config.endEpsilon - config.startEpsilon);

        episode.clear();
        State state = initial;
        QKey key = initialKey;
        std::array<Direction, 4> legal{};
        std::uint8_t legalCount = static_cast<std::uint8_t>(initialMoves.size());
        for (std::uint8_t i = 0; i < legalCount; ++i) {
            legal[i] = initialMoves[i];
        }

        while (state.status == Status::Exploring && legalCount > 0) {
            Direction chosen = legal[0];
            if (rng.chance(epsilon)) {
                chosen = legal[rng.below(legalCount)];
            } else {
                const std::array<double, 4>* entry = table.findEntry(key);
                double bestQ = actionValue(entry, legal[0], key.gold);
                std::array<Direction, 4> tied{legal[0]};
                std::size_t tiedCount = 1;
                for (std::uint8_t i = 1; i < legalCount; ++i) {
                    const double q = actionValue(entry, legal[i], key.gold);
                    if (q > bestQ) {
                        bestQ = q;
                        tied[0] = legal[i];
                        tiedCount = 1;
                    } else if (q == bestQ) {
                        tied[tiedCount++] = legal[i];
                    }
                }
                chosen = tiedCount == 1 ? tied[0] : tied[rng.below(tiedCount)];
            }

            State next = state;
            level.step(next, chosen);
            const int r = reward(state, next);

            Transition tr;
            tr.key = key;
            tr.action = chosen;
            tr.rewardValue = r;
            tr.nextFinished = next.status != Status::Exploring;

            std::uint32_t nextMask = key.mask;
            const std::size_t nextTile = level.index(next.position);
            if (!tr.nextFinished) {
                const int bit = table.relevantBit(nextTile);
                if (bit >= 0 && next.visited[nextTile]) {
                    nextMask |= (std::uint32_t{1} << bit);
                }
                const std::vector<Direction> nextMoves = level.legalMoves(next);
                tr.nextLegalCount = static_cast<std::uint8_t>(nextMoves.size());
                for (std::uint8_t i = 0; i < tr.nextLegalCount; ++i) {
                    tr.nextLegal[i] = nextMoves[i];
                }
            }
            tr.nextKey = QKey{nextTile, next.timeLeft, next.health, next.gold, nextMask};

            episode.push_back(tr);
            state = std::move(next);
            key = tr.nextKey;
            legal = tr.nextLegal;
            legalCount = tr.nextLegalCount;
        }

        // Backward update propagates episode rewards in a single pass.
        for (std::size_t i = episode.size(); i-- > 0;) {
            const Transition& tr = episode[i];
            double future = 0.0;
            if (!tr.nextFinished) {
                future = tr.nextLegalCount == 0
                             ? initialValue(tr.nextKey.gold)  // stuck for good
                             : maxActionValue(table.findEntry(tr.nextKey), tr.nextLegal,
                                              tr.nextLegalCount, tr.nextKey.gold);
            }
            const double target = static_cast<double>(tr.rewardValue) + future;
            double& q = table.ensureEntry(tr.key)[directionIndex(tr.action)];
            q += config.learningRate * (target - q);
        }
    }

    return table;
}

State playGreedy(const Level& level, const QTable& table) {
    State state = level.initialState();
    while (state.status == Status::Exploring) {
        const std::vector<Direction> moves = level.legalMoves(state);
        if (moves.empty()) break;
        const Direction action = table.greedyAction(state, moves);
        if (!level.step(state, action)) break;
    }
    return state;
}
