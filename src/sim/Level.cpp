#include "sim/Level.h"

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace {

std::size_t directionIndex(Direction d) { return static_cast<std::size_t>(d); }

const TileContents kEmptyContents{};

}  // namespace

Position neighbor(Position p, Direction d) {
    switch (d) {
        case Direction::Up: return {p.x, p.y - 1};
        case Direction::Down: return {p.x, p.y + 1};
        case Direction::Left: return {p.x - 1, p.y};
        case Direction::Right: return {p.x + 1, p.y};
    }
    return p;
}

Level::Level(Dungeon dungeon) : dungeon_(std::move(dungeon)), start_(dungeon_.spawn()) {
    const std::size_t count = static_cast<std::size_t>(dungeon_.width()) * dungeon_.height();
    contents_.resize(count);
    travelTimes_.assign(count, {kImpassable, kImpassable, kImpassable, kImpassable});

    for (int y = 0; y < dungeon_.height(); ++y) {
        for (int x = 0; x < dungeon_.width(); ++x) {
            const Position p{x, y};
            if (!dungeon_.isWalkable(p)) continue;
            const std::size_t idx = index(p);
            for (const Direction d : kAllDirections) {
                if (dungeon_.isWalkable(neighbor(p, d))) {
                    travelTimes_[idx][directionIndex(d)] = 1;
                }
            }
        }
    }
}

std::size_t Level::index(Position p) const {
    return static_cast<std::size_t>(p.y) * dungeon_.width() + p.x;
}

const TileContents& Level::contents(Position p) const {
    return dungeon_.contains(p) ? contents_[index(p)] : kEmptyContents;
}

int Level::travelTime(Position from, Direction d) const {
    if (!dungeon_.isWalkable(from) || !dungeon_.isWalkable(neighbor(from, d))) {
        return kImpassable;
    }
    return travelTimes_[index(from)][directionIndex(d)];
}

void Level::setContents(Position p, TileContents c) {
    if (c.gold < 0) {
        throw std::invalid_argument("Tile gold cannot be negative");
    }
    if (!dungeon_.isWalkable(p)) {
        throw std::invalid_argument("Contents can only be set on floor tiles");
    }
    if (c != kEmptyContents && (p == start_ || p == exit_)) {
        throw std::invalid_argument("Start and exit tiles must have empty contents");
    }
    contents_[index(p)] = c;
}

void Level::setTravelTime(Position from, Direction d, int time) {
    if (!dungeon_.isWalkable(from) || !dungeon_.isWalkable(neighbor(from, d))) {
        throw std::invalid_argument("Travel time can only be set between two floor tiles");
    }
    if (time < 1) {
        throw std::invalid_argument("Travel time must be at least 1");
    }
    travelTimes_[index(from)][directionIndex(d)] = time;
}

void Level::setExit(Position p) {
    if (!dungeon_.isWalkable(p)) {
        throw std::invalid_argument("Exit must be placed on a floor tile");
    }
    if (p == start_) {
        throw std::invalid_argument("Exit cannot be the start tile");
    }
    exit_ = p;
    contents_[index(p)] = kEmptyContents;
}

void Level::setMaxHealth(int h) {
    if (h < 1) {
        throw std::invalid_argument("Max health must be at least 1");
    }
    maxHealth_ = h;
}

void Level::setTimeLimit(int t) {
    if (t < 1) {
        throw std::invalid_argument("Time limit must be at least 1");
    }
    timeLimit_ = t;
}

State Level::initialState() const {
    State s;
    s.position = start_;
    s.timeLeft = timeLimit_;
    s.health = maxHealth_;
    s.gold = 0;
    s.status = Status::Exploring;
    s.visited.assign(contents_.size(), false);
    if (dungeon_.contains(start_)) {
        s.visited[index(start_)] = true;
    }
    return s;
}

std::vector<Direction> Level::legalMoves(const State& s) const {
    std::vector<Direction> moves;
    if (s.status != Status::Exploring) return moves;
    for (const Direction d : kAllDirections) {
        if (travelTime(s.position, d) != kImpassable) {
            moves.push_back(d);
        }
    }
    return moves;
}

bool Level::step(State& s, Direction d) const {
    if (s.status != Status::Exploring) return false;
    const int cost = travelTime(s.position, d);
    if (cost == kImpassable) return false;

    if (cost > s.timeLeft) {
        s.timeLeft = 0;
        s.status = Status::Collapsed;
        return true;
    }

    s.timeLeft -= cost;
    s.position = neighbor(s.position, d);
    if (s.position == exit_) {
        s.status = Status::Escaped;
        return true;
    }
    if (s.timeLeft == 0) {
        s.status = Status::Collapsed;
        return true;
    }

    auto applyHealth = [&](int delta) {
        const std::int64_t next = static_cast<std::int64_t>(s.health) + delta;
        if (next <= 0) {
            s.health = 0;
            s.status = Status::Dead;
            return false;
        }
        s.health = next > maxHealth_ ? maxHealth_ : static_cast<int>(next);
        return true;
    };

    const TileContents& c = contents(s.position);
    if (!applyHealth(c.environment)) return true;

    const std::size_t idx = index(s.position);
    if (!s.visited[idx]) {
        s.visited[idx] = true;
        if (!applyHealth(c.encounter)) return true;
        s.gold += c.gold;
    }

    bool hasMove = false;
    for (const Direction dir : kAllDirections) {
        if (travelTime(s.position, dir) != kImpassable) {
            hasMove = true;
            break;
        }
    }
    if (!hasMove) {
        s.timeLeft = 0;
        s.status = Status::Collapsed;
    }
    return true;
}

int score(const State& s) { return s.status == Status::Escaped ? s.gold + kEscapeBonus : 0; }
