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
    shopAt_.assign(count, -1);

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

int Level::shopAt(Position p) const {
    return dungeon_.contains(p) ? static_cast<int>(shopAt_[index(p)]) : -1;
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
    if (c != kEmptyContents && shopAt_[index(p)] != -1) {
        throw std::invalid_argument("Shop tiles must have empty contents");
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
    if (shopAt_[index(p)] != -1) {
        throw std::invalid_argument("Exit cannot be placed on a shop tile");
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

void Level::addShop(Shop shop) {
    if (!dungeon_.isWalkable(shop.position)) {
        throw std::invalid_argument("Shop must be placed on a floor tile");
    }
    if (shop.position == start_ || shop.position == exit_) {
        throw std::invalid_argument("Shop cannot be placed on the start or exit tile");
    }
    const std::size_t idx = index(shop.position);
    if (contents_[idx] != kEmptyContents) {
        throw std::invalid_argument("Shop tile must have empty contents");
    }
    if (shopAt_[idx] != -1) {
        throw std::invalid_argument("Tile already has a shop");
    }
    if (shops_.size() >= static_cast<std::size_t>(kMaxShops)) {
        throw std::invalid_argument("Maximum number of shops reached");
    }
    for (const ShopOffer& offer : shop.offers) {
        if (offer.stock < 0 || offer.stock > 8) {
            throw std::invalid_argument("Shop offer stock must be in [0, 8]");
        }
        if (offer.stock > 0) {
            if (offer.amount < 1) {
                throw std::invalid_argument("Shop offer amount must be at least 1");
            }
            if (offer.price < 1) {
                throw std::invalid_argument("Shop offer price must be at least 1");
            }
            if (offer.priceStep < 0) {
                throw std::invalid_argument("Shop offer priceStep cannot be negative");
            }
        }
    }
    shopAt_[idx] = static_cast<std::int8_t>(shops_.size());
    shops_.push_back(shop);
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
    s.purchases.fill(0);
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
        s.health = applyHealthChange(s.health, delta, maxHealth_);
        if (s.health <= 0) {
            s.status = Status::Dead;
            return false;
        }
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

int Level::nextPrice(const State& s, int shop, ShopItem item) const {
    if (shop < 0 || static_cast<std::size_t>(shop) >= shops_.size()) return 0;
    const int itemIdx = static_cast<int>(item);
    if (itemIdx < 0 || itemIdx >= kShopItems) return 0;
    const ShopOffer& offer =
        shops_[static_cast<std::size_t>(shop)].offers[static_cast<std::size_t>(itemIdx)];
    const int bought = s.purchases[static_cast<std::size_t>(shop * kShopItems + itemIdx)];
    if (bought >= offer.stock) return 0;
    const std::int64_t price = static_cast<std::int64_t>(offer.price) +
                               static_cast<std::int64_t>(bought) * offer.priceStep;
    return price > std::numeric_limits<int>::max() ? std::numeric_limits<int>::max()
                                                   : static_cast<int>(price);
}

bool Level::canBuy(const State& s, ShopItem item) const {
    if (s.status != Status::Exploring) return false;
    const int shop = shopAt(s.position);
    if (shop < 0) return false;
    const int itemIdx = static_cast<int>(item);
    if (itemIdx < 0 || itemIdx >= kShopItems) return false;
    const ShopOffer& offer =
        shops_[static_cast<std::size_t>(shop)].offers[static_cast<std::size_t>(itemIdx)];
    const int bought = s.purchases[static_cast<std::size_t>(shop * kShopItems + itemIdx)];
    if (bought >= offer.stock) return false;
    return s.gold >= nextPrice(s, shop, item);
}

bool Level::buy(State& s, ShopItem item) const {
    if (!canBuy(s, item)) return false;
    const int shop = shopAt(s.position);
    const int itemIdx = static_cast<int>(item);
    const ShopOffer& offer =
        shops_[static_cast<std::size_t>(shop)].offers[static_cast<std::size_t>(itemIdx)];
    const int price = nextPrice(s, shop, item);
    s.gold -= price;
    ++s.purchases[static_cast<std::size_t>(shop * kShopItems + itemIdx)];
    if (item == ShopItem::Time) {
        const std::int64_t nextTime = static_cast<std::int64_t>(s.timeLeft) + offer.amount;
        s.timeLeft = nextTime > std::numeric_limits<int>::max() ? std::numeric_limits<int>::max()
                                                                : static_cast<int>(nextTime);
    } else {
        const std::int64_t nextHealth = static_cast<std::int64_t>(s.health) + offer.amount;
        s.health = nextHealth > std::numeric_limits<int>::max() ? std::numeric_limits<int>::max()
                                                                : static_cast<int>(nextHealth);
    }
    return true;
}

int score(const State& s) { return s.status == Status::Escaped ? s.gold + kEscapeBonus : 0; }
