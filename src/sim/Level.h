#pragma once

#include "world/Dungeon.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

enum class Direction { Up, Down, Left, Right };
inline constexpr std::array<Direction, 4> kAllDirections{
    Direction::Up,
    Direction::Down,
    Direction::Left,
    Direction::Right,
};
Position neighbor(Position p, Direction d);  // y grows downward

// Bonus added to score upon escaping so escaping with 0 gold beats dying.
inline constexpr int kEscapeBonus = 1;

// Travel time of a direction that cannot be taken: "infinity".
inline constexpr int kImpassable = std::numeric_limits<int>::max();

struct TileContents {
    int environment = 0;  // health change on every entry
    int encounter = 0;    // health change on the first entry: < 0 monster, > 0 potion
    int gold = 0;         // collected on the first entry
    bool operator==(const TileContents&) const = default;
};

enum class ShopItem { Time = 0, Health = 1 };
inline constexpr int kShopItems = 2;
inline constexpr int kMaxShops = 8;

struct ShopOffer {
    int amount = 0;
    int price = 0;
    int priceStep = 0;
    int stock = 0;
    bool operator==(const ShopOffer&) const = default;
};

struct Shop {
    Position position;
    std::array<ShopOffer, kShopItems> offers{};
    bool operator==(const Shop&) const = default;
};

enum class Status { Exploring, Escaped, Dead, Collapsed };

struct State {
    Position position;
    int timeLeft = 0;
    int health = 0;
    int gold = 0;
    Status status = Status::Exploring;
    std::vector<bool> visited;  // indexed by Level::index
    std::array<std::uint8_t, kMaxShops * kShopItems> purchases{};  // units bought per (shop, item)
    bool operator==(const State&) const = default;
};

// Apply healing or damage to health:
// - Healing (delta > 0) only applies below maxHealth and caps at maxHealth;
//   health already at or above maxHealth is unchanged (never lowered).
// - Damage (delta < 0) subtracts from actual health, including above maxHealth.
// Returns the new health, clamped to 0 when dead (result <= 0 means dead).
inline int applyHealthChange(int health, int delta, int maxHealth) {
    if (delta > 0) {
        if (health >= maxHealth) return health;
        const std::int64_t next = static_cast<std::int64_t>(health) + delta;
        return next > maxHealth ? maxHealth : static_cast<int>(next);
    }
    const std::int64_t next = static_cast<std::int64_t>(health) + delta;
    return next <= 0 ? 0 : static_cast<int>(next);
}

// Immutable rules and map data during play. Branch by copying State and calling step.
class Level {
public:
    explicit Level(Dungeon dungeon);  // start = dungeon.spawn(); every floor-to-floor passage costs 1

    const Dungeon& dungeon() const { return dungeon_; }
    Position start() const { return start_; }
    Position exit() const { return exit_; }  // {-1, -1} until set
    int maxHealth() const { return maxHealth_; }  // start health; only shops can exceed it
    int timeLimit() const { return timeLimit_; }
    std::size_t index(Position p) const;
    const TileContents& contents(Position p) const;   // empty contents when out of bounds
    int travelTime(Position from, Direction d) const; // kImpassable unless both tiles are floor and it is open
    const std::vector<Shop>& shops() const { return shops_; }
    int shopAt(Position p) const;                     // shop index or -1

    // Setters throw std::invalid_argument on bad input: contents only on floor and
    // never on start, exit, or a shop unless empty, gold >= 0, travel time >= 1
    // between two floor tiles, exit on floor and not the start or a shop (setting
    // it clears its contents), maxHealth >= 1, timeLimit >= 1.
    void setContents(Position p, TileContents c);
    void setTravelTime(Position from, Direction d, int time);
    void setExit(Position p);
    void setMaxHealth(int h);
    void setTimeLimit(int t);
    void addShop(Shop shop);

    State initialState() const;
    std::vector<Direction> legalMoves(const State& s) const;  // empty once the episode is over
    bool step(State& s, Direction d) const;                   // false if the move was illegal
    int nextPrice(const State& s, int shop, ShopItem item) const;
    bool canBuy(const State& s, ShopItem item) const;
    bool buy(State& s, ShopItem item) const;

private:
    Dungeon dungeon_;
    Position start_;
    Position exit_{-1, -1};
    int maxHealth_ = 1;
    int timeLimit_ = 1;
    std::vector<TileContents> contents_;
    std::vector<std::array<int, 4>> travelTimes_;
    std::vector<Shop> shops_;
    std::vector<std::int8_t> shopAt_;
};

int score(const State& s);
