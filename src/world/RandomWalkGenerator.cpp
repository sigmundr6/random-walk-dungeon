#include "world/RandomWalkGenerator.h"

#include <algorithm>
#include <array>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

constexpr std::array<Position, 4> kDirections{{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}};

// std::mt19937_64 output is fixed by the standard, but the standard
// distributions are not, so seeds would differ between compilers with those.
class Random {
public:
    explicit Random(std::uint64_t seed) : engine_(seed) {}

    std::size_t below(std::size_t bound) { return static_cast<std::size_t>(engine_() % bound); }
    bool chance(double probability) {
        return static_cast<double>(engine_() >> 11) * 0x1.0p-53 < probability;
    }

private:
    std::mt19937_64 engine_;
};

void validate(const RandomWalkConfig& c) {
    if (c.width < 5 || c.height < 5) {
        throw std::invalid_argument("Dungeon must be at least 5x5");
    }
    if (!(c.floorFraction > 0.0 && c.floorFraction <= 0.6)) {
        throw std::invalid_argument("floorFraction must be in (0, 0.6]");
    }
    if (c.stepsPerWalker < 1) {
        throw std::invalid_argument("stepsPerWalker must be positive");
    }
    if (!(c.turnChance > 0.0 && c.turnChance <= 1.0)) {
        throw std::invalid_argument("turnChance must be in (0, 1]");
    }
}

Position nearestFloor(const std::vector<Position>& floor, Position target) {
    return *std::ranges::min_element(floor, {}, [target](Position p) {
        const int dx = p.x - target.x;
        const int dy = p.y - target.y;
        return dx * dx + dy * dy;
    });
}

// Surrounds the floor with walls, including diagonally.
void buildWalls(Dungeon& dungeon, const std::vector<Position>& floor) {
    for (const Position p : floor) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const Position neighbor{p.x + dx, p.y + dy};
                if (dungeon.at(neighbor) == Tile::Nothing) {
                    dungeon.set(neighbor, Tile::Wall);
                }
            }
        }
    }
}

}  // namespace

Dungeon generateRandomWalkDungeon(std::uint64_t seed, const RandomWalkConfig& config) {
    validate(config);

    Random random(seed);
    Dungeon dungeon(config.width, config.height);

    // The outermost ring is never carved, which leaves room for walls.
    const int interior = (config.width - 2) * (config.height - 2);
    const auto target = static_cast<std::size_t>(interior * config.floorFraction) + 1;
    const auto isInterior = [&](Position p) {
        return p.x >= 1 && p.x < config.width - 1 && p.y >= 1 && p.y < config.height - 1;
    };

    std::vector<Position> floor;
    floor.reserve(target);
    const auto carve = [&](Position p) {
        if (dungeon.at(p) != Tile::Floor) {
            dungeon.set(p, Tile::Floor);
            floor.push_back(p);
        }
    };

    const auto randomInterior = [&]() -> Position {
        const auto x = static_cast<int>(random.below(config.width - 2));
        const auto y = static_cast<int>(random.below(config.height - 2));
        return {x + 1, y + 1};
    };

    const Position start{config.width / 2, config.height / 2};
    dungeon.setSpawn(start);
    carve(start);

    while (floor.size() < target) {
        Position walker = nearestFloor(floor, randomInterior());
        Position direction = kDirections[random.below(kDirections.size())];
        for (int step = 0; step < config.stepsPerWalker && floor.size() < target; ++step) {
            if (random.chance(config.turnChance)) {
                direction = kDirections[random.below(kDirections.size())];
            }
            const Position next{walker.x + direction.x, walker.y + direction.y};
            if (!isInterior(next)) {
                direction = kDirections[random.below(kDirections.size())];
                continue;
            }
            walker = next;
            carve(walker);
        }
    }

    buildWalls(dungeon, floor);
    return dungeon;
}
