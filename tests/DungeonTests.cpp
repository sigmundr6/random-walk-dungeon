// Headless checks for generation and movement.
// To print a dungeon as text instead, for tuning the generator:
//   dungeon_tests --print <seed> [floorFraction stepsPerWalker turnChance]
#include "entities/Adventurer.h"
#include "world/RandomWalkGenerator.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAILED: " << message << '\n';
    }
}

std::string toText(const Dungeon& d) {
    std::string text;
    for (int y = 0; y < d.height(); ++y) {
        for (int x = 0; x < d.width(); ++x) {
            const Position p{x, y};
            const Tile t = d.at(p);
            text += p == d.spawn() ? '@' : t == Tile::Wall ? '#' : t == Tile::Floor ? '.' : ' ';
        }
        text += '\n';
    }
    return text;
}

int countFloor(const Dungeon& d) {
    int count = 0;
    for (int y = 0; y < d.height(); ++y) {
        for (int x = 0; x < d.width(); ++x) {
            count += d.isWalkable({x, y});
        }
    }
    return count;
}

// Counts the floor an adventurer can reach on foot from the spawn point.
int countReachable(const Dungeon& d) {
    std::vector<bool> seen(static_cast<std::size_t>(d.width()) * d.height());
    std::vector<Position> pending{d.spawn()};
    seen[static_cast<std::size_t>(d.spawn().y) * d.width() + d.spawn().x] = true;
    int count = 0;
    while (!pending.empty()) {
        const Position p = pending.back();
        pending.pop_back();
        ++count;
        for (Direction dir : {Direction::Up, Direction::Down, Direction::Left, Direction::Right}) {
            Adventurer a(p);
            if (!a.tryMove(dir, d)) continue;
            const Position n = a.position();
            const std::size_t i = static_cast<std::size_t>(n.y) * d.width() + n.x;
            if (!seen[i]) {
                seen[i] = true;
                pending.push_back(n);
            }
        }
    }
    return count;
}

void checkDungeon(std::uint64_t seed, const RandomWalkConfig& config) {
    const std::string name = "seed " + std::to_string(seed) + " at " +
                             std::to_string(config.width) + "x" + std::to_string(config.height);
    const Dungeon d = generateRandomWalkDungeon(seed, config);
    const int floor = countFloor(d);
    const int interior = (config.width - 2) * (config.height - 2);

    check(d.isWalkable(d.spawn()), name + ": spawn is floor");
    check(floor == static_cast<int>(interior * config.floorFraction) + 1, name + ": floor amount");
    check(countReachable(d) == floor, name + ": all floor is reachable");

    bool enclosed = true;
    for (int y = 0; y < d.height(); ++y) {
        for (int x = 0; x < d.width(); ++x) {
            if (!d.isWalkable({x, y})) continue;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    enclosed = enclosed && d.at({x + dx, y + dy}) != Tile::Nothing;
                }
            }
        }
    }
    check(enclosed, name + ": floor is enclosed by walls");
}

void testMovement() {
    Dungeon d(5, 5);
    d.set({2, 2}, Tile::Floor);
    d.set({3, 2}, Tile::Floor);
    d.set({1, 2}, Tile::Wall);
    Adventurer a({2, 2});
    check(!a.tryMove(Direction::Left, d) && a.position() == Position{2, 2}, "walls block");
    check(!a.tryMove(Direction::Up, d) && a.position() == Position{2, 2}, "empty space blocks");
    check(a.tryMove(Direction::Right, d) && a.position() == Position{3, 2}, "floor is walkable");
}

void testInvalidConfig() {
    RandomWalkConfig config;
    config.floorFraction = 1.5;
    bool threw = false;
    try {
        generateRandomWalkDungeon(1, config);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "impossible floor fraction is rejected");
}

}  // namespace

int main(int argc, char** argv) {
    if ((argc == 3 || argc == 6) && std::string(argv[1]) == "--print") {
        RandomWalkConfig config;
        if (argc == 6) {
            config.floorFraction = std::stod(argv[3]);
            config.stepsPerWalker = std::stoi(argv[4]);
            config.turnChance = std::stod(argv[5]);
        }
        std::cout << toText(generateRandomWalkDungeon(std::stoull(argv[2]), config));
        return 0;
    }

    RandomWalkConfig tiny;
    tiny.width = 5;
    tiny.height = 5;
    for (std::uint64_t seed = 0; seed < 200; ++seed) {
        checkDungeon(seed, {});
        checkDungeon(seed, tiny);
    }
    check(toText(generateRandomWalkDungeon(7)) == toText(generateRandomWalkDungeon(7)),
          "same seed gives the same dungeon");
    check(toText(generateRandomWalkDungeon(7)) != toText(generateRandomWalkDungeon(8)),
          "different seeds give different dungeons");
    testMovement();
    testInvalidConfig();

    if (failures == 0) std::cout << "All tests passed\n";
    return failures == 0 ? 0 : 1;
}
