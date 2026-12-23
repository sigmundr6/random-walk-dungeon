#pragma once

#include <vector>

struct Position {
    int x = 0;
    int y = 0;
    bool operator==(const Position&) const = default;
};

enum class Tile { Nothing, Wall, Floor };

// A rectangular grid of tiles. (0, 0) is the top left corner; y grows downward.
class Dungeon {
public:
    Dungeon(int width, int height);

    int width() const { return width_; }
    int height() const { return height_; }

    bool contains(Position p) const;
    // Anything outside the grid reads as Tile::Nothing.
    Tile at(Position p) const;
    void set(Position p, Tile tile);
    bool isWalkable(Position p) const { return at(p) == Tile::Floor; }

    Position spawn() const { return spawn_; }
    void setSpawn(Position p) { spawn_ = p; }

private:
    int width_;
    int height_;
    std::vector<Tile> tiles_;
    Position spawn_;
};
