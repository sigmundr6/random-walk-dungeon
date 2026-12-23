#include "world/Dungeon.h"

#include <stdexcept>

Dungeon::Dungeon(int width, int height) : width_(width), height_(height) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Dungeon dimensions must be positive");
    }
    tiles_.assign(static_cast<std::size_t>(width) * height, Tile::Nothing);
}

bool Dungeon::contains(Position p) const {
    return p.x >= 0 && p.x < width_ && p.y >= 0 && p.y < height_;
}

Tile Dungeon::at(Position p) const {
    return contains(p) ? tiles_[static_cast<std::size_t>(p.y) * width_ + p.x] : Tile::Nothing;
}

void Dungeon::set(Position p, Tile tile) {
    if (!contains(p)) {
        throw std::out_of_range("Tile position is outside the dungeon");
    }
    tiles_[static_cast<std::size_t>(p.y) * width_ + p.x] = tile;
}
