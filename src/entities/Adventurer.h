#pragma once

#include "world/Dungeon.h"

enum class Direction { Up, Down, Left, Right };

class Adventurer {
public:
    explicit Adventurer(Position position) : position_(position) {}

    Position position() const { return position_; }

    // Moves one tile if the destination is floor. Returns whether it moved.
    bool tryMove(Direction direction, const Dungeon& dungeon);

private:
    Position position_;
};
