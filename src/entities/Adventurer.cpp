#include "entities/Adventurer.h"

bool Adventurer::tryMove(Direction direction, const Dungeon& dungeon) {
    Position next = position_;
    switch (direction) {
        case Direction::Up: --next.y; break;
        case Direction::Down: ++next.y; break;
        case Direction::Left: --next.x; break;
        case Direction::Right: ++next.x; break;
    }
    if (!dungeon.isWalkable(next)) {
        return false;
    }
    position_ = next;
    return true;
}
