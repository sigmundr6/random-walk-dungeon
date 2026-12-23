#include "game/Game.h"

#include "sim/LevelGenerator.h"

#include <algorithm>
#include <random>
#include <string>

namespace {

constexpr float kRepeatDelay = 0.18f;
constexpr float kRepeatInterval = 0.06f;

struct MoveKeys {
    Direction direction;
    KeyboardKey letter;
    KeyboardKey arrow;
};

constexpr MoveKeys kMoveKeys[] = {
    {Direction::Up, KEY_W, KEY_UP},
    {Direction::Down, KEY_S, KEY_DOWN},
    {Direction::Left, KEY_A, KEY_LEFT},
    {Direction::Right, KEY_D, KEY_RIGHT},
};

Direction opposite(Direction d) {
    switch (d) {
        case Direction::Up: return Direction::Down;
        case Direction::Down: return Direction::Up;
        case Direction::Left: return Direction::Right;
        case Direction::Right: return Direction::Left;
    }
    return d;
}

std::string formatCost(int cost) { return cost == kImpassable ? "-" : std::to_string(cost); }

std::string formatSigned(int value) {
    return value > 0 ? "+" + std::to_string(value) : std::to_string(value);
}

}  // namespace

std::uint64_t randomSeed() { return std::random_device{}() % 100'000'000u; }

Game::Game(std::uint64_t seed)
    : seed_(seed), level_(generateLevel(seed)), state_(level_.initialState()) {}

void Game::startDungeon(std::uint64_t seed) {
    seed_ = seed;
    level_ = generateLevel(seed);
    restartLevel();
}

void Game::restartLevel() {
    state_ = level_.initialState();
    heldDirection_.reset();
    lastMove_.reset();
}

void Game::update(float deltaSeconds) {
    if (IsKeyPressed(KEY_N)) {
        startDungeon(randomSeed());
        return;
    }
    if (IsKeyPressed(KEY_R)) {
        restartLevel();
        return;
    }
    if (state_.status != Status::Exploring) {
        heldDirection_.reset();
        return;
    }
    updateMovement(deltaSeconds);
}

void Game::performMove(Direction direction) {
    const int prevTime = state_.timeLeft;
    const int prevHealth = state_.health;
    const int prevGold = state_.gold;
    if (!level_.step(state_, direction)) return;

    lastMove_ = LastMove{
        prevTime - state_.timeLeft,
        state_.health - prevHealth,
        state_.gold - prevGold,
    };
    if (state_.status != Status::Exploring) {
        heldDirection_.reset();
    }
}

// One step per key press, then repeated steps while the key stays down.
void Game::updateMovement(float deltaSeconds) {
    for (const MoveKeys& keys : kMoveKeys) {
        if (IsKeyPressed(keys.letter) || IsKeyPressed(keys.arrow)) {
            heldDirection_ = keys.direction;
            repeatTimer_ = kRepeatDelay;
            performMove(keys.direction);
            return;
        }
    }
    if (!heldDirection_) return;

    const auto held = std::ranges::find(kMoveKeys, *heldDirection_, &MoveKeys::direction);
    if (!IsKeyDown(held->letter) && !IsKeyDown(held->arrow)) {
        heldDirection_.reset();
        return;
    }
    repeatTimer_ -= deltaSeconds;
    if (repeatTimer_ <= 0) {
        repeatTimer_ = kRepeatInterval;
        performMove(*heldDirection_);
    }
}

Position Game::camera() const {
    const Position p = state_.position;
    const Dungeon& dungeon = level_.dungeon();
    return {std::clamp(p.x - kViewWidth / 2, 0, std::max(0, dungeon.width() - kViewWidth)),
            std::clamp(p.y - kViewHeight / 2, 0, std::max(0, dungeon.height() - kViewHeight))};
}

void Game::draw() const {
    ClearBackground(BLACK);
    const Position cam = camera();
    const Dungeon& dungeon = level_.dungeon();

    for (int row = 0; row < kViewHeight; ++row) {
        for (int column = 0; column < kViewWidth; ++column) {
            const Position pos{cam.x + column, cam.y + row};
            const Tile tile = dungeon.at(pos);
            if (tile == Tile::Floor) {
                renderer_.drawGlyph(floorGlyphFor(level_.contents(pos),
                                                  state_.visited[level_.index(pos)],
                                                  pos == level_.exit()),
                                    column, row);
            } else if (tile != Tile::Nothing) {
                renderer_.drawGlyph(glyphFor(tile), column, row);
            }
        }
        renderer_.drawGlyph({'|', WHITE, BLACK, "divider"}, kViewWidth, row);
    }

    for (int row = 0; row < kViewHeight; ++row) {
        for (int column = 0; column < kViewWidth; ++column) {
            const Position pos{cam.x + column, cam.y + row};
            if (!dungeon.isWalkable(pos)) continue;
            if (state_.visited[level_.index(pos)]) continue;
            const TileContents& c = level_.contents(pos);
            if (c.gold > 0 && c.encounter != 0) {
                renderer_.drawGoldPip(column, row);
            }
        }
    }

    for (int row = 0; row < kViewHeight; ++row) {
        for (int column = 0; column < kViewWidth; ++column) {
            const Position pos{cam.x + column, cam.y + row};
            if (!dungeon.isWalkable(pos)) continue;
            for (const Direction d : kAllDirections) {
                const Position next = neighbor(pos, d);
                if (!dungeon.isWalkable(next)) continue;
                if (level_.travelTime(pos, d) != kImpassable &&
                    level_.travelTime(next, opposite(d)) == kImpassable) {
                    renderer_.drawOneWayMarker(column, row, d);
                }
            }
        }
    }

    const Position p = state_.position;
    Glyph player = adventurerGlyph();
    player.background = environmentBackground(level_.contents(p).environment);
    renderer_.drawGlyph(player, p.x - cam.x, p.y - cam.y);
    drawHud(cam);
}

void Game::drawHud(Position cam) const {
    const int x = kViewWidth + 2;
    const Position p = state_.position;
    const Dungeon& dungeon = level_.dungeon();

    renderer_.drawText("Seed: " + std::to_string(seed_), x, 1, WHITE);
    renderer_.drawText("Time left: " + std::to_string(state_.timeLeft) + " / " +
                           std::to_string(level_.timeLimit()),
                       x, 3, WHITE);
    renderer_.drawText("Health: " + std::to_string(state_.health) + " / " +
                           std::to_string(level_.maxHealth()),
                       x, 4, WHITE);
    renderer_.drawText("Gold: " + std::to_string(state_.gold), x, 5, GOLD);
    renderer_.drawText("Position: " + std::to_string(p.x) + ", " + std::to_string(p.y), x, 6,
                       WHITE);

    if (state_.status == Status::Escaped) {
        renderer_.drawText("ESCAPED with " + std::to_string(state_.gold) + " gold", x, 8, GREEN);
    } else if (state_.status == Status::Dead) {
        renderer_.drawText("YOU DIED", x, 8, RED);
    } else if (state_.status == Status::Collapsed) {
        renderer_.drawText("DUNGEON COLLAPSED", x, 8, ORANGE);
    }

    renderer_.drawText("Moves from here:", x, 10, WHITE);
    renderer_.drawText("Up " + formatCost(level_.travelTime(p, Direction::Up)) + "  Down " +
                           formatCost(level_.travelTime(p, Direction::Down)),
                       x, 11, LIGHTGRAY);
    renderer_.drawText("Left " + formatCost(level_.travelTime(p, Direction::Left)) + "  Right " +
                           formatCost(level_.travelTime(p, Direction::Right)),
                       x, 12, LIGHTGRAY);

    renderer_.drawText("Last move:", x, 14, WHITE);
    if (lastMove_) {
        renderer_.drawText("Time: -" + std::to_string(lastMove_->timeSpent), x, 15, LIGHTGRAY);
        renderer_.drawText("HP: " + formatSigned(lastMove_->healthDelta), x, 16, LIGHTGRAY);
        renderer_.drawText("Gold: +" + std::to_string(lastMove_->goldGained), x, 17, LIGHTGRAY);
    } else {
        renderer_.drawText("(none)", x, 15, GRAY);
    }

    const Vector2 mouse = GetMousePosition();
    const int column = static_cast<int>(mouse.x) / TileRenderer::kTileSize;
    const int row = static_cast<int>(mouse.y) / TileRenderer::kTileSize;

    renderer_.drawText("Mouseover tile:", x, 19, WHITE);
    std::string hovered = "nothing";
    Position target{-1, -1};
    bool hasFloor = false;
    if (IsCursorOnScreen() && column < kViewWidth && row < kViewHeight) {
        target = {cam.x + column, cam.y + row};
        const Tile tile = dungeon.at(target);
        hasFloor = tile == Tile::Floor;
        if (target == p) {
            hovered = adventurerGlyph().description;
        } else if (hasFloor) {
            hovered = floorGlyphFor(level_.contents(target),
                                    state_.visited[level_.index(target)],
                                    target == level_.exit())
                          .description;
        } else {
            hovered = glyphFor(tile).description;
        }
    }

    int infoRow = 20;
    renderer_.drawText(hovered, x, infoRow++, LIGHTGRAY);
    if (hasFloor) {
        const TileContents& c = level_.contents(target);
        const bool visited = state_.visited[level_.index(target)];
        if (c.environment != 0) {
            renderer_.drawText("Each entry: " + formatSigned(c.environment) + " HP", x, infoRow++,
                               LIGHTGRAY);
        }
        if (!visited && c.encounter != 0) {
            renderer_.drawText("First entry: " + formatSigned(c.encounter) + " HP", x, infoRow++,
                               LIGHTGRAY);
        }
        if (!visited && c.gold > 0) {
            renderer_.drawText("Gold: " + std::to_string(c.gold), x, infoRow++, GOLD);
        }
        renderer_.drawText("Leave costs:", x, infoRow++, WHITE);
        renderer_.drawText("Up " + formatCost(level_.travelTime(target, Direction::Up)) +
                               "  Down " + formatCost(level_.travelTime(target, Direction::Down)),
                           x, infoRow++, LIGHTGRAY);
        renderer_.drawText("Left " + formatCost(level_.travelTime(target, Direction::Left)) +
                               "  Right " +
                               formatCost(level_.travelTime(target, Direction::Right)),
                           x, infoRow++, LIGHTGRAY);
    }

    int legendRow = 34;
    renderer_.drawText("Legend:", x, legendRow++, WHITE);
    renderer_.drawGlyph(floorGlyphFor({0, -1, 0}, false, false), x, legendRow);
    renderer_.drawText("monster", x + 2, legendRow++, GRAY);
    renderer_.drawGlyph(floorGlyphFor({0, 1, 0}, false, false), x, legendRow);
    renderer_.drawText("potion", x + 2, legendRow++, GRAY);
    renderer_.drawGlyph(floorGlyphFor({0, 0, 1}, false, false), x, legendRow);
    renderer_.drawText("gold", x + 2, legendRow++, GRAY);
    renderer_.drawGlyph(floorGlyphFor({}, false, true), x, legendRow);
    renderer_.drawText("exit", x + 2, legendRow++, GRAY);
    renderer_.drawGlyph(floorGlyphFor({-1, 0, 0}, true, false), x, legendRow);
    renderer_.drawText("hazard", x + 2, legendRow++, GRAY);
    renderer_.drawGlyph(floorGlyphFor({1, 0, 0}, true, false), x, legendRow);
    renderer_.drawText("spring", x + 2, legendRow++, GRAY);
    renderer_.drawOneWayMarker(x, legendRow, Direction::Right);
    renderer_.drawText("one-way", x + 2, legendRow++, GRAY);

    renderer_.drawText("WASD / arrows:", x, kViewHeight - 9, GRAY);
    renderer_.drawText("move", x, kViewHeight - 8, GRAY);
    renderer_.drawText("R: restart", x, kViewHeight - 6, GRAY);
    renderer_.drawText("N: new dungeon", x, kViewHeight - 4, GRAY);
    renderer_.drawText("Esc: quit", x, kViewHeight - 2, GRAY);
}
