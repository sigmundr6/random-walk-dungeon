#include "game/Game.h"

#include "world/RandomWalkGenerator.h"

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

}  // namespace

std::uint64_t randomSeed() { return std::random_device{}() % 100'000'000u; }

Game::Game(std::uint64_t seed)
    : seed_(seed),
      dungeon_(generateRandomWalkDungeon(seed)),
      adventurer_(dungeon_.spawn()) {}

void Game::startDungeon(std::uint64_t seed) {
    seed_ = seed;
    dungeon_ = generateRandomWalkDungeon(seed);
    adventurer_ = Adventurer(dungeon_.spawn());
    heldDirection_.reset();
}

void Game::update(float deltaSeconds) {
    if (IsKeyPressed(KEY_N)) {
        startDungeon(randomSeed());
        return;
    }
    updateMovement(deltaSeconds);
}

// One step per key press, then repeated steps while the key stays down.
void Game::updateMovement(float deltaSeconds) {
    for (const MoveKeys& keys : kMoveKeys) {
        if (IsKeyPressed(keys.letter) || IsKeyPressed(keys.arrow)) {
            heldDirection_ = keys.direction;
            repeatTimer_ = kRepeatDelay;
            adventurer_.tryMove(keys.direction, dungeon_);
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
        adventurer_.tryMove(*heldDirection_, dungeon_);
    }
}

Position Game::camera() const {
    const Position p = adventurer_.position();
    return {std::clamp(p.x - kViewWidth / 2, 0, std::max(0, dungeon_.width() - kViewWidth)),
            std::clamp(p.y - kViewHeight / 2, 0, std::max(0, dungeon_.height() - kViewHeight))};
}

void Game::draw() const {
    ClearBackground(BLACK);
    const Position cam = camera();
    for (int row = 0; row < kViewHeight; ++row) {
        for (int column = 0; column < kViewWidth; ++column) {
            const Tile tile = dungeon_.at({cam.x + column, cam.y + row});
            if (tile != Tile::Nothing) renderer_.drawGlyph(glyphFor(tile), column, row);
        }
        renderer_.drawGlyph({'|', WHITE, BLACK, "divider"}, kViewWidth, row);
    }
    const Position p = adventurer_.position();
    renderer_.drawGlyph(adventurerGlyph(), p.x - cam.x, p.y - cam.y);
    drawHud(cam);
}

void Game::drawHud(Position cam) const {
    const Position p = adventurer_.position();
    const Vector2 mouse = GetMousePosition();
    const int column = static_cast<int>(mouse.x) / TileRenderer::kTileSize;
    const int row = static_cast<int>(mouse.y) / TileRenderer::kTileSize;

    std::string hovered = "nothing";
    if (IsCursorOnScreen() && column < kViewWidth && row < kViewHeight) {
        const Position target{cam.x + column, cam.y + row};
        hovered = target == p ? adventurerGlyph().description
                              : glyphFor(dungeon_.at(target)).description;
    }

    const int x = kViewWidth + 2;
    renderer_.drawText("Current seed:", x, 2, WHITE);
    renderer_.drawText(std::to_string(seed_), x, 4, WHITE);
    renderer_.drawText("Mouseover tile:", x, 7, WHITE);
    renderer_.drawText(hovered, x, 9, WHITE);
    renderer_.drawText("Position:", x, 12, WHITE);
    renderer_.drawText(std::to_string(p.x) + ", " + std::to_string(p.y), x, 14, WHITE);

    renderer_.drawText("WASD / arrows:", x, kViewHeight - 9, GRAY);
    renderer_.drawText("move", x, kViewHeight - 8, GRAY);
    renderer_.drawText("N: new dungeon", x, kViewHeight - 6, GRAY);
    renderer_.drawText("Esc: quit", x, kViewHeight - 4, GRAY);
}
