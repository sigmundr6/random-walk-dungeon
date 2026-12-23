#include "game/Game.h"

#include "render/Theme.h"
#include "sim/LevelGenerator.h"

#include <algorithm>
#include <random>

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

struct Layout {
    Rectangle mapRect;
    Rectangle panelRect;
};

Layout currentLayout() {
    const int screenW = std::max(1, GetScreenWidth());
    const int screenH = std::max(1, GetScreenHeight());
    const int mapW = std::max(1, screenW - Hud::kPanelWidth);
    return {
        {0.0f, 0.0f, static_cast<float>(mapW), static_cast<float>(screenH)},
        {static_cast<float>(mapW), 0.0f, static_cast<float>(Hud::kPanelWidth),
         static_cast<float>(screenH)},
    };
}

}  // namespace

std::uint64_t randomSeed() { return std::random_device{}() % 100'000'000u; }

Game::Game(std::uint64_t seed)
    : seed_(seed), level_(generateLevel(seed)), state_(level_.initialState()) {
    mapView_.centerOn(state_.position);
}

void Game::startDungeon(std::uint64_t seed) {
    seed_ = seed;
    level_ = generateLevel(seed);
    restartLevel();
}

void Game::restartLevel() {
    state_ = level_.initialState();
    heldDirection_.reset();
    lastMove_.reset();
    draggingMap_ = false;
    draggingMinimap_ = false;
    mapView_.centerOn(state_.position);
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

    const Layout layout = currentLayout();
    updateCameraAndView(layout.mapRect, layout.panelRect);

    if (state_.status != Status::Exploring) {
        heldDirection_.reset();
        return;
    }
    updateMovement(deltaSeconds);
}

void Game::updateCameraAndView(Rectangle mapRect, Rectangle panelRect) {
    const Dungeon& dungeon = level_.dungeon();

    if (IsKeyPressed(KEY_TAB)) {
        mapView_.toggleOverview(mapRect, dungeon, state_.position);
    }
    if (IsKeyPressed(KEY_C)) {
        mapView_.toggleAllCosts(state_.position);
    }

    const Vector2 mouse = GetMousePosition();
    const bool overMap = IsCursorOnScreen() && CheckCollisionPointRec(mouse, mapRect);

    const float wheel = GetMouseWheelMove();
    if (wheel != 0.0f && overMap) {
        mapView_.zoomStep(wheel, mapRect, dungeon, state_.position);
    }

    const Rectangle minimap = hud_.minimapRect(panelRect, dungeon);
    const bool overMinimap = IsCursorOnScreen() && CheckCollisionPointRec(mouse, minimap);

    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) && overMinimap) {
        draggingMinimap_ = true;
    } else if (!IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
        draggingMinimap_ = false;
    }

    if (draggingMinimap_) {
        const float tileX =
            ((mouse.x - minimap.x) / std::max(1.0f, minimap.width)) *
            static_cast<float>(dungeon.width());
        const float tileY =
            ((mouse.y - minimap.y) / std::max(1.0f, minimap.height)) *
            static_cast<float>(dungeon.height());
        mapView_.panToTile(tileX, tileY, mapRect, dungeon);
        return;
    }

    const bool panPressed =
        IsMouseButtonPressed(MOUSE_BUTTON_LEFT) || IsMouseButtonPressed(MOUSE_BUTTON_RIGHT);
    const bool panDown =
        IsMouseButtonDown(MOUSE_BUTTON_LEFT) || IsMouseButtonDown(MOUSE_BUTTON_RIGHT);

    if (panPressed && overMap) {
        draggingMap_ = true;
        lastMouse_ = mouse;
    } else if (!panDown) {
        draggingMap_ = false;
    }

    if (draggingMap_) {
        mapView_.panByPixels(mouse.x - lastMouse_.x, mouse.y - lastMouse_.y, mapRect, dungeon);
        lastMouse_ = mouse;
    }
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
    mapView_.centerOn(state_.position);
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
    if (repeatTimer_ <= 0.0f) {
        repeatTimer_ = kRepeatInterval;
        performMove(*heldDirection_);
    }
}

void Game::draw() const {
    ClearBackground(Theme::kNothing);

    const Layout layout = currentLayout();
    const CameraTransform cam = mapView_.camera(layout.mapRect, level_.dungeon());

    const Vector2 mouse = GetMousePosition();
    std::optional<Position> hoveredTile;
    if (IsCursorOnScreen() && !draggingMap_ && !draggingMinimap_ &&
        CheckCollisionPointRec(mouse, layout.mapRect)) {
        const Position tile = cam.screenToTile(mouse);
        if (level_.dungeon().isWalkable(tile)) hoveredTile = tile;
    }

    mapView_.draw(layout.mapRect, level_, state_, hoveredTile, text_);
    hud_.drawPanel(layout.panelRect, layout.mapRect, level_, state_, seed_, lastMove_, cam, text_);

    if (state_.status != Status::Exploring) {
        hud_.drawBanner(layout.mapRect, state_, text_);
    } else if (hoveredTile) {
        hud_.drawTooltip(layout.mapRect, level_, state_, *hoveredTile, mouse, text_);
    }
}
