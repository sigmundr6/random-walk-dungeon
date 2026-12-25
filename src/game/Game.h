#pragma once

#include "render/Hud.h"
#include "render/MapView.h"
#include "render/Text.h"
#include "sim/Level.h"

#include <cstdint>
#include <optional>

class Game {
public:
    static constexpr int kInitialWidth = 1504;
    static constexpr int kInitialHeight = 880;
    static constexpr int kMinWidth = 1000;
    static constexpr int kMinHeight = 680;

    explicit Game(std::uint64_t seed);

    void update(float deltaSeconds);
    void draw() const;

private:
    void startDungeon(std::uint64_t seed);
    void restartLevel();
    void updateCameraAndView(Rectangle mapRect, Rectangle panelRect);
    void updateMovement(float deltaSeconds);
    void performMove(Direction direction);
    bool updateShopInput(Rectangle mapRect);
    void performPurchase(ShopItem item);
    bool isShopBarVisible() const;

    std::uint64_t seed_;
    Level level_;
    State state_;
    Text text_;
    MapView mapView_;
    Hud hud_;
    std::optional<Direction> heldDirection_;
    std::optional<LastMove> lastMove_;
    float repeatTimer_ = 0.0f;
    bool draggingMap_ = false;
    bool draggingMinimap_ = false;
    Vector2 lastMouse_{};
};

// A short random seed that is easy to read off the HUD and type back in.
std::uint64_t randomSeed();
