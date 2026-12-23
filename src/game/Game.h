#pragma once

#include "entities/Adventurer.h"
#include "render/TileRenderer.h"
#include "world/Dungeon.h"

#include <cstdint>
#include <optional>

class Game {
public:
    // Window layout in tiles, matching the Java version: the map on the left,
    // a one-tile divider, then the HUD.
    static constexpr int kViewWidth = 80;
    static constexpr int kViewHeight = 55;
    static constexpr int kHudWidth = 13;
    static constexpr int kWindowWidth = (kViewWidth + 1 + kHudWidth) * TileRenderer::kTileSize;
    static constexpr int kWindowHeight = kViewHeight * TileRenderer::kTileSize;

    explicit Game(std::uint64_t seed);

    void update(float deltaSeconds);
    void draw() const;

private:
    void startDungeon(std::uint64_t seed);
    void updateMovement(float deltaSeconds);
    // Dungeon position of the top left tile on screen.
    Position camera() const;
    void drawHud(Position camera) const;

    std::uint64_t seed_;
    Dungeon dungeon_;
    Adventurer adventurer_;
    TileRenderer renderer_;
    std::optional<Direction> heldDirection_;
    float repeatTimer_ = 0;
};

// A short random seed that is easy to read off the HUD and type back in.
std::uint64_t randomSeed();
