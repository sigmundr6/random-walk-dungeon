#pragma once

#include "raylib.h"
#include "sim/Level.h"
#include "world/Dungeon.h"

#include <array>
#include <optional>

class Text;

// Shared camera mapping used by map drawing, mouse hover, and the minimap.
struct CameraTransform {
    int tileSize = 48;
    int originX = 0;  // screen x of dungeon tile (0, 0) left edge
    int originY = 0;  // screen y of dungeon tile (0, 0) top edge

    Vector2 worldToScreen(float tileX, float tileY) const {
        return {static_cast<float>(originX) + tileX * static_cast<float>(tileSize),
                static_cast<float>(originY) + tileY * static_cast<float>(tileSize)};
    }

    Rectangle tileRect(Position p) const {
        return {static_cast<float>(originX + p.x * tileSize),
                static_cast<float>(originY + p.y * tileSize), static_cast<float>(tileSize),
                static_cast<float>(tileSize)};
    }

    Position screenToTile(Vector2 screenPos) const;
    Rectangle visibleTileBounds(Rectangle mapRect) const;
};

class MapView {
public:
    static constexpr std::array<int, 5> kZoomLevels{16, 24, 32, 48, 64};
    static constexpr int kDefaultZoomIndex = 3;  // 48 px
    static constexpr int kMinOverviewTileSize = 8;

    void centerOn(Position pos);
    void panByPixels(float dx, float dy, Rectangle mapRect, const Dungeon& dungeon);
    void panToTile(float tileX, float tileY, Rectangle mapRect, const Dungeon& dungeon);
    void zoomStep(float wheelDelta, Rectangle mapRect, const Dungeon& dungeon, Position playerPos);
    void toggleOverview(Rectangle mapRect, const Dungeon& dungeon, Position playerPos);
    // Four costs per tile only fit beside the values at the largest zoom, so
    // turning them on zooms in.
    void toggleAllCosts(Position playerPos);

    bool isOverview() const { return overview_; }
    bool showAllCosts() const { return showAllCosts_; }
    int tileSize(Rectangle mapRect, const Dungeon& dungeon) const;

    CameraTransform camera(Rectangle mapRect, const Dungeon& dungeon) const;

    void draw(Rectangle mapRect, const Level& level, const State& state,
              std::optional<Position> hoveredTile, const Text& text) const;

private:
    static int overviewTileSize(Rectangle mapRect, const Dungeon& dungeon);
    void clampCenter(Rectangle mapRect, const Dungeon& dungeon, int size);

    void drawChips(const Rectangle& interior, const TileContents& contents, bool visited,
                   int tileSize, const Text& text) const;
    void drawCompactValue(const Rectangle& interior, const TileContents& contents, bool visited,
                          int tileSize, const Text& text) const;
    void drawEdgeCostsForTile(const CameraTransform& cam, const Level& level, Position pos,
                              bool bright, const Text& text) const;
    void drawAllCostsForTile(const CameraTransform& cam, const Level& level, Position pos,
                             Position playerPos, std::optional<Position> hoveredTile,
                             const Text& text) const;

    int zoomIndex_ = kDefaultZoomIndex;
    bool overview_ = false;
    bool showAllCosts_ = false;
    Vector2 camCenterTile_{0.5f, 0.5f};
};
