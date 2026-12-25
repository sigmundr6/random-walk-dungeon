#pragma once

#include "raylib.h"
#include "render/MapView.h"
#include "sim/Level.h"

#include <array>
#include <cstdint>
#include <optional>

class Text;

struct LastMove {
    int timeSpent = 0;
    int healthDelta = 0;
    int goldGained = 0;
    std::optional<ShopItem> boughtItem;
    int boughtAmount = 0;
    int goldSpent = 0;
};

struct ShopBarLayout {
    Rectangle barRect{};
    std::array<Rectangle, kShopItems> buttons{};
};

class Hud {
public:
    static constexpr int kPanelWidth = 272;

    Rectangle minimapRect(Rectangle panelRect, const Dungeon& dungeon) const;
    ShopBarLayout shopBarLayout(Rectangle mapRect) const;

    void drawPanel(Rectangle panelRect, Rectangle mapRect, const Level& level, const State& state,
                   std::uint64_t seed, const std::optional<LastMove>& lastMove,
                   const CameraTransform& cam, const Text& text) const;

    void drawTooltip(Rectangle mapRect, const Level& level, const State& state, Position target,
                     Vector2 cursor, const Text& text) const;

    void drawShopBar(Rectangle mapRect, const Level& level, const State& state, Vector2 cursor,
                     const Text& text) const;

    void drawBanner(Rectangle mapRect, const State& state, const Text& text) const;

private:
    void drawBar(int x, int y, int width, const char* label, int value, int maximum, Color healthy,
                 const Text& text, std::optional<Color> overfill = std::nullopt) const;
    void drawMinimap(Rectangle rect, Rectangle mapRect, const Level& level, const State& state,
                     const CameraTransform& cam) const;
    void drawLegend(int x, int y, int width, int availableHeight, const Text& text) const;
    void drawControls(int x, int topY, int width, const Text& text) const;
};
