#pragma once

#include "raylib.h"

#include <array>
#include <cstddef>

// Preloaded font sizes so text is always drawn at a native raster size and on
// whole-pixel coordinates. The raylib window must stay open for its lifetime.
class Text {
public:
    static constexpr std::array<int, 8> kSizes{12, 14, 16, 18, 20, 24, 32, 40};

    Text();
    ~Text();
    Text(const Text&) = delete;
    Text& operator=(const Text&) = delete;

    int measureWidth(const char* text, int size) const;
    // Vertical offset from DrawTextEx's y origin to the visual midpoint of digits.
    int digitCenterOffsetY(int size) const;

    void draw(const char* text, int x, int y, int size, Color color) const;
    void drawOutlined(const char* text, int x, int y, int size, Color color, Color outline) const;

    // Draws text centered horizontally at cx and vertically at cy using digit cap height
    // so numbers and uppercase labels sit optically centered in chips and pills.
    void drawCenteredDigits(const char* text, int cx, int cy, int size, Color color) const;
    void drawCenteredDigitsOutlined(const char* text, int cx, int cy, int size, Color color,
                                    Color outline) const;
    void drawCentered(const char* text, int cx, int cy, int size, Color color) const;

private:
    struct LoadedFont {
        int size = 12;
        Font font{};
        bool owned = false;
        int digitCenterOffsetY = 0;
    };

    const LoadedFont& lookup(int size) const;

    std::array<LoadedFont, kSizes.size()> fonts_{};
};
