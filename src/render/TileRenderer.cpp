#include "render/TileRenderer.h"

#include <array>

namespace {

constexpr int kFontSize = 16;
constexpr int kMiddleDot = 0x00B7;

// The Java version asks for bold Monaco. Use it where it exists, otherwise the
// closest bold monospace font the system has.
constexpr std::array kFontPaths{
    "C:/Windows/Fonts/consolab.ttf",
    "C:/Windows/Fonts/courbd.ttf",
    "/System/Library/Fonts/Monaco.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
};

}  // namespace

// Colors are taken from Tileset.java.
Glyph glyphFor(Tile tile) {
    switch (tile) {
        case Tile::Wall: return {'#', {216, 128, 128, 255}, {64, 64, 64, 255}, "wall"};
        case Tile::Floor: return {kMiddleDot, {128, 192, 128, 255}, BLACK, "floor"};
        case Tile::Nothing: break;
    }
    return {' ', BLACK, BLACK, "nothing"};
}

Glyph adventurerGlyph() { return {'@', WHITE, BLACK, "you"}; }

TileRenderer::TileRenderer() : font_(GetFontDefault()) {
    std::array<int, 96> codepoints{};
    for (int i = 0; i < 95; ++i) codepoints[i] = ' ' + i;
    codepoints[95] = kMiddleDot;

    for (const char* path : kFontPaths) {
        if (!FileExists(path)) continue;
        const Font font =
            LoadFontEx(path, kFontSize, codepoints.data(), static_cast<int>(codepoints.size()));
        if (font.texture.id != 0 && font.texture.id != GetFontDefault().texture.id) {
            font_ = font;
            ownsFont_ = true;
            break;
        }
    }
}

TileRenderer::~TileRenderer() {
    if (ownsFont_) UnloadFont(font_);
}

void TileRenderer::drawGlyph(const Glyph& glyph, int column, int row) const {
    const int x = column * kTileSize;
    const int y = row * kTileSize;
    DrawRectangle(x, y, kTileSize, kTileSize, glyph.background);
    if (glyph.codepoint == ' ') return;

    // Center the visible part of the character in its square.
    const int index = GetGlyphIndex(font_, glyph.codepoint);
    const GlyphInfo& info = font_.glyphs[index];
    const Rectangle bounds = font_.recs[index];
    const Vector2 position{
        static_cast<float>(x + (kTileSize - static_cast<int>(bounds.width)) / 2 - info.offsetX),
        static_cast<float>(y + (kTileSize - static_cast<int>(bounds.height)) / 2 - info.offsetY)};
    DrawTextCodepoint(font_, glyph.codepoint, position, static_cast<float>(font_.baseSize),
                      glyph.text);
}

void TileRenderer::drawText(const std::string& text, int column, int row, Color color) const {
    const Vector2 position{static_cast<float>(column * kTileSize),
                           static_cast<float>(row * kTileSize)};
    DrawTextEx(font_, text.c_str(), position, static_cast<float>(font_.baseSize), 0, color);
}
