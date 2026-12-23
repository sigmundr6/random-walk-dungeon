#include "render/TileRenderer.h"

#include <array>

namespace {

constexpr int kFontSize = 16;
constexpr int kMiddleDot = 0x00B7;

constexpr Color kExitBackground{255, 200, 0, 255};
constexpr Color kHazardBackground{90, 24, 24, 255};
constexpr Color kSpringBackground{20, 70, 40, 255};
constexpr Color kFloorDot{128, 192, 128, 255};
constexpr Color kMonsterRed{255, 0, 0, 255};
constexpr Color kPotionGreen{0, 255, 128, 255};
constexpr Color kGoldYellow{255, 255, 0, 255};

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
        case Tile::Floor: return {kMiddleDot, kFloorDot, BLACK, "floor"};
        case Tile::Nothing: break;
    }
    return {' ', BLACK, BLACK, "nothing"};
}

Color environmentBackground(int environment) {
    if (environment < 0) return kHazardBackground;
    if (environment > 0) return kSpringBackground;
    return BLACK;
}

Glyph floorGlyphFor(const TileContents& contents, bool visited, bool isExit) {
    if (isExit) {
        return {'E', BLACK, kExitBackground, "exit"};
    }
    const Color background = environmentBackground(contents.environment);
    if (!visited) {
        if (contents.encounter < 0) return {'M', kMonsterRed, background, "monster"};
        if (contents.encounter > 0) return {'+', kPotionGreen, background, "potion"};
        if (contents.gold > 0) return {'$', kGoldYellow, background, "gold"};
    }
    const char* description = contents.environment < 0   ? "hazard"
                              : contents.environment > 0 ? "spring"
                                                         : "floor";
    return {kMiddleDot, kFloorDot, background, description};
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

void TileRenderer::drawGoldPip(int column, int row) const {
    const int x = column * kTileSize + kTileSize - 4;
    const int y = row * kTileSize;
    DrawRectangle(x, y, 4, 4, kGoldYellow);
}

void TileRenderer::drawOneWayMarker(int column, int row, Direction direction) const {
    const float x = static_cast<float>(column * kTileSize);
    const float y = static_cast<float>(row * kTileSize);
    const float size = static_cast<float>(kTileSize);
    const float cx = x + size * 0.5f;
    const float cy = y + size * 0.5f;
    constexpr float kHalf = 3.0f;

    // Vertices are ordered counter-clockwise in screen space (y downward) so
    // raylib does not back-face cull the triangle.
    Vector2 v1{};
    Vector2 v2{};
    Vector2 v3{};
    switch (direction) {
        case Direction::Up:
            v1 = {cx, y - kHalf};
            v2 = {cx - kHalf, y + kHalf};
            v3 = {cx + kHalf, y + kHalf};
            break;
        case Direction::Down:
            v1 = {cx, y + size + kHalf};
            v2 = {cx + kHalf, y + size - kHalf};
            v3 = {cx - kHalf, y + size - kHalf};
            break;
        case Direction::Left:
            v1 = {x - kHalf, cy};
            v2 = {x + kHalf, cy + kHalf};
            v3 = {x + kHalf, cy - kHalf};
            break;
        case Direction::Right:
            v1 = {x + size + kHalf, cy};
            v2 = {x + size - kHalf, cy - kHalf};
            v3 = {x + size - kHalf, cy + kHalf};
            break;
    }
    DrawTriangle(v1, v2, v3, kExitBackground);
}

void TileRenderer::drawText(const std::string& text, int column, int row, Color color) const {
    const Vector2 position{static_cast<float>(column * kTileSize),
                           static_cast<float>(row * kTileSize)};
    DrawTextEx(font_, text.c_str(), position, static_cast<float>(font_.baseSize), 0, color);
}
