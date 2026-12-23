#pragma once

#include "raylib.h"
#include "sim/Level.h"
#include "world/Dungeon.h"

#include <string>

// How a tile looks: one character on a colored square, as in the Java version.
struct Glyph {
    int codepoint;
    Color text;
    Color background;
    const char* description;
};

Glyph glyphFor(Tile tile);
Glyph floorGlyphFor(const TileContents& contents, bool visited, bool isExit);
Color environmentBackground(int environment);
Glyph adventurerGlyph();

// Draws tiles and text on a grid of kTileSize squares. The raylib window must
// be open for the renderer's whole lifetime.
class TileRenderer {
public:
    static constexpr int kTileSize = 16;

    TileRenderer();
    ~TileRenderer();
    TileRenderer(const TileRenderer&) = delete;
    TileRenderer& operator=(const TileRenderer&) = delete;

    // Column and row are screen positions measured in tiles.
    void drawGlyph(const Glyph& glyph, int column, int row) const;
    void drawGoldPip(int column, int row) const;
    void drawOneWayMarker(int column, int row, Direction direction) const;
    void drawText(const std::string& text, int column, int row, Color color) const;

private:
    Font font_;
    bool ownsFont_ = false;
};
