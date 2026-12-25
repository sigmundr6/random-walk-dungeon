#pragma once

#include "raylib.h"
#include "sim/Level.h"

namespace Icons {

void drawMonster(float cx, float cy, float size);
void drawPotion(float cx, float cy, float size);
void drawCoin(float cx, float cy, float size);
void drawRepeat(float cx, float cy, float size, Color color);
void drawDoor(float cx, float cy, float width, float height);
void drawShop(float cx, float cy, float size, bool soldOut = false);
void drawAdventurer(float cx, float cy, float tileSize);

// Draws an orange one-way arrow on the named edge of the tile at (x, y).
// offsetAlongEdge shifts the arrow along the edge to clear a cost pill.
void drawOneWayArrow(float x, float y, float tileSize, Direction direction,
                     float offsetAlongEdge = 0.0f);

}  // namespace Icons
