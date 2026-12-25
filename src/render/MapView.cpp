#include "render/MapView.h"

#include "render/Icons.h"
#include "render/Text.h"
#include "render/Theme.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace {

enum class ChipKind { Monster, Potion, Gold, Hazard, Spring };

struct Chip {
    ChipKind kind;
    std::string label;
    Color textColor;
};

Direction opposite(Direction d) {
    switch (d) {
        case Direction::Up: return Direction::Down;
        case Direction::Down: return Direction::Up;
        case Direction::Left: return Direction::Right;
        case Direction::Right: return Direction::Left;
    }
    return d;
}

std::string formatSigned(int value) {
    return value > 0 ? "+" + std::to_string(value) : std::to_string(value);
}

void drawChipIcon(ChipKind kind, float cx, float cy, float size) {
    switch (kind) {
        case ChipKind::Monster: Icons::drawMonster(cx, cy, size); break;
        case ChipKind::Potion: Icons::drawPotion(cx, cy, size); break;
        case ChipKind::Gold: Icons::drawCoin(cx, cy, size); break;
        case ChipKind::Hazard: Icons::drawRepeat(cx, cy, size, Theme::kHazardIcon); break;
        case ChipKind::Spring: Icons::drawRepeat(cx, cy, size, Theme::kSpringIcon); break;
    }
}

void drawCostPill(int cx, int cy, int cost, int tileSize, bool bright, const Text& text) {
    const std::string label = std::to_string(cost);
    constexpr int kFontSize = 12;
    const int textW = text.measureWidth(label.c_str(), kFontSize);
    const int pillH = tileSize >= 48 ? 16 : (tileSize >= 32 ? 14 : 13);
    const int pillW = std::max(pillH, textW + 8);

    const Rectangle pill{static_cast<float>(cx - pillW / 2), static_cast<float>(cy - pillH / 2),
                         static_cast<float>(pillW), static_cast<float>(pillH)};
    const Color bg = bright ? Theme::kPillBg : Theme::kPillDimBg;
    const Color border = bright ? Theme::kPillBorder : Theme::kPillDimBorder;
    const Color fg = bright ? Theme::kPillText : Theme::kPillDimText;

    DrawRectangleRounded(pill, 0.55f, 4, bg);
    DrawRectangleRoundedLinesEx(pill, 0.55f, 4, 1.0f, border);
    text.drawCenteredDigits(label.c_str(), cx, cy, kFontSize, fg);
}

bool edgeHasPill(Position from, Position playerPos, std::optional<Position> hoveredTile,
                 int tileSize) {
    if (tileSize < 24) return false;
    return from == playerPos || (hoveredTile.has_value() && from == *hoveredTile);
}

}  // namespace

Position CameraTransform::screenToTile(Vector2 screenPos) const {
    const float fx = (screenPos.x - static_cast<float>(originX)) / static_cast<float>(tileSize);
    const float fy = (screenPos.y - static_cast<float>(originY)) / static_cast<float>(tileSize);
    return {static_cast<int>(std::floor(fx)), static_cast<int>(std::floor(fy))};
}

Rectangle CameraTransform::visibleTileBounds(Rectangle mapRect) const {
    const float size = static_cast<float>(tileSize);
    return {(mapRect.x - static_cast<float>(originX)) / size,
            (mapRect.y - static_cast<float>(originY)) / size, mapRect.width / size,
            mapRect.height / size};
}

int MapView::overviewTileSize(Rectangle mapRect, const Dungeon& dungeon) {
    const int fitX = static_cast<int>(mapRect.width) / std::max(1, dungeon.width());
    const int fitY = static_cast<int>(mapRect.height) / std::max(1, dungeon.height());
    return std::max(kMinOverviewTileSize, std::min(fitX, fitY));
}

int MapView::tileSize(Rectangle mapRect, const Dungeon& dungeon) const {
    if (overview_) return overviewTileSize(mapRect, dungeon);
    return kZoomLevels[static_cast<std::size_t>(zoomIndex_)];
}

void MapView::centerOn(Position pos) {
    camCenterTile_ = {static_cast<float>(pos.x) + 0.5f, static_cast<float>(pos.y) + 0.5f};
}

void MapView::clampCenter(Rectangle mapRect, const Dungeon& dungeon, int size) {
    const float fSize = static_cast<float>(size);
    const float mapW = static_cast<float>(dungeon.width());
    const float mapH = static_cast<float>(dungeon.height());
    const float halfViewW = (mapRect.width * 0.5f) / fSize;
    const float halfViewH = (mapRect.height * 0.5f) / fSize;

    if (mapW * fSize <= mapRect.width) {
        camCenterTile_.x = mapW * 0.5f;
    } else {
        camCenterTile_.x = std::clamp(camCenterTile_.x, halfViewW, mapW - halfViewW);
    }

    if (mapH * fSize <= mapRect.height) {
        camCenterTile_.y = mapH * 0.5f;
    } else {
        camCenterTile_.y = std::clamp(camCenterTile_.y, halfViewH, mapH - halfViewH);
    }
}

void MapView::panByPixels(float dx, float dy, Rectangle mapRect, const Dungeon& dungeon) {
    const int size = tileSize(mapRect, dungeon);
    const float fSize = static_cast<float>(size);
    camCenterTile_.x -= dx / fSize;
    camCenterTile_.y -= dy / fSize;
    clampCenter(mapRect, dungeon, size);
}

void MapView::panToTile(float tileX, float tileY, Rectangle mapRect, const Dungeon& dungeon) {
    camCenterTile_ = {tileX, tileY};
    clampCenter(mapRect, dungeon, tileSize(mapRect, dungeon));
}

void MapView::zoomStep(float wheelDelta, Rectangle mapRect, const Dungeon& dungeon,
                       Position playerPos) {
    if (wheelDelta == 0.0f) return;

    const int current = tileSize(mapRect, dungeon);
    if (overview_) {
        overview_ = false;
        if (wheelDelta > 0.0f) {
            zoomIndex_ = static_cast<int>(kZoomLevels.size()) - 1;
            for (std::size_t i = 0; i < kZoomLevels.size(); ++i) {
                if (kZoomLevels[i] > current) {
                    zoomIndex_ = static_cast<int>(i);
                    break;
                }
            }
        } else {
            zoomIndex_ = 0;
            for (int i = static_cast<int>(kZoomLevels.size()) - 1; i >= 0; --i) {
                if (kZoomLevels[static_cast<std::size_t>(i)] < current) {
                    zoomIndex_ = i;
                    break;
                }
            }
        }
    } else if (wheelDelta > 0.0f) {
        zoomIndex_ = std::min(zoomIndex_ + 1, static_cast<int>(kZoomLevels.size()) - 1);
    } else {
        zoomIndex_ = std::max(zoomIndex_ - 1, 0);
    }

    centerOn(playerPos);
}

void MapView::toggleOverview(Rectangle mapRect, const Dungeon& dungeon, Position playerPos) {
    overview_ = !overview_;
    centerOn(playerPos);
    clampCenter(mapRect, dungeon, tileSize(mapRect, dungeon));
}

void MapView::toggleAllCosts(Position playerPos) {
    showAllCosts_ = !showAllCosts_;
    if (!showAllCosts_) return;
    overview_ = false;
    zoomIndex_ = static_cast<int>(kZoomLevels.size()) - 1;
    centerOn(playerPos);
}

CameraTransform MapView::camera(Rectangle mapRect, const Dungeon& dungeon) const {
    const int size = tileSize(mapRect, dungeon);
    const int mapPixelW = dungeon.width() * size;
    const int mapPixelH = dungeon.height() * size;
    const int viewX = static_cast<int>(mapRect.x);
    const int viewY = static_cast<int>(mapRect.y);
    const int viewW = static_cast<int>(mapRect.width);
    const int viewH = static_cast<int>(mapRect.height);

    int originX = 0;
    if (mapPixelW <= viewW) {
        originX = viewX + (viewW - mapPixelW) / 2;
    } else {
        const float desired =
            static_cast<float>(viewX + viewW / 2) - camCenterTile_.x * static_cast<float>(size);
        originX = std::clamp(static_cast<int>(std::lround(desired)), viewX + viewW - mapPixelW,
                             viewX);
    }

    int originY = 0;
    if (mapPixelH <= viewH) {
        originY = viewY + (viewH - mapPixelH) / 2;
    } else {
        const float desired =
            static_cast<float>(viewY + viewH / 2) - camCenterTile_.y * static_cast<float>(size);
        originY = std::clamp(static_cast<int>(std::lround(desired)), viewY + viewH - mapPixelH,
                             viewY);
    }

    return {size, originX, originY};
}

void MapView::drawChips(const Rectangle& interior, const TileContents& contents, bool visited,
                        int size, const Text& text) const {
    std::array<Chip, 3> chips;
    int count = 0;

    if (!visited && contents.encounter < 0) {
        chips[static_cast<std::size_t>(count++)] = {
            ChipKind::Monster, formatSigned(contents.encounter), Theme::kMonsterText};
    } else if (!visited && contents.encounter > 0) {
        chips[static_cast<std::size_t>(count++)] = {
            ChipKind::Potion, formatSigned(contents.encounter), Theme::kPotionText};
    }
    if (!visited && contents.gold > 0) {
        chips[static_cast<std::size_t>(count++)] = {
            ChipKind::Gold, std::to_string(contents.gold), Theme::kGoldText};
    }
    if (contents.environment < 0) {
        chips[static_cast<std::size_t>(count++)] = {
            ChipKind::Hazard, formatSigned(contents.environment), Theme::kMonsterText};
    } else if (contents.environment > 0) {
        chips[static_cast<std::size_t>(count++)] = {
            ChipKind::Spring, formatSigned(contents.environment), Theme::kPotionText};
    }
    if (count == 0) return;

    int fontSize = 12;
    float iconSize = 10.0f;
    int gap = 2;
    int rowStep = 14;
    bool showIcons = true;

    if (size >= 64) {
        if (count == 1) {
            // Slightly smaller while travel costs share the tile.
            fontSize = showAllCosts_ ? 16 : 20;
            iconSize = showAllCosts_ ? 13.0f : 16.0f;
            gap = showAllCosts_ ? 2 : 4;
        } else if (count == 2) {
            fontSize = showAllCosts_ ? 14 : 18;
            iconSize = showAllCosts_ ? 12.0f : 14.0f;
            gap = 3;
            rowStep = showAllCosts_ ? 16 : 22;
        } else {
            fontSize = showAllCosts_ ? 12 : 14;
            iconSize = showAllCosts_ ? 10.0f : 12.0f;
            gap = 3;
            rowStep = showAllCosts_ ? 12 : 18;
        }
    } else if (size >= 48) {
        if (count == 1) {
            fontSize = 18;
            iconSize = 14.0f;
            gap = 3;
        } else if (count == 2) {
            fontSize = 14;
            iconSize = 12.0f;
            gap = 2;
            rowStep = 17;
        } else {
            fontSize = 12;
            iconSize = 11.0f;
            gap = 2;
            rowStep = 13;
        }
    } else {
        // 32 px: three icon+number rows cannot stay legible, so drop icons in that case.
        if (count == 1) {
            fontSize = 14;
            iconSize = 10.0f;
            gap = 2;
        } else if (count == 2) {
            fontSize = 12;
            iconSize = 9.0f;
            gap = 2;
            rowStep = 13;
        } else {
            fontSize = 12;
            iconSize = 0.0f;
            gap = 0;
            rowStep = 10;
            showIcons = false;
        }
    }

    const int cx = static_cast<int>(interior.x + interior.width * 0.5f);
    const int cy = static_cast<int>(interior.y + interior.height * 0.5f);
    const int startY = cy - ((count - 1) * rowStep) / 2;
    const int maxRowW = static_cast<int>(interior.width) - 2;
    const int digitOffsetY = text.digitCenterOffsetY(fontSize);

    for (int i = 0; i < count; ++i) {
        const Chip& chip = chips[static_cast<std::size_t>(i)];
        const int rowCy = startY + i * rowStep;
        const int textW = text.measureWidth(chip.label.c_str(), fontSize);
        const bool drawIcon = showIcons && (static_cast<int>(std::ceil(iconSize)) + gap + textW <= maxRowW);

        if (drawIcon) {
            const int totalW = static_cast<int>(std::ceil(iconSize)) + gap + textW;
            const int leftX = cx - totalW / 2;
            drawChipIcon(chip.kind, static_cast<float>(leftX) + iconSize * 0.5f,
                         static_cast<float>(rowCy), iconSize);
            text.drawOutlined(chip.label.c_str(), leftX + static_cast<int>(std::ceil(iconSize)) + gap,
                              rowCy - digitOffsetY, fontSize, chip.textColor, Theme::kTextShadow);
        } else {
            text.drawCenteredDigitsOutlined(chip.label.c_str(), cx, rowCy, fontSize, chip.textColor,
                                            Theme::kTextShadow);
        }
    }
}

void MapView::drawCompactValue(const Rectangle& interior, const TileContents& contents,
                               bool visited, int size, const Text& text) const {
    if (visited) return;

    const bool hasEncounter = contents.encounter != 0;
    const bool hasGold = contents.gold > 0;
    if (!hasEncounter && !hasGold) return;

    const Color color = contents.encounter < 0   ? Theme::kCompactMonster
                        : contents.encounter > 0 ? Theme::kCompactPotion
                                                 : Theme::kCompactGold;

    if (size < 12) {
        const int sq = std::max(3, size / 2);
        const int cx = static_cast<int>(interior.x + interior.width * 0.5f);
        const int cy = static_cast<int>(interior.y + interior.height * 0.5f);
        DrawRectangle(cx - sq / 2, cy - sq / 2, sq, sq, color);
        if (hasEncounter && hasGold) {
            const int pip = std::max(2, size / 4);
            DrawRectangle(static_cast<int>(interior.x + interior.width) - pip,
                          static_cast<int>(interior.y), pip, pip, Theme::kGoldIcon);
        }
        return;
    }

    std::string label;
    if (hasEncounter) {
        label = size >= 24 ? formatSigned(contents.encounter)
                           : std::to_string(std::abs(contents.encounter));
    } else {
        label = std::to_string(contents.gold);
    }

    const int fontSize = size >= 24 ? 14 : 12;
    const int cx = static_cast<int>(interior.x + interior.width * 0.5f);
    const int cy = static_cast<int>(interior.y + interior.height * 0.5f);
    text.drawCenteredDigitsOutlined(label.c_str(), cx, cy, fontSize, color, Theme::kTextShadow);

    if (hasEncounter && hasGold) {
        const int pip = std::max(3, size / 4);
        const int px = static_cast<int>(interior.x + interior.width) - pip;
        const int py = static_cast<int>(interior.y);
        DrawRectangle(px - 1, py, pip + 1, pip + 1, Theme::kTextShadow);
        DrawRectangle(px, py, pip, pip, Theme::kGoldIcon);
    }
}

void MapView::drawEdgeCostsForTile(const CameraTransform& cam, const Level& level, Position pos,
                                   bool bright, const Text& text) const {
    const int size = cam.tileSize;
    const Rectangle r = cam.tileRect(pos);
    const int x = static_cast<int>(r.x);
    const int y = static_cast<int>(r.y);
    const int cx = x + size / 2;
    const int cy = y + size / 2;

    for (const Direction d : kAllDirections) {
        const int cost = level.travelTime(pos, d);
        if (cost == kImpassable) continue;
        int px = cx;
        int py = cy;
        switch (d) {
            case Direction::Up: py = y; break;
            case Direction::Down: py = y + size; break;
            case Direction::Left: px = x; break;
            case Direction::Right: px = x + size; break;
        }
        drawCostPill(px, py, cost, size, bright, text);
    }
}

void MapView::drawAllCostsForTile(const CameraTransform& cam, const Level& level, Position pos,
                                  Position playerPos, std::optional<Position> hoveredTile,
                                  const Text& text) const {
    if (edgeHasPill(pos, playerPos, hoveredTile, cam.tileSize)) return;

    const int size = cam.tileSize;
    const Rectangle r = cam.tileRect(pos);
    const int x = static_cast<int>(r.x);
    const int y = static_cast<int>(r.y);
    const int cx = x + (size - 1) / 2;
    const int cy = y + (size - 1) / 2;

    for (const Direction d : kAllDirections) {
        const int cost = level.travelTime(pos, d);
        if (cost == kImpassable) continue;
        const Position next = neighbor(pos, d);
        if (edgeHasPill(next, playerPos, hoveredTile, size)) continue;

        const std::string label = std::to_string(cost);
        int tx = cx;
        int ty = cy;
        switch (d) {
            case Direction::Up:
                ty = y + 8;
                break;
            case Direction::Down:
                ty = y + size - 9;
                break;
            case Direction::Left:
                tx = x + 7;
                break;
            case Direction::Right:
                tx = x + size - 8;
                break;
        }
        text.drawCenteredDigitsOutlined(label.c_str(), tx, ty, 12, Theme::kAllCostsText,
                                        Theme::kTextShadow);
    }
}

void MapView::draw(Rectangle mapRect, const Level& level, const State& state,
                   std::optional<Position> hoveredTile, const Text& text) const {
    const Dungeon& dungeon = level.dungeon();
    const CameraTransform cam = camera(mapRect, dungeon);
    const int size = cam.tileSize;

    const int clipX = static_cast<int>(mapRect.x);
    const int clipY = static_cast<int>(mapRect.y);
    const int clipW = static_cast<int>(mapRect.width);
    const int clipH = static_cast<int>(mapRect.height);

    BeginScissorMode(clipX, clipY, clipW, clipH);
    DrawRectangleRec(mapRect, Theme::kNothing);

    const int mapPixelW = dungeon.width() * size;
    const int mapPixelH = dungeon.height() * size;
    DrawRectangle(cam.originX, cam.originY, mapPixelW, mapPixelH, Theme::kTileGap);

    const int minCol = std::max(0, (clipX - cam.originX) / size - 1);
    const int maxCol = std::min(dungeon.width() - 1, (clipX + clipW - cam.originX) / size + 1);
    const int minRow = std::max(0, (clipY - cam.originY) / size - 1);
    const int maxRow = std::min(dungeon.height() - 1, (clipY + clipH - cam.originY) / size + 1);

    const Position playerPos = state.position;
    const Position exitPos = level.exit();

    // Pass 1: flat tiles, exit artwork, and value chips/numbers.
    for (int row = minRow; row <= maxRow; ++row) {
        for (int col = minCol; col <= maxCol; ++col) {
            const Position pos{col, row};
            const Tile tile = dungeon.at(pos);
            const Rectangle interior{static_cast<float>(cam.originX + col * size),
                                     static_cast<float>(cam.originY + row * size),
                                     static_cast<float>(size - 1), static_cast<float>(size - 1)};

            if (tile == Tile::Nothing) {
                DrawRectangleRec(interior, Theme::kNothing);
                continue;
            }
            if (tile == Tile::Wall) {
                DrawRectangleRec(interior, Theme::kWall);
                continue;
            }

            if (pos == exitPos) {
                DrawRectangleRec(interior, Theme::kExit);
                const float cx = interior.x + interior.width * 0.5f;
                const float cy = interior.y + interior.height * 0.5f;
                if (size >= 48) {
                    const float doorW = interior.width * 0.40f;
                    const float doorH = interior.height * 0.52f;
                    Icons::drawDoor(cx, interior.y + interior.height * 0.37f, doorW, doorH);
                    text.drawCenteredDigits("EXIT", static_cast<int>(cx),
                                            static_cast<int>(interior.y + interior.height * 0.80f),
                                            12, Theme::kExitDark);
                } else {
                    Icons::drawDoor(cx, cy, interior.width * 0.46f, interior.height * 0.62f);
                }
                continue;
            }

            const int shopIdx = level.shopAt(pos);
            if (shopIdx >= 0) {
                const Shop& shop = level.shops()[static_cast<std::size_t>(shopIdx)];
                bool soldOut = true;
                for (int i = 0; i < kShopItems; ++i) {
                    const int bought =
                        state.purchases[static_cast<std::size_t>(shopIdx * kShopItems + i)];
                    if (bought < shop.offers[static_cast<std::size_t>(i)].stock) {
                        soldOut = false;
                        break;
                    }
                }
                DrawRectangleRec(interior, soldOut ? Theme::kShopSoldOut : Theme::kShop);
                if (pos == playerPos) continue;
                const float cx = interior.x + interior.width * 0.5f;
                const float cy = interior.y + interior.height * 0.5f;
                if (size >= 48) {
                    Icons::drawShop(cx, interior.y + interior.height * 0.39f,
                                    interior.width * 0.54f, soldOut);
                    text.drawCenteredDigits("SHOP", static_cast<int>(cx),
                                            static_cast<int>(interior.y + interior.height * 0.81f),
                                            12, soldOut ? Theme::kShopTextDim : Theme::kShopText);
                } else if (size >= 12) {
                    Icons::drawShop(cx, cy, interior.width * 0.72f, soldOut);
                } else {
                    const float stripeH = std::max(2.0f, interior.height * 0.32f);
                    DrawRectangleRec({interior.x, interior.y, interior.width, stripeH},
                                     soldOut ? Theme::kShopAwningDim : Theme::kShopAwning);
                }
                continue;
            }

            const TileContents& contents = level.contents(pos);
            const Color bg = contents.environment < 0   ? Theme::kHazard
                             : contents.environment > 0 ? Theme::kSpring
                                                        : Theme::kFloor;
            DrawRectangleRec(interior, bg);

            if (pos == playerPos) continue;

            const bool visited = state.visited[level.index(pos)];
            if (size >= 32) {
                drawChips(interior, contents, visited, size, text);
            } else {
                drawCompactValue(interior, contents, visited, size, text);
            }
        }
    }

    // Pass 2: optional all-passage muted costs.
    if (showAllCosts_ && size == kZoomLevels.back()) {
        for (int row = minRow; row <= maxRow; ++row) {
            for (int col = minCol; col <= maxCol; ++col) {
                const Position pos{col, row};
                if (!dungeon.isWalkable(pos)) continue;
                drawAllCostsForTile(cam, level, pos, playerPos, hoveredTile, text);
            }
        }
    }

    // Pass 3: adventurer (before edge pills so move costs remain completely unobstructed).
    {
        const Rectangle playerRect = cam.tileRect(playerPos);
        Icons::drawAdventurer(playerRect.x + static_cast<float>(size - 1) * 0.5f,
                              playerRect.y + static_cast<float>(size - 1) * 0.5f,
                              static_cast<float>(size));
    }

    // Pass 4: one-way arrows. They sit near the end of the edge so they cover
    // neither the values in the middle of a tile nor the cost pills.
    for (int row = minRow; row <= maxRow; ++row) {
        for (int col = minCol; col <= maxCol; ++col) {
            const Position pos{col, row};
            if (!dungeon.isWalkable(pos)) continue;
            const Rectangle r = cam.tileRect(pos);
            for (const Direction d : kAllDirections) {
                const Position next = neighbor(pos, d);
                if (!dungeon.isWalkable(next)) continue;
                if (level.travelTime(pos, d) != kImpassable &&
                    level.travelTime(next, opposite(d)) == kImpassable) {
                    const float shift = size >= 24 ? static_cast<float>(size) * 0.34f : 0.0f;
                    Icons::drawOneWayArrow(r.x, r.y, static_cast<float>(size), d, shift);
                }
            }
        }
    }

    // Pass 5: hover outline on floor tiles.
    if (hoveredTile && dungeon.isWalkable(*hoveredTile)) {
        const Rectangle r = cam.tileRect(*hoveredTile);
        const Rectangle outline{r.x, r.y, static_cast<float>(size - 1),
                                static_cast<float>(size - 1)};
        DrawRectangleLinesEx(outline, size >= 24 ? 2.0f : 1.0f, Theme::kHoverOutline);
    }

    // Pass 6: edge cost pills (dim hover pills first so bright adventurer pills win shared edges).
    if (size >= 24) {
        if (hoveredTile && dungeon.isWalkable(*hoveredTile) && *hoveredTile != playerPos) {
            drawEdgeCostsForTile(cam, level, *hoveredTile, false, text);
        }
        drawEdgeCostsForTile(cam, level, playerPos, true, text);
    }

    EndScissorMode();
}
