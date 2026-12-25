#include "render/Hud.h"

#include "render/Icons.h"
#include "render/Text.h"
#include "render/Theme.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace {

constexpr int kPadX = 14;
constexpr int kMinimapTop = 186;
constexpr int kMinimapMaxH = 180;
constexpr int kControlsHeight = 102;
constexpr int kSeedBandHeight = 28;

std::string formatSigned(int value) {
    return value > 0 ? "+" + std::to_string(value) : std::to_string(value);
}

std::string formatCostWord(int cost) {
    return cost == kImpassable ? "closed" : std::to_string(cost);
}

std::string formatLastMove(const LastMove& m) {
    if (m.boughtItem) {
        const char* what = *m.boughtItem == ShopItem::Time ? "time" : "HP";
        return "Bought " + std::to_string(m.boughtAmount) + " " + what + " for " +
               std::to_string(m.goldSpent) + " gold";
    }
    std::string result = std::to_string(m.timeSpent) + " time";
    if (m.healthDelta != 0) result += ", " + formatSigned(m.healthDelta) + " HP";
    if (m.goldGained != 0) result += ", +" + std::to_string(m.goldGained) + " gold";
    return result;
}

bool isShopSoldOut(const Level& level, const State& state, int shopIdx) {
    if (shopIdx < 0 || static_cast<std::size_t>(shopIdx) >= level.shops().size()) return true;
    const Shop& shop = level.shops()[static_cast<std::size_t>(shopIdx)];
    for (int i = 0; i < kShopItems; ++i) {
        const int bought = state.purchases[static_cast<std::size_t>(shopIdx * kShopItems + i)];
        if (bought < shop.offers[static_cast<std::size_t>(i)].stock) return false;
    }
    return true;
}

const char* shopItemUnit(ShopItem item) { return item == ShopItem::Time ? "time" : "HP"; }

std::string formatShopTooltipLine(const Level& level, const State& state, int shopIdx,
                                  ShopItem item) {
    const int itemIdx = static_cast<int>(item);
    const ShopOffer& offer =
        level.shops()[static_cast<std::size_t>(shopIdx)].offers[static_cast<std::size_t>(itemIdx)];
    const int bought = state.purchases[static_cast<std::size_t>(shopIdx * kShopItems + itemIdx)];
    const int left = offer.stock - bought;
    if (left <= 0) {
        if (offer.amount > 0) {
            return "+" + std::to_string(offer.amount) + " " + shopItemUnit(item) + ": sold out";
        }
        return std::string(item == ShopItem::Time ? "Time" : "HP") + ": sold out";
    }
    const int price = level.nextPrice(state, shopIdx, item);
    return "+" + std::to_string(offer.amount) + " " + shopItemUnit(item) + ": " +
           std::to_string(price) + " gold (" + std::to_string(left) + " left)";
}

std::string shopDisabledReason(const Level& level, const State& state, int shopIdx, ShopItem item) {
    const int itemIdx = static_cast<int>(item);
    const ShopOffer& offer =
        level.shops()[static_cast<std::size_t>(shopIdx)].offers[static_cast<std::size_t>(itemIdx)];
    const int bought = state.purchases[static_cast<std::size_t>(shopIdx * kShopItems + itemIdx)];
    if (bought >= offer.stock) return "sold out";
    const int price = level.nextPrice(state, shopIdx, item);
    if (state.gold < price) {
        return "need " + std::to_string(price - state.gold) + " more gold";
    }
    return {};
}

std::optional<Direction> adjacentDirection(Position from, Position to) {
    const int dx = to.x - from.x;
    const int dy = to.y - from.y;
    if (dx == 0 && dy == -1) return Direction::Up;
    if (dx == 0 && dy == 1) return Direction::Down;
    if (dx == -1 && dy == 0) return Direction::Left;
    if (dx == 1 && dy == 0) return Direction::Right;
    return std::nullopt;
}

struct TooltipLine {
    std::string text;
    Color color;
    int size = 14;
};

}  // namespace

Rectangle Hud::minimapRect(Rectangle panelRect, const Dungeon& dungeon) const {
    const float maxW = panelRect.width - static_cast<float>(kPadX * 2);
    const float mapW = static_cast<float>(std::max(1, dungeon.width()));
    const float mapH = static_cast<float>(std::max(1, dungeon.height()));

    float scale = std::min(maxW / mapW, static_cast<float>(kMinimapMaxH) / mapH);
    if (scale >= 1.0f) scale = std::floor(scale);

    const float mmW = std::floor(mapW * scale);
    const float mmH = std::floor(mapH * scale);
    const float x = panelRect.x + std::floor((panelRect.width - mmW) * 0.5f);
    return {x, static_cast<float>(kMinimapTop), mmW, mmH};
}

ShopBarLayout Hud::shopBarLayout(Rectangle mapRect) const {
    constexpr float kOuterPad = 8.0f;
    constexpr float kBottomMargin = 12.0f;
    constexpr float kGap = 10.0f;
    constexpr float kBtnH = 44.0f;
    constexpr float kDesiredBarW = 640.0f;

    const float maxBarW = std::max(240.0f, mapRect.width - 24.0f);
    const float barW = std::min(kDesiredBarW, maxBarW);
    const float barH = kBtnH + kOuterPad * 2.0f;
    const float barX = std::floor(mapRect.x + (mapRect.width - barW) * 0.5f);
    const float barY = std::floor(mapRect.y + mapRect.height - barH - kBottomMargin);

    const float btnW = std::floor((barW - kOuterPad * 2.0f - kGap) * 0.5f);
    ShopBarLayout layout;
    layout.barRect = {barX, barY, barW, barH};
    layout.buttons[0] = {barX + kOuterPad, barY + kOuterPad, btnW, kBtnH};
    layout.buttons[1] = {barX + kOuterPad + btnW + kGap, barY + kOuterPad, btnW, kBtnH};
    return layout;
}

void Hud::drawBar(int x, int y, int width, const char* label, int value, int maximum,
                  Color healthy, const Text& text, std::optional<Color> overfill) const {
    const std::string numbers = std::to_string(value) + " / " + std::to_string(maximum);
    const float fraction = maximum > 0 ? static_cast<float>(value) / static_cast<float>(maximum)
                                       : 0.0f;
    const Color fill = Theme::barColorForFraction(fraction, healthy);

    text.draw(label, x, y, 14, Theme::kTextPrimary);
    const int numW = text.measureWidth(numbers.c_str(), 14);
    text.draw(numbers.c_str(), x + width - numW, y, 14, Theme::kTextPrimary);

    const int barY = y + 18;
    constexpr int kBarH = 11;
    const Rectangle track{static_cast<float>(x), static_cast<float>(barY),
                          static_cast<float>(width), static_cast<float>(kBarH)};
    DrawRectangleRounded(track, 0.45f, 4, Theme::kBarTrack);

    const float clamped = std::clamp(fraction, 0.0f, 1.0f);
    if (clamped > 0.0f) {
        const float fillW = std::max(3.0f, static_cast<float>(width) * clamped);
        const Rectangle bar{static_cast<float>(x), static_cast<float>(barY), fillW,
                            static_cast<float>(kBarH)};
        DrawRectangleRounded(bar, 0.45f, 4, fill);
        if (overfill && value > maximum && maximum > 0) {
            const float extraFraction =
                static_cast<float>(value - maximum) / static_cast<float>(value);
            const float extraW = std::clamp(static_cast<float>(width) * extraFraction, 4.0f,
                                            static_cast<float>(width));
            const Rectangle overBar{static_cast<float>(x + width) - extraW,
                                    static_cast<float>(barY), extraW,
                                    static_cast<float>(kBarH)};
            DrawRectangleRounded(overBar, 0.45f, 4, *overfill);
        }
    }
}

void Hud::drawMinimap(Rectangle rect, Rectangle mapRect, const Level& level, const State& state,
                      const CameraTransform& cam) const {
    const Dungeon& dungeon = level.dungeon();
    const float scaleX = rect.width / static_cast<float>(std::max(1, dungeon.width()));
    const float scaleY = rect.height / static_cast<float>(std::max(1, dungeon.height()));

    DrawRectangle(static_cast<int>(rect.x) - 1, static_cast<int>(rect.y) - 1,
                  static_cast<int>(rect.width) + 2, static_cast<int>(rect.height) + 2,
                  Theme::kMinimapBorder);
    DrawRectangleRec(rect, Theme::kMinimapBg);

    const Position exitPos = level.exit();
    for (int row = 0; row < dungeon.height(); ++row) {
        for (int col = 0; col < dungeon.width(); ++col) {
            const Position pos{col, row};
            const Tile tile = dungeon.at(pos);
            if (tile == Tile::Nothing) continue;

            const float px = rect.x + static_cast<float>(col) * scaleX;
            const float py = rect.y + static_cast<float>(row) * scaleY;
            const float pw = std::max(1.0f, scaleX);
            const float ph = std::max(1.0f, scaleY);

            if (tile == Tile::Wall) {
                DrawRectangleRec({px, py, pw, ph}, Theme::kMinimapWall);
                continue;
            }

            if (pos == exitPos) {
                DrawRectangleRec({px, py, pw, ph}, Theme::kExit);
                continue;
            }

            const TileContents& c = level.contents(pos);
            const Color bg = c.environment < 0   ? Theme::kHazard
                             : c.environment > 0 ? Theme::kSpring
                                                 : Theme::kMinimapFloor;
            DrawRectangleRec({px, py, pw, ph}, bg);

            if (!state.visited[level.index(pos)]) {
                if (c.encounter < 0) {
                    DrawRectangleRec({px, py, pw, ph}, Theme::kMonsterIcon);
                } else if (c.gold > 0) {
                    DrawRectangleRec({px, py, pw, ph}, Theme::kGoldIcon);
                }
            }
        }
    }

    // Shops are few and worth planning around, so their markers are larger than a tile.
    for (std::size_t i = 0; i < level.shops().size(); ++i) {
        const Position pos = level.shops()[i].position;
        const float side = std::max(6.0f, scaleX);
        const float cx = rect.x + (static_cast<float>(pos.x) + 0.5f) * scaleX;
        const float cy = rect.y + (static_cast<float>(pos.y) + 0.5f) * scaleY;
        DrawRectangleRec({cx - side * 0.5f - 1.0f, cy - side * 0.5f - 1.0f, side + 2.0f, side + 2.0f},
                         Theme::kMinimapBg);
        DrawRectangleRec({cx - side * 0.5f, cy - side * 0.5f, side, side},
                         isShopSoldOut(level, state, static_cast<int>(i)) ? Theme::kShopSoldOut
                                                                          : Theme::kShopMinimap);
    }

    // Adventurer marker slightly larger than a single minimap tile so it is easy to spot.
    const float playerCx = rect.x + (static_cast<float>(state.position.x) + 0.5f) * scaleX;
    const float playerCy = rect.y + (static_cast<float>(state.position.y) + 0.5f) * scaleY;
    DrawCircleV({playerCx, playerCy}, std::max(2.5f, scaleX * 0.9f), Theme::kPlayerOutline);
    DrawCircleV({playerCx, playerCy}, std::max(1.6f, scaleX * 0.6f), Theme::kPlayerFill);

    // Current view rectangle derived from the same CameraTransform used by the map.
    const Rectangle viewTiles = cam.visibleTileBounds(mapRect);
    const float vx1 = std::clamp(viewTiles.x, 0.0f, static_cast<float>(dungeon.width()));
    const float vy1 = std::clamp(viewTiles.y, 0.0f, static_cast<float>(dungeon.height()));
    const float vx2 =
        std::clamp(viewTiles.x + viewTiles.width, 0.0f, static_cast<float>(dungeon.width()));
    const float vy2 =
        std::clamp(viewTiles.y + viewTiles.height, 0.0f, static_cast<float>(dungeon.height()));
    const Rectangle viewRect{rect.x + vx1 * scaleX, rect.y + vy1 * scaleY,
                             std::max(2.0f, (vx2 - vx1) * scaleX),
                             std::max(2.0f, (vy2 - vy1) * scaleY)};
    DrawRectangleLinesEx(viewRect, 1.0f, Theme::kMinimapView);
}

void Hud::drawLegend(int x, int y, int width, int availableHeight, const Text& text) const {
    const int headerH = availableHeight >= 20 + 10 * 22 ? 20 : 18;
    const bool roomForAll = availableHeight >= 20 + 10 * 22;
    const int itemCount = roomForAll ? 10 : 8;
    const int rowH = roomForAll ? 22 : (availableHeight >= headerH + 8 * 20 ? 20 : 17);
    const int needed = headerH + itemCount * rowH;
    // Drop the legend first when vertical space gets tight so nothing overlaps.
    if (availableHeight < needed) return;

    text.draw("Legend", x, y, 14, Theme::kTextPrimary);
    int rowY = y + headerH;
    const int iconCx = x + 9;
    const int labelX = x + 26;
    const int digitOffsetY = text.digitCenterOffsetY(12);

    auto drawRow = [&](const char* label, auto drawIconFn) {
        const int cy = rowY + rowH / 2;
        drawIconFn(static_cast<float>(iconCx), static_cast<float>(cy));
        text.draw(label, labelX, cy - digitOffsetY, 12, Theme::kTextSecondary);
        rowY += rowH;
    };

    drawRow("Monster (-HP, once)", [](float cx, float cy) { Icons::drawMonster(cx, cy, 13.0f); });
    drawRow("Potion (+HP, once)", [](float cx, float cy) { Icons::drawPotion(cx, cy, 13.0f); });
    drawRow("Gold (once)", [](float cx, float cy) { Icons::drawCoin(cx, cy, 13.0f); });
    drawRow("Exit", [](float cx, float cy) {
        DrawRectangle(static_cast<int>(cx - 7), static_cast<int>(cy - 7), 14, 14, Theme::kExit);
        Icons::drawDoor(cx, cy + 1.0f, 7.0f, 9.0f);
    });
    drawRow("Shop (buy with gold)", [](float cx, float cy) {
        DrawRectangle(static_cast<int>(cx - 7), static_cast<int>(cy - 7), 14, 14, Theme::kShop);
        Icons::drawShop(cx, cy, 11.0f, false);
    });
    drawRow("Hazard (every entry)", [](float cx, float cy) {
        DrawRectangle(static_cast<int>(cx - 7), static_cast<int>(cy - 7), 14, 14, Theme::kHazard);
        Icons::drawRepeat(cx, cy, 10.0f, Theme::kHazardIcon);
    });
    drawRow("Spring (every entry)", [](float cx, float cy) {
        DrawRectangle(static_cast<int>(cx - 7), static_cast<int>(cy - 7), 14, 14, Theme::kSpring);
        Icons::drawRepeat(cx, cy, 10.0f, Theme::kSpringIcon);
    });
    drawRow("One-way passage", [](float cx, float cy) {
        Icons::drawOneWayArrow(cx - 16.0f, cy - 8.0f, 16.0f, Direction::Right, 0.0f);
    });
    if (roomForAll) {
        drawRow("Adventurer", [](float cx, float cy) { Icons::drawAdventurer(cx, cy, 20.0f); });
        drawRow("Wall", [](float cx, float cy) {
            DrawRectangle(static_cast<int>(cx - 8), static_cast<int>(cy - 8), 16, 16, Theme::kWall);
        });
    }

    (void)width;
}

void Hud::drawControls(int x, int topY, int width, const Text& text) const {
    const int col2X = x + width / 2 - 4;
    text.draw("Controls", x, topY, 14, Theme::kTextPrimary);

    int y = topY + 20;
    constexpr int kStep = 16;
    text.draw("WASD / arrows: move", x, y, 12, Theme::kTextSecondary);
    y += kStep;
    text.draw("Wheel: zoom", x, y, 12, Theme::kTextSecondary);
    text.draw("Drag: pan", col2X, y, 12, Theme::kTextSecondary);
    y += kStep;
    text.draw("Tab: whole map", x, y, 12, Theme::kTextSecondary);
    text.draw("C: costs", col2X, y, 12, Theme::kTextSecondary);
    y += kStep;
    text.draw("R: restart", x, y, 12, Theme::kTextSecondary);
    text.draw("N: new dungeon", col2X, y, 12, Theme::kTextSecondary);
    y += kStep;
    text.draw("1 / 2: buy at a shop", x, y, 12, Theme::kTextSecondary);
    const char* escText = "Esc: quit";
    text.draw(escText, x + width - text.measureWidth(escText, 12), y, 12, Theme::kTextSecondary);
}

void Hud::drawPanel(Rectangle panelRect, Rectangle mapRect, const Level& level, const State& state,
                    std::uint64_t seed, const std::optional<LastMove>& lastMove,
                    const CameraTransform& cam, const Text& text) const {
    DrawRectangleRec(panelRect, Theme::kPanelBg);
    DrawLine(static_cast<int>(panelRect.x), 0, static_cast<int>(panelRect.x),
             static_cast<int>(panelRect.height), Theme::kPanelDivider);

    const int x = static_cast<int>(panelRect.x) + kPadX;
    const int innerW = static_cast<int>(panelRect.width) - kPadX * 2;
    const int panelBottom = static_cast<int>(panelRect.y + panelRect.height);

    // 1. Time and health bars.
    drawBar(x, 12, innerW, "Time", state.timeLeft, level.timeLimit(), Theme::kTimeHealthy, text);
    drawBar(x, 51, innerW, "Health", state.health, level.maxHealth(), Theme::kHealthHealthy, text,
            Theme::kHealthOver);

    DrawLine(x, 88, x + innerW, 88, Theme::kPanelDivider);

    // 2. Gold carried.
    const int goldCy = 109;
    Icons::drawCoin(static_cast<float>(x + 11), static_cast<float>(goldCy), 20.0f);
    const std::string goldValue = std::to_string(state.gold);
    text.draw(goldValue.c_str(), x + 28, goldCy - text.digitCenterOffsetY(24), 24,
              Theme::kGoldText);
    const int labelX = x + 36 + text.measureWidth(goldValue.c_str(), 24);
    text.draw("gold", labelX, goldCy - text.digitCenterOffsetY(14) + 2, 14, Theme::kTextMuted);

    // 3. Last move.
    text.draw("Last move", x, 130, 12, Theme::kTextMuted);
    if (lastMove) {
        const std::string line = formatLastMove(*lastMove);
        if (text.measureWidth(line.c_str(), 14) <= innerW) {
            text.draw(line.c_str(), x, 146, 14, Theme::kTextPrimary);
        } else if (lastMove->boughtItem) {
            const char* what = *lastMove->boughtItem == ShopItem::Time ? "time" : "HP";
            const std::string line1 =
                "Bought " + std::to_string(lastMove->boughtAmount) + " " + what;
            const std::string line2 = "for " + std::to_string(lastMove->goldSpent) + " gold";
            text.draw(line1.c_str(), x, 146, 14, Theme::kTextPrimary);
            text.draw(line2.c_str(), x, 163, 14, Theme::kTextPrimary);
        } else {
            const std::string line1 = std::to_string(lastMove->timeSpent) + " time";
            std::string line2;
            if (lastMove->healthDelta != 0) line2 += formatSigned(lastMove->healthDelta) + " HP";
            if (lastMove->goldGained != 0) {
                if (!line2.empty()) line2 += ", ";
                line2 += "+" + std::to_string(lastMove->goldGained) + " gold";
            }
            text.draw(line1.c_str(), x, 146, 14, Theme::kTextPrimary);
            text.draw(line2.c_str(), x, 163, 14, Theme::kTextPrimary);
        }
    } else {
        text.draw("(none)", x, 146, 14, Theme::kTextMuted);
    }

    // 4. Minimap.
    const Rectangle mmRect = minimapRect(panelRect, level.dungeon());
    drawMinimap(mmRect, mapRect, level, state, cam);

    // 6. Controls & 7. Seed anchored to the bottom so they are never cut off.
    const int seedLineY = panelBottom - 20;
    const int controlsDividerY = panelBottom - kSeedBandHeight;
    const int controlsTop = controlsDividerY - kControlsHeight;

    // 5. Legend fills the space between minimap and controls, or hides if tight.
    const int legendTop = static_cast<int>(mmRect.y + mmRect.height) + 12;
    const int availableForLegend = (controlsTop - 10) - legendTop;
    drawLegend(x, legendTop, innerW, availableForLegend, text);

    DrawLine(x, controlsTop - 8, x + innerW, controlsTop - 8, Theme::kPanelDivider);
    drawControls(x, controlsTop, innerW, text);

    DrawLine(x, controlsDividerY, x + innerW, controlsDividerY, Theme::kPanelDivider);
    const std::string seedText = "Seed " + std::to_string(seed);
    text.draw(seedText.c_str(), x, seedLineY, 12, Theme::kTextMuted);
}

void Hud::drawTooltip(Rectangle mapRect, const Level& level, const State& state, Position target,
                      Vector2 cursor, const Text& text) const {
    if (!level.dungeon().isWalkable(target)) return;

    const TileContents& c = level.contents(target);
    const bool visited = state.visited[level.index(target)];
    const bool isPlayer = target == state.position;
    const bool isExit = target == level.exit();
    const int shopIdx = level.shopAt(target);

    const char* title = shopIdx >= 0      ? "Shop"
                        : isPlayer        ? "You are here"
                        : isExit          ? "Exit"
                        : c.environment < 0 ? "Hazard"
                        : c.environment > 0 ? "Spring"
                                            : "Floor";

    std::vector<TooltipLine> lines;
    lines.push_back({title, Theme::kTextPrimary, 16});

    if (shopIdx >= 0) {
        for (int i = 0; i < kShopItems; ++i) {
            const ShopItem item = static_cast<ShopItem>(i);
            const ShopOffer& offer =
                level.shops()[static_cast<std::size_t>(shopIdx)].offers[static_cast<std::size_t>(i)];
            const int bought =
                state.purchases[static_cast<std::size_t>(shopIdx * kShopItems + i)];
            const Color color = bought >= offer.stock ? Theme::kTextMuted : Theme::kShopText;
            lines.push_back({formatShopTooltipLine(level, state, shopIdx, item), color, 14});
        }
    }

    const bool fullOrOver = state.health >= level.maxHealth();
    if (!visited && c.encounter < 0) {
        lines.push_back(
            {"Monster: " + formatSigned(c.encounter) + " HP, once", Theme::kMonsterText, 14});
    } else if (!visited && c.encounter > 0) {
        lines.push_back({"Potion: " + formatSigned(c.encounter) + " HP, once" +
                             (fullOrOver ? " (no effect at full health)" : ""),
                         Theme::kPotionText, 14});
    }
    if (!visited && c.gold > 0) {
        lines.push_back({"Gold: " + std::to_string(c.gold) + ", once", Theme::kGoldText, 14});
    }
    if (c.environment < 0) {
        lines.push_back({"Hazard: " + formatSigned(c.environment) + " HP, every entry",
                         Theme::kMonsterText, 14});
    } else if (c.environment > 0) {
        lines.push_back({"Spring: " + formatSigned(c.environment) + " HP, every entry" +
                             (fullOrOver ? " (no effect at full health)" : ""),
                         Theme::kPotionText, 14});
    }

    lines.push_back({"Leaving costs: Up " + formatCostWord(level.travelTime(target, Direction::Up)) +
                         ", Down " + formatCostWord(level.travelTime(target, Direction::Down)) +
                         ", Left " + formatCostWord(level.travelTime(target, Direction::Left)) +
                         ", Right " + formatCostWord(level.travelTime(target, Direction::Right)),
                     Theme::kTextSecondary, 12});

    if (const auto dir = adjacentDirection(state.position, target)) {
        const int moveCost = level.travelTime(state.position, *dir);
        if (moveCost != kImpassable) {
            lines.push_back({"Move here: " + std::to_string(moveCost) + " time",
                             Theme::kMoveAvailable, 14});
        } else {
            lines.push_back({"Closed from here", Theme::kStatusAmber, 14});
        }
    }

    constexpr int kPad = 10;
    constexpr int kGap = 4;
    int boxW = 0;
    int boxH = kPad * 2;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        boxW = std::max(boxW, text.measureWidth(lines[i].text.c_str(), lines[i].size));
        boxH += lines[i].size + (i + 1 < lines.size() ? kGap : 0);
    }
    boxW += kPad * 2;

    int x = static_cast<int>(cursor.x) + 16;
    int y = static_cast<int>(cursor.y) + 16;
    const int maxX = static_cast<int>(mapRect.x + mapRect.width) - boxW - 6;
    const int maxY = static_cast<int>(mapRect.y + mapRect.height) - boxH - 6;
    if (x > maxX) x = static_cast<int>(cursor.x) - boxW - 12;
    if (y > maxY) y = static_cast<int>(cursor.y) - boxH - 12;
    x = std::clamp(x, static_cast<int>(mapRect.x) + 6, std::max(static_cast<int>(mapRect.x) + 6, maxX));
    y = std::clamp(y, static_cast<int>(mapRect.y) + 6, std::max(static_cast<int>(mapRect.y) + 6, maxY));

    const Rectangle box{static_cast<float>(x), static_cast<float>(y), static_cast<float>(boxW),
                        static_cast<float>(boxH)};
    DrawRectangleRounded(box, 0.12f, 4, Theme::kTooltipBg);
    DrawRectangleRoundedLinesEx(box, 0.12f, 4, 1.0f, Theme::kTooltipBorder);

    int lineY = y + kPad;
    for (const TooltipLine& line : lines) {
        text.draw(line.text.c_str(), x + kPad, lineY, line.size, line.color);
        lineY += line.size + kGap;
    }
}

void Hud::drawShopBar(Rectangle mapRect, const Level& level, const State& state, Vector2 cursor,
                      const Text& text) const {
    if (state.status != Status::Exploring) return;
    const int shopIdx = level.shopAt(state.position);
    if (shopIdx < 0) return;

    const ShopBarLayout layout = shopBarLayout(mapRect);
    DrawRectangleRounded(layout.barRect, 0.16f, 6, Theme::kShopBarBg);
    DrawRectangleRoundedLinesEx(layout.barRect, 0.16f, 6, 1.5f, Theme::kShopBarBorder);

    const Shop& shop = level.shops()[static_cast<std::size_t>(shopIdx)];
    for (int i = 0; i < kShopItems; ++i) {
        const ShopItem item = static_cast<ShopItem>(i);
        const ShopOffer& offer = shop.offers[static_cast<std::size_t>(i)];
        const int bought = state.purchases[static_cast<std::size_t>(shopIdx * kShopItems + i)];
        const int left = offer.stock - bought;
        const int price = level.nextPrice(state, shopIdx, item);
        const bool enabled = level.canBuy(state, item);
        const Rectangle btn = layout.buttons[static_cast<std::size_t>(i)];
        const bool hovered = enabled && CheckCollisionPointRec(cursor, btn);

        const Color bg = !enabled  ? Theme::kShopBtnDisabledBg
                         : hovered ? Theme::kShopBtnHover
                                   : Theme::kShopBtnBg;
        const Color border = enabled ? Theme::kShopBtnBorder : Theme::kShopBtnDisabledBorder;
        DrawRectangleRounded(btn, 0.18f, 4, bg);
        DrawRectangleRoundedLinesEx(btn, 0.18f, 4, 1.0f, border);

        const std::string key = std::to_string(i + 1);
        const int cx = static_cast<int>(btn.x + btn.width * 0.5f);
        const int cy = static_cast<int>(btn.y + btn.height * 0.5f);
        const int maxTextW = static_cast<int>(btn.width) - 16;

        if (enabled) {
            const std::string label = key + "  +" + std::to_string(offer.amount) + " " +
                                      shopItemUnit(item) + "  " + std::to_string(price) +
                                      " gold  (" + std::to_string(left) + " left)";
            const int fontSize = text.measureWidth(label.c_str(), 14) <= maxTextW ? 14 : 12;
            text.drawCentered(label.c_str(), cx, cy, fontSize, Theme::kTextPrimary);
        } else {
            std::string mainLine;
            if (left <= 0) {
                mainLine = offer.amount > 0
                               ? key + "  +" + std::to_string(offer.amount) + " " +
                                     shopItemUnit(item)
                               : key + "  " + (item == ShopItem::Time ? "Time" : "HP");
            } else {
                mainLine = key + "  +" + std::to_string(offer.amount) + " " + shopItemUnit(item) +
                           "  " + std::to_string(price) + " gold";
            }
            const std::string reason = shopDisabledReason(level, state, shopIdx, item);
            const int mainSize = text.measureWidth(mainLine.c_str(), 14) <= maxTextW ? 14 : 12;
            text.drawCentered(mainLine.c_str(), cx, cy - 8, mainSize, Theme::kTextMuted);
            text.drawCentered(reason.c_str(), cx, cy + 9, 12, Theme::kTextMuted);
        }
    }
}

void Hud::drawBanner(Rectangle mapRect, const State& state, const Text& text) const {
    const char* title = "";
    std::string detail;
    Color accent = Theme::kTextPrimary;

    switch (state.status) {
        case Status::Escaped:
            title = "ESCAPED";
            detail = "Gold: " + std::to_string(state.gold) +
                     "   Score: " + std::to_string(score(state));
            accent = Theme::kStatusEscaped;
            break;
        case Status::Dead:
            title = "YOU DIED";
            detail = "Gold lost: " + std::to_string(state.gold);
            accent = Theme::kStatusRed;
            break;
        case Status::Collapsed:
            title = "THE DUNGEON COLLAPSED";
            detail = "Gold lost: " + std::to_string(state.gold);
            accent = Theme::kStatusAmber;
            break;
        case Status::Exploring: return;
    }

    DrawRectangleRec(mapRect, Theme::kBannerScrim);

    const char* hint = "R: try again   N: new dungeon";
    const int titleSize = text.measureWidth(title, 40) <= static_cast<int>(mapRect.width) - 80 ? 40 : 32;
    const int titleW = text.measureWidth(title, titleSize);
    const int detailW = text.measureWidth(detail.c_str(), 24);
    const int hintW = text.measureWidth(hint, 18);

    const int boxW = std::max({titleW, detailW, hintW}) + 64;
    const int boxH = 152;
    const int cx = static_cast<int>(mapRect.x + mapRect.width * 0.5f);
    const int cy = static_cast<int>(mapRect.y + mapRect.height * 0.5f);
    const Rectangle box{static_cast<float>(cx - boxW / 2), static_cast<float>(cy - boxH / 2),
                        static_cast<float>(boxW), static_cast<float>(boxH)};

    DrawRectangleRounded(box, 0.12f, 6, Theme::kBannerBg);
    DrawRectangleRoundedLinesEx(box, 0.12f, 6, 2.0f, accent);

    text.drawCentered(title, cx, cy - 36, titleSize, accent);
    text.drawCentered(detail.c_str(), cx, cy + 12, 24, Theme::kGoldText);
    text.drawCentered(hint, cx, cy + 50, 18, Theme::kTextSecondary);
}
