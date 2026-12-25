#include "render/Icons.h"

#include "render/Theme.h"

#include <algorithm>
#include <cmath>

namespace Icons {

namespace {

void drawArrowHead(Vector2 center, float radius, float angleDeg, float size, Color color) {
    // Tangent along increasing angle in screen space (y down, angles clockwise from +x).
    const float rad = angleDeg * DEG2RAD;
    const float tx = -std::sin(rad);
    const float ty = std::cos(rad);
    const float nx = std::cos(rad);
    const float ny = std::sin(rad);

    const Vector2 tipPoint{center.x + nx * radius + tx * size * 0.9f,
                           center.y + ny * radius + ty * size * 0.9f};
    const Vector2 backOuter{center.x + nx * (radius + size * 0.75f) - tx * size * 0.55f,
                            center.y + ny * (radius + size * 0.75f) - ty * size * 0.55f};
    const Vector2 backInner{center.x + nx * (radius - size * 0.75f) - tx * size * 0.55f,
                            center.y + ny * (radius - size * 0.75f) - ty * size * 0.55f};

    // Keep triangle winding counter-clockwise on screen (negative cross product) so
    // raylib does not back-face cull it.
    const float cross =
        (backOuter.x - tipPoint.x) * (backInner.y - tipPoint.y) -
        (backOuter.y - tipPoint.y) * (backInner.x - tipPoint.x);
    if (cross < 0.0f) {
        DrawTriangle(tipPoint, backOuter, backInner, color);
    } else {
        DrawTriangle(tipPoint, backInner, backOuter, color);
    }
}

void drawTriangleOutline(Vector2 v1, Vector2 v2, Vector2 v3, float scale, Color color) {
    const Vector2 center{(v1.x + v2.x + v3.x) / 3.0f, (v1.y + v2.y + v3.y) / 3.0f};
    const Vector2 o1{center.x + (v1.x - center.x) * scale, center.y + (v1.y - center.y) * scale};
    const Vector2 o2{center.x + (v2.x - center.x) * scale, center.y + (v2.y - center.y) * scale};
    const Vector2 o3{center.x + (v3.x - center.x) * scale, center.y + (v3.y - center.y) * scale};
    DrawTriangle(o1, o2, o3, color);
}

}  // namespace

void drawMonster(float cx, float cy, float size) {
    const float r = size * 0.44f;
    const Vector2 body{cx, cy + size * 0.04f};

    // Small horns give a creature silhouette distinct from the circular coin.
    const float hornSpan = r * 0.78f;
    const float hornTop = body.y - r * 1.18f;
    const float hornBaseY = body.y - r * 0.45f;
    DrawTriangle({cx - hornSpan * 0.95f, hornTop}, {cx - hornSpan, hornBaseY},
                 {cx - hornSpan * 0.25f, hornBaseY}, Theme::kMonsterIcon);
    DrawTriangle({cx + hornSpan * 0.95f, hornTop}, {cx + hornSpan * 0.25f, hornBaseY},
                 {cx + hornSpan, hornBaseY}, Theme::kMonsterIcon);

    DrawCircleV(body, r + 1.0f, Theme::kMonsterDark);
    DrawCircleV(body, r, Theme::kMonsterIcon);

    const float eyeOffsetX = r * 0.38f;
    const float eyeY = body.y - r * 0.12f;
    const float eyeR = std::max(1.2f, r * 0.28f);
    DrawCircleV({cx - eyeOffsetX, eyeY}, eyeR, Theme::kMonsterEye);
    DrawCircleV({cx + eyeOffsetX, eyeY}, eyeR, Theme::kMonsterEye);
    if (size >= 12.0f) {
        const float pupilR = std::max(0.8f, eyeR * 0.5f);
        DrawCircleV({cx - eyeOffsetX, eyeY + eyeR * 0.12f}, pupilR, Theme::kMonsterDark);
        DrawCircleV({cx + eyeOffsetX, eyeY + eyeR * 0.12f}, pupilR, Theme::kMonsterDark);
    }
}

void drawPotion(float cx, float cy, float size) {
    const float neckW = std::max(3.0f, size * 0.32f);
    const float neckH = std::max(2.0f, size * 0.28f);
    const float bodyR = size * 0.38f;
    const Vector2 body{cx, cy + size * 0.14f};

    // Outline behind flask silhouette so it reads crisply on green spring tiles.
    DrawRectangleRounded(
        {cx - neckW * 0.5f - 1.0f, body.y - bodyR - neckH - 1.0f, neckW + 2.0f, neckH + 3.0f},
        0.3f, 2, Theme::kPotionDark);
    DrawCircleV(body, bodyR + 1.0f, Theme::kPotionDark);

    DrawRectangleRounded({cx - neckW * 0.5f, body.y - bodyR - neckH + 1.0f, neckW, neckH + 1.0f},
                         0.3f, 2, Theme::kPotionIcon);
    DrawCircleV(body, bodyR, Theme::kPotionIcon);

    // Cork lip at the top.
    const float lipW = neckW + 2.0f;
    DrawRectangleRec({cx - lipW * 0.5f, body.y - bodyR - neckH, lipW, std::max(1.5f, size * 0.14f)},
                     Theme::kPotionHighlight);

    // Healing cross inside the flask body.
    const float crossArm = std::max(2.0f, bodyR * 0.62f);
    const float crossThick = std::max(1.5f, size * 0.18f);
    DrawRectangleRec({body.x - crossThick * 0.5f, body.y - crossArm, crossThick, crossArm * 2.0f},
                     Theme::kPotionHighlight);
    DrawRectangleRec({body.x - crossArm, body.y - crossThick * 0.5f, crossArm * 2.0f, crossThick},
                     Theme::kPotionHighlight);
}

void drawCoin(float cx, float cy, float size) {
    const float r = size * 0.44f;
    const Vector2 center{cx, cy};
    DrawCircleV(center, r + 0.6f, Theme::kGoldRim);
    DrawCircleV(center, std::max(1.5f, r - 0.8f), Theme::kGoldIcon);
    if (size >= 11.0f) {
        DrawCircleLinesV(center, r * 0.62f, Theme::kGoldRim);
        const float barW = std::max(1.4f, size * 0.14f);
        const float barH = std::max(3.0f, r * 0.9f);
        DrawRectangleRec({cx - barW * 0.5f, cy - barH * 0.5f, barW, barH}, Theme::kGoldShine);
    }
}

void drawRepeat(float cx, float cy, float size, Color color) {
    const Vector2 center{cx, cy};
    const float outerR = size * 0.44f;
    const float thick = std::max(1.6f, size * 0.18f);
    const float innerR = std::max(0.8f, outerR - thick);
    const float midR = (outerR + innerR) * 0.5f;
    const float arrowSize = std::max(2.2f, size * 0.24f);

    DrawRing(center, innerR, outerR, -150.0f, -25.0f, 10, color);
    drawArrowHead(center, midR, -25.0f, arrowSize, color);

    DrawRing(center, innerR, outerR, 30.0f, 155.0f, 10, color);
    drawArrowHead(center, midR, 155.0f, arrowSize, color);
}

void drawDoor(float cx, float cy, float width, float height) {
    const float left = cx - width * 0.5f;
    const float top = cy - height * 0.5f;
    const float archR = width * 0.5f;

    // Rounded arch top with rectangular lower frame.
    if (height > archR) {
        DrawCircleV({cx, top + archR}, archR, Theme::kExitDark);
        DrawRectangleRec({left, top + archR, width, height - archR}, Theme::kExitDark);
    } else {
        DrawRectangleRec({left, top, width, height}, Theme::kExitDark);
    }

    // Small orange doorknob on the right side.
    const float knobR = std::max(1.4f, width * 0.11f);
    DrawCircleV({left + width * 0.72f, top + height * 0.58f}, knobR, Theme::kExit);
}

void drawShop(float cx, float cy, float size, bool soldOut) {
    const Color awningLight = soldOut ? Theme::kShopAwningDim : Theme::kShopAwning;
    const Color awningAlt = soldOut ? Theme::kShopAwningAltDim : Theme::kShopAwningAlt;
    const Color base = soldOut ? Theme::kShopBaseDim : Theme::kShopBase;
    const Color window = soldOut ? Theme::kShopSoldOut : Theme::kShop;

    const float baseW = size * 0.76f;
    const float baseH = size * 0.50f;
    const float baseX = cx - baseW * 0.5f;
    const float baseY = cy - size * 0.06f;

    // Stall body.
    DrawRectangleRec({baseX, baseY, baseW, baseH}, base);

    // Counter window opening.
    const float winW = baseW * 0.68f;
    const float winH = baseH * 0.44f;
    const float winX = cx - winW * 0.5f;
    const float winY = baseY + baseH * 0.16f;
    if (size >= 11.0f) {
        DrawRectangleRec({winX, winY, winW, winH}, window);
    }

    // Counter ledge.
    if (size >= 14.0f) {
        const float ledgeH = std::max(1.4f, size * 0.08f);
        DrawRectangleRec({baseX - size * 0.05f, winY + winH, baseW + size * 0.10f, ledgeH},
                         awningLight);
    }

    // Striped awning roof.
    const float roofW = size * 0.94f;
    const float roofH = std::max(2.5f, size * 0.34f);
    const float roofX = cx - roofW * 0.5f;
    const float roofY = cy - size * 0.42f;
    constexpr int kStripes = 4;
    const float stripeW = roofW / static_cast<float>(kStripes);
    for (int i = 0; i < kStripes; ++i) {
        const Color col = (i % 2 == 0) ? awningLight : awningAlt;
        const float sx = roofX + static_cast<float>(i) * stripeW;
        DrawRectangleRec({sx, roofY, stripeW + 0.5f, roofH}, col);
        if (size >= 18.0f) {
            DrawCircleV({sx + stripeW * 0.5f, roofY + roofH}, stripeW * 0.5f, col);
        }
    }
}

void drawAdventurer(float cx, float cy, float tileSize) {
    // Keep the disc modest so a hazard or spring tint stays clearly visible around it.
    const float radius = std::max(3.5f, tileSize * 0.29f);
    const float outlineThick = std::clamp(tileSize * 0.055f, 1.2f, 3.0f);
    const Vector2 center{cx, cy};

    DrawCircleV(center, radius + outlineThick, Theme::kPlayerOutline);
    DrawCircleV(center, radius, Theme::kPlayerFill);

    if (tileSize >= 18.0f) {
        const float eyeOffsetX = radius * 0.36f;
        const float eyeY = cy - radius * 0.14f;
        const float eyeR = std::max(1.3f, radius * 0.18f);
        DrawCircleV({cx - eyeOffsetX, eyeY}, eyeR, Theme::kPlayerFace);
        DrawCircleV({cx + eyeOffsetX, eyeY}, eyeR, Theme::kPlayerFace);

        if (tileSize >= 28.0f) {
            const float mouthW = radius * 0.62f;
            const float mouthY = cy + radius * 0.32f;
            const float thick = std::max(1.2f, radius * 0.12f);
            DrawLineEx({cx - mouthW * 0.5f, mouthY}, {cx + mouthW * 0.5f, mouthY}, thick,
                       Theme::kPlayerFace);
        }
    }
}

void drawOneWayArrow(float x, float y, float tileSize, Direction direction, float offsetAlongEdge) {
    const float cx = x + tileSize * 0.5f;
    const float cy = y + tileSize * 0.5f;
    const float half = std::clamp(tileSize * 0.135f, 3.0f, 7.5f);

    // Vertices are ordered counter-clockwise in screen space (y downward) so
    // raylib does not back-face cull the triangle.
    Vector2 v1{};
    Vector2 v2{};
    Vector2 v3{};
    switch (direction) {
        case Direction::Up: {
            const float ax = cx + offsetAlongEdge;
            v1 = {ax, y - half};
            v2 = {ax - half, y + half};
            v3 = {ax + half, y + half};
            break;
        }
        case Direction::Down: {
            const float ax = cx + offsetAlongEdge;
            v1 = {ax, y + tileSize + half};
            v2 = {ax + half, y + tileSize - half};
            v3 = {ax - half, y + tileSize - half};
            break;
        }
        case Direction::Left: {
            const float ay = cy + offsetAlongEdge;
            v1 = {x - half, ay};
            v2 = {x + half, ay + half};
            v3 = {x + half, ay - half};
            break;
        }
        case Direction::Right: {
            const float ay = cy + offsetAlongEdge;
            v1 = {x + tileSize + half, ay};
            v2 = {x + tileSize - half, ay - half};
            v3 = {x + tileSize - half, ay + half};
            break;
        }
    }
    drawTriangleOutline(v1, v2, v3, 1.32f, Theme::kOneWayOutline);
    DrawTriangle(v1, v2, v3, Theme::kOneWayArrow);
}

}  // namespace Icons
