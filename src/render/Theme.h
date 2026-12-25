#pragma once

#include "raylib.h"

#include <algorithm>

namespace Theme {

// Background and map tiles. The gap is darker than unexplored rock so tiles read
// cleanly without needing outline boxes.
inline constexpr Color kTileGap{8, 9, 12, 255};
inline constexpr Color kNothing{14, 15, 20, 255};
inline constexpr Color kWall{58, 62, 74, 255};
inline constexpr Color kFloor{34, 37, 46, 255};
inline constexpr Color kHazard{112, 34, 34, 255};
inline constexpr Color kSpring{24, 92, 60, 255};
inline constexpr Color kExit{255, 176, 32, 255};
inline constexpr Color kExitDark{36, 22, 6, 255};
inline constexpr Color kShop{108, 56, 172, 255};
inline constexpr Color kShopSoldOut{60, 48, 78, 255};
inline constexpr Color kShopMinimap{164, 102, 238, 255};
inline constexpr Color kShopAwning{228, 200, 255, 255};
inline constexpr Color kShopAwningAlt{152, 92, 224, 255};
inline constexpr Color kShopAwningDim{124, 110, 142, 255};
inline constexpr Color kShopAwningAltDim{84, 70, 104, 255};
inline constexpr Color kShopBase{42, 20, 72, 255};
inline constexpr Color kShopBaseDim{30, 24, 40, 255};
inline constexpr Color kShopText{230, 206, 255, 255};
inline constexpr Color kShopTextDim{158, 144, 176, 255};
inline constexpr Color kShopBarBg{18, 18, 26, 242};
inline constexpr Color kShopBarBorder{122, 84, 176, 245};
inline constexpr Color kShopBtnBg{44, 30, 68, 246};
inline constexpr Color kShopBtnHover{66, 46, 98, 252};
inline constexpr Color kShopBtnBorder{170, 120, 232, 255};
inline constexpr Color kShopBtnDisabledBg{30, 32, 40, 234};
inline constexpr Color kShopBtnDisabledBorder{74, 80, 96, 220};

// Adventurer.
inline constexpr Color kPlayerFill{56, 228, 255, 255};
inline constexpr Color kPlayerOutline{255, 255, 255, 255};
inline constexpr Color kPlayerFace{14, 24, 36, 255};

// Chips: light text keeps strong contrast on dark floor, hazard red, and spring green.
inline constexpr Color kTextShadow{10, 12, 16, 230};

inline constexpr Color kMonsterIcon{240, 72, 72, 255};
inline constexpr Color kMonsterDark{72, 14, 14, 255};
inline constexpr Color kMonsterEye{255, 242, 238, 255};
inline constexpr Color kMonsterText{255, 174, 168, 255};

inline constexpr Color kPotionIcon{56, 214, 116, 255};
inline constexpr Color kPotionDark{14, 58, 30, 255};
inline constexpr Color kPotionHighlight{232, 255, 240, 255};
inline constexpr Color kPotionText{152, 255, 184, 255};

inline constexpr Color kGoldIcon{255, 214, 52, 255};
inline constexpr Color kGoldRim{176, 124, 12, 255};
inline constexpr Color kGoldShine{255, 244, 182, 255};
inline constexpr Color kGoldText{255, 234, 126, 255};
// Without icons, color alone tells these apart, so they are more saturated.
inline constexpr Color kCompactMonster{255, 96, 96, 255};
inline constexpr Color kCompactPotion{64, 240, 136, 255};
inline constexpr Color kCompactGold{255, 222, 64, 255};

inline constexpr Color kHazardIcon{255, 168, 160, 255};
inline constexpr Color kSpringIcon{148, 255, 192, 255};

// Travel costs, one-way arrows, and hover.
inline constexpr Color kOneWayArrow{255, 176, 32, 255};
inline constexpr Color kOneWayOutline{24, 16, 8, 235};

inline constexpr Color kPillBg{245, 248, 255, 250};
inline constexpr Color kPillBorder{22, 28, 40, 230};
inline constexpr Color kPillText{18, 22, 30, 255};

inline constexpr Color kPillDimBg{188, 198, 214, 228};
inline constexpr Color kPillDimBorder{22, 28, 40, 200};
inline constexpr Color kPillDimText{22, 26, 36, 255};

inline constexpr Color kAllCostsText{182, 192, 210, 215};
inline constexpr Color kHoverOutline{255, 255, 255, 220};

// Side panel, bars, tooltip, and banner.
inline constexpr Color kPanelBg{22, 25, 32, 255};
inline constexpr Color kPanelDivider{52, 58, 72, 255};
inline constexpr Color kBarTrack{42, 46, 58, 255};

inline constexpr Color kTextPrimary{238, 241, 246, 255};
inline constexpr Color kTextSecondary{178, 186, 202, 255};
inline constexpr Color kTextMuted{128, 138, 156, 255};

inline constexpr Color kTimeHealthy{74, 168, 248, 255};
inline constexpr Color kHealthHealthy{56, 204, 118, 255};
inline constexpr Color kHealthOver{132, 248, 212, 255};
inline constexpr Color kStatusAmber{244, 182, 42, 255};
inline constexpr Color kStatusRed{238, 76, 76, 255};
inline constexpr Color kStatusEscaped{116, 240, 152, 255};
inline constexpr Color kMoveAvailable{122, 232, 255, 255};

inline constexpr Color kMinimapBg{12, 13, 18, 255};
inline constexpr Color kMinimapBorder{64, 72, 90, 255};
inline constexpr Color kMinimapWall{76, 82, 98, 255};
inline constexpr Color kMinimapFloor{36, 40, 50, 255};
inline constexpr Color kMinimapView{255, 255, 255, 220};

inline constexpr Color kTooltipBg{18, 21, 28, 246};
inline constexpr Color kTooltipBorder{96, 108, 132, 255};

inline constexpr Color kBannerScrim{10, 12, 18, 172};
inline constexpr Color kBannerBg{24, 28, 38, 248};

inline Color barColorForFraction(float fraction, Color healthy) {
    const float clamped = std::clamp(fraction, 0.0f, 1.0f);
    if (clamped < 0.25f) return kStatusRed;
    if (clamped < 0.50f) return kStatusAmber;
    return healthy;
}

}  // namespace Theme
