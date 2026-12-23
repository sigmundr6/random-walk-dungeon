#include "render/Text.h"

#include <array>
#include <cmath>

namespace {

constexpr int kMiddleDot = 0x00B7;

constexpr std::array kFontPaths{
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/consolab.ttf",
    "C:/Windows/Fonts/courbd.ttf",
    "/System/Library/Fonts/Monaco.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
};

const char* findFontPath() {
    for (const char* path : kFontPaths) {
        if (FileExists(path)) return path;
    }
    return nullptr;
}

int computeDigitCenterOffsetY(const Font& font, int size) {
    const int index = GetGlyphIndex(font, '0');
    if (index >= 0 && index < font.glyphCount && font.recs[index].height > 0.0f) {
        const float offsetY = static_cast<float>(font.glyphs[index].offsetY);
        const float height = font.recs[index].height;
        const float scale = static_cast<float>(size) / static_cast<float>(font.baseSize);
        return static_cast<int>(std::lround((offsetY + height * 0.5f) * scale));
    }
    return size / 2;
}

}  // namespace

Text::Text() {
    std::array<int, 96> codepoints{};
    for (int i = 0; i < 95; ++i) codepoints[i] = ' ' + i;
    codepoints[95] = kMiddleDot;

    const char* path = findFontPath();
    const Font fallback = GetFontDefault();

    for (std::size_t i = 0; i < kSizes.size(); ++i) {
        const int size = kSizes[i];
        LoadedFont entry;
        entry.size = size;
        entry.font = fallback;
        entry.owned = false;

        if (path != nullptr) {
            const Font loaded = LoadFontEx(path, size, codepoints.data(),
                                           static_cast<int>(codepoints.size()));
            if (loaded.texture.id != 0 && loaded.texture.id != fallback.texture.id) {
                // Point filtering keeps pre-rasterized glyphs sharp at whole-pixel positions.
                SetTextureFilter(loaded.texture, TEXTURE_FILTER_POINT);
                entry.font = loaded;
                entry.owned = true;
            }
        }
        entry.digitCenterOffsetY = computeDigitCenterOffsetY(entry.font, size);
        fonts_[i] = entry;
    }
}

Text::~Text() {
    for (const LoadedFont& entry : fonts_) {
        if (entry.owned) UnloadFont(entry.font);
    }
}

const Text::LoadedFont& Text::lookup(int size) const {
    const LoadedFont* best = &fonts_.front();
    for (const LoadedFont& entry : fonts_) {
        if (entry.size == size) return entry;
        if (entry.size <= size) best = &entry;
    }
    return *best;
}

int Text::measureWidth(const char* text, int size) const {
    const LoadedFont& entry = lookup(size);
    const Vector2 measured = MeasureTextEx(entry.font, text, static_cast<float>(entry.size), 0.0f);
    return static_cast<int>(std::ceil(measured.x));
}

int Text::digitCenterOffsetY(int size) const { return lookup(size).digitCenterOffsetY; }

void Text::draw(const char* text, int x, int y, int size, Color color) const {
    const LoadedFont& entry = lookup(size);
    const Vector2 pos{static_cast<float>(x), static_cast<float>(y)};
    DrawTextEx(entry.font, text, pos, static_cast<float>(entry.size), 0.0f, color);
}

void Text::drawOutlined(const char* text, int x, int y, int size, Color color,
                        Color outline) const {
    const LoadedFont& entry = lookup(size);
    const float fontSize = static_cast<float>(entry.size);
    DrawTextEx(entry.font, text, {static_cast<float>(x + 1), static_cast<float>(y + 1)}, fontSize,
               0.0f, outline);
    DrawTextEx(entry.font, text, {static_cast<float>(x), static_cast<float>(y)}, fontSize, 0.0f,
               color);
}

void Text::drawCenteredDigits(const char* text, int cx, int cy, int size, Color color) const {
    const LoadedFont& entry = lookup(size);
    const int width = measureWidth(text, entry.size);
    draw(text, cx - width / 2, cy - entry.digitCenterOffsetY, entry.size, color);
}

void Text::drawCenteredDigitsOutlined(const char* text, int cx, int cy, int size, Color color,
                                      Color outline) const {
    const LoadedFont& entry = lookup(size);
    const int width = measureWidth(text, entry.size);
    drawOutlined(text, cx - width / 2, cy - entry.digitCenterOffsetY, entry.size, color, outline);
}

void Text::drawCentered(const char* text, int cx, int cy, int size, Color color) const {
    const LoadedFont& entry = lookup(size);
    const Vector2 measured = MeasureTextEx(entry.font, text, static_cast<float>(entry.size), 0.0f);
    const int x = cx - static_cast<int>(std::lround(measured.x * 0.5f));
    const int y = cy - static_cast<int>(std::lround(measured.y * 0.5f));
    draw(text, x, y, entry.size, color);
}
