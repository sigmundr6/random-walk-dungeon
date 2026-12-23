#include "game/Game.h"

#include "raylib.h"

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <string_view>
#include <system_error>

// Usage: dungeon [seed]
int main(int argc, char** argv) {
    std::uint64_t seed = randomSeed();
    if (argc > 1) {
        const std::string_view text = argv[1];
        const char* end = text.data() + text.size();
        const auto [parsed, error] = std::from_chars(text.data(), end, seed);
        if (argc > 2 || error != std::errc{} || parsed != end) {
            std::fputs("Usage: dungeon [seed]\n", stderr);
            return 1;
        }
    }

    SetTraceLogLevel(LOG_WARNING);
    SetConfigFlags(FLAG_VSYNC_HINT | FLAG_WINDOW_RESIZABLE);
    InitWindow(Game::kInitialWidth, Game::kInitialHeight, "Random Walk Dungeon");
    if (!IsWindowReady()) return 1;
    SetWindowMinSize(Game::kMinWidth, Game::kMinHeight);
    SetTargetFPS(60);
    {
        Game game(seed);
        while (!WindowShouldClose()) {
            game.update(GetFrameTime());
            BeginDrawing();
            game.draw();
            EndDrawing();
        }
    }
    CloseWindow();
}
