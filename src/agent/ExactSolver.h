#pragma once

#include "sim/Level.h"

#include <cstddef>
#include <variant>
#include <vector>

using SolverAction = std::variant<Direction, ShopItem>;

struct Solution {
    int bestScore = 0;                  // 0 if no route escapes alive
    std::vector<Direction> moves;       // direction moves of an optimal route; empty if none escapes
    std::vector<SolverAction> actions;  // full optimal sequence (moves and shop buys); empty if none escapes
    std::size_t expanded = 0;           // labels expanded
};

Solution solveExactly(const Level& level);
int bestScoreBruteForce(const Level& level);
