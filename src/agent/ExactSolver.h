#pragma once

#include "sim/Level.h"

#include <cstddef>
#include <vector>

struct Solution {
    int bestScore = 0;             // 0 if no route escapes alive
    std::vector<Direction> moves;  // an optimal route; empty if none escapes
    std::size_t expanded = 0;      // labels expanded
};

Solution solveExactly(const Level& level);
int bestScoreBruteForce(const Level& level);
