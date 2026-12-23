#pragma once

#include "sim/Level.h"

// Value is carried gold while exploring and score(s) once finished.
// Returns value(after) - value(before), so episode rewards telescope to score(final).
int reward(const State& before, const State& after);
