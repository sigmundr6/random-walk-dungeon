#include "agent/Reward.h"

namespace {

int value(const State& s) {
    return s.status == Status::Exploring ? s.gold : score(s);
}

}  // namespace

int reward(const State& before, const State& after) {
    return value(after) - value(before);
}
