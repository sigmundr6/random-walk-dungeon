#pragma once

#include <cstddef>
#include <cstdint>
#include <random>

// std::mt19937_64 output is fixed by the standard, but the standard
// distributions are not, so seeds would differ between compilers with those.
class Random {
public:
    explicit Random(std::uint64_t seed) : engine_(seed) {}

    std::size_t below(std::size_t bound) { return static_cast<std::size_t>(engine_() % bound); }
    int between(int low, int high) {
        return low +
               static_cast<int>(below(static_cast<std::size_t>(static_cast<std::int64_t>(high) -
                                                               static_cast<std::int64_t>(low)) +
                                      1));
    }
    bool chance(double probability) {
        return static_cast<double>(engine_() >> 11) * 0x1.0p-53 < probability;
    }

private:
    std::mt19937_64 engine_;
};
