// Headless checks for SafeRoute from arbitrary states, GreedyPlayer, Observation, and BatchEnv.
#include "agent/BatchEnv.h"
#include "agent/ExactSolver.h"
#include "agent/GreedyPlayer.h"
#include "agent/Observation.h"
#include "agent/Reward.h"
#include "agent/SafeMoves.h"
#include "agent/Stages.h"
#include "sim/Level.h"
#include "sim/LevelGenerator.h"
#include "sim/SafeRoute.h"
#include "world/Random.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAILED: " << message << '\n';
    }
}

void checkNear(float actual, float expected, const std::string& message, float eps = 1e-5f) {
    if (std::fabs(actual - expected) > eps) {
        ++failures;
        std::cerr << "FAILED: " << message << " (got " << actual << ", expected " << expected
                  << ")\n";
    }
}

float nearAt(const std::vector<float>& near, int ch, int dy, int dx) {
    const int ny = kNearRadius + dy;
    const int nx = kNearRadius + dx;
    return near[(static_cast<std::size_t>(ch) * kNearSize + ny) * kNearSize + nx];
}

float farAt(const std::vector<float>& far, int ch, int cy, int cx) {
    const int fy = kFarRadius + cy;
    const int fx = kFarRadius + cx;
    return far[(static_cast<std::size_t>(ch) * kFarSize + fy) * kFarSize + fx];
}

void testObservationHandBuilt() {
    // 4x2 map:
    //   y=0: (0,0)=start  (1,0)=monster(-6)+hazard(-1)+gold(8)  (2,0)=potion(+5)  (3,0)=exit
    //   y=1: (0,1)=floor  (1,1)=gold(4) [one-way from (0,1)->(1,1), NO way out!]  (2,1)=wall  (3,1)=floor [one-way into (3,0)]
    // Actually make (1,1) reachable from (0,1) via one-way Right, and leaving (1,1) Left is closed.
    // Make (2,1) wall so (1,1) is completely trapped.
    // Make (3,1) disconnected from (2,1) and (3,0) so it's unreachable from here AND cannot reach exit (Wait: open (3,1)->(3,0)? No, leave (3,1) as a floor tile with no path to/from exit to test unreachable=1 / slack=-1).
    Dungeon d(4, 2);
    for (int x = 0; x < 4; ++x) d.set({x, 0}, Tile::Floor);
    d.set({0, 1}, Tile::Floor);
    d.set({1, 1}, Tile::Floor);
    d.set({2, 1}, Tile::Wall);
    d.set({3, 1}, Tile::Floor);
    d.setSpawn({0, 0});

    Level level(std::move(d));
    level.setExit({3, 0});
    level.setMaxHealth(20);
    level.setTimeLimit(12);

    level.setTravelTime({0, 0}, Direction::Right, 2);
    level.setTravelTime({1, 0}, Direction::Left, 3);
    level.setTravelTime({1, 0}, Direction::Right, 1);
    level.setTravelTime({2, 0}, Direction::Right, 2);
    level.setTravelTime({0, 1}, Direction::Right, 1);
    level.setTravelTime({1, 1}, Direction::Left, kImpassable);  // one-way trap into (1,1)
    level.setTravelTime({1, 0}, Direction::Down, kImpassable);
    level.setTravelTime({1, 1}, Direction::Up, kImpassable);
    level.setTravelTime({3, 0}, Direction::Down, kImpassable);
    level.setTravelTime({3, 1}, Direction::Up, kImpassable);

    level.setContents({1, 0}, TileContents{-1, -6, 8});
    level.setContents({2, 0}, TileContents{0, 5, 0});
    level.setContents({1, 1}, TileContents{0, 0, 4});
    level.setContents({3, 1}, TileContents{2, 0, 3});  // unreachable spring + gold

    State s = level.initialState();
    std::vector<float> near(kNearElements);
    std::vector<float> far(kFarElements);
    std::vector<float> nums(kNumberFeatures);
    computeObservation(level, s, near.data(), far.data(), nums.data());

    // Off-map tile (-1, 0) from start (0,0) -> all kNearChannels channels must be 0.
    for (int ch = 0; ch < kNearChannels; ++ch) {
        checkNear(nearAt(near, ch, 0, -1), 0.0f,
                  "off-map tile channel " + std::to_string(ch) + " is 0");
    }

    // Wall tile (2, 1) inside map -> all kNearChannels channels must be 0.
    for (int ch = 0; ch < kNearChannels; ++ch) {
        checkNear(nearAt(near, ch, 1, 2), 0.0f,
                  "wall tile channel " + std::to_string(ch) + " is 0");
    }

    // Start tile (0, 0): floor=1, open Down/Right, closed Up/Left, cost Right=2/5, Down=1/5.
    checkNear(nearAt(near, 0, 0, 0), 1.0f, "start floor=1");
    checkNear(nearAt(near, 1, 0, 0), 0.0f, "start open_up=0");
    checkNear(nearAt(near, 2, 0, 0), 1.0f, "start open_down=1");
    checkNear(nearAt(near, 3, 0, 0), 0.0f, "start open_left=0");
    checkNear(nearAt(near, 4, 0, 0), 1.0f, "start open_right=1");
    checkNear(nearAt(near, 5, 0, 0), 0.0f, "start cost_up=0");
    checkNear(nearAt(near, 6, 0, 0), 0.2f, "start cost_down=1/5");
    checkNear(nearAt(near, 7, 0, 0), 0.0f, "start cost_left=0");
    checkNear(nearAt(near, 8, 0, 0), 0.4f, "start cost_right=2/5");
    checkNear(nearAt(near, 14, 0, 0), 1.0f, "start visited=1");
    checkNear(nearAt(near, 15, 0, 0), 1.0f, "start reachable_in_time=1");
    checkNear(nearAt(near, 16, 0, 0), 0.0f, "start time_from_here=0");
    // distToExit from (0,0) = 2 + 1 + 2 = 5 -> 5/35.
    checkNear(nearAt(near, 17, 0, 0), 5.0f / 35.0f, "start time_to_exit=5/35");
    // slack = 12 - 0 - 5 = 7 -> 7/37.
    checkNear(nearAt(near, 18, 0, 0), 7.0f / 37.0f, "start slack=7/37");

    // Tile (1, 0): hazard -1, monster -6 (positive 6/10), gold 8/10, unvisited.
    checkNear(nearAt(near, 9, 0, 1), -0.1f, "(1,0) environment=-1/10");
    checkNear(nearAt(near, 10, 0, 1), 0.6f, "(1,0) monster_damage=+6/10");
    checkNear(nearAt(near, 11, 0, 1), 0.0f, "(1,0) potion_healing=0");
    checkNear(nearAt(near, 12, 0, 1), 0.8f, "(1,0) gold=8/10");
    checkNear(nearAt(near, 14, 0, 1), 0.0f, "(1,0) visited=0");
    checkNear(nearAt(near, 16, 0, 1), 2.0f / 32.0f, "(1,0) time_from_here=2/32");
    checkNear(nearAt(near, 17, 0, 1), 3.0f / 33.0f, "(1,0) time_to_exit=3/33");
    checkNear(nearAt(near, 18, 0, 1), 7.0f / 37.0f, "(1,0) slack=7/37");

    // Tile (2, 0): potion +5/10.
    checkNear(nearAt(near, 11, 0, 2), 0.5f, "(2,0) potion_healing=5/10");

    // Exit (3, 0): exit=1, time_from_here=5/35, time_to_exit=0, slack=7/37.
    checkNear(nearAt(near, 13, 0, 3), 1.0f, "exit flag=1");
    checkNear(nearAt(near, 16, 0, 3), 5.0f / 35.0f, "exit time_from_here=5/35");
    checkNear(nearAt(near, 17, 0, 3), 0.0f, "exit time_to_exit=0");
    checkNear(nearAt(near, 18, 0, 3), 7.0f / 37.0f, "exit slack=7/37");

    // Trapped tile (1, 1): reachable from start (cost 1+1=2), but cannot reach exit -> slack = -1.
    checkNear(nearAt(near, 15, 1, 1), 1.0f, "(1,1) reachable from here in time");
    checkNear(nearAt(near, 16, 1, 1), 2.0f / 32.0f, "(1,1) time_from_here=2/32");
    checkNear(nearAt(near, 17, 1, 1), 1.0f, "(1,1) time_to_exit unreachable=1");
    checkNear(nearAt(near, 18, 1, 1), -1.0f, "(1,1) slack impossible=-1");

    // Completely unreachable tile (3, 1): both times 1, slack -1.
    checkNear(nearAt(near, 15, 1, 3), 0.0f, "(3,1) unreachable in time=0");
    checkNear(nearAt(near, 16, 1, 3), 1.0f, "(3,1) time_from_here unreachable=1");
    checkNear(nearAt(near, 17, 1, 3), 1.0f, "(3,1) time_to_exit unreachable=1");
    checkNear(nearAt(near, 18, 1, 3), -1.0f, "(3,1) slack impossible=-1");

    // Far view center cell (0,0) covers offsets [-2..2]x[-2..2], so all 6 tiles except (3,0),(3,1).
    // Wait: floor in [-2..2]: (0,0),(1,0),(2,0),(0,1),(1,1) = 5 floor tiles.
    checkNear(farAt(far, 0, 0, 0), 5.0f / 25.0f, "far center floor count=5/25");
    checkNear(farAt(far, 1, 0, 0), (8.0f + 4.0f) / 50.0f, "far center remaining gold=12/50");
    checkNear(farAt(far, 2, 0, 0), 8.0f / 50.0f, "far center reachable gold=8/50");
    checkNear(farAt(far, 3, 0, 0), 6.0f / 50.0f, "far center monster dmg=6/50");
    checkNear(farAt(far, 4, 0, 0), 5.0f / 50.0f, "far center potion heal=5/50");
    checkNear(farAt(far, 5, 0, 0), -1.0f / 50.0f, "far center env sum=-1/50");
    checkNear(farAt(far, 6, 0, 0), 0.0f, "far center has no exit");
    checkNear(farAt(far, 7, 0, 0), 0.0f, "far center min time=0");
    checkNear(farAt(far, 8, 0, 0), 7.0f / 37.0f, "far center max slack=7/37");

    // Far view cell (0, +1) covers dx in [3..7], dy in [-2..2]: tiles (3,0) exit and (3,1) unreachable.
    checkNear(farAt(far, 0, 0, 1), 2.0f / 25.0f, "far right floor count=2/25");
    checkNear(farAt(far, 1, 0, 1), 3.0f / 50.0f, "far right remaining gold=3/50");
    checkNear(farAt(far, 2, 0, 1), 0.0f, "far right reachable gold=0");
    checkNear(farAt(far, 5, 0, 1), 2.0f / 50.0f, "far right env sum=+2/50");
    checkNear(farAt(far, 6, 0, 1), 1.0f, "far right contains exit");
    checkNear(farAt(far, 7, 0, 1), 5.0f / 35.0f, "far right min time=5/35");
    checkNear(farAt(far, 8, 0, 1), 7.0f / 37.0f, "far right max slack=7/37");

    // Empty far view cell (-1, -1) -> min_time=1, max_slack=-1.
    checkNear(farAt(far, 7, -1, -1), 1.0f, "empty far cell min_time=1");
    checkNear(farAt(far, 8, -1, -1), -1.0f, "empty far cell max_slack=-1");

    // Numbers at start.
    checkNear(nums[0], 12.0f / 42.0f, "num[0] timeLeft squashed");
    checkNear(nums[1], 12.0f / 1000.0f, "num[1] timeLeft/1000");
    checkNear(nums[2], 20.0f / 20.0f, "num[2] health/20");
    checkNear(nums[3], 1.0f, "num[3] health/maxHealth");
    checkNear(nums[4], 20.0f / 20.0f, "num[4] maxHealth/20");
    checkNear(nums[5], 0.0f, "num[5] gold/100");
    checkNear(nums[6], 5.0f / 35.0f, "num[6] time to exit squashed");
    checkNear(nums[7], 7.0f / 37.0f, "num[7] exit slack squashed");
    checkNear(nums[8], 8.0f / 108.0f, "num[8] reachable gold squashed");
    checkNear(nums[9], 0.0f, "num[9] fraction gold collected");
    checkNear(nums[10], std::sqrt(40.0f) / 50.0f, "num[10] reward scale");

    // Step Right onto (1,0): visits (1,0), takes -1 env and -6 monster (HP 13), collects 8 gold, timeLeft 10.
    check(level.step(s, Direction::Right), "move right onto (1,0)");
    computeObservation(level, s, near.data(), far.data(), nums.data());
    // Now centered at (1,0): (1,0) is at offset (0,0)!
    checkNear(nearAt(near, 9, 0, 0), -0.1f, "after visit env stays -1/10");
    checkNear(nearAt(near, 10, 0, 0), 0.0f, "after visit monster cleared=0");
    checkNear(nearAt(near, 12, 0, 0), 0.0f, "after visit gold cleared=0");
    checkNear(nearAt(near, 14, 0, 0), 1.0f, "after visit visited=1");
    checkNear(nums[2], 13.0f / 20.0f, "after visit health=13/20");
    checkNear(nums[5], 8.0f / 100.0f, "after visit gold=8/100");
    checkNear(nums[8], 0.0f, "after visit reachable gold=0");
    // totalGold = 8 + 4 + 3 = 15.
    checkNear(nums[9], 8.0f / 15.0f, "after visit gold fraction=8/15");
    // slack of going straight to exit from (1,0): timeLeft=10, distToExit=3 -> slack=7.
    checkNear(nums[7], 7.0f / 37.0f, "after visit exit slack=7/37");
}

void testSafeSearchFromDefeatedMonster() {
    // Monster at (1,0) deals -8 on HP 10. Initially visiting (1,0) twice is unsafe (conservative).
    // Once (1,0) is visited, safeSearchFrom must treat the monster as defeated (0 damage).
    Dungeon d(3, 1);
    for (int x = 0; x < 3; ++x) d.set({x, 0}, Tile::Floor);
    d.setSpawn({0, 0});
    Level level(std::move(d));
    level.setExit({2, 0});
    level.setMaxHealth(10);
    level.setTimeLimit(10);
    level.setContents({1, 0}, TileContents{0, -8, 5});

    State s = level.initialState();
    check(level.step(s, Direction::Right), "visit monster tile");
    check(s.health == 2 && s.visited[level.index({1, 0})], "monster dealt 8 and marked visited");
    check(level.step(s, Direction::Left), "return to start at 2 HP");

    const SafeSearchResult res = safeSearchFrom(level, s);
    check(res.arrivalTimes[level.index({2, 0})].has_value(),
          "safeSearchFrom ignores defeated monster");
    check(res.arrivalTimes[level.index({2, 0})] == 2,
          "safeSearchFrom reaches exit in 2 through defeated monster");
    const auto route = res.routeTo(level, {2, 0});
    check(route.has_value() && route->size() == 2 && (*route)[0] == Direction::Right &&
              (*route)[1] == Direction::Right,
          "routeTo rebuilds path through defeated monster");
}

void testGreedyPlayer() {
    const LevelConfig tinyCfg = stageConfig(static_cast<int>(Stage::Tiny));
    for (std::uint64_t seed = 0; seed < 200; ++seed) {
        const Level level = generateLevel(seed, tinyCfg);
        const Solution opt = solveExactly(level);
        State s = level.initialState();
        GreedyPlayer player;
        while (s.status == Status::Exploring) {
            const Direction move = player.nextMove(level, s);
            check(level.step(s, move), "tiny seed " + std::to_string(seed) + ": legal greedy move");
        }
        check(s.status == Status::Escaped,
              "tiny seed " + std::to_string(seed) + ": greedy escapes alive");
        check(score(s) <= opt.bestScore,
              "tiny seed " + std::to_string(seed) + ": greedy score <= optimal");
    }

    const LevelConfig fullCfg = stageConfig(static_cast<int>(Stage::Full));
    for (std::uint64_t seed = 0; seed < 50; ++seed) {
        const Level level = generateLevel(seed, fullCfg);
        State s = level.initialState();
        GreedyPlayer player;
        while (s.status == Status::Exploring) {
            const Direction move = player.nextMove(level, s);
            check(level.step(s, move), "full seed " + std::to_string(seed) + ": legal greedy move");
        }
        check(s.status == Status::Escaped,
              "full seed " + std::to_string(seed) + ": greedy escapes alive");
    }
}

void testBatchEnvDeterminismAndInvariants() {
    constexpr int kN = 16;
    constexpr int kSteps = 60;
    const std::vector<float> weights{1.0f, 1.0f, 1.0f, 0.0f, 0.0f};

    auto runRollout = [&](int threads) {
        BatchEnv env(kN, threads, 987654321ULL, weights);
        std::vector<float> near(kN * kNearElements);
        std::vector<float> far(kN * kFarElements);
        std::vector<float> nums(kN * kNumberFeatures);
        std::vector<std::uint8_t> mask(kN * kNumActions);
        std::vector<float> rew(kN);
        std::vector<std::uint8_t> done(kN);
        std::vector<std::int32_t> infoScore(kN), infoGold(kN), infoStatus(kN), infoMoves(kN),
            infoStage(kN), infoTotalGold(kN);
        std::vector<std::uint64_t> infoSeed(kN);
        std::vector<std::int32_t> actions(kN);

        StepBuffers bufs{near.data(),      far.data(),       nums.data(),      mask.data(),
                         rew.data(),       done.data(),      infoScore.data(), infoGold.data(),
                         infoStatus.data(), infoMoves.data(), infoSeed.data(), infoStage.data(),
                         infoTotalGold.data()};

        env.reset(near.data(), far.data(), nums.data(), mask.data());
        Random rng(555);
        std::vector<float> runningReward(kN, 0.0f);
        std::vector<std::uint64_t> trace;

        for (int step = 0; step < kSteps; ++step) {
            for (int i = 0; i < kN; ++i) {
                std::vector<int> legal;
                for (int a = 0; a < kNumActions; ++a) {
                    if (mask[i * kNumActions + a]) legal.push_back(a);
                }
                check(!legal.empty(), "legal mask is never empty");
                actions[i] = legal[rng.below(legal.size())];
            }

            env.step(actions.data(), bufs);

            for (int i = 0; i < kN; ++i) {
                runningReward[i] += rew[i];
                if (done[i]) {
                    check(infoSeed[i] >= BatchEnv::kMinTrainSeed,
                          "training seed >= 1,000,000");
                    check(std::fabs(runningReward[i] - static_cast<float>(infoScore[i])) < 1e-4f,
                          "episode rewards sum to reported score");
                    runningReward[i] = 0.0f;
                    trace.push_back(infoSeed[i]);
                    trace.push_back(static_cast<std::uint64_t>(infoScore[i]));
                }
            }
        }

        // Verify illegal action throws.
        int badEnv = 0;
        int badAction = -1;
        for (int a = 0; a < kNumActions; ++a) {
            if (!mask[badEnv * kNumActions + a]) {
                badAction = a;
                break;
            }
        }
        if (badAction >= 0) {
            std::vector<std::int32_t> badActions = actions;
            for (int i = 0; i < kN; ++i) {
                for (int a = 0; a < kNumActions; ++a) {
                    if (mask[i * kNumActions + a]) {
                        badActions[i] = a;
                        break;
                    }
                }
            }
            badActions[badEnv] = badAction;
            bool threw = false;
            try {
                env.step(badActions.data(), bufs);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "illegal action throws std::invalid_argument");
        }

        struct Result {
            std::vector<float> near;
            std::vector<float> far;
            std::vector<float> nums;
            std::vector<std::uint8_t> mask;
            std::vector<std::uint64_t> trace;
        };
        return Result{std::move(near), std::move(far), std::move(nums), std::move(mask),
                      std::move(trace)};
    };

    const auto r1 = runRollout(1);
    const auto r8 = runRollout(8);
    check(r1.near == r8.near, "1 thread and 8 threads give identical near obs");
    check(r1.far == r8.far, "1 thread and 8 threads give identical far obs");
    check(r1.nums == r8.nums, "1 thread and 8 threads give identical numbers obs");
    check(r1.mask == r8.mask, "1 thread and 8 threads give identical legal masks");
    check(r1.trace == r8.trace, "1 thread and 8 threads give identical episode trace");

    // Verify legal mask equals Level::legalMoves on a generated level.
    {
        const Level level = generateLevel(42, stageConfig(static_cast<int>(Stage::Tiny)));
        const std::vector<EvalEpisodeSpec> specs{{static_cast<int>(Stage::Tiny), 42}};
        BatchEnv env(1, 1, specs);
        std::vector<float> near(kNearElements);
        std::vector<float> far(kFarElements);
        std::vector<float> nums(kNumberFeatures);
        std::vector<std::uint8_t> mask(kNumActions);
        std::vector<float> rew(1);
        std::vector<std::uint8_t> done(1);
        env.reset(near.data(), far.data(), nums.data(), mask.data());

        State s = level.initialState();
        Random rng(7);
        while (s.status == Status::Exploring) {
            const auto legal = level.legalMoves(s);
            std::uint8_t expected[4] = {0, 0, 0, 0};
            for (const Direction d : legal) expected[static_cast<int>(d)] = 1;
            for (int a = 0; a < 4; ++a) {
                check(mask[a] == expected[a], "BatchEnv mask matches Level::legalMoves");
            }
            const Direction move = legal[rng.below(legal.size())];
            level.step(s, move);
            std::int32_t act = static_cast<std::int32_t>(move);
            StepBuffers bufs{near.data(), far.data(), nums.data(), mask.data(), rew.data(),
                             done.data()};
            env.step(&act, bufs);
        }
        check(done[0] == 1, "eval env reports done=1 when finished");
        check(mask[0] == 1 && mask[1] == 0 && mask[2] == 0 && mask[3] == 0,
              "finished eval env has dummy mask [1,0,0,0]");
        std::int32_t noop = 0;
        StepBuffers bufs{near.data(), far.data(), nums.data(), mask.data(), rew.data(),
                         done.data()};
        env.step(&noop, bufs);
        check(rew[0] == 0.0f && done[0] == 1, "stepping finished eval env yields reward 0, done 1");
    }
}

void testTrainingLevelsDoNotRepeat() {
    constexpr int kN = 256;
    const std::vector<float> weights{1.0f};
    std::vector<float> near(kN * kNearElements), far(kN * kFarElements);
    std::vector<float> nums(kN * kNumberFeatures), rewards(kN);
    std::vector<std::uint8_t> mask(kN * kNumActions), dones(kN);
    std::vector<std::uint64_t> infoSeed(kN);
    for (const std::uint64_t envSeed : {1ULL, 1234ULL, 1048577ULL}) {
        BatchEnv env(kN, 0, envSeed, weights);
        env.reset(near.data(), far.data(), nums.data(), mask.data());
        StepBuffers bufs{};
        bufs.nearOut = near.data();
        bufs.farOut = far.data();
        bufs.numbersOut = nums.data();
        bufs.legalMask = mask.data();
        bufs.rewards = rewards.data();
        bufs.dones = dones.data();
        bufs.infoSeed = infoSeed.data();
        Random rng(envSeed);
        std::vector<std::int32_t> actions(kN);
        std::vector<std::uint64_t> seen;
        for (int step = 0; step < 100; ++step) {
            for (int i = 0; i < kN; ++i) {
                do {
                    actions[i] = static_cast<std::int32_t>(rng.below(kNumActions));
                } while (!mask[i * kNumActions + actions[i]]);
            }
            env.step(actions.data(), bufs);
            for (int i = 0; i < kN; ++i) {
                if (dones[i]) seen.push_back(infoSeed[i]);
            }
        }
        std::ranges::sort(seen);
        check(seen.size() > 500 && std::ranges::adjacent_find(seen) == seen.end(),
              "every training episode gets its own level, env seed " + std::to_string(envSeed));
    }
}

void testVariedConditions() {
    for (int stage = 0; stage < static_cast<int>(kBaseStageCount); ++stage) {
        const LevelConfig base = stageConfig(stage);
        double slackLow = 1e9, slackHigh = 0.0, monstersHigh = 0.0, hazardsHigh = 0.0;
        for (std::uint64_t seed = 0; seed < 2000; ++seed) {
            const LevelConfig c = variedConfig(base, seed);
            check(c.timeSlack == variedConfig(base, seed).timeSlack, "varied config is repeatable");
            check(c.layout.width == base.layout.width && c.goldChance == base.goldChance,
                  "only time and danger vary");
            slackLow = std::min(slackLow, c.timeSlack);
            slackHigh = std::max(slackHigh, c.timeSlack);
            monstersHigh = std::max(monstersHigh, c.monsterChance);
            hazardsHigh = std::max(hazardsHigh, c.hazardChance);
        }
        check(slackLow < 2.1 && slackHigh > 6.9, "time limits cover the whole range");
        check(slackHigh < makeStageConfig(Stage::Loose).timeSlack, "loose stays untrained");
        check(monstersHigh < makeStageConfig(Stage::Deadly).monsterChance &&
                  hazardsHigh < makeStageConfig(Stage::Deadly).hazardChance,
              "deadly stays untrained");
    }

    // The setting must reach the levels that training actually plays.
    const std::vector<float> weights{0.0f, 1.0f};
    std::vector<float> near(64 * kNearElements), far(64 * kFarElements);
    std::vector<float> plain(64 * kNumberFeatures), varied(64 * kNumberFeatures);
    std::vector<std::uint8_t> mask(64 * kNumActions);
    BatchEnv a(64, 0, 7, weights), b(64, 0, 7, weights);
    b.setVaryConditions(true);
    a.reset(near.data(), far.data(), plain.data(), mask.data());
    b.reset(near.data(), far.data(), varied.data(), mask.data());
    check(plain != varied, "training episodes use the varied conditions");
}

void testSafeMovesMatchesReference() {
    const std::vector<Stage> stages{Stage::Tiny,  Stage::Small, Stage::Medium, Stage::Large,
                                    Stage::Full,  Stage::Tight, Stage::Deadly};
    Random rng(202604);
    int checkedStates = 0;

    for (const Stage st : stages) {
        const LevelConfig cfg = stageConfig(static_cast<int>(st));
        const int levels = (st == Stage::Full || st == Stage::Tight || st == Stage::Deadly) ? 80 : 120;
        const int statesPerLevel = (st == Stage::Full || st == Stage::Tight || st == Stage::Deadly) ? 40 : 25;

        for (int l = 0; l < levels; ++l) {
            const Level level = generateLevel(5000ULL + static_cast<std::uint64_t>(st) * 1000 + l, cfg);
            LevelCache lc;
            lc.build(level);
            SafeMoveCache cache;
            cache.resetEpisode();

            State s = level.initialState();
            for (int step = 0; step < statesPerLevel && s.status == Status::Exploring; ++step) {
                const auto ref = safeMovesReference(level, s);
                const auto fast = safeMoves(level, s, &lc, &cache);
                if (fast != ref) {
                    check(false, "safeMoves mismatch on stage " +
                                     std::string(stageName(static_cast<int>(st))) + " level " +
                                     std::to_string(l) + " step " + std::to_string(step));
                    return;
                }
                ++checkedStates;

                // Pick mostly safe moves (so the cached route is exercised), plus occasional
                // legal moves (including unsafe ones) to test cache invalidation.
                std::vector<int> safeDirs;
                std::vector<int> legalDirs;
                for (int d = 0; d < 4; ++d) {
                    if (fast[d]) safeDirs.push_back(d);
                    if (level.travelTime(s.position, static_cast<Direction>(d)) != kImpassable) {
                        legalDirs.push_back(d);
                    }
                }
                check(!safeDirs.empty(), "safeMoves is never empty for exploring state");
                const bool pickAnyLegal = (rng.below(10) == 0);
                const auto& pool = pickAnyLegal ? legalDirs : safeDirs;
                const Direction move = static_cast<Direction>(pool[rng.below(pool.size())]);
                level.step(s, move);
                cache.onStep(level, move, s);
            }

            // Also verify fresh call without cache matches reference on a final exploring state.
            if (s.status == Status::Exploring) {
                const auto ref = safeMovesReference(level, s);
                const auto fastNoCache = safeMoves(level, s, &lc, nullptr);
                check(fastNoCache == ref, "safeMoves without cache matches reference");
            }
        }
    }

    check(checkedStates >= 20000,
          "checked at least 20,000 states (got " + std::to_string(checkedStates) + ")");
    std::cout << "  safeMoves verified on " << checkedStates << " states\n";
}

void testSafeMaskRandomPlayerAlwaysEscapes() {
    Random rng(4242);
    for (int st = 0; st < static_cast<int>(kBaseStageCount); ++st) {
        const LevelConfig cfg = stageConfig(st);
        const int numLevels = 300;
        for (int l = 0; l < numLevels; ++l) {
            const Level level = generateLevel(20000ULL + static_cast<std::uint64_t>(st) * 1000 + l, cfg);
            LevelCache lc;
            lc.build(level);
            SafeMoveCache cache;
            cache.resetEpisode();

            State s = level.initialState();
            const int maxMoves = level.timeLimit() + 1;
            int moves = 0;
            while (s.status == Status::Exploring && moves < maxMoves) {
                const auto mask = safeMoves(level, s, &lc, &cache);
                std::vector<int> choices;
                for (int d = 0; d < 4; ++d) {
                    if (mask[d]) choices.push_back(d);
                }
                check(!choices.empty(), "safe mask non-empty");
                const Direction move = static_cast<Direction>(choices[rng.below(choices.size())]);
                check(level.step(s, move), "safe move is legal");
                cache.onStep(level, move, s);
                ++moves;
            }
            check(s.status == Status::Escaped,
                  "random safe-mask player escaped stage " + std::string(stageName(st)) +
                      " level " + std::to_string(l));
        }
    }
}

void testBatchEnvSafeMaskBehavior() {
    const std::vector<float> weights{1.0f, 1.0f, 0.0f, 0.0f, 0.0f};
    constexpr int kN = 8;
    std::vector<float> near(kN * kNearElements), far(kN * kFarElements);
    std::vector<float> nums(kN * kNumberFeatures), rew(kN);
    std::vector<std::uint8_t> mask(kN * kNumActions), done(kN);

    // Mask off matches plain legal mask; setSafeMask after reset throws.
    {
        BatchEnv env(kN, 2, 123, weights);
        env.reset(near.data(), far.data(), nums.data(), mask.data());
        bool threw = false;
        try {
            env.setSafeMask(true);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "setSafeMask after reset() throws");
    }

    // Eval mode with safe mask on: random player escapes every level and finished slot keeps [1,0,0,0].
    {
        std::vector<EvalEpisodeSpec> specs;
        for (int i = 0; i < kN; ++i) {
            specs.push_back(EvalEpisodeSpec{static_cast<int>(Stage::Small),
                                            static_cast<std::uint64_t>(700 + i)});
        }
        BatchEnv env(kN, 2, specs);
        env.setSafeMask(true);
        env.reset(near.data(), far.data(), nums.data(), mask.data());

        std::vector<std::int32_t> status(kN, 0), actions(kN, 0);
        std::vector<bool> finished(kN, false);
        StepBuffers bufs{};
        bufs.nearOut = near.data();
        bufs.farOut = far.data();
        bufs.numbersOut = nums.data();
        bufs.legalMask = mask.data();
        bufs.rewards = rew.data();
        bufs.dones = done.data();
        bufs.infoStatus = status.data();

        Random rng(99);
        for (int step = 0; step < 500; ++step) {
            bool allDone = true;
            for (int i = 0; i < kN; ++i) {
                if (finished[i]) {
                    check(mask[i * 4 + 0] == 1 && mask[i * 4 + 1] == 0 &&
                              mask[i * 4 + 2] == 0 && mask[i * 4 + 3] == 0,
                          "finished eval slot keeps [1,0,0,0] with safe mask");
                    actions[i] = 0;
                    continue;
                }
                allDone = false;
                std::vector<int> choices;
                for (int d = 0; d < 4; ++d) {
                    if (mask[i * 4 + d]) choices.push_back(d);
                }
                check(!choices.empty(), "eval safe mask non-empty");
                actions[i] = choices[rng.below(choices.size())];
            }
            if (allDone) break;
            env.step(actions.data(), bufs);
            for (int i = 0; i < kN; ++i) {
                if (done[i] && !finished[i]) {
                    check(status[i] == static_cast<std::int32_t>(Status::Escaped),
                          "eval safe mask episode escaped");
                    finished[i] = true;
                }
            }
        }
        for (int i = 0; i < kN; ++i) {
            check(finished[i], "eval safe mask episode finished");
        }
    }

    // step() still accepts a legal-but-unsafe move when safe mask is enabled.
    {
        // Construct/find a tiny/tight state where some legal move is unsafe.
        bool verified = false;
        for (std::uint64_t seed = 0; seed < 200 && !verified; ++seed) {
            const EvalEpisodeSpec spec{static_cast<int>(Stage::Tight), seed};
            const Level level = generateLevel(seed, stageConfig(spec.stage));
            LevelCache lc;
            lc.build(level);
            State s = level.initialState();
            Random rng(seed + 11);
            std::vector<Direction> prefix;
            while (s.status == Status::Exploring && prefix.size() < 200) {
                const auto safe = safeMovesReference(level, s);
                int unsafeLegal = -1;
                int safeDir = -1;
                for (int d = 0; d < 4; ++d) {
                    if (level.travelTime(s.position, static_cast<Direction>(d)) != kImpassable) {
                        if (safe[d]) {
                            safeDir = d;
                        } else {
                            unsafeLegal = d;
                        }
                    }
                }
                if (unsafeLegal >= 0 && safeDir >= 0) {
                    BatchEnv env(1, 1, std::vector<EvalEpisodeSpec>{spec});
                    env.setSafeMask(true);
                    std::vector<float> n1(kNearElements), f1(kFarElements), num1(kNumberFeatures), r1(1);
                    std::vector<std::uint8_t> m1(4), d1(1);
                    env.reset(n1.data(), f1.data(), num1.data(), m1.data());
                    StepBuffers b1{n1.data(), f1.data(), num1.data(), m1.data(), r1.data(), d1.data()};
                    for (const Direction pdir : prefix) {
                        std::int32_t act = static_cast<std::int32_t>(pdir);
                        env.step(&act, b1);
                    }
                    check(m1[unsafeLegal] == 0, "unsafe legal move is masked out");
                    std::int32_t act = unsafeLegal;
                    bool threw = false;
                    try {
                        env.step(&act, b1);
                    } catch (const std::invalid_argument&) {
                        threw = true;
                    }
                    check(!threw, "step() still accepts legal-but-unsafe move when safe mask is on");
                    verified = true;
                    break;
                }
                const auto legal = level.legalMoves(s);
                if (legal.empty()) break;
                const Direction next = safeDir >= 0 ? static_cast<Direction>(safeDir)
                                                    : legal[rng.below(legal.size())];
                level.step(s, next);
                prefix.push_back(next);
            }
        }
        check(verified, "found a legal-but-unsafe move to test step() validation");
    }
}

void testTeacherDeterminismAndCorrectness() {
    constexpr int kN = 16;
    constexpr int kSteps = 40;
    const std::vector<float> weights{0.5f, 0.5f, 0.0f, 0.0f, 0.0f};

    auto allocBuf = [&]() {
        struct Bufs {
            std::vector<float> near, far, nums, rew;
            std::vector<std::uint8_t> mask, done;
            std::vector<std::int32_t> score, gold, status, moves, stage, totalGold;
            std::vector<std::uint64_t> seed;
            StepBuffers raw;
        };
        Bufs b;
        b.near.resize(kN * kNearElements);
        b.far.resize(kN * kFarElements);
        b.nums.resize(kN * kNumberFeatures);
        b.rew.resize(kN);
        b.mask.resize(kN * kNumActions);
        b.done.resize(kN);
        b.score.resize(kN);
        b.gold.resize(kN);
        b.status.resize(kN);
        b.moves.resize(kN);
        b.stage.resize(kN);
        b.totalGold.resize(kN);
        b.seed.resize(kN);
        b.raw = StepBuffers{b.near.data(), b.far.data(), b.nums.data(), b.mask.data(),
                            b.rew.data(), b.done.data(), b.score.data(), b.gold.data(),
                            b.status.data(), b.moves.data(), b.seed.data(), b.stage.data(),
                            b.totalGold.data()};
        return b;
    };

    BatchEnv envPlain(kN, 2, 77777ULL, weights);
    BatchEnv envTeacher(kN, 2, 77777ULL, weights);
    auto bPlain = allocBuf();
    auto bTeacher = allocBuf();

    envPlain.reset(bPlain.near.data(), bPlain.far.data(), bPlain.nums.data(), bPlain.mask.data());
    envTeacher.reset(bTeacher.near.data(), bTeacher.far.data(), bTeacher.nums.data(),
                     bTeacher.mask.data());

    // Verify teacher at start state matches independent greedy playout from initial state
    // and that return equals greedy_score - 0 (starting value is 0 gold while exploring).
    std::vector<std::uint8_t> allSel(kN, 1);
    std::vector<std::int32_t> tAct(kN, -99);
    std::vector<float> tRet(kN, -99.0f);
    envTeacher.teacher(allSel.data(), tAct.data(), tRet.data());
    for (int i = 0; i < kN; ++i) {
        check(tAct[i] >= 0 && tAct[i] < 4, "teacher action in [0,3]");
        check(bTeacher.mask[i * 4 + tAct[i]] == 1, "teacher action is legal");
    }

    // Track current (stage, seed) and replay prefix to compare teacher mid-episode against
    // an independent GreedyPlayer playout.
    std::vector<std::uint8_t> sel(kN, 0);
    Random rng(1357);
    std::vector<std::int32_t> actions(kN);

    for (int step = 0; step < kSteps; ++step) {
        for (int i = 0; i < kN; ++i) {
            sel[i] = (rng.below(4) == 0) ? 1 : 0;
        }
        envTeacher.teacher(sel.data(), tAct.data(), tRet.data());
        for (int i = 0; i < kN; ++i) {
            if (!sel[i]) {
                check(tAct[i] == -1 && tRet[i] == 0.0f, "unselected teacher outputs (-1, 0)");
            } else {
                check(tAct[i] >= 0 && tAct[i] < 4, "selected teacher outputs valid action");
                check(bTeacher.mask[i * 4 + tAct[i]] == 1, "selected teacher action is legal");
            }
        }

        for (int i = 0; i < kN; ++i) {
            std::vector<int> legal;
            for (int d = 0; d < 4; ++d) {
                if (bPlain.mask[i * 4 + d]) legal.push_back(d);
            }
            actions[i] = legal[rng.below(legal.size())];
        }
        envPlain.step(actions.data(), bPlain.raw);
        envTeacher.step(actions.data(), bTeacher.raw);

        check(bPlain.near == bTeacher.near, "teacher leaves near obs bit-identical");
        check(bPlain.far == bTeacher.far, "teacher leaves far obs bit-identical");
        check(bPlain.nums == bTeacher.nums, "teacher leaves numbers bit-identical");
        check(bPlain.mask == bTeacher.mask, "teacher leaves legal mask bit-identical");
        check(bPlain.rew == bTeacher.rew, "teacher leaves rewards bit-identical");
        check(bPlain.done == bTeacher.done, "teacher leaves dones bit-identical");
        check(bPlain.score == bTeacher.score, "teacher leaves scores bit-identical");
        check(bPlain.seed == bTeacher.seed, "teacher leaves seeds bit-identical");
    }

    // The fast playout (with a LevelCache) must play exactly like the plain one, also when time or
    // health is short.
    for (const Stage stage : {Stage::Tiny, Stage::Small, Stage::Medium, Stage::Large, Stage::Full,
                              Stage::Tight, Stage::Deadly}) {
        for (std::uint64_t seed = 0; seed < 12; ++seed) {
            const Level level = generateLevel(seed, stageConfig(static_cast<int>(stage)));
            LevelCache levelCache;
            levelCache.build(level);
            Random random(seed);
            State from = level.initialState();
            for (std::size_t skip = random.below(60); skip > 0; --skip) {
                State next = from;
                const auto moves = level.legalMoves(from);
                level.step(next, moves[random.below(moves.size())]);
                if (next.status != Status::Exploring || level.legalMoves(next).empty()) break;
                from = next;
            }
            State plain = from, fast = from;
            GreedyPlayer a, b;
            const Direction first = a.playout(level, plain, level.timeLimit() + 1);
            check(first == b.playout(level, fast, level.timeLimit() + 1, &levelCache) &&
                      plain == fast,
                  "fast greedy playout equals the plain one");
        }
    }

    // Verify exact return match against independent GreedyPlayer playout on both start and mid-episode states.
    for (int st = 0; st < 3; ++st) {
        for (std::uint64_t seed = 100; seed < 120; ++seed) {
            const Level level = generateLevel(seed, stageConfig(st));
            State start = level.initialState();
            GreedyPlayer refPlayer;
            State refFinal = start;
            const Direction refStartMove = refPlayer.playout(level, refFinal, level.timeLimit() + 1);

            // Also verify GreedyPlayer::playout matches calling GreedyPlayer::nextMove in a loop.
            GreedyPlayer loopPlayer;
            State loopState = start;
            Direction loopFirst = loopPlayer.nextMove(level, loopState);
            check(level.step(loopState, loopFirst), "loop greedy first move legal");
            while (loopState.status == Status::Exploring) {
                const Direction mv = loopPlayer.nextMove(level, loopState);
                check(level.step(loopState, mv), "loop greedy move legal");
            }
            check(refStartMove == loopFirst, "playout first move matches nextMove loop");
            check(score(refFinal) == score(loopState), "playout final score matches nextMove loop");
            check(reward(start, refFinal) == score(loopState) - start.gold,
                  "start teacher return equals greedy_score minus starting value");

            // Check mid-episode state.
            State mid = start;
            for (int k = 0; k < 4 && mid.status == Status::Exploring; ++k) {
                const auto legal = level.legalMoves(mid);
                if (legal.empty()) break;
                level.step(mid, legal[rng.below(legal.size())]);
            }
            if (mid.status == Status::Exploring) {
                State pFinal = mid;
                GreedyPlayer gp;
                const Direction pFirst = gp.playout(level, pFinal, mid.timeLeft + 1);

                State lState = mid;
                GreedyPlayer lp;
                const Direction lFirst = lp.nextMove(level, lState);
                level.step(lState, lFirst);
                while (lState.status == Status::Exploring) {
                    level.step(lState, lp.nextMove(level, lState));
                }
                check(pFirst == lFirst, "mid-episode playout first move matches nextMove loop");
                check(reward(mid, pFinal) == reward(mid, lState),
                      "mid-episode playout return matches independent greedy playout");
            }
        }
    }

    // Verify BatchEnv::teacher rejects eval mode and pre-reset calls.
    {
        std::vector<EvalEpisodeSpec> specs{{static_cast<int>(Stage::Tiny), 1}};
        BatchEnv evalEnv(1, 1, specs);
        std::uint8_t s1 = 1;
        std::int32_t a1 = 0;
        float r1 = 0.0f;
        bool threw = false;
        try {
            evalEnv.teacher(&s1, &a1, &r1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "teacher throws in eval mode");

        BatchEnv preEnv(1, 1, 1, weights);
        threw = false;
        try {
            preEnv.teacher(&s1, &a1, &r1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "teacher throws before reset()");
    }
}

void testShopObservationAndStages() {
    check(kBaseStageCount == 5, "kBaseStageCount stays 5");
    check(kStageCount == 18, "kStageCount is 18");
    const std::array<const char*, 9> plainNames = {
        "tiny", "small", "medium", "large", "full", "tight", "loose", "deadly", "huge"};
    const std::array<const char*, 9> shopNames = {
        "shop_tiny", "shop_small", "shop_medium", "shop_large", "shop_full",
        "shop_tight", "shop_loose", "shop_deadly", "shop_huge"};
    for (int i = 0; i < 9; ++i) {
        check(std::string(stageName(i)) == plainNames[i], "plain stage name unchanged");
        check(std::string(stageName(i + 9)) == shopNames[i], "shop stage name matches");
        check(!stageConfig(i).shops.enabled, "plain stage shops disabled");
        check(stageConfig(i + 9).shops.enabled, "shop stage shops enabled");
        check(!stageInfo(i + 9).isBase, "shop stage is not base");
    }

    // trainingConfig with shopFraction = 0 reproduces plain/varied configs exactly.
    for (std::uint64_t seed = 100; seed < 120; ++seed) {
        const LevelConfig c0 = trainingConfig(static_cast<int>(Stage::Full), seed, false, 0.0);
        check(!c0.shops.enabled && c0.timeSlack == stageConfig(static_cast<int>(Stage::Full)).timeSlack,
              "trainingConfig(vary=false, shop=0) matches stageConfig");
        const LevelConfig c1 = trainingConfig(static_cast<int>(Stage::Full), seed, true, 0.0);
        const LevelConfig cv = variedConfig(stageConfig(static_cast<int>(Stage::Full)), seed);
        check(!c1.shops.enabled && c1.timeSlack == cv.timeSlack &&
                  c1.monsterChance == cv.monsterChance && c1.hazardChance == cv.hazardChance,
              "trainingConfig(vary=true, shop=0) matches variedConfig");
    }

    // trainingConfig with shopFraction > 0 keeps non-shop draws identical and varies priceScale in [0.4, 2.0].
    int shopCount = 0;
    double minPrice = 1e9, maxPrice = 0.0;
    for (std::uint64_t seed = 0; seed < 400; ++seed) {
        const LevelConfig c = trainingConfig(static_cast<int>(Stage::Full), seed, true, 0.7);
        const LevelConfig cv = variedConfig(stageConfig(static_cast<int>(Stage::Full)), seed);
        check(c.timeSlack == cv.timeSlack && c.monsterChance == cv.monsterChance &&
                  c.hazardChance == cv.hazardChance,
              "shopRandom does not perturb variedConfig draws");
        if (c.shops.enabled) {
            ++shopCount;
            check(c.shops.priceScale >= 0.4 - 1e-9 && c.shops.priceScale <= 2.0 + 1e-9,
                  "priceScale in [0.4, 2.0]");
            minPrice = std::min(minPrice, c.shops.priceScale);
            maxPrice = std::max(maxPrice, c.shops.priceScale);
        }
    }
    check(shopCount > 220 && shopCount < 340, "shopFraction=0.7 yields ~70% shops");
    check(minPrice < 0.45 && maxPrice > 1.8, "priceScale covers [0.4, 2.0]");

    // Hand-built shop observation test.
    Dungeon d(4, 1);
    for (int x = 0; x < 4; ++x) d.set({x, 0}, Tile::Floor);
    d.setSpawn({0, 0});
    Level level(std::move(d));
    level.setExit({3, 0});
    level.setMaxHealth(10);
    level.setTimeLimit(10);
    Shop shop;
    shop.position = {1, 0};
    shop.offers[0] = ShopOffer{5, 2, 2, 2};  // Time: amount 5, price 2, step 2, stock 2
    shop.offers[1] = ShopOffer{6, 3, 0, 1};  // Health: amount 6, price 3, step 0, stock 1
    level.addShop(shop);
    level.setContents({2, 0}, TileContents{0, 0, 10});

    State s = level.initialState();
    s.gold = 10;
    std::vector<float> near(kNearElements), far(kFarElements), nums(kNumberFeatures);
    computeObservation(level, s, near.data(), far.data(), nums.data());

    // shop_time_value = (5/2) / (5/2 + 1) = 5/7
    checkNear(nearAt(near, 19, 0, 1), 5.0f / 7.0f, "near shop_time_value initial");
    // shop_health_value = (6/3) / (6/3 + 1) = 2/3
    checkNear(nearAt(near, 20, 0, 1), 2.0f / 3.0f, "near shop_health_value initial");
    // far shop_count = 1 * 0.5 = 0.5
    checkNear(farAt(far, 9, 0, 0), 0.5f, "far shop_count = 0.5");
    // time_buyable_squashed = squashTime(2 * 5 = 10) = 10/40
    checkNear(nums[11], 10.0f / 40.0f, "num[11] time_buyable_squashed");
    checkNear(nums[12], 0.0f, "num[12] health_above_max = 0 at max");

    // Step onto shop and buy Time once (timeLeft becomes 9 + 5 = 14 > timeLimit 10) and Health once (16 > max 10).
    check(level.step(s, Direction::Right), "step onto shop");
    check(level.buy(s, ShopItem::Time), "buy time");
    check(level.buy(s, ShopItem::Health), "buy health");
    check(s.timeLeft == 14 && s.health == 16, "bought time > limit and health > max");

    computeObservation(level, s, near.data(), far.data(), nums.data());
    // Next time price = 2 + 2 = 4 -> rate 5/4 -> value 5/9. Health sold out -> 0.
    checkNear(nearAt(near, 19, 0, 0), 5.0f / 9.0f, "near shop_time_value after 1 buy");
    checkNear(nearAt(near, 20, 0, 0), 0.0f, "near shop_health_value sold out");
    checkNear(farAt(far, 9, 0, 0), 0.5f, "far shop_count still 0.5 (1 time left)");
    checkNear(nums[2], 16.0f * 0.05f, "health_scaled unclipped above max");
    checkNear(nums[3], 1.6f, "health_fraction unclipped > 1");
    checkNear(nums[11], 5.0f / 35.0f, "time_buyable_squashed after 1 time buy");
    checkNear(nums[12], 0.6f, "health_above_max = 0.6");
    checkNear(nums[0], 14.0f / 44.0f, "time_left_squashed > timeLimit");
    checkNear(nums[1], 0.014f, "time_left_scaled > timeLimit");

    // Buy second time unit -> shop sold out -> far shop_count = 0.
    check(level.buy(s, ShopItem::Time), "buy second time");
    computeObservation(level, s, near.data(), far.data(), nums.data());
    checkNear(nearAt(near, 19, 0, 0), 0.0f, "near shop_time_value sold out");
    checkNear(farAt(far, 9, 0, 0), 0.0f, "far shop_count 0 when sold out");
    checkNear(nums[11], 0.0f, "time_buyable_squashed 0 when sold out");

    // BatchEnv ignores purchases on shop stages (same scores as plain stages with greedy actions).
    std::vector<EvalEpisodeSpec> specsPlain{{static_cast<int>(Stage::Tiny), 5}};
    std::vector<EvalEpisodeSpec> specsShop{{static_cast<int>(Stage::ShopTiny), 5}};
    BatchEnv ePlain(1, 1, specsPlain), eShop(1, 1, specsShop);
    std::vector<float> nA(kNearElements), fA(kFarElements), uA(kNumberFeatures);
    std::vector<float> nB(kNearElements), fB(kFarElements), uB(kNumberFeatures);
    std::vector<std::uint8_t> mA(kNumActions), mB(kNumActions);
    ePlain.reset(nA.data(), fA.data(), uA.data(), mA.data());
    eShop.reset(nB.data(), fB.data(), uB.data(), mB.data());
    check(mA == mB, "BatchEnv shop_tiny mask matches tiny");
    check(uA[10] == uB[10], "BatchEnv shop_tiny reward_scale matches tiny");
}

}  // namespace

int main() {
    testVariedConditions();
    testTrainingLevelsDoNotRepeat();
    testObservationHandBuilt();
    testShopObservationAndStages();
    testSafeSearchFromDefeatedMonster();
    testGreedyPlayer();
    testBatchEnvDeterminismAndInvariants();
    testSafeMovesMatchesReference();
    testSafeMaskRandomPlayerAlwaysEscapes();
    testBatchEnvSafeMaskBehavior();
    testTeacherDeterminismAndCorrectness();

    if (failures == 0) std::cout << "All tests passed\n";
    return failures == 0 ? 0 : 1;
}
