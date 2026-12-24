// Headless checks for SafeRoute from arbitrary states, GreedyPlayer, Observation, and BatchEnv.
#include "agent/BatchEnv.h"
#include "agent/ExactSolver.h"
#include "agent/GreedyPlayer.h"
#include "agent/Observation.h"
#include "agent/Reward.h"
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

    // Off-map tile (-1, 0) from start (0,0) -> all 19 channels must be 0.
    for (int ch = 0; ch < kNearChannels; ++ch) {
        checkNear(nearAt(near, ch, 0, -1), 0.0f,
                  "off-map tile channel " + std::to_string(ch) + " is 0");
    }

    // Wall tile (2, 1) inside map -> all 19 channels must be 0.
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

}  // namespace

int main() {
    testVariedConditions();
    testTrainingLevelsDoNotRepeat();
    testObservationHandBuilt();
    testSafeSearchFromDefeatedMonster();
    testGreedyPlayer();
    testBatchEnvDeterminismAndInvariants();

    if (failures == 0) std::cout << "All tests passed\n";
    return failures == 0 ? 0 : 1;
}
