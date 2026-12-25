// Headless tests and quick throughput benchmark for DestEnv.
#include "agent/DestEnv.h"
#include "agent/GreedyPlayer.h"
#include "agent/Observation.h"
#include "agent/Reward.h"
#include "agent/Stages.h"
#include "sim/Level.h"
#include "sim/LevelGenerator.h"
#include "sim/SafeRoute.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
#include <random>
#include <set>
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

struct DestBuffers {
    std::vector<float> near;
    std::vector<float> far;
    std::vector<float> nums;
    std::vector<std::uint8_t> mask;
    std::vector<float> cand;
    std::vector<float> pair;
    std::vector<std::int32_t> cell;
    std::vector<float> rewards;
    std::vector<std::uint8_t> dones;
    std::vector<std::int32_t> score;
    std::vector<std::int32_t> gold;
    std::vector<std::int32_t> status;
    std::vector<std::int32_t> moves;
    std::vector<std::int32_t> decisions;
    std::vector<std::uint64_t> seed;
    std::vector<std::int32_t> stage;
    std::vector<std::int32_t> totalGold;

    explicit DestBuffers(int n)
        : near(static_cast<std::size_t>(n) * kNearElements),
          far(static_cast<std::size_t>(n) * kFarElements),
          nums(static_cast<std::size_t>(n) * kNumberFeatures),
          mask(static_cast<std::size_t>(n) * kDestSlots),
          cand(static_cast<std::size_t>(n) * kDestCandElements),
          pair(static_cast<std::size_t>(n) * kDestPairElements),
          cell(static_cast<std::size_t>(n) * kDestCellElements),
          rewards(static_cast<std::size_t>(n)),
          dones(static_cast<std::size_t>(n)),
          score(static_cast<std::size_t>(n)),
          gold(static_cast<std::size_t>(n)),
          status(static_cast<std::size_t>(n)),
          moves(static_cast<std::size_t>(n)),
          decisions(static_cast<std::size_t>(n)),
          seed(static_cast<std::size_t>(n)),
          stage(static_cast<std::size_t>(n)),
          totalGold(static_cast<std::size_t>(n)) {}

    DestStepBuffers stepView() {
        DestStepBuffers b;
        b.nearOut = near.data();
        b.farOut = far.data();
        b.numbersOut = nums.data();
        b.maskOut = mask.data();
        b.candOut = cand.data();
        b.pairOut = pair.data();
        b.cellOut = cell.data();
        b.rewards = rewards.data();
        b.dones = dones.data();
        b.infoScore = score.data();
        b.infoGold = gold.data();
        b.infoStatus = status.data();
        b.infoMoves = moves.data();
        b.infoDecisions = decisions.data();
        b.infoSeed = seed.data();
        b.infoStage = stage.data();
        b.infoTotalGold = totalGold.data();
        return b;
    }
};

// Plain reference Dijkstra from startIdx ignoring health, respecting direction/one-way,
// and not traversing through the exit.
std::vector<std::int64_t> refDijkstra(const Level& level, std::int32_t startIdx) {
    const Dungeon& d = level.dungeon();
    const int w = d.width();
    const int h = d.height();
    const std::size_t n = static_cast<std::size_t>(w) * h;
    constexpr std::int64_t kInf = std::numeric_limits<std::int64_t>::max() / 4;
    std::vector<std::int64_t> dist(n, kInf);
    if (startIdx < 0 || static_cast<std::size_t>(startIdx) >= n) return dist;
    const Position start{startIdx % w, startIdx / w};
    if (!d.isWalkable(start)) return dist;

    using Item = std::pair<std::int64_t, std::int32_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    dist[static_cast<std::size_t>(startIdx)] = 0;
    pq.push({0, startIdx});

    const Position exitPos = level.exit();
    while (!pq.empty()) {
        const auto [curD, u] = pq.top();
        pq.pop();
        if (curD != dist[static_cast<std::size_t>(u)]) continue;
        const Position upos{u % w, u / w};
        if (upos == exitPos) continue;
        for (const Direction dir : kAllDirections) {
            const int cost = level.travelTime(upos, dir);
            if (cost == kImpassable) continue;
            const Position vpos = neighbor(upos, dir);
            const std::int32_t v = static_cast<std::int32_t>(vpos.y * w + vpos.x);
            const std::int64_t nd = curD + cost;
            if (nd < dist[static_cast<std::size_t>(v)]) {
                dist[static_cast<std::size_t>(v)] = nd;
                pq.push({nd, v});
            }
        }
    }
    return dist;
}

float refSquashGold(int g) {
    if (g <= 0) return 0.0f;
    return static_cast<float>(g) / (static_cast<float>(g) + kGoldSquashScale);
}

void testGreedyEquivalence() {
    struct StageCase {
        Stage stage;
        int count;
    };
    const StageCase cases[] = {
        {Stage::Tiny, 100},
        {Stage::Small, 100},
        {Stage::Medium, 100},
        {Stage::Deadly, 100},
        {Stage::Full, 20},
        {Stage::Huge, 20},
    };

    for (const StageCase& sc : cases) {
        const int stageIdx = static_cast<int>(sc.stage);
        std::vector<EvalEpisodeSpec> specs;
        specs.reserve(static_cast<std::size_t>(sc.count));
        for (int i = 0; i < sc.count; ++i) {
            specs.push_back(EvalEpisodeSpec{stageIdx, static_cast<std::uint64_t>(500 + i)});
        }

        DestEnv env(sc.count, 4, specs);
        DestBuffers buf(sc.count);
        env.reset(buf.near.data(), buf.far.data(), buf.nums.data(), buf.mask.data(),
                  buf.cand.data(), buf.pair.data(), buf.cell.data());

        std::vector<std::uint8_t> doneAll(static_cast<std::size_t>(sc.count), 0);
        std::vector<Position> finalPos(static_cast<std::size_t>(sc.count));
        std::vector<int> finalTime(static_cast<std::size_t>(sc.count), 0);
        std::vector<int> finalScore(static_cast<std::size_t>(sc.count), 0);
        std::vector<std::int32_t> actions(static_cast<std::size_t>(sc.count), 0);

        for (int step = 0; step < 5000; ++step) {
            bool allDone = true;
            for (int i = 0; i < sc.count; ++i) {
                if (doneAll[static_cast<std::size_t>(i)]) {
                    actions[static_cast<std::size_t>(i)] = 0;
                    continue;
                }
                allDone = false;
                const float* slot1 =
                    buf.cand.data() + static_cast<std::size_t>(i) * kDestCandElements +
                    kDestFeatures;
                const bool hasGreedy =
                    buf.mask[static_cast<std::size_t>(i) * kDestSlots + 1] != 0 && slot1[2] > 0.5f;
                actions[static_cast<std::size_t>(i)] = hasGreedy ? 1 : 0;
            }
            if (allDone) break;

            env.step(actions.data(), buf.stepView());
            for (int i = 0; i < sc.count; ++i) {
                const std::size_t ui = static_cast<std::size_t>(i);
                if (!doneAll[ui] && buf.dones[ui]) {
                    doneAll[ui] = 1;
                    finalScore[ui] = buf.score[ui];
                    finalTime[ui] = env.envState(i).timeLeft;
                    finalPos[ui] = env.envState(i).position;
                }
            }
        }

        for (int i = 0; i < sc.count; ++i) {
            const std::size_t ui = static_cast<std::size_t>(i);
            const std::string tag =
                std::string(stageName(stageIdx)) + " seed=" + std::to_string(500 + i);
            check(doneAll[ui] != 0, "greedy finished: " + tag);

            const Level level = generateLevel(static_cast<std::uint64_t>(500 + i),
                                              stageConfig(stageIdx));
            State gState = level.initialState();
            const LevelCache& lc = env.envCache(i);
            GreedyPlayer player;
            player.playout(level, gState, std::max(1, gState.timeLeft) + 1, &lc);

            check(finalScore[ui] == score(gState),
                  "greedy score mismatch: " + tag + " got=" + std::to_string(finalScore[ui]) +
                      " exp=" + std::to_string(score(gState)));
            check(finalTime[ui] == gState.timeLeft,
                  "greedy timeLeft mismatch: " + tag + " got=" + std::to_string(finalTime[ui]) +
                      " exp=" + std::to_string(gState.timeLeft));
            check(finalPos[ui] == gState.position, "greedy position mismatch: " + tag);
        }
    }
    std::cout << "[ok] testGreedyEquivalence\n";
}

void verifyFeaturesAndPair(const DestEnv& env, const DestBuffers& buf, int envIdx,
                           const std::string& tag) {
    const Level& level = env.envLevel(envIdx);
    const State& state = env.envState(envIdx);
    const LevelCache& lc = env.envCache(envIdx);
    const int w = lc.width;
    const std::uint8_t* maskRow = buf.mask.data() + static_cast<std::size_t>(envIdx) * kDestSlots;
    const float* candRow = buf.cand.data() + static_cast<std::size_t>(envIdx) * kDestCandElements;
    const float* pairRow = buf.pair.data() + static_cast<std::size_t>(envIdx) * kDestPairElements;
    const std::int32_t* cellRow =
        buf.cell.data() + static_cast<std::size_t>(envIdx) * kDestCellElements;

    check(maskRow[0] == 1, "slot 0 always valid: " + tag);

    const std::vector<std::int64_t> exitRef = refDijkstra(level, lc.exitIdx);
    (void)exitRef;

    // Precompute reference Dijkstra for each valid non-exit slot.
    std::array<std::vector<std::int64_t>, kDestSlots> slotDists;
    for (int s = 1; s < kDestSlots; ++s) {
        if (!maskRow[s]) continue;
        slotDists[static_cast<std::size_t>(s)] = refDijkstra(level, env.envSlotTile(envIdx, s));
    }

    for (int s = 0; s < kDestSlots; ++s) {
        const float* f = candRow + static_cast<std::size_t>(s) * kDestFeatures;
        if (!maskRow[s]) {
            for (int k = 0; k < kDestFeatures; ++k) {
                check(f[k] == 0.0f, "invalid slot cand must be 0: " + tag);
            }
            check(cellRow[s * 2] == -1 && cellRow[s * 2 + 1] == -1,
                  "invalid slot cell must be -1: " + tag);
            for (int j = 0; j < kDestSlots; ++j) {
                check(pairRow[s * kDestSlots + j] == 1.0f, "invalid row pair must be 1: " + tag);
                check(pairRow[j * kDestSlots + s] == 1.0f, "invalid col pair must be 1: " + tag);
            }
            continue;
        }

        const std::int32_t tile = env.envSlotTile(envIdx, s);
        const int tx = tile % w;
        const int ty = tile / w;
        const Position tpos{tx, ty};

        State after = state;
        for (const Direction d : env.envSlotRoute(envIdx, s)) {
            const bool ok = level.step(after, d);
            check(ok, "stored route step failed: " + tag);
            if (after.status != Status::Exploring) break;
        }
        if (s == 0) {
            check(after.status == Status::Escaped, "slot 0 must escape: " + tag);
        } else {
            check(after.status == Status::Exploring, "non-exit slot must stay Exploring: " + tag);
            check(after.position == tpos, "non-exit slot ends at target tile: " + tag);
        }

        const int travelTime = state.timeLeft - after.timeLeft;
        const int goldGained = after.gold - state.gold;
        const int healthChange = after.health - state.health;
        const TileContents& tc = level.contents(tpos);
        const int tileGold = (s == 0) ? 0 : tc.gold;
        const int tileHeal = (s == 0) ? 0 : (tc.encounter > 0 ? tc.encounter : 0);
        const bool expGreedy = (s == 1 && tileGold > 0);
        const std::int32_t dExit =
            lc.distToExit[static_cast<std::size_t>(after.position.y * w + after.position.x)];
        const double rate =
            (tileGold > 0 && travelTime > 0)
                ? static_cast<double>(tileGold) / static_cast<double>(travelTime)
                : 0.0;

        checkNear(f[0], 1.0f, "valid: " + tag);
        checkNear(f[1], s == 0 ? 1.0f : 0.0f, "is_exit: " + tag);
        checkNear(f[2], expGreedy ? 1.0f : 0.0f, "is_greedy: " + tag);
        checkNear(f[3], refSquashGold(tileGold), "tile_gold: " + tag);
        checkNear(f[4], static_cast<float>(tileHeal) / static_cast<float>(lc.maxHealth),
                  "tile_healing: " + tag);
        checkNear(f[5], refSquashGold(goldGained), "gold_gained_on_route: " + tag);
        checkNear(f[6], static_cast<float>(healthChange) / static_cast<float>(lc.maxHealth),
                  "health_change_on_route: " + tag);
        checkNear(f[7], static_cast<float>(after.health) / static_cast<float>(lc.maxHealth),
                  "health_after: " + tag);
        checkNear(f[8], squashTime(travelTime), "travel_time: " + tag);
        checkNear(f[9],
                  state.timeLeft > 0 ? static_cast<float>(travelTime) / static_cast<float>(state.timeLeft)
                                     : 0.0f,
                  "travel_time_frac: " + tag);
        checkNear(f[10], squashTime(after.timeLeft), "time_left_after: " + tag);
        checkNear(f[11], squashTime(dExit), "time_to_exit_after: " + tag);
        checkNear(f[12], signedSquash(after.timeLeft - dExit), "exit_slack_after: " + tag);
        checkNear(f[13], rate > 0.0 ? static_cast<float>(rate) / (static_cast<float>(rate) + 5.0f) : 0.0f,
                  "gold_per_time: " + tag);
        const float expDx = std::max(-2.0f, std::min(2.0f, static_cast<float>(tx - state.position.x) / 60.0f));
        const float expDy = std::max(-2.0f, std::min(2.0f, static_cast<float>(ty - state.position.y) / 60.0f));
        checkNear(f[14], expDx, "dx: " + tag);
        checkNear(f[15], expDy, "dy: " + tag);

        // Verify cell coordinates.
        const int nx = tx - state.position.x + kNearRadius;
        const int ny = ty - state.position.y + kNearRadius;
        const int expNearCell =
            (nx >= 0 && nx < kNearSize && ny >= 0 && ny < kNearSize) ? (ny * kNearSize + nx) : -1;
        check(cellRow[s * 2] == expNearCell, "near cell mismatch: " + tag);
        const int ox = tx - state.position.x + kFarHalfSpan;
        const int oy = ty - state.position.y + kFarHalfSpan;
        const int expFarCell =
            (ox >= 0 && ox < kFarSize * kFarCellSize && oy >= 0 && oy < kFarSize * kFarCellSize)
                ? ((oy / kFarCellSize) * kFarSize + (ox / kFarCellSize))
                : -1;
        check(cellRow[s * 2 + 1] == expFarCell, "far cell mismatch: " + tag);

        // Verify pair row and nearby gold.
        checkNear(pairRow[s * kDestSlots + s], 0.0f, "pair diag must be 0: " + tag);
        if (s == 0) {
            checkNear(f[16], 0.0f, "exit nearby_gold_10 == 0: " + tag);
            checkNear(f[17], 0.0f, "exit nearby_gold_25 == 0: " + tag);
            for (int j = 1; j < kDestSlots; ++j) {
                checkNear(pairRow[j], 1.0f, "exit pair row off-diag must be 1: " + tag);
            }
        } else {
            const auto& dists = slotDists[static_cast<std::size_t>(s)];
            int n10 = 0;
            int n25 = 0;
            for (std::size_t u = 0; u < dists.size(); ++u) {
                if (static_cast<std::int32_t>(u) == tile) continue;
                if (dists[u] <= 25 && (u >= state.visited.size() || !state.visited[u])) {
                    const int g = lc.gold[u];
                    if (g > 0) {
                        n25 += g;
                        if (dists[u] <= 10) n10 += g;
                    }
                }
            }
            checkNear(f[16], refSquashGold(n10), "nearby_gold_10: " + tag);
            checkNear(f[17], refSquashGold(n25), "nearby_gold_25: " + tag);

            constexpr std::int64_t kInf = std::numeric_limits<std::int64_t>::max() / 4;
            for (int j = 0; j < kDestSlots; ++j) {
                if (!maskRow[j] || j == s) continue;
                const std::int32_t jTile = env.envSlotTile(envIdx, j);
                const std::int64_t d = dists[static_cast<std::size_t>(jTile)];
                const float expPair =
                    (d < kInf) ? squashTime(static_cast<int>(d)) : 1.0f;
                checkNear(pairRow[s * kDestSlots + j], expPair,
                          "pair[" + std::to_string(s) + "," + std::to_string(j) + "]: " + tag);
            }
        }
    }
}

void testRandomValidChoices() {
    struct StageCase {
        Stage stage;
        int count;
        int verifyEvery;
    };
    const StageCase cases[] = {
        {Stage::Tiny, 200, 1},
        {Stage::Small, 200, 2},
        {Stage::Medium, 200, 4},
        {Stage::Deadly, 200, 4},
        {Stage::Full, 20, 4},
    };

    std::mt19937 rng(42);
    for (const StageCase& sc : cases) {
        const int stageIdx = static_cast<int>(sc.stage);
        std::vector<EvalEpisodeSpec> specs;
        specs.reserve(static_cast<std::size_t>(sc.count));
        for (int i = 0; i < sc.count; ++i) {
            specs.push_back(EvalEpisodeSpec{stageIdx, static_cast<std::uint64_t>(2000 + i)});
        }

        DestEnv env(sc.count, 4, specs);
        DestBuffers buf(sc.count);
        env.reset(buf.near.data(), buf.far.data(), buf.nums.data(), buf.mask.data(),
                  buf.cand.data(), buf.pair.data(), buf.cell.data());

        std::vector<double> runningReward(static_cast<std::size_t>(sc.count), 0.0);
        std::vector<std::uint8_t> doneAll(static_cast<std::size_t>(sc.count), 0);
        std::vector<std::int32_t> actions(static_cast<std::size_t>(sc.count), 0);

        for (int step = 0; step < 5000; ++step) {
            bool allDone = true;
            for (int i = 0; i < sc.count; ++i) {
                const std::size_t ui = static_cast<std::size_t>(i);
                if (doneAll[ui]) {
                    actions[ui] = 0;
                    continue;
                }
                allDone = false;

                const std::uint8_t* maskRow = buf.mask.data() + ui * kDestSlots;
                check(maskRow[0] == 1, "slot 0 valid during random play");

                // Deep feature + pair verification on sampled states.
                if (i < 8 && (step % sc.verifyEvery == 0)) {
                    verifyFeaturesAndPair(
                        env, buf, i,
                        std::string(stageName(stageIdx)) + " env=" + std::to_string(i) +
                            " step=" + std::to_string(step));
                }

                std::vector<int> valid;
                for (int s = 0; s < kDestSlots; ++s) {
                    if (maskRow[s]) valid.push_back(s);
                }
                std::uniform_int_distribution<std::size_t> dist(0, valid.size() - 1);
                actions[ui] = valid[dist(rng)];
            }
            if (allDone) break;

            env.step(actions.data(), buf.stepView());
            for (int i = 0; i < sc.count; ++i) {
                const std::size_t ui = static_cast<std::size_t>(i);
                if (doneAll[ui]) continue;
                runningReward[ui] += buf.rewards[ui];
                if (buf.dones[ui]) {
                    doneAll[ui] = 1;
                    check(buf.status[ui] == static_cast<int>(Status::Escaped),
                          "random valid choice must escape: " + std::string(stageName(stageIdx)));
                    check(std::fabs(runningReward[ui] - buf.score[ui]) < 1e-4,
                          "reward sum != score: " + std::string(stageName(stageIdx)));
                    check(buf.decisions[ui] >= 1, "decisions >= 1");
                    check(buf.moves[ui] >= buf.decisions[ui], "moves >= decisions");
                }
            }
        }
        for (int i = 0; i < sc.count; ++i) {
            check(doneAll[static_cast<std::size_t>(i)] != 0,
                  "random valid finished: " + std::string(stageName(stageIdx)));
        }
    }
    std::cout << "[ok] testRandomValidChoices\n";
}

void testDeterminismAndNoRepeatSeeds() {
    const std::vector<float> weights{0.2f, 0.2f, 0.2f, 0.2f, 0.2f};
    const int n = 32;
    DestEnv env1(n, 1, 777, weights);
    DestEnv env8(n, 8, 777, weights);
    DestBuffers b1(n), b8(n);

    env1.reset(b1.near.data(), b1.far.data(), b1.nums.data(), b1.mask.data(), b1.cand.data(),
               b1.pair.data(), b1.cell.data());
    env8.reset(b8.near.data(), b8.far.data(), b8.nums.data(), b8.mask.data(), b8.cand.data(),
               b8.pair.data(), b8.cell.data());

    check(b1.near == b8.near, "1 vs 8 threads reset near");
    check(b1.far == b8.far, "1 vs 8 threads reset far");
    check(b1.nums == b8.nums, "1 vs 8 threads reset nums");
    check(b1.mask == b8.mask, "1 vs 8 threads reset mask");
    check(b1.cand == b8.cand, "1 vs 8 threads reset cand");
    check(b1.pair == b8.pair, "1 vs 8 threads reset pair");
    check(b1.cell == b8.cell, "1 vs 8 threads reset cell");

    std::set<std::uint64_t> seenSeeds;
    for (int i = 0; i < n; ++i) {
        seenSeeds.insert(env1.envState(i).status == Status::Exploring ? 0ULL : 0ULL);
    }
    seenSeeds.clear();

    std::vector<std::int32_t> actions(static_cast<std::size_t>(n), 0);
    for (int step = 0; step < 30; ++step) {
        for (int i = 0; i < n; ++i) {
            const float* slot1 = b1.cand.data() + static_cast<std::size_t>(i) * kDestCandElements +
                                 kDestFeatures;
            actions[static_cast<std::size_t>(i)] =
                (b1.mask[static_cast<std::size_t>(i) * kDestSlots + 1] && slot1[2] > 0.5f) ? 1 : 0;
        }
        env1.step(actions.data(), b1.stepView());
        env8.step(actions.data(), b8.stepView());

        check(b1.mask == b8.mask, "1 vs 8 threads step mask");
        check(b1.cand == b8.cand, "1 vs 8 threads step cand");
        check(b1.pair == b8.pair, "1 vs 8 threads step pair");
        check(b1.cell == b8.cell, "1 vs 8 threads step cell");
        check(b1.rewards == b8.rewards, "1 vs 8 threads step rewards");
        check(b1.dones == b8.dones, "1 vs 8 threads step dones");

        for (int i = 0; i < n; ++i) {
            if (b1.dones[static_cast<std::size_t>(i)]) {
                const std::uint64_t s = b1.seed[static_cast<std::size_t>(i)];
                check(s >= DestEnv::kMinTrainSeed, "train seed >= 1,000,000");
                check(seenSeeds.insert(s).second, "parallel training env repeated seed!");
            }
        }
    }
    check(!seenSeeds.empty(), "saw finished training episodes");
    std::cout << "[ok] testDeterminismAndNoRepeatSeeds (" << seenSeeds.size() << " episodes)\n";
}

void testInvalidSlotLeavesBatchUntouched() {
    const std::vector<float> weights{0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
    const int n = 8;
    DestEnv env(n, 2, 1234, weights);
    DestBuffers buf(n);
    env.reset(buf.near.data(), buf.far.data(), buf.nums.data(), buf.mask.data(), buf.cand.data(),
              buf.pair.data(), buf.cell.data());

    // Capture positions & timeLeft before bad step.
    std::vector<Position> posBefore(static_cast<std::size_t>(n));
    std::vector<int> timeBefore(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        posBefore[static_cast<std::size_t>(i)] = env.envState(i).position;
        timeBefore[static_cast<std::size_t>(i)] = env.envState(i).timeLeft;
    }

    // Find an invalid slot in the last env (small 12x12 rarely has 32 candidates).
    int badSlot = -1;
    for (int s = 1; s < kDestSlots; ++s) {
        if (!buf.mask[static_cast<std::size_t>(n - 1) * kDestSlots + s]) {
            badSlot = s;
            break;
        }
    }
    if (badSlot < 0) badSlot = 99;

    std::vector<std::int32_t> actions(static_cast<std::size_t>(n), 0);
    actions[static_cast<std::size_t>(n - 1)] = badSlot;

    bool threw = false;
    try {
        env.step(actions.data(), buf.stepView());
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "invalid slot should throw");
    for (int i = 0; i < n; ++i) {
        check(env.envState(i).position == posBefore[static_cast<std::size_t>(i)],
              "batch position untouched after invalid slot");
        check(env.envState(i).timeLeft == timeBefore[static_cast<std::size_t>(i)],
              "batch timeLeft untouched after invalid slot");
    }

    // Also test out-of-range slot.
    actions[static_cast<std::size_t>(n - 1)] = -1;
    threw = false;
    try {
        env.step(actions.data(), buf.stepView());
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "negative slot should throw");
    for (int i = 0; i < n; ++i) {
        check(env.envState(i).position == posBefore[static_cast<std::size_t>(i)],
              "batch untouched after negative slot");
    }
    std::cout << "[ok] testInvalidSlotLeavesBatchUntouched\n";
}

}  // namespace

void testOverMaxHealthSafeRoutes() {
    // 1. Hand-built: route through hazard + monster costing more than maxHealth is found
    //    when state.health allows it, and rejected when state.health <= maxHealth.
    {
        Dungeon d(5, 1);
        for (int x = 0; x < 5; ++x) d.set({x, 0}, Tile::Floor);
        d.setSpawn({0, 0});
        Level level(std::move(d));
        level.setExit({4, 0});
        level.setMaxHealth(10);
        level.setTimeLimit(20);
        level.setContents({1, 0}, TileContents{-7, 0, 0});   // hazard -7
        level.setContents({2, 0}, TileContents{0, -8, 15});  // monster -8, gold 15 (total cost 15 > 10)
        level.setContents({3, 0}, TileContents{0, 4, 0});    // potion +4 (ignored by safe search)

        State low = level.initialState();  // health = 10
        State high = level.initialState();
        high.health = 16;  // survives -7 -> 9, -8 -> 1

        LevelCache lc;
        lc.build(level);
        SafeMoveCache sc;

        check(!fastestSafeRouteFrom(level, low).has_value(),
              "over-max route not found at maxHealth");
        check(!hasSafeEscape(level, lc, low, sc),
              "hasSafeEscape false at maxHealth");

        const auto route = fastestSafeRouteFrom(level, high);
        check(route.has_value(), "over-max route found with boosted health");
        if (route) {
            State replay = high;
            for (const Direction dir : *route) check(level.step(replay, dir), "replay step ok");
            check(replay.status == Status::Escaped, "over-max route escapes");
        }
        check(hasSafeEscape(level, lc, high, sc), "hasSafeEscape true with boosted health");
        check(safeMoves(level, high, &lc, &sc) == safeMovesReference(level, high),
              "safeMoves == safeMovesReference on over-max corridor");

        // DestSlot search and candidate features stay valid and finite above maxHealth.
        DestSlot slot;
        slot.level = level;
        slot.cache.build(level);
        slot.safeCache.resetEpisode();
        slot.obsBuilder.prepare(slot.cache);
        slot.dijkDist.assign(slot.cache.tileCount, kUnreachableTime);
        slot.slotHeadOfTile.assign(slot.cache.tileCount, -1);
        std::array<std::uint8_t, kDestSlots> mask{};
        std::array<float, kDestCandElements> cand{};
        std::array<float, kDestPairElements> pair{};
        std::array<std::int32_t, kDestCellElements> cell{};
        std::array<float, kNearElements> nearBuf{};
        std::array<float, kFarElements> farBuf{};
        std::array<float, kNumberFeatures> numsBuf{};
        slot.writeObservation(high, nearBuf.data(), farBuf.data(), numsBuf.data());
        check(std::isfinite(numsBuf[3]) && numsBuf[3] > 1.0f,
              "observation health/maxHealth > 1 and finite");
        slot.buildCandidates(high, mask.data(), cand.data(), pair.data(), cell.data());
        check(mask[0] == 1 && slot.slotTile[0] == static_cast<std::int32_t>(level.index({4, 0})),
              "DestSlot finds exit through >maxHealth damage");
        check(std::isfinite(cand[6]) && std::isfinite(cand[7]),
              "DestSlot health features finite above maxHealth");
    }

    // 2. 120 random levels across several sizes with health up to maxHealth + 30.
    std::mt19937 rng(20261225);
    int totalStates = 0;
    int totalRoutes = 0;
    const Stage stages[] = {Stage::Tiny, Stage::Small, Stage::Medium, Stage::Deadly};
    for (int i = 0; i < 120; ++i) {
        const Stage st = stages[i % 4];
        const std::uint64_t seed = 50000 + static_cast<std::uint64_t>(i);
        DestSlot slot;
        State state = slot.loadLevel(static_cast<int>(st), seed, false);
        const Level& level = slot.level;
        const LevelCache& lc = slot.cache;
        SafeMoveCache sc;

        const int extra = static_cast<int>(rng() % 31);  // 0..30 above maxHealth
        state.health = level.maxHealth() + extra;

        // Also test after taking a few steps on every other level to mix visited masks.
        if (i % 2 == 1) {
            for (int k = 0; k < 3 && state.status == Status::Exploring; ++k) {
                const auto legal = level.legalMoves(state);
                if (legal.empty()) break;
                level.step(state, legal[rng() % legal.size()]);
            }
            if (state.status != Status::Exploring) {
                state = level.initialState();
            }
            state.health = level.maxHealth() + static_cast<int>(1 + (rng() % 30));
        }

        const std::string tag = "overmax level " + std::to_string(i) +
                                " hp=" + std::to_string(state.health) +
                                "/" + std::to_string(level.maxHealth());

        // safeSearchFrom: every returned route survives replay.
        const SafeSearchResult res = safeSearchFrom(level, state, state.timeLeft);
        for (std::size_t idx = 0; idx < res.arrivalTimes.size(); ++idx) {
            if (!res.arrivalTimes[idx]) continue;
            const Position target{static_cast<int>(idx % level.dungeon().width()),
                                  static_cast<int>(idx / level.dungeon().width())};
            const auto route = res.routeTo(level, target);
            check(route.has_value(), tag + ": routeTo exists");
            if (!route) continue;
            State replay = state;
            for (const Direction d : *route) {
                check(level.step(replay, d), tag + ": safeSearchFrom step legal");
            }
            check(replay.position == target, tag + ": safeSearchFrom reached target");
            if (target == level.exit()) {
                check(replay.status == Status::Escaped, tag + ": safeSearchFrom escaped at exit");
            } else {
                bool hasOutgoingEdge = false;
                for (const Direction d : kAllDirections) {
                    if (level.travelTime(replay.position, d) != kImpassable) {
                        hasOutgoingEdge = true;
                        break;
                    }
                }
                const bool isExpectedCollapse =
                    (replay.status == Status::Collapsed) &&
                    (replay.timeLeft == 0 || !hasOutgoingEdge);
                check(replay.status == Status::Exploring || isExpectedCollapse,
                      tag + ": safeSearchFrom survives at non-exit (status=" +
                          std::to_string(static_cast<int>(replay.status)) +
                          ", timeLeft=" + std::to_string(replay.timeLeft) +
                          ", hasOut=" + std::to_string(hasOutgoingEdge ? 1 : 0) + ")");
            }
            ++totalRoutes;
        }

        // fastestSafeRouteFrom and hasSafeEscape agreement.
        const auto fast = fastestSafeRouteFrom(level, state);
        const bool hasEsc = hasSafeEscape(level, lc, state, sc);
        if (fast) {
            State replay = state;
            for (const Direction d : *fast) {
                check(level.step(replay, d), tag + ": fastestSafeRouteFrom step legal");
            }
            check(replay.status == Status::Escaped, tag + ": fastestSafeRouteFrom escapes");
            check(hasEsc, tag + ": hasSafeEscape agrees when route exists");
        } else {
            check(!hasEsc, tag + ": hasSafeEscape agrees when no route exists");
        }

        // safeMoves == safeMovesReference.
        check(safeMoves(level, state, &lc, &sc) == safeMovesReference(level, state),
              tag + ": safeMoves == safeMovesReference");

        // DestSlot::buildCandidates routes survive replay and features stay finite.
        std::array<std::uint8_t, kDestSlots> mask{};
        std::array<float, kDestCandElements> cand{};
        slot.buildCandidates(state, mask.data(), cand.data(), nullptr, nullptr);
        for (int s = 0; s < kDestSlots; ++s) {
            if (!mask[static_cast<std::size_t>(s)]) continue;
            State replay = state;
            for (const Direction d : slot.routes[static_cast<std::size_t>(s)]) {
                check(level.step(replay, d), tag + ": DestSlot route step legal");
            }
            if (s == 0 && slot.slotTile[0] == lc.exitIdx) {
                check(replay.status == Status::Escaped, tag + ": DestSlot exit escapes");
            } else if (s > 0) {
                check(replay.status == Status::Exploring, tag + ": DestSlot slot survives");
            }
            const float* f = cand.data() + static_cast<std::size_t>(s) * kDestFeatures;
            for (int fi = 0; fi < kDestFeatures; ++fi) {
                check(std::isfinite(f[fi]), tag + ": cand feature finite");
            }
        }
        // Check DestSlot's safeTiles arrival times agree with safeSearchFrom.
        for (std::size_t idx = 0; idx < res.arrivalTimes.size(); ++idx) {
            if (!res.arrivalTimes[idx]) continue;
            if (lc.distToExit[idx] >= kUnreachableTime ||
                static_cast<std::int64_t>(*res.arrivalTimes[idx]) + lc.distToExit[idx] >
                    state.timeLeft) {
                continue;
            }
            const auto& ts = slot.safeTiles[idx];
            check(ts.stamp == slot.safeCurStamp && ts.arrivalTime == *res.arrivalTimes[idx],
                  tag + ": DestSlot safeSearch arrivalTime agrees with safeSearchFrom");
        }
        ++totalStates;
    }
    std::cout << "[ok] testOverMaxHealthSafeRoutes (" << totalStates << " levels, " << totalRoutes
              << " routes)\n";
}

void benchmarkLargeAndFull() {
    constexpr int kN = 256;
    constexpr int kWarmup = 10;
    constexpr int kSteps = 100;
    for (const Stage st : {Stage::Large, Stage::Full}) {
        std::vector<float> weights(kStageCount, 0.0f);
        weights[static_cast<std::size_t>(st)] = 1.0f;
        DestEnv env(kN, 8, 999, weights);
        DestBuffers buf(kN);
        env.reset(buf.near.data(), buf.far.data(), buf.nums.data(), buf.mask.data(),
                  buf.cand.data(), buf.pair.data(), buf.cell.data());

        std::mt19937 rng(42);
        std::vector<std::int32_t> actions(kN, 0);
        auto pickActions = [&]() {
            for (int i = 0; i < kN; ++i) {
                const std::uint8_t* m = buf.mask.data() + static_cast<std::size_t>(i) * kDestSlots;
                int cnt = 0;
                int choices[kDestSlots];
                for (int s = 0; s < kDestSlots; ++s) {
                    if (m[s]) choices[cnt++] = s;
                }
                actions[static_cast<std::size_t>(i)] = cnt > 0 ? choices[rng() % cnt] : 0;
            }
        };

        for (int s = 0; s < kWarmup; ++s) {
            pickActions();
            env.step(actions.data(), buf.stepView());
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < kSteps; ++s) {
            pickActions();
            env.step(actions.data(), buf.stepView());
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double decisions = static_cast<double>(kN) * kSteps;
        std::cout << "[bench] " << stageName(static_cast<int>(st))
                  << " N=" << kN << " threads=8: " << (decisions / sec) << " decisions/s ("
                  << (sec * 1e6 / decisions) << " us/decision)\n";
    }
}

void testShopPurchasesManualReplayAndSafety() {
    std::mt19937 rng(20260401);
    const Stage shopStages[] = {Stage::ShopTiny, Stage::ShopSmall, Stage::ShopMedium,
                                Stage::ShopLarge, Stage::ShopFull};
    int totalShopsChosen = 0;
    int totalEscapes = 0;
    int totalGames = 0;
    int standingOnShopSeen = 0;

    for (int g = 0; g < 200; ++g) {
        const Stage st = shopStages[g % 5];
        const std::uint64_t seed = 700 + static_cast<std::uint64_t>(g);
        std::vector<EvalEpisodeSpec> specs{{static_cast<int>(st), seed}};
        DestEnv env(1, 1, specs);

        std::vector<float> near(kNearElements), far(kFarElements), nums(kNumberFeatures);
        std::vector<std::uint8_t> mask(kDestSlots);
        std::vector<float> cand(kDestCandElements), pair(kDestPairElements);
        std::vector<std::int32_t> cell(kDestCellElements);
        std::vector<float> rew(1);
        std::vector<std::uint8_t> done(1);
        std::int32_t iScore = 0, iGold = 0, iStatus = 0, iMoves = 0, iDecs = 0, iStage = 0,
                     iTotalGold = 0, iTimeB = 0, iHealthB = 0, iSpent = 0, iDmg = 0, iEndHp = 0,
                     iGrdGold = 0;
        std::uint64_t iSeed = 0;

        DestStepBuffers b;
        b.nearOut = near.data();
        b.farOut = far.data();
        b.numbersOut = nums.data();
        b.maskOut = mask.data();
        b.candOut = cand.data();
        b.pairOut = pair.data();
        b.cellOut = cell.data();
        b.rewards = rew.data();
        b.dones = done.data();
        b.infoScore = &iScore;
        b.infoGold = &iGold;
        b.infoStatus = &iStatus;
        b.infoMoves = &iMoves;
        b.infoDecisions = &iDecs;
        b.infoSeed = &iSeed;
        b.infoStage = &iStage;
        b.infoTotalGold = &iTotalGold;
        b.infoTimeUnitsBought = &iTimeB;
        b.infoHealthUnitsBought = &iHealthB;
        b.infoGoldSpent = &iSpent;
        b.infoDamageTaken = &iDmg;
        b.infoFinalHealth = &iEndHp;
        b.infoGuardedGold = &iGrdGold;

        env.reset(near.data(), far.data(), nums.data(), mask.data(), cand.data(), pair.data(),
                  cell.data());

        const Level level = env.envLevel(0);
        State manual = level.initialState();
        std::int32_t manualDmg = 0;
        std::int32_t manualSpent = 0;
        std::int32_t manualTimeB = 0;
        std::int32_t manualHealthB = 0;

        for (int dec = 0; dec < 1000; ++dec) {
            check(env.envState(0) == manual, "manual state matches env state before decision");
            bool checkedGreedySample = false;

            std::vector<int> validShopSlots;
            std::vector<int> allValid;
            for (int s = 0; s < kDestSlots; ++s) {
                if (!mask[static_cast<std::size_t>(s)]) continue;
                allValid.push_back(s);
                const std::int8_t item = env.envSlotItem(0, s);
                const float* f = cand.data() + static_cast<std::size_t>(s) * kDestFeatures;
                if (item >= 0) {
                    check(s >= kDestSlots - kDestMaxShops && s >= 2,
                          "shop slot index in [25, 32] (never 0 or 1)");
                    checkNear(f[18], 1.0f, "shop slot is_shop=1");
                    validShopSlots.push_back(s);

                    // Verify every valid shop slot by hand with Level::step + Level::buy.
                    const auto route = env.envSlotRoute(0, s);
                    State walk = manual;
                    for (const Direction d : route) {
                        check(level.step(walk, d), "shop route step legal");
                    }
                    check(walk.status == Status::Exploring, "shop walk arrives exploring");
                    const int shopIdx = level.shopAt(walk.position);
                    check(shopIdx >= 0, "shop route ends at a shop");
                    const ShopItem sItem = static_cast<ShopItem>(item);
                    check(level.canBuy(walk, sItem), "canBuy true at arrival");
                    const int price = level.nextPrice(walk, shopIdx, sItem);
                    State afterBuy = walk;
                    check(level.buy(afterBuy, sItem), "buy succeeds");

                    if (route.empty()) {
                        ++standingOnShopSeen;
                        check(manual.position == walk.position, "empty route means standing on shop");
                        checkNear(f[8], 0.0f, "standing on shop travel_time=0");
                    }
                    const int travelTime = manual.timeLeft - walk.timeLeft;
                    check(travelTime >= 0, "shop travel_time non-negative");
                    checkNear(f[8], squashTime(travelTime), "shop travel_time matches walk");
                    const float invMaxHp = 1.0f / static_cast<float>(level.maxHealth());
                    checkNear(f[6], static_cast<float>(walk.health - manual.health) * invMaxHp,
                              "shop health_change_on_route walk-only");
                    checkNear(f[7], static_cast<float>(afterBuy.health) * invMaxHp,
                              "shop health_after_frac post-buy");
                    checkNear(f[10], squashTime(afterBuy.timeLeft),
                              "shop time_left_after post-buy");
                    const float gScale = kGoldSquashScale;
                    const float walkG = static_cast<float>(std::max(0, walk.gold - manual.gold));
                    checkNear(f[5], walkG / (walkG + gScale), "shop gold_gained walk-only");
                    checkNear(f[19], static_cast<float>(price) / (price + gScale),
                              "shop price matches");
                    checkNear(f[20], static_cast<float>(price) / static_cast<float>(walk.gold),
                              "shop price_of_gold_carried matches");
                    checkNear(f[21], squashTime(afterBuy.timeLeft - walk.timeLeft),
                              "shop time_bought matches");
                    checkNear(f[22], static_cast<float>(afterBuy.health - walk.health) * invMaxHp,
                              "shop health_bought_frac matches");
                    const int stock = level.shops()[static_cast<std::size_t>(shopIdx)]
                                          .offers[static_cast<std::size_t>(item)]
                                          .stock;
                    const int boughtAfter =
                        afterBuy.purchases[static_cast<std::size_t>(shopIdx) * kShopItems +
                                           static_cast<std::size_t>(item)];
                    checkNear(f[23], static_cast<float>(stock - boughtAfter) / 8.0f,
                              "shop units_left_after matches");

                    // After ANY chosen purchase (and for a sample of unchosen shop slots), verify
                    // safe escape. (Every candidate already passed fastHasSafeEscape.)
                    State esc = afterBuy;
                    if (!checkedGreedySample || (validShopSlots.size() == 1)) {
                        GreedyPlayer gp;
                        int escSteps = 0;
                        while (esc.status == Status::Exploring && escSteps < 5000) {
                            if (!level.step(esc, gp.nextMove(level, esc))) break;
                            ++escSteps;
                        }
                        check(esc.status == Status::Escaped,
                              "after purchase greedy escapes alive (game " + std::to_string(g) + ")");
                        checkedGreedySample = true;
                    } else {
                        check(fastestSafeRouteFrom(level, afterBuy).has_value(),
                              "after purchase safe escape route exists (game " + std::to_string(g) + ")");
                    }
                } else {
                    checkNear(f[18], 0.0f, "non-shop is_shop=0");
                    checkNear(f[19], 0.0f, "non-shop price=0");
                    checkNear(f[20], 0.0f, "non-shop price_of_gold_carried=0");
                    checkNear(f[21], 0.0f, "non-shop time_bought=0");
                    checkNear(f[22], 0.0f, "non-shop health_bought_frac=0");
                    checkNear(f[23], 0.0f, "non-shop units_left_after=0");
                }
            }

            // Pick a shop slot with 60% probability when available, else random valid slot.
            int chosen = 0;
            if (!validShopSlots.empty() && (rng() % 10) < 6) {
                chosen = validShopSlots[rng() % validShopSlots.size()];
                ++totalShopsChosen;
            } else {
                chosen = allValid[rng() % allValid.size()];
            }

            const State before = manual;
            const auto route = env.envSlotRoute(0, chosen);
            const std::int8_t item = env.envSlotItem(0, chosen);
            for (const Direction d : route) {
                const int prevHp = manual.health;
                check(level.step(manual, d), "chosen route step legal");
                if (manual.health < prevHp) manualDmg += (prevHp - manual.health);
                if (manual.status != Status::Exploring) break;
            }
            if (item >= 0 && manual.status == Status::Exploring) {
                const int shopIdx = level.shopAt(manual.position);
                const int price = level.nextPrice(manual, shopIdx, static_cast<ShopItem>(item));
                check(level.buy(manual, static_cast<ShopItem>(item)), "chosen buy succeeds");
                manualSpent += price;
                if (item == 0) ++manualTimeB;
                else ++manualHealthB;

                // After EVERY chosen purchase, GreedyPlayer must escape alive.
                State esc = manual;
                GreedyPlayer gp;
                int escSteps = 0;
                while (esc.status == Status::Exploring && escSteps < 5000) {
                    if (!level.step(esc, gp.nextMove(level, esc))) break;
                    ++escSteps;
                }
                check(esc.status == Status::Escaped,
                      "after chosen purchase greedy escapes alive (game " + std::to_string(g) + ")");
            }
            const float expectedRew = static_cast<float>(reward(before, manual));

            env.step(&chosen, b);
            checkNear(rew[0], expectedRew, "step reward matches manual value(after)-value(before)");

            if (done[0]) {
                ++totalGames;
                if (manual.status == Status::Escaped) ++totalEscapes;
                check(iStatus == static_cast<std::int32_t>(manual.status), "status matches");
                check(iScore == score(manual), "score matches");
                check(iTimeB == manualTimeB, "timeUnitsBought matches");
                check(iHealthB == manualHealthB, "healthUnitsBought matches");
                check(iSpent == manualSpent, "goldSpent matches");
                check(iDmg == manualDmg, "damageTaken matches");
                check(iEndHp == manual.health, "finalHealth matches");
                std::int32_t manualGrd = 0;
                const Dungeon& dn = level.dungeon();
                for (int y = 0; y < dn.height(); ++y) {
                    for (int x = 0; x < dn.width(); ++x) {
                        const Position p{x, y};
                        if (!dn.isWalkable(p)) continue;
                        const std::size_t idx = level.index(p);
                        const TileContents& tc = level.contents(p);
                        if (manual.visited[idx] && tc.gold > 0 &&
                            (tc.encounter < 0 || tc.environment < 0)) {
                            manualGrd += tc.gold;
                        }
                    }
                }
                check(iGrdGold == manualGrd, "guardedGold matches");
                break;
            }
        }
    }
    check(totalGames == 200, "all 200 shop games finished");
    check(totalEscapes == 200, "100% escapes across 200 random shop games");
    check(totalShopsChosen > 0, "at least one shop purchase was chosen");
    check(standingOnShopSeen > 0, "standing-on-shop empty route was exercised");
    std::cout << "[ok] testShopPurchasesManualReplayAndSafety (games=" << totalGames
              << ", escapes=" << totalEscapes << ", shopsChosen=" << totalShopsChosen
              << ", standingOnShop=" << standingOnShopSeen << ")\n";
}

void testPairMatrixSharedTileAndStandingOnShop() {
    Dungeon d(5, 1);
    for (int x = 0; x < 5; ++x) d.set({x, 0}, Tile::Floor);
    d.setSpawn({0, 0});
    Level level(std::move(d));
    level.setExit({4, 0});
    level.setMaxHealth(10);
    level.setTimeLimit(50);
    level.setTravelTime({0, 0}, Direction::Right, 2);
    level.setTravelTime({1, 0}, Direction::Right, 3);
    level.setTravelTime({2, 0}, Direction::Right, 4);
    level.setTravelTime({3, 0}, Direction::Right, 1);
    level.setTravelTime({1, 0}, Direction::Left, 5);
    level.setTravelTime({2, 0}, Direction::Left, 2);
    level.setTravelTime({3, 0}, Direction::Left, 3);
    Shop shop;
    shop.position = {1, 0};
    shop.offers[0] = ShopOffer{5, 2, 1, 2};
    shop.offers[1] = ShopOffer{4, 3, 1, 2};
    level.addShop(shop);
    level.setContents({2, 0}, TileContents{0, 0, 10});
    level.setContents({3, 0}, TileContents{0, 0, 8});

    DestSlot slot;
    slot.level = level;
    slot.cache.build(level);
    slot.safeCache.resetEpisode();
    slot.obsBuilder.prepare(slot.cache);
    slot.slotHeadOfTile.assign(slot.cache.tileCount, -1);

    // Check both before stepping onto the shop AND while standing directly on the shop!
    for (int mode = 0; mode < 2; ++mode) {
        State s = level.initialState();
        s.gold = 20;
        if (mode == 1) {
            check(level.step(s, Direction::Right), "step onto shop");
        }
        std::array<std::uint8_t, kDestSlots> mask{};
        std::array<float, kDestCandElements> cand{};
        std::array<float, kDestPairElements> pair{};
        std::array<std::int32_t, kDestCellElements> cell{};
        slot.buildCandidates(s, mask.data(), cand.data(), pair.data(), cell.data());

        // Ensure both Time and Health slots share the shop tile!
        int shopTileSlots = 0;
        const std::int32_t shopTile = static_cast<std::int32_t>(level.index({1, 0}));
        for (int i = 0; i < kDestSlots; ++i) {
            if (mask[static_cast<std::size_t>(i)] && slot.slotTile[static_cast<std::size_t>(i)] == shopTile) {
                ++shopTileSlots;
            }
        }
        check(shopTileSlots == 2, "two shop slots share the shop tile");

        // Compare entire pair matrix against brute-force refDijkstra.
        std::vector<std::vector<std::int64_t>> dists(kDestSlots);
        for (int i = 0; i < kDestSlots; ++i) {
            if (mask[static_cast<std::size_t>(i)]) {
                dists[static_cast<std::size_t>(i)] =
                    refDijkstra(level, slot.slotTile[static_cast<std::size_t>(i)]);
            }
        }
        for (int i = 0; i < kDestSlots; ++i) {
            for (int j = 0; j < kDestSlots; ++j) {
                const float got = pair[static_cast<std::size_t>(i) * kDestSlots + static_cast<std::size_t>(j)];
                float expected = 1.0f;
                if (mask[static_cast<std::size_t>(i)] && mask[static_cast<std::size_t>(j)]) {
                    if (i == j || slot.slotTile[static_cast<std::size_t>(i)] == slot.slotTile[static_cast<std::size_t>(j)]) {
                        expected = 0.0f;
                    } else {
                        const std::int64_t dd =
                            dists[static_cast<std::size_t>(i)][static_cast<std::size_t>(slot.slotTile[static_cast<std::size_t>(j)])];
                        expected = dd < (std::numeric_limits<std::int64_t>::max() / 8)
                                       ? squashTime(static_cast<int>(dd))
                                       : 1.0f;
                    }
                }
                checkNear(got, expected,
                          "pair[" + std::to_string(i) + "," + std::to_string(j) + "] mode=" +
                              std::to_string(mode));
            }
        }
    }
    std::cout << "[ok] testPairMatrixSharedTileAndStandingOnShop\n";
}

void testShopOverrides() {
    const std::vector<EvalEpisodeSpec> specs = {
        {static_cast<int>(Stage::ShopSmall), 101},
        {static_cast<int>(Stage::ShopMedium), 102},
        {static_cast<int>(Stage::Medium), 102},
    };
    const int n = static_cast<int>(specs.size());

    // 1. Default overrides match no overrides bit-for-bit on levels, masks, features, and scores.
    auto runEnv = [&](const ShopOverrides* ov) {
        DestEnv env(n, 2, specs);
        if (ov) env.setShopOverrides(*ov);
        DestBuffers buf(n);
        env.reset(buf.near.data(), buf.far.data(), buf.nums.data(), buf.mask.data(),
                  buf.cand.data(), buf.pair.data(), buf.cell.data());
        std::vector<std::uint8_t> initMask = buf.mask;
        std::vector<float> initCand = buf.cand;
        std::vector<std::size_t> shopCounts(n);
        for (int i = 0; i < n; ++i) {
            shopCounts[static_cast<std::size_t>(i)] = env.envLevel(i).shops().size();
        }
        std::vector<std::int32_t> scores(n, -1);
        std::vector<std::int32_t> tBought(n, 0);
        std::vector<std::int32_t> hBought(n, 0);
        std::vector<std::int32_t> status(n, 0);
        std::vector<std::int32_t> tBoughtStep(n, 0);
        std::vector<std::int32_t> hBoughtStep(n, 0);
        std::vector<bool> finished(n, false);
        for (int step = 0; step < 200; ++step) {
            std::vector<std::int32_t> actions(n, 0);
            for (int i = 0; i < n; ++i) {
                if (finished[static_cast<std::size_t>(i)]) continue;
                const std::uint8_t* m = buf.mask.data() + static_cast<std::size_t>(i) * kDestSlots;
                int pick = 0;
                for (int s = kDestSlots - 1; s >= 25; --s) {
                    if (m[s]) { pick = s; break; }
                }
                if (pick == 0 && m[1]) pick = 1;
                actions[static_cast<std::size_t>(i)] = pick;
                if (ov && ov->buyingDisabled) {
                    for (int s = 0; s < kDestSlots; ++s) {
                        if (m[s]) check(env.envSlotItem(i, s) == -1, "buyingDisabled slotItem == -1");
                    }
                }
            }
            DestStepBuffers view = buf.stepView();
            view.infoTimeUnitsBought = tBoughtStep.data();
            view.infoHealthUnitsBought = hBoughtStep.data();
            env.step(actions.data(), view);
            for (int i = 0; i < n; ++i) {
                if (buf.dones[static_cast<std::size_t>(i)] && !finished[static_cast<std::size_t>(i)]) {
                    finished[static_cast<std::size_t>(i)] = true;
                    scores[static_cast<std::size_t>(i)] = buf.score[static_cast<std::size_t>(i)];
                    tBought[static_cast<std::size_t>(i)] = tBoughtStep[static_cast<std::size_t>(i)];
                    hBought[static_cast<std::size_t>(i)] = hBoughtStep[static_cast<std::size_t>(i)];
                    status[static_cast<std::size_t>(i)] = buf.status[static_cast<std::size_t>(i)];
                }
            }
            bool allDone = true;
            for (bool f : finished) allDone = allDone && f;
            if (allDone) break;
        }
        return std::tuple{initMask, initCand, shopCounts, scores, tBought, hBought, status};
    };

    const auto base = runEnv(nullptr);
    const ShopOverrides defaults;
    const auto withDefaults = runEnv(&defaults);
    check(base == withDefaults, "DestEnv default ShopOverrides matches no overrides");

    // 2. Changed stock/amount/price show up in the loaded level (and plain stage stays empty).
    {
        ShopOverrides custom;
        custom.timeStock = 5;
        custom.healthStock = 4;
        custom.timeAmountFraction = 0.5;
        custom.healthAmountFraction = 0.6;
        custom.priceScale = 2.0;
        custom.floorPerShop = 100;
        DestEnv env(n, 2, specs);
        env.setShopOverrides(custom);
        DestBuffers buf(n);
        env.reset(buf.near.data(), buf.far.data(), buf.nums.data(), buf.mask.data(),
                  buf.cand.data(), buf.pair.data(), buf.cell.data());

        DestEnv refEnv(n, 2, specs);
        DestBuffers refBuf(n);
        refEnv.reset(refBuf.near.data(), refBuf.far.data(), refBuf.nums.data(), refBuf.mask.data(),
                     refBuf.cand.data(), refBuf.pair.data(), refBuf.cell.data());

        check(!env.envLevel(1).shops().empty(), "custom shop_medium has shops");
        check(env.envLevel(2).shops().empty(), "plain medium still has no shops");
        const auto& shop = env.envLevel(1).shops()[0];
        const auto& refShop = refEnv.envLevel(1).shops()[0];
        check(shop.offers[0].stock == 5, "custom timeStock applied");
        check(shop.offers[1].stock == 4, "custom healthStock applied");
        check(shop.offers[0].amount > refShop.offers[0].amount, "custom timeAmountFraction applied");
        check(shop.offers[1].amount > refShop.offers[1].amount, "custom healthAmountFraction applied");
        check(shop.offers[0].price > refShop.offers[0].price, "custom priceScale applied");
        check(env.envLevel(1).shops().size() >= refEnv.envLevel(1).shops().size(),
              "custom floorPerShop applied");
    }

    // 3. buyingDisabled: no item slots, zero purchases, all escape.
    {
        ShopOverrides noBuy;
        noBuy.buyingDisabled = true;
        const auto res = runEnv(&noBuy);
        const auto& tBought = std::get<4>(res);
        const auto& hBought = std::get<5>(res);
        const auto& status = std::get<6>(res);
        for (int i = 0; i < n; ++i) {
            check(tBought[static_cast<std::size_t>(i)] == 0, "buyingDisabled time purchases == 0");
            check(hBought[static_cast<std::size_t>(i)] == 0, "buyingDisabled health purchases == 0");
            check(status[static_cast<std::size_t>(i)] == static_cast<int>(Status::Escaped),
                  "buyingDisabled escaped");
        }
    }

    // 4. Setter rejects training mode, after reset, and bad values.
    {
        DestEnv trainEnv(2, 1, 7, {0.0f, 1.0f});
        bool threw = false;
        try { trainEnv.setShopOverrides(ShopOverrides{}); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "DestEnv setShopOverrides throws in training mode");

        DestEnv evalEnv(1, 1, {{static_cast<int>(Stage::ShopSmall), 5}});
        ShopOverrides bad;
        bad.timeStock = 9;
        threw = false;
        try { evalEnv.setShopOverrides(bad); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "DestEnv setShopOverrides throws on bad timeStock");

        bad = ShopOverrides{};
        bad.priceScale = 0.0;
        threw = false;
        try { evalEnv.setShopOverrides(bad); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "DestEnv setShopOverrides throws on bad priceScale");

        DestBuffers buf(1);
        evalEnv.reset(buf.near.data(), buf.far.data(), buf.nums.data(), buf.mask.data(),
                      buf.cand.data(), buf.pair.data(), buf.cell.data());
        threw = false;
        try { evalEnv.setShopOverrides(ShopOverrides{}); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "DestEnv setShopOverrides throws after reset");
    }

    std::cout << "[ok] testShopOverrides\n";
}

int main() {
    testGreedyEquivalence();
    testRandomValidChoices();
    testDeterminismAndNoRepeatSeeds();
    testInvalidSlotLeavesBatchUntouched();
    testOverMaxHealthSafeRoutes();
    testShopPurchasesManualReplayAndSafety();
    testPairMatrixSharedTileAndStandingOnShop();
    testShopOverrides();
    benchmarkLargeAndFull();
    if (failures == 0) {
        std::cout << "All DestEnv tests passed.\n";
        return 0;
    }
    std::cerr << failures << " checks failed.\n";
    return 1;
}
