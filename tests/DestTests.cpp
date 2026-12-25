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

void benchmarkFull() {
    const std::vector<float> weights{0.0f, 0.0f, 0.0f, 0.0f, 1.0f};  // full
    const int n = 256;
    const int steps = 40;
    DestEnv env(n, 8, 999, weights);
    DestBuffers buf(n);
    env.reset(buf.near.data(), buf.far.data(), buf.nums.data(), buf.mask.data(), buf.cand.data(),
              buf.pair.data(), buf.cell.data());

    std::vector<std::int32_t> actions(static_cast<std::size_t>(n), 0);
    // Warmup
    for (int s = 0; s < 3; ++s) {
        for (int i = 0; i < n; ++i) {
            const float* slot1 = buf.cand.data() + static_cast<std::size_t>(i) * kDestCandElements +
                                 kDestFeatures;
            actions[static_cast<std::size_t>(i)] =
                (buf.mask[static_cast<std::size_t>(i) * kDestSlots + 1] && slot1[2] > 0.5f) ? 1 : 0;
        }
        env.step(actions.data(), buf.stepView());
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
        for (int i = 0; i < n; ++i) {
            const float* slot1 = buf.cand.data() + static_cast<std::size_t>(i) * kDestCandElements +
                                 kDestFeatures;
            actions[static_cast<std::size_t>(i)] =
                (buf.mask[static_cast<std::size_t>(i) * kDestSlots + 1] && slot1[2] > 0.5f) ? 1 : 0;
        }
        env.step(actions.data(), buf.stepView());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double dps = static_cast<double>(n * steps) / secs;
    std::cout << "[bench] full N=" << n << " threads=8: " << dps << " decisions/s ("
              << (secs * 1e6 / static_cast<double>(n * steps)) << " us/decision)\n";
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
        slot.slotOfTile.assign(slot.cache.tileCount, -1);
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

int main() {
    testGreedyEquivalence();
    testRandomValidChoices();
    testDeterminismAndNoRepeatSeeds();
    testInvalidSlotLeavesBatchUntouched();
    testOverMaxHealthSafeRoutes();
    benchmarkFull();
    if (failures == 0) {
        std::cout << "All DestEnv tests passed.\n";
        return 0;
    }
    std::cerr << failures << " checks failed.\n";
    return 1;
}
