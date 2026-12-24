#include "agent/DestEnv.h"
#include "agent/DestSearch.h"
#include "agent/ExactSolver.h"
#include "agent/Reward.h"
#include "agent/Stages.h"
#include "sim/LevelGenerator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_failures;
    }
}

struct SearchBuffersStorage {
    int n = 0;
    std::int32_t evalCount = 0;
    std::vector<std::int32_t> evalGameIds;
    std::vector<float> evalNear;
    std::vector<float> evalFar;
    std::vector<float> evalNumbers;
    std::vector<std::uint8_t> evalMask;
    std::vector<float> evalCand;
    std::vector<float> evalPair;
    std::vector<std::int32_t> evalCell;

    std::int32_t doneCount = 0;
    std::vector<std::int32_t> doneGameIds;
    std::vector<std::int32_t> doneScore;
    std::vector<std::int32_t> doneGold;
    std::vector<std::int32_t> doneStatus;
    std::vector<std::int32_t> doneMoves;
    std::vector<std::int32_t> doneDecisions;
    std::vector<std::uint64_t> doneSeed;
    std::vector<std::int32_t> doneStage;
    std::vector<std::int32_t> doneTotalGold;
    std::vector<std::int32_t> doneInitialPlayoutScore;

    std::int32_t decCount = 0;
    std::vector<std::int32_t> decGameIds;
    std::vector<float> decNear;
    std::vector<float> decFar;
    std::vector<float> decNumbers;
    std::vector<std::uint8_t> decMask;
    std::vector<float> decCand;
    std::vector<float> decPair;
    std::vector<std::int32_t> decCell;
    std::vector<float> decPolicy;
    std::vector<std::int32_t> decAction;
    std::vector<std::int32_t> decGold;
    std::vector<float> decScale;

    std::vector<float> logits;
    std::vector<float> values;

    explicit SearchBuffersStorage(int numGames, bool withDecisions = false) : n(numGames) {
        const std::size_t un = static_cast<std::size_t>(numGames);
        evalGameIds.resize(un);
        evalNear.resize(un * kNearElements);
        evalFar.resize(un * kFarElements);
        evalNumbers.resize(un * kNumberFeatures);
        evalMask.resize(un * kDestSlots);
        evalCand.resize(un * kDestCandElements);
        evalPair.resize(un * kDestPairElements);
        evalCell.resize(un * kDestCellElements);

        doneGameIds.resize(un);
        doneScore.resize(un);
        doneGold.resize(un);
        doneStatus.resize(un);
        doneMoves.resize(un);
        doneDecisions.resize(un);
        doneSeed.resize(un);
        doneStage.resize(un);
        doneTotalGold.resize(un);
        doneInitialPlayoutScore.resize(un);

        if (withDecisions) {
            decGameIds.resize(un);
            decNear.resize(un * kNearElements);
            decFar.resize(un * kFarElements);
            decNumbers.resize(un * kNumberFeatures);
            decMask.resize(un * kDestSlots);
            decCand.resize(un * kDestCandElements);
            decPair.resize(un * kDestPairElements);
            decCell.resize(un * kDestCellElements);
            decPolicy.resize(un * kDestSlots);
            decAction.resize(un);
            decGold.resize(un);
            decScale.resize(un);
        }

        logits.resize(un * kDestSlots);
        values.resize(un);
    }

    DestSearchBuffers view(bool withDecisions = false) {
        DestSearchBuffers b;
        b.evalCount = &evalCount;
        b.evalGameIds = evalGameIds.data();
        b.evalNear = evalNear.data();
        b.evalFar = evalFar.data();
        b.evalNumbers = evalNumbers.data();
        b.evalMask = evalMask.data();
        b.evalCand = evalCand.data();
        b.evalPair = evalPair.data();
        b.evalCell = evalCell.data();

        b.doneCount = &doneCount;
        b.doneGameIds = doneGameIds.data();
        b.doneScore = doneScore.data();
        b.doneGold = doneGold.data();
        b.doneStatus = doneStatus.data();
        b.doneMoves = doneMoves.data();
        b.doneDecisions = doneDecisions.data();
        b.doneSeed = doneSeed.data();
        b.doneStage = doneStage.data();
        b.doneTotalGold = doneTotalGold.data();
        b.doneInitialPlayoutScore = doneInitialPlayoutScore.data();

        if (withDecisions) {
            b.decCount = &decCount;
            b.decGameIds = decGameIds.data();
            b.decNear = decNear.data();
            b.decFar = decFar.data();
            b.decNumbers = decNumbers.data();
            b.decMask = decMask.data();
            b.decCand = decCand.data();
            b.decPair = decPair.data();
            b.decCell = decCell.data();
            b.decPolicy = decPolicy.data();
            b.decAction = decAction.data();
            b.decGold = decGold.data();
            b.decScale = decScale.data();
        }
        return b;
    }
};

// Hash a state position + visited bits + time/health/gold for deterministic fake logits.
std::uint64_t hashObsState(const float* numbers, const std::uint8_t* mask, std::uint64_t slotSeed) {
    std::uint64_t h = 1469598103934665603ULL ^ slotSeed;
    for (int i = 0; i < kNumberFeatures; ++i) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &numbers[i], sizeof(bits));
        h = (h ^ bits) * 1099511628211ULL;
    }
    for (int i = 0; i < kDestSlots; ++i) {
        h = (h ^ mask[i]) * 1099511628211ULL;
    }
    return h;
}

float hashToFloat(std::uint64_t& s) {
    s += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<float>(static_cast<double>(z >> 11) * 0x1.0p-53);
}

void fillFavorSlot1(SearchBuffersStorage& buf, bool randomVal = false) {
    for (int r = 0; r < buf.evalCount; ++r) {
        float* l = buf.logits.data() + static_cast<std::size_t>(r) * kDestSlots;
        for (int s = 0; s < kDestSlots; ++s) {
            l[s] = -0.1f * static_cast<float>(s);
        }
        l[1] = 2.0f;  // favor slot 1 when valid
        if (randomVal) {
            std::uint64_t h = hashObsState(buf.evalNumbers.data() + r * kNumberFeatures,
                                           buf.evalMask.data() + r * kDestSlots,
                                           static_cast<std::uint64_t>(buf.evalGameIds[r]));
            buf.values[static_cast<std::size_t>(r)] = hashToFloat(h) * 2.0f - 1.0f;
        } else {
            buf.values[static_cast<std::size_t>(r)] = 0.0f;
        }
    }
}

void fillRandomLogits(SearchBuffersStorage& buf, std::uint64_t baseSeed) {
    for (int r = 0; r < buf.evalCount; ++r) {
        std::uint64_t h = hashObsState(
            buf.evalNumbers.data() + r * kNumberFeatures,
            buf.evalMask.data() + r * kDestSlots,
            baseSeed ^ (static_cast<std::uint64_t>(buf.evalGameIds[r]) * 1315423911ULL));
        float* l = buf.logits.data() + static_cast<std::size_t>(r) * kDestSlots;
        for (int s = 0; s < kDestSlots; ++s) {
            l[s] = (hashToFloat(h) - 0.5f) * 6.0f;
        }
        buf.values[static_cast<std::size_t>(r)] = (hashToFloat(h) - 0.5f) * 2.0f;
    }
}

// Plays the exact fake argmax policy via DestEnv on the given specs and returns scores.
std::vector<int> runFakePolicyOnDestEnv(const std::vector<EvalEpisodeSpec>& specs,
                                        bool useRandomLogits, std::uint64_t baseSeed) {
    const int n = static_cast<int>(specs.size());
    DestEnv env(n, 4, specs);
    std::vector<float> near(static_cast<std::size_t>(n) * kNearElements);
    std::vector<float> far(static_cast<std::size_t>(n) * kFarElements);
    std::vector<float> nums(static_cast<std::size_t>(n) * kNumberFeatures);
    std::vector<std::uint8_t> mask(static_cast<std::size_t>(n) * kDestSlots);
    std::vector<float> cand(static_cast<std::size_t>(n) * kDestCandElements);
    std::vector<float> pair(static_cast<std::size_t>(n) * kDestPairElements);
    std::vector<std::int32_t> cell(static_cast<std::size_t>(n) * kDestCellElements);
    std::vector<float> rewards(static_cast<std::size_t>(n));
    std::vector<std::uint8_t> dones(static_cast<std::size_t>(n));
    std::vector<std::int32_t> actions(static_cast<std::size_t>(n), 0);
    std::vector<std::int32_t> scoreOut(static_cast<std::size_t>(n), 0);
    std::vector<int> finalScores(static_cast<std::size_t>(n), 0);
    std::vector<bool> finished(static_cast<std::size_t>(n), false);

    env.reset(near.data(), far.data(), nums.data(), mask.data(), cand.data(), pair.data(),
              cell.data());

    DestStepBuffers sb;
    sb.nearOut = near.data();
    sb.farOut = far.data();
    sb.numbersOut = nums.data();
    sb.maskOut = mask.data();
    sb.candOut = cand.data();
    sb.pairOut = pair.data();
    sb.cellOut = cell.data();
    sb.rewards = rewards.data();
    sb.dones = dones.data();
    sb.infoScore = scoreOut.data();

    int doneCount = 0;
    while (doneCount < n) {
        for (int i = 0; i < n; ++i) {
            if (finished[static_cast<std::size_t>(i)]) {
                actions[static_cast<std::size_t>(i)] = 0;
                continue;
            }
            const std::uint8_t* m = mask.data() + static_cast<std::size_t>(i) * kDestSlots;
            int best = 0;
            if (!useRandomLogits) {
                float bestL = -1e9f;
                for (int s = 0; s < kDestSlots; ++s) {
                    if (!m[s]) continue;
                    const float l = (s == 1) ? 2.0f : -0.1f * static_cast<float>(s);
                    if (l > bestL) {
                        bestL = l;
                        best = s;
                    }
                }
            } else {
                std::uint64_t h = hashObsState(
                    nums.data() + static_cast<std::size_t>(i) * kNumberFeatures, m,
                    baseSeed ^ (static_cast<std::uint64_t>(i) * 1315423911ULL));
                float bestL = -1e9f;
                for (int s = 0; s < kDestSlots; ++s) {
                    const float l = (hashToFloat(h) - 0.5f) * 6.0f;
                    if (!m[s]) continue;
                    if (l > bestL) {
                        bestL = l;
                        best = s;
                    }
                }
            }
            actions[static_cast<std::size_t>(i)] = best;
        }
        env.step(actions.data(), sb);
        for (int i = 0; i < n; ++i) {
            if (!finished[static_cast<std::size_t>(i)] && dones[static_cast<std::size_t>(i)]) {
                finished[static_cast<std::size_t>(i)] = true;
                finalScores[static_cast<std::size_t>(i)] = scoreOut[static_cast<std::size_t>(i)];
                ++doneCount;
            }
        }
    }
    return finalScores;
}

void testRandomOrderCacheEquivalence() {
    std::cout << "testRandomOrderCacheEquivalence..." << std::endl;
    const int stages[] = {
        static_cast<int>(Stage::Tiny),
        static_cast<int>(Stage::Small),
        static_cast<int>(Stage::Medium),
        static_cast<int>(Stage::Large),
    };
    std::mt19937 rng(42);

    for (int st : stages) {
        for (std::uint64_t seed = 500; seed < 504; ++seed) {
            // Collect states along a trajectory from a fresh DestEnv.
            std::vector<EvalEpisodeSpec> spec = {{st, seed}};
            DestEnv env(1, 1, spec);
            std::vector<float> near(kNearElements), far(kFarElements), nums(kNumberFeatures);
            std::vector<std::uint8_t> mask(kDestSlots);
            std::vector<float> cand(kDestCandElements), pair(kDestPairElements);
            std::vector<std::int32_t> cell(kDestCellElements);
            std::vector<float> rew(1);
            std::vector<std::uint8_t> done(1);
            env.reset(near.data(), far.data(), nums.data(), mask.data(), cand.data(), pair.data(),
                      cell.data());

            struct Snapshot {
                State state;
                std::vector<float> near, far, nums, cand, pair;
                std::vector<std::uint8_t> mask;
                std::vector<std::int32_t> cell;
                std::array<std::vector<Direction>, kDestSlots> routes;
            };
            std::vector<Snapshot> snaps;

            for (int step = 0; step < 30; ++step) {
                Snapshot sn;
                sn.state = env.envState(0);
                sn.near = near;
                sn.far = far;
                sn.nums = nums;
                sn.mask = mask;
                sn.cand = cand;
                sn.pair = pair;
                sn.cell = cell;
                for (int s = 0; s < kDestSlots; ++s) {
                    if (mask[static_cast<std::size_t>(s)]) {
                        sn.routes[static_cast<std::size_t>(s)] = env.envSlotRoute(0, s);
                    }
                }
                snaps.push_back(std::move(sn));

                std::vector<int> valid;
                for (int s = 1; s < kDestSlots; ++s) {
                    if (mask[static_cast<std::size_t>(s)]) valid.push_back(s);
                }
                if (valid.empty()) break;
                const int act = valid[rng() % valid.size()];
                DestStepBuffers sb;
                sb.nearOut = near.data();
                sb.farOut = far.data();
                sb.numbersOut = nums.data();
                sb.maskOut = mask.data();
                sb.candOut = cand.data();
                sb.pairOut = pair.data();
                sb.cellOut = cell.data();
                sb.rewards = rew.data();
                sb.dones = done.data();
                std::int32_t a = act;
                env.step(&a, sb);
                if (done[0]) break;
            }

            // Re-evaluate all snapshots in shuffled random order using a single DestSlot.
            std::vector<std::size_t> order(snaps.size());
            for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::shuffle(order.begin(), order.end(), rng);

            DestSlot slot;
            (void)slot.loadLevel(st, seed, false);
            std::vector<float> n2(kNearElements), f2(kFarElements), u2(kNumberFeatures);
            std::vector<std::uint8_t> m2(kDestSlots);
            std::vector<float> c2(kDestCandElements), p2(kDestPairElements);
            std::vector<std::int32_t> ce2(kDestCellElements);

            for (std::size_t idx : order) {
                const Snapshot& sn = snaps[idx];
                slot.writeObservation(sn.state, n2.data(), f2.data(), u2.data());
                slot.buildCandidates(sn.state, m2.data(), c2.data(), p2.data(), ce2.data());
                check(n2 == sn.near, "near mismatch on random-order eval");
                check(f2 == sn.far, "far mismatch on random-order eval");
                check(u2 == sn.nums, "numbers mismatch on random-order eval");
                check(m2 == sn.mask, "mask mismatch on random-order eval");
                check(c2 == sn.cand, "cand mismatch on random-order eval");
                check(p2 == sn.pair, "pair mismatch on random-order eval");
                check(ce2 == sn.cell, "cell mismatch on random-order eval");
                for (int s = 0; s < kDestSlots; ++s) {
                    if (sn.mask[static_cast<std::size_t>(s)]) {
                        check(slot.routes[static_cast<std::size_t>(s)] ==
                                  sn.routes[static_cast<std::size_t>(s)],
                              "route mismatch on random-order eval");
                    }
                }
            }
        }
    }
}

void testScaledRewardSums() {
    std::cout << "testScaledRewardSums..." << std::endl;
    std::mt19937 rng(123);
    for (int st : {static_cast<int>(Stage::Tiny), static_cast<int>(Stage::Small),
                   static_cast<int>(Stage::Medium), static_cast<int>(Stage::Large)}) {
        for (std::uint64_t seed = 200; seed < 210; ++seed) {
            DestSlot slot;
            State s = slot.loadLevel(st, seed, false);
            const float rewardScale =
                std::sqrt(25.0f + static_cast<float>(slot.cache.totalGold));
            double sumScaled = 0.0;
            std::vector<std::uint8_t> mask(kDestSlots);
            while (s.status == Status::Exploring) {
                slot.buildCandidates(s, mask.data(), nullptr, nullptr, nullptr);
                std::vector<int> valid;
                for (int k = 0; k < kDestSlots; ++k) {
                    if (mask[static_cast<std::size_t>(k)]) valid.push_back(k);
                }
                check(!valid.empty(), "at least one valid slot");
                const int act = valid[rng() % valid.size()];
                State next;
                slot.replayRoute(s, slot.routes[static_cast<std::size_t>(act)], next);
                const int r = reward(s, next);
                sumScaled += static_cast<double>(static_cast<float>(r) / rewardScale);
                s = next;
            }
            const double expected = static_cast<double>(score(s)) / static_cast<double>(rewardScale);
            check(std::abs(sumScaled - expected) < 1e-4,
                  "scaled reward sum mismatch: got " + std::to_string(sumScaled) + " vs " +
                      std::to_string(expected));
        }
    }
}

void testPlayoutGuaranteeAndSims() {
    std::cout << "testPlayoutGuaranteeAndSims..." << std::endl;
    std::vector<EvalEpisodeSpec> specs;
    const int stages[] = {
        static_cast<int>(Stage::Tiny),
        static_cast<int>(Stage::Small),
        static_cast<int>(Stage::Medium),
        static_cast<int>(Stage::Large),
    };
    for (int i = 0; i < 200; ++i) {
        specs.push_back(EvalEpisodeSpec{stages[i % 4], 1000ULL + static_cast<std::uint64_t>(i)});
    }
    const int n = static_cast<int>(specs.size());

    for (bool randomLogits : {false, true}) {
        const std::uint64_t fakeSeed = randomLogits ? 777ULL : 0ULL;
        const std::vector<int> standaloneScores =
            runFakePolicyOnDestEnv(specs, randomLogits, fakeSeed);

        DestSearchConfig cfg;
        cfg.sims = 24;
        cfg.topM = 8;
        cfg.leafMode = DestLeafMode::Playout;
        cfg.backupMode = DestBackupMode::Max;
        cfg.gumbelScale = 0.0f;

        DestSearch search(n, 4, cfg, specs);
        search.reset();
        SearchBuffersStorage buf(n);
        int done = 0;
        int prevCount = 0;
        std::vector<int> searchScores(static_cast<std::size_t>(n), -1);
        std::vector<int> initPlayoutScores(static_cast<std::size_t>(n), -1);

        while (done < n) {
            search.advance(prevCount, prevCount ? buf.logits.data() : nullptr,
                           prevCount ? buf.values.data() : nullptr, buf.view());
            for (int r = 0; r < buf.doneCount; ++r) {
                const int gid = buf.doneGameIds[static_cast<std::size_t>(r)];
                searchScores[static_cast<std::size_t>(gid)] =
                    buf.doneScore[static_cast<std::size_t>(r)];
                initPlayoutScores[static_cast<std::size_t>(gid)] =
                    buf.doneInitialPlayoutScore[static_cast<std::size_t>(r)];
                ++done;
            }
            if (buf.evalCount > 0) {
                if (randomLogits) {
                    fillRandomLogits(buf, fakeSeed);
                } else {
                    fillFavorSlot1(buf, false);
                }
            }
            prevCount = buf.evalCount;
        }

        for (int i = 0; i < n; ++i) {
            const std::size_t ui = static_cast<std::size_t>(i);
            check(initPlayoutScores[ui] == standaloneScores[ui],
                  "initial playout score != standalone fake policy score at game " +
                      std::to_string(i) + ": " + std::to_string(initPlayoutScores[ui]) + " vs " +
                      std::to_string(standaloneScores[ui]));
            check(searchScores[ui] >= standaloneScores[ui],
                  "playout guarantee violated at game " + std::to_string(i) + ": " +
                      std::to_string(searchScores[ui]) + " < " +
                      std::to_string(standaloneScores[ui]));
        }
        std::cout << "  [ok] playout guarantee (randomLogits=" << randomLogits
                  << ") over " << n << " mixed-stage levels" << std::endl;
    }
}

void testTinyOptimality() {
    std::cout << "testTinyOptimality..." << std::flush << "\n";
    constexpr int n = 40;
    std::vector<EvalEpisodeSpec> specs;
    std::vector<int> optScores;
    for (int i = 0; i < n; ++i) {
        const std::uint64_t seed = 300ULL + static_cast<std::uint64_t>(i);
        specs.push_back(EvalEpisodeSpec{static_cast<int>(Stage::Tiny), seed});
        const Level level = generateLevel(seed, stageConfig(static_cast<int>(Stage::Tiny)));
        optScores.push_back(solveExactly(level).bestScore);
    }

    DestSearchConfig cfg;
    cfg.sims = 2000;
    cfg.topM = 16;
    cfg.leafMode = DestLeafMode::Playout;
    cfg.backupMode = DestBackupMode::Max;
    cfg.gumbelScale = 0.0f;

    DestSearch search(n, 8, cfg, specs);
    search.reset();
    SearchBuffersStorage buf(n);
    int done = 0;
    int prevCount = 0;
    std::vector<int> scores(n, -1);

    while (done < n) {
        search.advance(prevCount, prevCount ? buf.logits.data() : nullptr,
                       prevCount ? buf.values.data() : nullptr, buf.view());
        for (int r = 0; r < buf.doneCount; ++r) {
            const int gid = buf.doneGameIds[static_cast<std::size_t>(r)];
            scores[static_cast<std::size_t>(gid)] = buf.doneScore[static_cast<std::size_t>(r)];
            ++done;
        }
        if (buf.evalCount > 0) {
            fillFavorSlot1(buf, false);
        }
        prevCount = buf.evalCount;
    }

    int exact = 0;
    double scoreSum = 0.0;
    double optSum = 0.0;
    for (int i = 0; i < n; ++i) {
        const std::size_t ui = static_cast<std::size_t>(i);
        check(scores[ui] <= optScores[ui],
              "score exceeded exact optimum at tiny seed " + std::to_string(specs[ui].seed) +
                  ": " + std::to_string(scores[ui]) + " > " + std::to_string(optScores[ui]));
        if (scores[ui] == optScores[ui]) ++exact;
        scoreSum += scores[ui];
        optSum += optScores[ui];
    }
    std::cout << "  tiny optimal match: " << exact << "/" << n
              << " (" << (100.0 * exact / n) << "%), sum/opt = " << (scoreSum / optSum) << "\n";
    check(exact >= static_cast<int>(0.85 * n),
          "tiny optimality rate too low: " + std::to_string(exact) + "/" + std::to_string(n));
}

void testDeterminismAcrossThreads() {
    std::cout << "testDeterminismAcrossThreads..." << std::endl;
    constexpr int n = 32;
    std::vector<EvalEpisodeSpec> specs;
    for (int i = 0; i < n; ++i) {
        specs.push_back(EvalEpisodeSpec{i % 4, 2000ULL + static_cast<std::uint64_t>(i)});
    }

    auto run = [&](int threads) {
        DestSearchConfig cfg;
        cfg.sims = 20;
        cfg.topM = 8;
        cfg.leafMode = DestLeafMode::Value;
        cfg.backupMode = DestBackupMode::Mean;
        cfg.gumbelScale = 1.0f;
        cfg.seed = 99;
        DestSearch search(n, threads, cfg, specs);
        search.reset();
        SearchBuffersStorage buf(n);
        int done = 0;
        int prevCount = 0;
        std::vector<int> scores(n, -1);
        std::vector<int> moves(n, -1);
        std::vector<int> decs(n, -1);
        while (done < n) {
            search.advance(prevCount, prevCount ? buf.logits.data() : nullptr,
                           prevCount ? buf.values.data() : nullptr, buf.view());
            for (int r = 0; r < buf.doneCount; ++r) {
                const int gid = buf.doneGameIds[static_cast<std::size_t>(r)];
                scores[static_cast<std::size_t>(gid)] = buf.doneScore[static_cast<std::size_t>(r)];
                moves[static_cast<std::size_t>(gid)] = buf.doneMoves[static_cast<std::size_t>(r)];
                decs[static_cast<std::size_t>(gid)] = buf.doneDecisions[static_cast<std::size_t>(r)];
                ++done;
            }
            if (buf.evalCount > 0) fillFavorSlot1(buf, true);
            prevCount = buf.evalCount;
        }
        return std::tuple{scores, moves, decs, search.totalNetEvals(), search.totalDecisions()};
    };

    const auto r1 = run(1);
    const auto r8 = run(8);
    check(r1 == r8, "1-thread and 8-thread search results differ");
}

void testMemoryBoundAndSequentialHalvingBudget() {
    std::cout << "testMemoryBoundAndSequentialHalvingBudget..." << std::endl;
    // Long game with tight maxNodes cap (value mode + playout mode).
    {
        std::vector<EvalEpisodeSpec> specs = {{static_cast<int>(Stage::Full), 10042ULL}};
        DestSearchConfig cfg;
        cfg.sims = 32;
        cfg.topM = 16;
        cfg.leafMode = DestLeafMode::Value;
        cfg.backupMode = DestBackupMode::Max;
        cfg.maxNodes = 128;
        cfg.gumbelScale = 0.0f;

        DestSearch search(1, 1, cfg, specs);
        search.reset();
        SearchBuffersStorage buf(1);
        int prevCount = 0;
        while (!search.gameFinished(0)) {
            search.advance(prevCount, prevCount ? buf.logits.data() : nullptr,
                           prevCount ? buf.values.data() : nullptr, buf.view());
            check(search.gameNodeCount(0) <= static_cast<std::size_t>(cfg.maxNodes),
                  "node count exceeded maxNodes");
            check(search.gameMaxNodeCount(0) <= static_cast<std::size_t>(cfg.maxNodes),
                  "max observed node count exceeded maxNodes");
            if (buf.evalCount > 0) fillFavorSlot1(buf, false);
            prevCount = buf.evalCount;
        }
    }
    {
        std::vector<EvalEpisodeSpec> specs = {{static_cast<int>(Stage::Medium), 10042ULL}};
        DestSearchConfig cfg;
        cfg.sims = 16;
        cfg.topM = 8;
        cfg.leafMode = DestLeafMode::Playout;
        cfg.backupMode = DestBackupMode::Max;
        cfg.maxNodes = 128;
        cfg.gumbelScale = 0.0f;

        DestSearch search(1, 1, cfg, specs);
        search.reset();
        SearchBuffersStorage buf(1);
        int prevCount = 0;
        while (!search.gameFinished(0)) {
            search.advance(prevCount, prevCount ? buf.logits.data() : nullptr,
                           prevCount ? buf.values.data() : nullptr, buf.view());
            check(search.gameNodeCount(0) <= static_cast<std::size_t>(cfg.maxNodes),
                  "playout node count exceeded maxNodes");
            check(search.gameMaxNodeCount(0) <= static_cast<std::size_t>(cfg.maxNodes),
                  "playout max observed node count exceeded maxNodes");
            if (buf.evalCount > 0) fillFavorSlot1(buf, false);
            prevCount = buf.evalCount;
        }
    }

    // Sequential halving budget check in training mode (emits every root decision).
    for (int budget : {1, 7, 16, 32, 50, 64}) {
        DestSearchConfig tcfg;
        tcfg.sims = budget;
        tcfg.topM = 16;
        tcfg.leafMode = DestLeafMode::Value;
        tcfg.backupMode = DestBackupMode::Mean;
        tcfg.gumbelScale = 1.0f;
        tcfg.seed = 31415ULL + static_cast<std::uint64_t>(budget);

        DestSearch tsearch(4, 2, tcfg, {0.0f, 0.0f, 1.0f, 0.0f, 0.0f});
        tsearch.reset();
        SearchBuffersStorage tbuf(4, true);
        int prev = 0;
        int seenDecisions = 0;
        while (seenDecisions < 20) {
            tsearch.advance(prev, prev ? tbuf.logits.data() : nullptr,
                            prev ? tbuf.values.data() : nullptr, tbuf.view(true));
            for (int r = 0; r < tbuf.decCount; ++r) {
                const int gid = tbuf.decGameIds[static_cast<std::size_t>(r)];
                const std::uint8_t* m =
                    tbuf.decMask.data() + static_cast<std::size_t>(r) * kDestSlots;
                const float* p = tbuf.decPolicy.data() + static_cast<std::size_t>(r) * kDestSlots;
                int validCount = 0;
                double psum = 0.0;
                for (int s = 0; s < kDestSlots; ++s) {
                    if (m[s]) {
                        ++validCount;
                        psum += p[s];
                    } else {
                        check(p[s] == 0.0f, "non-zero improved policy on invalid slot");
                    }
                }
                check(std::abs(psum - 1.0) < 1e-4, "improved policy does not sum to 1");
                const int used = tsearch.gameLastDecisionSims(gid);
                if (validCount >= 2) {
                    check(used == budget,
                          "sequential halving sims mismatch: got " + std::to_string(used) +
                              " expected " + std::to_string(budget));
                } else {
                    check(used == 0, "forced single-slot decision ran simulations");
                }
                ++seenDecisions;
            }
            if (tbuf.evalCount > 0) fillFavorSlot1(tbuf, true);
            prev = tbuf.evalCount;
        }
    }
}

void testDecGoldScaleAndVaryConditions() {
    std::cout << "testDecGoldScaleAndVaryConditions..." << std::endl;

    // 1. Check decGold, decScale, and per-episode monotonicity across mixed stages.
    {
        constexpr int n = 8;
        DestSearchConfig cfg;
        cfg.sims = 4;
        cfg.topM = 4;
        cfg.leafMode = DestLeafMode::Value;
        cfg.backupMode = DestBackupMode::Mean;
        cfg.gumbelScale = 1.0f;
        cfg.seed = 2026;
        cfg.varyConditions = true;

        DestSearch search(n, 2, cfg, {0.4f, 0.4f, 0.2f, 0.0f, 0.0f});
        search.reset();
        SearchBuffersStorage buf(n, true);

        struct PendingRec {
            std::int32_t gold;
            float scale;
        };
        std::vector<std::vector<PendingRec>> pending(n);
        int prev = 0;
        int doneEpisodes = 0;

        for (int step = 0; step < 500 && doneEpisodes < 16; ++step) {
            search.advance(prev, prev ? buf.logits.data() : nullptr,
                           prev ? buf.values.data() : nullptr, buf.view(true));

            for (int r = 0; r < buf.decCount; ++r) {
                const int gid = buf.decGameIds[static_cast<std::size_t>(r)];
                const std::int32_t g = buf.decGold[static_cast<std::size_t>(r)];
                const float sc = buf.decScale[static_cast<std::size_t>(r)];
                if (pending[static_cast<std::size_t>(gid)].empty()) {
                    check(g == 0, "first decision gold != 0");
                } else {
                    const PendingRec& back = pending[static_cast<std::size_t>(gid)].back();
                    check(g >= back.gold, "decGold decreased within episode");
                    check(std::abs(sc - back.scale) < 1e-6f, "decScale changed within episode");
                }
                pending[static_cast<std::size_t>(gid)].push_back(PendingRec{g, sc});
            }

            for (int r = 0; r < buf.doneCount; ++r) {
                const int gid = buf.doneGameIds[static_cast<std::size_t>(r)];
                const auto& recs = pending[static_cast<std::size_t>(gid)];
                const int epDecs = buf.doneDecisions[static_cast<std::size_t>(r)];
                const float expectedScale =
                    std::sqrt(25.0f + static_cast<float>(buf.doneTotalGold[static_cast<std::size_t>(r)]));
                check(static_cast<int>(recs.size()) == epDecs,
                      "pending count != doneDecisions: " + std::to_string(recs.size()) + " vs " +
                          std::to_string(epDecs));
                for (const PendingRec& rec : recs) {
                    check(std::abs(rec.scale - expectedScale) < 1e-5f,
                          "decScale mismatch vs sqrt(25 + doneTotalGold)");
                }
                pending[static_cast<std::size_t>(gid)].clear();
                ++doneEpisodes;
            }

            if (buf.evalCount > 0) fillFavorSlot1(buf, true);
            prev = buf.evalCount;
        }
        check(doneEpisodes >= 16, "expected at least 16 completed episodes");
    }

    // 2. Toggle varyConditions mid-run and confirm finished-level obs rebuilds with
    //    the episode's original varyConditions flag, not the current config value.
    for (bool initialVary : {true, false}) {
        constexpr int n = 8;
        DestSearchConfig cfg;
        cfg.sims = 0;
        cfg.topM = 4;
        cfg.leafMode = DestLeafMode::Value;
        cfg.backupMode = DestBackupMode::Mean;
        cfg.gumbelScale = 0.0f;
        cfg.seed = initialVary ? 1111 : 2222;
        cfg.varyConditions = initialVary;

        DestSearch search(n, 2, cfg, {1.0f, 0.0f, 0.0f, 0.0f, 0.0f});
        search.reset();
        // Flip varyConditions immediately after reset; active episodes were loaded with initialVary.
        search.setVaryConditions(!initialVary);

        SearchBuffersStorage buf(n, true);
        int prev = 0;
        int checkedDone = 0;
        int differedFromFlipped = 0;
        std::vector<bool> firstDone(n, false);
        std::vector<std::vector<std::int32_t>> actionsPerGame(n);

        for (int step = 0; step < 200 && checkedDone < n; ++step) {
            search.advance(prev, prev ? buf.logits.data() : nullptr,
                           prev ? buf.values.data() : nullptr, buf.view(true));

            // Index decision rows emitted in this advance call by game id.
            std::vector<int> decRowOf(n, -1);
            for (int r = 0; r < buf.decCount; ++r) {
                const int gid = buf.decGameIds[static_cast<std::size_t>(r)];
                decRowOf[static_cast<std::size_t>(gid)] = r;
                if (!firstDone[static_cast<std::size_t>(gid)]) {
                    actionsPerGame[static_cast<std::size_t>(gid)].push_back(
                        buf.decAction[static_cast<std::size_t>(r)]);
                }
            }

            for (int r = 0; r < buf.doneCount; ++r) {
                const int gid = buf.doneGameIds[static_cast<std::size_t>(r)];
                if (firstDone[static_cast<std::size_t>(gid)]) continue;
                firstDone[static_cast<std::size_t>(gid)] = true;
                const int dr = decRowOf[static_cast<std::size_t>(gid)];
                check(dr >= 0, "done game missing its last decision row in same advance()");
                if (dr < 0) continue;
                const std::size_t udr = static_cast<std::size_t>(dr);
                const std::int32_t st = buf.doneStage[static_cast<std::size_t>(r)];
                const std::uint64_t sd = buf.doneSeed[static_cast<std::size_t>(r)];

                // Verify that the emitted decScale and rebuilt obs match the level loaded with initialVary.
                DestSlot origSlot;
                State sOrig = origSlot.loadLevel(st, sd, initialVary);
                const auto& acts = actionsPerGame[static_cast<std::size_t>(gid)];
                check(static_cast<int>(acts.size()) ==
                          buf.doneDecisions[static_cast<std::size_t>(r)],
                      "recorded actions count != doneDecisions");
                for (std::size_t k = 0; k + 1 < acts.size(); ++k) {
                    origSlot.buildCandidates(sOrig, nullptr, nullptr, nullptr, nullptr);
                    State nxt;
                    origSlot.replayRoute(sOrig, origSlot.routes[static_cast<std::size_t>(acts[k])],
                                         nxt);
                    sOrig = nxt;
                }

                const float origScale =
                    std::sqrt(25.0f + static_cast<float>(origSlot.cache.totalGold));
                check(std::abs(buf.decScale[udr] - origScale) < 1e-5f,
                      "done episode scale mismatch with initialVary=" +
                          std::to_string(initialVary));

                std::vector<float> n0(kNearElements), f0(kFarElements), u0(kNumberFeatures);
                std::vector<std::uint8_t> m0(kDestSlots);
                std::vector<float> c0(kDestCandElements), p0(kDestPairElements);
                std::vector<std::int32_t> ce0(kDestCellElements);
                origSlot.writeObservation(sOrig, n0.data(), f0.data(), u0.data());
                origSlot.buildCandidates(sOrig, m0.data(), c0.data(), p0.data(), ce0.data());

                check(std::memcmp(buf.decNear.data() + udr * kNearElements, n0.data(),
                                  kNearElements * sizeof(float)) == 0,
                      "rebuilt decNear mismatch with initialVary");
                check(std::memcmp(buf.decFar.data() + udr * kFarElements, f0.data(),
                                  kFarElements * sizeof(float)) == 0,
                      "rebuilt decFar mismatch with initialVary");
                check(std::memcmp(buf.decNumbers.data() + udr * kNumberFeatures, u0.data(),
                                  kNumberFeatures * sizeof(float)) == 0,
                      "rebuilt decNumbers mismatch with initialVary");
                check(std::memcmp(buf.decMask.data() + udr * kDestSlots, m0.data(),
                                  kDestSlots) == 0,
                      "rebuilt decMask mismatch with initialVary");
                check(std::memcmp(buf.decCand.data() + udr * kDestCandElements, c0.data(),
                                  kDestCandElements * sizeof(float)) == 0,
                      "rebuilt decCand mismatch with initialVary");
                check(std::memcmp(buf.decPair.data() + udr * kDestPairElements, p0.data(),
                                  kDestPairElements * sizeof(float)) == 0,
                      "rebuilt decPair mismatch with initialVary");
                check(std::memcmp(buf.decCell.data() + udr * kDestCellElements, ce0.data(),
                                  kDestCellElements * sizeof(std::int32_t)) == 0,
                      "rebuilt decCell mismatch with initialVary");

                // Confirm that rebuilding the same (stage, seed) with the toggled flag produces
                // a different observation on at least one game.
                DestSlot flipSlot;
                (void)flipSlot.loadLevel(st, sd, !initialVary);
                if (flipSlot.level.maxHealth() != origSlot.level.maxHealth() ||
                    flipSlot.cache.totalGold != origSlot.cache.totalGold ||
                    flipSlot.level.timeLimit() != origSlot.level.timeLimit()) {
                    ++differedFromFlipped;
                }
                ++checkedDone;
            }

            if (buf.evalCount > 0) fillFavorSlot1(buf, false);
            prev = buf.evalCount;
        }
        check(checkedDone == n, "expected all games to finish their first episode");
        check(differedFromFlipped > 0,
              "expected toggled varyConditions to differ from initialVary on at least one game");
    }
}

}  // namespace

int main() {
    testRandomOrderCacheEquivalence();
    testScaledRewardSums();
    testPlayoutGuaranteeAndSims();
    testTinyOptimality();
    testDeterminismAcrossThreads();
    testMemoryBoundAndSequentialHalvingBudget();
    testDecGoldScaleAndVaryConditions();

    if (g_failures == 0) {
        std::cout << "ALL SEARCH TESTS PASSED\n";
        return 0;
    }
    std::cerr << g_failures << " CHECK(S) FAILED\n";
    return 1;
}
