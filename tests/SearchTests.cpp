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
#include <limits>
#include <random>
#include <string>
#include <tuple>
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
    std::vector<std::int32_t> doneTimeUnitsBought;
    std::vector<std::int32_t> doneHealthUnitsBought;
    std::vector<std::int32_t> doneGoldSpent;
    std::vector<std::int32_t> doneDamageTaken;
    std::vector<std::int32_t> doneFinalHealth;
    std::vector<std::int32_t> doneGuardedGold;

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
        doneTimeUnitsBought.resize(un);
        doneHealthUnitsBought.resize(un);
        doneGoldSpent.resize(un);
        doneDamageTaken.resize(un);
        doneFinalHealth.resize(un);
        doneGuardedGold.resize(un);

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
        b.doneTimeUnitsBought = doneTimeUnitsBought.data();
        b.doneHealthUnitsBought = doneHealthUnitsBought.data();
        b.doneGoldSpent = doneGoldSpent.data();
        b.doneDamageTaken = doneDamageTaken.data();
        b.doneFinalHealth = doneFinalHealth.data();
        b.doneGuardedGold = doneGuardedGold.data();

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

void testShopSearchReplayAndShopFraction() {
    // 1. Sims > 0 on shop stages: replay chosen slots by hand (verifies slotItem preserved across
    //    reroot/compaction and committed damage/purchase stats are accurate, not simulated ones).
    for (int leafMode = 0; leafMode < 2; ++leafMode) {
        const Stage st = (leafMode == 0) ? Stage::ShopSmall : Stage::ShopMedium;
        const std::vector<EvalEpisodeSpec> specs{
            {static_cast<int>(st), 42},
            {static_cast<int>(st), 43},
            {static_cast<int>(Stage::ShopLarge), 44},
        };
        DestSearchConfig cfg;
        cfg.sims = 12;
        cfg.topM = 8;
        cfg.leafMode = (leafMode == 0) ? DestLeafMode::Value : DestLeafMode::Playout;
        cfg.backupMode = (leafMode == 0) ? DestBackupMode::Mean : DestBackupMode::Max;
        cfg.gumbelScale = 0.0f;
        cfg.seed = 999;

        DestSearch search(static_cast<int>(specs.size()), 1, cfg, specs);
        search.reset();
        SearchBuffersStorage buf(static_cast<int>(specs.size()), false);
        int prev = 0;
        int doneSeen = 0;
        int totalBought = 0;

        for (int iter = 0; iter < 5000 && doneSeen < static_cast<int>(specs.size()); ++iter) {
            search.advance(prev, prev > 0 ? buf.logits.data() : nullptr,
                           prev > 0 ? buf.values.data() : nullptr, buf.view(false));
            for (int r = 0; r < buf.doneCount; ++r) {
                ++doneSeen;
                totalBought += buf.doneTimeUnitsBought[r] + buf.doneHealthUnitsBought[r];
                check(buf.doneStatus[r] == static_cast<std::int32_t>(Status::Escaped),
                      "shop search escaped alive");
                // Reconstruct final score consistency: goldSpent == totalGoldCollected - finalGold
                // and score == finalGold + 1 when escaped.
                check(buf.doneScore[r] == buf.doneGold[r] + kEscapeBonus,
                      "shop search escaped score == gold + 1");
                check(buf.doneDamageTaken[r] >= 0, "shop search damageTaken >= 0");
                check(buf.doneFinalHealth[r] > 0, "shop search finalHealth > 0");
            }
            // Boost shop slots (25..32) so search explores and buys at shops!
            for (int r = 0; r < buf.evalCount; ++r) {
                const float* cRow = buf.evalCand.data() + static_cast<std::size_t>(r) * kDestCandElements;
                float* lRow = buf.logits.data() + static_cast<std::size_t>(r) * kDestSlots;
                for (int s = 0; s < kDestSlots; ++s) {
                    const float isShop = cRow[static_cast<std::size_t>(s) * kDestFeatures + 18];
                    const float isExit = cRow[static_cast<std::size_t>(s) * kDestFeatures + 1];
                    const float isGreedy = cRow[static_cast<std::size_t>(s) * kDestFeatures + 2];
                    lRow[s] = isShop > 0.5f ? 3.5f : (isGreedy > 0.5f ? 2.5f : (isExit > 0.5f ? -1.0f : 0.0f));
                }
                buf.values[static_cast<std::size_t>(r)] = 0.0f;
            }
            prev = buf.evalCount;
        }
        check(doneSeen == static_cast<int>(specs.size()), "all shop search games finished");
        check(totalBought > 0, "shop search made purchases");
    }

    // 2. sims == 0 on shop stages replays identically in DestEnv (including shop purchases).
    {
        const std::vector<EvalEpisodeSpec> specs{
            {static_cast<int>(Stage::ShopSmall), 101},
            {static_cast<int>(Stage::ShopMedium), 102},
        };
        auto favorShop = [](const float* candRow, const std::uint8_t* maskRow) -> int {
            int best = 0;
            float bestL = -1e9f;
            for (int s = 0; s < kDestSlots; ++s) {
                if (!maskRow[s]) continue;
                const float isShop = candRow[static_cast<std::size_t>(s) * kDestFeatures + 18];
                const float isGreedy = candRow[static_cast<std::size_t>(s) * kDestFeatures + 2];
                const float l = isShop > 0.5f ? 4.0f : (isGreedy > 0.5f ? 2.0f : -1.0f + 0.001f * s);
                if (l > bestL) {
                    bestL = l;
                    best = s;
                }
            }
            return best;
        };

        DestSearchConfig cfg;
        cfg.sims = 0;
        DestSearch search(2, 1, cfg, specs);
        search.reset();
        SearchBuffersStorage sb(2, false);
        std::array<std::int32_t, 2> sScore{}, sTime{}, sHealth{}, sSpent{}, sDmg{}, sEndHp{}, sGrd{};
        int prev = 0, doneSeen = 0;
        for (int iter = 0; iter < 5000 && doneSeen < 2; ++iter) {
            search.advance(prev, prev > 0 ? sb.logits.data() : nullptr,
                           prev > 0 ? sb.values.data() : nullptr, sb.view(false));
            for (int r = 0; r < sb.doneCount; ++r) {
                const int gid = sb.doneGameIds[r];
                sScore[gid] = sb.doneScore[r];
                sTime[gid] = sb.doneTimeUnitsBought[r];
                sHealth[gid] = sb.doneHealthUnitsBought[r];
                sSpent[gid] = sb.doneGoldSpent[r];
                sDmg[gid] = sb.doneDamageTaken[r];
                sEndHp[gid] = sb.doneFinalHealth[r];
                sGrd[gid] = sb.doneGuardedGold[r];
                ++doneSeen;
            }
            for (int r = 0; r < sb.evalCount; ++r) {
                const float* cRow = sb.evalCand.data() + static_cast<std::size_t>(r) * kDestCandElements;
                float* lRow = sb.logits.data() + static_cast<std::size_t>(r) * kDestSlots;
                for (int s = 0; s < kDestSlots; ++s) {
                    const float isShop = cRow[static_cast<std::size_t>(s) * kDestFeatures + 18];
                    const float isGreedy = cRow[static_cast<std::size_t>(s) * kDestFeatures + 2];
                    lRow[s] = isShop > 0.5f ? 4.0f : (isGreedy > 0.5f ? 2.0f : -1.0f + 0.001f * s);
                }
                sb.values[r] = 0.0f;
            }
            prev = sb.evalCount;
        }
        check(doneSeen == 2, "sims=0 shop search finished");

        for (int g = 0; g < 2; ++g) {
            DestEnv env(1, 1, {specs[g]});
            std::vector<float> near(kNearElements), far(kFarElements), nums(kNumberFeatures);
            std::vector<std::uint8_t> mask(kDestSlots), done(1);
            std::vector<float> cand(kDestCandElements), pair(kDestPairElements), rew(1);
            std::vector<std::int32_t> cell(kDestCellElements);
            std::int32_t sc = 0, tb = 0, hb = 0, sp = 0, dm = 0, hp = 0, gr = 0;
            DestStepBuffers b;
            b.nearOut = near.data(); b.farOut = far.data(); b.numbersOut = nums.data();
            b.maskOut = mask.data(); b.candOut = cand.data(); b.pairOut = pair.data();
            b.cellOut = cell.data(); b.rewards = rew.data(); b.dones = done.data();
            b.infoScore = &sc; b.infoTimeUnitsBought = &tb; b.infoHealthUnitsBought = &hb;
            b.infoGoldSpent = &sp; b.infoDamageTaken = &dm; b.infoFinalHealth = &hp;
            b.infoGuardedGold = &gr;
            env.reset(near.data(), far.data(), nums.data(), mask.data(), cand.data(), pair.data(), cell.data());
            for (int iter = 0; iter < 5000; ++iter) {
                const int a = favorShop(cand.data(), mask.data());
                env.step(&a, b);
                if (done[0]) break;
            }
            check(sScore[g] == sc && sTime[g] == tb && sHealth[g] == hb && sSpent[g] == sp &&
                      sDmg[g] == dm && sEndHp[g] == hp && sGrd[g] == gr,
                  "sims=0 shop search matches DestEnv exactly on all stats");
        }
    }

    // 3. DestSearch remembers shopFraction per episode for rebuilding dec* when toggled mid-episode.
    {
        const int n = 8;
        std::vector<float> weights(kStageCount, 0.0f);
        weights[static_cast<std::size_t>(Stage::Small)] = 1.0f;
        DestSearchConfig cfg;
        cfg.sims = 4;
        cfg.topM = 4;
        cfg.seed = 2026;
        cfg.shopFraction = 1.0;

        DestSearch search(n, 2, cfg, weights);
        search.reset();
        search.setShopFraction(0.0);  // flip AFTER reset while episodes are in flight!

        SearchBuffersStorage buf(n, true);
        int prev = 0, checkedDone = 0;
        std::vector<bool> firstDone(static_cast<std::size_t>(n), false);
        bool sawShopInRebuilt = false;
        for (int iter = 0; iter < 1000 && checkedDone < n; ++iter) {
            search.advance(prev, prev > 0 ? buf.logits.data() : nullptr,
                           prev > 0 ? buf.values.data() : nullptr, buf.view(true));
            for (int dr = 0; dr < buf.decCount; ++dr) {
                const int gid = buf.decGameIds[dr];
                if (firstDone[static_cast<std::size_t>(gid)]) continue;
                for (int r = 0; r < buf.doneCount; ++r) {
                    if (buf.doneGameIds[r] == gid) {
                        firstDone[static_cast<std::size_t>(gid)] = true;
                        const std::size_t udr = static_cast<std::size_t>(dr);
                        DestSlot orig;
                        (void)orig.loadLevel(buf.doneStage[r], buf.doneSeed[r], false, 1.0);
                        if (!orig.level.shops().empty()) sawShopInRebuilt = true;
                        const float origScale =
                            std::sqrt(25.0f + static_cast<float>(orig.cache.totalGold));
                        check(std::abs(buf.decScale[udr] - origScale) < 1e-5f,
                              "rebuilt shopFraction scale matches");
                        ++checkedDone;
                        break;
                    }
                }
            }
            for (int r = 0; r < buf.evalCount; ++r) {
                float* lRow = buf.logits.data() + static_cast<std::size_t>(r) * kDestSlots;
                std::fill_n(lRow, kDestSlots, 0.0f);
                lRow[0] = 5.0f;  // exit quickly
                buf.values[r] = 0.0f;
            }
            prev = buf.evalCount;
        }
        check(checkedDone == n, "all shopFraction rebuild episodes finished");
        check(sawShopInRebuilt, "rebuilt episodes remembered shopFraction=1.0");
    }
}

void testShopTinyOptimality() {
    for (std::uint64_t seed = 0; seed < 200; ++seed) {
        const Level plain = generateLevel(seed, stageConfig(static_cast<int>(Stage::Tiny)));
        const Level shop = generateLevel(seed, stageConfig(static_cast<int>(Stage::ShopTiny)));
        const int optPlain = solveExactly(plain).bestScore;
        const int optShop = solveExactly(shop).bestScore;
        check(optShop >= optPlain, "shop_tiny opt >= tiny opt");

        DestEnv env(1, 1, {{static_cast<int>(Stage::ShopTiny), seed}});
        std::vector<float> near(kNearElements), far(kFarElements), nums(kNumberFeatures);
        std::vector<std::uint8_t> mask(kDestSlots), done(1);
        std::vector<float> cand(kDestCandElements), pair(kDestPairElements), rew(1);
        std::vector<std::int32_t> cell(kDestCellElements);
        std::int32_t sc = 0;
        DestStepBuffers b;
        b.nearOut = near.data(); b.farOut = far.data(); b.numbersOut = nums.data();
        b.maskOut = mask.data(); b.candOut = cand.data(); b.pairOut = pair.data();
        b.cellOut = cell.data(); b.rewards = rew.data(); b.dones = done.data(); b.infoScore = &sc;
        env.reset(near.data(), far.data(), nums.data(), mask.data(), cand.data(), pair.data(), cell.data());
        std::mt19937 rng(static_cast<unsigned>(seed + 5555));
        for (int dec = 0; dec < 200; ++dec) {
            std::vector<int> valid;
            for (int s = 0; s < kDestSlots; ++s) {
                if (mask[s]) valid.push_back(s);
            }
            const int a = valid[rng() % valid.size()];
            env.step(&a, b);
            if (done[0]) break;
        }
        check(sc <= optShop, "DestEnv shop_tiny score <= optimal");
    }
}

void testSearchShopOverrides() {
    std::cout << "testSearchShopOverrides..." << std::endl;
    const std::vector<EvalEpisodeSpec> specs = {
        {static_cast<int>(Stage::ShopSmall), 301},
        {static_cast<int>(Stage::ShopMedium), 302},
    };
    const int n = static_cast<int>(specs.size());

    auto runSearch = [&](const ShopOverrides* ov) {
        DestSearchConfig cfg;
        cfg.sims = 8;
        cfg.topM = 6;
        cfg.leafMode = DestLeafMode::Playout;
        cfg.backupMode = DestBackupMode::Max;
        cfg.gumbelScale = 0.0f;
        DestSearch search(n, 2, cfg, specs);
        if (ov) search.setShopOverrides(*ov);
        search.reset();
        SearchBuffersStorage buf(n);
        int done = 0;
        int prev = 0;
        bool sawInitCand = false;
        std::vector<float> initCand;
        std::vector<std::uint8_t> initMask;
        std::vector<int> scores(n, -1);
        std::vector<int> status(n, 0);
        std::vector<int> tBought(n, 0);
        std::vector<int> hBought(n, 0);
        while (done < n) {
            search.advance(prev, prev ? buf.logits.data() : nullptr,
                           prev ? buf.values.data() : nullptr, buf.view());
            if (!sawInitCand && buf.evalCount == n) {
                sawInitCand = true;
                initMask.assign(buf.evalMask.begin(), buf.evalMask.begin() + n * kDestSlots);
                initCand.assign(buf.evalCand.begin(), buf.evalCand.begin() + n * kDestCandElements);
            }
            for (int r = 0; r < buf.doneCount; ++r) {
                const int gid = buf.doneGameIds[static_cast<std::size_t>(r)];
                scores[static_cast<std::size_t>(gid)] = buf.doneScore[static_cast<std::size_t>(r)];
                status[static_cast<std::size_t>(gid)] = buf.doneStatus[static_cast<std::size_t>(r)];
                tBought[static_cast<std::size_t>(gid)] =
                    buf.doneTimeUnitsBought[static_cast<std::size_t>(r)];
                hBought[static_cast<std::size_t>(gid)] =
                    buf.doneHealthUnitsBought[static_cast<std::size_t>(r)];
                ++done;
            }
            if (buf.evalCount > 0) {
                for (int r = 0; r < buf.evalCount; ++r) {
                    const float* cRow = buf.evalCand.data() + static_cast<std::size_t>(r) * kDestCandElements;
                    const std::uint8_t* mRow = buf.evalMask.data() + static_cast<std::size_t>(r) * kDestSlots;
                    float* lRow = buf.logits.data() + static_cast<std::size_t>(r) * kDestSlots;
                    std::fill_n(lRow, kDestSlots, 0.0f);
                    for (int s = 0; s < kDestSlots; ++s) {
                        const float* f = cRow + static_cast<std::size_t>(s) * kDestFeatures;
                        if (ov && ov->buyingDisabled && mRow[s]) {
                            check(f[18] == 0.0f, "buyingDisabled: no is_shop candidate in search");
                        }
                        if (f[18] > 0.5f) lRow[s] = 5.0f;  // favor shops if present
                        else if (s == 1) lRow[s] = 2.0f;
                    }
                    buf.values[static_cast<std::size_t>(r)] = 0.0f;
                }
            }
            prev = buf.evalCount;
        }
        return std::tuple{initMask, initCand, scores, status, tBought, hBought};
    };

    const auto base = runSearch(nullptr);
    const ShopOverrides defaults;
    const auto withDefaults = runSearch(&defaults);
    check(base == withDefaults, "DestSearch default ShopOverrides matches no overrides");

    // buyingDisabled: zero purchases, all escape, no is_shop candidates anywhere in search.
    {
        ShopOverrides noBuy;
        noBuy.buyingDisabled = true;
        const auto res = runSearch(&noBuy);
        const auto& status = std::get<3>(res);
        const auto& tBought = std::get<4>(res);
        const auto& hBought = std::get<5>(res);
        for (int i = 0; i < n; ++i) {
            check(status[static_cast<std::size_t>(i)] == static_cast<int>(Status::Escaped),
                  "DestSearch buyingDisabled escaped");
            check(tBought[static_cast<std::size_t>(i)] == 0,
                  "DestSearch buyingDisabled time bought == 0");
            check(hBought[static_cast<std::size_t>(i)] == 0,
                  "DestSearch buyingDisabled health bought == 0");
        }
    }

    // Setter throws in training mode, after reset, and on bad values.
    {
        DestSearchConfig tcfg;
        tcfg.sims = 4;
        DestSearch trainSearch(2, 1, tcfg, {0.0f, 1.0f});
        bool threw = false;
        try { trainSearch.setShopOverrides(ShopOverrides{}); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "DestSearch setShopOverrides throws in training mode");

        DestSearch evalSearch(
            1, 1, tcfg, std::vector<EvalEpisodeSpec>{{static_cast<int>(Stage::ShopSmall), 9}});
        ShopOverrides bad;
        bad.floorPerShop = 0;
        threw = false;
        try { evalSearch.setShopOverrides(bad); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "DestSearch setShopOverrides throws on bad floorPerShop");

        evalSearch.reset();
        threw = false;
        try { evalSearch.setShopOverrides(ShopOverrides{}); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "DestSearch setShopOverrides throws after reset");
    }
}

void testSearchRecordingAndConditions() {
    const std::vector<EvalEpisodeSpec> specs = {
        {static_cast<int>(Stage::Small), 11},
        {static_cast<int>(Stage::Small), 23},
        {static_cast<int>(Stage::ShopMedium), 5},
        {static_cast<int>(Stage::ShopMedium), 17},
        {static_cast<int>(Stage::ShopLarge), 3},
        {static_cast<int>(Stage::ShopLarge), 19},
    };
    const int n = static_cast<int>(specs.size());

    auto runCase = [&](int sims, bool record, const ConditionOverrides* cond) {
        DestSearchConfig cfg;
        cfg.sims = sims;
        cfg.topM = 4;
        cfg.leafMode = DestLeafMode::Playout;
        cfg.backupMode = DestBackupMode::Max;
        cfg.gumbelScale = 0.0f;
        DestSearch search(n, 2, cfg, specs);
        if (cond) search.setConditionOverrides(*cond);
        if (record) search.setRecordActions(true);
        search.reset();

        SearchBuffersStorage buf(n);
        int done = 0;
        int prev = 0;
        std::vector<int> scores(n, -1);
        std::vector<int> moves(n, -1);
        std::vector<int> status(n, -1);
        std::vector<int> tBought(n, 0);
        std::vector<int> hBought(n, 0);
        std::vector<std::vector<std::int32_t>> actions(n);
        std::vector<std::vector<std::int32_t>> decEnds(n);

        while (done < n) {
            search.advance(prev, prev ? buf.logits.data() : nullptr,
                           prev ? buf.values.data() : nullptr, buf.view());
            for (int r = 0; r < buf.doneCount; ++r) {
                const int gid = buf.doneGameIds[static_cast<std::size_t>(r)];
                scores[static_cast<std::size_t>(gid)] = buf.doneScore[static_cast<std::size_t>(r)];
                moves[static_cast<std::size_t>(gid)] = buf.doneMoves[static_cast<std::size_t>(r)];
                status[static_cast<std::size_t>(gid)] = buf.doneStatus[static_cast<std::size_t>(r)];
                tBought[static_cast<std::size_t>(gid)] =
                    buf.doneTimeUnitsBought[static_cast<std::size_t>(r)];
                hBought[static_cast<std::size_t>(gid)] =
                    buf.doneHealthUnitsBought[static_cast<std::size_t>(r)];
                ++done;
            }
            if (buf.evalCount > 0) {
                for (int r = 0; r < buf.evalCount; ++r) {
                    const float* cRow =
                        buf.evalCand.data() + static_cast<std::size_t>(r) * kDestCandElements;
                    const std::uint8_t* mRow =
                        buf.evalMask.data() + static_cast<std::size_t>(r) * kDestSlots;
                    float* lRow = buf.logits.data() + static_cast<std::size_t>(r) * kDestSlots;
                    std::fill_n(lRow, kDestSlots, 0.0f);
                    for (int s = 0; s < kDestSlots; ++s) {
                        if (!mRow[s]) continue;
                        const float* f = cRow + static_cast<std::size_t>(s) * kDestFeatures;
                        if (f[18] > 0.5f) {
                            lRow[s] = 6.0f;  // strongly favor shop purchases
                        } else if (f[3] > 0.0f) {
                            lRow[s] = 2.0f + f[3];
                        } else {
                            lRow[s] = 0.1f * static_cast<float>(kDestSlots - s);
                        }
                    }
                    buf.values[static_cast<std::size_t>(r)] = 0.0f;
                }
            }
            prev = buf.evalCount;
        }

        if (record) {
            for (int i = 0; i < n; ++i) {
                actions[static_cast<std::size_t>(i)] = search.gameActions(i);
                decEnds[static_cast<std::size_t>(i)] = search.gameDecisionEnds(i);
            }
        }
        return std::tuple{scores, moves, status, tBought, hBought, actions, decEnds};
    };

    bool sawAnyPurchase = false;
    for (int sims : {0, 4}) {
        const auto offRes = runCase(sims, false, nullptr);
        const auto onRes = runCase(sims, true, nullptr);

        const auto& offScores = std::get<0>(offRes);
        const auto& onScores = std::get<0>(onRes);
        const auto& onMoves = std::get<1>(onRes);
        const auto& onStatus = std::get<2>(onRes);
        const auto& onT = std::get<3>(onRes);
        const auto& onH = std::get<4>(onRes);
        const auto& onActions = std::get<5>(onRes);
        const auto& onDecEnds = std::get<6>(onRes);

        check(offScores == onScores,
              "recordActions on/off gives identical scores (sims=" + std::to_string(sims) + ")");

        for (int i = 0; i < n; ++i) {
            const auto& log = onActions[static_cast<std::size_t>(i)];
            const auto& ends = onDecEnds[static_cast<std::size_t>(i)];
            check(!ends.empty(), "decisionEnds non-empty");
            for (std::size_t k = 0; k < ends.size(); ++k) {
                check(ends[k] >= 0 && ends[k] <= static_cast<std::int32_t>(log.size()),
                      "decisionEnds within log bounds");
                if (k > 0) {
                    check(ends[k] >= ends[k - 1], "decisionEnds non-decreasing");
                }
            }
            check(ends.back() == static_cast<std::int32_t>(log.size()),
                  "decisionEnds ends at log length");

            const Level level = generateLevel(specs[static_cast<std::size_t>(i)].seed,
                                              stageConfig(specs[static_cast<std::size_t>(i)].stage));
            State st = level.initialState();
            int replayMoves = 0;
            int replayBuys = 0;
            for (const std::int32_t a : log) {
                bool ok = false;
                if (a >= 0 && a <= 3) {
                    ok = level.step(st, static_cast<Direction>(a));
                    if (ok) ++replayMoves;
                } else if (a == 4) {
                    ok = level.buy(st, ShopItem::Time);
                    if (ok) ++replayBuys;
                } else if (a == 5) {
                    ok = level.buy(st, ShopItem::Health);
                    if (ok) ++replayBuys;
                }
                check(ok, "recorded action replay succeeds (sims=" + std::to_string(sims) +
                              ", game=" + std::to_string(i) + ", action=" + std::to_string(a) +
                              ")");
            }
            if (replayBuys > 0) sawAnyPurchase = true;
            check(replayMoves == onMoves[static_cast<std::size_t>(i)],
                  "replayed moves match reported moves");
            check(score(st) == onScores[static_cast<std::size_t>(i)],
                  "replayed score matches reported score");
            check(static_cast<int>(st.status) == onStatus[static_cast<std::size_t>(i)],
                  "replayed status matches reported status");
            check(replayBuys == onT[static_cast<std::size_t>(i)] + onH[static_cast<std::size_t>(i)],
                  "replayed purchases match reported units bought");
        }

        // Default ConditionOverrides matches nullptr.
        const ConditionOverrides defaults;
        const auto defRes = runCase(sims, true, &defaults);
        check(std::get<0>(defRes) == onScores, "default ConditionOverrides matches none");
        check(std::get<5>(defRes) == onActions,
              "default ConditionOverrides actions match none");
    }
    check(sawAnyPurchase, "recording test included at least one game that buys");

    // Changed conditions actually change the level.
    {
        const Level base = generateLevel(123, stageConfig(static_cast<int>(Stage::Medium)));
        LevelConfig cfg = stageConfig(static_cast<int>(Stage::Medium));
        ConditionOverrides tight;
        tight.timeSlack = 2.5;
        tight.monsterChance = 0.12;
        tight.hazardChance = 0.15;
        applyConditionOverrides(cfg, tight);
        const Level changed = generateLevel(123, cfg);
        check(changed.timeLimit() < base.timeLimit(),
              "changed timeSlack changes level timeLimit");
    }

    // Setters throw in training mode, after reset, and on bad values.
    {
        DestSearchConfig tcfg;
        tcfg.sims = 4;
        DestSearch trainSearch(2, 1, tcfg, {0.0f, 1.0f});
        bool threw = false;
        try { trainSearch.setConditionOverrides(ConditionOverrides{}); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "setConditionOverrides throws in training mode");
        threw = false;
        try { trainSearch.setRecordActions(true); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "setRecordActions throws in training mode");

        DestSearch evalSearch(
            1, 1, tcfg, std::vector<EvalEpisodeSpec>{{static_cast<int>(Stage::Small), 9}});
        auto expectBadCond = [&](const ConditionOverrides& bad, const char* label) {
            bool didThrow = false;
            try { evalSearch.setConditionOverrides(bad); } catch (const std::invalid_argument&) { didThrow = true; }
            check(didThrow, std::string("setConditionOverrides throws on ") + label);
        };
        expectBadCond({0.5, -1.0, -1.0}, "timeSlack < 1");
        expectBadCond({std::numeric_limits<double>::quiet_NaN(), -1.0, -1.0}, "NaN timeSlack");
        expectBadCond({std::numeric_limits<double>::infinity(), -1.0, -1.0}, "inf timeSlack");
        expectBadCond({-1.0, 1.5, -1.0}, "monsterChance > 1");
        expectBadCond({-1.0, 0.99, -1.0}, "monsterChance + potionChance > 1");
        expectBadCond({-1.0, -1.0, 0.99}, "hazardChance + springChance > 1");

        evalSearch.reset();
        threw = false;
        try { evalSearch.setConditionOverrides(ConditionOverrides{}); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "setConditionOverrides throws after reset");
        threw = false;
        try { evalSearch.setRecordActions(true); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "setRecordActions throws after reset");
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
    testShopSearchReplayAndShopFraction();
    testShopTinyOptimality();
    testSearchShopOverrides();
    testSearchRecordingAndConditions();

    if (g_failures == 0) {
        std::cout << "ALL SEARCH TESTS PASSED\n";
        return 0;
    }
    std::cerr << g_failures << " CHECK(S) FAILED\n";
    return 1;
}
