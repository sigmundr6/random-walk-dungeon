"""Smoke tests and throughput benchmark for learn/dungeon_env.py."""

from __future__ import annotations

import time
import numpy as np

from dungeon_env import (
    BASE_STAGE_COUNT,
    FAR_CHANNELS,
    FAR_CHANNEL_NAMES,
    FAR_SIZE,
    NEAR_CHANNELS,
    NEAR_CHANNEL_NAMES,
    NEAR_SIZE,
    NUM_ACTIONS,
    NUM_FEATURES,
    NUMBER_NAMES,
    STAGE_COUNT,
    STAGE_NAMES,
    DungeonEnv,
    greedy_score,
    greedy_scores_batch,
    optimal_score,
    optimal_scores_batch,
)


def pick_random_legal(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    scores = rng.random(mask.shape) * mask
    scores[mask == 0] = -1.0
    return scores.argmax(axis=1).astype(np.int32)


def check_bounds(near: np.ndarray, far: np.ndarray, numbers: np.ndarray, label: str) -> None:
    for name, arr in (("near", near), ("far", far), ("numbers", numbers)):
        assert np.all(np.isfinite(arr)), f"{label}: {name} has non-finite values"
    for name, arr in (("near", near), ("far", far), ("numbers", numbers)):
        lo, hi = float(arr.min()), float(arr.max())
        assert lo >= -10.0 and hi <= 10.0, f"{label}: {name} out of [-10, 10]: [{lo}, {hi}]"


def test_metadata() -> None:
    assert len(NEAR_CHANNEL_NAMES) == NEAR_CHANNELS
    assert len(FAR_CHANNEL_NAMES) == FAR_CHANNELS
    assert len(NUMBER_NAMES) == NUM_FEATURES
    assert len(STAGE_NAMES) == STAGE_COUNT
    assert BASE_STAGE_COUNT == 5
    print(
        f"Metadata ok: near=({NEAR_CHANNELS},{NEAR_SIZE},{NEAR_SIZE}), "
        f"far=({FAR_CHANNELS},{FAR_SIZE},{FAR_SIZE}), numbers=({NUM_FEATURES},), "
        f"actions={NUM_ACTIONS}, stages={STAGE_NAMES}"
    )


def test_all_stages() -> None:
    rng = np.random.default_rng(123)
    for stage_idx, stage_name in enumerate(STAGE_NAMES):
        weights = [1.0 if i == stage_idx else 0.0 for i in range(STAGE_COUNT)]
        n = 16
        steps = 120
        running = np.zeros(n, dtype=np.float64)
        finished = 0
        with DungeonEnv.train(n, num_threads=0, seed=42 + stage_idx, stage_weights=weights) as env:
            near, far, numbers, mask = env.reset()
            check_bounds(near, far, numbers, f"{stage_name} reset")
            for _ in range(steps):
                actions = pick_random_legal(mask, rng)
                near, far, numbers, mask, reward, done = env.step(actions)
                check_bounds(near, far, numbers, f"{stage_name} step")
                running += reward
                done_idx = np.nonzero(done)[0]
                for i in done_idx:
                    assert env.info_seed[i] >= 1_000_000, f"{stage_name}: seed < 1M"
                    assert env.info_stage[i] == stage_idx
                    assert abs(running[i] - env.info_score[i]) < 1e-4, (
                        f"{stage_name}: sum reward {running[i]} != score {env.info_score[i]}"
                    )
                    running[i] = 0.0
                    finished += 1
        print(f"  stage {stage_name:6s}: {steps} steps x {n} envs, {finished} finished ok")


def test_eval_mode() -> None:
    rng = np.random.default_rng(7)
    stages = ["tiny", "small", "tiny", "small"]
    seeds = [1, 2, 3, 4]
    n = len(stages)
    with DungeonEnv.eval(stages, seeds, num_threads=2) as env:
        _, _, _, mask = env.reset()
        ever_done = np.zeros(n, dtype=bool)
        running = np.zeros(n, dtype=np.float64)
        for _ in range(500):
            actions = pick_random_legal(mask, rng)
            near, far, numbers, mask, reward, done = env.step(actions)
            check_bounds(near, far, numbers, "eval")
            running += reward
            newly_done = (done == 1) & (~ever_done)
            for i in np.nonzero(newly_done)[0]:
                assert abs(running[i] - env.info_score[i]) < 1e-4
                ever_done[i] = True
            if ever_done.all():
                break
        assert ever_done.all(), "eval mode did not finish all episodes"
        assert np.all(mask[:, 0] == 1) and np.all(mask[:, 1:] == 0)
        # Stepping finished eval env must return reward 0, done 1.
        _, _, _, mask, reward, done = env.step(np.zeros(n, dtype=np.int32))
        assert np.all(reward == 0.0) and np.all(done == 1)
    print("Eval mode ok")


def test_scorers() -> None:
    g0 = greedy_score("tiny", 0)
    o0 = optimal_score("tiny", 0)
    assert 1 <= g0 <= o0, f"tiny seed 0: greedy={g0}, optimal={o0}"
    gb = greedy_scores_batch(["tiny", "tiny", "full"], [0, 1, 0], num_threads=4)
    ob = optimal_scores_batch(["tiny", "tiny", "full"], [0, 1, 0], num_threads=4)
    assert gb[0] == g0 and ob[0] == o0
    assert ob[2] == -1, f"expected -1 for full optimal score, got {ob[2]}"
    assert gb[2] >= 1, f"expected greedy escape on full seed 0, got {gb[2]}"
    print(f"Scorers ok: tiny[0] greedy={g0}, opt={o0}; full[0] greedy={gb[2]}, opt={ob[2]}")


def bench(stage: str, n: int = 512, steps: int = 200, warmup: int = 20) -> float:
    rng = np.random.default_rng(99)
    idx = STAGE_NAMES.index(stage)
    weights = [1.0 if i == idx else 0.0 for i in range(STAGE_COUNT)]
    with DungeonEnv.train(n, num_threads=0, seed=1000, stage_weights=weights) as env:
        _, _, _, mask = env.reset()
        for _ in range(warmup):
            actions = pick_random_legal(mask, rng)
            _, _, _, mask, _, _ = env.step(actions)
        t0 = time.perf_counter()
        for _ in range(steps):
            actions = pick_random_legal(mask, rng)
            _, _, _, mask, _, _ = env.step(actions)
        dt = time.perf_counter() - t0
    sps = (n * steps) / dt
    print(f"Bench {stage:5s} N={n}: {sps:,.0f} env steps/sec ({dt:.3f} s for {n * steps:,} steps)")
    return sps


def main() -> None:
    test_metadata()
    test_all_stages()
    test_eval_mode()
    test_scorers()
    bench("tiny", n=512, steps=200)
    bench("full", n=512, steps=200)
    print("All Python checks passed")


if __name__ == "__main__":
    main()
