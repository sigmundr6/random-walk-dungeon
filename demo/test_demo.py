"""Tests for the Random Walk Dungeon web demo backend and JS/C++ rule parity."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import engine  # noqa: E402
from dest_search import SearchConfig, run_search_eval  # noqa: E402
from evaluate_dest import build_dest_model_from_checkpoint  # noqa: E402
from ppo import load_checkpoint  # noqa: E402
from runner import AgentRunner, default_checkpoint_path, default_device  # noqa: E402


def _wait_job(runner: AgentRunner, job_id: str, timeout_s: float = 30.0) -> dict[str, Any]:
    actions: list[int] = []
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = runner.poll(job_id, len(actions))
        actions.extend(res["actions"])
        if res["done"]:
            return {
                "actions": actions,
                "decisionEnds": res["decisionEnds"],
                "score": res["score"],
                "error": res["error"],
                "queued": res["queued"],
            }
        time.sleep(0.02)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s")


def test_clean_settings() -> None:
    s = engine.clean_settings(
        {"size": "medium", "danger": "normal", "time": "normal", "shops": True, "seed": "42"}
    )
    assert s == {"size": "medium", "danger": "normal", "time": "normal", "shops": True, "seed": "42"}

    # Seed clamping.
    assert engine.clean_settings({**s, "seed": "-10"})["seed"] == "0"
    assert engine.clean_settings({**s, "seed": "9999999999"})["seed"] == "99999999"
    assert engine.clean_settings({**s, "seed": "  00123  "})["seed"] == "123"
    assert engine.clean_settings({**s, "seed": 77})["seed"] == "77"

    # Bad values raise ValueError.
    for bad in (
        None,
        "bad",
        {**s, "size": "giant"},
        {**s, "danger": "extreme"},
        {**s, "time": "forever"},
        {**s, "shops": "yes"},
        {**s, "seed": ""},
        {**s, "seed": "abc"},
        {**s, "seed": True},
    ):
        try:
            engine.clean_settings(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {bad!r}")
    print("  [ok] settings cleaning")


def test_level_json_shape() -> None:
    for size in ("tiny", "small", "medium"):
        for shops in (False, True):
            for danger, time_lim in (("normal", "normal"), ("low", "long"), ("high", "short")):
                s = {
                    "size": size,
                    "danger": danger,
                    "time": time_lim,
                    "shops": shops,
                    "seed": "123",
                }
                lvl = engine.level_json(s)
                w, h = lvl["width"], lvl["height"]
                n = w * h
                for key in (
                    "width",
                    "height",
                    "start",
                    "exit",
                    "maxHealth",
                    "timeLimit",
                    "totalGold",
                    "tiles",
                    "env",
                    "enc",
                    "gold",
                    "cost",
                    "shops",
                ):
                    assert key in lvl, f"missing key {key}"
                assert len(lvl["start"]) == 2 and len(lvl["exit"]) == 2
                assert len(lvl["tiles"]) == n
                assert len(lvl["env"]) == n
                assert len(lvl["enc"]) == n
                assert len(lvl["gold"]) == n
                assert len(lvl["cost"]) == 4 * n
                assert sum(lvl["gold"]) == lvl["totalGold"]
                assert all(t in (0, 1, 2) for t in lvl["tiles"])
                assert all(c == -1 or c >= 1 for c in lvl["cost"])
                for shop in lvl["shops"]:
                    assert "x" in shop and "y" in shop and len(shop["offers"]) == 2
                    for offer in shop["offers"]:
                        for ok in ("amount", "price", "priceStep", "stock"):
                            assert ok in offer

    # Changed conditions actually change time limit on same seed.
    base = engine.level_json(
        {"size": "medium", "danger": "normal", "time": "normal", "shops": True, "seed": "42"}
    )
    short = engine.level_json(
        {"size": "medium", "danger": "normal", "time": "short", "shops": True, "seed": "42"}
    )
    long = engine.level_json(
        {"size": "medium", "danger": "normal", "time": "long", "shops": True, "seed": "42"}
    )
    assert short["timeLimit"] < base["timeLimit"] < long["timeLimit"]
    print("  [ok] level JSON shape and conditions")


def test_greedy_matches_cpp() -> None:
    for stage, size, shops in (
        ("tiny", "tiny", False),
        ("small", "small", False),
        ("medium", "medium", False),
        ("shop_small", "small", True),
        ("shop_medium", "medium", True),
    ):
        for seed in (0, 1, 7, 42):
            s = {"size": size, "danger": "normal", "time": "normal", "shops": shops, "seed": str(seed)}
            loaded = engine.load_level(s)
            expected = engine.dungeon_env.greedy_score(stage, seed)
            assert loaded["greedy"]["score"] == expected, (
                f"{stage} seed={seed}: {loaded['greedy']['score']} != {expected}"
            )
            fin = engine.finish_run(s, loaded["greedy"]["actions"])
            assert fin["valid"] is True and fin["score"] == expected
    print("  [ok] greedy actions replay to dungeon_greedy_score")


def test_invalid_and_overlong_actions() -> None:
    s = {"size": "tiny", "danger": "normal", "time": "normal", "shops": False, "seed": "1"}
    lvl = engine.level_json(s)
    w = lvl["width"]
    sx, sy = lvl["start"]
    base_cost = (sy * w + sx) * 4
    blocked = next((d for d in range(4) if lvl["cost"][base_cost + d] == -1), None)
    assert blocked is not None, "expected at least one blocked direction from start"
    res = engine.finish_run(s, [blocked])
    assert res["valid"] is False

    # Also buying when not on a shop is invalid.
    assert engine.finish_run(s, [4])["valid"] is False
    assert engine.finish_run(s, [5])["valid"] is False

    # Out-of-range or overlong lists raise ValueError.
    for bad in ([6], [-1], ["0"], [True], [0] * (engine.MAX_RUN_ACTIONS + 1), "not-a-list"):
        try:
            engine.finish_run(s, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for actions={type(bad).__name__}")
    print("  [ok] invalid and overlong actions rejected")


def test_agent_jobs_and_stop() -> None:
    ckpt_path = default_checkpoint_path()
    assert ckpt_path.is_file(), f"Checkpoint not found: {ckpt_path}"
    device = default_device()

    runner = AgentRunner(checkpoint_path=ckpt_path, device=device)
    try:
        # Load reference model directly on same device to verify parity with run_search_eval.
        ckpt = load_checkpoint(str(ckpt_path), device="cpu")
        ref_model = build_dest_model_from_checkpoint(ckpt, device=torch.device(device))
        ref_model.eval()

        cases = [
            {"size": "small", "danger": "normal", "time": "normal", "shops": False, "seed": "3"},
            {"size": "medium", "danger": "normal", "time": "normal", "shops": True, "seed": "7"},
        ]

        for s in cases:
            stage = engine.stage_name_for(s)
            seed = engine.seed_int_for(s)
            for lookahead in (False, True):
                start = runner.start(s, lookahead)
                done = _wait_job(runner, start["job"])
                assert done["error"] is None, f"agent error: {done['error']}"
                assert done["score"] is not None
                acts = done["actions"]
                ends = done["decisionEnds"]
                assert ends and ends[-1] == len(acts)
                assert all(ends[i] <= ends[i + 1] for i in range(len(ends) - 1))

                fin = engine.finish_run(s, acts)
                assert fin["valid"] is True, f"agent produced invalid actions on {stage} seed={seed}"
                assert fin["score"] == done["score"], (
                    f"replay score {fin['score']} != reported {done['score']}"
                )

                cfg = SearchConfig(
                    sims=4 if lookahead else 0,
                    top_m=4,
                    leaf="playout",
                    backup="max",
                    gumbel_scale=0.0,
                )
                ref = run_search_eval(
                    model=ref_model,
                    stages=[stage],
                    seeds=[seed],
                    config=cfg,
                    games_parallel=1,
                    num_threads=min(8, os.cpu_count() or 1),
                    device=device,
                    use_bf16=(torch.device(device).type == "cuda"),
                )
                ref_score = int(ref["scores"][0])
                assert done["score"] == ref_score, (
                    f"{stage} seed={seed} lookahead={lookahead}: runner={done['score']} != ref={ref_score}"
                )

                # Cache hit should return finished job immediately.
                cached = runner.start(s, lookahead)
                polled = runner.poll(cached["job"], 0)
                assert polled["done"] is True and polled["score"] == done["score"]

        # Test stop on queued/running job and shared-job refcount.
        s_stop = {"size": "medium", "danger": "high", "time": "long", "shops": True, "seed": "19"}
        j1 = runner.start(s_stop, True)["job"]
        j2 = runner.start(s_stop, True)["job"]
        assert j1 == j2, "identical active job should be shared"
        runner.stop(j1)
        # Still referenced by j2, so should not crash and can be stopped by j2.
        runner.stop(j2)
        res = _wait_job(runner, j2)
        assert res["error"] is None
    finally:
        runner.shutdown()
    print("  [ok] agent runner matches run_search_eval, replays cleanly, caches, and stops")


def _random_legal_actions(lvl: dict[str, Any], rng: random.Random, max_steps: int = 80) -> list[int]:
    """Generate a plausible sequence mixing legal moves, occasional shop buys, and end states."""
    w = lvl["width"]
    h = lvl["height"]
    x, y = lvl["start"]
    cost = lvl["cost"]
    shop_tiles = {(sh["x"], sh["y"]): sh for sh in lvl["shops"]}
    dx = (0, 0, -1, 1)
    dy = (-1, 1, 0, 0)
    actions: list[int] = []
    for _ in range(max_steps):
        if (x, y) in shop_tiles and rng.random() < 0.35:
            actions.append(4 if rng.random() < 0.5 else 5)
        idx = (y * w + x) * 4
        legal = [d for d in range(4) if cost[idx + d] >= 1]
        if not legal:
            break
        d = rng.choice(legal)
        actions.append(d)
        nx, ny = x + dx[d], y + dy[d]
        if 0 <= nx < w and 0 <= ny < h:
            x, y = nx, ny
    return actions


def test_js_rule_parity() -> None:
    test_script = DEMO_DIR / "board" / "test_rules.mjs"
    if not test_script.is_file():
        raise FileNotFoundError(
            f"Missing JS rule parity test script: {test_script} (expected from Part B)."
        )

    rng = random.Random(2026)
    cases: list[dict[str, Any]] = []
    combos = [
        ("tiny", False, "normal", "normal"),
        ("tiny", True, "low", "short"),
        ("small", False, "normal", "normal"),
        ("small", False, "high", "short"),
        ("small", True, "normal", "long"),
        ("small", True, "high", "short"),
        ("medium", False, "low", "long"),
        ("medium", True, "normal", "normal"),
        ("medium", True, "high", "short"),
        ("medium", False, "high", "normal"),
    ]
    for idx, (size, shops, danger, time_lim) in enumerate(combos):
        for offset in range(4):
            seed = str(10 + idx * 17 + offset * 3)
            s = {"size": size, "danger": danger, "time": time_lim, "shops": shops, "seed": seed}
            lvl = engine.level_json(s)

            # Half greedy, half random-legal (plus shop buy attempts).
            if offset % 2 == 0:
                acts = engine.greedy_actions(s)
            else:
                acts = _random_legal_actions(lvl, rng, max_steps=100)
            applied, trace = engine.replay(s, acts)
            cases.append(
                {
                    "level": lvl,
                    "actions": acts[:applied],
                    "trace": trace[: applied + 1].tolist(),
                }
            )

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", encoding="utf-8", delete=False
    ) as tmp:
        json.dump(cases, tmp)
        tmp_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            ["node", str(test_script), str(tmp_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"node test_rules.mjs failed (rc={proc.returncode}):\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"  [ok] JS/C++ rule parity across {len(cases)} cases")


def main() -> int:
    t0 = time.perf_counter()
    print("Running demo tests...")
    test_clean_settings()
    test_level_json_shape()
    test_greedy_matches_cpp()
    test_invalid_and_overlong_actions()
    test_agent_jobs_and_stop()
    test_js_rule_parity()
    print(f"ALL DEMO TESTS PASSED in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
