"""Tests for hosted (ZeroGPU) mode of the Random Walk Dungeon web demo."""

from __future__ import annotations

import io
import os
import sys
import threading
import time
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any

# Enable hosted mode BEFORE importing any demo module.
os.environ["DUNGEON_DEMO_HOSTED"] = "1"
os.environ.pop("SPACES_ZERO_GPU", None)

DEMO_DIR = Path(__file__).resolve().parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import gradio as gr  # noqa: E402
import torch  # noqa: E402

import app as demo_app  # noqa: E402
import gpu_play  # noqa: E402
import hosting  # noqa: E402
import runner as runner_mod  # noqa: E402


class _FakeEvent:
    def __init__(self, data: Any) -> None:
        self._data = data


class ZeroGPUQuotaExceeded(Exception):
    pass


class ZeroGPUQueueTimeout(Exception):
    pass


def _wait_worker_job(
    r: runner_mod.AgentRunner, job_id: str, timeout_s: float = 30.0
) -> dict[str, Any]:
    actions: list[int] = []
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = r.poll(job_id, len(actions))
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


def _drain_event(evt_data: Any) -> None:
    gen = gpu_play.run_event(_FakeEvent(evt_data))
    for _ in gen:
        pass


def test_hosting_flags_and_threads() -> None:
    assert hosting.HOSTED is True
    assert hosting.gpu_seconds("tiny") == 15
    assert hosting.gpu_seconds("small") == 15
    assert hosting.gpu_seconds("medium") == 30
    assert hosting.gpu_seconds("large") == 90
    assert torch.get_num_threads() == 1
    assert runner_mod.default_num_threads() <= 2
    assert isinstance(demo_app.build_app(), gr.Blocks)
    print("  [ok] hosted flags, durations, thread count, and Blocks build")


def test_full_and_huge_fallback_note() -> None:
    r = runner_mod.AgentRunner(device="cpu")
    try:
        for size in ("full", "huge"):
            s = {"size": size, "danger": "normal", "time": "normal", "shops": True, "seed": "5"}
            res = r.start(s, True)
            assert res.get("event") is not True, f"unexpected event flag for {size}"
            assert res.get("note") == runner_mod.FULL_HUGE_NOTE
            done = _wait_worker_job(r, res["job"], timeout_s=45.0)
            assert done["error"] is None
            assert done["score"] is not None
    finally:
        r.shutdown()
    print("  [ok] full and huge look-ahead fall back to quick agent with note")


def test_event_flag_and_atomic_claim() -> None:
    r = runner_mod.get_runner()
    s = {"size": "small", "danger": "normal", "time": "normal", "shops": False, "seed": "101"}

    # Quick job has no event flag and cannot be claimed.
    q = r.start(s, False)
    assert not q.get("event")
    assert r.claim(q["job"]) is None

    # First external look-ahead start returns event=True.
    s_ext = {"size": "small", "danger": "normal", "time": "normal", "shops": False, "seed": "102"}
    r1 = r.start(s_ext, True)
    assert r1.get("event") is True
    jid = r1["job"]

    # Sharing an UNCLAIMED external job returns event=True again.
    r2 = r.start(s_ext, True)
    assert r2["job"] == jid
    assert r2.get("event") is True

    # Concurrent claim race: exactly one caller wins.
    winners: list[dict[str, Any]] = []
    lock = threading.Lock()
    barrier = threading.Barrier(6)

    def try_claim() -> None:
        barrier.wait()
        got = r.claim(jid)
        if got is not None:
            with lock:
                winners.append(got)

    threads = [threading.Thread(target=try_claim) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(winners) == 1
    assert winners[0]["seed"] == "102"
    assert r.claim(jid) is None

    # Sharing an ALREADY-CLAIMED external job returns NO event flag.
    r3 = r.start(s_ext, True)
    assert r3["job"] == jid
    assert not r3.get("event")

    # Unknown / invalid claim IDs return None.
    assert r.claim("nonexistent") is None
    assert r.claim(None) is None
    assert r.claim("") is None

    r.finish(jid, None, None)
    assert r.claim(jid) is None
    print("  [ok] event flag and atomic claim")


def test_run_event_matches_cpu_worker_lookahead() -> None:
    cpu_runner = runner_mod.AgentRunner(device="cpu")
    hosted_runner = runner_mod.get_runner()
    try:
        cases = [
            {"size": "small", "danger": "normal", "time": "normal", "shops": False, "seed": "3"},
            {"size": "medium", "danger": "normal", "time": "normal", "shops": True, "seed": "7"},
        ]
        for s in cases:
            # Verify no_grad does not leak between play_game yields.
            assert torch.is_grad_enabled()
            g_check = runner_mod.play_game(
                gpu_play._MODEL,
                gpu_play._DEVICE,
                s,
                lookahead=True,
                num_threads=runner_mod.default_num_threads(),
            )
            try:
                next(g_check)
                assert torch.is_grad_enabled(), "no_grad leaked out of play_game"
            finally:
                g_check.close()

            hosting.HOSTED = False
            try:
                cpu_start = cpu_runner.start(s, True)
                assert not cpu_start.get("event")
            finally:
                hosting.HOSTED = True
            cpu_done = _wait_worker_job(cpu_runner, cpu_start["job"])
            assert cpu_done["error"] is None

            ev_start = hosted_runner.start(s, True)
            assert ev_start.get("event") is True
            _drain_event({"job": ev_start["job"]})
            ev_done = hosted_runner.poll(ev_start["job"], 0)
            assert ev_done["done"] is True
            assert ev_done["error"] is None
            assert ev_done["score"] == cpu_done["score"], (
                f"{s}: hosted score {ev_done['score']} != cpu {cpu_done['score']}"
            )
            assert ev_done["actions"] == cpu_done["actions"], (
                f"{s}: hosted actions differ from cpu look-ahead actions"
            )
            ends = ev_done["decisionEnds"]
            assert ends and ends[-1] == len(ev_done["actions"])
            assert all(ends[i] <= ends[i + 1] for i in range(len(ends) - 1))
            if gpu_play._DEVICE.type == "cpu":
                assert ends == cpu_done["decisionEnds"]
    finally:
        cpu_runner.shutdown()
    print(f"  [ok] run_event matches CPU look-ahead on small and medium (device={gpu_play._DEVICE})")


def test_error_messages_and_not_cached() -> None:
    r = runner_mod.get_runner()
    orig_gpu_game = gpu_play.gpu_game

    try:
        # 1. Quota exceeded error.
        def quota_fail(_settings):
            raise ZeroGPUQuotaExceeded("daily quota exhausted")
            yield  # pragma: no cover

        gpu_play.gpu_game = quota_fail
        s_q = {"size": "small", "danger": "normal", "time": "normal", "shops": False, "seed": "201"}
        j_q = r.start(s_q, True)["job"]
        _drain_event({"job": j_q})
        res_q = r.poll(j_q, 0)
        assert res_q["done"] is True
        assert res_q["error"] == gpu_play.QUOTA_ERROR_MSG

        # 2. Queue timeout error.
        def timeout_fail(_settings):
            raise ZeroGPUQueueTimeout("queue timeout")
            yield  # pragma: no cover

        gpu_play.gpu_game = timeout_fail
        s_t = {"size": "small", "danger": "normal", "time": "normal", "shops": False, "seed": "202"}
        j_t = r.start(s_t, True)["job"]
        _drain_event({"job": j_t})
        res_t = r.poll(j_t, 0)
        assert res_t["done"] is True
        assert res_t["error"] == runner_mod.BUSY_ERROR_MSG

        # 3. Unexpected error maps to generic message and logs to stderr.
        def boom(_settings):
            raise RuntimeError("kaboom")
            yield  # pragma: no cover

        gpu_play.gpu_game = boom
        s_g = {"size": "small", "danger": "normal", "time": "normal", "shops": False, "seed": "203"}
        j_g = r.start(s_g, True)["job"]
        stderr_buf = io.StringIO()
        with redirect_stderr(stderr_buf):
            _drain_event({"job": j_g})
        res_g = r.poll(j_g, 0)
        assert res_g["done"] is True
        assert res_g["error"] == runner_mod.INCOMPLETE_ERROR_MSG
        assert "kaboom" in stderr_buf.getvalue()

        # 4. Errored run is NOT cached: retry starts a fresh job and succeeds.
        gpu_play.gpu_game = orig_gpu_game
        retry = r.start(s_q, True)
        assert retry["job"] != j_q
        assert retry.get("event") is True
        _drain_event({"job": retry["job"]})
        res_retry = r.poll(retry["job"], 0)
        assert res_retry["done"] is True
        assert res_retry["error"] is None
        assert res_retry["score"] is not None
    finally:
        gpu_play.gpu_game = orig_gpu_game
    print("  [ok] error mapping (quota, queue timeout, generic) and errored runs not cached")


def test_unclaimed_timeout() -> None:
    r = runner_mod.AgentRunner(device="cpu")
    orig_timeout = runner_mod.EXTERNAL_CLAIM_TIMEOUT_SECONDS
    try:
        runner_mod.EXTERNAL_CLAIM_TIMEOUT_SECONDS = 0.05
        s = {"size": "small", "danger": "normal", "time": "normal", "shops": False, "seed": "301"}
        res = r.start(s, True)
        assert res.get("event") is True
        jid = res["job"]
        time.sleep(0.08)
        polled = r.poll(jid, 0)
        assert polled["done"] is True
        assert polled["error"] == runner_mod.BUSY_ERROR_MSG
        assert r.claim(jid) is None
    finally:
        runner_mod.EXTERNAL_CLAIM_TIMEOUT_SECONDS = orig_timeout
        r.shutdown()
    print("  [ok] unclaimed external job timeout")


def test_early_close_and_viewer_stop() -> None:
    r = runner_mod.get_runner()
    orig_gpu_game = gpu_play.gpu_game
    closed_events: list[str] = []

    def make_fake_gpu(label: str):
        def fake_gpu(_settings):
            try:
                for step in range(1, 20):
                    yield [0], [step], None
            finally:
                closed_events.append(label)

        return fake_gpu

    try:
        # 1. Early close of run_event generator finishes job and closes GPU generator.
        gpu_play.gpu_game = make_fake_gpu("early_close")
        s1 = {"size": "small", "danger": "normal", "time": "normal", "shops": False, "seed": "401"}
        j1 = r.start(s1, True)["job"]
        ev_gen = gpu_play.run_event(_FakeEvent({"job": j1}))
        next(ev_gen)
        assert r.poll(j1, 0)["done"] is False
        ev_gen.close()
        assert "early_close" in closed_events
        p1 = r.poll(j1, 0)
        assert p1["done"] is True
        assert p1["error"] == runner_mod.INCOMPLETE_ERROR_MSG

        # 2. Viewer calling stop() stops the GPU generator and finishes the job.
        gpu_play.gpu_game = make_fake_gpu("viewer_stop")
        s2 = {"size": "small", "danger": "normal", "time": "normal", "shops": False, "seed": "402"}
        j2 = r.start(s2, True)["job"]
        ev_gen2 = gpu_play.run_event(_FakeEvent({"job": j2}))
        next(ev_gen2)
        r.stop(j2)
        # Next iteration sees update() == False, breaks, and closes GPU generator.
        try:
            next(ev_gen2)
        except StopIteration:
            pass
        assert "viewer_stop" in closed_events
        p2 = r.poll(j2, 0)
        assert p2["done"] is True
        assert p2["error"] is None
    finally:
        gpu_play.gpu_game = orig_gpu_game
    print("  [ok] early close and viewer stop close GPU generator and finish job")


def main() -> int:
    t0 = time.perf_counter()
    print("Running hosted mode tests...")
    try:
        test_hosting_flags_and_threads()
        test_full_and_huge_fallback_note()
        test_event_flag_and_atomic_claim()
        test_run_event_matches_cpu_worker_lookahead()
        test_error_messages_and_not_cached()
        test_unclaimed_timeout()
        test_early_close_and_viewer_stop()
    finally:
        runner_mod.get_runner().shutdown()
    print(f"ALL HOSTED TESTS PASSED in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
