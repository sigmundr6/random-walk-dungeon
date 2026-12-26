"""Background worker running DestSearch jobs for the web demo."""

from __future__ import annotations

import os
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

import hosting

if hosting.HOSTED:
    # Avoid a multi-threaded PyTorch pool in the parent before ZeroGPU forks.
    torch.set_num_threads(1)

import engine
from dest_search import DestSearch, SearchConfig
from evaluate_dest import build_dest_model_from_checkpoint
from ppo import load_checkpoint

MAX_QUEUED_JOBS = 8
MAX_EXTERNAL_JOBS = 16
CACHE_MAX_SIZE = 64
STALE_POLL_SECONDS = 60.0
FINISHED_TTL_SECONDS = 600.0
EXTERNAL_CLAIM_TIMEOUT_SECONDS = 120.0

BUSY_ERROR_MSG = "The free graphics card is busy. Please try again in a moment."
INCOMPLETE_ERROR_MSG = "The look-ahead run stopped early. Please try again."
FULL_HUGE_NOTE = (
    "Look-ahead is off for full and huge dungeons online, so this is the quick agent."
)


def default_num_threads() -> int:
    cpu_count = os.cpu_count() or 1
    return min(2, cpu_count) if hosting.HOSTED else min(8, cpu_count)


def play_game(
    model: torch.nn.Module,
    dev: torch.device,
    settings: dict[str, Any],
    lookahead: bool,
    num_threads: int,
) -> Generator[tuple[list[int], list[int], int | None], None, None]:
    """Run one DestSearch game, yielding (actions, decision_ends, score_or_None) per advance."""
    stage = engine.stage_name_for(settings)
    seed = engine.seed_int_for(settings)
    cfg = SearchConfig(
        sims=4 if lookahead else 0,
        top_m=4,
        leaf="playout",
        backup="max",
        gumbel_scale=0.0,
    )
    bf16 = dev.type == "cuda"
    map_dtype = torch.bfloat16 if bf16 else torch.float32

    with DestSearch.eval(
        [stage], [seed], config=cfg, num_threads=num_threads
    ) as search:
        engine.search_set_conditions(search, settings)
        engine.search_set_record_actions(search, True)
        search.reset()

        prev_count = 0
        prev_logits: np.ndarray | None = None
        prev_values: np.ndarray | None = None

        while True:
            eval_c, done_c, _ = search.advance(
                prev_count, prev_logits, prev_values
            )
            actions = engine.search_actions(search, 0)
            dec_ends = engine.search_decision_ends(search, 0)

            if done_c > 0:
                final_score = int(search.done_score[0])
                yield actions, dec_ends, final_score
                return

            yield actions, dec_ends, None

            if eval_c > 0:
                with torch.no_grad():
                    near_t = torch.from_numpy(search.eval_near[:eval_c]).to(
                        device=dev, dtype=map_dtype
                    )
                    far_t = torch.from_numpy(search.eval_far[:eval_c]).to(
                        device=dev, dtype=map_dtype
                    )
                    num_t = torch.from_numpy(search.eval_numbers[:eval_c]).to(
                        device=dev, dtype=torch.float32
                    )
                    mask_t = torch.from_numpy(search.eval_mask[:eval_c]).to(
                        device=dev, dtype=torch.bool
                    )
                    cand_t = torch.from_numpy(search.eval_cand[:eval_c]).to(
                        device=dev, dtype=torch.float32
                    )
                    pair_t = torch.from_numpy(search.eval_pair[:eval_c]).to(
                        device=dev, dtype=torch.float32
                    )
                    cell_t = torch.from_numpy(search.eval_cell[:eval_c]).to(
                        device=dev, dtype=torch.int32
                    )

                    with torch.amp.autocast(
                        device_type=dev.type,
                        dtype=torch.bfloat16,
                        enabled=bf16,
                    ):
                        logits_t, val_t = model(
                            near_t, far_t, num_t, mask_t, cand_t, pair_t, cell_t
                        )

                    prev_logits = logits_t.float().cpu().numpy()
                    prev_values = val_t.float().cpu().numpy()
                prev_count = eval_c
            else:
                prev_count = 0
                prev_logits = None
                prev_values = None


def default_checkpoint_path() -> Path:
    env_path = os.environ.get("DUNGEON_DEMO_CHECKPOINT")
    if env_path:
        return Path(env_path)
    return engine.REPO_ROOT / "runs" / "shops" / "last.pt"


def default_device() -> str:
    """The CPU by default: for one game at a time it keeps up with the GPU."""
    return os.environ.get("DUNGEON_DEMO_DEVICE") or "cpu"


@dataclass
class _Job:
    job_id: str
    key: tuple[tuple[str, str, str, bool, str], bool]
    settings: dict[str, Any]
    lookahead: bool
    actions: list[int] = field(default_factory=list)
    decision_ends: list[int] = field(default_factory=list)
    done: bool = False
    queued: bool = True
    cancelled: bool = False
    external: bool = False
    claimed: bool = False
    score: int | None = None
    error: str | None = None
    ref_count: int = 1
    created_at: float = field(default_factory=time.monotonic)
    last_poll: float = field(default_factory=time.monotonic)
    finished_at: float | None = None


class AgentRunner:
    """Runs queued agent games one at a time on a single GPU/CPU worker thread."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self._checkpoint_path = (
            Path(checkpoint_path) if checkpoint_path is not None else default_checkpoint_path()
        )
        self._device_str = device if device is not None else default_device()
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._jobs: dict[str, _Job] = {}
        self._active_by_key: dict[tuple[tuple[str, str, str, bool, str], bool], str] = {}
        self._queue: deque[str] = deque()
        self._cache: OrderedDict[
            tuple[tuple[str, str, str, bool, str], bool],
            tuple[list[int], list[int], int],
        ] = OrderedDict()
        self._worker: threading.Thread | None = None
        self._shutdown = False

        # Model state is ONLY touched by the worker thread.
        self._model: torch.nn.Module | None = None
        self._device: torch.device | None = None
        self._num_threads = default_num_threads()

    def _ensure_worker_locked(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._shutdown = False
            self._worker = threading.Thread(
                target=self._worker_loop, name="dungeon-agent-worker", daemon=True
            )
            self._worker.start()

    def _prune_locked(self, now: float) -> None:
        expired_ids = [
            jid
            for jid, job in self._jobs.items()
            if job.done and job.finished_at is not None and (now - job.finished_at) > FINISHED_TTL_SECONDS
        ]
        for jid in expired_ids:
            self._jobs.pop(jid, None)

        for job in self._jobs.values():
            if job.done or job.cancelled:
                continue
            if (
                job.external
                and not job.claimed
                and (now - job.created_at) > EXTERNAL_CLAIM_TIMEOUT_SECONDS
            ):
                job.error = BUSY_ERROR_MSG
                job.queued = False
                job.done = True
                job.finished_at = now
                if self._active_by_key.get(job.key) == job.job_id:
                    self._active_by_key.pop(job.key, None)
            elif (now - job.last_poll) > STALE_POLL_SECONDS:
                job.cancelled = True
                if job.external and not job.claimed:
                    job.queued = False
                    job.done = True
                    job.finished_at = now
                if self._active_by_key.get(job.key) == job.job_id:
                    self._active_by_key.pop(job.key, None)

    def _queued_count_locked(self) -> int:
        return sum(
            1
            for jid in self._queue
            if (job := self._jobs.get(jid)) is not None and not job.done and not job.cancelled
        )

    def _active_external_count_locked(self) -> int:
        return sum(
            1
            for job in self._jobs.values()
            if job.external and not job.done and not job.cancelled
        )

    def start(self, settings: Any, lookahead: Any) -> dict[str, Any]:
        cleaned = engine.clean_settings(settings)
        if not isinstance(lookahead, bool):
            raise ValueError("lookahead must be true or false.")

        note: str | None = None
        effective_lookahead = lookahead
        if hosting.HOSTED and lookahead and cleaned["size"] not in hosting.LOOKAHEAD_SIZES:
            effective_lookahead = False
            note = FULL_HUGE_NOTE

        external = hosting.HOSTED and effective_lookahead
        key = (engine.settings_key(cleaned), effective_lookahead)
        now = time.monotonic()

        with self._lock:
            self._prune_locked(now)

            # Serve completed cached runs immediately.
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                c_actions, c_dec_ends, c_score = cached
                jid = uuid.uuid4().hex
                job = _Job(
                    job_id=jid,
                    key=key,
                    settings=cleaned,
                    lookahead=effective_lookahead,
                    actions=list(c_actions),
                    decision_ends=list(c_dec_ends),
                    done=True,
                    queued=False,
                    score=c_score,
                    created_at=now,
                    last_poll=now,
                    finished_at=now,
                )
                self._jobs[jid] = job
                res: dict[str, Any] = {"job": jid}
                if note is not None:
                    res["note"] = note
                return res

            # Share an already-running or queued job with the same key.
            existing_id = self._active_by_key.get(key)
            if existing_id is not None:
                existing = self._jobs.get(existing_id)
                if existing is not None and not existing.done and not existing.cancelled:
                    existing.ref_count += 1
                    existing.last_poll = now
                    res = {"job": existing_id}
                    if existing.external and not existing.claimed:
                        res["event"] = True
                    if note is not None:
                        res["note"] = note
                    return res
                self._active_by_key.pop(key, None)

            if external:
                if self._active_external_count_locked() >= MAX_EXTERNAL_JOBS:
                    raise ValueError("Too many runs are waiting. Please try again in a moment.")
                jid = uuid.uuid4().hex
                job = _Job(
                    job_id=jid,
                    key=key,
                    settings=cleaned,
                    lookahead=True,
                    external=True,
                    claimed=False,
                    queued=True,
                    created_at=now,
                    last_poll=now,
                )
                self._jobs[jid] = job
                self._active_by_key[key] = jid
                return {"job": jid, "event": True}

            if self._queued_count_locked() >= MAX_QUEUED_JOBS:
                raise ValueError("Too many runs are waiting. Please try again in a moment.")

            jid = uuid.uuid4().hex
            job = _Job(
                job_id=jid,
                key=key,
                settings=cleaned,
                lookahead=effective_lookahead,
                created_at=now,
                last_poll=now,
            )
            self._jobs[jid] = job
            self._active_by_key[key] = jid
            self._queue.append(jid)
            self._ensure_worker_locked()
            self._cv.notify()
            res = {"job": jid}
            if note is not None:
                res["note"] = note
            return res

    def claim(self, job_id: Any) -> dict[str, Any] | None:
        if not isinstance(job_id, str) or not job_id:
            return None
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            job = self._jobs.get(job_id)
            if (
                job is None
                or not job.external
                or job.done
                or job.cancelled
                or job.claimed
            ):
                return None
            job.claimed = True
            job.queued = False
            job.last_poll = now
            return dict(job.settings)

    def update(self, job_id: Any, actions: list[int], ends: list[int]) -> bool:
        if not isinstance(job_id, str) or not job_id:
            return False
        now = time.monotonic()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or self._shutdown or job.done or job.cancelled:
                return False
            if (now - job.last_poll) > STALE_POLL_SECONDS:
                job.cancelled = True
                if self._active_by_key.get(job.key) == job.job_id:
                    self._active_by_key.pop(job.key, None)
                return False
            job.actions = list(actions)
            job.decision_ends = list(ends)
            return True

    def finish(
        self,
        job_id: Any,
        score: int | None = None,
        error: str | None = None,
    ) -> None:
        if not isinstance(job_id, str) or not job_id:
            return
        now = time.monotonic()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.done:
                return
            if self._active_by_key.get(job.key) == job.job_id:
                self._active_by_key.pop(job.key, None)
            if score is not None:
                job.score = score
            if error is not None:
                job.error = error
            elif score is None and not job.cancelled and not self._shutdown:
                # Nobody asked for the run to stop, so a partial run is not a result.
                job.error = INCOMPLETE_ERROR_MSG
            job.queued = False
            job.done = True
            job.finished_at = now
            if not job.cancelled and job.error is None and job.score is not None:
                self._cache[job.key] = (
                    list(job.actions),
                    list(job.decision_ends),
                    job.score,
                )
                self._cache.move_to_end(job.key)
                while len(self._cache) > CACHE_MAX_SIZE:
                    self._cache.popitem(last=False)

    def poll(self, job_id: Any, start_index: Any = 0) -> dict[str, Any]:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("Missing job identifier.")
        if isinstance(start_index, bool) or not isinstance(start_index, int) or start_index < 0:
            raise ValueError("Invalid action index.")
        now = time.monotonic()

        with self._lock:
            self._prune_locked(now)
            job = self._jobs.get(job_id)
            if job is None:
                raise ValueError("Run not found or expired.")
            job.last_poll = now
            return {
                "actions": job.actions[start_index:],
                "decisionEnds": list(job.decision_ends),
                "done": job.done,
                "score": job.score,
                "error": job.error,
                "queued": job.queued,
            }

    def stop(self, job_id: Any) -> dict[str, Any]:
        if not isinstance(job_id, str) or not job_id:
            return {}
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            job = self._jobs.get(job_id)
            if job is None or job.done:
                return {}
            job.ref_count = max(0, job.ref_count - 1)
            if job.ref_count == 0:
                job.cancelled = True
                if job.external and not job.claimed:
                    job.queued = False
                    job.done = True
                    job.finished_at = now
                if self._active_by_key.get(job.key) == job.job_id:
                    self._active_by_key.pop(job.key, None)
            return {}

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._shutdown = True
            for job in self._jobs.values():
                if not job.done:
                    job.cancelled = True
            self._cv.notify_all()
            worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)

    def _load_model_on_worker(self) -> tuple[torch.nn.Module, torch.device]:
        if self._model is not None and self._device is not None:
            return self._model, self._device
        if not self._checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Agent checkpoint not found: {self._checkpoint_path}"
            )
        dev = torch.device(self._device_str)
        if dev.type == "cpu":
            # The batches are tiny; more threads did not make a game faster.
            torch.set_num_threads(1 if hosting.HOSTED else 2)
        ckpt = load_checkpoint(str(self._checkpoint_path), device="cpu")
        model = build_dest_model_from_checkpoint(ckpt, device=dev)
        model.eval()
        self._model = model
        self._device = dev
        return model, dev

    def _worker_loop(self) -> None:
        while True:
            with self._lock:
                while not self._shutdown:
                    self._prune_locked(time.monotonic())
                    if not self._queue:
                        self._cv.wait(timeout=1.0)
                        continue
                    jid = self._queue.popleft()
                    job = self._jobs.get(jid)
                    if job is None or job.done:
                        continue
                    if job.cancelled:
                        job.queued = False
                        job.done = True
                        job.finished_at = time.monotonic()
                        continue
                    job.queued = False
                    job.claimed = True
                    break
                else:
                    return
            self._run_job(job)

    def _should_stop(self, job: _Job) -> bool:
        now = time.monotonic()
        with self._lock:
            if self._shutdown or job.cancelled:
                return True
            if (now - job.last_poll) > STALE_POLL_SECONDS:
                job.cancelled = True
                if self._active_by_key.get(job.key) == job.job_id:
                    self._active_by_key.pop(job.key, None)
                return True
            return False

    def _run_job(self, job: _Job) -> None:
        final_score: int | None = None
        error_msg: str | None = None
        gen = None

        try:
            if self._should_stop(job):
                return
            model, dev = self._load_model_on_worker()
            gen = play_game(model, dev, job.settings, job.lookahead, self._num_threads)
            for actions, dec_ends, score in gen:
                keep_going = self.update(job.job_id, actions, dec_ends)
                if score is not None:
                    final_score = score
                    break
                if not keep_going:
                    break
        except Exception as exc:
            error_msg = str(exc) or "Agent run failed."
        finally:
            if gen is not None:
                gen.close()
            self.finish(job.job_id, final_score, error_msg)


_runner_lock = threading.Lock()
_default_runner: AgentRunner | None = None


def get_runner() -> AgentRunner:
    global _default_runner
    with _runner_lock:
        if _default_runner is None:
            _default_runner = AgentRunner()
        return _default_runner
