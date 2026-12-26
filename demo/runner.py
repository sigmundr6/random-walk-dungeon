"""Background worker running DestSearch jobs for the web demo."""

from __future__ import annotations

import os
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

import engine
from dest_search import DestSearch, SearchConfig
from evaluate_dest import build_dest_model_from_checkpoint
from ppo import load_checkpoint

MAX_QUEUED_JOBS = 8
CACHE_MAX_SIZE = 64
STALE_POLL_SECONDS = 60.0
FINISHED_TTL_SECONDS = 600.0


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
    score: int | None = None
    error: str | None = None
    ref_count: int = 1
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
        self._num_threads = min(8, os.cpu_count() or 1)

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
            if not job.done and not job.cancelled and (now - job.last_poll) > STALE_POLL_SECONDS:
                job.cancelled = True
                if self._active_by_key.get(job.key) == job.job_id:
                    self._active_by_key.pop(job.key, None)

    def _queued_count_locked(self) -> int:
        return sum(
            1
            for jid in self._queue
            if (job := self._jobs.get(jid)) is not None and not job.done and not job.cancelled
        )

    def start(self, settings: Any, lookahead: Any) -> dict[str, Any]:
        cleaned = engine.clean_settings(settings)
        if not isinstance(lookahead, bool):
            raise ValueError("lookahead must be true or false.")
        key = (engine.settings_key(cleaned), lookahead)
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
                    lookahead=lookahead,
                    actions=list(c_actions),
                    decision_ends=list(c_dec_ends),
                    done=True,
                    queued=False,
                    score=c_score,
                    last_poll=now,
                    finished_at=now,
                )
                self._jobs[jid] = job
                return {"job": jid}

            # Share an already-running or queued job with the same key.
            existing_id = self._active_by_key.get(key)
            if existing_id is not None:
                existing = self._jobs.get(existing_id)
                if existing is not None and not existing.done and not existing.cancelled:
                    existing.ref_count += 1
                    existing.last_poll = now
                    return {"job": existing_id}
                self._active_by_key.pop(key, None)

            if self._queued_count_locked() >= MAX_QUEUED_JOBS:
                raise ValueError("Too many runs are waiting. Please try again in a moment.")

            jid = uuid.uuid4().hex
            job = _Job(
                job_id=jid,
                key=key,
                settings=cleaned,
                lookahead=lookahead,
                last_poll=now,
            )
            self._jobs[jid] = job
            self._active_by_key[key] = jid
            self._queue.append(jid)
            self._ensure_worker_locked()
            self._cv.notify()
            return {"job": jid}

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
            torch.set_num_threads(2)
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
        stage = engine.stage_name_for(job.settings)
        seed = engine.seed_int_for(job.settings)
        cfg = SearchConfig(
            sims=4 if job.lookahead else 0,
            top_m=4,
            leaf="playout",
            backup="max",
            gumbel_scale=0.0,
        )

        final_score: int | None = None
        actions: list[int] = []
        dec_ends: list[int] = []
        error_msg: str | None = None
        cancelled = False

        try:
            model, dev = self._load_model_on_worker()
            bf16 = dev.type == "cuda"
            map_dtype = torch.bfloat16 if bf16 else torch.float32

            with torch.no_grad():
                with DestSearch.eval(
                    [stage], [seed], config=cfg, num_threads=self._num_threads
                ) as search:
                    engine.search_set_conditions(search, job.settings)
                    engine.search_set_record_actions(search, True)
                    search.reset()

                    done_seen = 0
                    prev_count = 0
                    prev_logits: np.ndarray | None = None
                    prev_values: np.ndarray | None = None

                    while done_seen < 1:
                        if self._should_stop(job):
                            cancelled = True
                            break

                        eval_c, done_c, _ = search.advance(
                            prev_count, prev_logits, prev_values
                        )
                        actions = engine.search_actions(search, 0)
                        dec_ends = engine.search_decision_ends(search, 0)

                        if done_c > 0:
                            final_score = int(search.done_score[0])
                            done_seen += done_c

                        with self._lock:
                            job.actions = actions
                            job.decision_ends = dec_ends

                        if done_seen >= 1:
                            break

                        if eval_c > 0:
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
        except Exception as exc:
            error_msg = str(exc) or "Agent run failed."

        now = time.monotonic()
        with self._lock:
            if self._active_by_key.get(job.key) == job.job_id:
                self._active_by_key.pop(job.key, None)
            job.actions = actions
            job.decision_ends = dec_ends
            job.score = final_score
            job.error = error_msg
            job.queued = False
            job.done = True
            job.finished_at = now
            if not cancelled and error_msg is None and final_score is not None:
                self._cache[job.key] = (list(actions), list(dec_ends), final_score)
                self._cache.move_to_end(job.key)
                while len(self._cache) > CACHE_MAX_SIZE:
                    self._cache.popitem(last=False)


_runner_lock = threading.Lock()
_default_runner: AgentRunner | None = None


def get_runner() -> AgentRunner:
    global _default_runner
    with _runner_lock:
        if _default_runner is None:
            _default_runner = AgentRunner()
        return _default_runner
