"""Thin ctypes + numpy wrapper around the C++ dungeon_env shared library."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Sequence

import numpy as np


def _find_library() -> Path:
    env_lib = os.environ.get("DUNGEON_ENV_LIB")
    if env_lib:
        path = Path(env_lib)
        if not path.is_file():
            raise FileNotFoundError(
                f"DUNGEON_ENV_LIB is set to {env_lib!r}, but the file does not exist."
            )
        return path
    repo_root = Path(__file__).resolve().parent.parent
    build_dir = repo_root / "build"
    candidates = [
        build_dir / "dungeon_env.dll",
        build_dir / "libdungeon_env.dll",
        build_dir / "Release" / "dungeon_env.dll",
        build_dir / "dungeon_env.so",
        build_dir / "libdungeon_env.so",
        build_dir / "libdungeon_env.dylib",
    ]
    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not find dungeon_env shared library in {build_dir}. "
        f"Build it first with `cmake --build --preset release`. Searched: {searched}"
    )


def _load_lib() -> ctypes.CDLL:
    path = _find_library()
    lib = ctypes.CDLL(str(path))

    # Metadata
    for fn_name in (
        "dungeon_near_size",
        "dungeon_near_channels",
        "dungeon_far_size",
        "dungeon_far_channels",
        "dungeon_num_features",
        "dungeon_num_actions",
        "dungeon_stage_count",
        "dungeon_base_stage_count",
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = []
        fn.restype = ctypes.c_int

    for fn_name in (
        "dungeon_stage_name",
        "dungeon_near_channel_name",
        "dungeon_far_channel_name",
        "dungeon_number_name",
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = [ctypes.c_int]
        fn.restype = ctypes.c_char_p

    lib.dungeon_last_error.argtypes = []
    lib.dungeon_last_error.restype = ctypes.c_char_p

    # Lifecycle
    lib.dungeon_env_create_train.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.dungeon_env_create_train.restype = ctypes.c_void_p

    lib.dungeon_env_create_eval.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.dungeon_env_create_eval.restype = ctypes.c_void_p

    lib.dungeon_env_destroy.argtypes = [ctypes.c_void_p]
    lib.dungeon_env_destroy.restype = None

    lib.dungeon_env_set_stage_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.dungeon_env_set_stage_weights.restype = ctypes.c_int

    lib.dungeon_env_set_vary_conditions.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.dungeon_env_set_vary_conditions.restype = ctypes.c_int

    lib.dungeon_env_set_safe_mask.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.dungeon_env_set_safe_mask.restype = ctypes.c_int

    lib.dungeon_env_teacher.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.dungeon_env_teacher.restype = ctypes.c_int

    lib.dungeon_env_reset.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.dungeon_env_reset.restype = ctypes.c_int

    lib.dungeon_env_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.dungeon_env_step.restype = ctypes.c_int

    # Scorers
    lib.dungeon_greedy_score.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.dungeon_greedy_score.restype = ctypes.c_int

    lib.dungeon_optimal_score.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.dungeon_optimal_score.restype = ctypes.c_int

    lib.dungeon_greedy_scores_batch.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.dungeon_greedy_scores_batch.restype = ctypes.c_int

    lib.dungeon_optimal_scores_batch.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.dungeon_optimal_scores_batch.restype = ctypes.c_int

    return lib


_LIB = _load_lib()

NEAR_SIZE: int = _LIB.dungeon_near_size()
NEAR_CHANNELS: int = _LIB.dungeon_near_channels()
FAR_SIZE: int = _LIB.dungeon_far_size()
FAR_CHANNELS: int = _LIB.dungeon_far_channels()
NUM_FEATURES: int = _LIB.dungeon_num_features()
NUM_ACTIONS: int = _LIB.dungeon_num_actions()
STAGE_COUNT: int = _LIB.dungeon_stage_count()
BASE_STAGE_COUNT: int = _LIB.dungeon_base_stage_count()

STAGE_NAMES: tuple[str, ...] = tuple(
    _LIB.dungeon_stage_name(i).decode("ascii") for i in range(STAGE_COUNT)
)
STAGE_INDEX: dict[str, int] = {name: i for i, name in enumerate(STAGE_NAMES)}

NEAR_CHANNEL_NAMES: tuple[str, ...] = tuple(
    _LIB.dungeon_near_channel_name(i).decode("ascii") for i in range(NEAR_CHANNELS)
)
FAR_CHANNEL_NAMES: tuple[str, ...] = tuple(
    _LIB.dungeon_far_channel_name(i).decode("ascii") for i in range(FAR_CHANNELS)
)
NUMBER_NAMES: tuple[str, ...] = tuple(
    _LIB.dungeon_number_name(i).decode("ascii") for i in range(NUM_FEATURES)
)


def _last_error() -> str:
    raw = _LIB.dungeon_last_error()
    return raw.decode("utf-8", errors="replace") if raw else "unknown error"


def _resolve_stage(stage: int | str) -> int:
    if isinstance(stage, str):
        if stage not in STAGE_INDEX:
            raise ValueError(f"Unknown stage {stage!r}; valid stages: {STAGE_NAMES}")
        return STAGE_INDEX[stage]
    idx = int(stage)
    if not (0 <= idx < STAGE_COUNT):
        raise ValueError(f"Stage index {idx} out of range [0, {STAGE_COUNT})")
    return idx


def greedy_score(stage: int | str, seed: int) -> int:
    return int(_LIB.dungeon_greedy_score(_resolve_stage(stage), int(seed)))


def optimal_score(stage: int | str, seed: int) -> int:
    return int(_LIB.dungeon_optimal_score(_resolve_stage(stage), int(seed)))


def greedy_scores_batch(
    stages: Sequence[int | str], seeds: Sequence[int], num_threads: int = 0
) -> np.ndarray:
    count = len(stages)
    if len(seeds) != count:
        raise ValueError("stages and seeds must have the same length")
    stage_arr = np.ascontiguousarray([_resolve_stage(s) for s in stages], dtype=np.int32)
    seed_arr = np.ascontiguousarray(seeds, dtype=np.uint64)
    out = np.empty(count, dtype=np.int32)
    if count > 0:
        rc = _LIB.dungeon_greedy_scores_batch(
            count,
            stage_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            seed_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            int(num_threads),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if rc != 0:
            raise RuntimeError(_last_error())
    return out


def optimal_scores_batch(
    stages: Sequence[int | str], seeds: Sequence[int], num_threads: int = 0
) -> np.ndarray:
    count = len(stages)
    if len(seeds) != count:
        raise ValueError("stages and seeds must have the same length")
    stage_arr = np.ascontiguousarray([_resolve_stage(s) for s in stages], dtype=np.int32)
    seed_arr = np.ascontiguousarray(seeds, dtype=np.uint64)
    out = np.empty(count, dtype=np.int32)
    if count > 0:
        rc = _LIB.dungeon_optimal_scores_batch(
            count,
            stage_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            seed_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            int(num_threads),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if rc != 0:
            raise RuntimeError(_last_error())
    return out


class DungeonEnv:
    """Vectorized dungeon environment backed by the C++ thread pool."""

    def __init__(self, handle: int, num_envs: int) -> None:
        self._handle = handle
        self.num_envs = num_envs

        self.near = np.zeros((num_envs, NEAR_CHANNELS, NEAR_SIZE, NEAR_SIZE), dtype=np.float32)
        self.far = np.zeros((num_envs, FAR_CHANNELS, FAR_SIZE, FAR_SIZE), dtype=np.float32)
        self.numbers = np.zeros((num_envs, NUM_FEATURES), dtype=np.float32)
        self.legal_mask = np.zeros((num_envs, NUM_ACTIONS), dtype=np.uint8)
        self.reward = np.zeros((num_envs,), dtype=np.float32)
        self.done = np.zeros((num_envs,), dtype=np.uint8)

        self.info_score = np.zeros((num_envs,), dtype=np.int32)
        self.info_gold = np.zeros((num_envs,), dtype=np.int32)
        self.info_status = np.zeros((num_envs,), dtype=np.int32)
        self.info_moves = np.zeros((num_envs,), dtype=np.int32)
        self.info_seed = np.zeros((num_envs,), dtype=np.uint64)
        self.info_stage = np.zeros((num_envs,), dtype=np.int32)
        self.info_total_gold = np.zeros((num_envs,), dtype=np.int32)

        self._actions_buf = np.zeros((num_envs,), dtype=np.int32)

    @classmethod
    def train(
        cls,
        num_envs: int,
        num_threads: int = 0,
        seed: int = 1,
        stage_weights: Sequence[float] | None = None,
    ) -> "DungeonEnv":
        if stage_weights is not None:
            w_arr = np.ascontiguousarray(stage_weights, dtype=np.float32)
            w_ptr = w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            w_len = int(w_arr.size)
        else:
            w_arr = None
            w_ptr = ctypes.POINTER(ctypes.c_float)()
            w_len = 0
        handle = _LIB.dungeon_env_create_train(
            int(num_envs), int(num_threads), int(seed), w_ptr, w_len
        )
        if not handle:
            raise RuntimeError(_last_error())
        return cls(handle, int(num_envs))

    @classmethod
    def eval(
        cls,
        stages: Sequence[int | str],
        seeds: Sequence[int],
        num_threads: int = 0,
    ) -> "DungeonEnv":
        if len(stages) != len(seeds):
            raise ValueError("stages and seeds must have the same length")
        n = len(stages)
        stage_arr = np.ascontiguousarray([_resolve_stage(s) for s in stages], dtype=np.int32)
        seed_arr = np.ascontiguousarray(seeds, dtype=np.uint64)
        handle = _LIB.dungeon_env_create_eval(
            n,
            int(num_threads),
            stage_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            seed_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        if not handle:
            raise RuntimeError(_last_error())
        return cls(handle, n)

    def set_stage_weights(self, weights: Sequence[float]) -> None:
        w_arr = np.ascontiguousarray(weights, dtype=np.float32)
        rc = _LIB.dungeon_env_set_stage_weights(
            self._handle,
            w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(w_arr.size),
        )
        if rc != 0:
            raise RuntimeError(_last_error())

    def set_vary_conditions(self, vary: bool) -> None:
        """Give each future training episode its own time limit and danger."""
        if _LIB.dungeon_env_set_vary_conditions(self._handle, int(vary)) != 0:
            raise RuntimeError(_last_error())

    def set_safe_mask(self, enabled: bool) -> None:
        """Restrict legal masks to moves with a verified safe route to exit in time."""
        if _LIB.dungeon_env_set_safe_mask(self._handle, int(enabled)) != 0:
            raise RuntimeError(_last_error())

    def teacher(self, select: np.ndarray | Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Run GreedyPlayer from selected training slots without mutating env state.

        Returns ``(actions, returns)`` of shapes ``(num_envs,)`` with dtypes ``(int32, float32)``.
        Unselected slots receive ``(-1, 0.0)``.
        """
        sel = np.ascontiguousarray(select, dtype=np.uint8)
        if sel.shape != (self.num_envs,):
            raise ValueError(f"select must have shape ({self.num_envs},), got {sel.shape}")
        actions = np.empty((self.num_envs,), dtype=np.int32)
        returns = np.empty((self.num_envs,), dtype=np.float32)
        rc = _LIB.dungeon_env_teacher(
            self._handle,
            sel.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            actions.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            returns.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(_last_error())
        return actions, returns

    def reset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rc = _LIB.dungeon_env_reset(
            self._handle,
            self.near.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.far.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.numbers.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.legal_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError(_last_error())
        return self.near, self.far, self.numbers, self.legal_mask

    def step(self, actions: np.ndarray | Sequence[int]):
        np.copyto(self._actions_buf, actions, casting="unsafe")
        rc = _LIB.dungeon_env_step(
            self._handle,
            self._actions_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.near.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.far.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.numbers.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.legal_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.reward.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.done.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.info_score.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_gold.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_status.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_moves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_seed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            self.info_stage.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_total_gold.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if rc != 0:
            raise RuntimeError(_last_error())
        return self.near, self.far, self.numbers, self.legal_mask, self.reward, self.done

    def close(self) -> None:
        if self._handle:
            _LIB.dungeon_env_destroy(self._handle)
            self._handle = 0

    def __enter__(self) -> "DungeonEnv":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
