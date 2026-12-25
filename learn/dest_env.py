"""Thin ctypes + numpy wrapper around the destination-choice C++ env (DestEnv)."""

from __future__ import annotations

import ctypes
from typing import Sequence

import numpy as np

import dungeon_env
from dungeon_env import (
    BASE_STAGE_COUNT,
    FAR_CHANNELS,
    FAR_CHANNEL_NAMES,
    FAR_SIZE,
    NEAR_CHANNELS,
    NEAR_CHANNEL_NAMES,
    NEAR_SIZE,
    NUM_FEATURES,
    NUMBER_NAMES,
    STAGE_COUNT,
    STAGE_INDEX,
    STAGE_NAMES,
    _LIB,
    _last_error,
    _resolve_stage,
)


class _CShopOverrides(ctypes.Structure):
    _fields_ = [
        ("price_scale", ctypes.c_double),
        ("time_rate_scale", ctypes.c_double),
        ("health_rate_scale", ctypes.c_double),
        ("time_amount_fraction", ctypes.c_double),
        ("health_amount_fraction", ctypes.c_double),
        ("time_stock", ctypes.c_int32),
        ("health_stock", ctypes.c_int32),
        ("floor_per_shop", ctypes.c_int32),
        ("price_growth", ctypes.c_double),
        ("buying_disabled", ctypes.c_int32),
    ]


_SHOP_OVERRIDE_TYPES: dict[str, type] = {
    "price_scale": float,
    "time_rate_scale": float,
    "health_rate_scale": float,
    "time_amount_fraction": float,
    "health_amount_fraction": float,
    "time_stock": int,
    "health_stock": int,
    "floor_per_shop": int,
    "price_growth": float,
    "buying_disabled": bool,
}


def build_shop_overrides(**kwargs: object) -> _CShopOverrides:
    """Build a ``_CShopOverrides`` struct seeded with C++ defaults, validating keys."""
    unknown = sorted(set(kwargs) - set(_SHOP_OVERRIDE_TYPES))
    if unknown:
        raise ValueError(f"Unknown shop override key(s): {', '.join(unknown)}")
    opts = _CShopOverrides()
    _LIB.dungeon_default_shop_overrides(ctypes.byref(opts))
    for key, val in kwargs.items():
        typ = _SHOP_OVERRIDE_TYPES[key]
        if typ is bool:
            setattr(opts, key, int(bool(val)))
        elif typ is int:
            setattr(opts, key, int(val))
        else:
            setattr(opts, key, float(val))
    return opts


def parse_shop_overrides(
    shop_set: Sequence[str] | None,
    no_buying: bool = False,
) -> dict[str, object] | None:
    """Parse ``--shop-set KEY=VALUE ...`` and ``--no-buying`` into an overrides dict."""
    if not shop_set and not no_buying:
        return None
    overrides: dict[str, object] = {}
    for item in shop_set or ():
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --shop-set, got {item!r}")
        key, raw = item.split("=", 1)
        key = key.strip()
        raw = raw.strip()
        if key not in _SHOP_OVERRIDE_TYPES:
            raise ValueError(f"Unknown shop override key: {key!r}")
        typ = _SHOP_OVERRIDE_TYPES[key]
        if typ is bool:
            low = raw.lower()
            if low in ("1", "true", "yes", "on"):
                overrides[key] = True
            elif low in ("0", "false", "no", "off"):
                overrides[key] = False
            else:
                raise ValueError(f"Invalid boolean value for {key}: {raw!r}")
        elif typ is int:
            overrides[key] = int(raw)
        else:
            overrides[key] = float(raw)
    if no_buying:
        overrides["buying_disabled"] = True
    return overrides


def _bind_dest_api(lib: ctypes.CDLL) -> None:
    lib.dungeon_dest_slots.argtypes = []
    lib.dungeon_dest_slots.restype = ctypes.c_int

    lib.dungeon_dest_features.argtypes = []
    lib.dungeon_dest_features.restype = ctypes.c_int

    lib.dungeon_dest_feature_name.argtypes = [ctypes.c_int]
    lib.dungeon_dest_feature_name.restype = ctypes.c_char_p

    lib.dungeon_dest_create_train.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.dungeon_dest_create_train.restype = ctypes.c_void_p

    lib.dungeon_dest_create_eval.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.dungeon_dest_create_eval.restype = ctypes.c_void_p

    lib.dungeon_dest_destroy.argtypes = [ctypes.c_void_p]
    lib.dungeon_dest_destroy.restype = None

    lib.dungeon_dest_set_stage_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.dungeon_dest_set_stage_weights.restype = ctypes.c_int

    lib.dungeon_dest_set_vary_conditions.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.dungeon_dest_set_vary_conditions.restype = ctypes.c_int

    lib.dungeon_dest_set_shop_fraction.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.dungeon_dest_set_shop_fraction.restype = ctypes.c_int

    lib.dungeon_default_shop_overrides.argtypes = [ctypes.POINTER(_CShopOverrides)]
    lib.dungeon_default_shop_overrides.restype = None

    lib.dungeon_dest_set_shop_overrides.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_CShopOverrides),
    ]
    lib.dungeon_dest_set_shop_overrides.restype = ctypes.c_int

    lib.dungeon_dest_reset.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.dungeon_dest_reset.restype = ctypes.c_int

    lib.dungeon_dest_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.dungeon_dest_step.restype = ctypes.c_int


_bind_dest_api(_LIB)

DEST_SLOTS: int = _LIB.dungeon_dest_slots()
DEST_FEATURES: int = _LIB.dungeon_dest_features()
DEST_FEATURE_NAMES: tuple[str, ...] = tuple(
    _LIB.dungeon_dest_feature_name(i).decode("ascii") for i in range(DEST_FEATURES)
)


class DestEnv:
    """Vectorized destination-choice dungeon environment backed by the C++ thread pool."""

    def __init__(self, handle: int, num_envs: int) -> None:
        self._handle = handle
        self.num_envs = num_envs

        self.near = np.zeros((num_envs, NEAR_CHANNELS, NEAR_SIZE, NEAR_SIZE), dtype=np.float32)
        self.far = np.zeros((num_envs, FAR_CHANNELS, FAR_SIZE, FAR_SIZE), dtype=np.float32)
        self.numbers = np.zeros((num_envs, NUM_FEATURES), dtype=np.float32)
        self.mask = np.zeros((num_envs, DEST_SLOTS), dtype=np.uint8)
        self.cand = np.zeros((num_envs, DEST_SLOTS, DEST_FEATURES), dtype=np.float32)
        self.pair = np.zeros((num_envs, DEST_SLOTS, DEST_SLOTS), dtype=np.float32)
        self.cell = np.zeros((num_envs, DEST_SLOTS, 2), dtype=np.int32)
        self.reward = np.zeros((num_envs,), dtype=np.float32)
        self.done = np.zeros((num_envs,), dtype=np.uint8)

        self.info_score = np.zeros((num_envs,), dtype=np.int32)
        self.info_gold = np.zeros((num_envs,), dtype=np.int32)
        self.info_status = np.zeros((num_envs,), dtype=np.int32)
        self.info_moves = np.zeros((num_envs,), dtype=np.int32)
        self.info_decisions = np.zeros((num_envs,), dtype=np.int32)
        self.info_seed = np.zeros((num_envs,), dtype=np.uint64)
        self.info_stage = np.zeros((num_envs,), dtype=np.int32)
        self.info_total_gold = np.zeros((num_envs,), dtype=np.int32)
        self.info_time_units_bought = np.zeros((num_envs,), dtype=np.int32)
        self.info_health_units_bought = np.zeros((num_envs,), dtype=np.int32)
        self.info_gold_spent = np.zeros((num_envs,), dtype=np.int32)
        self.info_damage_taken = np.zeros((num_envs,), dtype=np.int32)
        self.info_final_health = np.zeros((num_envs,), dtype=np.int32)
        self.info_guarded_gold = np.zeros((num_envs,), dtype=np.int32)

        self._actions_buf = np.zeros((num_envs,), dtype=np.int32)

    @classmethod
    def train(
        cls,
        num_envs: int,
        num_threads: int = 0,
        seed: int = 1,
        stage_weights: Sequence[float] | None = None,
    ) -> "DestEnv":
        if stage_weights is not None:
            w_arr = np.ascontiguousarray(stage_weights, dtype=np.float32)
            w_ptr = w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            w_len = int(w_arr.size)
        else:
            w_arr = None
            w_ptr = ctypes.POINTER(ctypes.c_float)()
            w_len = 0
        handle = _LIB.dungeon_dest_create_train(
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
    ) -> "DestEnv":
        if len(stages) != len(seeds):
            raise ValueError("stages and seeds must have the same length")
        n = len(stages)
        stage_arr = np.ascontiguousarray([_resolve_stage(s) for s in stages], dtype=np.int32)
        seed_arr = np.ascontiguousarray(seeds, dtype=np.uint64)
        handle = _LIB.dungeon_dest_create_eval(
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
        rc = _LIB.dungeon_dest_set_stage_weights(
            self._handle,
            w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(w_arr.size),
        )
        if rc != 0:
            raise RuntimeError(_last_error())

    def set_vary_conditions(self, vary: bool) -> None:
        """Give each future training episode its own time limit and danger."""
        if _LIB.dungeon_dest_set_vary_conditions(self._handle, int(vary)) != 0:
            raise RuntimeError(_last_error())

    def set_shop_fraction(self, fraction: float) -> None:
        """Enable shops on each future training episode with probability ``fraction``."""
        if _LIB.dungeon_dest_set_shop_fraction(self._handle, float(fraction)) != 0:
            raise RuntimeError(_last_error())

    def set_shop_overrides(self, **kwargs: object) -> None:
        """Override shop settings for evaluation episodes (must be called before reset)."""
        opts = build_shop_overrides(**kwargs)
        if _LIB.dungeon_dest_set_shop_overrides(self._handle, ctypes.byref(opts)) != 0:
            raise RuntimeError(_last_error())

    def reset(
        self,
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        rc = _LIB.dungeon_dest_reset(
            self._handle,
            self.near.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.far.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.numbers.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.cand.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.pair.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.cell.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if rc != 0:
            raise RuntimeError(_last_error())
        return (
            self.near,
            self.far,
            self.numbers,
            self.mask,
            self.cand,
            self.pair,
            self.cell,
        )

    def step(self, actions: np.ndarray | Sequence[int]):
        np.copyto(self._actions_buf, actions, casting="unsafe")
        rc = _LIB.dungeon_dest_step(
            self._handle,
            self._actions_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.near.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.far.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.numbers.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.cand.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.pair.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.cell.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.reward.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.done.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.info_score.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_gold.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_status.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_moves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_decisions.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_seed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            self.info_stage.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_total_gold.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_time_units_bought.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_health_units_bought.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_gold_spent.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_damage_taken.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_final_health.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.info_guarded_gold.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if rc != 0:
            raise RuntimeError(_last_error())
        return (
            self.near,
            self.far,
            self.numbers,
            self.mask,
            self.cand,
            self.pair,
            self.cell,
            self.reward,
            self.done,
        )

    def close(self) -> None:
        if self._handle:
            _LIB.dungeon_dest_destroy(self._handle)
            self._handle = 0

    def __enter__(self) -> "DestEnv":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


__all__ = [
    "BASE_STAGE_COUNT",
    "DEST_FEATURES",
    "DEST_FEATURE_NAMES",
    "DEST_SLOTS",
    "FAR_CHANNELS",
    "FAR_CHANNEL_NAMES",
    "FAR_SIZE",
    "NEAR_CHANNELS",
    "NEAR_CHANNEL_NAMES",
    "NEAR_SIZE",
    "NUM_FEATURES",
    "NUMBER_NAMES",
    "STAGE_COUNT",
    "STAGE_INDEX",
    "STAGE_NAMES",
    "DestEnv",
    "_CShopOverrides",
    "build_shop_overrides",
    "dungeon_env",
    "parse_shop_overrides",
]
