"""Settings cleaning and ctypes bridge for the Random Walk Dungeon web demo."""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
LEARN_DIR = REPO_ROOT / "learn"
if str(LEARN_DIR) not in sys.path:
    sys.path.insert(0, str(LEARN_DIR))

import dest_env  # noqa: E402
import dest_search  # noqa: E402,F401
import dungeon_env  # noqa: E402

SIZES: tuple[str, ...] = ("tiny", "small", "medium", "large", "full", "huge")
DANGERS: tuple[str, ...] = ("low", "normal", "high")
TIMES: tuple[str, ...] = ("short", "normal", "long")

MIN_SEED = 0
MAX_SEED = 99_999_999
MAX_RUN_ACTIONS = 20_000

_DANGER_VALUES: dict[str, tuple[float, float]] = {
    "low": (0.03, 0.05),
    "normal": (-1.0, -1.0),
    "high": (0.12, 0.15),
}
_TIME_VALUES: dict[str, float] = {
    "short": 2.5,
    "normal": -1.0,
    "long": 8.0,
}

_LIB = dungeon_env._LIB


class _CConditions(ctypes.Structure):
    _fields_ = [
        ("time_slack", ctypes.c_double),
        ("monster_chance", ctypes.c_double),
        ("hazard_chance", ctypes.c_double),
    ]


def _bind_demo_api(lib: ctypes.CDLL) -> None:
    lib.dungeon_search_set_conditions.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_CConditions),
    ]
    lib.dungeon_search_set_conditions.restype = ctypes.c_int

    lib.dungeon_search_set_record_actions.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.dungeon_search_set_record_actions.restype = ctypes.c_int

    lib.dungeon_search_actions.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.dungeon_search_actions.restype = ctypes.c_int

    lib.dungeon_search_decision_ends.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.dungeon_search_decision_ends.restype = ctypes.c_int

    lib.dungeon_level_json.argtypes = [
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(_CConditions),
    ]
    lib.dungeon_level_json.restype = ctypes.c_char_p

    lib.dungeon_greedy_actions.argtypes = [
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(_CConditions),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.dungeon_greedy_actions.restype = ctypes.c_int

    lib.dungeon_replay.argtypes = [
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(_CConditions),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.dungeon_replay.restype = ctypes.c_int


_bind_demo_api(_LIB)


def _last_error() -> str:
    return dungeon_env._last_error()


def clean_settings(raw: Any) -> dict[str, Any]:
    """Validate and normalize a settings dict from the UI or client."""
    if not isinstance(raw, dict):
        raise ValueError("Settings must be an object.")

    size = raw.get("size")
    if not isinstance(size, str) or size not in SIZES:
        raise ValueError(f"Unknown size: {size!r}.")

    danger = raw.get("danger")
    if not isinstance(danger, str) or danger not in DANGERS:
        raise ValueError(f"Unknown danger setting: {danger!r}.")

    time_setting = raw.get("time")
    if not isinstance(time_setting, str) or time_setting not in TIMES:
        raise ValueError(f"Unknown time limit setting: {time_setting!r}.")

    shops = raw.get("shops")
    if not isinstance(shops, bool):
        raise ValueError("Shops must be true or false.")

    raw_seed = raw.get("seed")
    if isinstance(raw_seed, bool):
        raise ValueError("Seed must be a whole number.")
    if isinstance(raw_seed, int):
        seed_int = raw_seed
    elif isinstance(raw_seed, str):
        text = raw_seed.strip()
        if not text:
            raise ValueError("Seed cannot be empty.")
        try:
            seed_int = int(text, 10)
        except ValueError as exc:
            raise ValueError("Seed must be a whole number.") from exc
    else:
        raise ValueError("Seed must be a whole number.")

    if seed_int < MIN_SEED:
        seed_int = MIN_SEED
    elif seed_int > MAX_SEED:
        seed_int = MAX_SEED

    return {
        "size": size,
        "danger": danger,
        "time": time_setting,
        "shops": shops,
        "seed": str(seed_int),
    }


def settings_key(settings: dict[str, Any]) -> tuple[str, str, str, bool, str]:
    """Hashable cache key for already-cleaned settings."""
    return (
        settings["size"],
        settings["danger"],
        settings["time"],
        settings["shops"],
        settings["seed"],
    )


def stage_name_for(settings: dict[str, Any]) -> str:
    size = settings["size"]
    return f"shop_{size}" if settings["shops"] else size


def stage_index_for(settings: dict[str, Any]) -> int:
    return dungeon_env._resolve_stage(stage_name_for(settings))


def seed_int_for(settings: dict[str, Any]) -> int:
    return int(settings["seed"], 10)


def _conditions_ptr(settings: dict[str, Any]) -> tuple[_CConditions | None, Any]:
    if settings["danger"] == "normal" and settings["time"] == "normal":
        return None, ctypes.POINTER(_CConditions)()
    monster, hazard = _DANGER_VALUES[settings["danger"]]
    slack = _TIME_VALUES[settings["time"]]
    cond = _CConditions(time_slack=slack, monster_chance=monster, hazard_chance=hazard)
    return cond, ctypes.byref(cond)


def level_json(settings: dict[str, Any]) -> dict[str, Any]:
    cleaned = clean_settings(settings)
    stage = stage_index_for(cleaned)
    seed = seed_int_for(cleaned)
    _cond, ptr = _conditions_ptr(cleaned)
    raw = _LIB.dungeon_level_json(stage, seed, ptr)
    if raw is None:
        raise RuntimeError(_last_error())
    text = raw.decode("utf-8")
    return json.loads(text)


def greedy_actions(settings: dict[str, Any]) -> list[int]:
    cleaned = clean_settings(settings)
    stage = stage_index_for(cleaned)
    seed = seed_int_for(cleaned)
    _cond, ptr = _conditions_ptr(cleaned)
    total = int(
        _LIB.dungeon_greedy_actions(
            stage, seed, ptr, ctypes.POINTER(ctypes.c_int32)(), 0
        )
    )
    if total < 0:
        raise RuntimeError(_last_error())
    if total == 0:
        return []
    buf = np.empty(total, dtype=np.int32)
    rc = int(
        _LIB.dungeon_greedy_actions(
            stage,
            seed,
            ptr,
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            total,
        )
    )
    if rc < 0:
        raise RuntimeError(_last_error())
    return buf[:rc].tolist()


def replay(settings: dict[str, Any], actions: Sequence[int]) -> tuple[int, np.ndarray]:
    cleaned = clean_settings(settings)
    stage = stage_index_for(cleaned)
    seed = seed_int_for(cleaned)
    _cond, ptr = _conditions_ptr(cleaned)
    act_arr = np.ascontiguousarray(actions, dtype=np.int32)
    count = int(act_arr.size)
    trace = np.empty((count + 1, 6), dtype=np.int32)
    act_ptr = (
        act_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        if count > 0
        else ctypes.POINTER(ctypes.c_int32)()
    )
    applied = int(
        _LIB.dungeon_replay(
            stage,
            seed,
            ptr,
            act_ptr,
            count,
            trace.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    )
    if applied < 0:
        raise RuntimeError(_last_error())
    return applied, trace


def load_level(settings: Any) -> dict[str, Any]:
    cleaned = clean_settings(settings)
    level = level_json(cleaned)
    g_actions = greedy_actions(cleaned)
    applied, trace = replay(cleaned, g_actions)
    if applied != len(g_actions):
        raise RuntimeError("Greedy replay failed to apply all actions.")
    last = trace[applied]
    g_status = int(last[5])
    g_gold = int(last[4])
    g_score = (g_gold + 1) if g_status == 1 else 0
    return {
        "settings": cleaned,
        "level": level,
        "greedy": {"actions": g_actions, "score": g_score},
    }


def validate_actions(raw_actions: Any) -> list[int]:
    if not isinstance(raw_actions, list):
        raise ValueError("Actions must be a list of integers.")
    if len(raw_actions) > MAX_RUN_ACTIONS:
        raise ValueError(f"Too many actions (limit {MAX_RUN_ACTIONS}).")
    out: list[int] = []
    for a in raw_actions:
        if isinstance(a, bool) or not isinstance(a, int) or a < 0 or a > 5:
            raise ValueError("Every action must be an integer between 0 and 5.")
        out.append(a)
    return out


def finish_run(settings: Any, actions: Any) -> dict[str, Any]:
    cleaned = clean_settings(settings)
    act_list = validate_actions(actions)
    applied, trace = replay(cleaned, act_list)
    last = trace[applied]
    status = int(last[5])
    gold = int(last[4])
    score = (gold + 1) if status == 1 else 0
    return {
        "valid": applied == len(act_list),
        "score": score,
        "gold": gold,
        "status": status,
    }


def search_set_conditions(search: dest_search.DestSearch, settings: dict[str, Any]) -> None:
    _cond, ptr = _conditions_ptr(settings)
    rc = _LIB.dungeon_search_set_conditions(search._handle, ptr)
    if rc != 0:
        raise RuntimeError(_last_error())


def search_set_record_actions(search: dest_search.DestSearch, enabled: bool) -> None:
    rc = _LIB.dungeon_search_set_record_actions(search._handle, int(bool(enabled)))
    if rc != 0:
        raise RuntimeError(_last_error())


def _read_search_int_vec(fn: Any, search: dest_search.DestSearch, game: int = 0) -> list[int]:
    total = int(fn(search._handle, int(game), ctypes.POINTER(ctypes.c_int32)(), 0))
    if total < 0:
        raise RuntimeError(_last_error())
    if total == 0:
        return []
    buf = np.empty(total, dtype=np.int32)
    rc = int(fn(search._handle, int(game), buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), total))
    if rc < 0:
        raise RuntimeError(_last_error())
    return buf[:rc].tolist()


def search_actions(search: dest_search.DestSearch, game: int = 0) -> list[int]:
    return _read_search_int_vec(_LIB.dungeon_search_actions, search, game)


def search_decision_ends(search: dest_search.DestSearch, game: int = 0) -> list[int]:
    return _read_search_int_vec(_LIB.dungeon_search_decision_ends, search, game)


__all__ = [
    "DANGERS",
    "MAX_RUN_ACTIONS",
    "MAX_SEED",
    "MIN_SEED",
    "SIZES",
    "TIMES",
    "clean_settings",
    "dest_env",
    "dest_search",
    "dungeon_env",
    "finish_run",
    "greedy_actions",
    "level_json",
    "load_level",
    "replay",
    "search_actions",
    "search_decision_ends",
    "search_set_conditions",
    "search_set_record_actions",
    "seed_int_for",
    "settings_key",
    "stage_index_for",
    "stage_name_for",
    "validate_actions",
]
