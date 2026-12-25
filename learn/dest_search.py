"""Thin ctypes + numpy wrapper around the batched look-ahead tree search (DestSearch)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch

import dest_env
from dest_env import (
    DEST_FEATURES,
    DEST_SLOTS,
    FAR_CHANNELS,
    FAR_SIZE,
    NEAR_CHANNELS,
    NEAR_SIZE,
    NUM_FEATURES,
    _LIB,
    _CShopOverrides,
    _last_error,
    _resolve_stage,
    build_shop_overrides,
)


class _CSearchOptions(ctypes.Structure):
    _fields_ = [
        ("sims", ctypes.c_int32),
        ("top_m", ctypes.c_int32),
        ("leaf_mode", ctypes.c_int32),
        ("backup_mode", ctypes.c_int32),
        ("gumbel_scale", ctypes.c_float),
        ("max_visit_init", ctypes.c_float),
        ("value_scale", ctypes.c_float),
        ("max_nodes", ctypes.c_int32),
        ("seed", ctypes.c_uint64),
        ("vary_conditions", ctypes.c_int32),
    ]


def _bind_search_api(lib: ctypes.CDLL) -> None:
    lib.dungeon_search_create_train.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_CSearchOptions),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.dungeon_search_create_train.restype = ctypes.c_void_p

    lib.dungeon_search_create_eval.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_CSearchOptions),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.dungeon_search_create_eval.restype = ctypes.c_void_p

    lib.dungeon_search_destroy.argtypes = [ctypes.c_void_p]
    lib.dungeon_search_destroy.restype = None

    lib.dungeon_search_set_stage_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.dungeon_search_set_stage_weights.restype = ctypes.c_int

    lib.dungeon_search_set_vary_conditions.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.dungeon_search_set_vary_conditions.restype = ctypes.c_int

    lib.dungeon_search_set_shop_fraction.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.dungeon_search_set_shop_fraction.restype = ctypes.c_int

    lib.dungeon_search_set_shop_overrides.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_CShopOverrides),
    ]
    lib.dungeon_search_set_shop_overrides.restype = ctypes.c_int

    lib.dungeon_search_reset.argtypes = [ctypes.c_void_p]
    lib.dungeon_search_reset.restype = ctypes.c_int

    lib.dungeon_search_advance.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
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
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.dungeon_search_advance.restype = ctypes.c_int

    lib.dungeon_search_total_net_evals.argtypes = [ctypes.c_void_p]
    lib.dungeon_search_total_net_evals.restype = ctypes.c_int64

    lib.dungeon_search_total_decisions.argtypes = [ctypes.c_void_p]
    lib.dungeon_search_total_decisions.restype = ctypes.c_int64

    lib.dungeon_search_game_max_nodes.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.dungeon_search_game_max_nodes.restype = ctypes.c_int32


_bind_search_api(_LIB)

LEAF_MODES = {"value": 0, "playout": 1}
BACKUP_MODES = {"mean": 0, "max": 1}


@dataclass
class SearchConfig:
    sims: int = 32
    top_m: int = 16
    leaf: str = "value"
    backup: str = "mean"
    gumbel_scale: float = 0.0
    max_visit_init: float = 50.0
    value_scale: float = 0.1
    max_nodes: int = 65536
    seed: int = 1
    vary_conditions: bool = False

    def to_ctypes(self) -> _CSearchOptions:
        if self.leaf not in LEAF_MODES:
            raise ValueError(f"Unknown leaf mode {self.leaf!r}; expected 'value' or 'playout'")
        if self.backup not in BACKUP_MODES:
            raise ValueError(f"Unknown backup mode {self.backup!r}; expected 'mean' or 'max'")
        return _CSearchOptions(
            sims=int(self.sims),
            top_m=int(self.top_m),
            leaf_mode=LEAF_MODES[self.leaf],
            backup_mode=BACKUP_MODES[self.backup],
            gumbel_scale=float(self.gumbel_scale),
            max_visit_init=float(self.max_visit_init),
            value_scale=float(self.value_scale),
            max_nodes=int(self.max_nodes),
            seed=int(self.seed),
            vary_conditions=int(bool(self.vary_conditions)),
        )


class DestSearch:
    """Batched Gumbel AlphaZero tree search backed by the C++ thread pool."""

    def __init__(self, handle: int, num_games: int, is_train: bool) -> None:
        self._handle = handle
        self.num_games = num_games
        self.is_train = is_train

        self._eval_count = np.zeros((1,), dtype=np.int32)
        self.eval_game_ids = np.zeros((num_games,), dtype=np.int32)
        self.eval_near = np.zeros((num_games, NEAR_CHANNELS, NEAR_SIZE, NEAR_SIZE), dtype=np.float32)
        self.eval_far = np.zeros((num_games, FAR_CHANNELS, FAR_SIZE, FAR_SIZE), dtype=np.float32)
        self.eval_numbers = np.zeros((num_games, NUM_FEATURES), dtype=np.float32)
        self.eval_mask = np.zeros((num_games, DEST_SLOTS), dtype=np.uint8)
        self.eval_cand = np.zeros((num_games, DEST_SLOTS, DEST_FEATURES), dtype=np.float32)
        self.eval_pair = np.zeros((num_games, DEST_SLOTS, DEST_SLOTS), dtype=np.float32)
        self.eval_cell = np.zeros((num_games, DEST_SLOTS, 2), dtype=np.int32)

        self._done_count = np.zeros((1,), dtype=np.int32)
        self.done_game_ids = np.zeros((num_games,), dtype=np.int32)
        self.done_score = np.zeros((num_games,), dtype=np.int32)
        self.done_gold = np.zeros((num_games,), dtype=np.int32)
        self.done_status = np.zeros((num_games,), dtype=np.int32)
        self.done_moves = np.zeros((num_games,), dtype=np.int32)
        self.done_decisions = np.zeros((num_games,), dtype=np.int32)
        self.done_seed = np.zeros((num_games,), dtype=np.uint64)
        self.done_stage = np.zeros((num_games,), dtype=np.int32)
        self.done_total_gold = np.zeros((num_games,), dtype=np.int32)
        self.done_init_playout_score = np.zeros((num_games,), dtype=np.int32)
        self.done_time_units_bought = np.zeros((num_games,), dtype=np.int32)
        self.done_health_units_bought = np.zeros((num_games,), dtype=np.int32)
        self.done_gold_spent = np.zeros((num_games,), dtype=np.int32)
        self.done_damage_taken = np.zeros((num_games,), dtype=np.int32)
        self.done_final_health = np.zeros((num_games,), dtype=np.int32)
        self.done_guarded_gold = np.zeros((num_games,), dtype=np.int32)

        if is_train:
            self._dec_count = np.zeros((1,), dtype=np.int32)
            self.dec_game_ids = np.zeros((num_games,), dtype=np.int32)
            self.dec_near = np.zeros((num_games, NEAR_CHANNELS, NEAR_SIZE, NEAR_SIZE), dtype=np.float32)
            self.dec_far = np.zeros((num_games, FAR_CHANNELS, FAR_SIZE, FAR_SIZE), dtype=np.float32)
            self.dec_numbers = np.zeros((num_games, NUM_FEATURES), dtype=np.float32)
            self.dec_mask = np.zeros((num_games, DEST_SLOTS), dtype=np.uint8)
            self.dec_cand = np.zeros((num_games, DEST_SLOTS, DEST_FEATURES), dtype=np.float32)
            self.dec_pair = np.zeros((num_games, DEST_SLOTS, DEST_SLOTS), dtype=np.float32)
            self.dec_cell = np.zeros((num_games, DEST_SLOTS, 2), dtype=np.int32)
            self.dec_policy = np.zeros((num_games, DEST_SLOTS), dtype=np.float32)
            self.dec_action = np.zeros((num_games,), dtype=np.int32)
            self.dec_gold = np.zeros((num_games,), dtype=np.int32)
            self.dec_scale = np.zeros((num_games,), dtype=np.float32)
        else:
            self._dec_count = None
            self.dec_game_ids = None
            self.dec_near = None
            self.dec_far = None
            self.dec_numbers = None
            self.dec_mask = None
            self.dec_cand = None
            self.dec_pair = None
            self.dec_cell = None
            self.dec_policy = None
            self.dec_action = None
            self.dec_gold = None
            self.dec_scale = None

        self._prev_logits = np.zeros((num_games, DEST_SLOTS), dtype=np.float32)
        self._prev_values = np.zeros((num_games,), dtype=np.float32)

    @classmethod
    def train(
        cls,
        num_games: int,
        config: SearchConfig,
        num_threads: int = 0,
        stage_weights: Sequence[float] | None = None,
    ) -> "DestSearch":
        c_opts = config.to_ctypes()
        if stage_weights is not None:
            w_arr = np.ascontiguousarray(stage_weights, dtype=np.float32)
            w_ptr = w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            w_len = int(w_arr.size)
        else:
            w_ptr = ctypes.POINTER(ctypes.c_float)()
            w_len = 0
        handle = _LIB.dungeon_search_create_train(
            int(num_games), int(num_threads), ctypes.byref(c_opts), w_ptr, w_len
        )
        if not handle:
            raise RuntimeError(_last_error())
        return cls(handle, int(num_games), is_train=True)

    @classmethod
    def eval(
        cls,
        stages: Sequence[int | str],
        seeds: Sequence[int],
        config: SearchConfig,
        num_threads: int = 0,
    ) -> "DestSearch":
        if len(stages) != len(seeds):
            raise ValueError("stages and seeds must have the same length")
        n = len(stages)
        c_opts = config.to_ctypes()
        stage_arr = np.ascontiguousarray([_resolve_stage(s) for s in stages], dtype=np.int32)
        seed_arr = np.ascontiguousarray(seeds, dtype=np.uint64)
        handle = _LIB.dungeon_search_create_eval(
            n,
            int(num_threads),
            ctypes.byref(c_opts),
            stage_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            seed_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        if not handle:
            raise RuntimeError(_last_error())
        return cls(handle, n, is_train=False)

    def set_stage_weights(self, weights: Sequence[float]) -> None:
        w_arr = np.ascontiguousarray(weights, dtype=np.float32)
        rc = _LIB.dungeon_search_set_stage_weights(
            self._handle, w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(w_arr.size)
        )
        if rc != 0:
            raise RuntimeError(_last_error())

    def set_vary_conditions(self, vary: bool) -> None:
        if _LIB.dungeon_search_set_vary_conditions(self._handle, int(bool(vary))) != 0:
            raise RuntimeError(_last_error())

    def set_shop_fraction(self, fraction: float) -> None:
        if _LIB.dungeon_search_set_shop_fraction(self._handle, float(fraction)) != 0:
            raise RuntimeError(_last_error())

    def set_shop_overrides(self, **kwargs: object) -> None:
        """Override shop settings for evaluation episodes (must be called before reset)."""
        opts = build_shop_overrides(**kwargs)
        if _LIB.dungeon_search_set_shop_overrides(self._handle, ctypes.byref(opts)) != 0:
            raise RuntimeError(_last_error())

    def reset(self) -> None:
        if _LIB.dungeon_search_reset(self._handle) != 0:
            raise RuntimeError(_last_error())

    def advance(
        self,
        prev_count: int = 0,
        prev_logits: np.ndarray | None = None,
        prev_values: np.ndarray | None = None,
    ) -> tuple[int, int, int]:
        """Apply previous batch outputs and advance all games.

        Returns ``(eval_count, done_count, dec_count)`` where valid compact rows are
        ``[:eval_count]``, ``[:done_count]``, and ``[:dec_count]``.
        """
        if prev_count > 0:
            if prev_logits is None or prev_values is None:
                raise ValueError("prev_logits and prev_values required when prev_count > 0")
            np.copyto(self._prev_logits[:prev_count], prev_logits[:prev_count], casting="unsafe")
            np.copyto(self._prev_values[:prev_count], prev_values[:prev_count], casting="unsafe")
            l_ptr = self._prev_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            v_ptr = self._prev_values.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            l_ptr = ctypes.POINTER(ctypes.c_float)()
            v_ptr = ctypes.POINTER(ctypes.c_float)()

        if self.is_train:
            dec_args = (
                self._dec_count.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.dec_game_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.dec_near.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.dec_far.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.dec_numbers.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.dec_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.dec_cand.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.dec_pair.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.dec_cell.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.dec_policy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.dec_action.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.dec_gold.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.dec_scale.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        else:
            dec_args = (
                ctypes.POINTER(ctypes.c_int32)(),
                ctypes.POINTER(ctypes.c_int32)(),
                ctypes.POINTER(ctypes.c_float)(),
                ctypes.POINTER(ctypes.c_float)(),
                ctypes.POINTER(ctypes.c_float)(),
                ctypes.POINTER(ctypes.c_uint8)(),
                ctypes.POINTER(ctypes.c_float)(),
                ctypes.POINTER(ctypes.c_float)(),
                ctypes.POINTER(ctypes.c_int32)(),
                ctypes.POINTER(ctypes.c_float)(),
                ctypes.POINTER(ctypes.c_int32)(),
                ctypes.POINTER(ctypes.c_int32)(),
                ctypes.POINTER(ctypes.c_float)(),
            )

        rc = _LIB.dungeon_search_advance(
            self._handle,
            int(prev_count),
            l_ptr,
            v_ptr,
            self._eval_count.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.eval_game_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.eval_near.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.eval_far.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.eval_numbers.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.eval_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.eval_cand.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.eval_pair.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.eval_cell.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._done_count.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.done_game_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.done_score.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.done_gold.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.done_status.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.done_moves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.done_decisions.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.done_seed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            self.done_stage.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.done_total_gold.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.done_init_playout_score.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            *dec_args,
            self.done_time_units_bought.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.done_health_units_bought.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.done_gold_spent.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.done_damage_taken.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.done_final_health.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.done_guarded_gold.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if rc != 0:
            raise RuntimeError(_last_error())
        eval_c = int(self._eval_count[0])
        done_c = int(self._done_count[0])
        dec_c = int(self._dec_count[0]) if self.is_train else 0
        return eval_c, done_c, dec_c

    @property
    def total_net_evals(self) -> int:
        return int(_LIB.dungeon_search_total_net_evals(self._handle))

    @property
    def total_decisions(self) -> int:
        return int(_LIB.dungeon_search_total_decisions(self._handle))

    def game_max_nodes(self, game_idx: int) -> int:
        return int(_LIB.dungeon_search_game_max_nodes(self._handle, int(game_idx)))

    def close(self) -> None:
        if self._handle:
            _LIB.dungeon_search_destroy(self._handle)
            self._handle = 0

    def __enter__(self) -> "DestSearch":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


@torch.no_grad()
def run_search_eval(
    model: torch.nn.Module,
    stages: Sequence[int | str],
    seeds: Sequence[int],
    config: SearchConfig,
    games_parallel: int = 256,
    num_threads: int = 8,
    device: torch.device | str = "cuda",
    use_bf16: bool = True,
    channels_last: bool = False,
    shop_overrides: dict[str, object] | None = None,
) -> dict[str, np.ndarray | int | float]:
    """Run ``DestSearch`` in evaluation mode across ``stages``/``seeds`` using ``model``."""
    dev = torch.device(device)
    bf16 = bool(use_bf16 and dev.type == "cuda")
    map_dtype = torch.bfloat16 if bf16 else torch.float32
    was_training = model.training
    model.eval()

    total = len(stages)
    scores = np.zeros(total, dtype=np.int64)
    golds = np.zeros(total, dtype=np.int64)
    total_golds = np.zeros(total, dtype=np.int64)
    statuses = np.zeros(total, dtype=np.int32)
    moves = np.zeros(total, dtype=np.int64)
    decisions = np.zeros(total, dtype=np.int64)
    init_playout_scores = np.zeros(total, dtype=np.int64)
    time_units_bought = np.zeros(total, dtype=np.int64)
    health_units_bought = np.zeros(total, dtype=np.int64)
    gold_spent = np.zeros(total, dtype=np.int64)
    damage_taken = np.zeros(total, dtype=np.int64)
    final_health = np.zeros(total, dtype=np.int64)
    guarded_gold = np.zeros(total, dtype=np.int64)
    total_net_evals = 0
    total_decisions = 0

    offset = 0
    while offset < total:
        end = min(offset + games_parallel, total)
        n = end - offset
        b_stages = stages[offset:end]
        b_seeds = seeds[offset:end]

        with DestSearch.eval(b_stages, b_seeds, config=config, num_threads=num_threads) as search:
            if shop_overrides:
                search.set_shop_overrides(**shop_overrides)
            search.reset()
            done_seen = 0
            prev_count = 0
            prev_logits = None
            prev_values = None

            while done_seen < n:
                eval_c, done_c, _ = search.advance(prev_count, prev_logits, prev_values)
                if done_c > 0:
                    gids = search.done_game_ids[:done_c]
                    scores[offset + gids] = search.done_score[:done_c]
                    golds[offset + gids] = search.done_gold[:done_c]
                    total_golds[offset + gids] = search.done_total_gold[:done_c]
                    statuses[offset + gids] = search.done_status[:done_c]
                    moves[offset + gids] = search.done_moves[:done_c]
                    decisions[offset + gids] = search.done_decisions[:done_c]
                    init_playout_scores[offset + gids] = search.done_init_playout_score[:done_c]
                    time_units_bought[offset + gids] = search.done_time_units_bought[:done_c]
                    health_units_bought[offset + gids] = search.done_health_units_bought[:done_c]
                    gold_spent[offset + gids] = search.done_gold_spent[:done_c]
                    damage_taken[offset + gids] = search.done_damage_taken[:done_c]
                    final_health[offset + gids] = search.done_final_health[:done_c]
                    guarded_gold[offset + gids] = search.done_guarded_gold[:done_c]
                    done_seen += done_c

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
                    if channels_last:
                        near_t = near_t.to(memory_format=torch.channels_last)
                        far_t = far_t.to(memory_format=torch.channels_last)

                    with torch.amp.autocast(
                        device_type=dev.type, dtype=torch.bfloat16, enabled=bf16
                    ):
                        logits_t, val_t = model(near_t, far_t, num_t, mask_t, cand_t, pair_t, cell_t)

                    prev_logits = logits_t.float().cpu().numpy()
                    prev_values = val_t.float().cpu().numpy()
                    prev_count = eval_c
                else:
                    prev_count = 0
                    prev_logits = None
                    prev_values = None

            total_net_evals += search.total_net_evals
            total_decisions += search.total_decisions
        offset = end

    if was_training:
        model.train()

    return {
        "scores": scores,
        "golds": golds,
        "total_golds": total_golds,
        "statuses": statuses,
        "moves": moves,
        "decisions": decisions,
        "init_playout_scores": init_playout_scores,
        "time_units_bought": time_units_bought,
        "health_units_bought": health_units_bought,
        "gold_spent": gold_spent,
        "damage_taken": damage_taken,
        "final_health": final_health,
        "guarded_gold": guarded_gold,
        "total_net_evals": int(total_net_evals),
        "total_decisions": int(total_decisions),
    }


__all__ = [
    "BACKUP_MODES",
    "LEAF_MODES",
    "DestSearch",
    "SearchConfig",
    "dest_env",
    "run_search_eval",
]
