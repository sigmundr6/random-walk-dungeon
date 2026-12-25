"""Expert-iteration trainer (Gumbel AlphaZero style) for DestNet using DestSearch."""

from __future__ import annotations

import argparse
import csv
import json
import math
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import dest_env
from dest_model import DestNet
from dest_search import DestSearch, SearchConfig
from evaluate_dest import build_dest_model_from_checkpoint
from model import masked_log_probs
from ppo import (
    BASE_STAGE_NAMES,
    atomic_torch_save,
    get_rng_state,
    linear_schedule,
    load_checkpoint,
    set_global_seeds,
    set_rng_state,
)
from train_dest import (
    DestEpisodeTracker,
    _fmt_float,
    _git_commit,
    _open_csv_append,
    build_eval_fieldnames,
    make_checkpoint_payload,
    run_quick_eval,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INIT_CKPT = "runs/dest/step2_dest.pt"


class PendingSlotPool:
    """Preallocated numpy slot pool with a free list for unlabelled episode decisions."""

    def __init__(
        self,
        capacity: int,
        near_shape: tuple[int, int, int] = (
            dest_env.NEAR_CHANNELS,
            dest_env.NEAR_SIZE,
            dest_env.NEAR_SIZE,
        ),
        far_shape: tuple[int, int, int] = (
            dest_env.FAR_CHANNELS,
            dest_env.FAR_SIZE,
            dest_env.FAR_SIZE,
        ),
        num_features: int = dest_env.NUM_FEATURES,
        num_slots: int = dest_env.DEST_SLOTS,
        num_cand_features: int = dest_env.DEST_FEATURES,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"PendingSlotPool capacity must be positive, got {capacity}")
        self.capacity = int(capacity)
        self.near = np.empty((self.capacity, *near_shape), dtype=np.float16)
        self.far = np.empty((self.capacity, *far_shape), dtype=np.float16)
        self.cand = np.empty((self.capacity, num_slots, num_cand_features), dtype=np.float16)
        self.pair = np.empty((self.capacity, num_slots, num_slots), dtype=np.float16)
        self.numbers = np.empty((self.capacity, num_features), dtype=np.float32)
        self.policy = np.empty((self.capacity, num_slots), dtype=np.float32)
        self.mask = np.empty((self.capacity, num_slots), dtype=np.uint8)
        self.cell = np.empty((self.capacity, num_slots, 2), dtype=np.int32)
        self.gold = np.empty((self.capacity,), dtype=np.int32)
        self.scale = np.empty((self.capacity,), dtype=np.float32)
        self._free: list[int] = list(range(self.capacity - 1, -1, -1))

    @property
    def used(self) -> int:
        return self.capacity - len(self._free)

    @property
    def free_count(self) -> int:
        return len(self._free)

    @property
    def nbytes(self) -> int:
        arrays = (
            self.near,
            self.far,
            self.cand,
            self.pair,
            self.numbers,
            self.policy,
            self.mask,
            self.cell,
            self.gold,
            self.scale,
        )
        return sum(a.nbytes for a in arrays)

    def alloc_many(self, n: int) -> list[int]:
        if n < 0:
            raise ValueError(f"Cannot allocate negative slot count: {n}")
        if n == 0:
            return []
        if n > len(self._free):
            raise RuntimeError(
                f"PendingSlotPool exhausted: requested {n} slots, only {len(self._free)} free "
                f"(capacity={self.capacity}, increase --pending)"
            )
        start = len(self._free) - n
        slots = self._free[start:]
        del self._free[start:]
        return slots

    def free_many(self, slots: Sequence[int]) -> None:
        if slots:
            self._free.extend(slots)

    def push_search_batch(self, search: DestSearch, count: int) -> list[int]:
        slots = self.alloc_many(count)
        if count == 0:
            return slots
        idx = np.asarray(slots, dtype=np.intp)
        self.near[idx] = search.dec_near[:count]
        self.far[idx] = search.dec_far[:count]
        self.cand[idx] = search.dec_cand[:count]
        self.pair[idx] = search.dec_pair[:count]
        self.numbers[idx] = search.dec_numbers[:count]
        self.policy[idx] = search.dec_policy[:count]
        self.mask[idx] = search.dec_mask[:count]
        self.cell[idx] = search.dec_cell[:count]
        self.gold[idx] = search.dec_gold[:count]
        self.scale[idx] = search.dec_scale[:count]
        return slots


class ReplayRing:
    """Preallocated numpy ring buffer for labelled search decisions."""

    def __init__(
        self,
        capacity: int,
        num_stages: int = dest_env.BASE_STAGE_COUNT,
        near_shape: tuple[int, int, int] = (
            dest_env.NEAR_CHANNELS,
            dest_env.NEAR_SIZE,
            dest_env.NEAR_SIZE,
        ),
        far_shape: tuple[int, int, int] = (
            dest_env.FAR_CHANNELS,
            dest_env.FAR_SIZE,
            dest_env.FAR_SIZE,
        ),
        num_features: int = dest_env.NUM_FEATURES,
        num_slots: int = dest_env.DEST_SLOTS,
        num_cand_features: int = dest_env.DEST_FEATURES,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"ReplayRing capacity must be positive, got {capacity}")
        self.capacity = int(capacity)
        self.num_stages = int(num_stages)
        self.near = np.empty((self.capacity, *near_shape), dtype=np.float16)
        self.far = np.empty((self.capacity, *far_shape), dtype=np.float16)
        self.cand = np.empty((self.capacity, num_slots, num_cand_features), dtype=np.float16)
        self.pair = np.empty((self.capacity, num_slots, num_slots), dtype=np.float16)
        self.numbers = np.empty((self.capacity, num_features), dtype=np.float32)
        self.policy = np.empty((self.capacity, num_slots), dtype=np.float32)
        self.target = np.empty((self.capacity,), dtype=np.float32)
        self.mask = np.empty((self.capacity, num_slots), dtype=np.uint8)
        self.cell = np.empty((self.capacity, num_slots, 2), dtype=np.int32)
        self.stage = np.empty((self.capacity,), dtype=np.int32)

        self.pos = 0
        self.size = 0
        self.total_written = 0
        self.stage_counts = np.zeros((self.num_stages,), dtype=np.int64)

    @property
    def nbytes(self) -> int:
        arrays = (
            self.near,
            self.far,
            self.cand,
            self.pair,
            self.numbers,
            self.policy,
            self.target,
            self.mask,
            self.cell,
            self.stage,
        )
        return sum(a.nbytes for a in arrays)

    def _write_chunk(
        self,
        near: np.ndarray,
        far: np.ndarray,
        cand: np.ndarray,
        pair: np.ndarray,
        numbers: np.ndarray,
        policy: np.ndarray,
        target: np.ndarray,
        mask: np.ndarray,
        cell: np.ndarray,
        stage: np.ndarray | int,
    ) -> None:
        n = int(near.shape[0])
        if n == 0:
            return
        if n > self.capacity:
            offset = n - self.capacity
            near = near[offset:]
            far = far[offset:]
            cand = cand[offset:]
            pair = pair[offset:]
            numbers = numbers[offset:]
            policy = policy[offset:]
            target = target[offset:]
            mask = mask[offset:]
            cell = cell[offset:]
            if isinstance(stage, np.ndarray):
                stage = stage[offset:]
            n = self.capacity

        src_off = 0
        remaining = n
        while remaining > 0:
            space = self.capacity - self.pos
            chunk = min(remaining, space)
            p0 = self.pos
            p1 = p0 + chunk

            if p0 < self.size:
                ov_end = min(p1, self.size)
                old_stages = self.stage[p0:ov_end]
                valid_old = old_stages[(old_stages >= 0) & (old_stages < self.num_stages)]
                if valid_old.size > 0:
                    self.stage_counts -= np.bincount(valid_old, minlength=self.num_stages)

            s0 = src_off
            s1 = s0 + chunk
            self.near[p0:p1] = near[s0:s1]
            self.far[p0:p1] = far[s0:s1]
            self.cand[p0:p1] = cand[s0:s1]
            self.pair[p0:p1] = pair[s0:s1]
            self.numbers[p0:p1] = numbers[s0:s1]
            self.policy[p0:p1] = policy[s0:s1]
            self.target[p0:p1] = target[s0:s1]
            self.mask[p0:p1] = mask[s0:s1]
            self.cell[p0:p1] = cell[s0:s1]
            if isinstance(stage, np.ndarray):
                st_chunk = stage[s0:s1]
                self.stage[p0:p1] = st_chunk
                valid_new = st_chunk[(st_chunk >= 0) & (st_chunk < self.num_stages)]
                if valid_new.size > 0:
                    self.stage_counts += np.bincount(valid_new, minlength=self.num_stages)
            else:
                self.stage[p0:p1] = stage
                if 0 <= stage < self.num_stages:
                    self.stage_counts[stage] += chunk

            self.pos = p1 % self.capacity
            self.size = min(self.capacity, self.size + chunk)
            self.total_written += chunk
            src_off = s1
            remaining -= chunk

    def push_from_pool(
        self,
        pool: PendingSlotPool,
        slot_indices: Sequence[int],
        done_score: int,
        done_stage: int,
    ) -> np.ndarray:
        """Label pending rows with ``(done_score - dec_gold) / dec_scale`` and append them."""
        if not slot_indices:
            return np.empty((0,), dtype=np.float32)
        idx = np.asarray(slot_indices, dtype=np.intp)
        targets = (
            (float(done_score) - pool.gold[idx].astype(np.float32)) / pool.scale[idx]
        ).astype(np.float32, copy=False)
        self._write_chunk(
            near=pool.near[idx],
            far=pool.far[idx],
            cand=pool.cand[idx],
            pair=pool.pair[idx],
            numbers=pool.numbers[idx],
            policy=pool.policy[idx],
            target=targets,
            mask=pool.mask[idx],
            cell=pool.cell[idx],
            stage=int(done_stage),
        )
        return targets

    def push_arrays(
        self,
        near: np.ndarray,
        far: np.ndarray,
        cand: np.ndarray,
        pair: np.ndarray,
        numbers: np.ndarray,
        policy: np.ndarray,
        target: np.ndarray,
        mask: np.ndarray,
        cell: np.ndarray,
        stage: np.ndarray | int,
    ) -> None:
        self._write_chunk(near, far, cand, pair, numbers, policy, target, mask, cell, stage)

    def sample_indices(self, count: int, rng: np.random.Generator) -> np.ndarray:
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty ReplayRing")
        return rng.integers(0, self.size, size=int(count), dtype=np.int64)

    def stage_shares(self) -> list[float]:
        if self.size == 0:
            return [0.0] * self.num_stages
        return [float(c) / float(self.size) for c in self.stage_counts]


@dataclass
class SearchTrainConfig:
    num_games: int = 512
    collect_rows: int = 8192
    reuse: float = 4.0
    minibatch_size: int = 1024
    microbatch_size: int = 256
    lr_start: float = 1e-4
    lr_end: float = 5e-6
    base_lr_mult: float = 0.25
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 1.0
    adam_eps: float = 1e-5
    use_bf16: bool = True
    channels_last: bool = False


class SearchTrainer:
    """Manages pinned-buffer GPU inference for collection and supervised learning on replay rows."""

    def __init__(
        self,
        model: DestNet,
        cfg: SearchTrainConfig,
        device: torch.device,
        optimizer: torch.optim.Adam | None = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.use_bf16 = bool(cfg.use_bf16 and self.is_cuda)
        self.map_dtype = torch.bfloat16 if self.use_bf16 else torch.float32

        if self.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")

        self.model.to(device)
        if cfg.channels_last:
            self.model.to(memory_format=torch.channels_last)

        self._trainable_params = self.model.trainable_parameters()
        self.optimizer = optimizer or torch.optim.Adam(
            self.model.optimizer_param_groups(lr=cfg.lr_start, base_lr_mult=cfg.base_lr_mult),
            eps=cfg.adam_eps,
        )

        b = self.model.base
        n = int(cfg.num_games)
        near_shape = (b.near_channels, b.near_size, b.near_size)
        far_shape = (b.far_channels, b.far_size, b.far_size)
        s = int(model.num_slots)
        cf = int(model.num_cand_features)

        # Reusable pinned host & GPU buffers for collection inference (bf16 cast on GPU).
        self._inf_gpu_near = torch.empty((n, *near_shape), dtype=self.map_dtype, device=device)
        self._inf_gpu_far = torch.empty((n, *far_shape), dtype=self.map_dtype, device=device)
        self._inf_gpu_numbers = torch.empty((n, b.num_features), dtype=torch.float32, device=device)
        self._inf_gpu_mask = torch.empty((n, s), dtype=torch.bool, device=device)
        self._inf_gpu_cand = torch.empty((n, s, cf), dtype=torch.float32, device=device)
        self._inf_gpu_pair = torch.empty((n, s, s), dtype=torch.float32, device=device)
        self._inf_gpu_cell = torch.empty((n, s, 2), dtype=torch.int32, device=device)

        if self.is_cuda:
            self._inf_pin_near = torch.empty((n, *near_shape), dtype=torch.float32, pin_memory=True)
            self._inf_pin_far = torch.empty((n, *far_shape), dtype=torch.float32, pin_memory=True)
            self._inf_pin_numbers = torch.empty(
                (n, b.num_features), dtype=torch.float32, pin_memory=True
            )
            self._inf_pin_mask = torch.empty((n, s), dtype=torch.uint8, pin_memory=True)
            self._inf_pin_cand = torch.empty((n, s, cf), dtype=torch.float32, pin_memory=True)
            self._inf_pin_pair = torch.empty((n, s, s), dtype=torch.float32, pin_memory=True)
            self._inf_pin_cell = torch.empty((n, s, 2), dtype=torch.int32, pin_memory=True)
            self._inf_gpu_near_f32 = torch.empty(
                (n, *near_shape), dtype=torch.float32, device=device
            )
            self._inf_gpu_far_f32 = torch.empty((n, *far_shape), dtype=torch.float32, device=device)
            self._inf_gpu_mask_u8 = torch.empty((n, s), dtype=torch.uint8, device=device)
        else:
            self._inf_pin_near = None

        # Reusable pinned host & GPU buffers for learning microbatches (float16 -> GPU cast).
        mb = max(1, int(cfg.microbatch_size if cfg.microbatch_size > 0 else cfg.minibatch_size))
        self._mb_cap = mb
        self._trn_gpu_near = torch.empty((mb, *near_shape), dtype=self.map_dtype, device=device)
        self._trn_gpu_far = torch.empty((mb, *far_shape), dtype=self.map_dtype, device=device)
        self._trn_gpu_numbers = torch.empty(
            (mb, b.num_features), dtype=torch.float32, device=device
        )
        self._trn_gpu_mask = torch.empty((mb, s), dtype=torch.bool, device=device)
        self._trn_gpu_cand = torch.empty((mb, s, cf), dtype=torch.float32, device=device)
        self._trn_gpu_pair = torch.empty((mb, s, s), dtype=torch.float32, device=device)
        self._trn_gpu_cell = torch.empty((mb, s, 2), dtype=torch.int32, device=device)
        self._trn_gpu_policy = torch.empty((mb, s), dtype=torch.float32, device=device)
        self._trn_gpu_target = torch.empty((mb,), dtype=torch.float32, device=device)

        if self.is_cuda:
            self._trn_pin_near = torch.empty(
                (mb, *near_shape), dtype=torch.float16, pin_memory=True
            )
            self._trn_pin_far = torch.empty((mb, *far_shape), dtype=torch.float16, pin_memory=True)
            self._trn_pin_cand = torch.empty((mb, s, cf), dtype=torch.float16, pin_memory=True)
            self._trn_pin_pair = torch.empty((mb, s, s), dtype=torch.float16, pin_memory=True)
            self._trn_pin_numbers = torch.empty(
                (mb, b.num_features), dtype=torch.float32, pin_memory=True
            )
            self._trn_pin_mask = torch.empty((mb, s), dtype=torch.uint8, pin_memory=True)
            self._trn_pin_cell = torch.empty((mb, s, 2), dtype=torch.int32, pin_memory=True)
            self._trn_pin_policy = torch.empty((mb, s), dtype=torch.float32, pin_memory=True)
            self._trn_pin_target = torch.empty((mb,), dtype=torch.float32, pin_memory=True)

            self._trn_gpu_near_f16 = torch.empty(
                (mb, *near_shape), dtype=torch.float16, device=device
            )
            self._trn_gpu_far_f16 = torch.empty(
                (mb, *far_shape), dtype=torch.float16, device=device
            )
            self._trn_gpu_cand_f16 = torch.empty((mb, s, cf), dtype=torch.float16, device=device)
            self._trn_gpu_pair_f16 = torch.empty((mb, s, s), dtype=torch.float16, device=device)
            self._trn_gpu_mask_u8 = torch.empty((mb, s), dtype=torch.uint8, device=device)
        else:
            self._trn_pin_near = None

        self._prev_logits = np.zeros((n, s), dtype=np.float32)
        self._prev_values = np.zeros((n,), dtype=np.float32)
        self._prev_count = 0

    def reset_pending_eval(self) -> None:
        self._prev_count = 0

    def _sync_if_cuda(self) -> None:
        if self.is_cuda:
            torch.cuda.synchronize(self.device)

    def _forward_model(
        self,
        near: torch.Tensor,
        far: torch.Tensor,
        numbers: torch.Tensor,
        mask: torch.Tensor,
        cand: torch.Tensor,
        pair: torch.Tensor,
        cell: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.channels_last:
            near = near.to(memory_format=torch.channels_last)
            far = far.to(memory_format=torch.channels_last)
        with torch.amp.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16
        ):
            return self.model(near, far, numbers, mask, cand, pair, cell)

    @torch.no_grad()
    def _infer_eval_batch(self, search: DestSearch, eval_c: int) -> tuple[float, float]:
        t_cp0 = time.perf_counter()
        if self.is_cuda and self._inf_pin_near is not None:
            np.copyto(self._inf_pin_near[:eval_c].numpy(), search.eval_near[:eval_c])
            np.copyto(self._inf_pin_far[:eval_c].numpy(), search.eval_far[:eval_c])
            np.copyto(self._inf_pin_numbers[:eval_c].numpy(), search.eval_numbers[:eval_c])
            np.copyto(self._inf_pin_mask[:eval_c].numpy(), search.eval_mask[:eval_c])
            np.copyto(self._inf_pin_cand[:eval_c].numpy(), search.eval_cand[:eval_c])
            np.copyto(self._inf_pin_pair[:eval_c].numpy(), search.eval_pair[:eval_c])
            np.copyto(self._inf_pin_cell[:eval_c].numpy(), search.eval_cell[:eval_c])

            self._inf_gpu_near_f32[:eval_c].copy_(self._inf_pin_near[:eval_c], non_blocking=True)
            self._inf_gpu_far_f32[:eval_c].copy_(self._inf_pin_far[:eval_c], non_blocking=True)
            self._inf_gpu_near[:eval_c].copy_(self._inf_gpu_near_f32[:eval_c])
            self._inf_gpu_far[:eval_c].copy_(self._inf_gpu_far_f32[:eval_c])
            self._inf_gpu_numbers[:eval_c].copy_(self._inf_pin_numbers[:eval_c], non_blocking=True)
            self._inf_gpu_mask_u8[:eval_c].copy_(self._inf_pin_mask[:eval_c], non_blocking=True)
            self._inf_gpu_mask[:eval_c].copy_(self._inf_gpu_mask_u8[:eval_c].bool())
            self._inf_gpu_cand[:eval_c].copy_(self._inf_pin_cand[:eval_c], non_blocking=True)
            self._inf_gpu_pair[:eval_c].copy_(self._inf_pin_pair[:eval_c], non_blocking=True)
            self._inf_gpu_cell[:eval_c].copy_(self._inf_pin_cell[:eval_c], non_blocking=True)
        else:
            self._inf_gpu_near[:eval_c].copy_(torch.from_numpy(search.eval_near[:eval_c]))
            self._inf_gpu_far[:eval_c].copy_(torch.from_numpy(search.eval_far[:eval_c]))
            self._inf_gpu_numbers[:eval_c].copy_(torch.from_numpy(search.eval_numbers[:eval_c]))
            self._inf_gpu_mask[:eval_c].copy_(torch.from_numpy(search.eval_mask[:eval_c]).bool())
            self._inf_gpu_cand[:eval_c].copy_(torch.from_numpy(search.eval_cand[:eval_c]))
            self._inf_gpu_pair[:eval_c].copy_(torch.from_numpy(search.eval_pair[:eval_c]))
            self._inf_gpu_cell[:eval_c].copy_(torch.from_numpy(search.eval_cell[:eval_c]))
        t_copy = time.perf_counter() - t_cp0

        t_inf0 = time.perf_counter()
        logits_t, val_t = self._forward_model(
            self._inf_gpu_near[:eval_c],
            self._inf_gpu_far[:eval_c],
            self._inf_gpu_numbers[:eval_c],
            self._inf_gpu_mask[:eval_c],
            self._inf_gpu_cand[:eval_c],
            self._inf_gpu_pair[:eval_c],
            self._inf_gpu_cell[:eval_c],
        )
        np.copyto(self._prev_logits[:eval_c], logits_t.float().cpu().numpy())
        np.copyto(self._prev_values[:eval_c], val_t.float().cpu().numpy())
        self._prev_count = eval_c
        t_inf = time.perf_counter() - t_inf0
        return t_copy, t_inf

    @torch.no_grad()
    def collect(
        self,
        search: DestSearch,
        pool: PendingSlotPool,
        ring: ReplayRing,
        pending_by_game: list[list[int]],
        target_new_rows: int,
        tracker: DestEpisodeTracker | None = None,
    ) -> dict[str, float]:
        """Advance search until at least ``target_new_rows`` labelled decisions enter ``ring``."""
        self.model.eval()
        t_env = 0.0
        t_inf = 0.0
        t_copy = 0.0
        new_rows = 0
        episodes_finished = 0
        units_bought_sum = 0
        time_units_sum = 0
        health_units_sum = 0
        gold_spent_sum = 0
        bought_episodes = 0
        net_evals_start = search.total_net_evals
        raw_decs_start = search.total_decisions

        while new_rows < target_new_rows:
            t0 = time.perf_counter()
            if self._prev_count > 0:
                eval_c, done_c, dec_c = search.advance(
                    self._prev_count, self._prev_logits, self._prev_values
                )
            else:
                eval_c, done_c, dec_c = search.advance(0, None, None)
            t_env += time.perf_counter() - t0

            t1 = time.perf_counter()
            if dec_c > 0:
                slots = pool.push_search_batch(search, dec_c)
                gids = search.dec_game_ids[:dec_c]
                for r in range(dec_c):
                    pending_by_game[int(gids[r])].append(slots[r])

            if done_c > 0:
                gids = search.done_game_ids[:done_c]
                scores = search.done_score[:done_c]
                statuses = search.done_status[:done_c]
                moves = search.done_moves[:done_c]
                ep_decs = search.done_decisions[:done_c]
                stages = search.done_stage[:done_c]
                t_bought = search.done_time_units_bought[:done_c]
                h_bought = search.done_health_units_bought[:done_c]
                g_spent = search.done_gold_spent[:done_c]
                for r in range(done_c):
                    gid = int(gids[r])
                    plist = pending_by_game[gid]
                    expected = int(ep_decs[r])
                    if len(plist) != expected:
                        raise RuntimeError(
                            f"Game {gid}: pending row count ({len(plist)}) != "
                            f"done_decisions ({expected})"
                        )
                    st = int(stages[r])
                    sc = int(scores[r])
                    tb = int(t_bought[r])
                    hb = int(h_bought[r])
                    gs = int(g_spent[r])
                    time_units_sum += tb
                    health_units_sum += hb
                    units_bought_sum += tb + hb
                    gold_spent_sum += gs
                    if tb + hb > 0:
                        bought_episodes += 1
                    ring.push_from_pool(pool, plist, done_score=sc, done_stage=st)
                    pool.free_many(plist)
                    pending_by_game[gid] = []
                    new_rows += expected
                    episodes_finished += 1
                    if tracker is not None:
                        tracker.record(st, sc, int(statuses[r]), int(moves[r]), expected)
            t_copy += time.perf_counter() - t1

            if eval_c > 0:
                dt_copy, dt_inf = self._infer_eval_batch(search, eval_c)
                t_copy += dt_copy
                t_inf += dt_inf
            else:
                self._prev_count = 0

        delta_evals = search.total_net_evals - net_evals_start
        delta_raw_decs = search.total_decisions - raw_decs_start
        evals_per_dec = (
            float(delta_evals) / float(delta_raw_decs) if delta_raw_decs > 0 else 0.0
        )
        ep_denom = max(1, episodes_finished)
        return {
            "new_rows": float(new_rows),
            "episodes_finished": float(episodes_finished),
            "units_bought": float(units_bought_sum) / ep_denom if episodes_finished > 0 else 0.0,
            "time_units_bought": float(time_units_sum) / ep_denom if episodes_finished > 0 else 0.0,
            "health_units_bought": float(health_units_sum) / ep_denom if episodes_finished > 0 else 0.0,
            "gold_spent": float(gold_spent_sum) / ep_denom if episodes_finished > 0 else 0.0,
            "bought_share": float(bought_episodes) / ep_denom if episodes_finished > 0 else 0.0,
            "t_env": t_env,
            "t_inf": t_inf,
            "t_copy": t_copy,
            "evals_per_dec": evals_per_dec,
            "raw_decs": float(delta_raw_decs),
            "net_evals": float(delta_evals),
        }

    def _upload_microbatch(
        self, ring: ReplayRing, idx: np.ndarray
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        m = int(idx.shape[0])
        if self.is_cuda and self._trn_pin_near is not None:
            np.copyto(self._trn_pin_near[:m].numpy(), ring.near[idx])
            np.copyto(self._trn_pin_far[:m].numpy(), ring.far[idx])
            np.copyto(self._trn_pin_cand[:m].numpy(), ring.cand[idx])
            np.copyto(self._trn_pin_pair[:m].numpy(), ring.pair[idx])
            np.copyto(self._trn_pin_numbers[:m].numpy(), ring.numbers[idx])
            np.copyto(self._trn_pin_mask[:m].numpy(), ring.mask[idx])
            np.copyto(self._trn_pin_cell[:m].numpy(), ring.cell[idx])
            np.copyto(self._trn_pin_policy[:m].numpy(), ring.policy[idx])
            np.copyto(self._trn_pin_target[:m].numpy(), ring.target[idx])

            self._trn_gpu_near_f16[:m].copy_(self._trn_pin_near[:m], non_blocking=True)
            self._trn_gpu_far_f16[:m].copy_(self._trn_pin_far[:m], non_blocking=True)
            self._trn_gpu_cand_f16[:m].copy_(self._trn_pin_cand[:m], non_blocking=True)
            self._trn_gpu_pair_f16[:m].copy_(self._trn_pin_pair[:m], non_blocking=True)
            self._trn_gpu_near[:m].copy_(self._trn_gpu_near_f16[:m])
            self._trn_gpu_far[:m].copy_(self._trn_gpu_far_f16[:m])
            self._trn_gpu_cand[:m].copy_(self._trn_gpu_cand_f16[:m])
            self._trn_gpu_pair[:m].copy_(self._trn_gpu_pair_f16[:m])
            self._trn_gpu_numbers[:m].copy_(self._trn_pin_numbers[:m], non_blocking=True)
            self._trn_gpu_mask_u8[:m].copy_(self._trn_pin_mask[:m], non_blocking=True)
            self._trn_gpu_mask[:m].copy_(self._trn_gpu_mask_u8[:m].bool())
            self._trn_gpu_cell[:m].copy_(self._trn_pin_cell[:m], non_blocking=True)
            self._trn_gpu_policy[:m].copy_(self._trn_pin_policy[:m], non_blocking=True)
            self._trn_gpu_target[:m].copy_(self._trn_pin_target[:m], non_blocking=True)
        else:
            self._trn_gpu_near[:m].copy_(torch.from_numpy(ring.near[idx]))
            self._trn_gpu_far[:m].copy_(torch.from_numpy(ring.far[idx]))
            self._trn_gpu_cand[:m].copy_(torch.from_numpy(ring.cand[idx]))
            self._trn_gpu_pair[:m].copy_(torch.from_numpy(ring.pair[idx]))
            self._trn_gpu_numbers[:m].copy_(torch.from_numpy(ring.numbers[idx]))
            self._trn_gpu_mask[:m].copy_(torch.from_numpy(ring.mask[idx]).bool())
            self._trn_gpu_cell[:m].copy_(torch.from_numpy(ring.cell[idx]))
            self._trn_gpu_policy[:m].copy_(torch.from_numpy(ring.policy[idx]))
            self._trn_gpu_target[:m].copy_(torch.from_numpy(ring.target[idx]))

        return (
            self._trn_gpu_near[:m],
            self._trn_gpu_far[:m],
            self._trn_gpu_numbers[:m],
            self._trn_gpu_mask[:m],
            self._trn_gpu_cand[:m],
            self._trn_gpu_pair[:m],
            self._trn_gpu_cell[:m],
            self._trn_gpu_policy[:m],
            self._trn_gpu_target[:m],
        )

    def learn(
        self,
        ring: ReplayRing,
        draw_count: int,
        lr: float,
        rng: np.random.Generator,
    ) -> dict[str, float]:
        """Draw ``draw_count`` rows uniformly from ``ring`` and run supervised updates."""
        self.model.train()
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr * pg.get("lr_mult", 1.0)

        indices = ring.sample_indices(draw_count, rng)
        n_total = int(indices.shape[0])
        mb_size = min(max(1, int(self.cfg.minibatch_size)), n_total)
        micro_cfg = (
            int(self.cfg.microbatch_size) if self.cfg.microbatch_size > 0 else mb_size
        )
        micro_size = min(micro_cfg, mb_size, self._mb_cap)

        all_targets_t = np.empty((n_total,), dtype=np.float32)
        all_preds_t = np.empty((n_total,), dtype=np.float32)

        sum_ce = 0.0
        sum_vf = 0.0
        sum_ent = 0.0
        sum_kl = 0.0
        sum_total = 0.0
        sum_gnorm = 0.0
        sum_copy = 0.0
        updates = 0
        offset = 0

        self._sync_if_cuda()
        t0 = time.perf_counter()

        for start in range(0, n_total, mb_size):
            mb_idx = indices[start : start + mb_size]
            mb_n = int(mb_idx.shape[0])

            self.optimizer.zero_grad(set_to_none=True)
            mb_ce = 0.0
            mb_vf = 0.0
            mb_ent = 0.0
            mb_kl = 0.0
            mb_loss = 0.0

            for m_start in range(0, mb_n, micro_size):
                m_end = min(m_start + micro_size, mb_n)
                m_idx = mb_idx[m_start:m_end]
                m_n = m_end - m_start
                weight = m_n / mb_n

                tc0 = time.perf_counter()
                near, far, numbers, mask, cand, pair, cell, policy, target = (
                    self._upload_microbatch(ring, m_idx)
                )
                sum_copy += time.perf_counter() - tc0

                logits, value = self._forward_model(near, far, numbers, mask, cand, pair, cell)
                log_probs = masked_log_probs(logits, mask)
                safe_lp = torch.where(mask, log_probs, torch.zeros_like(log_probs))
                ce_loss = -(policy * safe_lp).sum(dim=-1).mean()
                vf_loss = F.mse_loss(value.float(), target)
                probs = log_probs.exp()
                entropy = -(probs * safe_lp).sum(dim=-1).mean()

                with torch.no_grad():
                    safe_target_log = torch.where(
                        policy > 0.0,
                        policy.clamp_min(1e-12).log(),
                        torch.zeros_like(policy),
                    )
                    kl = (policy * (safe_target_log - safe_lp)).sum(dim=-1).mean()
                    all_preds_t[offset : offset + m_n] = value.float().cpu().numpy()
                    all_targets_t[offset : offset + m_n] = target.cpu().numpy()
                    offset += m_n

                loss = ce_loss + self.cfg.vf_coef * vf_loss - self.cfg.ent_coef * entropy
                (loss * weight).backward()

                mb_ce += float(ce_loss.item()) * weight
                mb_vf += float(vf_loss.item()) * weight
                mb_ent += float(entropy.item()) * weight
                mb_kl += float(kl.item()) * weight
                mb_loss += float(loss.item()) * weight

            grad_norm = nn.utils.clip_grad_norm_(self._trainable_params, self.cfg.max_grad_norm)
            self.optimizer.step()

            sum_ce += mb_ce
            sum_vf += mb_vf
            sum_ent += mb_ent
            sum_kl += mb_kl
            sum_total += mb_loss
            sum_gnorm += float(grad_norm.item())
            updates += 1

        self._sync_if_cuda()
        t_upd_total = time.perf_counter() - t0
        denom = max(1, updates)
        y_var = float(np.var(all_targets_t))
        if y_var > 1e-12:
            explained_var = 1.0 - float(np.var(all_targets_t - all_preds_t)) / (y_var + 1e-8)
        else:
            explained_var = 0.0

        return {
            "t_upd": max(0.0, t_upd_total - sum_copy),
            "t_copy": sum_copy,
            "drawn_rows": float(n_total),
            "policy_loss": sum_ce / denom,
            "value_loss": sum_vf / denom,
            "entropy": sum_ent / denom,
            "kl": sum_kl / denom,
            "loss": sum_total / denom,
            "grad_norm": sum_gnorm / denom,
            "explained_var": explained_var,
        }


def compute_progress(
    decisions: int, total_decisions: int, elapsed_sec: float, max_seconds: float
) -> float:
    p_dec = float(decisions) / float(max(1, total_decisions))
    p_time = (float(elapsed_sec) / float(max_seconds)) if max_seconds > 0.0 else 0.0
    return max(0.0, min(1.0, max(p_dec, p_time)))


def build_log_fieldnames() -> list[str]:
    fields = [
        "iter",
        "decisions",
        "new_rows",
        "drawn_rows",
        "learned",
        "wall_sec",
        "elapsed_sec",
        "dps",
        "t_env",
        "t_inf",
        "t_copy",
        "t_upd",
        "episodes",
        "evals_per_dec",
        "lr",
        "base_lr",
        "loss",
        "policy_loss",
        "value_loss",
        "entropy",
        "kl",
        "explained_var",
        "grad_norm",
        "window_size",
        "window_cap",
        "pending_used",
        "units_bought",
        "time_units_bought",
        "health_units_bought",
        "gold_spent",
        "bought_share",
    ]
    for s in BASE_STAGE_NAMES:
        fields.append(f"win_share_{s}")
    for s in BASE_STAGE_NAMES:
        fields.append(f"share_{s}")
    for s in BASE_STAGE_NAMES:
        fields.append(f"score_{s}")
    for s in BASE_STAGE_NAMES:
        fields.append(f"esc_{s}")
    return fields


def make_search_checkpoint_payload(
    model: DestNet,
    optimizer: torch.optim.Optimizer,
    decisions: int,
    iteration: int,
    best_score: float,
    args_dict: dict[str, Any],
    tracker: DestEpisodeTracker,
    next_eval_step: int,
    elapsed_sec: float,
) -> dict[str, Any]:
    payload = make_checkpoint_payload(
        model=model,
        optimizer=optimizer,
        step=decisions,
        iteration=iteration,
        best_score=best_score,
        args_dict=args_dict,
        tracker=tracker,
        next_eval_step=next_eval_step,
    )
    payload["elapsed_sec"] = float(elapsed_sec)
    payload["decisions"] = int(decisions)
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train DestNet with expert iteration using DestSearch."
    )
    p.add_argument(
        "--init",
        type=str,
        default=DEFAULT_INIT_CKPT,
        help="Initial DestNet checkpoint path (default: runs/dest/step2_dest.pt)",
    )
    p.add_argument("--name", type=str, default=None, help="Run name under runs/<name>")
    p.add_argument("--run-dir", type=str, default=None, help="Explicit run output directory")
    p.add_argument("--resume", action="store_true", help="Resume from <run-dir>/last.pt")

    p.add_argument("--total-decisions", type=int, default=6_000_000)
    p.add_argument("--max-seconds", type=float, default=0.0, help="Optional wall-clock limit (s)")
    p.add_argument("--collect", type=int, default=8192, help="New labelled rows per iteration")
    p.add_argument("--reuse", type=float, default=4.0, help="Replay draws = reuse * new_rows")
    p.add_argument("--window", type=int, default=100_000, help="Replay ring capacity")
    p.add_argument("--min-window", type=int, default=20_000, help="Min ring fill before learning")
    p.add_argument("--pending", type=int, default=40_000, help="Pending slot pool capacity")

    p.add_argument("--minibatch-size", type=int, default=1024)
    p.add_argument("--microbatch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-end", type=float, default=5e-6)
    p.add_argument("--base-lr-mult", type=float, default=0.25)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--adam-eps", type=float, default=1e-5)

    p.add_argument("--sims", type=int, default=32)
    p.add_argument("--top", type=int, default=16)
    p.add_argument("--leaf", choices=["value", "playout"], default="value")
    p.add_argument("--backup", choices=["mean", "max"], default="mean")
    p.add_argument("--gumbel", type=float, default=1.0)
    p.add_argument("--num-games", type=int, default=512)
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--max-nodes", type=int, default=4096)

    p.add_argument(
        "--stage-weights",
        type=float,
        nargs=dest_env.BASE_STAGE_COUNT,
        default=[0.1, 0.1, 0.2, 0.3, 0.3],
        help="Fixed weights for (tiny small medium large full)",
    )
    p.add_argument(
        "--vary-conditions",
        action="store_true",
        help="Give each training dungeon its own time limit and danger",
    )
    p.add_argument(
        "--shop-fraction",
        type=float,
        default=0.0,
        help="Probability of enabling shops on each training episode (default: 0.0)",
    )
    p.add_argument(
        "--eval-stages",
        nargs="+",
        default=list(BASE_STAGE_NAMES),
        choices=list(dest_env.STAGE_NAMES),
        help="Stages to run during quick evaluation (default: 5 base stages)",
    )
    p.add_argument("--eval-every", type=int, default=250_000, help="Quick eval interval (decisions)")
    p.add_argument("--eval-seed-start", type=int, default=10_000, help="First seed for quick eval")
    p.add_argument("--eval-at-start", action="store_true", help="Run a quick eval before training")
    p.add_argument("--save-every-sec", type=float, default=180.0, help="Save last.pt interval (s)")

    p.add_argument("--seed", type=int, default=1)
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--no-bf16", action="store_true", help="Disable bf16 autocast")
    p.add_argument("--channels-last", action="store_true", help="Use channels_last memory format")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.min_window > args.window:
        raise ValueError(f"--min-window ({args.min_window}) cannot exceed --window ({args.window})")
    if not (0.0 <= args.shop_fraction <= 1.0):
        raise ValueError(f"--shop-fraction must be in [0, 1], got {args.shop_fraction}")

    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        name = args.name or datetime.now().strftime("search_train_%Y%m%d_%H%M%S")
        run_dir = REPO_ROOT / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)

    last_ckpt_path = run_dir / "last.pt"
    best_ckpt_path = run_dir / "best.pt"
    log_csv_path = run_dir / "log.csv"
    eval_csv_path = run_dir / "eval.csv"

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    stop_requested = False

    def _handle_sigint(signum: int, frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print("\nInterrupt received; finishing current iteration and saving...", flush=True)

    signal.signal(signal.SIGINT, _handle_sigint)

    ckpt: dict[str, Any] | None = None
    if args.resume:
        if not last_ckpt_path.is_file():
            raise FileNotFoundError(f"Cannot resume: {last_ckpt_path} does not exist")
        ckpt = load_checkpoint(last_ckpt_path, device="cpu")
        print(
            f"Resuming from {last_ckpt_path} at decisions={ckpt['step']:,} "
            f"(iter {ckpt['iter']}, elapsed={ckpt.get('elapsed_sec', 0.0):.1f}s)",
            flush=True,
        )

    set_global_seeds(args.seed)

    if ckpt is not None:
        model = build_dest_model_from_checkpoint(
            ckpt, device=torch.device("cpu"), channels_last=False, allow_grow=False
        )
    else:
        init_path = Path(args.init)
        if not init_path.is_file():
            init_path = REPO_ROOT / args.init
        if not init_path.is_file():
            raise FileNotFoundError(f"Initial checkpoint not found: {args.init}")
        init_ckpt = load_checkpoint(init_path, device="cpu")
        model = build_dest_model_from_checkpoint(
            init_ckpt, device=torch.device("cpu"), channels_last=False, allow_grow=True
        )
        print(f"Loaded initial model from {init_path}", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_cfg = SearchTrainConfig(
        num_games=args.num_games,
        collect_rows=args.collect,
        reuse=args.reuse,
        minibatch_size=args.minibatch_size,
        microbatch_size=args.microbatch_size,
        lr_start=args.lr,
        lr_end=args.lr_end,
        base_lr_mult=args.base_lr_mult,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm,
        adam_eps=args.adam_eps,
        use_bf16=not args.no_bf16,
        channels_last=args.channels_last,
    )
    trainer = SearchTrainer(model=model, cfg=train_cfg, device=device)
    tracker = DestEpisodeTracker(num_stages=dest_env.BASE_STAGE_COUNT, window_per_stage=200)

    total_decisions = 0
    iteration = 0
    best_score = -float("inf")
    prior_elapsed = 0.0
    next_eval_step = args.eval_every if args.eval_every > 0 else args.total_decisions + 1

    if ckpt is not None:
        trainer.optimizer.load_state_dict(ckpt["optimizer"])
        total_decisions = int(ckpt.get("decisions", ckpt["step"]))
        iteration = int(ckpt["iter"])
        best_score = float(ckpt.get("best_score", -float("inf")))
        prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
        next_eval_step = int(
            ckpt.get(
                "next_eval_step",
                total_decisions + args.eval_every if args.eval_every > 0 else args.total_decisions + 1,
            )
        )
        tracker.load_state_dict(ckpt.get("tracker"))
        if "rng" in ckpt:
            set_rng_state(ckpt["rng"])

    sample_rng = np.random.default_rng(args.seed + (total_decisions if args.resume else 0) + 17)

    ring = ReplayRing(capacity=args.window, num_stages=dest_env.BASE_STAGE_COUNT)
    pool = PendingSlotPool(capacity=args.pending)
    ring_gib = ring.nbytes / (1024**3)
    pool_gib = pool.nbytes / (1024**3)

    args_dict = vars(args).copy()
    trainable_count = sum(p.numel() for p in model.trainable_parameters())
    total_count = sum(p.numel() for p in model.parameters())
    meta = {
        "args": args_dict,
        "git_commit": _git_commit(),
        "model_config": model.config_dict(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "replay_window_gib": round(ring_gib, 3),
        "pending_pool_gib": round(pool_gib, 3),
        "param_count": total_count,
        "trainable_param_count": trainable_count,
    }
    cfg_path = run_dir / ("config_resume.json" if args.resume else "config.json")
    cfg_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"Run dir: {run_dir} | params: {total_count:,} (trainable: {trainable_count:,}) | "
        f"replay window: {args.window:,} rows ({ring_gib:.2f} GiB) | "
        f"pending pool: {args.pending:,} rows ({pool_gib:.2f} GiB) | "
        f"device: {device} | bf16: {trainer.use_bf16} | weights: {args.stage_weights} | "
        f"search: sims={args.sims} top={args.top} leaf={args.leaf} backup={args.backup} "
        f"gumbel={args.gumbel} games={args.num_games} threads={args.num_threads} "
        f"max_nodes={args.max_nodes}",
        flush=True,
    )

    search_seed = args.seed + (total_decisions if args.resume else 0)
    search_cfg = SearchConfig(
        sims=args.sims,
        top_m=args.top,
        leaf=args.leaf,
        backup=args.backup,
        gumbel_scale=args.gumbel,
        max_nodes=args.max_nodes,
        seed=search_seed,
        vary_conditions=args.vary_conditions,
    )

    log_fields = build_log_fieldnames()
    eval_fields = build_eval_fieldnames(args.eval_stages)
    log_file, log_writer = _open_csv_append(log_csv_path, log_fields)
    eval_file, eval_writer = _open_csv_append(eval_csv_path, eval_fields)

    session_start = time.perf_counter()
    last_save_time = session_start

    def _elapsed() -> float:
        return prior_elapsed + (time.perf_counter() - session_start)

    def _save_last() -> None:
        nonlocal last_save_time
        payload = make_search_checkpoint_payload(
            model=model,
            optimizer=trainer.optimizer,
            decisions=total_decisions,
            iteration=iteration,
            best_score=best_score,
            args_dict=args_dict,
            tracker=tracker,
            next_eval_step=next_eval_step,
            elapsed_sec=_elapsed(),
        )
        atomic_torch_save(payload, last_ckpt_path)
        last_save_time = time.perf_counter()

    def _maybe_update_best(mean_ratio: float) -> None:
        nonlocal best_score
        if not math.isnan(mean_ratio) and mean_ratio > best_score:
            best_score = mean_ratio
            payload = make_search_checkpoint_payload(
                model=model,
                optimizer=trainer.optimizer,
                decisions=total_decisions,
                iteration=iteration,
                best_score=best_score,
                args_dict=args_dict,
                tracker=tracker,
                next_eval_step=next_eval_step,
                elapsed_sec=_elapsed(),
            )
            atomic_torch_save(payload, best_ckpt_path)
            print(f"  -> new best.pt (mean_ratio={best_score:.4f})", flush=True)

    sum_t_env = 0.0
    sum_t_inf = 0.0
    sum_t_copy = 0.0
    sum_t_upd = 0.0
    sum_new_rows = 0
    iters_run = 0
    learn_iters = 0

    try:
        with DestSearch.train(
            num_games=args.num_games,
            config=search_cfg,
            num_threads=args.num_threads,
            stage_weights=args.stage_weights,
        ) as search:
            if args.shop_fraction > 0.0:
                search.set_shop_fraction(args.shop_fraction)
            search.reset()
            trainer.reset_pending_eval()
            pending_by_game: list[list[int]] = [[] for _ in range(args.num_games)]

            if args.eval_at_start and not args.resume:
                mean_ratio, _ = run_quick_eval(
                    model=model,
                    stages=args.eval_stages,
                    seed_start=args.eval_seed_start,
                    device=device,
                    use_bf16=trainer.use_bf16,
                    channels_last=args.channels_last,
                    num_threads=args.num_threads,
                    step=total_decisions,
                    iteration=iteration,
                    wall_sec=_elapsed(),
                    eval_writer=eval_writer,
                    eval_file=eval_file,
                )
                _maybe_update_best(mean_ratio)

            while total_decisions < args.total_decisions and not stop_requested:
                elapsed_now = _elapsed()
                if args.max_seconds > 0 and elapsed_now >= args.max_seconds:
                    print(
                        f"Reached --max-seconds={args.max_seconds:.1f} "
                        f"(elapsed={elapsed_now:.1f}s); stopping cleanly.",
                        flush=True,
                    )
                    break

                progress = compute_progress(
                    total_decisions, args.total_decisions, elapsed_now, args.max_seconds
                )
                lr = linear_schedule(args.lr, args.lr_end, progress)
                base_lr = lr * args.base_lr_mult

                iter_t0 = time.perf_counter()
                col_stats = trainer.collect(
                    search=search,
                    pool=pool,
                    ring=ring,
                    pending_by_game=pending_by_game,
                    target_new_rows=args.collect,
                    tracker=tracker,
                )
                new_rows = int(col_stats["new_rows"])

                learned = False
                upd_stats: dict[str, float] | None = None
                t_copy = col_stats["t_copy"]
                t_upd = 0.0
                if ring.size >= args.min_window:
                    draw_count = max(1, int(round(args.reuse * new_rows)))
                    upd_stats = trainer.learn(
                        ring=ring, draw_count=draw_count, lr=lr, rng=sample_rng
                    )
                    t_copy += upd_stats["t_copy"]
                    t_upd = upd_stats["t_upd"]
                    learned = True

                    for k in ("loss", "policy_loss", "value_loss", "kl"):
                        if not math.isfinite(upd_stats[k]):
                            _save_last()
                            raise FloatingPointError(
                                f"Non-finite {k}={upd_stats[k]} at decisions={total_decisions}"
                            )
                iter_dt = time.perf_counter() - iter_t0

                sum_t_env += col_stats["t_env"]
                sum_t_inf += col_stats["t_inf"]
                sum_t_copy += t_copy
                sum_t_upd += t_upd
                sum_new_rows += new_rows
                iters_run += 1
                if learned:
                    learn_iters += 1

                total_decisions += new_rows
                iteration += 1
                dps = new_rows / max(1e-9, iter_dt)
                wall_sec = time.perf_counter() - session_start
                elapsed_after = _elapsed()
                win_shares = ring.stage_shares()
                ep_shares = tracker.stage_decision_shares()

                row: dict[str, Any] = {
                    "iter": iteration,
                    "decisions": total_decisions,
                    "new_rows": new_rows,
                    "drawn_rows": int(upd_stats["drawn_rows"]) if upd_stats else 0,
                    "learned": int(learned),
                    "wall_sec": f"{wall_sec:.2f}",
                    "elapsed_sec": f"{elapsed_after:.2f}",
                    "dps": f"{dps:.0f}",
                    "t_env": f"{col_stats['t_env']:.3f}",
                    "t_inf": f"{col_stats['t_inf']:.3f}",
                    "t_copy": f"{t_copy:.3f}",
                    "t_upd": f"{t_upd:.3f}",
                    "episodes": int(col_stats["episodes_finished"]),
                    "evals_per_dec": f"{col_stats['evals_per_dec']:.2f}",
                    "lr": f"{lr:.6g}",
                    "base_lr": f"{base_lr:.6g}",
                    "loss": f"{upd_stats['loss']:.5f}" if upd_stats else "",
                    "policy_loss": f"{upd_stats['policy_loss']:.5f}" if upd_stats else "",
                    "value_loss": f"{upd_stats['value_loss']:.5f}" if upd_stats else "",
                    "entropy": f"{upd_stats['entropy']:.5f}" if upd_stats else "",
                    "kl": f"{upd_stats['kl']:.5f}" if upd_stats else "",
                    "explained_var": f"{upd_stats['explained_var']:.4f}" if upd_stats else "",
                    "grad_norm": f"{upd_stats['grad_norm']:.4f}" if upd_stats else "",
                    "window_size": ring.size,
                    "window_cap": ring.capacity,
                    "pending_used": pool.used,
                    "units_bought": f"{col_stats['units_bought']:.3f}",
                    "time_units_bought": f"{col_stats['time_units_bought']:.3f}",
                    "health_units_bought": f"{col_stats['health_units_bought']:.3f}",
                    "gold_spent": f"{col_stats['gold_spent']:.2f}",
                    "bought_share": f"{col_stats['bought_share']:.3f}",
                }
                for i, s in enumerate(BASE_STAGE_NAMES):
                    row[f"win_share_{s}"] = f"{win_shares[i]:.3f}"
                    row[f"share_{s}"] = f"{ep_shares[i]:.3f}"
                    row[f"score_{s}"] = _fmt_float(tracker.stage_mean_score(i), ".2f")
                    row[f"esc_{s}"] = _fmt_float(tracker.stage_escape_rate(i), ".3f")
                log_writer.writerow(row)
                log_file.flush()

                win_share_txt = "/".join(f"{w*100:.0f}" for w in win_shares)
                active_parts = []
                for i, s in enumerate(BASE_STAGE_NAMES):
                    sc = tracker.stage_mean_score(i)
                    es = tracker.stage_escape_rate(i)
                    if sc is not None:
                        active_parts.append(f"{s}:{sc:.1f}({es*100:.0f}%)")
                if upd_stats is not None:
                    loss_txt = (
                        f"ce {upd_stats['policy_loss']:.3f} vf {upd_stats['value_loss']:.3f} "
                        f"kl {upd_stats['kl']:.4f} ev {upd_stats['explained_var']:.3f} "
                        f"gn {upd_stats['grad_norm']:.2f}"
                    )
                else:
                    loss_txt = f"[warmup {ring.size:,}/{args.min_window:,}]"
                buy_txt = ""
                if args.shop_fraction > 0.0:
                    buy_txt = (
                        f" | buy {col_stats['units_bought']:.2f}"
                        f"({col_stats['bought_share']*100:.0f}%)"
                    )
                print(
                    f"it {iteration:4d} | {total_decisions:9,d} (+{new_rows:5d}) | {dps:6,.0f} dps "
                    f"(env {col_stats['t_env']:.2f} inf {col_stats['t_inf']:.2f} "
                    f"cp {t_copy:.2f} upd {t_upd:.2f} e/d {col_stats['evals_per_dec']:.1f}) | "
                    f"{loss_txt} | lr {lr:.2e} win {ring.size:,}/{ring.capacity:,} "
                    f"w[{win_share_txt}]{buy_txt} | {' '.join(active_parts)}",
                    flush=True,
                )

                if args.eval_every > 0 and total_decisions >= next_eval_step:
                    while next_eval_step <= total_decisions:
                        next_eval_step += args.eval_every
                    mean_ratio, _ = run_quick_eval(
                        model=model,
                        stages=args.eval_stages,
                        seed_start=args.eval_seed_start,
                        device=device,
                        use_bf16=trainer.use_bf16,
                        channels_last=args.channels_last,
                        num_threads=args.num_threads,
                        step=total_decisions,
                        iteration=iteration,
                        wall_sec=_elapsed(),
                        eval_writer=eval_writer,
                        eval_file=eval_file,
                    )
                    _maybe_update_best(mean_ratio)
                    _save_last()
                elif time.perf_counter() - last_save_time >= args.save_every_sec:
                    _save_last()

                if args.max_seconds > 0 and _elapsed() >= args.max_seconds:
                    print(
                        f"Reached --max-seconds={args.max_seconds:.1f} "
                        f"(elapsed={_elapsed():.1f}s); stopping cleanly.",
                        flush=True,
                    )
                    break

        _save_last()
        peak_mib = (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            if device.type == "cuda"
            else 0.0
        )
        total_t = sum_t_env + sum_t_inf + sum_t_copy + sum_t_upd
        if iters_run > 0:
            print(
                f"Summary: {iters_run} iters ({learn_iters} learn), {sum_new_rows:,} decisions | "
                f"avg/iter env={sum_t_env/iters_run:.2f}s inf={sum_t_inf/iters_run:.2f}s "
                f"cp={sum_t_copy/iters_run:.2f}s upd={sum_t_upd/iters_run:.2f}s | "
                f"overall={sum_new_rows / max(1e-9, total_t):,.0f} dps | "
                f"elapsed={_elapsed():.1f}s | peak GPU mem={peak_mib:.1f} MiB",
                flush=True,
            )
        print(f"Saved checkpoint to {last_ckpt_path} at decisions={total_decisions:,}", flush=True)
    finally:
        log_file.close()
        eval_file.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
