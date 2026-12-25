"""PPO training CLI for destination choice (DestNet + DestEnv)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import signal
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import dest_env
from dest_model import DEFAULT_BASE_CKPT, DestNet
from evaluate import QUICK_EVAL_COUNTS
from evaluate_dest import evaluate_dest_stages
from model import masked_log_probs
from ppo import (
    BASE_STAGE_NAMES,
    REWARD_SCALE_INDEX,
    REWARD_SCALE_UNIT,
    atomic_torch_save,
    compute_gae,
    get_rng_state,
    linear_schedule,
    load_checkpoint,
    set_global_seeds,
    set_rng_state,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def _fmt_float(val: float | None, fmt: str = ".2f") -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return format(val, fmt)


@dataclass
class DestPPOConfig:
    num_envs: int = 512
    num_steps: int = 32  # decisions per rollout
    epochs: int = 3
    minibatch_size: int = 2048
    microbatch_size: int = 256
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    lr_start: float = 2e-4
    lr_end: float = 1e-5
    base_lr_mult: float = 0.25
    ent_start: float = 0.005
    ent_end: float = 0.0005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    adam_eps: float = 1e-5
    use_bf16: bool = True
    channels_last: bool = False
    reward_scale_unit: float = REWARD_SCALE_UNIT
    reward_scale_index: int = REWARD_SCALE_INDEX


class DestRolloutBuffer:
    """On-GPU rollout buffer for DestEnv (near/far in bf16/fp16, cand/pair/losses in fp32)."""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        near_shape: tuple[int, int, int],
        far_shape: tuple[int, int, int],
        num_features: int,
        num_slots: int,
        num_cand_features: int,
        device: torch.device,
        map_dtype: torch.dtype,
    ) -> None:
        self.num_steps = int(num_steps)
        self.num_envs = int(num_envs)
        self.device = device
        self.map_dtype = map_dtype

        self.near = torch.empty((num_steps, num_envs, *near_shape), dtype=map_dtype, device=device)
        self.far = torch.empty((num_steps, num_envs, *far_shape), dtype=map_dtype, device=device)
        self.numbers = torch.empty(
            (num_steps, num_envs, num_features), dtype=torch.float32, device=device
        )
        self.mask = torch.empty((num_steps, num_envs, num_slots), dtype=torch.bool, device=device)
        self.cand = torch.empty(
            (num_steps, num_envs, num_slots, num_cand_features),
            dtype=torch.float32,
            device=device,
        )
        self.pair = torch.empty(
            (num_steps, num_envs, num_slots, num_slots), dtype=torch.float32, device=device
        )
        self.cell = torch.empty(
            (num_steps, num_envs, num_slots, 2), dtype=torch.int32, device=device
        )
        self.actions = torch.empty((num_steps, num_envs), dtype=torch.int64, device=device)
        self.log_probs = torch.empty((num_steps, num_envs), dtype=torch.float32, device=device)
        self.values = torch.empty((num_steps, num_envs), dtype=torch.float32, device=device)
        self.rewards = torch.empty((num_steps, num_envs), dtype=torch.float32, device=device)
        self.dones = torch.empty((num_steps, num_envs), dtype=torch.float32, device=device)
        self.advantages = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.returns = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)

    @property
    def nbytes(self) -> int:
        tensors = (
            self.near,
            self.far,
            self.numbers,
            self.mask,
            self.cand,
            self.pair,
            self.cell,
            self.actions,
            self.log_probs,
            self.values,
            self.rewards,
            self.dones,
            self.advantages,
            self.returns,
        )
        return sum(t.numel() * t.element_size() for t in tensors)


class DestEpisodeTracker:
    """Tracks recent finished episodes per stage, including decision counts."""

    def __init__(
        self, num_stages: int = dest_env.BASE_STAGE_COUNT, window_per_stage: int = 200
    ) -> None:
        self.num_stages = num_stages
        self.scores = [deque(maxlen=window_per_stage) for _ in range(num_stages)]
        self.escapes = [deque(maxlen=window_per_stage) for _ in range(num_stages)]
        self.moves = [deque(maxlen=window_per_stage) for _ in range(num_stages)]
        self.decisions = [deque(maxlen=window_per_stage) for _ in range(num_stages)]
        self.recent_episodes: deque[tuple[int, int]] = deque(maxlen=2000)

    def record(self, stage: int, score: int, status: int, moves: int, decisions: int) -> None:
        if 0 <= stage < self.num_stages:
            self.scores[stage].append(int(score))
            self.escapes[stage].append(1 if status == 1 else 0)
            self.moves[stage].append(int(moves))
            self.decisions[stage].append(int(decisions))
            self.recent_episodes.append((int(stage), int(decisions)))

    def stage_decision_shares(self) -> list[float]:
        totals = [0] * self.num_stages
        for stage, dec in self.recent_episodes:
            totals[stage] += dec
        grand = sum(totals)
        if grand == 0:
            return [0.0] * self.num_stages
        return [t / grand for t in totals]

    def stage_mean_score(self, stage: int) -> float | None:
        q = self.scores[stage]
        return float(np.mean(q)) if q else None

    def stage_escape_rate(self, stage: int) -> float | None:
        q = self.escapes[stage]
        return float(np.mean(q)) if q else None

    def state_dict(self) -> dict[str, Any]:
        return {
            "scores": [list(q) for q in self.scores],
            "escapes": [list(q) for q in self.escapes],
            "moves": [list(q) for q in self.moves],
            "decisions": [list(q) for q in self.decisions],
            "recent_episodes": list(self.recent_episodes),
        }

    def load_state_dict(self, data: dict[str, Any] | None) -> None:
        if not data:
            return
        for i, q in enumerate(self.scores):
            if i < len(data.get("scores", [])):
                q.extend(data["scores"][i])
        for i, q in enumerate(self.escapes):
            if i < len(data.get("escapes", [])):
                q.extend(data["escapes"][i])
        for i, q in enumerate(self.moves):
            if i < len(data.get("moves", [])):
                q.extend(data["moves"][i])
        for i, q in enumerate(self.decisions):
            if i < len(data.get("decisions", [])):
                q.extend(data["decisions"][i])
        self.recent_episodes.extend(tuple(x) for x in data.get("recent_episodes", []))


class DestPPOTrainer:
    """Manages rollout collection and PPO updates for DestNet on GPU."""

    def __init__(
        self,
        model: DestNet,
        cfg: DestPPOConfig,
        device: torch.device,
        optimizer: torch.optim.Adam | None = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.use_bf16 = bool(cfg.use_bf16 and self.is_cuda)
        self.map_dtype = (
            torch.bfloat16
            if self.use_bf16
            else (torch.float16 if self.is_cuda else torch.float32)
        )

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
        self.buffer = DestRolloutBuffer(
            num_steps=cfg.num_steps,
            num_envs=cfg.num_envs,
            near_shape=(b.near_channels, b.near_size, b.near_size),
            far_shape=(b.far_channels, b.far_size, b.far_size),
            num_features=b.num_features,
            num_slots=model.num_slots,
            num_cand_features=model.num_cand_features,
            device=device,
            map_dtype=self.map_dtype,
        )

        n = cfg.num_envs
        self._cur_near = torch.empty(
            (n, b.near_channels, b.near_size, b.near_size), dtype=self.map_dtype, device=device
        )
        self._cur_far = torch.empty(
            (n, b.far_channels, b.far_size, b.far_size), dtype=self.map_dtype, device=device
        )
        self._cur_numbers = torch.empty((n, b.num_features), dtype=torch.float32, device=device)
        self._cur_mask = torch.empty((n, model.num_slots), dtype=torch.bool, device=device)
        self._cur_cand = torch.empty(
            (n, model.num_slots, model.num_cand_features), dtype=torch.float32, device=device
        )
        self._cur_pair = torch.empty(
            (n, model.num_slots, model.num_slots), dtype=torch.float32, device=device
        )
        self._cur_cell = torch.empty((n, model.num_slots, 2), dtype=torch.int32, device=device)

        if self.is_cuda:
            self._pin_near = torch.empty(
                (n, b.near_channels, b.near_size, b.near_size),
                dtype=torch.float32,
                pin_memory=True,
            )
            self._pin_far = torch.empty(
                (n, b.far_channels, b.far_size, b.far_size), dtype=torch.float32, pin_memory=True
            )
            self._pin_numbers = torch.empty(
                (n, b.num_features), dtype=torch.float32, pin_memory=True
            )
            self._pin_mask = torch.empty((n, model.num_slots), dtype=torch.uint8, pin_memory=True)
            self._pin_cand = torch.empty(
                (n, model.num_slots, model.num_cand_features),
                dtype=torch.float32,
                pin_memory=True,
            )
            self._pin_pair = torch.empty(
                (n, model.num_slots, model.num_slots), dtype=torch.float32, pin_memory=True
            )
            self._pin_cell = torch.empty(
                (n, model.num_slots, 2), dtype=torch.int32, pin_memory=True
            )
            self._pin_reward = torch.empty((n,), dtype=torch.float32, pin_memory=True)
            self._pin_done = torch.empty((n,), dtype=torch.uint8, pin_memory=True)
            self._cur_near_f32 = torch.empty(
                (n, b.near_channels, b.near_size, b.near_size), dtype=torch.float32, device=device
            )
            self._cur_far_f32 = torch.empty(
                (n, b.far_channels, b.far_size, b.far_size), dtype=torch.float32, device=device
            )
        else:
            self._pin_near = None

        self._reward_scales_np = np.ones((n,), dtype=np.float32)

    def _upload_obs(
        self,
        near: np.ndarray,
        far: np.ndarray,
        numbers: np.ndarray,
        mask: np.ndarray,
        cand: np.ndarray,
        pair: np.ndarray,
        cell: np.ndarray,
    ) -> None:
        if self.is_cuda and self._pin_near is not None:
            np.copyto(self._pin_near.numpy(), near)
            np.copyto(self._pin_far.numpy(), far)
            np.copyto(self._pin_numbers.numpy(), numbers)
            np.copyto(self._pin_mask.numpy(), mask)
            np.copyto(self._pin_cand.numpy(), cand)
            np.copyto(self._pin_pair.numpy(), pair)
            np.copyto(self._pin_cell.numpy(), cell)
            self._cur_near_f32.copy_(self._pin_near, non_blocking=True)
            self._cur_far_f32.copy_(self._pin_far, non_blocking=True)
            self._cur_near.copy_(self._cur_near_f32)
            self._cur_far.copy_(self._cur_far_f32)
            self._cur_numbers.copy_(self._pin_numbers, non_blocking=True)
            self._cur_mask.copy_(self._pin_mask.bool(), non_blocking=True)
            self._cur_cand.copy_(self._pin_cand, non_blocking=True)
            self._cur_pair.copy_(self._pin_pair, non_blocking=True)
            self._cur_cell.copy_(self._pin_cell, non_blocking=True)
        else:
            self._cur_near.copy_(torch.from_numpy(near))
            self._cur_far.copy_(torch.from_numpy(far))
            self._cur_numbers.copy_(torch.from_numpy(numbers))
            self._cur_mask.copy_(torch.from_numpy(mask).bool())
            self._cur_cand.copy_(torch.from_numpy(cand))
            self._cur_pair.copy_(torch.from_numpy(pair))
            self._cur_cell.copy_(torch.from_numpy(cell))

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
        if not self.use_bf16:
            near = near.float()
            far = far.float()
        if self.cfg.channels_last:
            near = near.to(memory_format=torch.channels_last)
            far = far.to(memory_format=torch.channels_last)
        with torch.amp.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16
        ):
            return self.model(near, far, numbers, mask, cand, pair, cell)

    def _sync_if_cuda(self) -> None:
        if self.is_cuda:
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def collect_rollout(
        self,
        env: dest_env.DestEnv,
        obs_initialized: bool,
        tracker: DestEpisodeTracker | None = None,
    ) -> dict[str, float]:
        self.model.eval()
        if not obs_initialized:
            near, far, numbers, mask, cand, pair, cell = env.reset()
            self._upload_obs(near, far, numbers, mask, cand, pair, cell)

        buf = self.buffer
        t_env = 0.0
        t_inf = 0.0
        t_copy = 0.0
        rs_idx = self.cfg.reward_scale_index
        rs_unit = self.cfg.reward_scale_unit
        episodes_finished = 0

        for step in range(self.cfg.num_steps):
            buf.near[step].copy_(self._cur_near)
            buf.far[step].copy_(self._cur_far)
            buf.numbers[step].copy_(self._cur_numbers)
            buf.mask[step].copy_(self._cur_mask)
            buf.cand[step].copy_(self._cur_cand)
            buf.pair[step].copy_(self._cur_pair)
            buf.cell[step].copy_(self._cur_cell)

            # Capture reward scale from observation BEFORE stepping (on done, env auto-resets).
            np.multiply(env.numbers[:, rs_idx], rs_unit, out=self._reward_scales_np)

            t0 = time.perf_counter()
            logits, value = self._forward_model(
                self._cur_near,
                self._cur_far,
                self._cur_numbers,
                self._cur_mask,
                self._cur_cand,
                self._cur_pair,
                self._cur_cell,
            )
            log_probs = masked_log_probs(logits, self._cur_mask)
            probs = log_probs.exp()
            actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
            action_lp = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            actions_np = actions.to(dtype=torch.int32).cpu().numpy()
            t_inf += time.perf_counter() - t0

            buf.actions[step].copy_(actions)
            buf.log_probs[step].copy_(action_lp)
            buf.values[step].copy_(value.float())

            t2 = time.perf_counter()
            near, far, numbers, mask, cand, pair, cell, reward, done = env.step(actions_np)
            t_env += time.perf_counter() - t2

            scaled_reward = reward / self._reward_scales_np
            t4 = time.perf_counter()
            if self.is_cuda and self._pin_near is not None:
                np.copyto(self._pin_reward.numpy(), scaled_reward)
                np.copyto(self._pin_done.numpy(), done)
                buf.rewards[step].copy_(self._pin_reward, non_blocking=True)
                buf.dones[step].copy_(self._pin_done.to(dtype=torch.float32), non_blocking=True)
            else:
                buf.rewards[step].copy_(torch.from_numpy(scaled_reward))
                buf.dones[step].copy_(torch.from_numpy(done).float())
            self._upload_obs(near, far, numbers, mask, cand, pair, cell)
            t_copy += time.perf_counter() - t4

            done_idx = np.nonzero(done)[0]
            if done_idx.size > 0:
                episodes_finished += int(done_idx.size)
                if tracker is not None:
                    scores = env.info_score
                    statuses = env.info_status
                    moves = env.info_moves
                    decisions = env.info_decisions
                    stages = env.info_stage
                    for i in done_idx:
                        tracker.record(
                            int(stages[i]),
                            int(scores[i]),
                            int(statuses[i]),
                            int(moves[i]),
                            int(decisions[i]),
                        )

        t0 = time.perf_counter()
        _, last_value = self._forward_model(
            self._cur_near,
            self._cur_far,
            self._cur_numbers,
            self._cur_mask,
            self._cur_cand,
            self._cur_pair,
            self._cur_cell,
        )
        advantages, returns = compute_gae(
            rewards=buf.rewards,
            values=buf.values,
            dones=buf.dones,
            last_value=last_value.float(),
            gamma=self.cfg.gamma,
            gae_lambda=self.cfg.gae_lambda,
        )
        buf.advantages.copy_(advantages)
        buf.returns.copy_(returns)
        self._sync_if_cuda()
        t_inf += time.perf_counter() - t0

        return {
            "t_env": t_env,
            "t_inf": t_inf,
            "t_copy": t_copy,
            "episodes_finished": float(episodes_finished),
        }

    def update(self, lr: float, ent_coef: float) -> dict[str, float]:
        self.model.train()
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr * pg.get("lr_mult", 1.0)

        buf = self.buffer
        batch_size = buf.num_steps * buf.num_envs
        mb_size = min(self.cfg.minibatch_size, batch_size)
        micro_cfg = self.cfg.microbatch_size if self.cfg.microbatch_size > 0 else mb_size
        micro_size = min(micro_cfg, mb_size)

        near_flat = buf.near.reshape(batch_size, *buf.near.shape[2:])
        far_flat = buf.far.reshape(batch_size, *buf.far.shape[2:])
        num_flat = buf.numbers.reshape(batch_size, buf.numbers.shape[2])
        mask_flat = buf.mask.reshape(batch_size, buf.mask.shape[2])
        cand_flat = buf.cand.reshape(batch_size, *buf.cand.shape[2:])
        pair_flat = buf.pair.reshape(batch_size, *buf.pair.shape[2:])
        cell_flat = buf.cell.reshape(batch_size, *buf.cell.shape[2:])
        act_flat = buf.actions.reshape(batch_size)
        old_lp_flat = buf.log_probs.reshape(batch_size)
        adv_flat = buf.advantages.reshape(batch_size)
        ret_flat = buf.returns.reshape(batch_size)
        val_flat = buf.values.reshape(batch_size)

        y_var = ret_flat.var(unbiased=False)
        explained_var = (
            1.0 - (ret_flat - val_flat).var(unbiased=False) / (y_var + 1e-8)
            if y_var > 1e-12
            else torch.tensor(0.0, device=self.device)
        )

        self._sync_if_cuda()
        t0 = time.perf_counter()

        total_pg = 0.0
        total_vf = 0.0
        total_ent = 0.0
        total_kl = 0.0
        total_clip = 0.0
        total_gnorm = 0.0
        updates = 0
        epochs_run = 0
        early_stop = False

        for _epoch in range(self.cfg.epochs):
            perm = torch.randperm(batch_size, device=self.device)
            epochs_run += 1
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                mb_n = int(idx.numel())
                mb_adv_all = adv_flat[idx]
                mb_adv_all = (mb_adv_all - mb_adv_all.mean()) / (
                    mb_adv_all.std(unbiased=False) + 1e-8
                )

                self.optimizer.zero_grad(set_to_none=True)
                mb_pg = 0.0
                mb_vf = 0.0
                mb_ent = 0.0
                mb_kl = 0.0
                mb_clip = 0.0

                for m_start in range(0, mb_n, micro_size):
                    m_end = min(m_start + micro_size, mb_n)
                    m_idx = idx[m_start:m_end]
                    weight = (m_end - m_start) / mb_n

                    m_mask = mask_flat[m_idx]
                    m_act = act_flat[m_idx]
                    m_old_lp = old_lp_flat[m_idx]
                    m_adv = mb_adv_all[m_start:m_end]
                    m_ret = ret_flat[m_idx]

                    logits, new_value = self._forward_model(
                        near_flat[m_idx],
                        far_flat[m_idx],
                        num_flat[m_idx],
                        m_mask,
                        cand_flat[m_idx],
                        pair_flat[m_idx],
                        cell_flat[m_idx],
                    )

                    log_probs = masked_log_probs(logits, m_mask)
                    new_lp = log_probs.gather(-1, m_act.unsqueeze(-1)).squeeze(-1)
                    probs = log_probs.exp()
                    safe_lp = torch.where(m_mask, log_probs, torch.zeros_like(log_probs))
                    entropy = -(probs * safe_lp).sum(dim=-1).mean()

                    log_ratio = new_lp - m_old_lp
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                        clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_coef).float().mean()

                    pg1 = -m_adv * ratio
                    pg2 = -m_adv * torch.clamp(
                        ratio, 1.0 - self.cfg.clip_coef, 1.0 + self.cfg.clip_coef
                    )
                    pg_loss = torch.maximum(pg1, pg2).mean()
                    vf_loss = F.mse_loss(new_value.float(), m_ret)

                    loss = (pg_loss + self.cfg.vf_coef * vf_loss - ent_coef * entropy) * weight
                    loss.backward()

                    mb_pg += float(pg_loss.item()) * weight
                    mb_vf += float(vf_loss.item()) * weight
                    mb_ent += float(entropy.item()) * weight
                    mb_kl += float(approx_kl.item()) * weight
                    mb_clip += float(clip_frac.item()) * weight

                grad_norm = nn.utils.clip_grad_norm_(
                    self._trainable_params, self.cfg.max_grad_norm
                )
                self.optimizer.step()

                total_pg += mb_pg
                total_vf += mb_vf
                total_ent += mb_ent
                total_kl += mb_kl
                total_clip += mb_clip
                total_gnorm += float(grad_norm.item())
                updates += 1

                if self.cfg.target_kl > 0.0 and mb_kl > self.cfg.target_kl:
                    early_stop = True
                    break

            if early_stop:
                break

        self._sync_if_cuda()
        t_upd = time.perf_counter() - t0
        denom = max(1, updates)
        return {
            "t_upd": t_upd,
            "policy_loss": total_pg / denom,
            "value_loss": total_vf / denom,
            "entropy": total_ent / denom,
            "approx_kl": total_kl / denom,
            "clip_frac": total_clip / denom,
            "grad_norm": total_gnorm / denom,
            "explained_var": float(explained_var.item()),
            "epochs_run": float(epochs_run),
            "early_stop": float(1.0 if early_stop else 0.0),
        }


def build_log_fieldnames() -> list[str]:
    fields = [
        "iter",
        "steps",
        "wall_sec",
        "dps",
        "t_env",
        "t_inf",
        "t_copy",
        "t_upd",
        "episodes",
        "epochs_run",
        "early_stop",
        "lr",
        "base_lr",
        "ent_coef",
        "greedy_bias",
        "exit_bias",
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "clip_frac",
        "explained_var",
        "grad_norm",
    ]
    for s in BASE_STAGE_NAMES:
        fields.append(f"share_{s}")
    for s in BASE_STAGE_NAMES:
        fields.append(f"score_{s}")
    for s in BASE_STAGE_NAMES:
        fields.append(f"esc_{s}")
    return fields


def build_eval_fieldnames(stages: Sequence[str] = BASE_STAGE_NAMES) -> list[str]:
    fields = ["step", "iter", "wall_sec", "mean_ratio_sum"]
    for s in stages:
        cols = [f"{s}_score", f"{s}_greedy", f"{s}_ratio", f"{s}_esc", f"{s}_opt_share"]
        if s.startswith("shop_"):
            cols.append(f"{s}_buy")
        fields.extend(cols)
    return fields


def make_checkpoint_payload(
    model: DestNet,
    optimizer: torch.optim.Optimizer,
    step: int,
    iteration: int,
    best_score: float,
    args_dict: dict[str, Any],
    tracker: DestEpisodeTracker,
    next_eval_step: int,
) -> dict[str, Any]:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": int(step),
        "iter": int(iteration),
        "best_score": float(best_score),
        "next_eval_step": int(next_eval_step),
        "model_config": model.config_dict(),
        **model.names_dict(),
        "args": args_dict,
        "rng": get_rng_state(),
        "tracker": tracker.state_dict(),
        "git_commit": _git_commit(),
    }


def _open_csv_append(path: Path, fieldnames: list[str]) -> tuple[Any, csv.DictWriter]:
    dest = path
    suffix_idx = 2
    while dest.is_file() and dest.stat().st_size > 0:
        with dest.open("r", newline="", encoding="utf-8") as rf:
            header = next(csv.reader(rf), None)
        if header == fieldnames:
            break
        dest = path.with_name(f"{path.stem}_v{suffix_idx}{path.suffix}")
        suffix_idx += 1
    if dest != path:
        print(f"CSV header changed for {path.name}; writing to {dest.name}", flush=True)
    exists = dest.is_file() and dest.stat().st_size > 0
    f = dest.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if not exists:
        writer.writeheader()
        f.flush()
    return f, writer


def run_quick_eval(
    model: DestNet,
    stages: Sequence[str],
    seed_start: int,
    device: torch.device,
    use_bf16: bool,
    channels_last: bool,
    num_threads: int,
    step: int,
    iteration: int,
    wall_sec: float,
    eval_writer: csv.DictWriter,
    eval_file: Any,
) -> tuple[float, list[dict[str, Any]]]:
    levels_map = {s: QUICK_EVAL_COUNTS.get(s, 64) for s in stages}
    results = evaluate_dest_stages(
        model=model,
        stages=stages,
        levels_by_stage=levels_map,
        seed_start=seed_start,
        sample=False,
        batch_size=512,
        num_threads=num_threads,
        device=device,
        use_bf16=use_bf16,
        channels_last=channels_last,
        policy="net",
    )
    ratios = [r["ratio_sum"] for r in results if not math.isnan(r["ratio_sum"])]
    mean_ratio = float(np.mean(ratios)) if ratios else float("nan")

    row: dict[str, Any] = {
        "step": step,
        "iter": iteration,
        "wall_sec": f"{wall_sec:.1f}",
        "mean_ratio_sum": f"{mean_ratio:.4f}" if not math.isnan(mean_ratio) else "",
    }
    parts = [f"[eval step={step:,}] mean_ratio={mean_ratio:.3f}"]
    by_stage = {r["stage"]: r for r in results}
    for s in stages:
        if s in by_stage:
            r = by_stage[s]
            row[f"{s}_score"] = f"{r['mean_score']:.2f}"
            row[f"{s}_greedy"] = f"{r['greedy_mean']:.2f}"
            row[f"{s}_ratio"] = f"{r['ratio_sum']:.4f}" if not math.isnan(r["ratio_sum"]) else ""
            row[f"{s}_esc"] = f"{r['escape_rate']:.4f}"
            row[f"{s}_opt_share"] = _fmt_float(r["opt_share"], ".4f")
            opt_txt = f" opt={r['opt_share']*100:.1f}%" if r["opt_share"] is not None else ""
            buy_txt = ""
            if s.startswith("shop_") and "time_units" in r:
                buy = float(r["time_units"]) + float(r["health_units"])
                row[f"{s}_buy"] = f"{buy:.2f}"
                buy_txt = f" buy={buy:.2f}"
            parts.append(
                f"{s}:{r['mean_score']:.1f}/{r['greedy_mean']:.1f}({r['ratio_sum']:.2f}){opt_txt}{buy_txt}"
            )
    eval_writer.writerow(row)
    eval_file.flush()
    print(" | ".join(parts), flush=True)
    return mean_ratio, results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DestNet with PPO.")
    p.add_argument("--name", type=str, default=None, help="Run name under runs/<name>")
    p.add_argument("--run-dir", type=str, default=None, help="Explicit run output directory")
    p.add_argument("--resume", action="store_true", help="Resume from <run-dir>/last.pt")
    p.add_argument(
        "--base",
        type=str,
        default=DEFAULT_BASE_CKPT,
        help="Move-by-move DungeonNet checkpoint to initialize base encoder ('' to skip)",
    )

    p.add_argument("--total-steps", type=int, default=5_000_000, help="Total decisions")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--num-steps", type=int, default=32, help="Decisions per rollout")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch-size", type=int, default=2048)
    p.add_argument("--microbatch-size", type=int, default=256)

    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr-end", type=float, default=1e-5)
    p.add_argument("--base-lr-mult", type=float, default=0.25)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--ent-end", type=float, default=0.0005)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--adam-eps", type=float, default=1e-5)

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
        "--eval-stages",
        nargs="+",
        default=list(BASE_STAGE_NAMES),
        choices=list(dest_env.STAGE_NAMES),
        help="Stages to run during quick evaluation (default: 5 base stages)",
    )
    p.add_argument("--eval-every", type=int, default=500_000, help="Quick eval interval (decisions)")
    p.add_argument("--eval-seed-start", type=int, default=10_000, help="First seed for quick eval")
    p.add_argument("--eval-at-start", action="store_true", help="Run a quick eval before step 0")
    p.add_argument("--save-every-sec", type=float, default=180.0, help="Save last.pt interval (s)")
    p.add_argument("--max-seconds", type=float, default=0.0, help="Optional wall-clock limit (s)")

    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-threads", type=int, default=0, help="C++ env threads (0 = auto)")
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
    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        name = args.name or datetime.now().strftime("dest_%Y%m%d_%H%M%S")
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
            f"Resuming from {last_ckpt_path} at step {ckpt['step']:,} (iter {ckpt['iter']})",
            flush=True,
        )

    set_global_seeds(args.seed)

    if ckpt is not None and "model_config" in ckpt:
        model = DestNet.from_config(ckpt["model_config"])
        model.load_state_dict(ckpt["model"])
    else:
        model = DestNet.from_env()
        if args.base:
            base_path = Path(args.base)
            if not base_path.is_file():
                base_path = REPO_ROOT / args.base
            model.load_base(base_path)
            print(f"Loaded base encoder from {base_path}", flush=True)

    ppo_cfg = DestPPOConfig(
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        epochs=args.epochs,
        minibatch_size=args.minibatch_size,
        microbatch_size=args.microbatch_size,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_coef=args.clip,
        lr_start=args.lr,
        lr_end=args.lr_end,
        base_lr_mult=args.base_lr_mult,
        ent_start=args.ent_coef,
        ent_end=args.ent_end,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        target_kl=args.target_kl,
        adam_eps=args.adam_eps,
        use_bf16=not args.no_bf16,
        channels_last=args.channels_last,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    trainer = DestPPOTrainer(model=model, cfg=ppo_cfg, device=device)
    tracker = DestEpisodeTracker(num_stages=dest_env.BASE_STAGE_COUNT, window_per_stage=200)

    total_step = 0
    iteration = 0
    best_score = -float("inf")
    next_eval_step = args.eval_every if args.eval_every > 0 else args.total_steps + 1

    if ckpt is not None:
        trainer.optimizer.load_state_dict(ckpt["optimizer"])
        total_step = int(ckpt["step"])
        iteration = int(ckpt["iter"])
        best_score = float(ckpt.get("best_score", -float("inf")))
        next_eval_step = int(ckpt.get("next_eval_step", total_step + args.eval_every))
        tracker.load_state_dict(ckpt.get("tracker"))
        if "rng" in ckpt:
            set_rng_state(ckpt["rng"])

    args_dict = vars(args).copy()
    trainable_count = sum(p.numel() for p in model.trainable_parameters())
    total_count = sum(p.numel() for p in model.parameters())
    meta = {
        "args": args_dict,
        "git_commit": _git_commit(),
        "model_config": model.config_dict(),
        "env": {
            "dest_slots": dest_env.DEST_SLOTS,
            "dest_features": dest_env.DEST_FEATURES,
            "dest_feature_names": list(dest_env.DEST_FEATURE_NAMES),
            "stage_names": list(dest_env.STAGE_NAMES),
        },
        "torch": torch.__version__,
        "cuda": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "rollout_buffer_mib": round(trainer.buffer.nbytes / (1024 * 1024), 1),
        "param_count": total_count,
        "trainable_param_count": trainable_count,
    }
    cfg_path = run_dir / ("config_resume.json" if args.resume else "config.json")
    cfg_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"Run dir: {run_dir} | params: {total_count:,} (trainable: {trainable_count:,}) | "
        f"rollout buffer: {meta['rollout_buffer_mib']:.1f} MiB | "
        f"device: {device} | bf16: {trainer.use_bf16} | weights: {args.stage_weights}",
        flush=True,
    )

    env_seed = args.seed + (total_step if args.resume else 0)
    log_fields = build_log_fieldnames()
    eval_fields = build_eval_fieldnames()
    log_file, log_writer = _open_csv_append(log_csv_path, log_fields)
    eval_file, eval_writer = _open_csv_append(eval_csv_path, eval_fields)

    start_time = time.perf_counter()
    last_save_time = start_time
    steps_per_iter = args.num_envs * args.num_steps
    obs_initialized = False

    def _save_last() -> None:
        nonlocal last_save_time
        payload = make_checkpoint_payload(
            model=model,
            optimizer=trainer.optimizer,
            step=total_step,
            iteration=iteration,
            best_score=best_score,
            args_dict=args_dict,
            tracker=tracker,
            next_eval_step=next_eval_step,
        )
        atomic_torch_save(payload, last_ckpt_path)
        last_save_time = time.perf_counter()

    def _maybe_update_best(mean_ratio: float) -> None:
        nonlocal best_score
        if not math.isnan(mean_ratio) and mean_ratio > best_score:
            best_score = mean_ratio
            payload = make_checkpoint_payload(
                model=model,
                optimizer=trainer.optimizer,
                step=total_step,
                iteration=iteration,
                best_score=best_score,
                args_dict=args_dict,
                tracker=tracker,
                next_eval_step=next_eval_step,
            )
            atomic_torch_save(payload, best_ckpt_path)
            print(f"  -> new best.pt (mean_ratio={best_score:.4f})", flush=True)

    sum_t_env = 0.0
    sum_t_inf = 0.0
    sum_t_copy = 0.0
    sum_t_upd = 0.0
    iters_run = 0

    try:
        with dest_env.DestEnv.train(
            num_envs=args.num_envs,
            num_threads=args.num_threads,
            seed=env_seed,
            stage_weights=args.stage_weights,
        ) as env:
            env.set_vary_conditions(args.vary_conditions)
            if args.eval_at_start and not args.resume:
                mean_ratio, _ = run_quick_eval(
                    model=model,
                    stages=args.eval_stages,
                    seed_start=args.eval_seed_start,
                    device=device,
                    use_bf16=trainer.use_bf16,
                    channels_last=args.channels_last,
                    num_threads=args.num_threads,
                    step=total_step,
                    iteration=iteration,
                    wall_sec=time.perf_counter() - start_time,
                    eval_writer=eval_writer,
                    eval_file=eval_file,
                )
                _maybe_update_best(mean_ratio)

            while total_step < args.total_steps and not stop_requested:
                frac = total_step / max(1, args.total_steps)
                lr = linear_schedule(args.lr, args.lr_end, frac)
                base_lr = lr * args.base_lr_mult
                ent_coef = linear_schedule(args.ent_coef, args.ent_end, frac)

                iter_t0 = time.perf_counter()
                roll_stats = trainer.collect_rollout(
                    env=env, obs_initialized=obs_initialized, tracker=tracker
                )
                obs_initialized = True
                upd_stats = trainer.update(lr=lr, ent_coef=ent_coef)
                iter_dt = time.perf_counter() - iter_t0

                for k in ("policy_loss", "value_loss", "entropy", "approx_kl"):
                    if not math.isfinite(upd_stats[k]):
                        _save_last()
                        raise FloatingPointError(
                            f"Non-finite {k}={upd_stats[k]} at step {total_step}"
                        )

                sum_t_env += roll_stats["t_env"]
                sum_t_inf += roll_stats["t_inf"]
                sum_t_copy += roll_stats["t_copy"]
                sum_t_upd += upd_stats["t_upd"]
                iters_run += 1

                total_step += steps_per_iter
                iteration += 1
                dps = steps_per_iter / max(1e-9, iter_dt)
                wall_sec = time.perf_counter() - start_time
                shares = tracker.stage_decision_shares()

                gb_val = float(model.greedy_bias.item())
                eb_val = float(model.exit_bias.item())

                row: dict[str, Any] = {
                    "iter": iteration,
                    "steps": total_step,
                    "wall_sec": f"{wall_sec:.2f}",
                    "dps": f"{dps:.0f}",
                    "t_env": f"{roll_stats['t_env']:.3f}",
                    "t_inf": f"{roll_stats['t_inf']:.3f}",
                    "t_copy": f"{roll_stats['t_copy']:.3f}",
                    "t_upd": f"{upd_stats['t_upd']:.3f}",
                    "episodes": int(roll_stats["episodes_finished"]),
                    "epochs_run": int(upd_stats["epochs_run"]),
                    "early_stop": int(upd_stats["early_stop"]),
                    "lr": f"{lr:.6g}",
                    "base_lr": f"{base_lr:.6g}",
                    "ent_coef": f"{ent_coef:.6g}",
                    "greedy_bias": f"{gb_val:.4f}",
                    "exit_bias": f"{eb_val:.4f}",
                    "policy_loss": f"{upd_stats['policy_loss']:.5f}",
                    "value_loss": f"{upd_stats['value_loss']:.5f}",
                    "entropy": f"{upd_stats['entropy']:.5f}",
                    "approx_kl": f"{upd_stats['approx_kl']:.5f}",
                    "clip_frac": f"{upd_stats['clip_frac']:.4f}",
                    "explained_var": f"{upd_stats['explained_var']:.4f}",
                    "grad_norm": f"{upd_stats['grad_norm']:.4f}",
                }
                for i, s in enumerate(BASE_STAGE_NAMES):
                    row[f"share_{s}"] = f"{shares[i]:.3f}"
                    row[f"score_{s}"] = _fmt_float(tracker.stage_mean_score(i), ".2f")
                    row[f"esc_{s}"] = _fmt_float(tracker.stage_escape_rate(i), ".3f")
                log_writer.writerow(row)
                log_file.flush()

                active_parts = []
                for i, s in enumerate(BASE_STAGE_NAMES):
                    sc = tracker.stage_mean_score(i)
                    es = tracker.stage_escape_rate(i)
                    if sc is not None:
                        active_parts.append(f"{s}:{sc:.1f}({es*100:.0f}%,{shares[i]*100:.0f}%)")
                stop_mark = "*" if upd_stats["early_stop"] > 0 else ""
                print(
                    f"it {iteration:4d} | {total_step:9,d} | {dps:6,.0f} dps "
                    f"(env {roll_stats['t_env']:.2f} inf {roll_stats['t_inf']:.2f} "
                    f"cp {roll_stats['t_copy']:.2f} upd {upd_stats['t_upd']:.2f}) | "
                    f"ent {upd_stats['entropy']:.3f} kl {upd_stats['approx_kl']:.4f}{stop_mark} "
                    f"clip {upd_stats['clip_frac']:.3f} vf {upd_stats['value_loss']:.3f} "
                    f"ev {upd_stats['explained_var']:.3f} lr {lr:.2e} "
                    f"gb {gb_val:+.2f} eb {eb_val:+.2f} | {' '.join(active_parts)}",
                    flush=True,
                )

                if args.eval_every > 0 and total_step >= next_eval_step:
                    while next_eval_step <= total_step:
                        next_eval_step += args.eval_every
                    mean_ratio, _ = run_quick_eval(
                        model=model,
                        stages=args.eval_stages,
                        seed_start=args.eval_seed_start,
                        device=device,
                        use_bf16=trainer.use_bf16,
                        channels_last=args.channels_last,
                        num_threads=args.num_threads,
                        step=total_step,
                        iteration=iteration,
                        wall_sec=time.perf_counter() - start_time,
                        eval_writer=eval_writer,
                        eval_file=eval_file,
                    )
                    _maybe_update_best(mean_ratio)
                    _save_last()
                elif time.perf_counter() - last_save_time >= args.save_every_sec:
                    _save_last()

                if args.max_seconds > 0 and (time.perf_counter() - start_time) >= args.max_seconds:
                    print(
                        f"Reached --max-seconds={args.max_seconds:.1f}; stopping cleanly.",
                        flush=True,
                    )
                    break

        _save_last()
        if iters_run > 0:
            total_dec = iters_run * steps_per_iter
            peak_mib = (
                torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                if device.type == "cuda"
                else 0.0
            )
            print(
                f"Summary: {iters_run} iters, {total_dec:,} decisions | "
                f"avg/iter env={sum_t_env/iters_run:.2f}s inf={sum_t_inf/iters_run:.2f}s "
                f"cp={sum_t_copy/iters_run:.2f}s upd={sum_t_upd/iters_run:.2f}s | "
                f"overall={total_dec / max(1e-9, sum_t_env + sum_t_inf + sum_t_copy + sum_t_upd):,.0f} dps | "
                f"peak GPU mem={peak_mib:.1f} MiB",
                flush=True,
            )
        print(f"Saved checkpoint to {last_ckpt_path} at step {total_step:,}", flush=True)
    finally:
        log_file.close()
        eval_file.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
