"""PPO rollout buffer, GAE, curriculum schedule, and trainer for DungeonNet."""

from __future__ import annotations

import os
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import dungeon_env
from model import DungeonNet, masked_log_probs

REWARD_SCALE_UNIT: float = 50.0
REWARD_SCALE_INDEX: int = dungeon_env.NUMBER_NAMES.index("reward_scale")

# Curriculum stage weights over the 5 base stages (tiny, small, medium, large, full).
# NOTE: These weights apply per *episode start*. Longer episodes (large, full) occupy
# more environment steps per start, so actual step shares skew larger than start weights.
CURRICULUM_POINTS: list[tuple[float, tuple[float, ...]]] = [
    (0.00, (0.60, 0.40, 0.00, 0.00, 0.00)),
    (0.10, (0.25, 0.45, 0.30, 0.00, 0.00)),
    (0.25, (0.10, 0.20, 0.40, 0.30, 0.00)),
    (0.45, (0.05, 0.10, 0.20, 0.35, 0.30)),
    (0.70, (0.05, 0.05, 0.15, 0.25, 0.50)),
    (1.00, (0.05, 0.05, 0.15, 0.25, 0.50)),
]

BASE_STAGE_NAMES: tuple[str, ...] = dungeon_env.STAGE_NAMES[: dungeon_env.BASE_STAGE_COUNT]


def linear_schedule(start: float, end: float, fraction: float) -> float:
    f = max(0.0, min(1.0, float(fraction)))
    return float(start + (end - start) * f)


def teacher_schedule(coef_start: float, until: float, fraction: float) -> float:
    """Linearly fade teacher weight from ``coef_start`` at 0 to exactly 0 at ``until``."""
    if coef_start <= 0.0 or until <= 0.0 or fraction >= until:
        return 0.0
    if fraction <= 0.0:
        return float(coef_start)
    return float(coef_start * (1.0 - fraction / until))


def curriculum_weights(fraction: float) -> list[float]:
    """Linearly interpolate base-stage episode-start weights at progress ``fraction``."""
    f = max(0.0, min(1.0, float(fraction)))
    for i in range(len(CURRICULUM_POINTS) - 1):
        f0, w0 = CURRICULUM_POINTS[i]
        f1, w1 = CURRICULUM_POINTS[i + 1]
        if f <= f1:
            t = 0.0 if f1 == f0 else (f - f0) / (f1 - f0)
            return [a + (b - a) * t for a, b in zip(w0, w1)]
    return list(CURRICULUM_POINTS[-1][1])


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        cuda_states = [s.cpu() for s in state["cuda"]]
        torch.cuda.set_rng_state_all(cuda_states)


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dest)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation without bootstrapping across ``dones``.

    Args:
        rewards: [T, N] float32 scaled rewards.
        values: [T, N] float32 value estimates before each step.
        dones: [T, N] float32 (1.0 if step ended an episode, 0.0 otherwise).
        last_value: [N] float32 value estimate at state after step T-1.
    """
    t_steps, num_envs = rewards.shape
    advantages = torch.zeros((t_steps, num_envs), dtype=torch.float32, device=rewards.device)
    last_gae = torch.zeros((num_envs,), dtype=torch.float32, device=rewards.device)
    for t in range(t_steps - 1, -1, -1):
        non_terminal = 1.0 - dones[t]
        next_val = last_value if t == t_steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


class RolloutBuffer:
    """On-GPU rollout buffer storing near/far maps in float16 to stay within VRAM."""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        near_shape: tuple[int, int, int],
        far_shape: tuple[int, int, int],
        num_features: int,
        num_actions: int,
        device: torch.device,
        map_dtype: torch.dtype = torch.float16,
    ) -> None:
        self.num_steps = int(num_steps)
        self.num_envs = int(num_envs)
        self.device = device
        self.map_dtype = map_dtype

        self.near = torch.empty((num_steps, num_envs, *near_shape), dtype=map_dtype, device=device)
        self.far = torch.empty((num_steps, num_envs, *far_shape), dtype=map_dtype, device=device)
        self.numbers = torch.empty((num_steps, num_envs, num_features), dtype=torch.float32, device=device)
        self.legal_mask = torch.empty((num_steps, num_envs, num_actions), dtype=torch.bool, device=device)
        self.actions = torch.empty((num_steps, num_envs), dtype=torch.int64, device=device)
        self.log_probs = torch.empty((num_steps, num_envs), dtype=torch.float32, device=device)
        self.values = torch.empty((num_steps, num_envs), dtype=torch.float32, device=device)
        self.rewards = torch.empty((num_steps, num_envs), dtype=torch.float32, device=device)
        self.dones = torch.empty((num_steps, num_envs), dtype=torch.float32, device=device)
        self.advantages = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.returns = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)

        # Lazily allocated only when greedy teacher labels are active.
        self.teacher_action: torch.Tensor | None = None
        self.teacher_return: torch.Tensor | None = None
        self.teacher_used: torch.Tensor | None = None

    def ensure_teacher_buffers(self) -> None:
        if self.teacher_action is None:
            shape = (self.num_steps, self.num_envs)
            self.teacher_action = torch.full(shape, -1, dtype=torch.int64, device=self.device)
            self.teacher_return = torch.zeros(shape, dtype=torch.float32, device=self.device)
            self.teacher_used = torch.zeros(shape, dtype=torch.bool, device=self.device)

    @property
    def nbytes(self) -> int:
        tensors: list[torch.Tensor] = [
            self.near,
            self.far,
            self.numbers,
            self.legal_mask,
            self.actions,
            self.log_probs,
            self.values,
            self.rewards,
            self.dones,
            self.advantages,
            self.returns,
        ]
        for opt in (self.teacher_action, self.teacher_return, self.teacher_used):
            if opt is not None:
                tensors.append(opt)
        return sum(t.numel() * t.element_size() for t in tensors)


@dataclass
class PPOConfig:
    num_envs: int = 512
    num_steps: int = 128
    epochs: int = 3
    minibatch_size: int = 4096
    microbatch_size: int = 256  # Grad-accumulated into minibatch_size to avoid VRAM spillover.
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    lr_start: float = 3e-4
    lr_end: float = 3e-5
    ent_start: float = 0.01
    ent_end: float = 0.001
    vf_coef: float = 0.5
    value_loss: str = "mse"  # "mse" or "huber"
    huber_delta: float = 1.0
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    adam_eps: float = 1e-5
    use_bf16: bool = True
    channels_last: bool = False
    reward_scale_unit: float = REWARD_SCALE_UNIT
    reward_scale_index: int = REWARD_SCALE_INDEX
    teacher_frac: float = 0.0
    teacher_coef_start: float = 0.0
    teacher_coef_end: float = 0.0


class EpisodeTracker:
    """Tracks recent finished episodes per stage and approximate step shares by stage."""

    def __init__(self, num_stages: int = dungeon_env.BASE_STAGE_COUNT, window_per_stage: int = 200) -> None:
        self.num_stages = num_stages
        self.scores = [deque(maxlen=window_per_stage) for _ in range(num_stages)]
        self.escapes = [deque(maxlen=window_per_stage) for _ in range(num_stages)]
        self.moves = [deque(maxlen=window_per_stage) for _ in range(num_stages)]
        self.recent_episodes: deque[tuple[int, int]] = deque(maxlen=2000)

    def record(self, stage: int, score: int, status: int, moves: int) -> None:
        if 0 <= stage < self.num_stages:
            self.scores[stage].append(int(score))
            self.escapes[stage].append(1 if status == 1 else 0)
            self.moves[stage].append(int(moves))
            self.recent_episodes.append((int(stage), int(moves)))

    def stage_step_shares(self) -> list[float]:
        totals = [0] * self.num_stages
        for stage, mv in self.recent_episodes:
            totals[stage] += mv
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


class PPOTrainer:
    """Manages rollout collection and PPO updates on GPU."""

    def __init__(
        self,
        model: DungeonNet,
        cfg: PPOConfig,
        device: torch.device,
        optimizer: torch.optim.Adam | None = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.use_bf16 = bool(cfg.use_bf16 and self.is_cuda)
        self.map_dtype = torch.bfloat16 if self.use_bf16 else (torch.float16 if self.is_cuda else torch.float32)

        if self.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")

        self.model.to(device)
        if cfg.channels_last:
            self.model.to(memory_format=torch.channels_last)

        self.optimizer = optimizer or torch.optim.Adam(
            self.model.parameters(), lr=cfg.lr_start, eps=cfg.adam_eps
        )

        self.buffer = RolloutBuffer(
            num_steps=cfg.num_steps,
            num_envs=cfg.num_envs,
            near_shape=(model.near_channels, model.near_size, model.near_size),
            far_shape=(model.far_channels, model.far_size, model.far_size),
            num_features=model.num_features,
            num_actions=model.num_actions,
            device=device,
            map_dtype=self.map_dtype,
        )

        # Reusable device staging buffers for current observation (float32 for precision on reward_scale).
        n = cfg.num_envs
        self._cur_near = torch.empty(
            (n, model.near_channels, model.near_size, model.near_size),
            dtype=self.map_dtype,
            device=device,
        )
        self._cur_far = torch.empty(
            (n, model.far_channels, model.far_size, model.far_size),
            dtype=self.map_dtype,
            device=device,
        )
        self._cur_numbers = torch.empty((n, model.num_features), dtype=torch.float32, device=device)
        self._cur_mask = torch.empty((n, model.num_actions), dtype=torch.bool, device=device)

        # Reusable pinned host staging buffers for faster async H2D transfers.
        if self.is_cuda:
            self._pin_near = torch.empty(
                (n, model.near_channels, model.near_size, model.near_size),
                dtype=torch.float32,
                pin_memory=True,
            )
            self._pin_far = torch.empty(
                (n, model.far_channels, model.far_size, model.far_size),
                dtype=torch.float32,
                pin_memory=True,
            )
            self._pin_numbers = torch.empty((n, model.num_features), dtype=torch.float32, pin_memory=True)
            self._pin_mask = torch.empty((n, model.num_actions), dtype=torch.uint8, pin_memory=True)
            self._pin_reward = torch.empty((n,), dtype=torch.float32, pin_memory=True)
            self._pin_done = torch.empty((n,), dtype=torch.uint8, pin_memory=True)
        else:
            self._pin_near = None

        self._cur_near_f32: torch.Tensor | None = None
        self._cur_far_f32: torch.Tensor | None = None
        if self.is_cuda:
            self._cur_near_f32 = torch.empty(
                (n, model.near_channels, model.near_size, model.near_size),
                dtype=torch.float32,
                device=device,
            )
            self._cur_far_f32 = torch.empty(
                (n, model.far_channels, model.far_size, model.far_size),
                dtype=torch.float32,
                device=device,
            )

        self._reward_scales_np = np.ones((n,), dtype=np.float32)
        self._teacher_rng: np.random.Generator | None = None

    def get_teacher_rng_state(self) -> dict[str, Any] | None:
        if self._teacher_rng is None:
            return None
        return self._teacher_rng.bit_generator.state

    def set_teacher_rng_state(self, state: dict[str, Any] | None) -> None:
        if state is None:
            return
        if self._teacher_rng is None:
            self._teacher_rng = np.random.default_rng()
        self._teacher_rng.bit_generator.state = state

    def _upload_obs(
        self, near: np.ndarray, far: np.ndarray, numbers: np.ndarray, mask: np.ndarray
    ) -> None:
        if self.is_cuda and self._pin_near is not None:
            # Copy directly to pinned memory, transfer fp32 async, cast to fp16 on GPU.
            np.copyto(self._pin_near.numpy(), near)
            np.copyto(self._pin_far.numpy(), far)
            np.copyto(self._pin_numbers.numpy(), numbers)
            np.copyto(self._pin_mask.numpy(), mask)
            self._cur_near_f32.copy_(self._pin_near, non_blocking=True)
            self._cur_far_f32.copy_(self._pin_far, non_blocking=True)
            self._cur_near.copy_(self._cur_near_f32)
            self._cur_far.copy_(self._cur_far_f32)
            self._cur_numbers.copy_(self._pin_numbers, non_blocking=True)
            self._cur_mask.copy_(self._pin_mask.bool(), non_blocking=True)
        else:
            self._cur_near.copy_(torch.from_numpy(near))
            self._cur_far.copy_(torch.from_numpy(far))
            self._cur_numbers.copy_(torch.from_numpy(numbers))
            self._cur_mask.copy_(torch.from_numpy(mask).bool())

    def _forward_model(
        self, near: torch.Tensor, far: torch.Tensor, numbers: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_bf16:
            near = near.float()
            far = far.float()
        if self.cfg.channels_last:
            near = near.to(memory_format=torch.channels_last)
            far = far.to(memory_format=torch.channels_last)
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            return self.model(near, far, numbers)

    def _sync_if_cuda(self) -> None:
        if self.is_cuda:
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def collect_rollout(
        self,
        env: dungeon_env.DungeonEnv,
        obs_initialized: bool,
        tracker: EpisodeTracker | None = None,
        teacher_coef: float = 0.0,
    ) -> dict[str, float]:
        """Collect ``cfg.num_steps`` transitions across ``cfg.num_envs`` environments."""
        self.model.eval()
        if not obs_initialized:
            near, far, numbers, mask = env.reset()
            self._upload_obs(near, far, numbers, mask)

        buf = self.buffer
        t_env = 0.0
        t_inf = 0.0
        t_copy = 0.0
        t_teacher = 0.0
        rs_idx = self.cfg.reward_scale_index
        rs_unit = self.cfg.reward_scale_unit
        episodes_finished = 0

        use_teacher = self.cfg.teacher_frac > 0.0 and teacher_coef > 0.0
        k_teacher = 0
        if use_teacher:
            buf.ensure_teacher_buffers()
            if self._teacher_rng is None:
                self._teacher_rng = np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
            k_teacher = min(self.cfg.num_envs, max(0, round(self.cfg.teacher_frac * self.cfg.num_envs)))
            if k_teacher == 0:
                use_teacher = False

        for step in range(self.cfg.num_steps):
            # Store current observation before stepping.
            buf.near[step].copy_(self._cur_near)
            buf.far[step].copy_(self._cur_far)
            buf.numbers[step].copy_(self._cur_numbers)
            buf.legal_mask[step].copy_(self._cur_mask)

            # Capture reward scale from observation BEFORE stepping (on done, env auto-resets).
            np.multiply(env.numbers[:, rs_idx], rs_unit, out=self._reward_scales_np)

            if use_teacher:
                t_sel0 = time.perf_counter()
                select = np.zeros(self.cfg.num_envs, dtype=np.uint8)
                chosen = self._teacher_rng.choice(self.cfg.num_envs, size=k_teacher, replace=False)
                select[chosen] = 1
                t_actions, t_returns = env.teacher(select)
                t_teacher += time.perf_counter() - t_sel0

                # Drop labels whose greedy move is disallowed by the current mask.
                valid_act = t_actions >= 0
                if np.any(valid_act):
                    vi = np.nonzero(valid_act)[0]
                    disallowed = env.legal_mask[vi, t_actions[vi]] == 0
                    if np.any(disallowed):
                        drop_idx = vi[disallowed]
                        t_actions[drop_idx] = -1
                        t_returns[drop_idx] = 0.0

                scaled_t_ret = np.where(
                    t_actions >= 0, t_returns / self._reward_scales_np, np.float32(0.0)
                ).astype(np.float32, copy=False)
                buf.teacher_action[step].copy_(
                    torch.from_numpy(t_actions).to(device=self.device, dtype=torch.int64)
                )
                buf.teacher_return[step].copy_(
                    torch.from_numpy(scaled_t_ret).to(device=self.device, dtype=torch.float32)
                )

            t0 = time.perf_counter()
            logits, value = self._forward_model(self._cur_near, self._cur_far, self._cur_numbers)
            log_probs = masked_log_probs(logits, self._cur_mask)
            probs = log_probs.exp()
            actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
            action_lp = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            actions_np = actions.to(dtype=torch.int32).cpu().numpy()
            t1 = time.perf_counter()
            t_inf += t1 - t0

            buf.actions[step].copy_(actions)
            buf.log_probs[step].copy_(action_lp)
            buf.values[step].copy_(value.float())

            t2 = time.perf_counter()
            near, far, numbers, mask, reward, done = env.step(actions_np)
            t3 = time.perf_counter()
            t_env += t3 - t2

            # Scale rewards using the *pre-step* episode's reward_scale.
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
            self._upload_obs(near, far, numbers, mask)
            t_copy += time.perf_counter() - t4

            done_idx = np.nonzero(done)[0]
            if done_idx.size > 0:
                episodes_finished += int(done_idx.size)
                if tracker is not None:
                    scores = env.info_score
                    statuses = env.info_status
                    moves = env.info_moves
                    stages = env.info_stage
                    for i in done_idx:
                        tracker.record(int(stages[i]), int(scores[i]), int(statuses[i]), int(moves[i]))

        # Bootstrap value for final state.
        t0 = time.perf_counter()
        _, last_value = self._forward_model(self._cur_near, self._cur_far, self._cur_numbers)
        last_value = last_value.float()
        advantages, returns = compute_gae(
            rewards=buf.rewards,
            values=buf.values,
            dones=buf.dones,
            last_value=last_value,
            gamma=self.cfg.gamma,
            gae_lambda=self.cfg.gae_lambda,
        )
        buf.advantages.copy_(advantages)
        buf.returns.copy_(returns)

        teacher_used_frac = 0.0
        if use_teacher and buf.teacher_action is not None and buf.teacher_return is not None:
            t_valid = buf.teacher_action >= 0
            t_used = t_valid & (buf.teacher_return > buf.returns)
            buf.teacher_used.copy_(t_used)
            n_valid = int(t_valid.sum().item())
            n_used = int(t_used.sum().item())
            teacher_used_frac = (n_used / n_valid) if n_valid > 0 else 0.0

        self._sync_if_cuda()
        t_inf += time.perf_counter() - t0

        return {
            "t_env": t_env,
            "t_inf": t_inf,
            "t_copy": t_copy,
            "t_teacher": t_teacher,
            "teacher_used": teacher_used_frac,
            "episodes_finished": float(episodes_finished),
        }

    def update(self, lr: float, ent_coef: float, teacher_coef: float = 0.0) -> dict[str, float]:
        """Run PPO epochs over the current rollout buffer."""
        self.model.train()
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

        buf = self.buffer
        batch_size = buf.num_steps * buf.num_envs
        mb_size = min(self.cfg.minibatch_size, batch_size)
        micro_cfg = self.cfg.microbatch_size if self.cfg.microbatch_size > 0 else mb_size
        micro_size = min(micro_cfg, mb_size)

        near_flat = buf.near.reshape(batch_size, *buf.near.shape[2:])
        far_flat = buf.far.reshape(batch_size, *buf.far.shape[2:])
        num_flat = buf.numbers.reshape(batch_size, buf.numbers.shape[2])
        mask_flat = buf.legal_mask.reshape(batch_size, buf.legal_mask.shape[2])
        act_flat = buf.actions.reshape(batch_size)
        old_lp_flat = buf.log_probs.reshape(batch_size)
        adv_flat = buf.advantages.reshape(batch_size)
        ret_flat = buf.returns.reshape(batch_size)
        val_flat = buf.values.reshape(batch_size)

        use_teacher = (
            teacher_coef > 0.0
            and buf.teacher_action is not None
            and buf.teacher_used is not None
        )
        t_act_flat = buf.teacher_action.reshape(batch_size) if use_teacher else None
        t_used_flat = buf.teacher_used.reshape(batch_size) if use_teacher else None

        # Explained variance in float32.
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
        total_t_ce = 0.0
        teacher_updates = 0
        updates = 0
        epochs_run = 0
        early_stop = False

        for epoch in range(self.cfg.epochs):
            perm = torch.randperm(batch_size, device=self.device)
            epochs_run += 1
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                mb_n = int(idx.numel())
                # Per-minibatch advantage normalization in float32 across the full minibatch.
                mb_adv_all = adv_flat[idx]
                mb_adv_all = (mb_adv_all - mb_adv_all.mean()) / (mb_adv_all.std(unbiased=False) + 1e-8)

                mb_t_used = t_used_flat[idx] if use_teacher else None
                mb_t_count = int(mb_t_used.sum().item()) if mb_t_used is not None else 0

                self.optimizer.zero_grad(set_to_none=True)
                mb_pg = 0.0
                mb_vf = 0.0
                mb_ent = 0.0
                mb_kl = 0.0
                mb_clip = 0.0
                mb_t_ce = 0.0

                for m_start in range(0, mb_n, micro_size):
                    m_end = min(m_start + micro_size, mb_n)
                    m_idx = idx[m_start:m_end]
                    weight = (m_end - m_start) / mb_n

                    m_near = near_flat[m_idx]
                    m_far = far_flat[m_idx]
                    m_num = num_flat[m_idx]
                    m_mask = mask_flat[m_idx]
                    m_act = act_flat[m_idx]
                    m_old_lp = old_lp_flat[m_idx]
                    m_adv = mb_adv_all[m_start:m_end]
                    m_ret = ret_flat[m_idx]

                    logits, new_value = self._forward_model(m_near, m_far, m_num)

                    # Policy / value / KL math in float32.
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
                    pg2 = -m_adv * torch.clamp(ratio, 1.0 - self.cfg.clip_coef, 1.0 + self.cfg.clip_coef)
                    pg_loss = torch.maximum(pg1, pg2).mean()

                    new_val_f32 = new_value.float()
                    if self.cfg.value_loss == "huber":
                        vf_loss = F.huber_loss(new_val_f32, m_ret, delta=self.cfg.huber_delta)
                    else:
                        vf_loss = F.mse_loss(new_val_f32, m_ret)

                    loss = (pg_loss + self.cfg.vf_coef * vf_loss - ent_coef * entropy) * weight
                    if use_teacher and mb_t_count > 0:
                        m_t_used = mb_t_used[m_start:m_end]
                        if bool(m_t_used.any().item()):
                            m_t_act = t_act_flat[m_idx][m_t_used]
                            m_t_lp = log_probs[m_t_used].gather(-1, m_t_act.unsqueeze(-1)).squeeze(-1)
                            t_ce_contrib = -m_t_lp.sum() / mb_t_count
                            loss = loss + teacher_coef * t_ce_contrib
                            mb_t_ce += float(t_ce_contrib.item())
                    loss.backward()

                    mb_pg += float(pg_loss.item()) * weight
                    mb_vf += float(vf_loss.item()) * weight
                    mb_ent += float(entropy.item()) * weight
                    mb_kl += float(approx_kl.item()) * weight
                    mb_clip += float(clip_frac.item()) * weight

                grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                total_pg += mb_pg
                total_vf += mb_vf
                total_ent += mb_ent
                total_kl += mb_kl
                total_clip += mb_clip
                total_gnorm += float(grad_norm.item())
                if use_teacher and mb_t_count > 0:
                    total_t_ce += mb_t_ce
                    teacher_updates += 1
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
            "teacher_ce": (total_t_ce / teacher_updates) if teacher_updates > 0 else 0.0,
            "explained_var": float(explained_var.item()),
            "epochs_run": float(epochs_run),
            "early_stop": float(1.0 if early_stop else 0.0),
        }
