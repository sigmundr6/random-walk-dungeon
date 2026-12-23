"""Size-independent dungeon policy/value network with checkpoint growth support."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

import dungeon_env

BASE_ACTION_NAMES: tuple[str, ...] = ("up", "down", "left", "right")


def default_action_names(num_actions: int) -> tuple[str, ...]:
    names = list(BASE_ACTION_NAMES[:num_actions])
    while len(names) < num_actions:
        names.append(f"action_{len(names)}")
    return tuple(names)


def _group_norm_groups(channels: int, preferred: int = 8) -> int:
    for g in range(min(preferred, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


def _conv_out_size(size: int, kernel: int = 3, stride: int = 2, padding: int = 1) -> int:
    return (size + 2 * padding - kernel) // stride + 1


def _ortho_init(module: nn.Module, gain: float) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _group_norm(gn: nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
    """Run GroupNorm in the active CUDA autocast dtype to avoid fp32 activation bloat.

    PyTorch's CUDA GroupNorm kernel still accumulates group mean/variance in fp32
    internally while saving bf16/fp16 activations (halving VRAM and speeding up ResBlocks).
    """
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        with torch.amp.autocast("cuda", enabled=False):
            return F.group_norm(
                x.to(dt),
                gn.num_groups,
                gn.weight.to(dt) if gn.weight is not None else None,
                gn.bias.to(dt) if gn.bias is not None else None,
                gn.eps,
            )
    return gn(x)


class PreActResBlock(nn.Module):
    """Pre-activation residual block using GroupNorm and SiLU (no BatchNorm)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = _group_norm_groups(channels)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(_group_norm(self.norm1, x)))
        h = self.conv2(F.silu(_group_norm(self.norm2, h)))
        return x + h


def masked_log_probs(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Compute float32 log-probabilities with illegal actions masked to -inf."""
    mask = legal_mask.bool()
    logits_f32 = logits.float()
    neg_inf = torch.full_like(logits_f32, float("-inf"))
    masked = torch.where(mask, logits_f32, neg_inf)
    return F.log_softmax(masked, dim=-1)


def masked_entropy(log_probs: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Compute float32 entropy per row, safely zeroing out masked actions."""
    mask = legal_mask.bool()
    probs = log_probs.exp()
    safe_lp = torch.where(mask, log_probs, torch.zeros_like(log_probs))
    return -(probs * safe_lp).sum(dim=-1)


def masked_sample_or_argmax(
    logits: torch.Tensor, legal_mask: torch.Tensor, deterministic: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (action, action_log_prob, entropy) in float32 from raw logits and mask."""
    mask = legal_mask.bool()
    log_probs = masked_log_probs(logits, mask)
    probs = log_probs.exp()
    if deterministic:
        actions = torch.where(
            mask, logits.float(), torch.full_like(logits.float(), float("-inf"))
        ).argmax(dim=-1)
    else:
        actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
    action_log_probs = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    safe_lp = torch.where(mask, log_probs, torch.zeros_like(log_probs))
    entropy = -(probs * safe_lp).sum(dim=-1)
    return actions, action_log_probs, entropy


class DungeonNet(nn.Module):
    """Dual-scale CNN + scalar MLP actor-critic with dynamic environment shapes."""

    def __init__(
        self,
        near_channels: int = dungeon_env.NEAR_CHANNELS,
        near_size: int = dungeon_env.NEAR_SIZE,
        far_channels: int = dungeon_env.FAR_CHANNELS,
        far_size: int = dungeon_env.FAR_SIZE,
        num_features: int = dungeon_env.NUM_FEATURES,
        num_actions: int = dungeon_env.NUM_ACTIONS,
        near_channel_names: Sequence[str] | None = None,
        far_channel_names: Sequence[str] | None = None,
        number_names: Sequence[str] | None = None,
        action_names: Sequence[str] | None = None,
        near_width: int = 64,
        near_blocks: int = 5,
        near_down_channels: int = 32,
        far_width: int = 48,
        far_blocks_hi: int = 1,
        far_blocks_lo: int = 3,
        far_down_channels: int = 16,
        num_hidden: int = 64,
        trunk_hidden: int = 512,
        head_hidden: int = 256,
    ) -> None:
        super().__init__()

        self.near_channels = int(near_channels)
        self.near_size = int(near_size)
        self.far_channels = int(far_channels)
        self.far_size = int(far_size)
        self.num_features = int(num_features)
        self.num_actions = int(num_actions)

        self.near_width = int(near_width)
        self.near_blocks_count = int(near_blocks)
        self.near_down_channels = int(near_down_channels)
        self.far_width = int(far_width)
        self.far_blocks_hi_count = int(far_blocks_hi)
        self.far_blocks_lo_count = int(far_blocks_lo)
        self.far_down_channels = int(far_down_channels)
        self.num_hidden = int(num_hidden)
        self.trunk_hidden = int(trunk_hidden)
        self.head_hidden = int(head_hidden)

        if near_channel_names is None:
            if self.near_channels == len(dungeon_env.NEAR_CHANNEL_NAMES):
                near_channel_names = dungeon_env.NEAR_CHANNEL_NAMES
            else:
                near_channel_names = tuple(f"near_{i}" for i in range(self.near_channels))
        if far_channel_names is None:
            if self.far_channels == len(dungeon_env.FAR_CHANNEL_NAMES):
                far_channel_names = dungeon_env.FAR_CHANNEL_NAMES
            else:
                far_channel_names = tuple(f"far_{i}" for i in range(self.far_channels))
        if number_names is None:
            if self.num_features == len(dungeon_env.NUMBER_NAMES):
                number_names = dungeon_env.NUMBER_NAMES
            else:
                number_names = tuple(f"num_{i}" for i in range(self.num_features))
        if action_names is None:
            action_names = default_action_names(self.num_actions)

        self.near_channel_names: tuple[str, ...] = tuple(near_channel_names)
        self.far_channel_names: tuple[str, ...] = tuple(far_channel_names)
        self.number_names: tuple[str, ...] = tuple(number_names)
        self.action_names: tuple[str, ...] = tuple(action_names)

        if len(self.near_channel_names) != self.near_channels:
            raise ValueError("near_channel_names length does not match near_channels")
        if len(self.far_channel_names) != self.far_channels:
            raise ValueError("far_channel_names length does not match far_channels")
        if len(self.number_names) != self.num_features:
            raise ValueError("number_names length does not match num_features")
        if len(self.action_names) != self.num_actions:
            raise ValueError("action_names length does not match num_actions")
        for label, names in (
            ("near_channel_names", self.near_channel_names),
            ("far_channel_names", self.far_channel_names),
            ("number_names", self.number_names),
            ("action_names", self.action_names),
        ):
            if len(set(names)) != len(names):
                raise ValueError(f"{label} contains duplicate names: {names}")

        # Near encoder (default 25x25 -> center 64 + 7x7x32 flatten).
        self.near_cy = self.near_size // 2
        self.near_cx = self.near_size // 2
        near_d1 = _conv_out_size(self.near_size)
        near_d2 = _conv_out_size(near_d1)
        self.near_stem = nn.Conv2d(self.near_channels, self.near_width, kernel_size=3, padding=1)
        self.near_blocks = nn.Sequential(
            *(PreActResBlock(self.near_width) for _ in range(self.near_blocks_count))
        )
        self.near_norm_out = nn.GroupNorm(_group_norm_groups(self.near_width), self.near_width)
        self.near_down = nn.Sequential(
            nn.Conv2d(self.near_width, self.near_down_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(_group_norm_groups(self.near_down_channels), self.near_down_channels),
            nn.SiLU(),
            nn.Conv2d(
                self.near_down_channels, self.near_down_channels, kernel_size=3, stride=2, padding=1
            ),
            nn.GroupNorm(_group_norm_groups(self.near_down_channels), self.near_down_channels),
            nn.SiLU(),
        )
        near_feat_dim = self.near_width + self.near_down_channels * near_d2 * near_d2

        # Far encoder (default 33x33 -> 17x17 -> center 48 + mean 48 + max 48 + 9x9x16 flatten).
        far_d1 = _conv_out_size(self.far_size)
        far_d2 = _conv_out_size(far_d1)
        self.far_cy = far_d1 // 2
        self.far_cx = far_d1 // 2
        self.far_stem = nn.Conv2d(self.far_channels, self.far_width, kernel_size=3, padding=1)
        self.far_blocks_hi = nn.Sequential(
            *(PreActResBlock(self.far_width) for _ in range(self.far_blocks_hi_count))
        )
        self.far_down1_norm = nn.GroupNorm(_group_norm_groups(self.far_width), self.far_width)
        self.far_down1 = nn.Conv2d(
            self.far_width, self.far_width, kernel_size=3, stride=2, padding=1
        )
        self.far_blocks_lo = nn.Sequential(
            *(PreActResBlock(self.far_width) for _ in range(self.far_blocks_lo_count))
        )
        self.far_norm_out = nn.GroupNorm(_group_norm_groups(self.far_width), self.far_width)
        self.far_down2 = nn.Sequential(
            nn.Conv2d(self.far_width, self.far_down_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(_group_norm_groups(self.far_down_channels), self.far_down_channels),
            nn.SiLU(),
        )
        far_feat_dim = self.far_width * 3 + self.far_down_channels * far_d2 * far_d2

        # Numbers encoder.
        self.num_fc1 = nn.Linear(self.num_features, self.num_hidden)
        self.num_fc2 = nn.Linear(self.num_hidden, self.num_hidden)

        # Shared trunk.
        combined_dim = near_feat_dim + far_feat_dim + self.num_hidden
        self.trunk_in = nn.Linear(combined_dim, self.trunk_hidden)
        self.trunk_block = nn.Sequential(
            nn.LayerNorm(self.trunk_hidden),
            nn.Linear(self.trunk_hidden, self.trunk_hidden),
            nn.SiLU(),
            nn.Linear(self.trunk_hidden, self.trunk_hidden),
        )

        # Separate two-layer policy and value heads.
        self.policy_fc1 = nn.Linear(self.trunk_hidden, self.head_hidden)
        self.policy_out = nn.Linear(self.head_hidden, self.num_actions)
        self.value_fc1 = nn.Linear(self.trunk_hidden, self.head_hidden)
        self.value_out = nn.Linear(self.head_hidden, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        hidden_gain = math.sqrt(2.0)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                _ortho_init(m, hidden_gain)
        _ortho_init(self.policy_out, 0.01)
        _ortho_init(self.value_out, 1.0)

    def config_dict(self) -> dict[str, Any]:
        return {
            "near_channels": self.near_channels,
            "near_size": self.near_size,
            "far_channels": self.far_channels,
            "far_size": self.far_size,
            "num_features": self.num_features,
            "num_actions": self.num_actions,
            "near_channel_names": list(self.near_channel_names),
            "far_channel_names": list(self.far_channel_names),
            "number_names": list(self.number_names),
            "action_names": list(self.action_names),
            "near_width": self.near_width,
            "near_blocks": self.near_blocks_count,
            "near_down_channels": self.near_down_channels,
            "far_width": self.far_width,
            "far_blocks_hi": self.far_blocks_hi_count,
            "far_blocks_lo": self.far_blocks_lo_count,
            "far_down_channels": self.far_down_channels,
            "num_hidden": self.num_hidden,
            "trunk_hidden": self.trunk_hidden,
            "head_hidden": self.head_hidden,
        }

    def names_dict(self) -> dict[str, list[str]]:
        return {
            "near_channel_names": list(self.near_channel_names),
            "far_channel_names": list(self.far_channel_names),
            "number_names": list(self.number_names),
            "action_names": list(self.action_names),
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "DungeonNet":
        return cls(**config)

    @classmethod
    def from_env(cls) -> "DungeonNet":
        return cls(
            near_channels=dungeon_env.NEAR_CHANNELS,
            near_size=dungeon_env.NEAR_SIZE,
            far_channels=dungeon_env.FAR_CHANNELS,
            far_size=dungeon_env.FAR_SIZE,
            num_features=dungeon_env.NUM_FEATURES,
            num_actions=dungeon_env.NUM_ACTIONS,
            near_channel_names=dungeon_env.NEAR_CHANNEL_NAMES,
            far_channel_names=dungeon_env.FAR_CHANNEL_NAMES,
            number_names=dungeon_env.NUMBER_NAMES,
            action_names=default_action_names(dungeon_env.NUM_ACTIONS),
        )

    def forward(
        self, near: torch.Tensor, far: torch.Tensor, numbers: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Near encoder.
        hn = self.near_blocks(self.near_stem(near))
        hn = F.silu(_group_norm(self.near_norm_out, hn))
        near_center = hn[:, :, self.near_cy, self.near_cx]
        near_flat = self.near_down(hn).flatten(1)

        # Far encoder.
        hf = self.far_blocks_hi(self.far_stem(far))
        hf = self.far_down1(F.silu(_group_norm(self.far_down1_norm, hf)))
        hf = self.far_blocks_lo(hf)
        hf = F.silu(_group_norm(self.far_norm_out, hf))
        far_center = hf[:, :, self.far_cy, self.far_cx]
        far_mean = hf.mean(dim=(2, 3))
        far_max = hf.amax(dim=(2, 3))
        far_flat = self.far_down2(hf).flatten(1)

        # Numbers encoder.
        hs = F.silu(self.num_fc1(numbers))
        hs = F.silu(self.num_fc2(hs))

        # Trunk.
        h = torch.cat([near_center, near_flat, far_center, far_mean, far_max, far_flat, hs], dim=1)
        h = F.silu(self.trunk_in(h))
        h = h + self.trunk_block(h)
        h = F.silu(h)

        # Heads.
        logits = self.policy_out(F.silu(self.policy_fc1(h)))
        value = self.value_out(F.silu(self.value_fc1(h))).squeeze(-1)
        return logits, value

    def grow_from(
        self,
        source: dict[str, Any],
        near_channel_names: Sequence[str] | None = None,
        far_channel_names: Sequence[str] | None = None,
        number_names: Sequence[str] | None = None,
        action_names: Sequence[str] | None = None,
        new_action_bias: float = -5.0,
    ) -> dict[str, list[str]]:
        """Load weights from a smaller (or reordered-channel) checkpoint or state_dict.

        New input channels receive zero weights and new actions receive zero weight rows
        with bias ``new_action_bias`` (default -5.0) so existing situations behave identically.
        """
        if "model" in source and isinstance(source["model"], dict):
            raw_sd = source["model"]
            model_cfg = source.get("model_config") or {}
            src_near = near_channel_names or source.get("near_channel_names") or model_cfg.get("near_channel_names")
            src_far = far_channel_names or source.get("far_channel_names") or model_cfg.get("far_channel_names")
            src_num = number_names or source.get("number_names") or model_cfg.get("number_names")
            src_act = action_names or source.get("action_names") or model_cfg.get("action_names")
        else:
            raw_sd = source
            src_near = near_channel_names
            src_far = far_channel_names
            src_num = number_names
            src_act = action_names

        # Strip optional torch.compile prefix.
        src_sd: dict[str, torch.Tensor] = {
            (k[10:] if k.startswith("_orig_mod.") else k): v for k, v in raw_sd.items()
        }

        def _require_names(
            provided: Sequence[str] | None, expected_len: int, label: str
        ) -> list[str]:
            if provided is None:
                raise ValueError(
                    f"Source {label} names are required to match channels by name"
                )
            names = list(provided)
            if len(names) != expected_len:
                raise ValueError(
                    f"Source {label} names length {len(names)} != tensor dim {expected_len}"
                )
            return names

        old_near = _require_names(src_near, src_sd["near_stem.weight"].shape[1], "near_channel")
        old_far = _require_names(src_far, src_sd["far_stem.weight"].shape[1], "far_channel")
        old_num = _require_names(src_num, src_sd["num_fc1.weight"].shape[1], "number")
        old_act = _require_names(src_act, src_sd["policy_out.weight"].shape[0], "action")

        new_near_idx = {n: i for i, n in enumerate(self.near_channel_names)}
        new_far_idx = {n: i for i, n in enumerate(self.far_channel_names)}
        new_num_idx = {n: i for i, n in enumerate(self.number_names)}
        new_act_idx = {n: i for i, n in enumerate(self.action_names)}

        for label, old_names, new_map in (
            ("near_channel", old_near, new_near_idx),
            ("far_channel", old_far, new_far_idx),
            ("number", old_num, new_num_idx),
            ("action", old_act, new_act_idx),
        ):
            missing = [n for n in old_names if n not in new_map]
            if missing:
                raise ValueError(f"Old {label} names missing from target model: {missing}")

        dst_sd = self.state_dict()
        missing_keys = set(dst_sd.keys()) - set(src_sd.keys())
        extra_keys = set(src_sd.keys()) - set(dst_sd.keys())
        if missing_keys or extra_keys:
            raise ValueError(
                f"State dict key mismatch: missing={sorted(missing_keys)}, extra={sorted(extra_keys)}"
            )

        with torch.no_grad():
            for key, dst_param in dst_sd.items():
                src_tensor = src_sd[key].to(device=dst_param.device, dtype=dst_param.dtype)
                if key == "near_stem.weight":
                    new_w = torch.zeros_like(dst_param)
                    for oi, name in enumerate(old_near):
                        new_w[:, new_near_idx[name]] = src_tensor[:, oi]
                    dst_param.copy_(new_w)
                elif key == "far_stem.weight":
                    new_w = torch.zeros_like(dst_param)
                    for oi, name in enumerate(old_far):
                        new_w[:, new_far_idx[name]] = src_tensor[:, oi]
                    dst_param.copy_(new_w)
                elif key == "num_fc1.weight":
                    new_w = torch.zeros_like(dst_param)
                    for oi, name in enumerate(old_num):
                        new_w[:, new_num_idx[name]] = src_tensor[:, oi]
                    dst_param.copy_(new_w)
                elif key == "policy_out.weight":
                    new_w = torch.zeros_like(dst_param)
                    for oi, name in enumerate(old_act):
                        new_w[new_act_idx[name]] = src_tensor[oi]
                    dst_param.copy_(new_w)
                elif key == "policy_out.bias":
                    new_b = torch.full_like(dst_param, float(new_action_bias))
                    for oi, name in enumerate(old_act):
                        new_b[new_act_idx[name]] = src_tensor[oi]
                    dst_param.copy_(new_b)
                else:
                    if src_tensor.shape != dst_param.shape:
                        raise ValueError(
                            f"Shape mismatch for {key}: src={tuple(src_tensor.shape)} "
                            f"vs dst={tuple(dst_param.shape)}"
                        )
                    dst_param.copy_(src_tensor)

        return {
            "added_near": [n for n in self.near_channel_names if n not in old_near],
            "added_far": [n for n in self.far_channel_names if n not in old_far],
            "added_numbers": [n for n in self.number_names if n not in old_num],
            "added_actions": [n for n in self.action_names if n not in old_act],
        }
