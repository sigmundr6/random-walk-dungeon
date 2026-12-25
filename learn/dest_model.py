"""Destination-choice policy/value network built on top of DungeonNet's encoder."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

import dest_env
from model import DungeonNet, _group_norm, _ortho_init

DEFAULT_BASE_CKPT = "runs/taught/step2_round3.pt"
_UNUSED_BASE_PREFIXES = ("policy_fc1.", "policy_out.", "value_fc1.", "value_out.")


class DestTransformerLayer(nn.Module):
    """Pre-norm self-attention + FFN with pairwise travel-time bias and slot masking."""

    def __init__(
        self, d_model: int = 128, n_heads: int = 4, d_ff: int = 256, pair_hidden: int = 16
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_model)

        self.pair_fc1 = nn.Linear(2, pair_hidden)
        self.pair_fc2 = nn.Linear(pair_hidden, self.n_heads)
        self.state_to_slot_bias = nn.Parameter(torch.zeros(self.n_heads))
        self.slot_to_state_bias = nn.Parameter(torch.zeros(self.n_heads))
        self.state_to_state_bias = nn.Parameter(torch.zeros(self.n_heads))

        self.norm2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, self.d_model)

    def forward(
        self, x: torch.Tensor, pair: torch.Tensor, slot_mask: torch.Tensor
    ) -> torch.Tensor:
        """Apply one pre-norm transformer block.

        Args:
            x: [B, 1 + S, D] where index 0 is the state token and 1..S are candidate slots.
            pair: [B, S, S] pairwise squashed travel times.
            slot_mask: [B, S] bool tensor (True for valid slots).
        """
        bsz, seq_len, _ = x.shape
        n_slots = seq_len - 1

        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2).float()  # [B, H, L, hd]
        k = k.transpose(1, 2).float()
        v = v.transpose(1, 2).float()

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, L, L]

        # Build additive bias [B, H, L, L] in float32.
        pair_in = torch.stack([pair, pair.transpose(-1, -2)], dim=-1).float()  # [B, S, S, 2]
        pair_bias = self.pair_fc2(F.silu(self.pair_fc1(pair_in)))  # [B, S, S, H]
        pair_bias = pair_bias.permute(0, 3, 1, 2)  # [B, H, S, S]

        attn[:, :, 1:, 1:] = attn[:, :, 1:, 1:] + pair_bias
        attn[:, :, 0, 1:] = attn[:, :, 0, 1:] + self.state_to_slot_bias.view(1, self.n_heads, 1)
        attn[:, :, 1:, 0] = attn[:, :, 1:, 0] + self.slot_to_state_bias.view(1, self.n_heads, 1)
        attn[:, :, 0, 0] = attn[:, :, 0, 0] + self.state_to_state_bias.view(1, self.n_heads)

        # Mask invalid slot keys (state token at col 0 is always valid, preventing NaNs).
        valid_keys = torch.cat(
            [torch.ones((bsz, 1), dtype=torch.bool, device=slot_mask.device), slot_mask.bool()],
            dim=1,
        )  # [B, 1 + S]
        neg_inf = torch.full_like(attn, float("-inf"))
        attn = torch.where(valid_keys.view(bsz, 1, 1, seq_len), attn, neg_inf)

        weights = F.softmax(attn, dim=-1)
        out = torch.matmul(weights, v)  # [B, H, L, hd]
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model).to(x.dtype)
        x = x + self.proj(out)

        h2 = self.norm2(x)
        x = x + self.ff2(F.silu(self.ff1(h2)))
        return x


class DestNet(nn.Module):
    """Permutation-equivariant destination-choice actor-critic reusing DungeonNet's encoder."""

    def __init__(
        self,
        base_config: dict[str, Any] | None = None,
        num_slots: int = dest_env.DEST_SLOTS,
        num_cand_features: int = dest_env.DEST_FEATURES,
        cand_feature_names: Sequence[str] | None = None,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 256,
        value_hidden: int = 256,
        init_greedy_bias: float = 3.0,
        init_exit_bias: float = -3.0,
    ) -> None:
        super().__init__()
        self.base = DungeonNet.from_config(base_config) if base_config is not None else DungeonNet.from_env()
        self.num_slots = int(num_slots)
        self.num_cand_features = int(num_cand_features)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.d_ff = int(d_ff)
        self.value_hidden = int(value_hidden)

        if cand_feature_names is None:
            if self.num_cand_features == len(dest_env.DEST_FEATURE_NAMES):
                cand_feature_names = dest_env.DEST_FEATURE_NAMES
            else:
                cand_feature_names = tuple(f"cand_{i}" for i in range(self.num_cand_features))
        self.cand_feature_names: tuple[str, ...] = tuple(cand_feature_names)
        if len(self.cand_feature_names) != self.num_cand_features:
            raise ValueError("cand_feature_names length does not match num_cand_features")
        self.is_exit_idx = self.cand_feature_names.index("is_exit")
        self.is_greedy_idx = self.cand_feature_names.index("is_greedy")

        # Token embedding MLP: (cand features, near vec, far vec, 2 inside flags) -> d_model.
        token_in_dim = self.num_cand_features + self.base.near_width + self.base.far_width + 2
        self.token_fc1 = nn.Linear(token_in_dim, self.d_model)
        self.token_fc2 = nn.Linear(self.d_model, self.d_model)
        self.state_proj = nn.Linear(self.base.trunk_hidden, self.d_model)

        self.layers = nn.ModuleList(
            [DestTransformerLayer(d_model=self.d_model, n_heads=self.n_heads, d_ff=self.d_ff) for _ in range(self.n_layers)]
        )
        self.final_norm = nn.LayerNorm(self.d_model)

        # Output policy scoring heads.
        self.logit_lin = nn.Linear(self.d_model, 1)
        self.logit_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.logit_k = nn.Linear(self.d_model, self.d_model, bias=False)
        self.greedy_bias = nn.Parameter(torch.tensor(float(init_greedy_bias), dtype=torch.float32))
        self.exit_bias = nn.Parameter(torch.tensor(float(init_exit_bias), dtype=torch.float32))

        # Value head on concat(state_token, h).
        self.value_fc1 = nn.Linear(self.d_model + self.base.trunk_hidden, self.value_hidden)
        self.value_out = nn.Linear(self.value_hidden, 1)

        self._init_new_weights()

    def _init_new_weights(self) -> None:
        hidden_gain = math.sqrt(2.0)
        for name, module in self.named_modules():
            if name == "base" or name.startswith("base."):
                continue
            if isinstance(module, nn.Linear):
                _ortho_init(module, hidden_gain)
        _ortho_init(self.logit_lin, 0.01)
        _ortho_init(self.logit_q, 0.01)
        _ortho_init(self.logit_k, 0.01)
        _ortho_init(self.value_out, 1.0)

    def load_base(self, checkpoint: str | Path | dict[str, Any]) -> None:
        """Load a move-by-move DungeonNet checkpoint into ``self.base``."""
        if isinstance(checkpoint, (str, Path)):
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        else:
            ckpt = checkpoint
        raw_sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        cleaned = {
            (k[10:] if k.startswith("_orig_mod.") else k): v for k, v in raw_sd.items()
        }
        self.base.load_state_dict(cleaned, strict=True)

    def base_encoder_parameters(self) -> list[nn.Parameter]:
        """Trainable parameters of ``self.base``, excluding unused policy/value heads."""
        params: list[nn.Parameter] = []
        for name, p in self.base.named_parameters():
            if name.startswith(_UNUSED_BASE_PREFIXES):
                continue
            if p.requires_grad:
                params.append(p)
        return params

    def new_parameters(self) -> list[nn.Parameter]:
        """Trainable parameters added for destination choice."""
        params: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if name.startswith("base."):
                continue
            if p.requires_grad:
                params.append(p)
        return params

    def trainable_parameters(self) -> list[nn.Parameter]:
        return self.new_parameters() + self.base_encoder_parameters()

    def optimizer_param_groups(
        self, lr: float, base_lr_mult: float = 0.25
    ) -> list[dict[str, Any]]:
        """Two param groups: new destination parts at ``lr``, base encoder at ``lr * base_lr_mult``."""
        return [
            {"params": self.new_parameters(), "lr": float(lr), "lr_mult": 1.0},
            {
                "params": self.base_encoder_parameters(),
                "lr": float(lr) * float(base_lr_mult),
                "lr_mult": float(base_lr_mult),
            },
        ]

    def encode(
        self, near: torch.Tensor, far: torch.Tensor, numbers: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run ``self.base`` submodules and return ``(h [B,512], hn [B,64,25,25], hf [B,48,17,17])``."""
        b = self.base
        # Near encoder.
        hn = b.near_blocks(b.near_stem(near))
        hn = F.silu(_group_norm(b.near_norm_out, hn))
        near_center = hn[:, :, b.near_cy, b.near_cx]
        near_flat = b.near_down(hn).flatten(1)

        # Far encoder.
        hf = b.far_blocks_hi(b.far_stem(far))
        hf = b.far_down1(F.silu(_group_norm(b.far_down1_norm, hf)))
        hf = b.far_blocks_lo(hf)
        hf = F.silu(_group_norm(b.far_norm_out, hf))
        far_center = hf[:, :, b.far_cy, b.far_cx]
        far_mean = hf.mean(dim=(2, 3))
        far_max = hf.amax(dim=(2, 3))
        far_flat = b.far_down2(hf).flatten(1)

        # Numbers encoder.
        hs = F.silu(b.num_fc1(numbers))
        hs = F.silu(b.num_fc2(hs))

        # Trunk.
        h = torch.cat([near_center, near_flat, far_center, far_mean, far_max, far_flat, hs], dim=1)
        h = F.silu(b.trunk_in(h))
        h = h + b.trunk_block(h)
        h = F.silu(h)
        return h, hn, hf

    def gather_spatial(
        self, hn: torch.Tensor, hf: torch.Tensor, cell: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather near/far feature vectors at ``cell`` indices with zeros for outside cells.

        Args:
            hn: [B, Cn, Hn, Wn]
            hf: [B, Cf, Hf_lo, Wf_lo] (after stride-2 far_down1)
            cell: [B, S, 2] int32/int64 containing (near_row*near_size+near_col, far_row*far_size+far_col)
                  or -1 when outside.
        """
        bsz, n_slots, _ = cell.shape
        near_idx = cell[:, :, 0].long()
        far_idx = cell[:, :, 1].long()

        near_inside = near_idx >= 0  # [B, S]
        safe_near_idx = near_idx.clamp(min=0)
        cn = hn.shape[1]
        hn_flat = hn.flatten(2)  # [B, Cn, Hn*Wn]
        near_vec = hn_flat.gather(
            2, safe_near_idx.unsqueeze(1).expand(bsz, cn, n_slots)
        ).transpose(1, 2)  # [B, S, Cn]
        near_vec = near_vec * near_inside.unsqueeze(-1).to(near_vec.dtype)

        far_inside = far_idx >= 0  # [B, S]
        safe_far_idx = far_idx.clamp(min=0)
        far_size = self.base.far_size
        far_row = safe_far_idx // far_size
        far_col = safe_far_idx % far_size
        hf_h, hf_w = hf.shape[-2], hf.shape[-1]
        far_lo_row = (far_row // 2).clamp(max=hf_h - 1)
        far_lo_col = (far_col // 2).clamp(max=hf_w - 1)
        far_lo_idx = far_lo_row * hf_w + far_lo_col
        cf = hf.shape[1]
        hf_flat = hf.flatten(2)  # [B, Cf, hf_h*hf_w]
        far_vec = hf_flat.gather(
            2, far_lo_idx.unsqueeze(1).expand(bsz, cf, n_slots)
        ).transpose(1, 2)  # [B, S, Cf]
        far_vec = far_vec * far_inside.unsqueeze(-1).to(far_vec.dtype)

        return near_vec, far_vec, near_inside, far_inside

    def forward(
        self,
        near: torch.Tensor,
        far: torch.Tensor,
        numbers: torch.Tensor,
        mask: torch.Tensor,
        cand: torch.Tensor,
        pair: torch.Tensor,
        cell: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, hn, hf = self.encode(near, far, numbers)
        near_vec, far_vec, near_inside, far_inside = self.gather_spatial(hn, hf, cell)

        dt = h.dtype
        flags = torch.stack([near_inside, far_inside], dim=-1).to(dt)
        tok_in = torch.cat([cand.to(dt), near_vec.to(dt), far_vec.to(dt), flags], dim=-1)
        slot_tok = F.silu(self.token_fc1(tok_in))
        slot_tok = F.silu(self.token_fc2(slot_tok))
        mask_bool = mask.bool()
        slot_tok = slot_tok * mask_bool.unsqueeze(-1).to(dt)

        state_tok = self.state_proj(h).unsqueeze(1)  # [B, 1, D]
        tokens = torch.cat([state_tok, slot_tok], dim=1)  # [B, 1 + S, D]

        for layer in self.layers:
            tokens = layer(tokens, pair, mask_bool)

        tokens = self.final_norm(tokens)
        state_out = tokens[:, 0, :].float()  # [B, D]
        slot_out = tokens[:, 1:, :].float()  # [B, S, D]

        # Run output heads in float32 for clean precision under bf16 autocast.
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            lin_term = self.logit_lin(slot_out).squeeze(-1)  # [B, S]
            q_state = self.logit_q(state_out).unsqueeze(1)  # [B, 1, D]
            k_slot = self.logit_k(slot_out)  # [B, S, D]
            dot_term = (q_state * k_slot).sum(dim=-1) / math.sqrt(self.d_model)

            is_greedy = cand[:, :, self.is_greedy_idx].float()
            is_exit = cand[:, :, self.is_exit_idx].float()
            logits = lin_term + dot_term + self.greedy_bias.float() * is_greedy + self.exit_bias.float() * is_exit

            val_in = torch.cat([state_out, h.float()], dim=-1)
            value = self.value_out(F.silu(self.value_fc1(val_in))).squeeze(-1)

        return logits, value

    def config_dict(self) -> dict[str, Any]:
        return {
            "base_config": self.base.config_dict(),
            "num_slots": self.num_slots,
            "num_cand_features": self.num_cand_features,
            "cand_feature_names": list(self.cand_feature_names),
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "d_ff": self.d_ff,
            "value_hidden": self.value_hidden,
        }

    def names_dict(self) -> dict[str, list[str]]:
        return {
            **self.base.names_dict(),
            "cand_feature_names": list(self.cand_feature_names),
        }

    def grow_from(self, source: dict[str, Any]) -> dict[str, list[str]]:
        """Load weights from a DestNet checkpoint with fewer/reordered channels or candidate features.

        Grows ``self.base`` using ``DungeonNet.grow_from`` (matching input channels by name) and
        gives newly added candidate features zero columns in ``token_fc1.weight`` while preserving
        the near_vec, far_vec, and inside-flag columns verbatim.
        """
        raw_sd = source["model"] if ("model" in source and isinstance(source["model"], dict)) else source
        src_sd: dict[str, torch.Tensor] = {
            (k[10:] if k.startswith("_orig_mod.") else k): v for k, v in raw_sd.items()
        }
        model_cfg = source.get("model_config") or {}
        base_cfg = model_cfg.get("base_config") or {}

        old_base_sd = {k[5:]: v for k, v in src_sd.items() if k.startswith("base.")}
        old_near = source.get("near_channel_names") or base_cfg.get("near_channel_names")
        old_far = source.get("far_channel_names") or base_cfg.get("far_channel_names")
        old_num = source.get("number_names") or base_cfg.get("number_names")
        old_act = source.get("action_names") or base_cfg.get("action_names")
        base_report = self.base.grow_from(
            old_base_sd,
            near_channel_names=old_near,
            far_channel_names=old_far,
            number_names=old_num,
            action_names=old_act,
        )

        old_cand = source.get("cand_feature_names") or model_cfg.get("cand_feature_names")
        if old_cand is None:
            raise ValueError("Source cand_feature_names are required to grow DestNet")
        old_cand = list(old_cand)
        old_cand_dim = len(old_cand)
        new_cand_dim = self.num_cand_features
        tail_dim = self.base.near_width + self.base.far_width + 2

        src_fc1 = src_sd["token_fc1.weight"]
        if src_fc1.shape[1] != old_cand_dim + tail_dim:
            raise ValueError(
                f"token_fc1.weight input dim mismatch: got {src_fc1.shape[1]}, "
                f"expected {old_cand_dim} + {tail_dim}"
            )
        new_cand_idx = {n: i for i, n in enumerate(self.cand_feature_names)}
        missing_cand = [n for n in old_cand if n not in new_cand_idx]
        if missing_cand:
            raise ValueError(f"Old cand_feature_names missing from target model: {missing_cand}")

        dst_sd = self.state_dict()
        dst_non_base = {k for k in dst_sd if not k.startswith("base.")}
        src_non_base = {k for k in src_sd if not k.startswith("base.")}
        missing_keys = dst_non_base - src_non_base
        extra_keys = src_non_base - dst_non_base
        if missing_keys or extra_keys:
            raise ValueError(
                f"DestNet state dict key mismatch: missing={sorted(missing_keys)}, "
                f"extra={sorted(extra_keys)}"
            )

        with torch.no_grad():
            for key in dst_non_base:
                dst_param = dst_sd[key]
                src_tensor = src_sd[key].to(device=dst_param.device, dtype=dst_param.dtype)
                if key == "token_fc1.weight":
                    new_w = torch.zeros_like(dst_param)
                    for oi, name in enumerate(old_cand):
                        new_w[:, new_cand_idx[name]] = src_tensor[:, oi]
                    new_w[:, new_cand_dim:] = src_tensor[:, old_cand_dim:]
                    dst_param.copy_(new_w)
                else:
                    if src_tensor.shape != dst_param.shape:
                        raise ValueError(
                            f"Shape mismatch for {key}: src={tuple(src_tensor.shape)} "
                            f"vs dst={tuple(dst_param.shape)}"
                        )
                    dst_param.copy_(src_tensor)

        return {
            **base_report,
            "added_cand": [n for n in self.cand_feature_names if n not in old_cand],
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "DestNet":
        return cls(**config)

    @classmethod
    def from_env(
        cls,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 256,
        value_hidden: int = 256,
    ) -> "DestNet":
        return cls(
            base_config=DungeonNet.from_env().config_dict(),
            num_slots=dest_env.DEST_SLOTS,
            num_cand_features=dest_env.DEST_FEATURES,
            cand_feature_names=dest_env.DEST_FEATURE_NAMES,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            value_hidden=value_hidden,
        )
