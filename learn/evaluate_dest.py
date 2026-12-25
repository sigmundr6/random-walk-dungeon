"""Evaluator for DestNet checkpoints and the destination-level greedy policy."""

from __future__ import annotations

import argparse
import copy
import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import dest_env
import dungeon_env
from dest_model import DestNet
from evaluate import (
    QUICK_EVAL_COUNTS,
    STATUS_COLLAPSED,
    STATUS_DEAD,
    STATUS_ESCAPED,
    print_table,
    write_csv,
)
from model import masked_log_probs, masked_sample_or_argmax
from ppo import load_checkpoint


def write_per_level_csv(rows: Sequence[dict[str, Any]], path: str | Path) -> None:
    if not rows:
        return
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "stage",
        "seed",
        "score",
        "greedy",
        "time_units",
        "health_units",
        "gold_spent",
        "damage_taken",
        "final_health",
        "guarded_gold",
    ]
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _ckpt_names(ckpt: dict[str, Any]) -> tuple[list[str] | None, list[str] | None, list[str] | None, list[str] | None]:
    model_cfg = ckpt.get("model_config") or {}
    base_cfg = model_cfg.get("base_config") or {}
    near = ckpt.get("near_channel_names") or base_cfg.get("near_channel_names")
    far = ckpt.get("far_channel_names") or base_cfg.get("far_channel_names")
    num = ckpt.get("number_names") or base_cfg.get("number_names")
    cand = ckpt.get("cand_feature_names") or model_cfg.get("cand_feature_names")
    return (
        list(near) if near is not None else None,
        list(far) if far is not None else None,
        list(num) if num is not None else None,
        list(cand) if cand is not None else None,
    )


def build_dest_model_from_checkpoint(
    ckpt: dict[str, Any],
    device: torch.device,
    channels_last: bool = False,
    allow_grow: bool = True,
) -> DestNet:
    old_near, old_far, old_num, old_cand = _ckpt_names(ckpt)
    cur_near = list(dest_env.NEAR_CHANNEL_NAMES)
    cur_far = list(dest_env.FAR_CHANNEL_NAMES)
    cur_num = list(dest_env.NUMBER_NAMES)
    cur_cand = list(dest_env.DEST_FEATURE_NAMES)

    diffs: list[str] = []
    if old_near is not None and old_near != cur_near:
        diffs.append(f"near ({len(old_near)}->{len(cur_near)})")
    if old_far is not None and old_far != cur_far:
        diffs.append(f"far ({len(old_far)}->{len(cur_far)})")
    if old_num is not None and old_num != cur_num:
        diffs.append(f"numbers ({len(old_num)}->{len(cur_num)})")
    if old_cand is not None and old_cand != cur_cand:
        diffs.append(f"cand ({len(old_cand)}->{len(cur_cand)})")

    if not diffs:
        if "model_config" in ckpt:
            model = DestNet.from_config(ckpt["model_config"])
        else:
            model = DestNet.from_env()
        state = ckpt["model"] if "model" in ckpt else ckpt
        model.load_state_dict(state)
    else:
        if not allow_grow:
            raise ValueError(
                f"Checkpoint channel/feature names do not match current env: {', '.join(diffs)}"
            )
        if "model_config" in ckpt:
            target_cfg = copy.deepcopy(ckpt["model_config"])
            base_cfg = target_cfg.setdefault("base_config", {})
            base_cfg["near_channels"] = dest_env.NEAR_CHANNELS
            base_cfg["near_channel_names"] = cur_near
            base_cfg["far_channels"] = dest_env.FAR_CHANNELS
            base_cfg["far_channel_names"] = cur_far
            base_cfg["num_features"] = dest_env.NUM_FEATURES
            base_cfg["number_names"] = cur_num
            target_cfg["num_cand_features"] = dest_env.DEST_FEATURES
            target_cfg["cand_feature_names"] = cur_cand
            model = DestNet.from_config(target_cfg)
        else:
            model = DestNet.from_env()
        report = model.grow_from(ckpt)
        print(
            f"Grew DestNet checkpoint ({', '.join(diffs)}; "
            f"+{len(report['added_near'])} near, +{len(report['added_far'])} far, "
            f"+{len(report['added_numbers'])} num, +{len(report['added_cand'])} cand)",
            flush=True,
        )

    model.to(device)
    if channels_last:
        model.to(memory_format=torch.channels_last)
    model.eval()
    return model


@torch.no_grad()
def evaluate_dest_stage(
    model: DestNet | None,
    stage: str,
    levels: int,
    seed_start: int = 0,
    sample: bool = False,
    batch_size: int = 512,
    num_threads: int = 0,
    device: torch.device | str = "cuda",
    use_bf16: bool = True,
    channels_last: bool = False,
    max_decisions: int = 10_000,
    torch_generator: torch.Generator | None = None,
    policy: str = "net",
    per_level_out: list[dict[str, Any]] | None = None,
    shop_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate ``model`` (or ``policy='greedy'``) on ``levels`` consecutive seeds of ``stage``."""
    if policy not in ("net", "greedy"):
        raise ValueError(f"Unknown policy {policy!r}; expected 'net' or 'greedy'")
    if policy == "net" and model is None:
        raise ValueError("model is required when policy='net'")

    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    bf16 = bool(use_bf16 and is_cuda)
    map_dtype = torch.bfloat16 if bf16 else torch.float32
    was_training = False
    if model is not None:
        was_training = model.training
        model.eval()

    is_greedy_idx = dest_env.DEST_FEATURE_NAMES.index("is_greedy")

    seeds_all = [seed_start + i for i in range(levels)]
    stages_all = [stage] * levels

    scores = np.zeros(levels, dtype=np.int64)
    golds = np.zeros(levels, dtype=np.int64)
    total_golds = np.zeros(levels, dtype=np.int64)
    statuses = np.zeros(levels, dtype=np.int32)
    moves = np.zeros(levels, dtype=np.int64)
    time_units = np.zeros(levels, dtype=np.int64)
    health_units = np.zeros(levels, dtype=np.int64)
    gold_spent = np.zeros(levels, dtype=np.int64)
    damage_taken = np.zeros(levels, dtype=np.int64)
    final_health = np.zeros(levels, dtype=np.int64)
    guarded_gold = np.zeros(levels, dtype=np.int64)

    t0 = time.perf_counter()
    offset = 0
    while offset < levels:
        end = min(offset + batch_size, levels)
        n = end - offset
        b_stages = stages_all[offset:end]
        b_seeds = seeds_all[offset:end]

        with dest_env.DestEnv.eval(b_stages, b_seeds, num_threads=num_threads) as env:
            if shop_overrides:
                env.set_shop_overrides(**shop_overrides)
            near, far, numbers, mask, cand, pair, cell = env.reset()
            ever_done = np.zeros(n, dtype=bool)
            for _ in range(max_decisions):
                if policy == "greedy":
                    has_greedy = (mask[:, 1] == 1) & (cand[:, 1, is_greedy_idx] > 0.5)
                    actions_np = np.where(has_greedy, 1, 0).astype(np.int32)
                else:
                    near_t = torch.from_numpy(near).to(device=dev, dtype=map_dtype)
                    far_t = torch.from_numpy(far).to(device=dev, dtype=map_dtype)
                    num_t = torch.from_numpy(numbers).to(device=dev, dtype=torch.float32)
                    mask_t = torch.from_numpy(mask).to(device=dev, dtype=torch.bool)
                    cand_t = torch.from_numpy(cand).to(device=dev, dtype=torch.float32)
                    pair_t = torch.from_numpy(pair).to(device=dev, dtype=torch.float32)
                    cell_t = torch.from_numpy(cell).to(device=dev, dtype=torch.int32)
                    if channels_last:
                        near_t = near_t.to(memory_format=torch.channels_last)
                        far_t = far_t.to(memory_format=torch.channels_last)

                    with torch.amp.autocast(
                        device_type=dev.type, dtype=torch.bfloat16, enabled=bf16
                    ):
                        logits, _ = model(near_t, far_t, num_t, mask_t, cand_t, pair_t, cell_t)

                    if sample and torch_generator is not None:
                        log_p = masked_log_probs(logits, mask_t)
                        probs = log_p.exp()
                        actions_t = torch.multinomial(
                            probs, num_samples=1, generator=torch_generator
                        ).squeeze(-1)
                    else:
                        actions_t, _, _ = masked_sample_or_argmax(
                            logits, mask_t, deterministic=not sample
                        )
                    actions_np = actions_t.to(dtype=torch.int32).cpu().numpy()

                actions_np[ever_done] = 0
                near, far, numbers, mask, cand, pair, cell, _reward, done = env.step(actions_np)
                newly_done = (done == 1) & (~ever_done)
                if np.any(newly_done):
                    idx = np.nonzero(newly_done)[0]
                    scores[offset + idx] = env.info_score[idx]
                    golds[offset + idx] = env.info_gold[idx]
                    total_golds[offset + idx] = env.info_total_gold[idx]
                    statuses[offset + idx] = env.info_status[idx]
                    moves[offset + idx] = env.info_moves[idx]
                    time_units[offset + idx] = env.info_time_units_bought[idx]
                    health_units[offset + idx] = env.info_health_units_bought[idx]
                    gold_spent[offset + idx] = env.info_gold_spent[idx]
                    damage_taken[offset + idx] = env.info_damage_taken[idx]
                    final_health[offset + idx] = env.info_final_health[idx]
                    guarded_gold[offset + idx] = env.info_guarded_gold[idx]
                    ever_done[idx] = True
                if ever_done.all():
                    break

            if not ever_done.all():
                raise RuntimeError(
                    f"Stage {stage}: {int((~ever_done).sum())} levels did not finish within {max_decisions} decisions"
                )
        offset = end
    eval_sec = time.perf_counter() - t0

    greedy = dungeon_env.greedy_scores_batch(stages_all, seeds_all, num_threads=num_threads).astype(
        np.int64
    )
    optimal: np.ndarray | None = None
    if stage in ("tiny", "shop_tiny"):
        opt_raw = dungeon_env.optimal_scores_batch(
            stages_all, seeds_all, num_threads=num_threads
        ).astype(np.int64)
        if np.all(opt_raw >= 0):
            optimal = opt_raw

    if per_level_out is not None:
        for i in range(levels):
            per_level_out.append(
                {
                    "stage": stage,
                    "seed": int(seeds_all[i]),
                    "score": int(scores[i]),
                    "greedy": int(greedy[i]),
                    "time_units": int(time_units[i]),
                    "health_units": int(health_units[i]),
                    "gold_spent": int(gold_spent[i]),
                    "damage_taken": int(damage_taken[i]),
                    "final_health": int(final_health[i]),
                    "guarded_gold": int(guarded_gold[i]),
                }
            )

    diff = (scores - greedy).astype(np.float64)
    diff_se = float(diff.std(ddof=1) / math.sqrt(levels)) if levels > 1 else 0.0
    score_sum = float(scores.sum())
    greedy_sum = float(greedy.sum())
    ratio_sum = score_sum / greedy_sum if greedy_sum > 0 else float("nan")

    opt_mean: float | None = None
    opt_share: float | None = None
    if optimal is not None:
        opt_sum = float(optimal.sum())
        opt_mean = float(optimal.mean())
        opt_share = score_sum / opt_sum if opt_sum > 0 else float("nan")

    has_gold = total_golds > 0
    gold_share = (
        float(np.mean(golds[has_gold] / total_golds[has_gold])) if np.any(has_gold) else 0.0
    )

    if model is not None and was_training:
        model.train()

    return {
        "stage": stage,
        "levels": int(levels),
        "seed_start": int(seed_start),
        "mean_score": float(scores.mean()),
        "greedy_mean": float(greedy.mean()),
        "ratio_sum": ratio_sum,
        "optimal_mean": opt_mean,
        "opt_share": opt_share,
        "win_rate": float(np.mean(scores > greedy)),
        "tie_rate": float(np.mean(scores == greedy)),
        "loss_rate": float(np.mean(scores < greedy)),
        "escape_rate": float(np.mean(statuses == STATUS_ESCAPED)),
        "death_rate": float(np.mean(statuses == STATUS_DEAD)),
        "collapse_rate": float(np.mean(statuses == STATUS_COLLAPSED)),
        "gold_share": gold_share,
        "diff_mean": float(diff.mean()),
        "diff_se": diff_se,
        "mean_moves": float(moves.mean()),
        "time_units": float(time_units.mean()),
        "health_units": float(health_units.mean()),
        "gold_spent": float(gold_spent.mean()),
        "damage_taken": float(damage_taken.mean()),
        "final_health": float(final_health.mean()),
        "guarded_gold": float(guarded_gold.mean()),
        "bought_share": float(np.mean((time_units + health_units) > 0)),
        "eval_sec": eval_sec,
        "safe_mask": True,
    }


def evaluate_dest_stages(
    model: DestNet | None,
    stages: Sequence[str],
    levels_by_stage: dict[str, int] | int,
    seed_start: int = 0,
    sample: bool = False,
    batch_size: int = 512,
    num_threads: int = 0,
    device: torch.device | str = "cuda",
    use_bf16: bool = True,
    channels_last: bool = False,
    seed: int = 0,
    policy: str = "net",
    per_level_out: list[dict[str, Any]] | None = None,
    shop_overrides: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    gen = None
    if sample and policy == "net":
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
    for stage in stages:
        n = levels_by_stage[stage] if isinstance(levels_by_stage, dict) else int(levels_by_stage)
        results.append(
            evaluate_dest_stage(
                model=model,
                stage=stage,
                levels=n,
                seed_start=seed_start,
                sample=sample,
                batch_size=batch_size,
                num_threads=num_threads,
                device=device,
                use_bf16=use_bf16,
                channels_last=channels_last,
                torch_generator=gen,
                policy=policy,
                per_level_out=per_level_out,
                shop_overrides=shop_overrides,
            )
        )
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a DestNet checkpoint or greedy policy.")
    p.add_argument("checkpoint", nargs="?", default=None, help="Path to checkpoint (.pt)")
    p.add_argument(
        "--policy",
        choices=["net", "greedy"],
        default="net",
        help="Policy to evaluate: 'net' (checkpoint) or 'greedy' (slot 1 if greedy, else exit)",
    )
    p.add_argument(
        "--stages",
        nargs="+",
        default=list(dest_env.STAGE_NAMES),
        choices=list(dest_env.STAGE_NAMES),
        help="Stages to evaluate (default: all)",
    )
    p.add_argument("--levels", type=int, default=1000, help="Levels per stage")
    p.add_argument("--seed-start", type=int, default=0, help="First level seed")
    p.add_argument("--sample", action="store_true", help="Sample actions instead of greedy argmax")
    p.add_argument("--batch-size", type=int, default=512, help="Max concurrent eval environments")
    p.add_argument("--num-threads", type=int, default=0, help="C++ env threads (0 = auto)")
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device",
    )
    p.add_argument("--no-bf16", action="store_true", help="Disable bf16 autocast")
    p.add_argument("--channels-last", action="store_true", help="Use channels_last memory format")
    p.add_argument("--seed", type=int, default=0, help="Sampling seed when --sample is set")
    p.add_argument("--csv", type=str, default=None, help="Optional CSV output path")
    p.add_argument(
        "--per-level-csv",
        type=str,
        default=None,
        help="Optional per-level CSV output path (stage, seed, score, greedy, shop/survival stats)",
    )
    p.add_argument(
        "--shop-set",
        nargs="+",
        metavar="KEY=VALUE",
        default=None,
        help="Override shop settings (e.g. price_scale=1.5 time_stock=1)",
    )
    p.add_argument(
        "--no-buying",
        action="store_true",
        help="Keep shops visible in observations/levels but disable buying candidates",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.policy == "net":
        if not args.checkpoint:
            print("error: checkpoint is required when --policy net", file=sys.stderr)
            return 2
        device = torch.device(args.device)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        ckpt = load_checkpoint(args.checkpoint, device="cpu")
        model = build_dest_model_from_checkpoint(
            ckpt, device=device, channels_last=args.channels_last
        )
        step = ckpt.get("step", "?")
        mode = "sample" if args.sample else "greedy(argmax)"
        print(
            f"Evaluating {args.checkpoint} (step={step}, mode={mode}, "
            f"seeds=[{args.seed_start}, {args.seed_start + args.levels - 1}])"
        )
    else:
        device = torch.device("cpu")
        model = None
        print(
            f"Evaluating policy=greedy "
            f"(seeds=[{args.seed_start}, {args.seed_start + args.levels - 1}])"
        )

    shop_overrides = dest_env.parse_shop_overrides(args.shop_set, no_buying=args.no_buying)
    per_level_rows: list[dict[str, Any]] | None = [] if args.per_level_csv else None
    results = evaluate_dest_stages(
        model=model,
        stages=args.stages,
        levels_by_stage=args.levels,
        seed_start=args.seed_start,
        sample=args.sample,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
        device=device,
        use_bf16=not args.no_bf16,
        channels_last=args.channels_last,
        seed=args.seed,
        policy=args.policy,
        per_level_out=per_level_rows,
        shop_overrides=shop_overrides,
    )
    print_table(results)
    if args.csv:
        write_csv(results, args.csv)
        print(f"Wrote CSV to {args.csv}")
    if args.per_level_csv and per_level_rows is not None:
        write_per_level_csv(per_level_rows, args.per_level_csv)
        print(f"Wrote per-level CSV to {args.per_level_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
