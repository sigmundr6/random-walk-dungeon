"""Evaluator for DungeonNet checkpoints against greedy and exact-solver baselines."""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import dungeon_env
from model import DungeonNet, masked_sample_or_argmax
from ppo import load_checkpoint

# Status values matching src/sim/Level.h.
STATUS_EXPLORING = 0
STATUS_ESCAPED = 1
STATUS_DEAD = 2
STATUS_COLLAPSED = 3

QUICK_EVAL_COUNTS: dict[str, int] = {
    "tiny": 200,
    "small": 200,
    "medium": 200,
    "large": 64,
    "full": 64,
}


def build_model_from_checkpoint(
    ckpt: dict[str, Any], device: torch.device, channels_last: bool = False
) -> DungeonNet:
    if "model_config" in ckpt:
        model = DungeonNet.from_config(ckpt["model_config"])
    else:
        model = DungeonNet.from_env()
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device)
    if channels_last:
        model.to(memory_format=torch.channels_last)
    model.eval()
    return model


@torch.no_grad()
def evaluate_stage(
    model: DungeonNet,
    stage: str,
    levels: int,
    seed_start: int = 0,
    sample: bool = False,
    batch_size: int = 512,
    num_threads: int = 0,
    device: torch.device | str = "cuda",
    use_bf16: bool = True,
    channels_last: bool = False,
    max_steps: int = 10_000,
    torch_generator: torch.Generator | None = None,
    safe_mask: bool = False,
) -> dict[str, Any]:
    """Evaluate ``model`` on ``levels`` consecutive seeds of ``stage`` starting at ``seed_start``."""
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    bf16 = bool(use_bf16 and is_cuda)
    map_dtype = torch.bfloat16 if bf16 else torch.float32
    was_training = model.training
    model.eval()

    seeds_all = [seed_start + i for i in range(levels)]
    stages_all = [stage] * levels

    scores = np.zeros(levels, dtype=np.int64)
    golds = np.zeros(levels, dtype=np.int64)
    total_golds = np.zeros(levels, dtype=np.int64)
    statuses = np.zeros(levels, dtype=np.int32)
    moves = np.zeros(levels, dtype=np.int64)

    t0 = time.perf_counter()
    offset = 0
    while offset < levels:
        end = min(offset + batch_size, levels)
        n = end - offset
        b_stages = stages_all[offset:end]
        b_seeds = seeds_all[offset:end]

        with dungeon_env.DungeonEnv.eval(b_stages, b_seeds, num_threads=num_threads) as env:
            if safe_mask:
                env.set_safe_mask(True)
            near, far, numbers, mask = env.reset()
            ever_done = np.zeros(n, dtype=bool)
            for _ in range(max_steps):
                near_t = torch.from_numpy(near).to(device=dev, dtype=map_dtype)
                far_t = torch.from_numpy(far).to(device=dev, dtype=map_dtype)
                num_t = torch.from_numpy(numbers).to(device=dev, dtype=torch.float32)
                mask_t = torch.from_numpy(mask).to(device=dev, dtype=torch.bool)
                if channels_last:
                    near_t = near_t.to(memory_format=torch.channels_last)
                    far_t = far_t.to(memory_format=torch.channels_last)

                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16):
                    logits, _ = model(near_t, far_t, num_t)

                if sample and torch_generator is not None:
                    from model import masked_log_probs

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
                # Ensure already-finished eval envs always receive legal action 0.
                actions_np[ever_done] = 0

                near, far, numbers, mask, _reward, done = env.step(actions_np)
                newly_done = (done == 1) & (~ever_done)
                if np.any(newly_done):
                    idx = np.nonzero(newly_done)[0]
                    scores[offset + idx] = env.info_score[idx]
                    golds[offset + idx] = env.info_gold[idx]
                    total_golds[offset + idx] = env.info_total_gold[idx]
                    statuses[offset + idx] = env.info_status[idx]
                    moves[offset + idx] = env.info_moves[idx]
                    ever_done[idx] = True
                if ever_done.all():
                    break

            if not ever_done.all():
                raise RuntimeError(
                    f"Stage {stage}: {int((~ever_done).sum())} levels did not finish within {max_steps} steps"
                )
        offset = end
    eval_sec = time.perf_counter() - t0

    greedy = dungeon_env.greedy_scores_batch(stages_all, seeds_all, num_threads=num_threads).astype(np.int64)
    optimal: np.ndarray | None = None
    if stage == "tiny":
        opt_raw = dungeon_env.optimal_scores_batch(stages_all, seeds_all, num_threads=num_threads).astype(
            np.int64
        )
        if np.all(opt_raw >= 0):
            optimal = opt_raw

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
    gold_share = float(np.mean(golds[has_gold] / total_golds[has_gold])) if np.any(has_gold) else 0.0

    if was_training:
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
        "eval_sec": eval_sec,
        "safe_mask": bool(safe_mask),
    }


def evaluate_stages(
    model: DungeonNet,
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
    safe_mask: bool = False,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    gen = None
    if sample:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
    for stage in stages:
        n = levels_by_stage[stage] if isinstance(levels_by_stage, dict) else int(levels_by_stage)
        results.append(
            evaluate_stage(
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
                safe_mask=safe_mask,
            )
        )
    return results


def _fmt_opt(val: float | None, pct: bool = False) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "-"
    return f"{val * 100:.1f}%" if pct else f"{val:.2f}"


def print_table(results: Sequence[dict[str, Any]]) -> None:
    header = (
        f"{'stage':<11} {'n':>5} {'score':>7} {'greedy':>7} {'sum/g':>6} {'diff+/-SE':>13} "
        f"{'opt':>6} {'%opt':>6} {'W/T/L%':>14} {'esc%':>6} {'die%':>6} {'col%':>6} {'gold%':>6} {'moves':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        wtl = f"{r['win_rate']*100:.0f}/{r['tie_rate']*100:.0f}/{r['loss_rate']*100:.0f}"
        diff_str = f"{r['diff_mean']:+.2f}+/-{r['diff_se']:.2f}"
        ratio_str = f"{r['ratio_sum']:.3f}" if not math.isnan(r["ratio_sum"]) else "-"
        print(
            f"{r['stage']:<11} {r['levels']:>5d} {r['mean_score']:>7.2f} {r['greedy_mean']:>7.2f} "
            f"{ratio_str:>6} {diff_str:>13} {_fmt_opt(r['optimal_mean']):>6} "
            f"{_fmt_opt(r['opt_share'], pct=True):>6} {wtl:>14} "
            f"{r['escape_rate']*100:>5.1f}% {r['death_rate']*100:>5.1f}% "
            f"{r['collapse_rate']*100:>5.1f}% {r['gold_share']*100:>5.1f}% {r['mean_moves']:>6.1f}"
        )
    if results and "time_units" in results[0]:
        s_header = (
            f"{'stage':<11} {'t_buy':>6} {'h_buy':>6} {'bought%':>8} "
            f"{'spent':>7} {'dmg':>6} {'end_hp':>7} {'grd_g':>7}"
        )
        print("\nShop / survival stats:\n" + s_header)
        print("-" * len(s_header))
        for r in results:
            print(
                f"{r['stage']:<11} {r['time_units']:>6.2f} {r['health_units']:>6.2f} "
                f"{r['bought_share']*100:>7.1f}% {r['gold_spent']:>7.2f} "
                f"{r['damage_taken']:>6.2f} {r['final_health']:>7.2f} {r['guarded_gold']:>7.2f}"
            )


def write_csv(results: Sequence[dict[str, Any]], path: str | Path) -> None:
    if not results:
        return
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0].keys())
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a DungeonNet checkpoint.")
    p.add_argument("checkpoint", type=str, help="Path to checkpoint (.pt)")
    p.add_argument(
        "--stages",
        nargs="+",
        default=list(dungeon_env.STAGE_NAMES),
        choices=list(dungeon_env.STAGE_NAMES),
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
    p.add_argument("--safe-mask", action="store_true", help="Restrict moves to verified safe routes")
    p.add_argument("--csv", type=str, default=None, help="Optional CSV output path")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ckpt = load_checkpoint(args.checkpoint, device="cpu")
    model = build_model_from_checkpoint(ckpt, device=device, channels_last=args.channels_last)

    step = ckpt.get("step", "?")
    mode = "sample" if args.sample else "greedy(argmax)"
    print(
        f"Evaluating {args.checkpoint} (step={step}, mode={mode}, safe_mask={args.safe_mask}, "
        f"seeds=[{args.seed_start}, {args.seed_start + args.levels - 1}])"
    )
    results = evaluate_stages(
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
        safe_mask=args.safe_mask,
    )
    print_table(results)
    if args.csv:
        write_csv(results, args.csv)
        print(f"Wrote CSV to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
