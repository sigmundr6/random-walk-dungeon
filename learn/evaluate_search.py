"""Evaluator for look-ahead tree search (DestSearch) on top of DestNet."""

from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

import dest_env
import dungeon_env
from dest_model import DestNet
from dest_search import SearchConfig, run_search_eval
from evaluate import (
    STATUS_COLLAPSED,
    STATUS_DEAD,
    STATUS_ESCAPED,
    print_table,
    write_csv,
)
from evaluate_dest import build_dest_model_from_checkpoint, write_per_level_csv
from ppo import load_checkpoint


@torch.no_grad()
def evaluate_search_stage(
    model: DestNet,
    stage: str,
    levels: int,
    seed_start: int = 0,
    sims: int = 32,
    top_m: int = 16,
    leaf: str = "value",
    backup: str = "mean",
    games_parallel: int = 256,
    num_threads: int = 8,
    device: torch.device | str = "cuda",
    use_bf16: bool = True,
    channels_last: bool = False,
    gumbel_scale: float = 0.0,
    max_nodes: int = 65536,
    seed: int = 1,
    single_levels: int = 5,
    per_level_out: list[dict[str, Any]] | None = None,
    shop_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    seeds_all = [seed_start + i for i in range(levels)]
    stages_all = [stage] * levels
    cfg = SearchConfig(
        sims=sims,
        top_m=top_m,
        leaf=leaf,
        backup=backup,
        gumbel_scale=gumbel_scale,
        max_nodes=max_nodes,
        seed=seed,
    )

    t0 = time.perf_counter()
    res = run_search_eval(
        model=model,
        stages=stages_all,
        seeds=seeds_all,
        config=cfg,
        games_parallel=games_parallel,
        num_threads=num_threads,
        device=device,
        use_bf16=use_bf16,
        channels_last=channels_last,
        shop_overrides=shop_overrides,
    )
    eval_sec = time.perf_counter() - t0

    # Measure single-game latency separately on up to `single_levels` levels.
    n_single = min(single_levels, levels)
    ms_per_decision_single = float("nan")
    if n_single > 0:
        t1 = time.perf_counter()
        res_single = run_search_eval(
            model=model,
            stages=stages_all[:n_single],
            seeds=seeds_all[:n_single],
            config=cfg,
            games_parallel=1,
            num_threads=1,
            device=device,
            use_bf16=use_bf16,
            channels_last=channels_last,
            shop_overrides=shop_overrides,
        )
        single_sec = time.perf_counter() - t1
        single_decs = int(res_single["total_decisions"])
        if single_decs > 0:
            ms_per_decision_single = 1000.0 * single_sec / single_decs

    scores = res["scores"]
    golds = res["golds"]
    total_golds = res["total_golds"]
    statuses = res["statuses"]
    moves = res["moves"]
    time_units = res["time_units_bought"]
    health_units = res["health_units_bought"]
    gold_spent = res["gold_spent"]
    damage_taken = res["damage_taken"]
    final_health = res["final_health"]
    guarded_gold = res["guarded_gold"]
    total_decisions = int(res["total_decisions"])
    total_net_evals = int(res["total_net_evals"])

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

    net_evals_per_decision = total_net_evals / total_decisions if total_decisions > 0 else 0.0
    ms_per_decision = 1000.0 * eval_sec / total_decisions if total_decisions > 0 else 0.0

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
        "sims": int(sims),
        "leaf": leaf,
        "backup": backup,
        "net_evals_per_decision": float(net_evals_per_decision),
        "decisions": int(total_decisions),
        "ms_per_decision": float(ms_per_decision),
        "ms_per_decision_single": float(ms_per_decision_single),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate DestNet with look-ahead tree search.")
    p.add_argument("checkpoint", type=str, help="Path to DestNet checkpoint (.pt)")
    p.add_argument(
        "--stages",
        nargs="+",
        default=list(dest_env.STAGE_NAMES),
        choices=list(dest_env.STAGE_NAMES),
        help="Stages to evaluate (space separated)",
    )
    p.add_argument("--levels", type=int, default=1000, help="Levels per stage")
    p.add_argument("--seed-start", type=int, default=0, help="First level seed")
    p.add_argument("--sims", type=int, default=32, help="New simulations per decision (0 = argmax)")
    p.add_argument("--top", type=int, default=16, help="Top-m root actions for sequential halving")
    p.add_argument("--leaf", choices=["value", "playout"], default="value", help="Leaf evaluation mode")
    p.add_argument("--backup", choices=["mean", "max"], default="mean", help="Value backup mode")
    p.add_argument("--games-parallel", type=int, default=256, help="Concurrent games")
    p.add_argument("--num-threads", type=int, default=8, help="C++ threads")
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device",
    )
    p.add_argument("--no-bf16", action="store_true", help="Disable bf16 autocast")
    p.add_argument("--channels-last", action="store_true", help="Use channels_last memory format")
    p.add_argument("--max-nodes", type=int, default=65536, help="Max nodes per tree")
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
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ckpt = load_checkpoint(args.checkpoint, device="cpu")
    model = build_dest_model_from_checkpoint(ckpt, device=device, channels_last=args.channels_last)
    step = ckpt.get("step", "?")
    print(
        f"Evaluating search on {args.checkpoint} (step={step}, sims={args.sims}, top={args.top}, "
        f"leaf={args.leaf}, backup={args.backup}, seeds=[{args.seed_start}, "
        f"{args.seed_start + args.levels - 1}])"
    )

    shop_overrides = dest_env.parse_shop_overrides(args.shop_set, no_buying=args.no_buying)
    results: list[dict[str, Any]] = []
    per_level_rows: list[dict[str, Any]] | None = [] if args.per_level_csv else None
    for stage in args.stages:
        r = evaluate_search_stage(
            model=model,
            stage=stage,
            levels=args.levels,
            seed_start=args.seed_start,
            sims=args.sims,
            top_m=args.top,
            leaf=args.leaf,
            backup=args.backup,
            games_parallel=args.games_parallel,
            num_threads=args.num_threads,
            device=device,
            use_bf16=not args.no_bf16,
            channels_last=args.channels_last,
            max_nodes=args.max_nodes,
            per_level_out=per_level_rows,
            shop_overrides=shop_overrides,
        )
        results.append(r)

    print_table(results)
    print(
        "\nSearch timing:\n"
        f"{'stage':<11} {'decs':>7} {'evals/dec':>10} {'ms/dec':>9} {'ms/dec(1)':>10}"
    )
    print("-" * 52)
    for r in results:
        single_s = (
            f"{r['ms_per_decision_single']:.2f}"
            if not math.isnan(r["ms_per_decision_single"])
            else "-"
        )
        print(
            f"{r['stage']:<11} {r['decisions']:>7d} {r['net_evals_per_decision']:>10.2f} "
            f"{r['ms_per_decision']:>9.3f} {single_s:>10}"
        )
    if args.csv:
        write_csv(results, args.csv)
        print(f"Wrote CSV to {args.csv}")
    if args.per_level_csv and per_level_rows is not None:
        write_per_level_csv(per_level_rows, args.per_level_csv)
        print(f"Wrote per-level CSV to {args.per_level_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
