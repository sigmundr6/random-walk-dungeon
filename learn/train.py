"""PPO training CLI with curriculum scheduling, logging, quick eval, and atomic resume."""

from __future__ import annotations

import argparse
import csv
import json
import math
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import dungeon_env
from evaluate import QUICK_EVAL_COUNTS, evaluate_stages
from model import DungeonNet
from ppo import (
    BASE_STAGE_NAMES,
    EpisodeTracker,
    PPOConfig,
    PPOTrainer,
    atomic_torch_save,
    curriculum_weights,
    get_rng_state,
    linear_schedule,
    load_checkpoint,
    set_global_seeds,
    set_rng_state,
    teacher_schedule,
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


def build_log_fieldnames() -> list[str]:
    fields = [
        "iter",
        "steps",
        "wall_sec",
        "sps",
        "t_env",
        "t_inf",
        "t_copy",
        "t_upd",
        "t_teacher",
        "episodes",
        "epochs_run",
        "early_stop",
        "lr",
        "ent_coef",
        "teacher_coef",
        "teacher_ce",
        "teacher_used",
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "clip_frac",
        "explained_var",
        "grad_norm",
    ]
    for s in BASE_STAGE_NAMES:
        fields.append(f"w_{s}")
    for s in BASE_STAGE_NAMES:
        fields.append(f"share_{s}")
    for s in BASE_STAGE_NAMES:
        fields.append(f"score_{s}")
    for s in BASE_STAGE_NAMES:
        fields.append(f"esc_{s}")
    return fields


def build_eval_fieldnames() -> list[str]:
    fields = ["step", "iter", "wall_sec", "mean_ratio_sum"]
    for s in BASE_STAGE_NAMES:
        fields.extend([f"{s}_score", f"{s}_greedy", f"{s}_ratio", f"{s}_esc", f"{s}_opt_share"])
    return fields


def make_checkpoint_payload(
    model: DungeonNet,
    optimizer: torch.optim.Optimizer,
    step: int,
    iteration: int,
    best_score: float,
    args_dict: dict[str, Any],
    tracker: EpisodeTracker,
    next_eval_step: int,
    teacher_rng_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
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
        "tracker": {
            "scores": [list(q) for q in tracker.scores],
            "escapes": [list(q) for q in tracker.escapes],
            "moves": [list(q) for q in tracker.moves],
            "recent_episodes": list(tracker.recent_episodes),
        },
        "git_commit": _git_commit(),
    }
    if teacher_rng_state is not None:
        payload["teacher_rng"] = teacher_rng_state
    return payload


def restore_tracker(tracker: EpisodeTracker, data: dict[str, Any] | None) -> None:
    if not data:
        return
    for i, q in enumerate(tracker.scores):
        if i < len(data.get("scores", [])):
            q.extend(data["scores"][i])
    for i, q in enumerate(tracker.escapes):
        if i < len(data.get("escapes", [])):
            q.extend(data["escapes"][i])
    for i, q in enumerate(tracker.moves):
        if i < len(data.get("moves", [])):
            q.extend(data["moves"][i])
    tracker.recent_episodes.extend(tuple(x) for x in data.get("recent_episodes", []))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DungeonNet with PPO.")
    p.add_argument("--name", type=str, default=None, help="Run name under runs/<name>")
    p.add_argument("--run-dir", type=str, default=None, help="Explicit run output directory")
    p.add_argument("--resume", action="store_true", help="Resume from <run-dir>/last.pt")
    p.add_argument("--grow-from", type=str, default=None, help="Initialize weights from smaller ckpt")

    p.add_argument("--total-steps", type=int, default=50_000_000, help="Total environment steps")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--num-steps", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch-size", type=int, default=4096)
    p.add_argument(
        "--microbatch-size",
        type=int,
        default=256,
        help="Microbatch size accumulated into minibatch-size (0 = no accumulation)",
    )

    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=3e-5)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--ent-end", type=float, default=0.001)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--value-loss", choices=["mse", "huber"], default="mse")
    p.add_argument("--huber-delta", type=float, default=1.0)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--adam-eps", type=float, default=1e-5)

    p.add_argument(
        "--stage-weights",
        type=float,
        nargs=dungeon_env.BASE_STAGE_COUNT,
        default=None,
        help="Optional fixed weights for (tiny small medium large full), overriding curriculum",
    )
    p.add_argument(
        "--vary-conditions",
        action="store_true",
        help="Give each training dungeon its own time limit and danger",
    )
    p.add_argument(
        "--safe-mask",
        action="store_true",
        help="Only offer moves with a verified safe route to the exit in time",
    )
    p.add_argument(
        "--teacher-frac",
        type=float,
        default=0.0,
        help="Fraction of environments labelled by the greedy teacher per step (0 = off)",
    )
    p.add_argument(
        "--teacher-coef",
        type=float,
        default=0.0,
        help="Initial weight on the greedy teacher cross-entropy loss (0 = off)",
    )
    p.add_argument(
        "--teacher-until",
        type=float,
        default=0.6,
        help="Fraction of total steps at which teacher weight fades linearly to 0",
    )
    p.add_argument(
        "--eval-stages",
        nargs="+",
        default=list(BASE_STAGE_NAMES),
        choices=list(dungeon_env.STAGE_NAMES),
        help="Stages to run during quick evaluation (default: 5 base stages)",
    )
    p.add_argument("--eval-every", type=int, default=2_000_000, help="Quick eval interval in steps")
    p.add_argument("--eval-seed-start", type=int, default=10_000, help="First seed for quick eval")
    p.add_argument("--eval-at-start", action="store_true", help="Run a quick eval before step 0")
    p.add_argument("--save-every-sec", type=float, default=180.0, help="Save last.pt interval (s)")
    p.add_argument("--max-seconds", type=float, default=0.0, help="Optional wall-clock limit (0 = off)")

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
    model: DungeonNet,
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
    safe_mask: bool = False,
) -> tuple[float, list[dict[str, Any]]]:
    levels_map = {s: QUICK_EVAL_COUNTS.get(s, 64) for s in stages}
    results = evaluate_stages(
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
        safe_mask=safe_mask,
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
    for s in BASE_STAGE_NAMES:
        if s in by_stage:
            r = by_stage[s]
            row[f"{s}_score"] = f"{r['mean_score']:.2f}"
            row[f"{s}_greedy"] = f"{r['greedy_mean']:.2f}"
            row[f"{s}_ratio"] = f"{r['ratio_sum']:.4f}" if not math.isnan(r["ratio_sum"]) else ""
            row[f"{s}_esc"] = f"{r['escape_rate']:.4f}"
            row[f"{s}_opt_share"] = _fmt_float(r["opt_share"], ".4f")
            opt_txt = f" opt={r['opt_share']*100:.1f}%" if r["opt_share"] is not None else ""
            parts.append(
                f"{s}:{r['mean_score']:.1f}/{r['greedy_mean']:.1f}({r['ratio_sum']:.2f}){opt_txt}"
            )
    eval_writer.writerow(row)
    eval_file.flush()
    print(" | ".join(parts), flush=True)
    return mean_ratio, results


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        name = args.name or datetime.now().strftime("ppo_%Y%m%d_%H%M%S")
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
        print(f"Resuming from {last_ckpt_path} at step {ckpt['step']:,} (iter {ckpt['iter']})", flush=True)

    # Seed before model creation so fresh runs are deterministic.
    set_global_seeds(args.seed)

    if ckpt is not None and "model_config" in ckpt:
        model = DungeonNet.from_config(ckpt["model_config"])
        model.load_state_dict(ckpt["model"])
    else:
        model = DungeonNet.from_env()
        if args.grow_from:
            src_ckpt = load_checkpoint(args.grow_from, device="cpu")
            diff = model.grow_from(src_ckpt)
            print(f"Grew model from {args.grow_from}: {diff}", flush=True)

    ppo_cfg = PPOConfig(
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
        ent_start=args.ent_coef,
        ent_end=args.ent_end,
        vf_coef=args.vf_coef,
        value_loss=args.value_loss,
        huber_delta=args.huber_delta,
        max_grad_norm=args.max_grad_norm,
        target_kl=args.target_kl,
        adam_eps=args.adam_eps,
        use_bf16=not args.no_bf16,
        channels_last=args.channels_last,
        teacher_frac=args.teacher_frac,
        teacher_coef_start=args.teacher_coef,
        teacher_coef_end=0.0,
    )

    trainer = PPOTrainer(model=model, cfg=ppo_cfg, device=device)
    tracker = EpisodeTracker(num_stages=dungeon_env.BASE_STAGE_COUNT, window_per_stage=200)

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
        restore_tracker(tracker, ckpt.get("tracker"))
        if "rng" in ckpt:
            set_rng_state(ckpt["rng"])
        if "teacher_rng" in ckpt:
            trainer.set_teacher_rng_state(ckpt["teacher_rng"])

    args_dict = vars(args).copy()
    meta = {
        "args": args_dict,
        "git_commit": _git_commit(),
        "model_config": model.config_dict(),
        "env": {
            "near_shape": [dungeon_env.NEAR_CHANNELS, dungeon_env.NEAR_SIZE, dungeon_env.NEAR_SIZE],
            "far_shape": [dungeon_env.FAR_CHANNELS, dungeon_env.FAR_SIZE, dungeon_env.FAR_SIZE],
            "num_features": dungeon_env.NUM_FEATURES,
            "num_actions": dungeon_env.NUM_ACTIONS,
            "stage_names": list(dungeon_env.STAGE_NAMES),
            "base_stage_count": dungeon_env.BASE_STAGE_COUNT,
        },
        "torch": torch.__version__,
        "cuda": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "rollout_buffer_mib": round(trainer.buffer.nbytes / (1024 * 1024), 1),
        "param_count": sum(p.numel() for p in model.parameters()),
    }
    cfg_path = run_dir / ("config_resume.json" if args.resume else "config.json")
    cfg_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"Run dir: {run_dir} | params: {meta['param_count']:,} | "
        f"rollout buffer: {meta['rollout_buffer_mib']:.1f} MiB | "
        f"device: {device} | bf16: {trainer.use_bf16} | channels_last: {args.channels_last}",
        flush=True,
    )

    fixed_weights = list(args.stage_weights) if args.stage_weights is not None else None
    init_weights = (
        fixed_weights if fixed_weights is not None else curriculum_weights(total_step / max(1, args.total_steps))
    )
    # Offset env seed on resume so continued training draws fresh levels rather than replaying step 0.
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
            teacher_rng_state=trainer.get_teacher_rng_state(),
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
                teacher_rng_state=trainer.get_teacher_rng_state(),
            )
            atomic_torch_save(payload, best_ckpt_path)
            print(f"  -> new best.pt (mean_ratio={best_score:.4f})", flush=True)

    try:
        with dungeon_env.DungeonEnv.train(
            num_envs=args.num_envs,
            num_threads=args.num_threads,
            seed=env_seed,
            stage_weights=init_weights,
        ) as env:
            env.set_vary_conditions(args.vary_conditions)
            env.set_safe_mask(args.safe_mask)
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
                    safe_mask=args.safe_mask,
                )
                _maybe_update_best(mean_ratio)

            while total_step < args.total_steps and not stop_requested:
                frac = total_step / max(1, args.total_steps)
                weights = fixed_weights if fixed_weights is not None else curriculum_weights(frac)
                env.set_stage_weights(weights)

                lr = linear_schedule(args.lr, args.lr_end, frac)
                ent_coef = linear_schedule(args.ent_coef, args.ent_end, frac)
                teacher_coef = teacher_schedule(args.teacher_coef, args.teacher_until, frac)

                iter_t0 = time.perf_counter()
                roll_stats = trainer.collect_rollout(
                    env=env,
                    obs_initialized=obs_initialized,
                    tracker=tracker,
                    teacher_coef=teacher_coef,
                )
                obs_initialized = True
                upd_stats = trainer.update(lr=lr, ent_coef=ent_coef, teacher_coef=teacher_coef)
                iter_dt = time.perf_counter() - iter_t0

                # Sanity check for NaNs.
                for k in ("policy_loss", "value_loss", "entropy", "approx_kl"):
                    if not math.isfinite(upd_stats[k]):
                        _save_last()
                        raise FloatingPointError(f"Non-finite {k}={upd_stats[k]} at step {total_step}")

                total_step += steps_per_iter
                iteration += 1
                sps = steps_per_iter / max(1e-9, iter_dt)
                wall_sec = time.perf_counter() - start_time
                shares = tracker.stage_step_shares()

                row: dict[str, Any] = {
                    "iter": iteration,
                    "steps": total_step,
                    "wall_sec": f"{wall_sec:.2f}",
                    "sps": f"{sps:.0f}",
                    "t_env": f"{roll_stats['t_env']:.3f}",
                    "t_inf": f"{roll_stats['t_inf']:.3f}",
                    "t_copy": f"{roll_stats['t_copy']:.3f}",
                    "t_upd": f"{upd_stats['t_upd']:.3f}",
                    "t_teacher": f"{roll_stats['t_teacher']:.3f}",
                    "episodes": int(roll_stats["episodes_finished"]),
                    "epochs_run": int(upd_stats["epochs_run"]),
                    "early_stop": int(upd_stats["early_stop"]),
                    "lr": f"{lr:.6g}",
                    "ent_coef": f"{ent_coef:.6g}",
                    "teacher_coef": f"{teacher_coef:.6g}",
                    "teacher_ce": f"{upd_stats['teacher_ce']:.5f}",
                    "teacher_used": f"{roll_stats['teacher_used']:.4f}",
                    "policy_loss": f"{upd_stats['policy_loss']:.5f}",
                    "value_loss": f"{upd_stats['value_loss']:.5f}",
                    "entropy": f"{upd_stats['entropy']:.5f}",
                    "approx_kl": f"{upd_stats['approx_kl']:.5f}",
                    "clip_frac": f"{upd_stats['clip_frac']:.4f}",
                    "explained_var": f"{upd_stats['explained_var']:.4f}",
                    "grad_norm": f"{upd_stats['grad_norm']:.4f}",
                }
                for i, s in enumerate(BASE_STAGE_NAMES):
                    row[f"w_{s}"] = f"{weights[i]:.3f}"
                    row[f"share_{s}"] = f"{shares[i]:.3f}"
                    row[f"score_{s}"] = _fmt_float(tracker.stage_mean_score(i), ".2f")
                    row[f"esc_{s}"] = _fmt_float(tracker.stage_escape_rate(i), ".3f")
                log_writer.writerow(row)
                log_file.flush()

                # Compact console line.
                active_parts = []
                for i, s in enumerate(BASE_STAGE_NAMES):
                    sc = tracker.stage_mean_score(i)
                    es = tracker.stage_escape_rate(i)
                    if sc is not None and (shares[i] > 0.005 or weights[i] > 0.0):
                        active_parts.append(f"{s}:{sc:.1f}({es*100:.0f}%,{shares[i]*100:.0f}%)")
                active_str = " ".join(active_parts)
                stop_mark = "*" if upd_stats["early_stop"] > 0 else ""
                teacher_str = (
                    f" | tc {teacher_coef:.3f} tce {upd_stats['teacher_ce']:.3f} "
                    f"tu {roll_stats['teacher_used']:.2f} tt {roll_stats['t_teacher']:.2f}"
                    if args.teacher_coef > 0.0
                    else ""
                )
                print(
                    f"it {iteration:4d} | {total_step:9,d} | {sps:6,.0f} sps "
                    f"(env {roll_stats['t_env']:.2f} inf {roll_stats['t_inf']:.2f} "
                    f"cp {roll_stats['t_copy']:.2f} upd {upd_stats['t_upd']:.2f}) | "
                    f"ent {upd_stats['entropy']:.3f} kl {upd_stats['approx_kl']:.4f}{stop_mark} "
                    f"clip {upd_stats['clip_frac']:.3f} vf {upd_stats['value_loss']:.3f} "
                    f"ev {upd_stats['explained_var']:.3f} lr {lr:.2e}{teacher_str} | {active_str}",
                    flush=True,
                )

                # Quick evaluation.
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
                        safe_mask=args.safe_mask,
                    )
                    _maybe_update_best(mean_ratio)
                    _save_last()
                elif time.perf_counter() - last_save_time >= args.save_every_sec:
                    _save_last()

                if args.max_seconds > 0 and (time.perf_counter() - start_time) >= args.max_seconds:
                    print(f"Reached --max-seconds={args.max_seconds:.1f}; stopping cleanly.", flush=True)
                    break

        # Final save on clean exit (or interrupt / max-seconds).
        _save_last()
        print(f"Saved checkpoint to {last_ckpt_path} at step {total_step:,}", flush=True)
    finally:
        log_file.close()
        eval_file.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
