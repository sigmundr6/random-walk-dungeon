"""Unit tests for dest_search and evaluate_search."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

import dest_env
import dest_search
from dest_search import DestSearch, SearchConfig, run_search_eval
from evaluate_dest import build_dest_model_from_checkpoint, evaluate_dest_stage
from ppo import load_checkpoint

REPO_ROOT = Path(__file__).resolve().parent.parent
CKPT_PATH = REPO_ROOT / "runs" / "dest" / "step2_dest.pt"


def test_shapes_and_dtypes() -> None:
    cfg = SearchConfig(sims=8, top_m=8, leaf="value", backup="mean", gumbel_scale=0.0, seed=7)
    with DestSearch.eval(["tiny", "small", "medium", "small"], [1, 2, 3, 4], config=cfg, num_threads=2) as s:
        s.reset()
        eval_c, done_c, dec_c = s.advance(0, None, None)
        assert eval_c == 4 and done_c == 0 and dec_c == 0
        assert s.eval_game_ids.dtype == np.int32 and s.eval_game_ids.shape == (4,)
        assert s.eval_near.dtype == np.float32 and s.eval_near.shape == (
            4, dest_env.NEAR_CHANNELS, dest_env.NEAR_SIZE, dest_env.NEAR_SIZE
        )
        assert s.eval_far.dtype == np.float32 and s.eval_far.shape == (
            4, dest_env.FAR_CHANNELS, dest_env.FAR_SIZE, dest_env.FAR_SIZE
        )
        assert s.eval_numbers.dtype == np.float32 and s.eval_numbers.shape == (4, dest_env.NUM_FEATURES)
        assert s.eval_mask.dtype == np.uint8 and s.eval_mask.shape == (4, dest_env.DEST_SLOTS)
        assert s.eval_cand.dtype == np.float32 and s.eval_cand.shape == (
            4, dest_env.DEST_SLOTS, dest_env.DEST_FEATURES
        )
        assert s.eval_pair.dtype == np.float32 and s.eval_pair.shape == (
            4, dest_env.DEST_SLOTS, dest_env.DEST_SLOTS
        )
        assert s.eval_cell.dtype == np.int32 and s.eval_cell.shape == (4, dest_env.DEST_SLOTS, 2)
        assert s.done_score.dtype == np.int32
        assert s.done_seed.dtype == np.uint64
        assert s.done_init_playout_score.dtype == np.int32
    print("  [ok] eval shapes and dtypes")


def test_training_mode_outputs() -> None:
    cfg = SearchConfig(
        sims=12,
        top_m=8,
        leaf="value",
        backup="mean",
        gumbel_scale=1.0,
        seed=42,
        vary_conditions=True,
    )
    n_games = 8
    with DestSearch.train(
        n_games,
        config=cfg,
        num_threads=2,
        stage_weights=[0.5, 0.5, 0.0, 0.0, 0.0],
    ) as s:
        s.reset()
        prev_c = 0
        prev_l = None
        prev_v = None
        total_dec = 0
        total_done = 0
        rng = np.random.default_rng(123)
        per_game_decs = [0] * n_games

        for _ in range(200):
            eval_c, done_c, dec_c = s.advance(prev_c, prev_l, prev_v)
            if dec_c > 0:
                assert s.dec_near.dtype == np.float32
                assert s.dec_far.dtype == np.float32
                assert s.dec_numbers.dtype == np.float32
                assert s.dec_mask.dtype == np.uint8
                assert s.dec_cand.dtype == np.float32
                assert s.dec_pair.dtype == np.float32
                assert s.dec_cell.dtype == np.int32
                assert s.dec_policy.dtype == np.float32
                assert s.dec_action.dtype == np.int32
                assert s.dec_game_ids.dtype == np.int32

                for r in range(dec_c):
                    gid = int(s.dec_game_ids[r])
                    assert 0 <= gid < n_games
                    m = s.dec_mask[r].astype(bool)
                    p = s.dec_policy[r]
                    act = int(s.dec_action[r])
                    assert m[act], f"chosen action {act} is masked out"
                    assert np.all(p[~m] == 0.0), "non-zero improved policy on invalid slot"
                    assert abs(float(p[m].sum()) - 1.0) < 1e-4, f"policy sum={p[m].sum()}"
                    per_game_decs[gid] += 1
                    total_dec += 1

            if done_c > 0:
                for r in range(done_c):
                    gid = int(s.done_game_ids[r])
                    seed = int(s.done_seed[r])
                    ep_decs = int(s.done_decisions[r])
                    assert seed >= 1_000_000, f"train seed {seed} < 1,000,000"
                    assert per_game_decs[gid] == ep_decs, (
                        f"game {gid}: emitted {per_game_decs[gid]} decisions != episode decisions {ep_decs}"
                    )
                    per_game_decs[gid] = 0
                    total_done += 1

            if eval_c > 0:
                prev_l = rng.normal(size=(eval_c, dest_env.DEST_SLOTS)).astype(np.float32)
                prev_v = rng.normal(scale=0.5, size=(eval_c,)).astype(np.float32)
                prev_c = eval_c
            else:
                prev_c = 0
                prev_l = None
                prev_v = None

            if total_done >= 4:
                break

        assert total_dec > 0, "expected training decisions to be emitted"
        assert total_done >= 4, f"expected at least 4 finished training episodes, got {total_done}"
        assert total_dec == s.total_decisions, (
            f"emitted decisions {total_dec} != search.total_decisions {s.total_decisions}"
        )
    print(f"  [ok] training mode outputs ({total_dec} decisions, {total_done} finished episodes)")


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda")
    return torch.device("cpu")


def test_sims0_matches_evaluate_dest() -> None:
    if not CKPT_PATH.exists():
        print(f"  [skip] missing checkpoint {CKPT_PATH}")
        return
    device = _get_device()
    use_bf16 = device.type == "cuda"
    ckpt = load_checkpoint(str(CKPT_PATH), device="cpu")
    model = build_dest_model_from_checkpoint(ckpt, device=device)

    for stage in ("tiny", "small", "medium"):
        levels = 64
        seed_start = 10000
        ref = evaluate_dest_stage(
            model=model,
            stage=stage,
            levels=levels,
            seed_start=seed_start,
            batch_size=64,
            num_threads=4,
            device=device,
            use_bf16=use_bf16,
            policy="net",
        )
        cfg = SearchConfig(sims=0, top_m=16, leaf="value", backup="mean", gumbel_scale=0.0)
        got = run_search_eval(
            model=model,
            stages=[stage] * levels,
            seeds=list(range(seed_start, seed_start + levels)),
            config=cfg,
            games_parallel=64,
            num_threads=4,
            device=device,
            use_bf16=use_bf16,
        )
        got_mean = float(got["scores"].mean())
        assert abs(got_mean - ref["mean_score"]) < 1e-9, (
            f"stage {stage}: sims=0 mean {got_mean} != evaluate_dest {ref['mean_score']}"
        )
        # Also verify evals/decision == 1.0 when sims == 0.
        assert got["total_net_evals"] == got["total_decisions"], (
            f"stage {stage}: sims=0 evals {got['total_net_evals']} != decs {got['total_decisions']}"
        )
        print(f"  [ok] sims=0 matches evaluate_dest on {stage} (mean={got_mean:.2f})")


def test_playout_guarantee_real_checkpoint() -> None:
    if not CKPT_PATH.exists():
        print(f"  [skip] missing checkpoint {CKPT_PATH}")
        return
    device = _get_device()
    use_bf16 = device.type == "cuda"
    ckpt = load_checkpoint(str(CKPT_PATH), device="cpu")
    model = build_dest_model_from_checkpoint(ckpt, device=device)

    stages = ["tiny"] * 16 + ["small"] * 16 + ["medium"] * 16
    seeds = [10100 + i for i in range(len(stages))]

    cfg0 = SearchConfig(sims=0, top_m=16, leaf="value", backup="mean", gumbel_scale=0.0)
    plain = run_search_eval(
        model=model,
        stages=stages,
        seeds=seeds,
        config=cfg0,
        games_parallel=48,
        num_threads=4,
        device=device,
        use_bf16=use_bf16,
    )

    cfg_p = SearchConfig(sims=16, top_m=16, leaf="playout", backup="max", gumbel_scale=0.0)
    searched = run_search_eval(
        model=model,
        stages=stages,
        seeds=seeds,
        config=cfg_p,
        games_parallel=48,
        num_threads=4,
        device=device,
        use_bf16=use_bf16,
    )

    # Note: because bf16 matmul can occasionally change a near-tie logit by a tiny amount
    # when batch size changes, compare search final score strictly against its own
    # initial playout score AND report any difference vs plain batch.
    assert np.all(searched["scores"] >= searched["init_playout_scores"]), (
        "playout guarantee violated against initial playout score"
    )
    n_below_plain = int(np.sum(searched["scores"] < plain["scores"]))
    assert n_below_plain == 0, (
        f"{n_below_plain}/{len(stages)} games scored below plain argmax: "
        f"min diff={int((searched['scores'] - plain['scores']).min())}"
    )
    print(
        f"  [ok] playout guarantee with real checkpoint ({len(stages)} levels, "
        f"mean plain={plain['scores'].mean():.2f}, mean search={searched['scores'].mean():.2f})"
    )


def test_shop_search_and_info() -> None:
    cfg = SearchConfig(sims=8, top_m=8, leaf="value", backup="mean", gumbel_scale=0.0, seed=13)
    with DestSearch.eval(["shop_small", "shop_medium"], [5, 6], config=cfg, num_threads=2) as s:
        s.reset()
        done_seen = 0
        prev_c = 0
        prev_l = None
        prev_v = None
        for _ in range(500):
            eval_c, done_c, _ = s.advance(prev_c, prev_l, prev_v)
            if done_c > 0:
                for r in range(done_c):
                    assert int(s.done_status[r]) == 1
                    assert int(s.done_final_health[r]) > 0
                    assert int(s.done_damage_taken[r]) >= 0
                    assert int(s.done_gold_spent[r]) >= 0
                    assert int(s.done_guarded_gold[r]) >= 0
                    done_seen += 1
            if eval_c > 0:
                # Favor shop slots (25..32) to exercise purchases in search.
                cand = s.eval_cand[:eval_c]
                is_shop = cand[:, :, 18]
                is_greedy = cand[:, :, 2]
                prev_l = (is_shop * 4.0 + is_greedy * 2.0).astype(np.float32)
                prev_v = np.zeros((eval_c,), dtype=np.float32)
                prev_c = eval_c
            else:
                prev_c = 0
                prev_l = None
                prev_v = None
            if done_seen == 2:
                break
        assert done_seen == 2
    print("  [ok] shop search and done_* info fields")


def test_shop_overrides_search() -> None:
    cfg = SearchConfig(sims=4, top_m=4, leaf="playout", backup="max", gumbel_scale=0.0, seed=13)
    with DestSearch.eval(["shop_small", "shop_medium"], [5, 6], config=cfg, num_threads=2) as s:
        s.set_shop_overrides(price_scale=1.2, buying_disabled=True)
        try:
            s.set_shop_overrides(bogus_key=2)
            raise AssertionError("Expected ValueError on unknown shop override key")
        except ValueError:
            pass
        s.reset()
        done_seen = 0
        prev_c = 0
        prev_l = None
        prev_v = None
        for _ in range(500):
            eval_c, done_c, _ = s.advance(prev_c, prev_l, prev_v)
            if done_c > 0:
                for r in range(done_c):
                    assert int(s.done_status[r]) == 1
                    assert int(s.done_time_units_bought[r]) == 0
                    assert int(s.done_health_units_bought[r]) == 0
                    assert int(s.done_gold_spent[r]) == 0
                    done_seen += 1
            if eval_c > 0:
                cand = s.eval_cand[:eval_c]
                mask = s.eval_mask[:eval_c]
                assert np.all(cand[:, :, 18][mask == 1] == 0.0)
                prev_l = (cand[:, :, 2] * 2.0).astype(np.float32)
                prev_v = np.zeros((eval_c,), dtype=np.float32)
                prev_c = eval_c
            else:
                prev_c = 0
                prev_l = None
                prev_v = None
            if done_seen == 2:
                break
        assert done_seen == 2

    with DestSearch.train(2, config=cfg, num_threads=1) as s:
        try:
            s.set_shop_overrides(buying_disabled=True)
            raise AssertionError("Expected RuntimeError in training mode")
        except RuntimeError:
            pass

    import evaluate_search
    ns = evaluate_search.parse_args(["dummy.pt", "--no-buying", "--shop-set", "price_scale=1.5"])
    assert ns.no_buying is True
    assert ns.shop_set == ["price_scale=1.5"]
    assert dest_env.parse_shop_overrides(ns.shop_set, no_buying=ns.no_buying) == {
        "price_scale": 1.5,
        "buying_disabled": True,
    }
    print("  [ok] DestSearch.set_shop_overrides, unknown key, and --no-buying")


def main() -> int:
    print("Running test_search.py...")
    test_shapes_and_dtypes()
    test_training_mode_outputs()
    test_sims0_matches_evaluate_dest()
    test_playout_guarantee_real_checkpoint()
    test_shop_search_and_info()
    test_shop_overrides_search()
    print("ALL PYTHON SEARCH TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
