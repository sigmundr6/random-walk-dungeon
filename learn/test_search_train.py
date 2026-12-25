"""Unit tests for train_search.py (contract, ring/pool, overfitting, save/resume)."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import torch

import dest_env
from dest_model import DestNet
from dest_search import DestSearch, SearchConfig, run_search_eval
from evaluate_dest import build_dest_model_from_checkpoint, evaluate_dest_stage
from ppo import load_checkpoint
from train_dest import DestEpisodeTracker
from train_search import (
    PendingSlotPool,
    ReplayRing,
    SearchTrainConfig,
    SearchTrainer,
    make_search_checkpoint_payload,
)


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda")
    return torch.device("cpu")


def test_contract_random_network() -> None:
    rng = np.random.default_rng(1234)
    n_games = 12
    cfg = SearchConfig(
        sims=8,
        top_m=8,
        leaf="value",
        backup="mean",
        gumbel_scale=1.0,
        seed=77,
        vary_conditions=True,
        max_nodes=1024,
    )
    pool = PendingSlotPool(capacity=4096)
    ring = ReplayRing(capacity=4096)
    pending: list[list[int]] = [[] for _ in range(n_games)]

    done_episodes = 0
    total_decs = 0
    prev_c = 0
    prev_l = None
    prev_v = None

    with DestSearch.train(
        n_games,
        config=cfg,
        num_threads=2,
        stage_weights=[0.4, 0.4, 0.2, 0.0, 0.0],
    ) as search:
        search.reset()
        for _ in range(400):
            eval_c, done_c, dec_c = search.advance(prev_c, prev_l, prev_v)

            if dec_c > 0:
                slots = pool.push_search_batch(search, dec_c)
                gids = search.dec_game_ids[:dec_c]
                for r in range(dec_c):
                    gid = int(gids[r])
                    s_idx = slots[r]
                    m = pool.mask[s_idx].astype(bool)
                    p = pool.policy[s_idx]
                    assert np.all(p[~m] == 0.0), "policy non-zero on masked slot"
                    assert abs(float(p[m].sum()) - 1.0) < 1e-4, f"policy sum={p[m].sum()}"
                    pending[gid].append(s_idx)
                    total_decs += 1

            if done_c > 0:
                gids = search.done_game_ids[:done_c]
                scores = search.done_score[:done_c]
                ep_decs = search.done_decisions[:done_c]
                total_golds = search.done_total_gold[:done_c]
                stages = search.done_stage[:done_c]
                for r in range(done_c):
                    gid = int(gids[r])
                    plist = pending[gid]
                    assert len(plist) == int(ep_decs[r]), (
                        f"game {gid}: pending {len(plist)} != done_decisions {ep_decs[r]}"
                    )
                    idx = np.asarray(plist, dtype=np.intp)
                    golds = pool.gold[idx]
                    scales = pool.scale[idx]
                    assert int(golds[0]) == 0, f"first decision gold={golds[0]} != 0"
                    assert np.all(golds[1:] >= golds[:-1]), f"gold fell within episode: {golds}"
                    expected_scale = math.sqrt(25.0 + float(total_golds[r]))
                    assert np.allclose(scales, expected_scale, rtol=1e-5, atol=1e-5), (
                        f"scale mismatch: {scales} vs {expected_scale}"
                    )
                    targets = ring.push_from_pool(
                        pool, plist, done_score=int(scores[r]), done_stage=int(stages[r])
                    )
                    last_expected = (float(scores[r]) - float(golds[-1])) / expected_scale
                    assert abs(float(targets[-1]) - last_expected) < 1e-5, (
                        f"last target {targets[-1]} != {last_expected}"
                    )
                    pool.free_many(plist)
                    pending[gid] = []
                    done_episodes += 1

            if eval_c > 0:
                prev_l = rng.normal(size=(eval_c, dest_env.DEST_SLOTS)).astype(np.float32)
                prev_v = rng.normal(scale=0.5, size=(eval_c,)).astype(np.float32)
                prev_c = eval_c
            else:
                prev_c = 0
                prev_l = None
                prev_v = None

            if done_episodes >= 12:
                break

    assert done_episodes >= 12, f"expected >=12 finished episodes, got {done_episodes}"
    assert total_decs > 0
    # Verify remaining pending slots match active games exactly.
    assert pool.used == sum(len(p) for p in pending)
    print(f"  [ok] contract ({done_episodes} episodes, {total_decs} decisions)")


def test_ring_and_slot_pool() -> None:
    rng = np.random.default_rng(99)
    cap = 16
    ring = ReplayRing(capacity=cap, num_stages=5)
    pool = PendingSlotPool(capacity=10)

    # Check pool exhaustion error.
    s_all = pool.alloc_many(10)
    assert pool.used == 10 and pool.free_count == 0
    try:
        pool.alloc_many(1)
        raise AssertionError("expected RuntimeError on pool exhaustion")
    except RuntimeError:
        pass
    pool.free_many(s_all)
    assert pool.used == 0 and pool.free_count == 10

    # Push 25 rows in chunks past capacity to test wraparound.
    total_push = 25
    near_all = rng.uniform(-1.0, 1.0, size=(total_push, dest_env.NEAR_CHANNELS, dest_env.NEAR_SIZE, dest_env.NEAR_SIZE)).astype(np.float32)
    far_all = rng.uniform(-1.0, 1.0, size=(total_push, dest_env.FAR_CHANNELS, dest_env.FAR_SIZE, dest_env.FAR_SIZE)).astype(np.float32)
    cand_all = rng.uniform(-1.0, 1.0, size=(total_push, dest_env.DEST_SLOTS, dest_env.DEST_FEATURES)).astype(np.float32)
    pair_all = rng.uniform(0.0, 1.0, size=(total_push, dest_env.DEST_SLOTS, dest_env.DEST_SLOTS)).astype(np.float32)
    num_all = rng.normal(size=(total_push, dest_env.NUM_FEATURES)).astype(np.float32)
    pol_all = rng.dirichlet(np.ones(dest_env.DEST_SLOTS), size=total_push).astype(np.float32)
    tgt_all = rng.normal(size=(total_push,)).astype(np.float32)
    mask_all = np.ones((total_push, dest_env.DEST_SLOTS), dtype=np.uint8)
    cell_all = rng.integers(-1, 500, size=(total_push, dest_env.DEST_SLOTS, 2), dtype=np.int32)
    stage_all = np.arange(total_push, dtype=np.int32) % 5

    for start, end in ((0, 6), (6, 13), (13, 21), (21, total_push)):
        ring.push_arrays(
            near_all[start:end],
            far_all[start:end],
            cand_all[start:end],
            pair_all[start:end],
            num_all[start:end],
            pol_all[start:end],
            tgt_all[start:end],
            mask_all[start:end],
            cell_all[start:end],
            stage_all[start:end],
        )

    assert ring.size == cap
    assert ring.total_written == total_push

    # The ring must hold the last `cap` rows (indices 9..24), mapped by circular position.
    for i in range(total_push - cap, total_push):
        slot = i % cap
        assert np.allclose(ring.near[slot], near_all[i].astype(np.float16), atol=1e-3)
        assert np.allclose(ring.far[slot], far_all[i].astype(np.float16), atol=1e-3)
        assert np.allclose(ring.cand[slot], cand_all[i].astype(np.float16), atol=1e-3)
        assert np.allclose(ring.pair[slot], pair_all[i].astype(np.float16), atol=1e-3)
        assert np.array_equal(ring.numbers[slot], num_all[i])
        assert np.array_equal(ring.policy[slot], pol_all[i])
        assert ring.target[slot] == tgt_all[i]
        assert np.array_equal(ring.mask[slot], mask_all[i])
        assert np.array_equal(ring.cell[slot], cell_all[i])
        assert int(ring.stage[slot]) == int(stage_all[i])

    # Stage counts must match actual contents.
    expected_counts = np.bincount(stage_all[total_push - cap :], minlength=5)
    assert np.array_equal(ring.stage_counts, expected_counts)
    shares = ring.stage_shares()
    assert abs(sum(shares) - 1.0) < 1e-6

    # Verify pool push + free returns all slots.
    s_batch = pool.alloc_many(5)
    for k, sl in enumerate(s_batch):
        pool.near[sl] = near_all[k]
        pool.far[sl] = far_all[k]
        pool.cand[sl] = cand_all[k]
        pool.pair[sl] = pair_all[k]
        pool.numbers[sl] = num_all[k]
        pool.policy[sl] = pol_all[k]
        pool.mask[sl] = mask_all[k]
        pool.cell[sl] = cell_all[k]
        pool.gold[sl] = k * 5
        pool.scale[sl] = 10.0
    ring.push_from_pool(pool, s_batch, done_score=30, done_stage=2)
    pool.free_many(s_batch)
    assert pool.used == 0 and pool.free_count == pool.capacity
    print("  [ok] ring wraparound and slot pool")


def test_overfit_small_batch() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = _get_device()
    model = DestNet.from_env()
    cfg = SearchTrainConfig(
        num_games=4,
        minibatch_size=16,
        microbatch_size=8,
        lr_start=1e-3,
        lr_end=1e-3,
        base_lr_mult=0.25,
        vf_coef=0.5,
        ent_coef=0.0,
        use_bf16=device.type == "cuda",
    )
    trainer = SearchTrainer(model=model, cfg=cfg, device=device)

    n = 16
    ring = ReplayRing(capacity=n)
    mask = np.zeros((n, dest_env.DEST_SLOTS), dtype=np.uint8)
    mask[:, :4] = 1
    policy = np.zeros((n, dest_env.DEST_SLOTS), dtype=np.float32)
    for i in range(n):
        policy[i, i % 4] = 1.0
    target = np.linspace(-1.0, 2.0, n, dtype=np.float32)
    ring.push_arrays(
        near=rng.uniform(-0.5, 0.5, size=(n, dest_env.NEAR_CHANNELS, dest_env.NEAR_SIZE, dest_env.NEAR_SIZE)).astype(np.float32),
        far=rng.uniform(-0.5, 0.5, size=(n, dest_env.FAR_CHANNELS, dest_env.FAR_SIZE, dest_env.FAR_SIZE)).astype(np.float32),
        cand=rng.uniform(-0.5, 0.5, size=(n, dest_env.DEST_SLOTS, dest_env.DEST_FEATURES)).astype(np.float32),
        pair=rng.uniform(0.0, 1.0, size=(n, dest_env.DEST_SLOTS, dest_env.DEST_SLOTS)).astype(np.float32),
        numbers=rng.normal(size=(n, dest_env.NUM_FEATURES)).astype(np.float32),
        policy=policy,
        target=target,
        mask=mask,
        cell=rng.integers(0, 100, size=(n, dest_env.DEST_SLOTS, 2), dtype=np.int32),
        stage=np.zeros((n,), dtype=np.int32),
    )

    losses = []
    for _ in range(30):
        stats = trainer.learn(ring=ring, draw_count=n, lr=1e-3, rng=rng)
        assert math.isfinite(stats["loss"])
        losses.append(stats["loss"])

    assert losses[-1] < losses[0] * 0.4, f"loss did not drop clearly: {losses[0]:.4f} -> {losses[-1]:.4f}"
    print(f"  [ok] overfit small batch ({losses[0]:.4f} -> {losses[-1]:.4f})")


def test_save_resume_and_eval_compat() -> None:
    device = _get_device()
    model = DestNet.from_env()
    cfg = SearchTrainConfig(
        num_games=4,
        minibatch_size=8,
        microbatch_size=4,
        lr_start=1e-4,
        lr_end=5e-6,
        use_bf16=device.type == "cuda",
    )
    trainer = SearchTrainer(model=model, cfg=cfg, device=device)

    # Run one tiny learn step so optimizer state is non-empty.
    rng = np.random.default_rng(7)
    ring = ReplayRing(capacity=8)
    mask = np.zeros((8, dest_env.DEST_SLOTS), dtype=np.uint8)
    mask[:, :3] = 1
    policy = np.zeros((8, dest_env.DEST_SLOTS), dtype=np.float32)
    policy[:, 0] = 1.0
    ring.push_arrays(
        near=np.zeros((8, dest_env.NEAR_CHANNELS, dest_env.NEAR_SIZE, dest_env.NEAR_SIZE), dtype=np.float32),
        far=np.zeros((8, dest_env.FAR_CHANNELS, dest_env.FAR_SIZE, dest_env.FAR_SIZE), dtype=np.float32),
        cand=np.zeros((8, dest_env.DEST_SLOTS, dest_env.DEST_FEATURES), dtype=np.float32),
        pair=np.zeros((8, dest_env.DEST_SLOTS, dest_env.DEST_SLOTS), dtype=np.float32),
        numbers=np.zeros((8, dest_env.NUM_FEATURES), dtype=np.float32),
        policy=policy,
        target=np.ones((8,), dtype=np.float32),
        mask=mask,
        cell=np.zeros((8, dest_env.DEST_SLOTS, 2), dtype=np.int32),
        stage=np.zeros((8,), dtype=np.int32),
    )
    trainer.learn(ring=ring, draw_count=8, lr=1e-4, rng=rng)

    tracker = DestEpisodeTracker()
    tracker.record(0, 12, 1, 20, 5)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "last.pt"
        payload = make_search_checkpoint_payload(
            model=model,
            optimizer=trainer.optimizer,
            decisions=12345,
            iteration=7,
            best_score=0.95,
            args_dict={"lr": 1e-4, "sims": 32},
            tracker=tracker,
            next_eval_step=250_000,
            elapsed_sec=42.5,
        )
        torch.save(payload, ckpt_path)

        loaded = load_checkpoint(ckpt_path, device="cpu")
        assert loaded["step"] == 12345
        assert loaded["decisions"] == 12345
        assert loaded["iter"] == 7
        assert abs(loaded["elapsed_sec"] - 42.5) < 1e-9
        assert abs(loaded["best_score"] - 0.95) < 1e-9
        assert loaded["next_eval_step"] == 250_000

        model2 = build_dest_model_from_checkpoint(loaded, device=device)
        trainer2 = SearchTrainer(model=model2, cfg=cfg, device=device)
        trainer2.optimizer.load_state_dict(loaded["optimizer"])
        assert len(trainer2.optimizer.state) == len(trainer.optimizer.state)

        # Evaluates cleanly via evaluate_dest and DestSearch.
        res_plain = evaluate_dest_stage(
            model=model2,
            stage="tiny",
            levels=4,
            seed_start=10000,
            batch_size=4,
            num_threads=2,
            device=device,
            use_bf16=device.type == "cuda",
            policy="net",
        )
        assert res_plain["levels"] == 4
        res_search = run_search_eval(
            model=model2,
            stages=["tiny"] * 4,
            seeds=[10000, 10001, 10002, 10003],
            config=SearchConfig(sims=4, top_m=4, leaf="value", backup="mean", gumbel_scale=0.0),
            games_parallel=4,
            num_threads=2,
            device=device,
            use_bf16=device.type == "cuda",
        )
        assert len(res_search["scores"]) == 4
    print("  [ok] save/resume and evaluate_dest/search compatibility")


def test_shop_fraction_and_resume_mismatch() -> None:
    cfg = SearchConfig(sims=4, top_m=4, leaf="value", backup="mean", gumbel_scale=1.0, seed=19)
    with DestSearch.train(4, config=cfg, num_threads=2, stage_weights=[0.5, 0.5, 0, 0, 0]) as s:
        s.set_shop_fraction(0.7)
        s.reset()
        eval_c, _, _ = s.advance(0, None, None)
        assert eval_c == 4
        assert s.eval_cand.shape == (4, dest_env.DEST_SLOTS, dest_env.DEST_FEATURES)
        assert s.eval_near.shape == (4, dest_env.NEAR_CHANNELS, dest_env.NEAR_SIZE, dest_env.NEAR_SIZE)

    ckpt_path = Path(__file__).resolve().parent.parent / "runs" / "search_train" / "step3_dest.pt"
    if ckpt_path.is_file():
        old_ckpt = load_checkpoint(str(ckpt_path), device="cpu")
        try:
            build_dest_model_from_checkpoint(old_ckpt, device=torch.device("cpu"), allow_grow=False)
            raise AssertionError("Expected ValueError on mismatched resume checkpoint")
        except ValueError:
            pass
        grown = build_dest_model_from_checkpoint(old_ckpt, device=torch.device("cpu"), allow_grow=True)
        assert grown.num_cand_features == dest_env.DEST_FEATURES
        assert grown.base.near_channels == dest_env.NEAR_CHANNELS
        assert grown.base.far_channels == dest_env.FAR_CHANNELS
        assert grown.base.num_features == dest_env.NUM_FEATURES
    print("  [ok] shop_fraction in DestSearch.train and resume mismatch guard")


def main() -> int:
    print("Running test_search_train.py...")
    test_contract_random_network()
    test_ring_and_slot_pool()
    test_overfit_small_batch()
    test_save_resume_and_eval_compat()
    test_shop_fraction_and_resume_mismatch()
    print("All search train tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
