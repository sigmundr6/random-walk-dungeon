"""Unit tests for dest_env, DestNet, train_dest, and evaluate_dest."""

from __future__ import annotations

import copy
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import dest_env
import dungeon_env
from dest_model import DestNet
from evaluate_dest import build_dest_model_from_checkpoint, evaluate_dest_stage
from model import DungeonNet, masked_log_probs
from ppo import (
    atomic_torch_save,
    get_rng_state,
    load_checkpoint,
    set_global_seeds,
    set_rng_state,
)
from train_dest import DestPPOConfig, DestPPOTrainer


def test_shapes_and_names() -> None:
    assert dest_env.DEST_SLOTS == 33
    assert len(dest_env.DEST_FEATURE_NAMES) == dest_env.DEST_FEATURES
    assert dest_env.DEST_FEATURE_NAMES[0] == "valid"
    assert dest_env.DEST_FEATURE_NAMES[1] == "is_exit"
    assert dest_env.DEST_FEATURE_NAMES[2] == "is_greedy"

    with dest_env.DestEnv.train(8, num_threads=2, seed=11) as env:
        near, far, numbers, mask, cand, pair, cell = env.reset()
        assert near.shape == (8, dest_env.NEAR_CHANNELS, dest_env.NEAR_SIZE, dest_env.NEAR_SIZE)
        assert far.shape == (8, dest_env.FAR_CHANNELS, dest_env.FAR_SIZE, dest_env.FAR_SIZE)
        assert numbers.shape == (8, dest_env.NUM_FEATURES)
        assert mask.shape == (8, dest_env.DEST_SLOTS) and mask.dtype == np.uint8
        assert cand.shape == (8, dest_env.DEST_SLOTS, dest_env.DEST_FEATURES)
        assert pair.shape == (8, dest_env.DEST_SLOTS, dest_env.DEST_SLOTS)
        assert cell.shape == (8, dest_env.DEST_SLOTS, 2) and cell.dtype == np.int32
        assert np.all(mask[:, 0] == 1)

        # Invalid slot raises and leaves batch untouched.
        bad_actions = np.zeros(8, dtype=np.int32)
        bad_actions[0] = 99
        try:
            env.step(bad_actions)
            raise AssertionError("Expected RuntimeError on invalid slot")
        except RuntimeError:
            pass
    print("  [ok] shapes, names, and invalid-slot error handling")


def test_encode_matches_base_forward() -> None:
    set_global_seeds(101)
    model = DestNet.from_env()
    model.eval()

    bsz = 4
    near = torch.randn(bsz, dest_env.NEAR_CHANNELS, dest_env.NEAR_SIZE, dest_env.NEAR_SIZE)
    far = torch.randn(bsz, dest_env.FAR_CHANNELS, dest_env.FAR_SIZE, dest_env.FAR_SIZE)
    nums = torch.randn(bsz, dest_env.NUM_FEATURES)

    with torch.no_grad():
        ref_logits, ref_val = model.base(near, far, nums)
        h, hn, hf = model.encode(near, far, nums)
        assert h.shape == (bsz, 512)
        assert hn.shape == (bsz, 64, 25, 25)
        assert hf.shape == (bsz, 48, 17, 17)
        logits = model.base.policy_out(torch.nn.functional.silu(model.base.policy_fc1(h)))
        val = model.base.value_out(torch.nn.functional.silu(model.base.value_fc1(h))).squeeze(-1)

    assert torch.allclose(logits, ref_logits, atol=1e-6), "encode() logits mismatch"
    assert torch.allclose(val, ref_val, atol=1e-6), "encode() value mismatch"
    print("  [ok] encode() followed by base heads matches base.forward")


def test_spatial_gather_one_hot() -> None:
    set_global_seeds(102)
    model = DestNet.from_env()
    model.eval()

    bsz, n_slots = 2, dest_env.DEST_SLOTS
    cn, hn_h, hn_w = model.base.near_width, model.base.near_size, model.base.near_size
    cf, hf_h, hf_w = model.base.far_width, 17, 17

    hn = torch.zeros(bsz, cn, hn_h, hn_w)
    hf = torch.zeros(bsz, cf, hf_h, hf_w)

    # Put unique marker vectors at known positions.
    # Batch 0, slot 1: near (row=3, col=7), far (row=10, col=21) -> lo (5, 10)
    hn[0, :, 3, 7] = torch.arange(cn, dtype=torch.float32) + 1.0
    hf[0, :, 5, 10] = torch.arange(cf, dtype=torch.float32) + 101.0
    # Batch 1, slot 2: near outside (-1), far (row=32, col=0) -> lo (16, 0)
    hf[1, :, 16, 0] = torch.arange(cf, dtype=torch.float32) + 201.0
    # Batch 1, slot 3: near (row=24, col=24), far outside (-1)
    hn[1, :, 24, 24] = torch.arange(cn, dtype=torch.float32) + 301.0

    cell = torch.full((bsz, n_slots, 2), -1, dtype=torch.int32)
    cell[0, 1, 0] = 3 * hn_w + 7
    cell[0, 1, 1] = 10 * model.base.far_size + 21
    cell[1, 2, 0] = -1
    cell[1, 2, 1] = 32 * model.base.far_size + 0
    cell[1, 3, 0] = 24 * hn_w + 24
    cell[1, 3, 1] = -1

    near_vec, far_vec, near_in, far_in = model.gather_spatial(hn, hf, cell)
    assert bool(near_in[0, 1]) and bool(far_in[0, 1])
    assert torch.allclose(near_vec[0, 1], hn[0, :, 3, 7])
    assert torch.allclose(far_vec[0, 1], hf[0, :, 5, 10])

    assert (not bool(near_in[1, 2])) and bool(far_in[1, 2])
    assert torch.all(near_vec[1, 2] == 0)
    assert torch.allclose(far_vec[1, 2], hf[1, :, 16, 0])

    assert bool(near_in[1, 3]) and (not bool(far_in[1, 3]))
    assert torch.allclose(near_vec[1, 3], hn[1, :, 24, 24])
    assert torch.all(far_vec[1, 3] == 0)

    assert torch.all(near_vec[0, 0] == 0) and torch.all(far_vec[0, 0] == 0)
    print("  [ok] near/far feature gathering matches hand-made one-hot maps")


def test_permutation_equivariance_and_mask_invariance() -> None:
    set_global_seeds(103)
    model = DestNet.from_env()
    model.eval()

    with dest_env.DestEnv.eval(["medium", "small", "tiny", "full"], [10, 11, 12, 13], num_threads=2) as env:
        near, far, numbers, mask, cand, pair, cell = env.reset()

    near_t = torch.from_numpy(near)
    far_t = torch.from_numpy(far)
    num_t = torch.from_numpy(numbers)
    mask_t = torch.from_numpy(mask).bool()
    cand_t = torch.from_numpy(cand)
    pair_t = torch.from_numpy(pair)
    cell_t = torch.from_numpy(cell)

    with torch.no_grad():
        logits, val = model(near_t, far_t, num_t, mask_t, cand_t, pair_t, cell_t)
        probs = masked_log_probs(logits, mask_t).exp()

    # Invalid slots have probability exactly 0.
    invalid = ~mask_t
    assert torch.all(probs[invalid] == 0.0), "Invalid slot has non-zero probability"

    # Corrupting invalid slots in cand, pair, cell must NOT change valid logits or value.
    cand_mod = cand_t.clone()
    pair_mod = pair_t.clone()
    cell_mod = cell_t.clone()
    for b in range(near_t.shape[0]):
        inv_idx = torch.nonzero(invalid[b], as_tuple=False).squeeze(-1)
        if inv_idx.numel() == 0:
            continue
        cand_mod[b, inv_idx] = 1234.0
        pair_mod[b, inv_idx, :] = -999.0
        pair_mod[b, :, inv_idx] = -999.0
        cell_mod[b, inv_idx] = 0

    with torch.no_grad():
        logits_mod, val_mod = model(near_t, far_t, num_t, mask_t, cand_mod, pair_mod, cell_mod)

    valid_diff = (logits[mask_t] - logits_mod[mask_t]).abs().max().item()
    assert valid_diff < 1e-5, f"Invalid slots affected valid logits: max diff {valid_diff}"
    assert (val - val_mod).abs().max().item() < 1e-5, "Invalid slots affected value"

    # Permuting slots 1..32 together with mask, cand, pair, cell permutes logits identically.
    rng = np.random.default_rng(2025)
    tail_perm = 1 + rng.permutation(dest_env.DEST_SLOTS - 1)
    perm = torch.tensor(np.concatenate([[0], tail_perm]), dtype=torch.long)

    mask_p = mask_t[:, perm]
    cand_p = cand_t[:, perm]
    pair_p = pair_t[:, perm][:, :, perm]
    cell_p = cell_t[:, perm]

    with torch.no_grad():
        logits_p, val_p = model(near_t, far_t, num_t, mask_p, cand_p, pair_p, cell_p)

    expected_logits_p = logits[:, perm]
    perm_diff = (logits_p[mask_p] - expected_logits_p[mask_p]).abs().max().item()
    assert perm_diff < 1e-5, f"Policy not permutation-equivariant: max diff {perm_diff}"
    assert (val_p - val).abs().max().item() < 1e-5, "Value not permutation-invariant"
    print(f"  [ok] permutation equivariance (diff={perm_diff:.2e}) & mask invariance (diff={valid_diff:.2e})")


def test_ppo_update_microbatch_and_resume() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_global_seeds(301)

    model = DestNet.from_env()
    # Confirm unused base heads are excluded from optimizer param groups.
    pgs = model.optimizer_param_groups(lr=2e-4, base_lr_mult=0.25)
    assert len(pgs) == 2
    opt_param_ids = {id(p) for pg in pgs for p in pg["params"]}
    for name, p in model.base.named_parameters():
        if name.startswith(("policy_fc1.", "policy_out.", "value_fc1.", "value_out.")):
            assert id(p) not in opt_param_ids, f"Unused base param {name} included in optimizer"
        else:
            assert id(p) in opt_param_ids, f"Encoder param {name} missing from optimizer"

    # Run one PPO update with real env rollout and check finite losses & unused head grads are None.
    cfg = DestPPOConfig(
        num_envs=8,
        num_steps=4,
        epochs=1,
        minibatch_size=32,
        microbatch_size=8,
        use_bf16=False,
    )
    trainer = DestPPOTrainer(model=model, cfg=cfg, device=device)
    with dest_env.DestEnv.train(8, num_threads=2, seed=42, stage_weights=[1, 0, 0, 0, 0]) as env:
        trainer.collect_rollout(env, obs_initialized=False)
    stats = trainer.update(lr=2e-4, ent_coef=0.005)
    for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "grad_norm"):
        assert np.isfinite(stats[k]), f"Non-finite {k}: {stats[k]}"
    for name, p in model.base.named_parameters():
        if name.startswith(("policy_fc1.", "policy_out.", "value_fc1.", "value_out.")):
            assert p.grad is None, f"Unused base param {name} got a gradient"

    # Verify microbatching matches full minibatch gradients on CPU in float32.
    set_global_seeds(302)
    m_full = DestNet.from_env()
    m_micro = copy.deepcopy(m_full)
    t_full = DestPPOTrainer(
        m_full,
        DestPPOConfig(
            num_envs=8, num_steps=2, epochs=1, minibatch_size=16, microbatch_size=16, use_bf16=False
        ),
        device=torch.device("cpu"),
    )
    t_micro = DestPPOTrainer(
        m_micro,
        DestPPOConfig(
            num_envs=8, num_steps=2, epochs=1, minibatch_size=16, microbatch_size=4, use_bf16=False
        ),
        device=torch.device("cpu"),
    )
    with dest_env.DestEnv.train(8, num_threads=2, seed=99, stage_weights=[0.5, 0.5, 0, 0, 0]) as env:
        t_full.collect_rollout(env, obs_initialized=False)
    # Copy exact rollout buffer and RNG state.
    for attr in (
        "near", "far", "numbers", "mask", "cand", "pair", "cell",
        "actions", "log_probs", "values", "rewards", "dones", "advantages", "returns",
    ):
        getattr(t_micro.buffer, attr).copy_(getattr(t_full.buffer, attr))

    rng = get_rng_state()
    set_rng_state(rng)
    t_full.update(lr=1e-4, ent_coef=0.005)
    set_rng_state(rng)
    t_micro.update(lr=1e-4, ent_coef=0.005)

    max_param_diff = 0.0
    for p1, p2 in zip(m_full.trainable_parameters(), m_micro.trainable_parameters()):
        d = (p1 - p2).abs().max().item()
        max_param_diff = max(max_param_diff, d)
    assert max_param_diff < 1e-5, f"Microbatch vs full update diff {max_param_diff}"

    # Verify save / resume continues identically.
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "last.pt"
        rng_saved = get_rng_state()
        atomic_torch_save(
            {
                "model": m_full.state_dict(),
                "optimizer": t_full.optimizer.state_dict(),
                "model_config": m_full.config_dict(),
                "rng": rng_saved,
                "step": 16,
            },
            ckpt_path,
        )
        # Continue original trainer one more update.
        t_full.update(lr=1e-4, ent_coef=0.005)

        # Restore into fresh trainer and continue.
        loaded = load_checkpoint(ckpt_path, device="cpu")
        m_res = DestNet.from_config(loaded["model_config"])
        m_res.load_state_dict(loaded["model"])
        t_res = DestPPOTrainer(
            m_res,
            DestPPOConfig(
                num_envs=8, num_steps=2, epochs=1, minibatch_size=16, microbatch_size=16, use_bf16=False
            ),
            device=torch.device("cpu"),
        )
        t_res.optimizer.load_state_dict(loaded["optimizer"])
        set_rng_state(loaded["rng"])
        for attr in (
            "near", "far", "numbers", "mask", "cand", "pair", "cell",
            "actions", "log_probs", "values", "rewards", "dones", "advantages", "returns",
        ):
            getattr(t_res.buffer, attr).copy_(getattr(t_full.buffer, attr))
        t_res.update(lr=1e-4, ent_coef=0.005)

        for p1, p2 in zip(m_full.trainable_parameters(), m_res.trainable_parameters()):
            assert torch.allclose(p1, p2, atol=1e-7), "Resume diverged!"

    print(f"  [ok] PPO update, unused heads excluded, microbatching (diff={max_param_diff:.2e}), save/resume")


def test_evaluate_greedy_matches_batch() -> None:
    for stage, count in (("tiny", 50), ("small", 50), ("medium", 30), ("deadly", 30), ("full", 10)):
        r = evaluate_dest_stage(
            model=None,
            stage=stage,
            levels=count,
            seed_start=0,
            batch_size=64,
            num_threads=4,
            policy="greedy",
        )
        assert abs(r["escape_rate"] - 1.0) < 1e-9, f"{stage}: greedy escape rate {r['escape_rate']}"
        assert abs(r["mean_score"] - r["greedy_mean"]) < 1e-9, (
            f"{stage}: greedy score {r['mean_score']} != batch {r['greedy_mean']}"
        )
        assert abs(r["tie_rate"] - 1.0) < 1e-9, f"{stage}: tie_rate {r['tie_rate']}"

    # Smoke-test CLI invocation of evaluate_dest.py --policy greedy.
    eval_script = Path(__file__).resolve().parent / "evaluate_dest.py"
    proc = subprocess.run(
        [sys.executable, str(eval_script), "--policy", "greedy", "--stages", "tiny", "small", "--levels", "10"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "1.000" in proc.stdout, f"Unexpected evaluate_dest CLI output:\n{proc.stdout}"
    print("  [ok] evaluate_dest.py --policy greedy matches dungeon_greedy_scores_batch")


def test_dest_grow_from() -> None:
    set_global_seeds(505)
    old_near = list(dest_env.NEAR_CHANNEL_NAMES[:-2])
    old_far = list(dest_env.FAR_CHANNEL_NAMES[:-1])
    old_num = list(dest_env.NUMBER_NAMES[:-2])
    old_cand = list(dest_env.DEST_FEATURE_NAMES[:-6])

    base_small_cfg = DungeonNet(
        near_channels=len(old_near),
        far_channels=len(old_far),
        num_features=len(old_num),
        near_channel_names=old_near,
        far_channel_names=old_far,
        number_names=old_num,
    ).config_dict()
    small = DestNet(
        base_config=base_small_cfg,
        num_slots=dest_env.DEST_SLOTS,
        num_cand_features=len(old_cand),
        cand_feature_names=old_cand,
    )
    small.eval()
    ckpt = {
        "model": small.state_dict(),
        "model_config": small.config_dict(),
        **small.names_dict(),
    }

    grown = build_dest_model_from_checkpoint(ckpt, device=torch.device("cpu"))
    grown.eval()

    bsz = 4
    near = torch.zeros(bsz, dest_env.NEAR_CHANNELS, dest_env.NEAR_SIZE, dest_env.NEAR_SIZE)
    far = torch.zeros(bsz, dest_env.FAR_CHANNELS, dest_env.FAR_SIZE, dest_env.FAR_SIZE)
    nums = torch.zeros(bsz, dest_env.NUM_FEATURES)
    cand = torch.zeros(bsz, dest_env.DEST_SLOTS, dest_env.DEST_FEATURES)
    pair = torch.rand(bsz, dest_env.DEST_SLOTS, dest_env.DEST_SLOTS)
    mask = torch.ones(bsz, dest_env.DEST_SLOTS, dtype=torch.bool)
    cell = torch.full((bsz, dest_env.DEST_SLOTS, 2), -1, dtype=torch.int32)
    cell[:, 0, 0] = 0
    cell[:, 0, 1] = 0

    near[:, : len(old_near)] = torch.randn(bsz, len(old_near), dest_env.NEAR_SIZE, dest_env.NEAR_SIZE)
    far[:, : len(old_far)] = torch.randn(bsz, len(old_far), dest_env.FAR_SIZE, dest_env.FAR_SIZE)
    nums[:, : len(old_num)] = torch.randn(bsz, len(old_num))
    cand[:, :, : len(old_cand)] = torch.randn(bsz, dest_env.DEST_SLOTS, len(old_cand))
    # Fill newly added channels/features with garbage to prove zero weights ignore them completely.
    near[:, len(old_near) :] = 999.0
    far[:, len(old_far) :] = 999.0
    nums[:, len(old_num) :] = 999.0
    cand[:, :, len(old_cand) :] = 999.0

    with torch.no_grad():
        l0, v0 = small(
            near[:, : len(old_near)],
            far[:, : len(old_far)],
            nums[:, : len(old_num)],
            mask,
            cand[:, :, : len(old_cand)],
            pair,
            cell,
        )
        l1, v1 = grown(near, far, nums, mask, cand, pair, cell)
    assert torch.allclose(l0, l1, atol=1e-6), f"grown logits mismatch: {(l0-l1).abs().max()}"
    assert torch.allclose(v0, v1, atol=1e-6), f"grown value mismatch: {(v0-v1).abs().max()}"
    assert torch.all(grown.token_fc1.weight[:, len(old_cand) : dest_env.DEST_FEATURES] == 0.0)

    # allow_grow=False must reject mismatched checkpoints clearly.
    try:
        build_dest_model_from_checkpoint(ckpt, device=torch.device("cpu"), allow_grow=False)
        raise AssertionError("Expected ValueError when allow_grow=False on old checkpoint")
    except ValueError as e:
        assert "do not match" in str(e)
    print("  [ok] DestNet.grow_from and build_dest_model_from_checkpoint auto-grow")


def test_shop_stages_and_per_level_csv() -> None:
    with dest_env.DestEnv.train(4, num_threads=2, seed=7, stage_weights=[0, 0, 1, 0, 0]) as env:
        env.set_shop_fraction(0.7)
        env.reset()
        env.set_shop_fraction(0.0)

    with tempfile.TemporaryDirectory() as tmp:
        per_csv = Path(tmp) / "per_level.csv"
        eval_script = Path(__file__).resolve().parent / "evaluate_dest.py"
        subprocess.run(
            [
                sys.executable,
                str(eval_script),
                "--policy",
                "greedy",
                "--stages",
                "shop_tiny",
                "shop_full",
                "--levels",
                "8",
                "--per-level-csv",
                str(per_csv),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = per_csv.read_text(encoding="utf-8").strip().splitlines()
        assert lines[0] == "stage,seed,score,greedy,time_units,health_units,gold_spent,damage_taken,final_health,guarded_gold"
        assert len(lines) == 1 + 16
    print("  [ok] shop stages, set_shop_fraction, and --per-level-csv")


def test_shop_overrides() -> None:
    is_shop_idx = dest_env.DEST_FEATURE_NAMES.index("is_shop")

    with dest_env.DestEnv.eval(["shop_small", "shop_medium"], [5, 6], num_threads=2) as env:
        env.set_shop_overrides(price_scale=1.5, time_stock=3, buying_disabled=True)
        _, _, _, mask, cand, _, _ = env.reset()
        assert np.all(cand[:, :, is_shop_idx][mask == 1] == 0.0)

        try:
            env.set_shop_overrides(no_such_key=1.0)
            raise AssertionError("Expected ValueError on unknown shop override key")
        except ValueError:
            pass

    with dest_env.DestEnv.train(2, num_threads=1, seed=3) as env:
        try:
            env.set_shop_overrides(buying_disabled=True)
            raise AssertionError("Expected RuntimeError in training mode")
        except RuntimeError:
            pass

    parsed = dest_env.parse_shop_overrides(["price_scale=2.0", "time_stock=1"], no_buying=True)
    assert parsed == {"price_scale": 2.0, "time_stock": 1, "buying_disabled": True}

    eval_script = Path(__file__).resolve().parent / "evaluate_dest.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(eval_script),
            "--policy",
            "greedy",
            "--stages",
            "shop_tiny",
            "--levels",
            "6",
            "--no-buying",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "1.000" in proc.stdout
    print("  [ok] DestEnv.set_shop_overrides, unknown key, and --no-buying")


def main() -> int:
    print("Running test_dest.py...")
    test_shapes_and_names()
    test_encode_matches_base_forward()
    test_spatial_gather_one_hot()
    test_permutation_equivariance_and_mask_invariance()
    test_ppo_update_microbatch_and_resume()
    test_evaluate_greedy_matches_batch()
    test_dest_grow_from()
    test_shop_stages_and_per_level_csv()
    test_shop_overrides()
    print("All test_dest.py tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
