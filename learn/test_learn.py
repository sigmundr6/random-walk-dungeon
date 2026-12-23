"""Unit tests for DungeonNet, PPO math, reward scaling, checkpoint growth, and resume."""

from __future__ import annotations

import copy
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

import dungeon_env
from model import DungeonNet, masked_log_probs, masked_sample_or_argmax
from ppo import (
    PPOConfig,
    PPOTrainer,
    REWARD_SCALE_INDEX,
    REWARD_SCALE_UNIT,
    atomic_torch_save,
    compute_gae,
    curriculum_weights,
    get_rng_state,
    linear_schedule,
    load_checkpoint,
    set_global_seeds,
    set_rng_state,
)


def test_gae() -> None:
    rng = np.random.default_rng(7)
    t_steps, n_envs = 9, 4
    rewards = rng.normal(size=(t_steps, n_envs)).astype(np.float32)
    values = rng.normal(size=(t_steps, n_envs)).astype(np.float32)
    last_value = rng.normal(size=(n_envs,)).astype(np.float32)
    dones = np.zeros((t_steps, n_envs), dtype=np.float32)
    # Ends at beginning, middle, consecutive, and end of rollout.
    dones[0, 0] = 1.0
    dones[4, 0] = 1.0
    dones[2, 1] = 1.0
    dones[3, 1] = 1.0
    dones[t_steps - 1, 2] = 1.0
    # Env 3 has no ends at all (must bootstrap from last_value).

    for gamma, lam in ((1.0, 0.95), (0.97, 0.8), (1.0, 1.0)):
        adv, ret = compute_gae(
            torch.from_numpy(rewards),
            torch.from_numpy(values),
            torch.from_numpy(dones),
            torch.from_numpy(last_value),
            gamma=gamma,
            gae_lambda=lam,
        )
        # Slow direct reference computation per env.
        ref_adv = np.zeros_like(rewards)
        for e in range(n_envs):
            for t in range(t_steps):
                acc = 0.0
                weight = 1.0
                for k in range(t, t_steps):
                    nt = 1.0 - dones[k, e]
                    nv = last_value[e] if k == t_steps - 1 else values[k + 1, e]
                    delta = rewards[k, e] + gamma * nv * nt - values[k, e]
                    acc += weight * delta
                    if nt == 0.0:
                        break
                    weight *= gamma * lam
                ref_adv[t, e] = acc
        ref_ret = ref_adv + values
        assert np.allclose(adv.numpy(), ref_adv, atol=1e-5), f"GAE mismatch (g={gamma}, l={lam})"
        assert np.allclose(ret.numpy(), ref_ret, atol=1e-5), f"Returns mismatch (g={gamma}, l={lam})"
    print("  [ok] GAE matches direct reference across episode boundaries")


def test_masking_and_logprobs() -> None:
    set_global_seeds(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DungeonNet.from_env().to(device)
    model.eval()

    bsz = 64
    near = torch.randn(bsz, model.near_channels, model.near_size, model.near_size, device=device)
    far = torch.randn(bsz, model.far_channels, model.far_size, model.far_size, device=device)
    nums = torch.randn(bsz, model.num_features, device=device)
    mask = torch.zeros(bsz, model.num_actions, dtype=torch.bool, device=device)
    for i in range(bsz):
        # Always allow at least 1 action, never all 4 so masking is tested on every row.
        k = (i % 3) + 1
        perm = torch.randperm(model.num_actions)[:k]
        mask[i, perm] = True

    with torch.no_grad():
        logits, _ = model(near, far, nums)
        lp_rollout = masked_log_probs(logits, mask)
        for _ in range(20):
            actions, act_lp, ent = masked_sample_or_argmax(logits, mask, deterministic=False)
            legal_picked = mask.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            assert torch.all(legal_picked), "Sampled an illegal action!"
            assert torch.all(torch.isfinite(act_lp))
            assert torch.all(torch.isfinite(ent))

        # Compare against torch Categorical on float32 masked logits.
        ref_logits = torch.where(mask, logits.float(), torch.full_like(logits.float(), -1e9))
        cat = Categorical(logits=ref_logits)
        assert torch.allclose(
            lp_rollout.exp(), cat.probs, atol=1e-6
        ), "Probabilities differ from Categorical"
        actions, act_lp, ent = masked_sample_or_argmax(logits, mask, deterministic=False)
        assert torch.allclose(act_lp, cat.log_prob(actions), atol=1e-5)
        assert torch.allclose(ent, cat.entropy(), atol=1e-5)

        # Check rollout vs recompute match when weights unchanged.
        logits2, _ = model(near, far, nums)
        lp_update = masked_log_probs(logits2, mask).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        assert torch.allclose(act_lp, lp_update, atol=1e-6)

        # Verify argmax never picks an illegal action even if raw logits favor illegal actions.
        extreme = torch.tensor([[-100.0, 100.0, 100.0, 100.0]], device=device)
        m1 = torch.tensor([[True, False, False, False]], device=device)
        a_det, _, _ = masked_sample_or_argmax(extreme, m1, deterministic=True)
        assert int(a_det.item()) == 0

    # Verify gradients are finite under bf16 autocast with -inf masking.
    if device.type == "cuda":
        model.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits_b, val_b = model(near.to(torch.float16), far.to(torch.float16), nums)
        lp_b = masked_log_probs(logits_b, mask)
        act_lp_b = lp_b.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        probs_b = lp_b.exp()
        ent_b = -(probs_b * torch.where(mask, lp_b, torch.zeros_like(lp_b))).sum(-1).mean()
        loss = -act_lp_b.mean() + 0.5 * (val_b.float() ** 2).mean() - 0.01 * ent_b
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.all(torch.isfinite(p.grad)), f"Non-finite grad in {name}"
    print("  [ok] Masking, log-prob consistency, and bf16 gradients")


def test_reward_scaling_at_done() -> None:
    rng = np.random.default_rng(11)
    n_envs = 16
    weights = [0.5, 0.5, 0.0, 0.0, 0.0]
    running_scaled = np.zeros(n_envs, dtype=np.float64)
    ep_scale = np.zeros(n_envs, dtype=np.float64)
    finished = 0
    saw_scale_change = False

    with dungeon_env.DungeonEnv.train(n_envs, num_threads=2, seed=55, stage_weights=weights) as env:
        _, _, numbers, mask = env.reset()
        ep_scale[:] = numbers[:, REWARD_SCALE_INDEX] * REWARD_SCALE_UNIT
        for _ in range(300):
            # Capture pre-step scale (just like PPOTrainer.collect_rollout).
            pre_scale = numbers[:, REWARD_SCALE_INDEX].astype(np.float64) * REWARD_SCALE_UNIT
            assert np.allclose(pre_scale, ep_scale, atol=1e-5), "reward_scale changed mid-episode"

            scores = rng.random(mask.shape) * mask
            scores[mask == 0] = -1.0
            actions = scores.argmax(axis=1).astype(np.int32)
            _, _, numbers, mask, reward, done = env.step(actions)
            running_scaled += reward.astype(np.float64) / pre_scale

            done_idx = np.nonzero(done)[0]
            for i in done_idx:
                true_scale = np.sqrt(25.0 + float(env.info_total_gold[i]))
                assert abs(pre_scale[i] - true_scale) < 1e-4, (
                    f"pre_scale {pre_scale[i]} != sqrt(25+total_gold) {true_scale}"
                )
                expected = float(env.info_score[i]) / true_scale
                assert abs(running_scaled[i] - expected) < 1e-4, (
                    f"scaled return {running_scaled[i]} != {expected}"
                )
                new_scale = float(numbers[i, REWARD_SCALE_INDEX]) * REWARD_SCALE_UNIT
                if abs(new_scale - pre_scale[i]) > 1e-3:
                    saw_scale_change = True
                ep_scale[i] = new_scale
                running_scaled[i] = 0.0
                finished += 1

    assert finished >= 20, f"Expected >=20 finished episodes, got {finished}"
    assert saw_scale_change, "Expected at least one episode boundary to change reward_scale"
    print(f"  [ok] Reward scaling uses pre-step episode scale across {finished} episodes")


def test_grow_from() -> None:
    set_global_seeds(99)
    small = DungeonNet.from_env()
    small.eval()

    # Reorder existing channels and add fake extra near/far/number channels and extra actions.
    new_near = ["fake_near_a"] + list(reversed(small.near_channel_names)) + ["fake_near_b"]
    new_far = list(small.far_channel_names[4:]) + ["fake_far"] + list(small.far_channel_names[:4])
    new_nums = ["fake_num_0"] + list(reversed(small.number_names)) + ["fake_num_1"]
    new_acts = ["buy_time"] + list(reversed(small.action_names)) + ["buy_health"]

    grown = DungeonNet(
        near_channels=len(new_near),
        near_size=small.near_size,
        far_channels=len(new_far),
        far_size=small.far_size,
        num_features=len(new_nums),
        num_actions=len(new_acts),
        near_channel_names=new_near,
        far_channel_names=new_far,
        number_names=new_nums,
        action_names=new_acts,
    )
    ckpt = {"model": small.state_dict(), **small.names_dict()}
    diff = grown.grow_from(ckpt)
    assert diff["added_near"] == ["fake_near_a", "fake_near_b"]
    assert diff["added_far"] == ["fake_far"]
    assert diff["added_numbers"] == ["fake_num_0", "fake_num_1"]
    assert diff["added_actions"] == ["buy_time", "buy_health"]
    grown.eval()

    bsz = 8
    old_n = torch.randn(bsz, small.near_channels, small.near_size, small.near_size)
    old_f = torch.randn(bsz, small.far_channels, small.far_size, small.far_size)
    old_s = torch.randn(bsz, small.num_features)

    # Place old features at their reordered indices and fill fake channels with huge nonzero noise.
    new_n = torch.full((bsz, len(new_near), small.near_size, small.near_size), 123.0)
    new_f = torch.full((bsz, len(new_far), small.far_size, small.far_size), -45.0)
    new_s = torch.full((bsz, len(new_nums)), 99.0)
    for oi, name in enumerate(small.near_channel_names):
        new_n[:, new_near.index(name)] = old_n[:, oi]
    for oi, name in enumerate(small.far_channel_names):
        new_f[:, new_far.index(name)] = old_f[:, oi]
    for oi, name in enumerate(small.number_names):
        new_s[:, new_nums.index(name)] = old_s[:, oi]

    with torch.no_grad():
        old_logits, old_val = small(old_n, old_f, old_s)
        new_logits, new_val = grown(new_n, new_f, new_s)

    assert torch.allclose(old_val, new_val, atol=1e-5), "Value changed after grow_from!"
    for oi, name in enumerate(small.action_names):
        ni = new_acts.index(name)
        assert torch.allclose(
            old_logits[:, oi], new_logits[:, ni], atol=1e-5
        ), f"Logit for action {name} changed!"
    for extra_act in ("buy_time", "buy_health"):
        ni = new_acts.index(extra_act)
        assert torch.allclose(
            new_logits[:, ni], torch.full((bsz,), -5.0), atol=1e-6
        ), f"New action {extra_act} logit != -5.0"
    print("  [ok] grow_from matches outputs exactly with reordered & extra channels/actions")


def test_checkpoint_resume() -> None:
    set_global_seeds(321)
    model = DungeonNet.from_env()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, eps=1e-5)
    # Run one dummy step so Adam has non-empty state tensors.
    n = torch.randn(4, model.near_channels, model.near_size, model.near_size)
    f = torch.randn(4, model.far_channels, model.far_size, model.far_size)
    s = torch.randn(4, model.num_features)
    logits, val = model(n, f, s)
    (logits.sum() + val.sum()).backward()
    opt.step()

    step = 123_456
    payload = {
        "model": copy.deepcopy(model.state_dict()),
        "optimizer": copy.deepcopy(opt.state_dict()),
        "step": step,
        "iter": 7,
        "model_config": model.config_dict(),
        **model.names_dict(),
        "rng": get_rng_state(),
    }
    expected_torch = torch.rand(5)
    expected_np = np.random.random(5)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "last.pt"
        atomic_torch_save(payload, ckpt_path)
        loaded = load_checkpoint(ckpt_path, device="cpu")

        restored = DungeonNet.from_config(loaded["model_config"])
        restored.load_state_dict(loaded["model"])
        restored_opt = torch.optim.Adam(restored.parameters(), lr=1e-4, eps=1e-5)
        restored_opt.load_state_dict(loaded["optimizer"])
        set_rng_state(loaded["rng"])

        got_torch = torch.rand(5)
        got_np = np.random.random(5)
        assert torch.equal(expected_torch, got_torch), "Torch RNG did not resume identically"
        assert np.array_equal(expected_np, got_np), "NumPy RNG did not resume identically"
        assert loaded["step"] == step

        for (k1, p1), (k2, p2) in zip(model.state_dict().items(), restored.state_dict().items()):
            assert k1 == k2 and torch.equal(p1, p2), f"Parameter mismatch on {k1}"

        # Verify schedules continue seamlessly at resumed fraction.
        frac = loaded["step"] / 1_000_000
        assert abs(linear_schedule(3e-4, 3e-5, frac) - (3e-4 + (3e-5 - 3e-4) * frac)) < 1e-12
        w_resumed = curriculum_weights(frac)
        assert abs(sum(w_resumed) - 1.0) < 1e-6
    print("  [ok] Checkpoint atomic save, load, RNG/param resume, and schedules")


def test_ppo_overfit_batch() -> None:
    set_global_seeds(2025)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DungeonNet.from_env()
    cfg = PPOConfig(
        num_envs=8,
        num_steps=16,
        epochs=1,
        minibatch_size=128,
        lr_start=1e-3,
        lr_end=1e-3,
        ent_start=0.0,
        ent_end=0.0,
        target_kl=0.0,  # allow multiple iterations on same batch
        use_bf16=False,  # deterministic exact overfit check
    )
    trainer = PPOTrainer(model=model, cfg=cfg, device=device)

    # Fixed synthetic rollout with clear target returns and advantages.
    buf = trainer.buffer
    buf.near.copy_(torch.randn_like(buf.near) * 0.1)
    buf.far.copy_(torch.randn_like(buf.far) * 0.1)
    buf.numbers.copy_(torch.randn_like(buf.numbers) * 0.1)
    buf.legal_mask.fill_(True)
    buf.actions.copy_(torch.randint(0, model.num_actions, buf.actions.shape, device=device))
    buf.returns.copy_(torch.randn_like(buf.returns) * 2.0)
    buf.advantages.copy_(torch.randn_like(buf.advantages))
    buf.values.zero_()

    with torch.no_grad():
        n_f = buf.near.reshape(-1, *buf.near.shape[2:])
        f_f = buf.far.reshape(-1, *buf.far.shape[2:])
        s_f = buf.numbers.reshape(-1, buf.numbers.shape[2])
        m_f = buf.legal_mask.reshape(-1, buf.legal_mask.shape[2])
        a_f = buf.actions.reshape(-1)
        logits0, _ = trainer._forward_model(n_f, f_f, s_f)
        lp0 = masked_log_probs(logits0, m_f).gather(-1, a_f.unsqueeze(-1)).squeeze(-1)
        buf.log_probs.copy_(lp0.reshape(buf.log_probs.shape))

    first = trainer.update(lr=1e-3, ent_coef=0.0)
    first_total = first["policy_loss"] + cfg.vf_coef * first["value_loss"]
    last = first
    for _ in range(15):
        last = trainer.update(lr=1e-3, ent_coef=0.0)
    last_total = last["policy_loss"] + cfg.vf_coef * last["value_loss"]
    assert last_total < first_total * 0.5, (
        f"PPO did not overfit fixed batch: first={first_total:.4f}, last={last_total:.4f}"
    )
    assert last["value_loss"] < first["value_loss"] * 0.5, (
        f"Value loss did not drop enough: first={first['value_loss']:.4f}, last={last['value_loss']:.4f}"
    )
    print(
        f"  [ok] PPO overfit check: loss {first_total:.4f} -> {last_total:.4f}, "
        f"vf {first['value_loss']:.4f} -> {last['value_loss']:.4f}"
    )


def main() -> None:
    t0 = time.perf_counter()
    print("Running learn unit tests...")
    test_gae()
    test_masking_and_logprobs()
    test_reward_scaling_at_done()
    test_grow_from()
    test_checkpoint_resume()
    test_ppo_overfit_batch()
    print(f"All learn tests passed in {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
