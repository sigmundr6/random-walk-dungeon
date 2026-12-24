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
    teacher_schedule,
)
from train import _open_csv_append, build_log_fieldnames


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


def _fill_synthetic_rollout(trainer: PPOTrainer, device: torch.device, seed: int) -> None:
    set_global_seeds(seed)
    buf = trainer.buffer
    buf.near.copy_(torch.randn_like(buf.near) * 0.1)
    buf.far.copy_(torch.randn_like(buf.far) * 0.1)
    buf.numbers.copy_(torch.randn_like(buf.numbers) * 0.1)
    buf.legal_mask.fill_(True)
    # Mask out one action on half the rows so masked log_probs are exercised.
    buf.legal_mask[:, ::2, 3] = False
    buf.actions.copy_(torch.randint(0, 3, buf.actions.shape, device=device))
    buf.returns.copy_(torch.randn_like(buf.returns) * 0.5)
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


def test_teacher_microbatch_equivalence() -> None:
    # Use CPU exact fp32 so TF32 / cuDNN batch-size algorithm differences do not mask math bugs.
    device = torch.device("cpu")
    set_global_seeds(4242)
    base_model = DungeonNet.from_env()
    base_sd = copy.deepcopy(base_model.state_dict())

    def run_once(microbatch_size: int):
        m = DungeonNet.from_env()
        m.load_state_dict(copy.deepcopy(base_sd))
        cfg = PPOConfig(
            num_envs=16,
            num_steps=8,
            epochs=1,
            minibatch_size=128,
            microbatch_size=microbatch_size,
            target_kl=0.0,
            use_bf16=False,
            teacher_frac=0.1,
            teacher_coef_start=0.5,
        )
        tr = PPOTrainer(model=m, cfg=cfg, device=device)
        _fill_synthetic_rollout(tr, device, seed=9001)
        tr.buffer.ensure_teacher_buffers()
        # Uneven label counts across microbatches so mean-of-means would fail.
        t_act = torch.full(tr.buffer.actions.shape, -1, dtype=torch.int64, device=device)
        t_used = torch.zeros(tr.buffer.actions.shape, dtype=torch.bool, device=device)
        flat_act = t_act.reshape(-1)
        flat_used = t_used.reshape(-1)
        for idx in (0, 1, 2, 3, 5, 19, 95, 127):
            flat_act[idx] = idx % 3
            flat_used[idx] = True
        tr.buffer.teacher_action.copy_(t_act)
        tr.buffer.teacher_used.copy_(t_used)

        captured_grads: dict[str, torch.Tensor] = {}
        orig_clip = torch.nn.utils.clip_grad_norm_

        def capture_clip(params, max_norm, *args, **kwargs):
            for name, p in m.named_parameters():
                if p.grad is not None:
                    captured_grads[name] = p.grad.detach().clone()
            return orig_clip(params, max_norm, *args, **kwargs)

        torch.nn.utils.clip_grad_norm_ = capture_clip
        try:
            set_global_seeds(12345)
            stats = tr.update(lr=1e-4, ent_coef=0.01, teacher_coef=0.5)
        finally:
            torch.nn.utils.clip_grad_norm_ = orig_clip
        return stats, captured_grads, {k: v.detach().clone() for k, v in m.state_dict().items()}

    s_full, g_full, p_full = run_once(0)
    s_micro, g_micro, p_micro = run_once(17)

    assert s_full["teacher_ce"] > 0.0
    assert abs(s_full["teacher_ce"] - s_micro["teacher_ce"]) < 1e-5, (
        f"teacher_ce mismatch: {s_full['teacher_ce']} vs {s_micro['teacher_ce']}"
    )
    assert abs(s_full["policy_loss"] - s_micro["policy_loss"]) < 1e-5
    assert set(g_full.keys()) == set(g_micro.keys())
    for name in g_full:
        assert torch.allclose(g_full[name], g_micro[name], atol=1e-5, rtol=1e-4), (
            f"Grad mismatch on {name}: max diff {(g_full[name] - g_micro[name]).abs().max().item()}"
        )
    for name in p_full:
        assert torch.allclose(p_full[name], p_micro[name], atol=1e-6, rtol=1e-5), (
            f"Param mismatch on {name}"
        )
    print("  [ok] Teacher loss and gradients match exactly with and without microbatches")


def test_teacher_ignores_worse_return_and_zero_coef() -> None:
    # Run on CPU for deterministic bit-exact gradient comparison (cuDNN conv backward is non-det).
    device = torch.device("cpu")
    set_global_seeds(5151)
    base_model = DungeonNet.from_env()
    base_sd = copy.deepcopy(base_model.state_dict())

    # 1) Label with lower or equal return than network's is ignored; disallowed mask action dropped.
    class FakeEnv:
        def __init__(self, n: int) -> None:
            self.num_envs = n
            self.near = np.zeros((n, base_model.near_channels, base_model.near_size, base_model.near_size), dtype=np.float32)
            self.far = np.zeros((n, base_model.far_channels, base_model.far_size, base_model.far_size), dtype=np.float32)
            self.numbers = np.zeros((n, base_model.num_features), dtype=np.float32)
            self.numbers[:, REWARD_SCALE_INDEX] = 10.0 / REWARD_SCALE_UNIT  # scale = 10.0
            self.legal_mask = np.ones((n, 4), dtype=np.uint8)
            self.legal_mask[2, 3] = 0  # disallow action 3 on env 2
            self.reward = np.zeros((n,), dtype=np.float32)
            self.done = np.zeros((n,), dtype=np.uint8)
            self.step_count = 0

        def reset(self):
            return self.near, self.far, self.numbers, self.legal_mask

        def teacher(self, select):
            acts = np.full(self.num_envs, -1, dtype=np.int32)
            rets = np.zeros(self.num_envs, dtype=np.float32)
            for i in range(self.num_envs):
                if select[i]:
                    if i == 0:
                        acts[i], rets[i] = 0, 100.0  # scaled 10.0 > network return (~0)
                    elif i == 1:
                        acts[i], rets[i] = 1, -100.0  # scaled -10.0 < network return (~0)
                    elif i == 2:
                        acts[i], rets[i] = 3, 100.0  # disallowed by legal_mask -> dropped
                    else:
                        acts[i], rets[i] = 2, 0.0
            return acts, rets

        def step(self, actions):
            self.step_count += 1
            self.reward[:] = 0.0
            self.done[:] = 1  # end every step so return == 0.0
            return self.near, self.far, self.numbers, self.legal_mask, self.reward, self.done

    cfg_t = PPOConfig(
        num_envs=4,
        num_steps=2,
        epochs=1,
        minibatch_size=8,
        microbatch_size=0,
        target_kl=0.0,
        use_bf16=False,
        teacher_frac=1.0,
        teacher_coef_start=0.5,
    )
    m_t = DungeonNet.from_env()
    m_t.load_state_dict(copy.deepcopy(base_sd))
    tr_t = PPOTrainer(model=m_t, cfg=cfg_t, device=device)
    fake = FakeEnv(4)
    stats = tr_t.collect_rollout(fake, obs_initialized=False, teacher_coef=0.5)
    assert tr_t.buffer.teacher_action is not None
    # Env 0: kept and used (10.0 > 0.0). Env 1: kept, NOT used (-10.0 < 0.0).
    # Env 2: dropped (-1) because action 3 is masked. Env 3: equal return -> NOT used.
    assert torch.all(tr_t.buffer.teacher_action[:, 0] == 0)
    assert torch.all(tr_t.buffer.teacher_action[:, 1] == 1)
    assert torch.all(tr_t.buffer.teacher_action[:, 2] == -1)
    assert torch.all(tr_t.buffer.teacher_used[:, 0])
    assert not torch.any(tr_t.buffer.teacher_used[:, 1])
    assert not torch.any(tr_t.buffer.teacher_used[:, 2])
    assert not torch.any(tr_t.buffer.teacher_used[:, 3])
    assert abs(stats["teacher_used"] - (1.0 / 3.0)) < 1e-5, f"got {stats['teacher_used']}"

    # 2) teacher_coef == 0 gives exact same gradients as plain PPO (and allocates no teacher buffers).
    def run_zero(populate_teacher: bool):
        m = DungeonNet.from_env()
        m.load_state_dict(copy.deepcopy(base_sd))
        cfg = PPOConfig(
            num_envs=8,
            num_steps=8,
            epochs=1,
            minibatch_size=64,
            microbatch_size=16,
            target_kl=0.0,
            use_bf16=False,
        )
        tr = PPOTrainer(model=m, cfg=cfg, device=device)
        assert tr.buffer.teacher_action is None and tr.buffer.teacher_used is None
        _fill_synthetic_rollout(tr, device, seed=777)
        if populate_teacher:
            tr.buffer.ensure_teacher_buffers()
            tr.buffer.teacher_action.fill_(0)
            tr.buffer.teacher_used.fill_(True)
        grads: dict[str, torch.Tensor] = {}
        orig_clip = torch.nn.utils.clip_grad_norm_

        def capture_clip(params, max_norm, *args, **kwargs):
            for name, p in m.named_parameters():
                if p.grad is not None:
                    grads[name] = p.grad.detach().clone()
            return orig_clip(params, max_norm, *args, **kwargs)

        torch.nn.utils.clip_grad_norm_ = capture_clip
        try:
            set_global_seeds(555)
            st = tr.update(lr=1e-4, ent_coef=0.01, teacher_coef=0.0)
        finally:
            torch.nn.utils.clip_grad_norm_ = orig_clip
        return st, grads

    s0, g0 = run_zero(False)
    s1, g1 = run_zero(True)
    assert s0["teacher_ce"] == 0.0 and s1["teacher_ce"] == 0.0
    for name in g0:
        assert torch.equal(g0[name], g1[name]), f"teacher_coef=0 changed gradient on {name}"
    print("  [ok] Worse/equal/masked teacher labels ignored and coef=0 gives exact PPO gradients")


def test_teacher_fade_and_csv_header() -> None:
    assert teacher_schedule(0.5, 0.6, 0.0) == 0.5
    assert abs(teacher_schedule(0.5, 0.6, 0.3) - 0.25) < 1e-12
    assert teacher_schedule(0.5, 0.6, 0.6) == 0.0
    assert teacher_schedule(0.5, 0.6, 0.75) == 0.0
    assert teacher_schedule(0.5, 0.6, 1.0) == 0.0
    assert teacher_schedule(0.0, 0.6, 0.1) == 0.0

    # CSV header mismatch rotates to a suffixed file instead of misaligning columns.
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "log.csv"
        p.write_text("iter,steps,old_col\n1,100,foo\n", encoding="utf-8")
        new_fields = build_log_fieldnames()
        f, writer = _open_csv_append(p, new_fields)
        try:
            new_path = Path(f.name)
            assert new_path != p and new_path.name == "log_v2.csv"
            row = {k: "0" for k in new_fields}
            writer.writerow(row)
        finally:
            f.close()
        assert p.read_text(encoding="utf-8") == "iter,steps,old_col\n1,100,foo\n"
        lines = new_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2 and lines[0].split(",") == new_fields
    print("  [ok] Teacher fade hits exact 0 at --teacher-until and CSV header mismatch rotates")


def main() -> None:
    t0 = time.perf_counter()
    print("Running learn unit tests...")
    test_gae()
    test_masking_and_logprobs()
    test_reward_scaling_at_done()
    test_grow_from()
    test_checkpoint_resume()
    test_ppo_overfit_batch()
    test_teacher_microbatch_equivalence()
    test_teacher_ignores_worse_return_and_zero_coef()
    test_teacher_fade_and_csv_header()
    print(f"All learn tests passed in {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
