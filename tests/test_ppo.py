"""Tests for the pure-NumPy PPO fine-tune port and LR schedule hooks."""

import math

import numpy as np
import pytest

from tiny_jepa import TinyJEPA
from tiny_jepa.ppo import (
    HELDOUT_LAYOUT_IDS,
    LAYOUT_BANK,
    N_LAYOUTS,
    N_TRAIN_LAYOUTS,
    ActorCritic,
    VecSnake,
    _log_softmax,
    _sample_categorical,
    compute_gae,
    encoder_from_world_model,
    evaluate_policy,
    make_layout_bank,
    ppo_loss_and_grads,
    sample_layout,
    train_ppo,
)
from tiny_jepa.ppo import _scratch_encoder
from tiny_jepa.train import _run_training


def _toy_ac():
    # Shrink the encoder hidden width for fast finite-difference checks.
    from tiny_jepa.nn import MLP
    enc = MLP([1024, 8, 4], seed=1)
    return ActorCritic(enc, n_actions=3, hidden=6, seed=2)


def test_layout_bank_structure_and_sampling():
    assert len(LAYOUT_BANK) == N_LAYOUTS == 120
    assert len(set(LAYOUT_BANK)) == N_LAYOUTS
    body = {(4, 4), (4, 3), (4, 2)}
    for layout in LAYOUT_BANK:
        assert len(layout) == 5 and len(set(layout)) == 5
        assert not (set(layout) & body)
        assert all(abs(r - 4) + abs(c - 4) >= 2 for r, c in layout)
        assert all(0 <= r < 8 and 0 <= c < 8 for r, c in layout)
    assert HELDOUT_LAYOUT_IDS == list(range(90, 120))
    assert N_TRAIN_LAYOUTS == 90
    assert make_layout_bank() == LAYOUT_BANK
    rng = np.random.default_rng(0)
    for _ in range(20):
        apples = sample_layout(rng)
        assert len(apples) == 5 and len(set(apples)) == 5
        assert not (set(apples) & body)
        assert all(abs(r - 4) + abs(c - 4) >= 2 for r, c in apples)


def test_vec_snake_curriculum_and_determinism():
    v1 = VecSnake(2, seed=3, shaping=0.2, curriculum=True,
                  random_layouts=True, max_steps=5)
    v2 = VecSnake(2, seed=3, shaping=0.2, curriculum=True,
                  random_layouts=True, max_steps=5)
    budgets = {}
    for progress in (0.0, 0.2, 0.35, 0.5, 0.7, 1.0):
        v1.set_progress(progress)
        budgets[progress] = v1.apple_budget
    assert budgets == {0.0: 1, 0.2: 2, 0.35: 3, 0.5: 4, 0.7: 5, 1.0: 5}
    v1.set_progress(1.0)
    v2.set_progress(1.0)
    o1 = v1.reset()
    o2 = v2.reset()
    assert o1.shape == (2, 32, 32) and np.array_equal(o1, o2)
    assert [len(e.apples) for e in v1.envs] == [5, 5]
    v1.set_progress(0.0)
    v2.set_progress(0.0)
    o1 = v1.reset()
    o2 = v2.reset()
    assert [len(e.apples) for e in v1.envs] == [1, 1]
    done_seen = False
    for _ in range(5):
        o1, r1, d1, i1 = v1.step(np.array([2, 3]))
        o2, r2, d2, i2 = v2.step(np.array([2, 3]))
        assert np.array_equal(o1, o2) and np.array_equal(r1, r2)
        assert np.array_equal(d1, d2)
        assert np.isfinite(r1).all()
        assert i1[0]["steps"] >= 1
        if d1.any():
            done_seen = True
            assert all(x["steps"] <= 5 for x in i1)
    assert done_seen


def test_compute_gae_manual():
    rewards = np.array([[1.0], [2.0]], dtype=np.float32)
    values = np.array([[0.5], [1.0]], dtype=np.float32)
    dones = np.array([[0.0], [1.0]], dtype=np.float32)
    last = np.array([5.0], dtype=np.float32)
    adv, ret = compute_gae(rewards, values, dones, last,
                           gamma=0.9, gae_lambda=0.8)
    np.testing.assert_allclose(adv[:, 0], [2.12, 1.0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ret[:, 0], [2.62, 2.0], rtol=1e-6, atol=1e-6)


def test_actor_critic_init_and_action_sampling():
    ac = _toy_ac()
    for layer, gain in ((ac.actor.layers[0], math.sqrt(2.0)),
                        (ac.actor.layers[1], 0.01),
                        (ac.critic.layers[0], math.sqrt(2.0)),
                        (ac.critic.layers[1], 1.0)):
        sv = np.linalg.svd(layer.W, compute_uv=False)
        np.testing.assert_allclose(sv, gain, rtol=1e-4, atol=1e-5)
        assert np.all(layer.b == 0.0)
    rng = np.random.default_rng(0)
    frames = rng.random((7, 32, 32)).astype(np.float32)
    a, logp, v = ac.act(frames, rng=rng)
    assert a.shape == (7,) and a.dtype == np.int64
    assert logp.shape == (7,) and v.shape == (7,)
    assert set(np.unique(a)).issubset({0, 1, 2})
    a_det, _, _ = ac.act(frames, deterministic=True)
    logits, _, _ = ac.forward(frames)
    assert np.array_equal(a_det, logits.argmax(axis=1))
    # sampling distribution matches softmax in expectation
    rng = np.random.default_rng(1)
    logits = np.log(np.array([[0.7, 0.2, 0.1]], dtype=np.float32))
    counts = np.bincount(_sample_categorical(
        np.repeat(logits, 4000, axis=0), rng), minlength=3)
    np.testing.assert_allclose(counts / counts.sum(), [0.7, 0.2, 0.1],
                               atol=0.02)


def test_ppo_gradients_match_finite_differences():
    ac = _toy_ac()
    rng = np.random.default_rng(5)
    B = 5
    frames = rng.random((B, 32, 32)).astype(np.float32)
    actions = np.array([0, 2, 1, 0, 1], dtype=np.int64)
    logits, _, _ = ac.forward(frames)
    old_logp = _log_softmax(logits)[np.arange(B), actions].astype(np.float32)
    adv = np.array([0.7, -0.4, 1.1, -0.2, 0.5], dtype=np.float32)
    ret = np.array([0.3, -0.8, 0.9, 0.1, -0.5], dtype=np.float32)
    kwargs = dict(clip=0.2, vf_coef=0.5, ent_coef=0.003)
    stats = ppo_loss_and_grads(ac, frames, actions, old_logp, adv, ret,
                               **kwargs)
    assert stats["ratio_mean"] == pytest.approx(1.0, abs=1e-6)
    assert stats["clip_frac"] == 0.0
    assert np.isfinite(stats["loss"])

    layers = [
        ("actor.0", ac.actor.layers[0]), ("actor.1", ac.actor.layers[1]),
        ("critic.0", ac.critic.layers[0]), ("critic.1", ac.critic.layers[1]),
    ] + [(f"encoder.{i}", layer)
         for i, layer in enumerate(ac.encoder.layers)]
    analytic = {}
    for name, layer in layers:
        analytic[name + ".W"] = layer.gW.copy()
        analytic[name + ".b"] = layer.gb.copy()

    eps = 1e-3
    checked = 0
    for name, layer in layers:
        if name.startswith("encoder."):
            # Sample a subset of the large encoder tensors.
            flat_indices = list(range(0, min(10, layer.W.size), 1))
            bias_indices = list(range(min(8, layer.b.size)))
        else:
            flat_indices = list(range(layer.W.size))
            bias_indices = list(range(layer.b.size))
        for idx in flat_indices:
            orig = float(layer.W.flat[idx])
            layer.W.flat[idx] = orig + eps
            lp = ppo_loss_and_grads(ac, frames, actions, old_logp, adv, ret,
                                    **kwargs)["loss"]
            layer.W.flat[idx] = orig - eps
            lm = ppo_loss_and_grads(ac, frames, actions, old_logp, adv, ret,
                                    **kwargs)["loss"]
            layer.W.flat[idx] = orig
            num = (lp - lm) / (2 * eps)
            ana = float(analytic[name + ".W"].flat[idx])
            assert abs(num - ana) <= 2e-4 + 2e-2 * abs(ana), (
                name, idx, num, ana)
            checked += 1
        for idx in bias_indices:
            orig = float(layer.b[idx])
            layer.b[idx] = orig + eps
            lp = ppo_loss_and_grads(ac, frames, actions, old_logp, adv, ret,
                                    **kwargs)["loss"]
            layer.b[idx] = orig - eps
            lm = ppo_loss_and_grads(ac, frames, actions, old_logp, adv, ret,
                                    **kwargs)["loss"]
            layer.b[idx] = orig
            num = (lp - lm) / (2 * eps)
            ana = float(analytic[name + ".b"][idx])
            assert abs(num - ana) <= 2e-4 + 2e-2 * abs(ana), (
                name, idx, num, ana)
            checked += 1
    assert checked > 100


def test_encoder_copy_and_scratch_shapes():
    model = TinyJEPA(latent_dim=8, n_actions=4, seed=4)
    enc = encoder_from_world_model(model)
    assert enc.sizes == list(model.nets["enc"].sizes)
    for key, val in enc.parameters().items():
        assert np.array_equal(val, model.nets["enc"].parameters()[key])
    enc.layers[0].W[:] = 0.0
    assert np.abs(model.nets["enc"].layers[0].W).max() > 0.0
    scratch = _scratch_encoder(latent_dim=8, n_actions=4, seed=4)
    assert scratch.sizes == [1024, 128, 64, 8]
    fresh = TinyJEPA(latent_dim=8, n_actions=4, seed=4)
    for key, val in scratch.parameters().items():
        assert np.array_equal(val, fresh.nets["enc"].parameters()[key])


def test_evaluate_policy_and_train_ppo_smoke():
    ac = _toy_ac()
    ev1 = evaluate_policy(ac, layout_ids=[90, 91], n_episodes=2, max_steps=6,
                          seed=3)
    ev2 = evaluate_policy(ac, layout_ids=[90, 91], n_episodes=2, max_steps=6,
                          seed=3)
    assert ev1 == ev2
    assert set(ev1) == {"success_rate", "apples_eaten", "return", "length",
                        "n_episodes"}
    assert ev1["n_episodes"] == 2
    assert 0.0 <= ev1["success_rate"] <= 1.0

    from tiny_jepa.nn import MLP
    enc = MLP([1024, 8, 4], seed=0)
    before = {k: v.copy() for k, v in enc.parameters().items()}
    hist = {}
    out = train_ppo(
        enc, seed=0, steps=64, n_envs=4, rollout=8, epochs=2,
        minibatch=16, lr=5e-4, encoder_lr=1e-4, max_steps=10,
        head_hidden=8, n_actions=4, eval_every_updates=1, eval_episodes=2,
        eval_layouts=[90, 91], history=hist)
    assert out["n_updates"] == 2 and out["global_steps"] == 64
    assert len(hist["train"]) == 2 and len(hist["eval"]) == 2
    assert out["final_eval"] is hist["eval"][-1]
    for row in hist["train"]:
        for v in row.values():
            assert np.isfinite(v)
    for row in hist["eval"]:
        for k in ("success_rate", "apples_eaten", "return", "length"):
            assert np.isfinite(row[k])
    after = enc.parameters()
    assert any(not np.array_equal(before[k], after[k]) for k in before)
    assert hist["config"]["eval_layouts"] == [90, 91]
    assert hist["config"]["encoder_lr"] == 1e-4


def _toy_training_data():
    rng = np.random.default_rng(0)
    N, T = 4, 4
    frames = rng.random((N, T + 1, 32, 32)).astype(np.float32)
    actions = rng.integers(0, 4, size=(N, T))
    shaped = np.zeros((N, T), dtype=np.float32)
    shaped[:, 1] = 1.0
    return {
        "frames": frames, "actions": actions, "shaped": shaped,
        "binary": (shaped > 0.5).astype(np.float32),
        "pellet_xy": np.zeros((N, T + 1, 2), dtype=np.float32),
        "agent_xy": np.zeros((N, T + 1, 2), dtype=np.float32),
    }


def _record_lrs(steps, **schedule):
    d = _toy_training_data()
    model = TinyJEPA(latent_dim=4, n_actions=4, seed=0)
    seen = []
    holder = {}

    def data_fn(rng):
        if "trainer" in holder:
            seen.append(float(holder["trainer"].opt.lr))
        return d

    _run_training(model, data_fn, steps, 4, 0, 0, 0.0, lr=0.01,
                  trainer_out=holder, **schedule)
    return seen


def test_lr_schedule_default_and_cosine():
    seen_default = _record_lrs(4)
    assert seen_default == pytest.approx([0.01] * 4, abs=1e-12)
    seen_explicit = _record_lrs(4, lr_warmup=0, lr_schedule="constant")
    assert seen_explicit == seen_default
    seen_warm = _record_lrs(5, lr_warmup=3, lr_schedule="cosine")
    expected = [0.01 * 1 / 3, 0.01 * 2 / 3, 0.01, 0.01,
                0.01 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * 0.5)))]
    assert seen_warm == pytest.approx(expected, abs=1e-12)
    seen_cos0 = _record_lrs(4, lr_warmup=0, lr_schedule="cosine")
    expected0 = [0.01 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * k / 4)))
                 for k in (0, 1, 2, 3)]
    assert seen_cos0 == pytest.approx(expected0, abs=1e-12)
    with pytest.raises(ValueError):
        _record_lrs(2, lr_schedule="linear")
    with pytest.raises(ValueError):
        _record_lrs(2, lr_warmup=-1)
