"""Tests for the fixed-apple Snake main environment and its trainer wiring."""

import numpy as np
import pytest

from tiny_jepa import SnakeWorld
from tiny_jepa._snake import (
    APPLE_VAL,
    BODY_VAL,
    CANVAS,
    HEAD_VAL,
    N_ACTIONS,
    collect_episodes,
    greedy_action,
)
from tiny_jepa.train import _sample, _sample_seq, train_on_data


def test_initial_state_render_and_determinism():
    w = SnakeWorld(seed=0)
    frame = w.render()
    assert frame.shape == (CANVAS, CANVAS) and frame.dtype == np.float32
    assert w.length == 3 and w.head == (4, 4) and w.direction == (0, 1)
    assert len(w.apples) == 5 and w.apples == sorted(w.apples)
    assert not w.done and w.apples_eaten == 0
    vals = np.unique(frame).tolist()
    assert len(vals) == 4 and vals[0] == 0.0 and vals[-1] == 1.0
    for expected in (BODY_VAL, APPLE_VAL, HEAD_VAL):
        assert any(np.isclose(expected, v) for v in vals)
    assert w.apples == SnakeWorld(seed=0).apples
    assert np.array_equal(frame, SnakeWorld(seed=0).render())
    assert w.apples != SnakeWorld(seed=1).apples


def test_fixed_apples_terminate_when_all_eaten_no_respawn():
    w = SnakeWorld(seed=0, grid=4, n_apples=1, apples=[(2, 3)])
    frame, rew = w.step(3)  # head (2,2) heading right -> eat the only apple
    assert rew == 1.0 and w.last_shaped == 1.0
    assert w.done and w.done_reason == "all_apples"
    assert w.apples == [] and w.apples_eaten == 1 and w.length == 4
    assert w.head == (2, 3)
    assert w.apple_xy is None
    assert np.allclose(w.pellet, w.agent)
    for a in range(N_ACTIONS):
        frame2, rew2 = w.step(a)
        assert rew2 == 0.0
        assert np.array_equal(frame2, frame)
        assert np.array_equal(w.render(), frame)
        assert w.done and w.apples == [] and w.apples_eaten == 1
        assert w.length == 4


def test_wall_collision_terminates():
    w = SnakeWorld(seed=0, grid=4, n_apples=2, apples=[(0, 0), (0, 1)])
    _, rew = w.step(3)  # (2,2) -> (2,3), no apple
    assert rew == 0.0 and not w.done
    frame, rew = w.step(3)  # (2,3) -> wall
    assert rew == -1.0 and w.last_shaped == -1.0
    assert w.done and w.done_reason == "wall"
    assert w.head == (2, 3) and w.apples_eaten == 0
    frame2, rew2 = w.step(2)
    assert rew2 == 0.0 and np.array_equal(frame, frame2)


def test_self_collision_terminates():
    apples = [(4, 5), (3, 5), (3, 4), (0, 7)]
    w = SnakeWorld(seed=0, grid=8, n_apples=4, apples=apples)
    _, r1 = w.step(3)  # right, eat (4,5)
    _, r2 = w.step(0)  # up, eat (3,5)
    _, r3 = w.step(2)  # left, eat (3,4)
    assert (r1, r2, r3) == (1.0, 1.0, 1.0)
    assert w.length == 6 and not w.done and len(w.apples) == 1
    _, r4 = w.step(1)  # down into the neck at (4,4)
    assert r4 == -1.0 and w.done and w.done_reason == "self"
    assert w.length == 6 and w.apples_eaten == 3 and len(w.apples) == 1


def test_reversal_ignored_and_invalid_action_raises():
    w = SnakeWorld(seed=0, grid=8, n_apples=1, apples=[(0, 0)])
    w.step(2)  # left is a reversal while heading right -> keeps moving right
    assert w.head == (4, 5) and w.direction == (0, 1)
    w.step(2)
    assert w.head == (4, 6) and w.direction == (0, 1)
    with pytest.raises(ValueError):
        w.step(N_ACTIONS)


def test_shaped_potential_and_nearest_apple_coordinates():
    w = SnakeWorld(seed=0, grid=8, n_apples=2, apples=[(4, 6), (1, 4)])
    assert np.allclose(w.agent, [18.0, 18.0])  # head (4,4), cell 4
    assert np.allclose(w.apple_xy, [26.0, 18.0])  # nearest apple is (4,6)
    assert np.allclose(w.pellet, w.apple_xy)
    _, rew = w.step(3)  # right -> (4,5): distance 2 -> 1
    assert rew == 0.0 and np.isclose(w.last_shaped, 0.2)
    _, rew = w.step(0)  # up -> (3,5): nearest apple (4,6) dist 2 -> 3?
    # head (3,5): d to (4,6)=2, to (1,4)=3 -> before was dist 1 to (4,6)
    assert rew == 0.0 and np.isclose(w.last_shaped, -0.2)


def test_greedy_action_eats_all_apples_without_dying():
    for seed in range(5):
        w = SnakeWorld(seed=seed, grid=8, n_apples=5)
        for _ in range(200):
            if w.done:
                break
            _, rew = w.step(greedy_action(w))
            assert rew >= 0.0
        assert w.done and w.done_reason == "all_apples"
        assert w.apples_eaten == 5 and w.apples == []


def test_collect_episodes_contract_and_padding():
    data = collect_episodes(8, 12, seed=3, grid=8, n_apples=3)
    N, T = 8, 12
    assert data["frames"].shape == (N, T + 1, 32, 32)
    assert data["frames"].dtype == np.float32
    assert data["actions"].shape == (N, T)
    assert data["rewards"].shape == (N, T) and data["shaped"].shape == (N, T)
    assert data["pellet"].shape == (N, T + 1, 2)
    assert data["agentxy"].shape == (N, T + 1, 2)
    assert data["pellet"] is data["pellet_xy"]
    assert data["agentxy"] is data["agent_xy"]
    assert data["valid"].shape == (N, T) and data["valid"].dtype == bool
    assert data["frames"].min() >= 0.0 and data["frames"].max() <= 1.0

    lengths = data["lengths"]
    assert np.array_equal(data["valid"].sum(axis=1), lengths)
    for e in range(N):
        L = int(lengths[e])
        assert 1 <= L <= T
        assert data["valid"][e, :L].all() and not data["valid"][e, L:].any()
        eaten = int((data["rewards"][e] > 0.5).sum())
        assert eaten == data["apples_eaten"][e] <= 3
        assert np.array_equal(data["rewards"][e] > 0.5,
                              data["shaped"][e] > 0.5)
        assert int((data["rewards"][e] < -0.5).sum()) <= 1
        if data["success"][e]:
            assert data["rewards"][e, L - 1] == 1.0 and eaten == 3
        for k in range(L, T + 1):
            assert np.array_equal(data["frames"][e, k],
                                  data["frames"][e, L])
            assert np.array_equal(data["agentxy"][e, k],
                                  data["agentxy"][e, L])
        if L < T:
            assert np.all(data["actions"][e, L:] == 0)
            assert np.all(data["rewards"][e, L:] == 0)
            assert np.all(data["shaped"][e, L:] == 0)

    data2 = collect_episodes(8, 12, seed=3, grid=8, n_apples=3)
    for key in ("frames", "actions", "rewards", "shaped", "pellet",
                "agentxy", "valid", "lengths", "apples_eaten", "success"):
        assert np.array_equal(data[key], data2[key])


def _poison_padded_transitions(data):
    N, T = data["actions"].shape
    d = {
        "frames": data["frames"].copy(),
        "actions": data["actions"].copy(),
        "shaped": data["shaped"].copy(),
        "binary": (data["shaped"] > 0.5).astype(np.float32),
        "pellet_xy": data["pellet"].copy(),
        "agent_xy": data["agentxy"].copy(),
        "valid": data["valid"].copy(),
    }
    assert (~d["valid"]).any(), "test data needs padded transitions"
    for e in range(N):
        L = int(data["lengths"][e])
        d["frames"][e, L + 1:] = np.nan
        d["shaped"][e, L:] = 999.0
        d["pellet_xy"][e, L + 1:] = np.nan
        d["agent_xy"][e, L + 1:] = np.nan
    return d


def test_sample_and_sample_seq_ignore_padded_transitions():
    data = collect_episodes(8, 10, seed=5, grid=8, n_apples=2)
    d = _poison_padded_transitions(data)
    rng = np.random.default_rng(0)
    for _ in range(50):
        ft, fa, fn, sh, px, ax = _sample(d, 32, rng, eat_frac=0.5)
        for arr in (ft, fn, sh, px, ax):
            assert np.isfinite(arr).all()
        assert (sh < 900.0).all()
        assert np.isfinite(fa).all()
    for _ in range(30):
        sft, sfa, sfn, sh, px, ax = _sample_seq(d, 16, 3, rng)
        for arr in (sft, sfn, sh, px, ax):
            assert np.isfinite(arr).all()
        assert (sh < 900.0).all()
    # A mask with no valid window for the requested horizon must raise.
    data_short = collect_episodes(4, 4, seed=5, grid=8, n_apples=2)
    data_short["valid"][:] = False
    data_short["valid"][:, 0] = True
    d_short = {
        "frames": data_short["frames"],
        "actions": data_short["actions"],
        "shaped": data_short["shaped"],
        "binary": (data_short["shaped"] > 0.5).astype(np.float32),
        "pellet_xy": data_short["pellet"],
        "agent_xy": data_short["agentxy"],
        "valid": data_short["valid"],
    }
    with pytest.raises(ValueError):
        _sample_seq(d_short, 4, 2, rng)


def test_train_on_data_snake_with_valid_mask_and_sadl():
    data = collect_episodes(16, 16, seed=11, grid=8, n_apples=3)
    hist = []
    model = train_on_data(
        data["frames"], data["actions"], data["shaped"],
        pellet_xy=data["pellet"], agent_xy=data["agentxy"],
        valid=data["valid"], steps=6, batch=16, seed=1, log_every=0,
        n_actions=N_ACTIONS, sigreg_weight=0.03, sadl_weight=0.01,
        rollout_steps=2, history=hist, pred_residual=True,
    )
    assert model.n_actions == N_ACTIONS
    assert len(hist) == 6
    for row in hist:
        for value in row.values():
            assert np.isfinite(value)
    assert hist[-1]["sadl"] >= 0.0
    z = model.encode_batch(data["frames"][:2, 0])
    assert z.shape == (2, 32) and np.isfinite(z).all()


def test_train_on_data_valid_none_unchanged():
    rng = np.random.default_rng(0)
    N, T = 8, 4
    frames = rng.random((N, T + 1, 32, 32)).astype(np.float32)
    actions = rng.integers(0, N_ACTIONS, size=(N, T))
    shaped = np.zeros((N, T), dtype=np.float32)
    shaped[:, 1] = 1.0
    h1, h2 = [], []
    train_on_data(frames, actions, shaped, steps=3, batch=8, seed=2,
                  log_every=0, n_actions=N_ACTIONS, history=h1)
    train_on_data(frames, actions, shaped, steps=3, batch=8, seed=2,
                  log_every=0, n_actions=N_ACTIONS, history=h2, valid=None)
    for r1, r2 in zip(h1, h2):
        assert r1.keys() == r2.keys()
        for k in r1:
            assert r1[k] == r2[k]
