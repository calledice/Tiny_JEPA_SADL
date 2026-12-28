"""Tests for tiny_jepa.planning_latent (pure latent-space planning)."""

import os

import numpy as np
import pytest

from tiny_jepa import TinyJEPA
from tiny_jepa.planning_latent import (
    LatentValue,
    imagine_batch,
    plan_latent_cem,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _ToyPred:
    """Latent dynamics with clean action geometry.

    action 4: +1 along dim 0; action 3: -1 along dim 0;
    action 2: +1 along dim 1; action 1: -1 along dim 1; action 0: no motion.
    """

    def __init__(self):
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        x = np.asarray(x, dtype=np.float32)
        z = x[:, :4]
        a = x[:, 4:9].argmax(axis=1)
        delta = np.zeros_like(z)
        delta[a == 1, 1] = -1.0
        delta[a == 2, 1] = 1.0
        delta[a == 3, 0] = -1.0
        delta[a == 4, 0] = 1.0
        return z + delta


class _ToyReward:
    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        a = x[:, 4:9].argmax(axis=1)
        return (a == 4).astype(np.float32)[:, None]


class _ToyModel:
    n_actions = 5
    latent_dim = 4

    def __init__(self):
        self.nets = {"pred": _ToyPred(), "reward": _ToyReward()}

    def encode(self, frame):
        return np.asarray(frame, dtype=np.float32).ravel()[:4]


class _QuadValue:
    """V(z) = -||z - goal||^2 (maximized at the goal)."""

    def __init__(self, goal):
        self.goal = np.asarray(goal, dtype=np.float32)

    def predict(self, z):
        z = np.asarray(z, dtype=np.float32)
        single = z.ndim == 1
        if single:
            z = z[None]
        v = -np.sum((z - self.goal[None]) ** 2, axis=1)
        return float(v[0]) if single else v


def test_imagine_batch_matches_model_imagine():
    model = TinyJEPA(seed=3)
    rng = np.random.default_rng(0)
    frame = rng.random((32, 32)).astype(np.float32)
    z0 = model.encode(frame)
    seqs = rng.integers(0, model.n_actions, size=(4, 3))
    traj = imagine_batch(model, z0, seqs)
    assert traj.shape == (4, 3, model.latent_dim)
    assert np.all(np.isfinite(traj))
    for k in range(4):
        ref = model.imagine(z0, seqs[k].tolist())
        assert np.allclose(traj[k], ref, atol=1e-6)


def test_imagine_batch_validates_shapes_and_actions():
    model = TinyJEPA(seed=3)
    z0 = np.zeros(model.latent_dim, dtype=np.float32)
    with pytest.raises(ValueError):
        imagine_batch(model, z0, np.zeros((3,), dtype=int))
    with pytest.raises(ValueError):
        imagine_batch(model, z0, np.array([[0, 99]]))
    with pytest.raises(ValueError):
        imagine_batch(model, np.zeros((1, model.latent_dim), np.float32),
                      np.zeros((2, 1), dtype=int))


def test_goal_distance_planner_finds_optimal_latent_action():
    toy = _ToyModel()
    z0 = np.zeros(4, dtype=np.float32)
    z_goal = np.array([3.0, 0.0, 0.0, 0.0], dtype=np.float32)
    action, info = plan_latent_cem(
        toy, z0, z_goal=z_goal, horizon=3, n_samples=64, n_elite=12,
        n_iters=4, metric="l2", goal_score_type="absolute",
        goal_score_mode="final", seed=0, return_info=True)
    assert action == 4
    assert info["best_seq"] == [4, 4, 4]
    assert info["objective"] == "goal"
    assert np.all(np.isfinite(info["elite_mean"]))
    # progress scoring: moving toward the goal scores positively
    action_p, info_p = plan_latent_cem(
        toy, z0, z_goal=z_goal, horizon=2, n_samples=64, n_elite=12,
        n_iters=4, metric="l2", goal_score_type="progress", seed=0,
        return_info=True)
    assert action_p == 4
    assert info_p["best_score"] > 1.5


def test_value_and_reward_planners_find_optimal_latent_action():
    toy = _ToyModel()
    z0 = np.zeros(4, dtype=np.float32)
    goal = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    action, info = plan_latent_cem(
        toy, z0, value_head=_QuadValue(goal), horizon=2, n_samples=64,
        n_elite=12, n_iters=4, value_score_mode="final", seed=0,
        return_info=True)
    assert action == 4
    assert info["objective"] == "value"

    action_r, info_r = plan_latent_cem(
        toy, z0, use_reward_head=True, horizon=2, n_samples=64, n_elite=12,
        n_iters=4, seed=0, return_info=True)
    assert action_r == 4
    assert info_r["objective"] == "reward"


def test_planner_really_rolls_out_predictor():
    toy = _ToyModel()
    z0 = np.zeros(4, dtype=np.float32)
    plan_latent_cem(toy, z0, value_head=_QuadValue(z0), horizon=4,
                    n_samples=16, n_elite=4, n_iters=2, seed=1)
    # n_iters * horizon batched predictor calls
    assert toy.nets["pred"].calls == 8


def test_plan_latent_deterministic_and_finite():
    model = TinyJEPA(seed=5)
    rng = np.random.default_rng(2)
    frame = rng.random((32, 32)).astype(np.float32)
    v = LatentValue(latent_dim=model.latent_dim, hidden=16, seed=0)
    a1, i1 = plan_latent_cem(model, frame, value_head=v, horizon=3,
                             n_samples=16, n_elite=4, n_iters=2, seed=7,
                             return_info=True)
    a2, i2 = plan_latent_cem(model, frame, value_head=v, horizon=3,
                             n_samples=16, n_elite=4, n_iters=2, seed=7,
                             return_info=True)
    assert a1 == a2
    assert i1["best_seq"] == i2["best_seq"]
    assert 0 <= a1 < model.n_actions
    assert np.isfinite(i1["best_score"])
    assert np.all(np.isfinite(i1["elite_mean"]))
    assert i1["first_iter_score_std"] >= 0.0


def test_plan_latent_rejects_ambiguous_objective():
    toy = _ToyModel()
    z0 = np.zeros(4, dtype=np.float32)
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0)
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, z_goal=z0,
                        value_head=_QuadValue(z0))
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, z_goal=z0, metric="bogus")
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, z_goal=z0, horizon=0)


def test_latent_value_fit_reduces_loss_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((256, 8)).astype(np.float32)
    y = (2.0 * Z[:, 0] - Z[:, 1]).astype(np.float32)
    v = LatentValue(latent_dim=8, hidden=16, seed=0)
    v.fit(Z, y, steps=300, batch=64, lr=3e-3, seed=0)
    assert np.isfinite(v.train_loss[0]) and np.isfinite(v.train_loss[-1])
    assert v.train_loss[-1] < v.train_loss[0]
    pred = v.predict(Z)
    assert pred.shape == (256,)
    assert np.all(np.isfinite(pred))
    assert np.isfinite(v.predict(Z[0]))
    path = os.path.join(tmp_path, "v.npz")
    v.save(path)
    v2 = LatentValue.load(path)
    assert np.allclose(v.predict(Z), v2.predict(Z), atol=1e-6)


class _GuardedNets(dict):
    def __init__(self, inner):
        self._inner = inner
        super().__init__({"pred": inner["pred"], "reward": inner["reward"]})

    def __getitem__(self, key):
        if key not in ("pred", "reward"):
            raise AssertionError(f"forbidden model head accessed: {key}")
        return self._inner[key]


class _GuardedModel:
    """Only exposes what a latent-space planner is allowed to use."""

    def __init__(self, model):
        self._m = model
        self.n_actions = model.n_actions
        self.latent_dim = model.latent_dim
        self.nets = _GuardedNets(model.nets)

    def encode(self, frame):
        return self._m.encode(frame)

    def __getattr__(self, name):
        raise AssertionError(f"forbidden model attribute accessed: {name}")

    @property
    def plan(self):
        raise AssertionError("TinyJEPA.plan shortcut accessed")

    @property
    def perceive_pellet(self):
        raise AssertionError("pellet head accessed")

    @property
    def perceive_agent(self):
        raise AssertionError("agent head accessed")


def test_planner_runs_with_only_encode_and_predictor():
    base = TinyJEPA(seed=0)
    guarded = _GuardedModel(base)
    frame = np.zeros((32, 32), dtype=np.float32)
    v = LatentValue(latent_dim=base.latent_dim, hidden=16, seed=0)
    a, info = plan_latent_cem(guarded, frame, value_head=v, horizon=2,
                              n_samples=16, n_elite=4, n_iters=2, seed=3,
                              return_info=True)
    assert 0 <= a < base.n_actions
    assert np.isfinite(info["best_score"])
    # the guard really blocks the shortcut interface
    with pytest.raises(AssertionError):
        _ = guarded.plan
    with pytest.raises(AssertionError):
        guarded.perceive_pellet(frame)
    with pytest.raises(AssertionError):
        guarded.nets["pellet"]


def test_planning_latent_source_has_no_shortcut_identifiers():
    path = os.path.join(ROOT, "tiny_jepa", "planning_latent.py")
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    for token in ("ACTION_DELTAS", "perceive_pellet", "perceive_agent",
                  "pellet_xy", "agent_xy", "CANVAS"):
        assert token not in src, f"shortcut token {token!r} in planner module"
