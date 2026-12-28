"""Tests for tiny_jepa.planning_latent (pure latent-space planning)."""

import os
import sys

import numpy as np
import pytest

from tiny_jepa import TinyJEPA
from tiny_jepa.model import one_hot
from tiny_jepa.planning_latent import (
    LatentValue,
    imagine_batch,
    plan_latent_cem,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

import latent_planning_eval as lpe  # noqa: E402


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


class _LatentCoordReward:
    """R(z, a) = z[0]: depends only on the latent, never on the action."""

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        return x[:, 0:1].copy()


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


def _manual_sum_score(toy, value_head, z0, seq, beta, gamma=1.0):
    """Reference pre-action reward + optional value score for one sequence."""
    seq_arr = np.asarray([seq], dtype=np.int64)
    horizon = seq_arr.shape[1]
    traj = imagine_batch(toy, z0, seq_arr)[0]
    discounts = gamma ** np.arange(horizon)
    rewards = []
    for t in range(horizon):
        z_pre = z0 if t == 0 else traj[t - 1]
        x = np.concatenate(
            [z_pre[None], one_hot(seq_arr[:, t], toy.n_actions)], axis=1)
        rewards.append(float(toy.nets["reward"].forward(x)[0, 0]))
    rewards = np.asarray(rewards, dtype=np.float64)
    reward_s = float((rewards * discounts).sum())
    if value_head is None:
        return reward_s
    vals = np.asarray(value_head.predict(traj), dtype=np.float64)
    value_s = float((vals * discounts).sum())
    return reward_s + float(beta) * value_s


def test_reward_only_uses_pre_action_latent_indexing():
    toy = _ToyModel()
    toy.nets["reward"] = _LatentCoordReward()
    z0 = np.zeros(4, dtype=np.float32)
    # H=1: R(z_0, a) = z_0[0] = 0 for every action.  The old post-action
    # indexing evaluated R(z_1, a), which is nonzero for actions 3/4.
    action1, info1 = plan_latent_cem(
        toy, z0, use_reward_head=True, horizon=1, n_samples=64,
        n_elite=12, n_iters=4, seed=0, return_info=True)
    assert 0 <= action1 < toy.n_actions
    assert info1["best_score"] == 0.0
    assert info1["first_iter_score_std"] == 0.0
    # H=2: pre-action score = R(z_0, a_0) + R(z_1, a_1) = 0 + delta(a_0);
    # maximum +1 is reached by first action 4.  The post-action score for
    # the same [4, 4] sequence would be R(z_1, a_0) + R(z_2, a_1) = 3.
    action2, info2 = plan_latent_cem(
        toy, z0, use_reward_head=True, horizon=2, n_samples=64,
        n_elite=12, n_iters=4, seed=0, return_info=True)
    assert action2 == 4
    assert info2["best_seq"] == [4, 4]
    assert info2["best_score"] == pytest.approx(1.0)
    manual = _manual_sum_score(toy, None, z0, info2["best_seq"], beta=0.0)
    assert info2["best_score"] == pytest.approx(manual)
    traj = imagine_batch(toy, z0, np.array([info2["best_seq"]]))[0]
    post = 0.0
    for t in range(2):
        x = np.concatenate([
            traj[t][None],
            one_hot(np.array([info2["best_seq"][t]]), toy.n_actions)],
            axis=1)
        post += float(toy.nets["reward"].forward(x)[0, 0])
    assert post == pytest.approx(3.0)
    assert post != pytest.approx(info2["best_score"])


def test_reward_plus_value_score_accumulation_and_modes():
    toy = _ToyModel()
    z0 = np.zeros(4, dtype=np.float32)
    goal = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vh = _QuadValue(goal)
    kwargs = dict(
        horizon=2, n_samples=64, n_elite=12, n_iters=4, gamma=1.0,
        value_score_mode="sum", reward_score_mode="sum", seed=0,
        return_info=True)
    a_r, info_r = plan_latent_cem(toy, z0, use_reward_head=True, **kwargs)
    a_v, info_v = plan_latent_cem(toy, z0, value_head=vh, **kwargs)
    a_c0, info_c0 = plan_latent_cem(
        toy, z0, value_head=vh, use_reward_head=True,
        reward_value_weight=0.0, **kwargs)
    a_c1, info_c1 = plan_latent_cem(
        toy, z0, value_head=vh, use_reward_head=True,
        reward_value_weight=1.0, **kwargs)
    a_c2, info_c2 = plan_latent_cem(
        toy, z0, value_head=vh, use_reward_head=True,
        reward_value_weight=2.0, **kwargs)

    assert info_r["objective"] == "reward"
    assert info_v["objective"] == "value"
    assert info_c0["objective"] == "reward_plus_value"
    assert info_c0["reward_value_weight"] == 0.0
    assert info_c1["reward_value_weight"] == 1.0
    # beta=0 combined reproduces the reward-only objective exactly.
    assert a_c0 == a_r
    assert info_c0["best_seq"] == info_r["best_seq"]
    assert info_c0["best_score"] == pytest.approx(info_r["best_score"])
    assert info_c0["objective"] != info_r["objective"]

    for beta, action, info in ((1.0, a_c1, info_c1),
                               (2.0, a_c2, info_c2)):
        assert action == 4
        assert info["best_seq"] == [4, 4]
        expected = _manual_sum_score(
            toy, vh, z0, info["best_seq"], beta=beta)
        assert info["best_score"] == pytest.approx(expected)
        # same sequence: reward sum 2.0, value sum -1.0
        assert info["best_score"] == pytest.approx(2.0 - beta)
    # For the same best sequence, combined = reward-only + beta * value-only.
    assert info_c1["best_score"] == pytest.approx(
        info_r["best_score"] + 1.0 * info_v["best_score"])
    assert info_c2["best_score"] == pytest.approx(
        info_r["best_score"] + 2.0 * info_v["best_score"])


def test_plan_latent_rejects_invalid_combined_objective():
    toy = _ToyModel()
    z0 = np.zeros(4, dtype=np.float32)
    vh = _QuadValue(z0)
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, value_head=vh, reward_value_weight=1.0)
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, use_reward_head=True,
                        reward_value_weight=1.0)
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, value_head=vh, use_reward_head=True)
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, value_head=vh, use_reward_head=True,
                        reward_value_weight=-0.1)
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, value_head=vh, use_reward_head=True,
                        reward_value_weight=float("nan"))
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, value_head=vh, use_reward_head=True,
                        reward_value_weight=float("inf"))
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, z_goal=z0, value_head=vh,
                        use_reward_head=True, reward_value_weight=1.0)


def test_combined_planner_deterministic_and_finite():
    toy = _ToyModel()
    z0 = np.zeros(4, dtype=np.float32)
    vh = _QuadValue(np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32))
    kwargs = dict(
        value_head=vh, use_reward_head=True, reward_value_weight=1.0,
        horizon=3, n_samples=32, n_elite=8, n_iters=3, gamma=1.0,
        seed=7, return_info=True)
    a1, i1 = plan_latent_cem(toy, z0, **kwargs)
    a2, i2 = plan_latent_cem(toy, z0, **kwargs)
    assert a1 == a2
    assert i1["best_seq"] == i2["best_seq"]
    assert i1["best_score"] == i2["best_score"]
    assert i1["elite_mean"] == i2["elite_mean"]
    assert i1["objective"] == "reward_plus_value"
    assert i1["reward_value_weight"] == 1.0
    assert 0 <= a1 < toy.n_actions
    assert np.isfinite(i1["best_score"])
    assert np.all(np.isfinite(i1["elite_mean"]))


def test_default_value_and_goal_paths_unchanged_golden():
    toy = _ToyModel()
    z0 = np.zeros(4, dtype=np.float32)
    goal = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    action, info = plan_latent_cem(
        toy, z0, value_head=_QuadValue(goal), horizon=2, n_samples=64,
        n_elite=12, n_iters=4, value_score_mode="final", seed=0,
        return_info=True)
    assert action == 4
    assert info == {
        "best_score": -0.0,
        "best_seq": [4, 4],
        "elite_mean": [-0.5, 0.0, 0.0, 0.0],
        "first_iter_score_std": 4.232385372044941,
        "objective": "value",
        "horizon": 2,
        "n_samples": 64,
        "n_elite": 12,
        "n_iters": 4,
    }
    action_g, info_g = plan_latent_cem(
        toy, z0, z_goal=np.array([3.0, 0.0, 0.0, 0.0], np.float32),
        horizon=3, n_samples=64, n_elite=12, n_iters=4, metric="l2",
        goal_score_type="absolute", goal_score_mode="final", seed=0,
        return_info=True)
    assert action_g == 4
    assert info_g == {
        "best_score": -0.0,
        "best_seq": [4, 4, 4],
        "elite_mean": [-1.2702200572599402, -0.08333333333333333, 0.0, 0.0],
        "first_iter_score_std": 1.1508158512193554,
        "objective": "goal",
        "horizon": 3,
        "n_samples": 64,
        "n_elite": 12,
        "n_iters": 4,
    }

    model = TinyJEPA(seed=5)
    rng = np.random.default_rng(2)
    frame = rng.random((32, 32)).astype(np.float32)
    v = LatentValue(latent_dim=model.latent_dim, hidden=16, seed=0)
    action_m, info_m = plan_latent_cem(
        model, frame, value_head=v, horizon=3, n_samples=16, n_elite=4,
        n_iters=2, seed=7, return_info=True)
    assert action_m == 0
    assert info_m == {
        "best_score": 1.5673055946826935,
        "best_seq": [0, 2, 2],
        "elite_mean": [1.4023002237081528, 1.4896092042326927],
        "first_iter_score_std": 0.38834049760689227,
        "objective": "value",
        "horizon": 3,
        "n_samples": 16,
        "n_elite": 4,
        "n_iters": 2,
    }


def test_strict_view_permissions_only_encode_pred_reward():
    base = TinyJEPA(seed=0)
    rng = np.random.default_rng(3)
    frame = rng.random((32, 32)).astype(np.float32)
    view = lpe._PlanningModelView(base, allow_reward=True)
    assert view.n_actions == base.n_actions
    assert view.latent_dim == base.latent_dim
    np.testing.assert_array_equal(view.encode(frame), base.encode(frame))
    x = rng.standard_normal(
        (4, base.latent_dim + base.n_actions)).astype(np.float32)
    np.testing.assert_array_equal(
        view.nets["pred"].forward(x), base.nets["pred"].forward(x))
    np.testing.assert_array_equal(
        view.nets["reward"].forward(x), base.nets["reward"].forward(x))
    for head in ("pellet", "agenth", "dec", "enc", "nonexistent"):
        with pytest.raises(PermissionError):
            _ = view.nets[head]
    for attr in ("plan", "perceive_pellet", "perceive_agent",
                 "encode_batch", "encode_with_hidden_batch",
                 "agent", "pellet", "world", "simulator"):
        with pytest.raises(PermissionError):
            getattr(view, attr)
    view_no_reward = lpe._PlanningModelView(base, allow_reward=False)
    _ = view_no_reward.nets["pred"]
    with pytest.raises(PermissionError):
        _ = view_no_reward.nets["reward"]


def test_strict_view_runs_all_three_scoring_arms():
    base = TinyJEPA(seed=0)
    rng = np.random.default_rng(0)
    frame = rng.random((32, 32)).astype(np.float32)
    v = LatentValue(latent_dim=base.latent_dim, hidden=16, seed=0)
    view_value = lpe._PlanningModelView(base, allow_reward=False)
    view_reward = lpe._PlanningModelView(base, allow_reward=True)
    kwargs = dict(horizon=2, n_samples=16, n_elite=4, n_iters=2,
                  gamma=1.0, seed=3, return_info=True)
    a_v, i_v = plan_latent_cem(
        view_value, frame, value_head=v, value_score_mode="sum", **kwargs)
    a_r, i_r = plan_latent_cem(
        view_reward, frame, use_reward_head=True,
        reward_score_mode="sum", **kwargs)
    a_c, i_c = plan_latent_cem(
        view_reward, frame, value_head=v, use_reward_head=True,
        reward_value_weight=1.0, value_score_mode="sum",
        reward_score_mode="sum", **kwargs)
    assert i_v["objective"] == "value"
    assert i_r["objective"] == "reward"
    assert i_c["objective"] == "reward_plus_value"
    assert i_c["reward_value_weight"] == 1.0
    for action, info in ((a_v, i_v), (a_r, i_r), (a_c, i_c)):
        assert 0 <= action < base.n_actions
        assert np.isfinite(info["best_score"])
        assert np.all(np.isfinite(info["elite_mean"]))


def test_planning_latent_source_has_no_shortcut_identifiers():
    path = os.path.join(ROOT, "tiny_jepa", "planning_latent.py")
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    for token in ("ACTION_DELTAS", "perceive_pellet", "perceive_agent",
                  "pellet_xy", "agent_xy", "CANVAS"):
        assert token not in src, f"shortcut token {token!r} in planner module"
