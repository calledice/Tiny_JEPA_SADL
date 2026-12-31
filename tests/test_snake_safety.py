"""Tests for the explicit collision/death penalty in latent planning."""

import os
import sys

import numpy as np
import pytest

from tiny_jepa import SnakeWorld
from tiny_jepa._snake import N_ACTIONS, collect_episodes, greedy_action
from tiny_jepa.planning_latent import plan_latent_cem
from tiny_jepa.safety import CollisionHead
from tiny_jepa.train import train_on_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

import snake_safety_compare as ssc  # noqa: E402


class _ToyPred:
    """action 4: +1 along dim 0; action 3: -1 along dim 0; others: stay."""

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        z = x[:, :4]
        a = x[:, 4:9].argmax(axis=1)
        delta = np.zeros_like(z)
        delta[a == 3, 0] = -1.0
        delta[a == 4, 0] = 1.0
        return z + delta


class _ToyModel:
    n_actions = 5
    latent_dim = 4

    def __init__(self):
        self.nets = {"pred": _ToyPred()}

    def encode(self, frame):
        return np.asarray(frame, dtype=np.float32).ravel()[:4]


class _LinearValue:
    """V(z) = z[0]."""

    def predict(self, z):
        z = np.asarray(z, dtype=np.float32)
        single = z.ndim == 1
        v = z[:, 0] if not single else z[0]
        return float(v) if single else v


class _RiskByAction:
    """Collision risk depends only on the chosen action."""

    def __init__(self, risks):
        self.risks = np.asarray(risks, dtype=np.float64)

    def predict(self, z, actions):
        a = np.asarray(actions, dtype=int)
        return self.risks[a]


def test_collision_head_bce_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    head = CollisionHead(latent_dim=4, n_actions=3, hidden=6, seed=2)
    z = rng.standard_normal((5, 4)).astype(np.float32)
    a = rng.integers(0, 3, size=5)
    y = np.array([1, 0, 0, 1, 0], dtype=np.float32)
    x, _ = head._features(z, a)

    def loss():
        logits = head.net.forward(x)[:, 0]
        p = 1.0 / (1.0 + np.exp(-logits))
        return float(-np.mean(y * np.log(p + 1e-7)
                              + (1.0 - y) * np.log(1.0 - p + 1e-7)))

    logits = head.net.forward(x)[:, 0]
    p = 1.0 / (1.0 + np.exp(-logits))
    # d BCE / d logit = (p - y) / B
    head.net.backward(((p - y) / len(y))[:, None])
    analytic = head.net.layers[0].gW.copy()
    layer = head.net.layers[0]
    eps = 1e-3
    for i, j in [(0, 0), (1, 2), (3, 0), (2, 5)]:
        orig = layer.W[i, j]
        layer.W[i, j] = orig + eps
        lp = loss()
        layer.W[i, j] = orig - eps
        lm = loss()
        layer.W[i, j] = orig
        numeric = (lp - lm) / (2.0 * eps)
        assert analytic[i, j] == pytest.approx(numeric, rel=2e-2, abs=2e-4)


def test_collision_head_fit_learns_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    N = 600
    Z = rng.standard_normal((N, 8)).astype(np.float32)
    A = rng.integers(0, 4, size=N)
    y = ((Z[:, 0] + 2.0 * (A == 2)) > 1.8).astype(np.float32)
    assert 0.05 < y.mean() < 0.5
    head = CollisionHead(latent_dim=8, n_actions=4, hidden=16, seed=0)
    head.fit(Z, A, y, steps=400, batch=64, lr=3e-3, seed=0, pos_frac=0.5)
    assert np.isfinite(head.train_loss[0]) and np.isfinite(head.train_loss[-1])
    assert head.train_loss[-1] < head.train_loss[0]
    pred = head.predict(Z, A)
    assert pred.shape == (N,)
    assert np.all((pred >= 0.0) & (pred <= 1.0))
    assert np.mean((pred > 0.5) == (y > 0.5)) > 0.85
    single = head.predict(Z[0], int(A[0]))
    assert isinstance(single, float)
    assert single == pytest.approx(float(pred[0]), abs=1e-6)
    # single action broadcasts over a batch
    batch_one_action = head.predict(Z[:4], int(A[0]))
    assert batch_one_action.shape == (4,)
    path = os.path.join(tmp_path, "collision.npz")
    head.save(path)
    head2 = CollisionHead.load(path)
    assert np.allclose(head.predict(Z, A), head2.predict(Z, A), atol=1e-6)
    assert head2.n_actions == 4 and head2.latent_dim == 8


def test_collision_head_fit_validation_and_no_positives():
    Z = np.zeros((8, 4), dtype=np.float32)
    A = np.zeros(8, dtype=int)
    y = np.zeros(8, dtype=np.float32)
    head = CollisionHead(latent_dim=4, n_actions=2, hidden=4, seed=0)
    # No positives: zero-risk head is still trainable (pos slots empty)
    head.fit(Z, A, y, steps=5, batch=4, lr=1e-2, seed=0, pos_frac=0.5)
    assert head.predict(Z[:3], A[:3]).shape == (3,)
    with pytest.raises(ValueError):
        head.fit(Z, A[:-1], y, steps=5)
    with pytest.raises(ValueError):
        head.predict(np.zeros((2, 5), np.float32), np.zeros(2, int))
    with pytest.raises(ValueError):
        head.predict(Z[:2], np.array([0, 5]))
    with pytest.raises(ValueError):
        head.fit(Z, A, y, steps=5, pos_frac=1.5)


def test_planner_collision_penalty_formula_survival_product():
    toy = _ToyModel()
    z0 = np.zeros(4, dtype=np.float32)
    risk = _RiskByAction([0.0, 0.0, 0.0, 0.0, 0.4])
    lam = 1.0
    # base: linear V(z) = z[0]; [4,4,4] -> 1+2+3 = 6; collision risk
    # 0.4 + 0.6*0.4 + 0.6^2*0.4 = 0.784.
    action, info = plan_latent_cem(
        toy, z0, value_head=_LinearValue(), collision_head=risk,
        collision_penalty=lam, horizon=3, n_samples=64, n_elite=12,
        n_iters=4, gamma=1.0, seed=0, return_info=True)
    assert action == 4
    assert info["best_seq"] == [4, 4, 4]
    assert info["objective"] == "value+collision_penalty"
    assert info["collision_penalty"] == pytest.approx(lam)
    assert info["base_score"] == pytest.approx(6.0)
    expected_collision = 0.4 + 0.6 * 0.4 + 0.36 * 0.4
    assert info["collision_score"] == pytest.approx(expected_collision)
    assert info["best_score"] == pytest.approx(6.0 - lam * expected_collision)
    # gamma discounting applies to the first-collision probability
    action_g, info_g = plan_latent_cem(
        toy, z0, value_head=_LinearValue(), collision_head=risk,
        collision_penalty=lam, horizon=3, n_samples=64, n_elite=12,
        n_iters=4, gamma=0.5, seed=0, return_info=True)
    assert info_g["best_seq"] == [4, 4, 4]
    # base = 1*0.5^0 + 2*0.5^1 + 3*0.5^2 = 2.75
    assert info_g["base_score"] == pytest.approx(2.75)
    expected_g = 0.4 * 0.5 ** 0 + 0.6 * 0.4 * 0.5 ** 1 \
        + 0.36 * 0.4 * 0.5 ** 2
    assert info_g["collision_score"] == pytest.approx(expected_g)
    assert info_g["best_score"] == pytest.approx(2.75 - lam * expected_g)


def test_planner_collision_penalty_avoids_risky_action():
    toy = _ToyModel()
    z0 = np.zeros(4, dtype=np.float32)
    risky = _RiskByAction([0.0, 0.0, 0.0, 0.0, 1.0])
    # Without penalty the value objective picks action 4.
    a0, i0 = plan_latent_cem(
        toy, z0, value_head=_LinearValue(), horizon=2, n_samples=64,
        n_elite=12, n_iters=4, seed=0, return_info=True)
    assert a0 == 4 and i0["objective"] == "value"
    assert "collision_score" not in i0
    # With a large enough penalty action 4's future is penalized by 1.0.
    a1, i1 = plan_latent_cem(
        toy, z0, value_head=_LinearValue(), collision_head=risky,
        collision_penalty=5.0, horizon=2, n_samples=64, n_elite=12,
        n_iters=4, seed=0, return_info=True)
    assert a1 != 4
    assert i1["collision_score"] == pytest.approx(0.0)
    assert i1["base_score"] == pytest.approx(0.0)
    assert i1["best_score"] == pytest.approx(0.0)
    # Small penalty keeps the value-preferred action: [4,4] base = 3.0,
    # collision = 1.0 + 0*1.0 = 1.0 -> 3.0 - 0.5*1.0 = 2.5 > 0.
    a2, i2 = plan_latent_cem(
        toy, z0, value_head=_LinearValue(), collision_head=risky,
        collision_penalty=0.5, horizon=2, n_samples=64, n_elite=12,
        n_iters=4, seed=0, return_info=True)
    assert a2 == 4
    assert i2["best_score"] == pytest.approx(2.5)
    assert i2["base_score"] == pytest.approx(3.0)
    assert i2["collision_score"] == pytest.approx(1.0)


def test_collision_penalty_combines_with_reward_and_goal_objectives():
    toy = _ToyModel()
    z0 = np.zeros(4, dtype=np.float32)
    risk = _RiskByAction([0.0, 0.0, 0.0, 0.0, 0.5])
    vh = _LinearValue()
    kwargs = dict(horizon=2, n_samples=32, n_elite=8, n_iters=3, seed=1,
                  return_info=True, collision_head=risk, collision_penalty=0.1)
    a_g, i_g = plan_latent_cem(
        toy, z0, z_goal=np.array([2.0, 0.0, 0.0, 0.0], np.float32), **kwargs)
    assert i_g["objective"] == "goal+collision_penalty"
    assert np.isfinite(i_g["best_score"]) and np.all(np.isfinite(i_g["elite_mean"]))
    assert 0 <= a_g < toy.n_actions
    assert "collision_score" in i_g and "base_score" in i_g
    # default path (no collision head) keeps the exact old info keys
    a_d, i_d = plan_latent_cem(
        toy, z0, z_goal=np.array([2.0, 0.0, 0.0, 0.0], np.float32),
        horizon=2, n_samples=32, n_elite=8, n_iters=3, seed=1,
        return_info=True)
    assert i_d["objective"] == "goal"
    assert "collision_score" not in i_d
    _ = vh


def test_plan_latent_collision_argument_validation():
    toy = _ToyModel()
    z0 = np.zeros(4, dtype=np.float32)
    vh = _LinearValue()
    risk = _RiskByAction([0.0] * 5)
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, value_head=vh, collision_penalty=1.0)
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, value_head=vh, collision_head=risk)
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, value_head=vh, collision_head=risk,
                        collision_penalty=0.0)
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, value_head=vh, collision_head=risk,
                        collision_penalty=-1.0)
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, value_head=vh, collision_head=risk,
                        collision_penalty=float("nan"))
    with pytest.raises(ValueError):
        plan_latent_cem(toy, z0, value_head=vh, collision_head=risk,
                        collision_penalty=float("inf"))
    # no collision args (or explicit zero) leaves the default path untouched
    a1, i1 = plan_latent_cem(toy, z0, value_head=vh, horizon=2,
                             n_samples=16, n_elite=4, n_iters=2, seed=3,
                             return_info=True)
    a2, i2 = plan_latent_cem(toy, z0, value_head=vh, horizon=2,
                             n_samples=16, n_elite=4, n_iters=2, seed=3,
                             return_info=True, collision_head=None,
                             collision_penalty=0.0)
    assert a1 == a2 and i1 == i2


def test_roc_auc_handles_ties_and_extremes():
    y = np.array([0, 0, 1, 1])
    assert ssc.roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert ssc.roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    assert ssc.roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)
    assert np.isnan(ssc.roc_auc(np.zeros(4), np.arange(4)))


def test_snake_collision_builder_diagnostics_and_planner_end_to_end():
    data = collect_episodes(24, 12, seed=3, grid=4, n_apples=4)
    assert (data["shaped"] < -0.5).sum() > 0  # need death transitions
    model = train_on_data(
        data["frames"], data["actions"], data["shaped"],
        pellet_xy=data["pellet"], agent_xy=data["agentxy"],
        valid=data["valid"], steps=3, batch=16, seed=1, log_every=0,
        n_actions=N_ACTIONS)
    cfg = dict(ssc.SAFETY_CONFIG)
    cfg.update(steps=30, batch=16, hidden=16, n_imagined=80)
    head, info = ssc.build_snake_collision_head(model, data, cfg)
    assert info["n_real"] == int(data["valid"].sum())
    assert info["n_total"] >= info["n_real"]
    assert info["positive_fraction"] > 0.0
    assert np.isfinite(info["initial_loss"]) and np.isfinite(info["final_loss"])
    z = model.encode_batch(data["frames"][:2, 0])
    p = head.predict(z, np.array([0, 1]))
    assert p.shape == (2,)
    assert np.all((p >= 0.0) & (p <= 1.0))
    diag = ssc.collision_diagnostics(model, head, data)
    assert "real" in diag and "n" in diag["real"]
    assert diag["real"]["n"] == int(data["valid"].sum())
    assert 0.0 <= diag["real"]["mean_pred"] <= 1.0
    # run one real Snake episode with the safety planner
    from tiny_jepa.planning_latent import LatentValue  # noqa: F401
    class _Zero:
        def predict(self, z):
            z = np.asarray(z, dtype=np.float32)
            return 0.0 if z.ndim == 1 else np.zeros(z.shape[0], np.float32)
    w = SnakeWorld(seed=9000, grid=4, n_apples=4)
    frame = w.render()
    a, pinfo = plan_latent_cem(
        model, frame, value_head=_Zero(), collision_head=head,
        collision_penalty=1.0, horizon=2, n_samples=16, n_elite=4,
        n_iters=1, seed=0, return_info=True)
    assert 0 <= a < N_ACTIONS
    assert pinfo["objective"] == "value+collision_penalty"
    assert np.isfinite(pinfo["best_score"])
    assert np.isfinite(pinfo["collision_score"])
    _ = greedy_action(w)
