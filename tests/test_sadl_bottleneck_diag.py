"""Tests for the v7 bottleneck-decomposition diagnostic helpers.

The diagnostic replays frozen v7 arms on seeds 115-117 and must not alter any
historical artifact.  These tests cover the numerical helpers, the fast
true-dynamics simulator used only for diagnostic oracle controls, the oracle
CEM planner semantics, and the integrity guard that protects the frozen v7
``screening.json`` hash.
"""

import copy
import os
import sys

import numpy as np
import pytest

from tiny_jepa import TinyJEPA
from tiny_jepa._orby import OrbyWorld, collect_episodes
from tiny_jepa.planning_latent import LatentValue

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sadl_bottleneck_diag as diag  # noqa: E402
import sadl_v2_compare as v2  # noqa: E402


def test_ranking_and_calibration_helpers():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert diag._corr(x, 2.0 * x + 1.0) == pytest.approx(1.0)
    assert diag._spearman(x, x) == pytest.approx(1.0)
    assert diag._spearman(x, -x) == pytest.approx(-1.0)
    # Ties get average ranks (1.5, 1.5, 3.0).
    assert np.allclose(diag._rankdata([5.0, 5.0, 7.0]), [1.5, 1.5, 3.0])
    # Spearman with ties equals Pearson on average ranks.
    y = np.array([1.0, 1.0, 2.0, 4.0, 5.0])
    assert diag._spearman(x, y) == pytest.approx(
        diag._corr(diag._rankdata(x), diag._rankdata(y)))

    assert diag._r2([0.0, 1.0, 2.0], [0.0, 1.0, 2.0]) == pytest.approx(1.0)
    assert diag._mse([0.0, 1.0], [1.0, 1.0]) == pytest.approx(0.5)

    # Pairwise concordance on pairs with |dy| > min_gap.
    v = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.0, 0.1, 2.0, 3.0])
    acc = diag._pairwise_rank_acc(v, y, min_gap=0.1)
    # Only pairs with dy > 0.1 count; perfect ordering gives 1.0.
    assert acc == pytest.approx(1.0)
    assert diag._pairwise_rank_acc(-v, y, min_gap=0.1) == pytest.approx(0.0)
    # Top-1-of-5 accuracy on grouped candidates.
    assert diag._top1_of_5_acc(
        [0.1, 0.9, 0.2, 0.3, 0.4,
         0.9, 0.1, 0.2, 0.3, 0.4],
        [0.0, 1.0, 0.2, 0.3, 0.4,
         0.0, 1.0, 0.2, 0.3, 0.4]) == pytest.approx(0.5)
    slope, intercept = diag._calib_slope_intercept(
        [2.0, 4.0, 6.0], [1.0, 2.0, 3.0])
    assert slope == pytest.approx(2.0)
    assert intercept == pytest.approx(0.0)


def test_render_batch_matches_orbyworld():
    rng = np.random.default_rng(0)
    max_diff = 0.0
    for i in range(25):
        w = OrbyWorld(seed=100 + i)
        for _ in range(int(rng.integers(0, 6))):
            w.step(int(rng.integers(0, 5)))
        ref = w.render()
        balls_img = diag._ball_images(w.balls[None])[0]
        out = diag._render_batch(
            np.array([w.agent]), np.array([w.pellet]), balls_img)[0]
        assert out.dtype == np.float32 and out.shape == (32, 32)
        assert np.all(np.isfinite(out))
        max_diff = max(max_diff, float(np.max(np.abs(out - ref))))
    # Float32 in-place evaluation; observed max ~1.8e-5 over random states.
    assert max_diff < 1e-4


def test_clone_world_matches_deepcopy_including_respawn():
    w = OrbyWorld(seed=7)
    w.pellet = w.agent + np.array([2.0, 0.0])  # guarantees an eat on step 1
    w2 = diag._clone_world(w)
    w3 = copy.deepcopy(w)
    for a in (4, 0, 0, 1, 2):
        f2, r2 = w2.step(a)
        f3, r3 = w3.step(a)
        assert r2 == r3
        assert np.array_equal(f2, f3)
        assert np.array_equal(w2.agent, w3.agent)
        assert np.array_equal(w2.balls, w3.balls)
        assert np.array_equal(w2.bvel, w3.bvel)
        assert np.array_equal(w2.pellet, w3.pellet)


def test_simulate_candidates_matches_step_and_respawn():
    # 1) Non-eating sequences: agent, pellet, reward match OrbyWorld exactly.
    rng = np.random.default_rng(3)
    w = OrbyWorld(seed=11)
    w.pellet = np.array([28.0, 28.0])
    if np.linalg.norm(w.agent - w.pellet) < 10:
        w.pellet = np.array([4.0, 4.0])
    seqs = np.array([[int(x) for x in rng.integers(0, 5, size=6)]
                     for _ in range(3)])
    ag, pe, rw = diag._simulate_candidates(
        w.agent, w.pellet, seqs, np.random.default_rng(0))
    assert ag.shape == (3, 6, 2) and pe.shape == (3, 6, 2)
    assert rw.shape == (3, 6)
    for k in range(3):
        w2 = copy.deepcopy(w)
        for t, a in enumerate(seqs[k]):
            _, r = w2.step(int(a))
            assert r == rw[k, t]
            assert np.array_equal(w2.agent, ag[k, t])
            assert np.array_equal(w2.pellet, pe[k, t])

    # 2) Eating sequence: reward is 1 at the eat step; respawn is drawn from
    #    the provided respawn_rng (deterministic, independent of world rng),
    #    lies in [4, 28]^2 and is farther than 6 px from the agent (unless the
    #    20-attempt fallback is used).
    w = OrbyWorld(seed=7)
    w.agent = np.array([10.0, 10.0])
    w.pellet = np.array([12.0, 10.0])  # eat by staying
    seqs = np.array([[0, 0, 0, 0]])
    ag, pe, rw = diag._simulate_candidates(
        w.agent, w.pellet, seqs, np.random.default_rng(42))
    assert rw[0, 0] == 1.0 and rw[0, 1:].sum() == 0.0
    assert np.all((pe[0, 0] >= 4.0) & (pe[0, 0] <= 28.0))
    assert np.linalg.norm(pe[0, 0] - ag[0, 0]) > 6.0
    # Reproducible given the same respawn_rng seed, different otherwise.
    ag_a, pe_a, rw_a = diag._simulate_candidates(
        w.agent, w.pellet, seqs, np.random.default_rng(42))
    ag_b, pe_b, rw_b = diag._simulate_candidates(
        w.agent, w.pellet, seqs, np.random.default_rng(43))
    assert np.array_equal(pe_a, pe)
    assert np.array_equal(ag_a, ag) and np.array_equal(rw_a, rw)
    assert not np.array_equal(pe_b, pe)


def test_greedy_oracles_differ_on_eat_vs_nearness():
    # Agent at (10,10), pellet at (15.5,10): staying keeps distance 5.5
    # (nearness 0.789); moving right eats (post-respawn nearness <= 0.755).
    w = OrbyWorld(seed=7)
    w.agent = np.array([10.0, 10.0])
    w.pellet = np.array([15.5, 10.0])
    w.balls = np.array([[25.0, 25.0], [5.0, 25.0]])
    w.bvel = np.zeros((2, 2))
    seed = 999
    a_near = diag._oracle_1step_nearness_greedy(w, seed)
    a_rew = diag._oracle_1step_reward_greedy(w, seed)
    assert a_near == 0
    assert a_rew == 4
    w2 = diag._clone_world(w)
    _, r = w2.step(a_rew)
    assert r == 1.0


def test_oracle_cem_deterministic_and_bounded():
    w = OrbyWorld(seed=9000)
    a1, info1 = diag._oracle_cem_plan(w, "true_nearness", 12345)
    a2, info2 = diag._oracle_cem_plan(w, "true_nearness", 12345)
    assert a1 == a2 and info1 == info2
    assert 0 <= a1 < 5
    assert np.isfinite(info1["best_score"])
    assert info1["best_score"] >= 0.0

    model = TinyJEPA(latent_dim=32, n_actions=5, seed=0)
    vh = LatentValue(latent_dim=32, hidden=64, seed=0)
    a3, info3 = diag._oracle_cem_plan(
        w, "learned_value", 12345, model=model, value_head=vh)
    a4, info4 = diag._oracle_cem_plan(
        w, "learned_value", 12345, model=model, value_head=vh)
    assert a3 == a4 and info3 == info4
    assert 0 <= a3 < 5
    assert np.isfinite(info3["best_score"])
    assert len(info3["best_seq"]) == diag.PLAN_HORIZON
    assert all(0 <= a < 5 for a in info3["best_seq"])


def test_oracle_learned_value_matches_strict_planner():
    model = TinyJEPA(latent_dim=32, n_actions=5, seed=0)
    vh = LatentValue(latent_dim=32, hidden=64, seed=0)
    strict = v2._evaluate_planning(model, vh, 1, 3, 9000)
    ours = diag._evaluate_oracle_planner(
        model, vh, "learned_value_cem", 1, 3, 9000)
    assert ours["per_episode_pellets"] == strict["per_episode_pellets"]
    assert np.allclose(
        ours["mean_distance_per_episode"],
        strict["mean_distance_per_episode"])
    assert np.allclose(ours["action_histogram"], strict["action_histogram"])


def test_mixed_training_latents_and_probes():
    data = collect_episodes(2, 4, seed=3)
    model = TinyJEPA(latent_dim=32, n_actions=5, seed=0)
    z_real, y_real, Z_mixed, y_mixed = diag._mixed_training_latents(
        model, data, n_imagined=12, max_rollout=3)
    assert z_real.shape == (2 * 5, 32)
    assert y_real.shape == (2 * 5,)
    assert Z_mixed.shape[1] == 32
    assert Z_mixed.shape[0] == y_mixed.shape[0]
    assert Z_mixed.shape[0] >= z_real.shape[0]
    assert Z_mixed.shape[0] <= z_real.shape[0] + 12
    assert np.all(np.isfinite(Z_mixed)) and np.all(np.isfinite(y_mixed))
    assert np.all((y_mixed >= 0.0) & (y_mixed <= 1.0))

    # Ridge probe recovers a noiseless linear target.
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(200, 6))
    w_true = rng.normal(size=6)
    y = Z @ w_true + 0.7
    w, b = diag._linear_ridge_probe(Z, y, lam=1e-6)
    assert np.allclose(diag._probe_predict(Z, w, b), y, atol=1e-4)

    m = diag._value_metrics(np.array([0.0, 0.5, 1.0]),
                            np.array([0.0, 0.5, 1.0]))
    assert m["corr"] == pytest.approx(1.0)
    assert m["spearman"] == pytest.approx(1.0)
    assert m["r2"] == pytest.approx(1.0)
    assert m["calib_slope"] == pytest.approx(1.0)


def test_frozen_v7_hashes_are_guarded_and_protocol_declared():
    v7_screening = os.path.join(
        ROOT, "experiments", "sadl_trial_v7", "screening.json")
    expected = "458e66552cef7c2292d5d2c8b17ed7d5257e5d3d023c0252d1815c358e5c2c9f"
    assert diag.HISTORICAL_HASHES[
        "experiments/sadl_trial_v7/screening.json"] == expected
    assert v2._sha256(v7_screening) == expected
    protocol = os.path.join(ROOT, diag.PROTOCOL_REL)
    assert os.path.exists(protocol)
    with open(protocol, "r", encoding="utf-8") as f:
        text = f.read()
    assert "diagnostic" in text.lower()
    assert "115" in text and "117" in text
    # Diagnostic must never re-label itself as a formal result.
    assert "NOT formal results" in (diag.__doc__ or "")
