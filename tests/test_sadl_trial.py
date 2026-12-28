"""Tests for the SADL trial interfaces and predictor-site geometry gradients.

Covers:
  * TinyJEPA.predict_batch / predict_with_hidden_batch / imagine_batch parity
  * no new trainable parameters and no new checkpoint state
  * opt-in predictor SIGReg/SADL (single-step and rollout) with unchanged
    default path (stats keys / determinism / disabled path)
"""

import os

import numpy as np
import pytest

from tiny_jepa import TinyJEPA
from tiny_jepa.model import one_hot
from tiny_jepa.planning_latent import imagine_batch as planner_imagine_batch
from tiny_jepa.train import _Trainer, train_on_data


def _checkpoint():
    return os.path.join(
        os.path.dirname(__file__), "..", "tiny_jepa", "checkpoints",
        "orby_v1.npz")


def _random_data(n_ep=12, ep_len=8, seed=0):
    rng = np.random.default_rng(seed)
    frames = rng.random((n_ep, ep_len + 1, 32, 32), dtype=np.float32)
    actions = rng.integers(0, 5, size=(n_ep, ep_len))
    shaped = np.zeros((n_ep, ep_len), dtype=np.float32)
    shaped[:, 0] = 1.0  # exercise the reward branch / binary labels
    zeros = np.zeros((n_ep, ep_len + 1, 2), dtype=np.float32)
    return frames, actions, shaped, zeros, zeros.copy()


def _param_count(model):
    total = 0
    for name in ("enc", "pred", "reward", "dec", "pellet", "agenth"):
        for p, _ in model.nets[name].params_and_grads():
            total += int(p.size)
    return total


# ---------------------------------------------------------------------------
# Predictor / imagination interfaces
# ---------------------------------------------------------------------------

def test_predict_batch_and_hidden_match_predictor_forward():
    model = TinyJEPA(seed=3)
    rng = np.random.default_rng(0)
    z = rng.normal(size=(6, model.latent_dim)).astype(np.float32)
    actions = rng.integers(0, model.n_actions, size=6)
    pa = np.concatenate(
        [z, one_hot(actions, model.n_actions)], axis=1)
    expected = model.nets["pred"].forward(pa).copy()

    out = model.predict_batch(z, actions)
    np.testing.assert_array_equal(out, expected)
    single = model.predict_batch(z[0], int(actions[0]))
    assert single.shape == (model.latent_dim,)
    np.testing.assert_allclose(single, expected[0], rtol=1e-6, atol=1e-6)

    h_pred, zpred = model.predict_with_hidden_batch(z, actions)
    assert h_pred.shape == (6, model.nets["pred"].sizes[-2])
    np.testing.assert_array_equal(zpred, expected)
    # H_pred is the post-ReLU penultimate activation of the predictor MLP.
    cur = pa
    for layer in model.nets["pred"].layers[:-1]:
        cur = np.maximum(layer.forward(cur), 0.0)
    np.testing.assert_array_equal(h_pred, cur)
    np.testing.assert_array_equal(
        zpred, model.nets["pred"].layers[-1].forward(cur))


def test_imagine_batch_matches_model_and_planner_rollout():
    model = TinyJEPA(seed=3)
    rng = np.random.default_rng(1)
    z0 = rng.normal(size=(model.latent_dim,)).astype(np.float32)
    seqs = rng.integers(0, model.n_actions, size=(5, 3))
    traj, hidden = model.imagine_batch(
        z0, seqs, return_hidden=True)
    assert traj.shape == (5, 3, model.latent_dim)
    assert hidden.shape == (5, 3, model.nets["pred"].sizes[-2])
    assert np.all(np.isfinite(traj)) and np.all(np.isfinite(hidden))
    for k in range(5):
        ref = model.imagine(z0, seqs[k].tolist())
        np.testing.assert_allclose(traj[k], ref, rtol=1e-6, atol=1e-6)
    ref_batch = planner_imagine_batch(model, z0, seqs)
    np.testing.assert_allclose(traj, ref_batch, rtol=1e-6, atol=1e-6)

    # (K,D) start states are supported too.
    z0s = rng.normal(size=(5, model.latent_dim)).astype(np.float32)
    traj2 = model.imagine_batch(z0s, seqs)
    assert traj2.shape == (5, 3, model.latent_dim)
    np.testing.assert_allclose(traj2[0], model.imagine(z0s[0], seqs[0]),
                               rtol=1e-6, atol=1e-6)


def test_predict_and_imagine_interface_validation():
    model = TinyJEPA(seed=3)
    z = np.zeros(model.latent_dim, dtype=np.float32)
    with pytest.raises(ValueError):
        model.predict_batch(np.zeros((2, model.latent_dim + 1), np.float32),
                            [0, 1])
    with pytest.raises(ValueError):
        model.predict_batch(z, [0, 1])
    with pytest.raises(ValueError):
        model.predict_with_hidden_batch(
            np.zeros((2, model.latent_dim), np.float32), [0, 99])
    with pytest.raises(ValueError):
        model.imagine_batch(z, np.zeros((3,), dtype=int))
    with pytest.raises(ValueError):
        model.imagine_batch(z, np.array([[0, 99]]))
    with pytest.raises(ValueError):
        model.imagine_batch(
            np.zeros((2, model.latent_dim), np.float32),
            np.zeros((3, 1), dtype=int))


# ---------------------------------------------------------------------------
# No new parameters / checkpoint state
# ---------------------------------------------------------------------------

def test_predictor_geometry_adds_no_parameters_or_checkpoint_keys(tmp_path):
    model = TinyJEPA.load(_checkpoint())
    baseline = np.load(_checkpoint())
    baseline_keys = set(baseline.files)
    baseline_size = int(sum(baseline[k].size for k in baseline.files
                           if k.endswith(".W") or k.endswith(".b")))

    trainer = _Trainer(
        model, sigreg_weight=0.03, sadl_weight=0.01,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01)
    opt_size = int(sum(p.size for p, _ in trainer.opt.params))
    assert opt_size == baseline_size
    assert _param_count(model) == baseline_size
    # Geometry regularizers are parameter-free.
    assert trainer.sadl is not None and trainer.pred_sadl is not None
    assert trainer.sigreg is not None
    assert not hasattr(trainer.sadl, "params")
    assert not hasattr(trainer.pred_sadl, "params")

    path = str(tmp_path / "model.npz")
    model.save(path)
    saved = np.load(path)
    assert set(saved.files) == baseline_keys


def test_predictor_geometry_rejects_negative_weights():
    model = TinyJEPA(seed=0)
    with pytest.raises(ValueError):
        _Trainer(model, pred_sigreg_weight=-0.01)
    with pytest.raises(ValueError):
        _Trainer(model, pred_sadl_weight=-0.01)


# ---------------------------------------------------------------------------
# Default path unchanged / opt-in predictor geometry gradients
# ---------------------------------------------------------------------------

def test_default_training_keys_and_off_path_unchanged():
    frames, actions, shaped, pellet_xy, agent_xy = _random_data()
    hist_a, hist_b = [], []
    train_on_data(frames, actions, shaped, pellet_xy, agent_xy,
                  steps=7, batch=16, seed=5, log_every=0, history=hist_a)
    train_on_data(frames, actions, shaped, pellet_xy, agent_xy,
                  steps=7, batch=16, seed=5, log_every=0,
                  pred_sigreg_weight=0.0, pred_sadl_weight=0.0,
                  history=hist_b)
    assert hist_a == hist_b
    expected_keys = ["step", "loss", "pred", "rew", "dec", "var",
                     "pel", "agt", "sig", "roll"]
    assert list(hist_a[0].keys()) == expected_keys
    trainer = _Trainer(TinyJEPA(seed=0))
    assert trainer.sigreg is None
    assert trainer.sadl is None and trainer.pred_sadl is None


def test_encoder_sadl_with_predictor_geometry_off_keeps_stats_layout():
    frames, actions, shaped, pellet_xy, agent_xy = _random_data()
    hist = []
    train_on_data(frames, actions, shaped, pellet_xy, agent_xy,
                  steps=6, batch=16, seed=2, log_every=0,
                  sigreg_weight=0.03, sadl_weight=0.01, sigreg_m=32,
                  history=hist)
    keys = list(hist[0].keys())
    assert "sadl" in keys and "sadl_uses_excitation" in keys
    assert "pred_sadl" not in keys and "pred_sig" not in keys
    assert not any(k.startswith("pred_") for k in keys)
    assert keys[-1] == "roll"
    assert all(np.isfinite(v) for v in hist[0].values())


def test_predictor_geometry_gradient_runs_and_changes_predictor():
    frames, actions, shaped, pellet_xy, agent_xy = _random_data()
    common = dict(steps=8, batch=16, seed=4, log_every=0,
                  sigreg_weight=0.03, sadl_weight=0.01, sigreg_m=32)
    hist_base, hist_geom = [], []
    m_base = train_on_data(frames, actions, shaped, pellet_xy, agent_xy,
                           history=hist_base, **common)
    m_geom = train_on_data(
        frames, actions, shaped, pellet_xy, agent_xy,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        history=hist_geom, **common)

    keys = list(hist_geom[0].keys())
    assert "pred_sig" in keys and "pred_sadl" in keys
    assert "pred_bridge_active" in keys
    assert "pred_h_effective_rank" in keys
    assert keys[-1] == "roll"
    assert all(np.isfinite(v) for v in hist_geom[-1].values())
    assert all(0.0 <= h["pred_bridge_active"] <= 1.0 for h in hist_geom)
    assert len(hist_base) == len(hist_geom)

    # No new parameters; the same architecture is trained, but predictor
    # weights must differ because geometry gradients hit H_pred/Z_pred.
    assert _param_count(m_geom) == _param_count(m_base)
    changed = any(
        not np.array_equal(a, b)
        for la, lb in zip(m_base.nets["pred"].layers,
                          m_geom.nets["pred"].layers)
        for a, b in ((la.W, lb.W), (la.b, lb.b)))
    assert changed


def test_predictor_geometry_on_rollout_branch_runs_finite():
    frames, actions, shaped, pellet_xy, agent_xy = _random_data(
        n_ep=16, ep_len=8, seed=7)
    common = dict(steps=6, batch=16, seed=1, log_every=0, sigreg_m=32,
                  sigreg_weight=0.03, sadl_weight=0.01, rollout_steps=2)
    hist_off, hist_on = [], []
    m_off = train_on_data(frames, actions, shaped, pellet_xy, agent_xy,
                          history=hist_off, **common)
    m_on = train_on_data(frames, actions, shaped, pellet_xy, agent_xy,
                         pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
                         history=hist_on, **common)
    assert "pred_sadl" in hist_on[0] and "pred_sadl" not in hist_off[0]
    assert all(np.isfinite(v) for h in hist_on for v in h.values())
    # Rollout geometry changes predictor updates without adding parameters.
    assert _param_count(m_on) == _param_count(m_off)
    changed = any(
        not np.array_equal(a, b)
        for la, lb in zip(m_off.nets["pred"].layers,
                          m_on.nets["pred"].layers)
        for a, b in ((la.W, lb.W), (la.b, lb.b)))
    assert changed
