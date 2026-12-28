"""Tests for the v2 minimal architecture correction.

Covers:
  * ResidualMLP: forward/backward equivalence with an MLP of the same seed,
    skip-gradient correctness vs finite differences, no new parameters.
  * NormalizedSIGReg: scale invariance, D(0) collapse reference, gradient vs
    finite differences.
  * TinyJEPA(pred_residual=True): prediction/imagination parity, checkpoint
    roundtrip, unchanged parameter shapes/keys, unchanged default model.
  * Trainer: residual-site SADL validation, finite stats and unchanged
    parameter count; rollout BPTT skip gradient vs finite differences.
"""

import os
import tempfile

import numpy as np
import pytest

from tiny_jepa import TinyJEPA
from tiny_jepa.model import one_hot
from tiny_jepa.nn import MLP, ResidualMLP
from tiny_jepa.planning_latent import imagine_batch as planner_imagine_batch
from tiny_jepa.sigreg import NormalizedSIGReg, SIGReg
from tiny_jepa.train import _Trainer, train_on_data


def _random_data(n_ep=10, ep_len=6, seed=0):
    rng = np.random.default_rng(seed)
    frames = rng.random((n_ep, ep_len + 1, 32, 32), dtype=np.float32)
    actions = rng.integers(0, 5, size=(n_ep, ep_len))
    shaped = np.zeros((n_ep, ep_len), dtype=np.float32)
    shaped[:, 0] = 1.0
    zeros = np.zeros((n_ep, ep_len + 1, 2), dtype=np.float32)
    return frames, actions, shaped, zeros, zeros.copy()


def _param_count(model):
    total = 0
    for name in ("enc", "pred", "reward", "dec", "pellet", "agenth"):
        for p, _ in model.nets[name].params_and_grads():
            total += int(p.size)
    return total


# ---------------------------------------------------------------------------
# ResidualMLP
# ---------------------------------------------------------------------------

def test_residual_mlp_forward_matches_mlp_plus_skip():
    rng = np.random.default_rng(0)
    rm = ResidualMLP([9, 6, 4], seed=5, skip_dim=4)
    ref = MLP([9, 6, 4], seed=5)
    x = rng.standard_normal((7, 9)).astype(np.float32)

    base = ref.forward(x)
    z = rm.forward(x)
    np.testing.assert_allclose(z, base + x[:, :4], rtol=1e-6, atol=1e-6)

    h, z2 = rm.forward_with_hidden(x)
    np.testing.assert_allclose(z2, z, rtol=1e-6, atol=1e-6)
    h3, delta, z3 = rm.forward_residual(x)
    np.testing.assert_array_equal(h, h3)
    np.testing.assert_allclose(z3, z, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(z3, delta + x[:, :4], rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError):
        rm.forward(np.zeros((2, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        ResidualMLP([9, 6, 4], seed=0, skip_dim=5)


def test_residual_mlp_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    rm = ResidualMLP([8, 5, 3], seed=2, skip_dim=3)
    x = rng.standard_normal((4, 8)).astype(np.float32)
    gz = rng.standard_normal((4, 3)).astype(np.float32)
    gh = rng.standard_normal((4, 5)).astype(np.float32)

    def loss():
        h, _, z = rm.forward_residual(x)
        return float(np.sum(z * gz) + np.sum(h * gh))

    rm.forward_residual(x)
    gx = rm.backward_from_sites(gz, gh)
    eps = 1e-3
    num = np.zeros_like(x)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            orig = x[i, j]
            x[i, j] = orig + eps
            lp = loss()
            x[i, j] = orig - eps
            lm = loss()
            x[i, j] = orig
            num[i, j] = (lp - lm) / (2 * eps)
    np.testing.assert_allclose(gx, num, rtol=2e-2, atol=2e-3)

    # Without hidden-site gradient, backward_from_sites == backward.
    g1 = rm.backward_from_sites(gz, None)
    rm.forward(x)
    g2 = rm.backward(gz)
    np.testing.assert_allclose(g1, g2, rtol=1e-6, atol=1e-6)

    # Skip contribution: d(sum(z*gz))/dx on the first skip_dims includes gz.
    rm.forward_residual(x)
    rm.layers[-1].gW[:] = 0.0
    rm.layers[-1].gb[:] = 0.0
    for l in rm.layers[:-1]:
        l.W[:] = 0.0
        l.b[:] = 0.0
    g_skip = rm.backward(gz)
    np.testing.assert_allclose(g_skip[:, :3], gz, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(g_skip[:, 3:], 0.0)


def test_residual_mlp_has_same_parameters_as_mlp():
    rm = ResidualMLP([37, 64, 32], seed=11, skip_dim=32)
    ref = MLP([37, 64, 32], seed=11)
    a = rm.parameters()
    b = ref.parameters()
    assert set(a) == set(b)
    for k in a:
        assert a[k].shape == b[k].shape
        np.testing.assert_array_equal(a[k], b[k])


# ---------------------------------------------------------------------------
# NormalizedSIGReg
# ---------------------------------------------------------------------------

def test_normalized_sigreg_scale_invariance_and_collapse_reference():
    rng = np.random.default_rng(2)
    reg = NormalizedSIGReg(6, m=32, seed=0)
    z = rng.standard_normal((9, 6)).astype(np.float32)
    base = reg.loss(z)
    for s in (0.01, 0.1, 10.0, 100.0):
        np.testing.assert_allclose(reg.loss(z * s), base, rtol=1e-3,
                                   atol=1e-3)
    # D(0) equals SIGReg.loss(0) = 1 (the SADL collapse reference).
    assert reg.loss(np.zeros((4, 6), np.float32)) == pytest.approx(
        SIGReg(6, m=32, seed=0).loss(np.zeros((4, 6), np.float32)),
        abs=1e-4)


def test_normalized_sigreg_gradient_matches_finite_differences():
    rng = np.random.default_rng(3)
    reg = NormalizedSIGReg(4, m=16, seed=0)
    z = (rng.standard_normal((7, 4)) * 0.1).astype(np.float32)
    loss, g = reg.loss_and_grad(z)
    eps = 1e-4
    num = np.zeros_like(z)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            zp = z.copy()
            zp[i, j] += eps
            zm = z.copy()
            zm[i, j] -= eps
            num[i, j] = (reg.loss(zp) - reg.loss(zm)) / (2 * eps)
    np.testing.assert_allclose(g, num, rtol=2e-2, atol=2e-3)


# ---------------------------------------------------------------------------
# TinyJEPA residual predictor
# ---------------------------------------------------------------------------

def test_residual_tinyjepa_prediction_and_imagination_parity():
    model = TinyJEPA(seed=4, pred_residual=True)
    assert model.pred_residual is True
    rng = np.random.default_rng(4)
    z = rng.normal(size=(5, model.latent_dim)).astype(np.float32)
    actions = rng.integers(0, model.n_actions, size=5)
    pa = np.concatenate([z, one_hot(actions, model.n_actions)], axis=1)

    out = model.predict_batch(z, actions)
    hidden, delta, zpred = model.predict_with_residual_batch(z, actions)
    np.testing.assert_allclose(out, zpred, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(zpred, z + delta, rtol=1e-6, atol=1e-6)
    expected_delta = model.nets["pred"].mlp.forward(pa)
    np.testing.assert_array_equal(delta, expected_delta)
    h2, z2 = model.predict_with_hidden_batch(z, actions)
    np.testing.assert_array_equal(hidden, h2)
    np.testing.assert_allclose(z2, zpred, rtol=1e-6, atol=1e-6)

    z0 = z[0]
    seqs = rng.integers(0, model.n_actions, size=(4, 3))
    traj = model.imagine_batch(z0, seqs)
    ref = planner_imagine_batch(model, z0, seqs)
    np.testing.assert_allclose(traj, ref, rtol=1e-6, atol=1e-6)
    ref_seq = model.imagine(z0, seqs[0].tolist())
    np.testing.assert_allclose(traj[0], ref_seq, rtol=1e-5, atol=1e-5)

    default = TinyJEPA(seed=4)
    assert default.pred_residual is False
    with pytest.raises(ValueError):
        default.predict_with_residual_batch(z, actions)


def test_residual_model_same_parameters_and_checkpoint_compatible():
    plain = TinyJEPA(seed=7)
    resid = TinyJEPA(seed=7, pred_residual=True)
    assert _param_count(plain) == _param_count(resid)
    for k in plain.nets["pred"].parameters():
        np.testing.assert_array_equal(plain.nets["pred"].parameters()[k],
                                      resid.nets["pred"].mlp.parameters()[k])

    with tempfile.TemporaryDirectory() as tmp:
        p_plain = os.path.join(tmp, "plain.npz")
        p_resid = os.path.join(tmp, "resid.npz")
        plain.save(p_plain)
        resid.save(p_resid)
        with np.load(p_plain, allow_pickle=True) as a, \
                np.load(p_resid, allow_pickle=True) as b:
            assert sorted(a.files) == sorted(b.files)

        rng = np.random.default_rng(5)
        z = rng.normal(size=(6, resid.latent_dim)).astype(np.float32)
        acts = rng.integers(0, resid.n_actions, size=6)
        before = resid.predict_batch(z, acts)
        loaded = TinyJEPA.load(p_resid)
        assert loaded.pred_residual is True
        np.testing.assert_array_equal(loaded.predict_batch(z, acts), before)
        loaded_plain = TinyJEPA.load(p_plain)
        assert loaded_plain.pred_residual is False


# ---------------------------------------------------------------------------
# Trainer integration
# ---------------------------------------------------------------------------

def test_trainer_residual_site_validation():
    model = TinyJEPA(seed=0)
    with pytest.raises(ValueError):
        _Trainer(model, pred_sadl_weight=0.01, pred_sadl_site="residual")
    with pytest.raises(ValueError):
        _Trainer(model, pred_sadl_weight=0.01, pred_sadl_site="bogus")
    # Default site on a non-residual model remains valid.
    tr = _Trainer(model, pred_sadl_weight=0.01)
    assert tr.pred_sadl is not None
    assert tr.pred_demand is tr.sigreg


def test_train_on_data_residual_site_smoke_and_keys():
    frames, actions, shaped, px, ax = _random_data()
    hist = []
    resid = TinyJEPA(seed=3, pred_residual=True)
    baseline = TinyJEPA(seed=3)
    assert _param_count(resid) == _param_count(baseline)
    model = train_on_data(
        frames, actions, shaped, pellet_xy=px, agent_xy=ax,
        steps=2, batch=16, seed=3, log_every=0, history=hist,
        pred_residual=True, pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual")
    assert model.pred_residual is True
    assert len(hist) == 2
    for key in ("loss", "pred", "pred_sig", "pred_sadl", "pred_bridge_active",
                "pred_z_effective_rank", "pred_q", "pred_k", "roll"):
        assert key in hist[-1]
        assert np.isfinite(hist[-1][key])
    assert list(hist[-1].keys())[-1] == "roll"


def test_rollout_branch_residual_skip_gradient_matches_finite_differences():
    model = TinyJEPA(latent_dim=8, n_actions=5, seed=1, pred_residual=True)
    trainer = _Trainer(
        model, pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", rollout_steps=2)
    rng = np.random.default_rng(6)
    z0 = rng.normal(size=(4, 8)).astype(np.float32)
    fa_seq = rng.integers(0, 5, size=(4, 2))
    fn_seq = rng.random((4, 2, 32, 32), dtype=np.float32)

    loss, gz0, sig_loss, sadl_loss = trainer._rollout_branch(
        z0, fa_seq, fn_seq)
    assert np.isfinite(loss) and np.isfinite(sig_loss)
    assert np.isfinite(sadl_loss) and np.all(np.isfinite(gz0))

    # _rollout_branch returns the MSE loss averaged over H steps but its
    # gradients correspond to the summed step objective plus the geometry
    # terms (weighted separately in step()); finite-difference the full
    # un-averaged objective H * (mse + w_sig * sig + w_sadl * sadl).
    H = fa_seq.shape[1]
    w_sig = trainer.pred_sigreg_weight
    w_sadl = trainer.pred_sadl_weight

    def objective(x):
        l, _, ls, la = trainer._rollout_branch(x, fa_seq, fn_seq)
        return H * (l + w_sig * ls + w_sadl * la)

    eps = 1e-3
    num = np.zeros_like(gz0)
    for i in range(z0.shape[0]):
        for j in range(z0.shape[1]):
            orig = z0[i, j]
            z0[i, j] = orig + eps
            lp = objective(z0)
            z0[i, j] = orig - eps
            lm = objective(z0)
            z0[i, j] = orig
            num[i, j] = (lp - lm) / (2 * eps)
    np.testing.assert_allclose(gz0, num, rtol=3e-2, atol=3e-3)
