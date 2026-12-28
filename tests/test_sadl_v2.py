"""Tests for the v2 minimal architecture correction.

Covers:
  * ResidualMLP: forward/backward equivalence with an MLP of the same seed,
    skip-gradient correctness vs finite differences, no new parameters.
  * NormalizedSIGReg: scale invariance, D(0) collapse reference, gradient vs
    finite differences.
  * TinyJEPA(pred_residual=True): prediction/imagination parity, checkpoint
    roundtrip, unchanged parameter shapes/keys, unchanged default model.
  * Trainer: residual-site SADL validation, finite stats and unchanged
    parameter count; rollout BPTT skip gradient vs finite differences;
    rollout loss/gradient 1/H and rollout_weight scaling consistency;
    rollout-off paths bitwise unchanged.
"""

import hashlib
import os
import tempfile

import numpy as np
import pytest

from tiny_jepa import TinyJEPA
from tiny_jepa.model import one_hot, to_patches
from tiny_jepa.nn import MLP, ResidualMLP
from tiny_jepa.planning_latent import imagine_batch as planner_imagine_batch
from tiny_jepa.sigreg import NormalizedSIGReg, SIGReg
from tiny_jepa.train import (
    _Trainer, _action_swap_infonce_loss_and_grad,
    _cross_entropy_loss_and_grad, train_on_data)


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


def _param_hash(model):
    h = hashlib.sha256()
    for name in ("enc", "pred", "reward", "dec", "pellet", "agenth"):
        params = model.nets[name].parameters()
        for key in sorted(params):
            h.update(key.encode())
            h.update(np.ascontiguousarray(params[key]).tobytes())
    return h.hexdigest()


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


def test_rollout_branch_loss_and_gradients_share_h_and_weight_scaling():
    """Returned loss is the H-step mean; gz0 and the predictor grads must be
    the gradient of exactly ``rollout_weight * loss`` (no hidden H factor)."""
    model = TinyJEPA(latent_dim=6, n_actions=5, seed=3)
    rollout_weight = 0.7
    trainer = _Trainer(model, rollout_steps=3, rollout_weight=rollout_weight)
    rng = np.random.default_rng(11)
    z0 = rng.normal(size=(5, 6)).astype(np.float32)
    fa_seq = rng.integers(0, 5, size=(5, 3))
    fn_seq = rng.random((5, 3, 32, 32), dtype=np.float32)
    pred = model.nets["pred"]
    H = fa_seq.shape[1]

    # Independent forward pass: decayed mean of per-step MSE over H steps.
    # The existing backward loop starts decay at 1.0 for the last step, so
    # step k carries 0.9 ** (H - 1 - k); this fix does not alter that order.
    zt = trainer.enc_tgt.forward(
        to_patches(fn_seq.reshape(-1, 32, 32))).reshape(5, H, 6)
    z = z0
    expected_loss = 0.0
    for k in range(H):
        pa = np.concatenate([z, one_hot(fa_seq[:, k], 5)], axis=1)
        z = pred.forward(pa)
        expected_loss += (0.9 ** (H - 1 - k)) * float(
            np.mean((z - zt[:, k]) ** 2)) / H

    def zero_grads():
        for layer in pred.layers:
            layer.gW[:] = 0.0
            layer.gb[:] = 0.0

    zero_grads()
    loss, gz0, sig_loss, sadl_loss, aux_loss = trainer._rollout_branch(
        z0, fa_seq, fn_seq)
    assert sig_loss == 0.0 and sadl_loss == 0.0 and aux_loss == 0.0
    assert loss == pytest.approx(expected_loss, rel=1e-5, abs=1e-6)

    def objective(x):
        zero_grads()
        l, _, _, _, _ = trainer._rollout_branch(x, fa_seq, fn_seq)
        return rollout_weight * l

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

    # Predictor weight grads (saved was zeroed, so layer.gW is rollout grad).
    saved_gW = [layer.gW.copy() for layer in pred.layers]
    checks = ((0, 0, 0), (len(pred.layers) - 1, 1, 2))
    for li, i, j in checks:
        W = pred.layers[li].W
        orig = W[i, j]
        W[i, j] = orig + eps
        lp = objective(z0)
        W[i, j] = orig - eps
        lm = objective(z0)
        W[i, j] = orig
        num_w = (lp - lm) / (2 * eps)
        assert abs(saved_gW[li][i, j] - num_w) <= 3e-2 * abs(num_w) + 3e-3


def test_rollout_branch_residual_skip_gradient_matches_finite_differences():
    model = TinyJEPA(latent_dim=8, n_actions=5, seed=1, pred_residual=True)
    trainer = _Trainer(
        model, pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", rollout_steps=2, rollout_weight=0.5)
    rng = np.random.default_rng(6)
    z0 = rng.normal(size=(4, 8)).astype(np.float32)
    fa_seq = rng.integers(0, 5, size=(4, 2))
    fn_seq = rng.random((4, 2, 32, 32), dtype=np.float32)
    pred = model.nets["pred"]

    def zero_grads():
        for layer in pred.layers:
            layer.gW[:] = 0.0
            layer.gb[:] = 0.0

    zero_grads()
    loss, gz0, sig_loss, sadl_loss, aux_loss = trainer._rollout_branch(
        z0, fa_seq, fn_seq)
    assert np.isfinite(loss) and np.isfinite(sig_loss)
    assert np.isfinite(sadl_loss) and np.all(np.isfinite(gz0))
    assert aux_loss == 0.0
    saved_gW = [layer.gW.copy() for layer in pred.layers]

    # Returned losses are H-averaged; the scalar loss added by step() for the
    # rollout branch is rollout_weight * loss + w_sig * sig + w_sadl * sadl
    # (geometry terms are not multiplied by rollout_weight).
    w_sig = trainer.pred_sigreg_weight
    w_sadl = trainer.pred_sadl_weight
    w_roll = trainer.rollout_weight

    def objective(x):
        zero_grads()
        l, _, ls, la, _ = trainer._rollout_branch(x, fa_seq, fn_seq)
        return w_roll * l + w_sig * ls + w_sadl * la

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

    # Predictor weight gradient through the residual skip + site grads.
    for li, i, j in ((0, 0, 0), (len(pred.layers) - 1, 1, 2)):
        W = pred.layers[li].W
        orig = W[i, j]
        W[i, j] = orig + eps
        lp = objective(z0)
        W[i, j] = orig - eps
        lm = objective(z0)
        W[i, j] = orig
        num_w = (lp - lm) / (2 * eps)
        assert abs(saved_gW[li][i, j] - num_w) <= 3e-2 * abs(num_w) + 3e-3


def test_rollout_off_paths_bitwise_unchanged():
    """Golden parameter hashes captured at HEAD 7d561b1 (before the rollout
    scaling fix): rollout_steps=0 default and residual+residual-site SADL
    paths must stay bitwise identical."""
    rng = np.random.default_rng(123)
    frames = rng.random((10, 7, 32, 32), dtype=np.float32)
    actions = rng.integers(0, 5, size=(10, 6))
    shaped = np.zeros((10, 6), dtype=np.float32)
    shaped[:, 0] = 1.0
    zeros = np.zeros((10, 7, 2), dtype=np.float32)
    common = dict(pellet_xy=zeros, agent_xy=zeros, steps=6, batch=16,
                  seed=0, log_every=0)
    default = train_on_data(frames, actions, shaped, **common)
    assert _param_hash(default) == (
        "13851156cd7a86ec15d0ed1407b22e5eb50dfd515422fbd605d2b00f08b1f283")
    resid = train_on_data(
        frames, actions, shaped, pred_residual=True,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", **common)
    assert _param_hash(resid) == (
        "099f05120ad694b656cd2e5cd46415169652d99e2865f420657600da6e379e2f")
    # Rollout paths with action_aux off are also bitwise unchanged relative
    # to the pre-action_aux HEAD (golden hashes captured before this change).
    rollout = train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        action_aux=False, **common)
    assert _param_hash(rollout) == (
        "3f7baa0fcee5ba4795660b1c1552c28ce19def3ff0b404fe5e1de6f452f36f81")
    rollout_sadl = train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", action_aux=False, **common)
    assert _param_hash(rollout_sadl) == (
        "31f8057392ab240c627e3ad35a7df012f518175bfc2b73bc4811ba8be96aff66")


# ---------------------------------------------------------------------------
# action_aux (opt-in action-conditioned auxiliary head on H_pred)
# ---------------------------------------------------------------------------

def test_cross_entropy_loss_and_grad_matches_finite_differences():
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((5, 5))
    targets = rng.integers(0, 5, size=5)
    loss, grad, probs = _cross_entropy_loss_and_grad(logits, targets)
    assert probs.shape == logits.shape
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)
    assert loss == pytest.approx(
        float(-np.mean(np.log(probs[np.arange(5), targets]))), rel=1e-12)
    eps = 1e-6
    num = np.zeros_like(logits)
    for i in range(logits.shape[0]):
        for j in range(logits.shape[1]):
            lp = logits.copy()
            lp[i, j] += eps
            lm = logits.copy()
            lm[i, j] -= eps
            num[i, j] = (
                _cross_entropy_loss_and_grad(lp, targets)[0]
                - _cross_entropy_loss_and_grad(lm, targets)[0]) / (2 * eps)
    np.testing.assert_allclose(grad, num, rtol=1e-6, atol=1e-7)


def test_action_aux_head_gradient_and_validation():
    model = TinyJEPA(latent_dim=6, n_actions=5, seed=3)
    trainer = _Trainer(model, action_aux=True, action_aux_weight=0.3)
    head = trainer.action_head
    assert head is not None
    rng = np.random.default_rng(5)
    h_pred = rng.normal(size=(4, model.arch["pred"][-2])).astype(np.float32)
    targets = rng.integers(0, 5, size=4)
    scale = 0.5
    loss, grad_h, acc = trainer._action_aux_loss(h_pred, targets, scale=scale)
    assert np.isfinite(loss) and 0.0 <= acc <= 1.0
    gW = head.gW.copy()
    gb = head.gb.copy()
    w = trainer.action_aux_weight * scale

    def ce_loss():
        logits = head.forward(h_pred)
        return _cross_entropy_loss_and_grad(logits, targets)[0]

    eps = 1e-3
    for i, j in ((0, 0), (3, 2), (head.W.shape[0] - 1, 4)):
        orig = head.W[i, j]
        head.W[i, j] = orig + eps
        lp = ce_loss()
        head.W[i, j] = orig - eps
        lm = ce_loss()
        head.W[i, j] = orig
        num = w * (lp - lm) / (2 * eps)
        assert abs(gW[i, j] - num) <= 3e-2 * abs(num) + 3e-3
    for j in (0, 4):
        orig = head.b[j]
        head.b[j] = orig + eps
        lp = ce_loss()
        head.b[j] = orig - eps
        lm = ce_loss()
        head.b[j] = orig
        num = w * (lp - lm) / (2 * eps)
        assert abs(gb[j] - num) <= 3e-2 * abs(num) + 3e-3
    # Hidden-site gradient (already weighted/scaled) vs finite differences.
    num_h = np.zeros_like(h_pred, dtype=np.float64)
    for i in range(h_pred.shape[0]):
        for j in range(h_pred.shape[1]):
            orig = h_pred[i, j]
            h_pred[i, j] = orig + eps
            lp = ce_loss()
            h_pred[i, j] = orig - eps
            lm = ce_loss()
            h_pred[i, j] = orig
            num_h[i, j] = w * (lp - lm) / (2 * eps)
    np.testing.assert_allclose(grad_h, num_h, rtol=3e-2, atol=3e-3)

    off = _Trainer(model)
    assert off.action_head is None
    assert off.action_aux_weight == pytest.approx(0.1)
    assert off.action_aux is False
    with pytest.raises(ValueError):
        _Trainer(model, action_aux=True, action_aux_weight=0.0)
    with pytest.raises(ValueError):
        _Trainer(model, action_aux_weight=-0.1)


def test_rollout_branch_action_aux_gradients_match_finite_differences():
    model = TinyJEPA(latent_dim=6, n_actions=5, seed=3, pred_residual=True)
    trainer = _Trainer(
        model, action_aux=True, action_aux_weight=0.2,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", rollout_steps=2, rollout_weight=0.5)
    rng = np.random.default_rng(7)
    z0 = rng.normal(size=(4, 6)).astype(np.float32)
    fa_seq = rng.integers(0, 5, size=(4, 2))
    fn_seq = rng.random((4, 2, 32, 32), dtype=np.float32)
    pred = model.nets["pred"]
    head = trainer.action_head
    w_roll = trainer.rollout_weight
    w_sig = trainer.pred_sigreg_weight
    w_sadl = trainer.pred_sadl_weight
    w_aux = trainer.action_aux_weight

    def zero_grads():
        for layer in pred.layers:
            layer.gW[:] = 0.0
            layer.gb[:] = 0.0
        head.gW[:] = 0.0
        head.gb[:] = 0.0

    zero_grads()
    loss, gz0, sig_loss, sadl_loss, aux_loss = trainer._rollout_branch(
        z0, fa_seq, fn_seq)
    assert all(np.isfinite(v) for v in (loss, sig_loss, sadl_loss, aux_loss))
    assert np.all(np.isfinite(gz0))
    assert aux_loss > 0.0
    saved_gW = [layer.gW.copy() for layer in pred.layers]
    saved_head_W = head.gW.copy()
    saved_head_b = head.gb.copy()

    def objective(x):
        zero_grads()
        l, _, ls, la, lax = trainer._rollout_branch(x, fa_seq, fn_seq)
        return w_roll * l + w_sig * ls + w_sadl * la + w_aux * lax

    eps = 1e-3
    num = np.zeros_like(gz0, dtype=np.float64)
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

    for li, i, j in ((0, 0, 0), (len(pred.layers) - 1, 1, 2)):
        W = pred.layers[li].W
        orig = W[i, j]
        W[i, j] = orig + eps
        lp = objective(z0)
        W[i, j] = orig - eps
        lm = objective(z0)
        W[i, j] = orig
        num_w = (lp - lm) / (2 * eps)
        assert abs(saved_gW[li][i, j] - num_w) <= 3e-2 * abs(num_w) + 3e-3

    for i, j in ((0, 0), (head.W.shape[0] - 1, 4)):
        orig = head.W[i, j]
        head.W[i, j] = orig + eps
        lp = objective(z0)
        head.W[i, j] = orig - eps
        lm = objective(z0)
        head.W[i, j] = orig
        num_w = (lp - lm) / (2 * eps)
        assert abs(saved_head_W[i, j] - num_w) <= 3e-2 * abs(num_w) + 3e-3
    for j in (0, 4):
        orig = head.b[j]
        head.b[j] = orig + eps
        lp = objective(z0)
        head.b[j] = orig - eps
        lm = objective(z0)
        head.b[j] = orig
        num_b = (lp - lm) / (2 * eps)
        assert abs(saved_head_b[j] - num_b) <= 3e-2 * abs(num_b) + 3e-3

    # _rollout_branch adds to head grads already written by the single-step
    # branch instead of overwriting them (step() runs single-step first).
    sentinel_w = rng.normal(size=head.W.shape).astype(np.float32)
    sentinel_b = rng.normal(size=head.b.shape).astype(np.float32)
    for layer in pred.layers:
        layer.gW[:] = 0.0
        layer.gb[:] = 0.0
    head.gW[:] = sentinel_w
    head.gb[:] = sentinel_b
    l1, _, _, _, _ = trainer._rollout_branch(z0, fa_seq, fn_seq)
    np.testing.assert_allclose(head.gW, sentinel_w + saved_head_W,
                               rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(head.gb, sentinel_b + saved_head_b,
                               rtol=1e-5, atol=1e-6)
    assert l1 == pytest.approx(loss, rel=1e-6, abs=1e-7)


def test_action_aux_train_on_data_smoke_and_model_unchanged():
    frames, actions, shaped, px, ax = _random_data()
    hist = []
    kw = dict(steps=4, batch=16, seed=0, log_every=0, pred_residual=True,
              rollout_steps=2, pellet_xy=px, agent_xy=ax)
    m_base = train_on_data(frames, actions, shaped, **kw)
    m_aux = train_on_data(frames, actions, shaped, action_aux=True,
                          action_aux_weight=0.1, history=hist, **kw)
    assert len(hist) == 4
    for key in ("action_aux", "action_aux_acc", "roll", "loss"):
        assert key in hist[-1] and np.isfinite(hist[-1][key])
    assert 0.0 <= hist[-1]["action_aux_acc"] <= 1.0
    assert list(hist[-1].keys())[-1] == "action_aux_acc"
    # The head lives on the trainer: model parameter count / shapes unchanged.
    assert _param_count(m_aux) == _param_count(m_base)
    assert set(m_aux.nets) == set(m_base.nets)
    for name in m_aux.nets:
        assert (sorted(m_aux.nets[name].parameters())
                == sorted(m_base.nets[name].parameters()))
    # Checkpoint file keys are identical (head is not saved in the model).
    with tempfile.TemporaryDirectory() as tmp:
        p0 = os.path.join(tmp, "base.npz")
        # Note: "aux.npz" is a reserved DOS device name on Windows.
        p1 = os.path.join(tmp, "with_action.npz")
        m_base.save(p0)
        m_aux.save(p1)
        with np.load(p0, allow_pickle=True) as a, \
                np.load(p1, allow_pickle=True) as b:
            assert sorted(a.files) == sorted(b.files)
    # action_aux actually changes the trained predictor/model weights.
    changed = any(
        not np.array_equal(a, b)
        for la, lb in zip(m_base.nets["pred"].layers,
                          m_aux.nets["pred"].layers)
        for a, b in ((la.W, lb.W), (la.b, lb.b)))
    assert changed

    # Non-residual predictor without rollout also supports action_aux.
    hist2 = []
    m2 = train_on_data(frames, actions, shaped, steps=3, batch=16, seed=0,
                       log_every=0, pellet_xy=px, agent_xy=ax,
                       action_aux=True, action_aux_weight=0.1, history=hist2)
    assert all(np.isfinite(v) for h in hist2 for v in h.values())
    assert "action_aux" in hist2[-1] and "pred_sadl" not in hist2[-1]


# ---------------------------------------------------------------------------
# action_aux site "encoder_transition" (inverse dynamics on [z_t, z_{t+1}])
# ---------------------------------------------------------------------------

def test_action_aux_site_validation_and_head_shapes():
    model = TinyJEPA(latent_dim=6, n_actions=5, seed=3)
    off = _Trainer(model)
    assert off.action_aux_site == "h_pred"
    assert off.action_head is None
    assert not off.action_aux_h_pred and not off.action_aux_encoder
    off_e = _Trainer(model, action_aux=False,
                     action_aux_site="encoder_transition")
    assert off_e.action_head is None
    assert not off_e.action_aux_h_pred and not off_e.action_aux_encoder
    tr = _Trainer(model, action_aux=True, action_aux_weight=0.2,
                  action_aux_site="encoder_transition")
    assert tr.action_aux_encoder and not tr.action_aux_h_pred
    assert tr.action_head.W.shape == (2 * model.latent_dim, model.n_actions)
    assert tr.action_head.b.shape == (model.n_actions,)
    # The default site keeps the H_pred-shaped head.
    tr_h = _Trainer(model, action_aux=True, action_aux_weight=0.2)
    assert tr_h.action_aux_h_pred and not tr_h.action_aux_encoder
    assert tr_h.action_head.W.shape == (model.arch["pred"][-2],
                                        model.n_actions)
    with pytest.raises(ValueError):
        _Trainer(model, action_aux_site="encoder_transition_v2")
    with pytest.raises(ValueError):
        _Trainer(model, action_aux=True, action_aux_site="bogus")
    with pytest.raises(ValueError):
        tr._action_aux_transition_loss(
            np.zeros((2, 6), np.float32), np.zeros((3, 6), np.float32),
            np.zeros(2, dtype=int))


def test_action_aux_transition_loss_gradient_matches_finite_differences():
    model = TinyJEPA(latent_dim=6, n_actions=5, seed=3)
    trainer = _Trainer(model, action_aux=True, action_aux_weight=0.3,
                       action_aux_site="encoder_transition")
    head = trainer.action_head
    rng = np.random.default_rng(5)
    z_t = rng.normal(size=(4, 6)).astype(np.float32)
    z_n = rng.normal(size=(4, 6)).astype(np.float32)
    targets = rng.integers(0, 5, size=4)
    scale = 0.5
    loss, g_zt, g_zn, acc = trainer._action_aux_transition_loss(
        z_t, z_n, targets, scale=scale)
    assert np.isfinite(loss) and 0.0 <= acc <= 1.0
    saved_W, saved_b = head.gW.copy(), head.gb.copy()
    # Equivalent to a single head call on the concatenated features.
    feats = np.concatenate([z_t, z_n], axis=1)
    ref_loss, ref_g, _ = trainer._action_aux_loss(feats, targets, scale=scale)
    assert loss == pytest.approx(ref_loss, rel=1e-6, abs=1e-7)
    np.testing.assert_allclose(np.concatenate([g_zt, g_zn], axis=1), ref_g,
                               rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(head.gW, saved_W, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(head.gb, saved_b, rtol=1e-6, atol=1e-7)
    assert np.all(np.isfinite(g_zt)) and np.all(np.isfinite(g_zn))
    w = trainer.action_aux_weight * scale

    def ce_loss():
        cur = np.concatenate([z_t, z_n], axis=1)
        return _cross_entropy_loss_and_grad(head.forward(cur), targets)[0]

    eps = 1e-3
    for arr, grad in ((z_t, g_zt), (z_n, g_zn)):
        num = np.zeros_like(arr, dtype=np.float64)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                orig = arr[i, j]
                arr[i, j] = orig + eps
                lp = ce_loss()
                arr[i, j] = orig - eps
                lm = ce_loss()
                arr[i, j] = orig
                num[i, j] = w * (lp - lm) / (2 * eps)
        np.testing.assert_allclose(grad, num, rtol=3e-2, atol=3e-3)
    for i, j in ((0, 0), (head.W.shape[0] - 1, 4)):
        orig = head.W[i, j]
        head.W[i, j] = orig + eps
        lp = ce_loss()
        head.W[i, j] = orig - eps
        lm = ce_loss()
        head.W[i, j] = orig
        num_w = w * (lp - lm) / (2 * eps)
        assert abs(saved_W[i, j] - num_w) <= 3e-2 * abs(num_w) + 3e-3


def _small_encoder_model(seed=5, enc_seed=11, latent_dim=4):
    model = TinyJEPA(latent_dim=latent_dim, n_actions=5, seed=seed,
                     pred_residual=True)
    model.arch["enc"] = [1024, 8, latent_dim]
    model.nets["enc"] = MLP([1024, 8, latent_dim], seed=enc_seed)
    return model


def test_action_aux_encoder_transition_gradients_flow_to_both_z_sides():
    model = _small_encoder_model()
    trainer = _Trainer(model, action_aux=True, action_aux_weight=0.2,
                       action_aux_site="encoder_transition")
    enc = model.nets["enc"]
    head = trainer.action_head
    rng = np.random.default_rng(21)
    B = 4
    ft = rng.random((B, 32, 32), dtype=np.float32)
    fn = rng.random((B, 32, 32), dtype=np.float32)
    fa = rng.integers(0, 5, size=B)
    w = trainer.action_aux_weight

    z_t0 = enc.forward(to_patches(ft)).copy()
    z_n0 = enc.forward(to_patches(fn)).copy()
    loss, g_zt, g_zn, _ = trainer._action_aux_transition_loss(
        z_t0, z_n0, fa, scale=1.0)
    assert np.linalg.norm(g_zt) > 0.0 and np.linalg.norm(g_zn) > 0.0

    # Gradients of each half through the online encoder separately.
    enc.forward(to_patches(ft))
    enc.backward(g_zt)
    side_t = [(l.gW.copy(), l.gb.copy()) for l in enc.layers]
    enc.forward(to_patches(fn))
    enc.backward(g_zn)
    side_n = [(l.gW.copy(), l.gb.copy()) for l in enc.layers]
    for (gw_t, _), (gw_n, _) in zip(side_t, side_n):
        assert np.abs(gw_t).max() > 0.0 and np.abs(gw_n).max() > 0.0
    total = [(w_t + w_n, b_t + b_n)
             for (w_t, b_t), (w_n, b_n) in zip(side_t, side_n)]

    # Finite differences of the transition CE under each side frozen:
    # L_t(w) = CE([enc_w(ft), z_n0]) and L_n(w) = CE([z_t0, enc_w(fn)]).
    def side_loss(which):
        if which == "t":
            zt = enc.forward(to_patches(ft))
            feats = np.concatenate([zt, z_n0], axis=1)
        else:
            zn = enc.forward(to_patches(fn))
            feats = np.concatenate([z_t0, zn], axis=1)
        logits = head.forward(feats)
        return _cross_entropy_loss_and_grad(logits, fa)[0]

    eps = 1e-3
    for li, i, j in ((0, 0, 0), (0, 3, 5), (1, 0, 0), (1, 2, 3)):
        W = enc.layers[li].W
        orig = W[i, j]
        for which, side in (("t", side_t), ("n", side_n)):
            W[i, j] = orig + eps
            lp = side_loss(which)
            W[i, j] = orig - eps
            lm = side_loss(which)
            W[i, j] = orig
            num = w * (lp - lm) / (2 * eps)
            ana = side[li][0][i, j]
            assert abs(ana - num) <= 3e-2 * abs(num) + 3e-3
        W[i, j] = orig + eps
        lp = (side_loss("t") + side_loss("n"))
        W[i, j] = orig - eps
        lm = (side_loss("t") + side_loss("n"))
        W[i, j] = orig
        num = w * (lp - lm) / (2 * eps)
        ana = total[li][0][i, j]
        assert abs(ana - num) <= 3e-2 * abs(num) + 3e-3
    assert loss > 0.0


def test_action_aux_encoder_transition_full_step_encoder_grads_match_fd(
        monkeypatch):
    model = _small_encoder_model()
    trainer = _Trainer(
        model, action_aux=True, action_aux_weight=0.2,
        action_aux_site="encoder_transition",
        sigreg_weight=0.03, sadl_weight=0.01,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", rollout_steps=2, rollout_weight=0.5)
    enc = model.nets["enc"]
    rng = np.random.default_rng(21)
    B = 4
    ft = rng.random((B, 32, 32), dtype=np.float32)
    fn = rng.random((B, 32, 32), dtype=np.float32)
    fa = rng.integers(0, 5, size=B)
    seq = (rng.integers(0, 5, size=(B, 2)),
           rng.random((B, 2, 32, 32), dtype=np.float32))
    shaped = rng.random(B).astype(np.float32)
    rft = rng.random((B, 32, 32), dtype=np.float32)
    rfa = rng.integers(0, 5, size=B)
    rshaped = rng.random(B).astype(np.float32)
    pxy = np.zeros((B, 2), np.float32)
    axy = np.zeros((B, 2), np.float32)

    # Freeze the EMA target and make the optimizer a no-op so repeated
    # step() calls evaluate the same objective at perturbed weights.
    trainer.ema = 1.0

    class _NoopOpt:
        def __init__(self, params):
            self.params = params

        def step(self):
            pass

    trainer.opt = _NoopOpt(trainer.opt.params)
    monkeypatch.setattr("tiny_jepa.train._clip_global_norm",
                        lambda grads, max_norm: None)

    def zero_grads():
        for l in enc.layers:
            l.gW[:] = 0.0
            l.gb[:] = 0.0

    def step_loss():
        zero_grads()
        return trainer.step(ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy,
                            seq=seq)

    stats = step_loss()
    assert np.isfinite(stats["loss"]) and stats["action_aux"] > 0.0
    assert 0.0 <= stats["action_aux_acc"] <= 1.0
    ana_W = [l.gW.copy() for l in enc.layers]
    ana_b = [l.gb.copy() for l in enc.layers]

    eps = 1e-3
    for li, i, j in ((0, 0, 0), (0, 2, 5), (1, 0, 0), (1, 2, 3)):
        W = enc.layers[li].W
        orig = W[i, j]
        W[i, j] = orig + eps
        lp = step_loss()["loss"]
        W[i, j] = orig - eps
        lm = step_loss()["loss"]
        W[i, j] = orig
        num = (lp - lm) / (2 * eps)
        assert abs(ana_W[li][i, j] - num) <= 3e-2 * abs(num) + 3e-3
    for li, j in ((0, 0), (0, 5), (1, 0), (1, 3)):
        b = enc.layers[li].b
        orig = b[j]
        b[j] = orig + eps
        lp = step_loss()["loss"]
        b[j] = orig - eps
        lm = step_loss()["loss"]
        b[j] = orig
        num = (lp - lm) / (2 * eps)
        assert abs(ana_b[li][j] - num) <= 3e-2 * abs(num) + 3e-3


def test_action_aux_encoder_transition_not_applied_in_rollout_branch():
    model = TinyJEPA(latent_dim=6, n_actions=5, seed=3, pred_residual=True)
    trainer = _Trainer(model, action_aux=True, action_aux_weight=0.2,
                       action_aux_site="encoder_transition", rollout_steps=2,
                       rollout_weight=0.5)
    rng = np.random.default_rng(7)
    z0 = rng.normal(size=(4, 6)).astype(np.float32)
    fa_seq = rng.integers(0, 5, size=(4, 2))
    fn_seq = rng.random((4, 2, 32, 32), dtype=np.float32)
    head = trainer.action_head
    head.gW[:] = 0.0
    head.gb[:] = 0.0
    loss, gz0, _, _, aux_loss = trainer._rollout_branch(z0, fa_seq, fn_seq)
    assert np.isfinite(loss) and np.all(np.isfinite(gz0))
    # encoder_transition is a single-step online objective: the H_pred
    # rollout steps neither read the head nor write its gradients.
    assert aux_loss == 0.0
    assert not np.any(head.gW) and not np.any(head.gb)


def test_action_aux_site_h_pred_bitwise_unchanged_and_encoder_site_off():
    rng = np.random.default_rng(123)
    frames = rng.random((10, 7, 32, 32), dtype=np.float32)
    actions = rng.integers(0, 5, size=(10, 6))
    shaped = np.zeros((10, 6), dtype=np.float32)
    shaped[:, 0] = 1.0
    zeros = np.zeros((10, 7, 2), dtype=np.float32)
    common = dict(pellet_xy=zeros, agent_xy=zeros, steps=6, batch=16,
                  seed=0, log_every=0)
    # Golden hashes captured at HEAD 22ff937, before action_aux_site was
    # added: the default and explicit "h_pred" paths are bitwise identical.
    h_roll = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        action_aux=True, action_aux_weight=0.1, **common))
    assert h_roll == (
        "cac5c4ca6c76fc1b24f02499d8c7b7ebd1529f2bb66a4aa737963e455ac4aa87")
    h_roll_explicit = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        action_aux=True, action_aux_weight=0.1,
        action_aux_site="h_pred", **common))
    assert h_roll_explicit == h_roll
    h_roll_sadl = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", action_aux=True, action_aux_weight=0.1,
        **common))
    assert h_roll_sadl == (
        "bdda42fd319865be1b32f1d5528cfabcef76c5c9c618f765c5c14748c02ff66f")
    h_single = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, action_aux=True,
        action_aux_weight=0.1, **common))
    assert h_single == (
        "49bbae61d7f3d3e0534c7e11ebffb181b781cc8829456bf112680d540fc368ad")
    # Selecting the encoder site with action_aux=False still creates no head
    # and stays bitwise identical to the rollout-off golden path.
    h_off = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        action_aux=False, action_aux_site="encoder_transition", **common))
    assert h_off == (
        "3f7baa0fcee5ba4795660b1c1552c28ce19def3ff0b404fe5e1de6f452f36f81")


def test_action_aux_encoder_transition_train_on_data_smoke():
    frames, actions, shaped, px, ax = _random_data()
    hist = []
    kw = dict(steps=4, batch=16, seed=0, log_every=0, pred_residual=True,
              rollout_steps=2, pellet_xy=px, agent_xy=ax)
    m_base = train_on_data(frames, actions, shaped, **kw)
    m_aux = train_on_data(
        frames, actions, shaped, action_aux=True, action_aux_weight=0.1,
        action_aux_site="encoder_transition", history=hist, **kw)
    assert len(hist) == 4
    for key in ("action_aux", "action_aux_acc", "roll", "loss"):
        assert key in hist[-1] and np.isfinite(hist[-1][key])
    assert 0.0 <= hist[-1]["action_aux_acc"] <= 1.0
    assert list(hist[-1].keys())[-1] == "action_aux_acc"
    # Trainer-owned head: model parameter count / shapes / checkpoint keys
    # are unchanged.
    assert _param_count(m_aux) == _param_count(m_base)
    assert set(m_aux.nets) == set(m_base.nets)
    for name in m_aux.nets:
        assert (sorted(m_aux.nets[name].parameters())
                == sorted(m_base.nets[name].parameters()))
    with tempfile.TemporaryDirectory() as tmp:
        p0 = os.path.join(tmp, "base.npz")
        p1 = os.path.join(tmp, "with_action.npz")
        m_base.save(p0)
        m_aux.save(p1)
        with np.load(p0, allow_pickle=True) as a, \
                np.load(p1, allow_pickle=True) as b:
            assert sorted(a.files) == sorted(b.files)
    # The encoder_transition site reaches the online encoder weights.
    enc_changed = any(
        not np.array_equal(a, b)
        for la, lb in zip(m_base.nets["enc"].layers,
                          m_aux.nets["enc"].layers)
        for a, b in ((la.W, lb.W), (la.b, lb.b)))
    assert enc_changed

    # Non-residual predictor without rollout also supports the site.
    hist2 = []
    m2 = train_on_data(
        frames, actions, shaped, steps=3, batch=16, seed=0, log_every=0,
        pellet_xy=px, agent_xy=ax, action_aux=True, action_aux_weight=0.1,
        action_aux_site="encoder_transition", history=hist2)
    assert all(np.isfinite(v) for h in hist2 for v in h.values())
    assert "action_aux" in hist2[-1] and "pred_sadl" not in hist2[-1]


# ---------------------------------------------------------------------------
# action_aux site "encoder_transition" with z_t-side stop-grad (v6 opt-in)
# ---------------------------------------------------------------------------

def test_action_aux_stop_grad_z_t_validation_and_transition_loss():
    model = TinyJEPA(latent_dim=6, n_actions=5, seed=3)
    with pytest.raises(ValueError):
        _Trainer(model, action_aux=True, action_aux_site="h_pred",
                 action_aux_stop_grad_z_t=True)
    # Default is off for both existing sites.
    assert _Trainer(model).action_aux_stop_grad_z_t is False
    assert _Trainer(
        model, action_aux=True,
        action_aux_site="encoder_transition").action_aux_stop_grad_z_t is False
    # Inert when action_aux is off (no head created).
    off = _Trainer(model, action_aux=False,
                   action_aux_site="encoder_transition",
                   action_aux_stop_grad_z_t=True)
    assert off.action_head is None
    assert not off.action_aux_encoder

    tr_full = _Trainer(model, action_aux=True, action_aux_weight=0.3,
                       action_aux_site="encoder_transition")
    tr_stop = _Trainer(model, action_aux=True, action_aux_weight=0.3,
                       action_aux_site="encoder_transition",
                       action_aux_stop_grad_z_t=True)
    assert tr_full.action_head.W.shape == (2 * model.latent_dim, 5)
    assert tr_stop.action_aux_encoder and tr_stop.action_aux_stop_grad_z_t
    # Same fixed init seed 0 -> identical head weights.
    np.testing.assert_array_equal(tr_full.action_head.W, tr_stop.action_head.W)
    rng = np.random.default_rng(5)
    z_t = rng.normal(size=(4, 6)).astype(np.float32)
    z_n = rng.normal(size=(4, 6)).astype(np.float32)
    targets = rng.integers(0, 5, size=4)
    loss_f, g_zt, g_zn, acc_f = tr_full._action_aux_transition_loss(
        z_t, z_n, targets, scale=0.5)
    loss_s, g_zt_s, g_zn_s, acc_s = tr_stop._action_aux_transition_loss(
        z_t, z_n, targets, scale=0.5,
        stop_grad_z_t=tr_stop.action_aux_stop_grad_z_t)
    # z_t side detached: no gradient returned for it; z_{t+1} side and head
    # parameter gradients are exactly the same as without stop-grad.
    assert g_zt_s is None
    assert np.linalg.norm(g_zt) > 0.0 and np.linalg.norm(g_zn) > 0.0
    assert loss_s == pytest.approx(loss_f, rel=1e-6, abs=1e-7)
    assert acc_s == acc_f
    np.testing.assert_array_equal(g_zn_s, g_zn)
    np.testing.assert_array_equal(tr_stop.action_head.gW, tr_full.action_head.gW)
    np.testing.assert_array_equal(tr_stop.action_head.gb, tr_full.action_head.gb)


def test_action_aux_encoder_transition_stop_grad_z_t_full_step_grads(
        monkeypatch):
    model = _small_encoder_model()
    kw = dict(
        action_aux=True, action_aux_weight=0.2,
        action_aux_site="encoder_transition",
        sigreg_weight=0.03, sadl_weight=0.01,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", rollout_steps=2, rollout_weight=0.5)
    trainer = _Trainer(model, action_aux_stop_grad_z_t=True, **kw)
    trainer_full = _Trainer(_small_encoder_model(),
                            action_aux_stop_grad_z_t=False, **kw)
    enc = model.nets["enc"]
    enc_full = trainer_full.model.nets["enc"]
    for l, lf in zip(enc.layers, enc_full.layers):
        np.testing.assert_array_equal(l.W, lf.W)
        np.testing.assert_array_equal(l.b, lf.b)
    rng = np.random.default_rng(21)
    B = 4
    ft = rng.random((B, 32, 32), dtype=np.float32)
    fn = rng.random((B, 32, 32), dtype=np.float32)
    fa = rng.integers(0, 5, size=B)
    seq = (rng.integers(0, 5, size=(B, 2)),
           rng.random((B, 2, 32, 32), dtype=np.float32))
    shaped = rng.random(B).astype(np.float32)
    rft = rng.random((B, 32, 32), dtype=np.float32)
    rfa = rng.integers(0, 5, size=B)
    rshaped = rng.random(B).astype(np.float32)
    pxy = np.zeros((B, 2), np.float32)
    axy = np.zeros((B, 2), np.float32)

    class _NoopOpt:
        def __init__(self, params):
            self.params = params

        def step(self):
            pass

    for tr in (trainer, trainer_full):
        tr.ema = 1.0
        tr.opt = _NoopOpt(tr.opt.params)
    monkeypatch.setattr("tiny_jepa.train._clip_global_norm",
                        lambda grads, max_norm: None)

    def zero_grads(net):
        for l in net.layers:
            l.gW[:] = 0.0
            l.gb[:] = 0.0

    def step_loss(tr, net):
        zero_grads(net)
        return tr.step(ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy,
                       seq=seq)

    stats = step_loss(trainer, enc)
    assert np.isfinite(stats["loss"]) and stats["action_aux"] > 0.0
    ana_W = [l.gW.copy() for l in enc.layers]
    ana_b = [l.gb.copy() for l in enc.layers]
    stats_full = step_loss(trainer_full, enc_full)
    full_W = [l.gW.copy() for l in enc_full.layers]
    full_b = [l.gb.copy() for l in enc_full.layers]
    assert stats_full["loss"] == pytest.approx(stats["loss"], rel=1e-6,
                                                abs=1e-6)

    # Difference between the stop-grad and full gradient is exactly the
    # z_t-side auxiliary gradient through the online encoder on ft (which is
    # non-zero in the full path), so the stop-grad path adds nothing there.
    h, z_t0 = enc.forward_with_hidden(to_patches(ft))
    z_n0 = enc.forward(to_patches(fn)).copy()
    _, g_zt, g_zn, _ = trainer._action_aux_transition_loss(
        z_t0, z_n0, fa, scale=1.0, stop_grad_z_t=False)
    assert np.linalg.norm(g_zt) > 0.0 and np.linalg.norm(g_zn) > 0.0
    enc.forward(to_patches(ft))
    enc.backward(g_zt)
    side_t = [(l.gW.copy(), l.gb.copy()) for l in enc.layers]
    assert any(np.abs(gw).max() > 0.0 for gw, _ in side_t)
    for (w_s, b_s), (w_f, b_f), (w_t, b_t) in zip(
            zip(ana_W, ana_b), zip(full_W, full_b), side_t):
        np.testing.assert_allclose(w_f - w_s, w_t, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(b_f - b_s, b_t, rtol=1e-4, atol=1e-6)

    # Finite differences of the stop-grad objective: all loss terms except
    # the action term use the live weights; the action term uses the
    # detached baseline z_t0 with live z_{t+1} = enc_W(fn).
    w_aux = trainer.action_aux_weight
    head = trainer.action_head

    def stop_loss():
        st = step_loss(trainer, enc)
        z_n = enc.forward(to_patches(fn))
        ce_det = _cross_entropy_loss_and_grad(
            head.forward(np.concatenate([z_t0, z_n], axis=1)), fa)[0]
        return st["loss"] - w_aux * st["action_aux"] + w_aux * ce_det

    eps = 1e-3
    for li, i, j in ((0, 0, 0), (0, 2, 5), (1, 0, 0), (1, 2, 3)):
        W = enc.layers[li].W
        orig = W[i, j]
        W[i, j] = orig + eps
        lp = stop_loss()
        W[i, j] = orig - eps
        lm = stop_loss()
        W[i, j] = orig
        num = (lp - lm) / (2 * eps)
        assert abs(ana_W[li][i, j] - num) <= 3e-2 * abs(num) + 3e-3
    for li, j in ((0, 0), (0, 5), (1, 0), (1, 3)):
        b = enc.layers[li].b
        orig = b[j]
        b[j] = orig + eps
        lp = stop_loss()
        b[j] = orig - eps
        lm = stop_loss()
        b[j] = orig
        num = (lp - lm) / (2 * eps)
        assert abs(ana_b[li][j] - num) <= 3e-2 * abs(num) + 3e-3


def test_action_aux_stop_grad_z_t_golden_and_off_paths_unchanged():
    rng = np.random.default_rng(123)
    frames = rng.random((10, 7, 32, 32), dtype=np.float32)
    actions = rng.integers(0, 5, size=(10, 6))
    shaped = np.zeros((10, 6), dtype=np.float32)
    shaped[:, 0] = 1.0
    zeros = np.zeros((10, 7, 2), dtype=np.float32)
    common = dict(pellet_xy=zeros, agent_xy=zeros, steps=6, batch=16,
                  seed=0, log_every=0)
    # Golden hashes captured at HEAD 28c0208 (v5), before the stop-grad flag
    # existed: the v5 encoder_transition paths stay bitwise identical when
    # the flag is omitted or False.
    h_v5 = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        action_aux=True, action_aux_weight=0.1,
        action_aux_site="encoder_transition", **common))
    assert h_v5 == (
        "bef0b9a0d177c22174ba4ec85bcd733c55b97f56491d2814e7fe5f80f2b2df8b")
    h_v5_sadl = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", action_aux=True, action_aux_weight=0.1,
        action_aux_site="encoder_transition", **common))
    assert h_v5_sadl == (
        "72f852c722af59d59a69511fb2efc0724ef19b2336bf94a5b3b795e28f1225f6")
    h_explicit_false = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        action_aux=True, action_aux_weight=0.1,
        action_aux_site="encoder_transition",
        action_aux_stop_grad_z_t=False, **common))
    assert h_explicit_false == h_v5
    h_v5_sadl_false = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", action_aux=True, action_aux_weight=0.1,
        action_aux_site="encoder_transition",
        action_aux_stop_grad_z_t=False, **common))
    assert h_v5_sadl_false == h_v5_sadl
    # The opt-in flag is active: it changes trained parameters.
    h_stop = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        action_aux=True, action_aux_weight=0.1,
        action_aux_site="encoder_transition",
        action_aux_stop_grad_z_t=True, **common))
    assert h_stop != h_v5
    h_stop_sadl = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", action_aux=True, action_aux_weight=0.1,
        action_aux_site="encoder_transition",
        action_aux_stop_grad_z_t=True, **common))
    assert h_stop_sadl != h_v5_sadl
    # With action_aux=False the flag is inert: no head, same off-path hash.
    h_off = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        action_aux=False, action_aux_site="encoder_transition",
        action_aux_stop_grad_z_t=True, **common))
    assert h_off == (
        "3f7baa0fcee5ba4795660b1c1552c28ce19def3ff0b404fe5e1de6f452f36f81")



# ---------------------------------------------------------------------------
# pred_action_swap: opt-in action-swap InfoNCE on the residual predictor (v7)
# ---------------------------------------------------------------------------

def test_action_swap_infonce_loss_and_grad_matches_finite_differences():
    rng = np.random.default_rng(31)
    B, A, D = 4, 5, 3
    pred = rng.normal(size=(B, A, D))
    z_target = rng.normal(size=(B, D))
    targets = np.array([0, 2, 4, 1])
    tau, weight = 0.7, 0.4
    loss, grad, probs, acc = _action_swap_infonce_loss_and_grad(
        pred, z_target, targets, tau=tau, weight=weight)
    assert np.isfinite(loss) and loss > 0.0
    assert grad.shape == pred.shape and grad.dtype == np.float32
    assert probs.shape == (B, A)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)
    d2 = np.sum((pred - z_target[:, None, :]) ** 2, axis=2)
    assert acc == float(np.mean(np.argmin(d2, axis=1) == targets))
    assert 0.0 <= acc <= 1.0

    # Finite differences of weight * loss w.r.t. pred_next (float64 values).
    eps = 1e-6
    for idx in [(0, 0, 0), (1, 3, 2), (2, 4, 1), (3, 2, 0)]:
        pp = pred.copy()
        pp[idx] += eps
        lp = weight * _action_swap_infonce_loss_and_grad(
            pp, z_target, targets, tau=tau, weight=weight)[0]
        pm = pred.copy()
        pm[idx] -= eps
        lm = weight * _action_swap_infonce_loss_and_grad(
            pm, z_target, targets, tau=tau, weight=weight)[0]
        num = (lp - lm) / (2 * eps)
        assert abs(float(grad[idx]) - num) <= 1e-4 * abs(num) + 1e-7

    # Weight scaling: loss is unweighted, gradient scales linearly (0 -> 0).
    loss_w, grad_w, _, _ = _action_swap_infonce_loss_and_grad(
        pred, z_target, targets, tau=tau, weight=2.0 * weight)
    assert loss_w == pytest.approx(loss, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(
        grad_w.astype(np.float64), 2.0 * grad.astype(np.float64),
        rtol=1e-6, atol=1e-7)
    loss_0, grad_0, _, _ = _action_swap_infonce_loss_and_grad(
        pred, z_target, targets, tau=tau, weight=0.0)
    assert loss_0 == loss and not np.any(grad_0)

    # Equal distances across all 5 actions -> log(5) for any temperature.
    pred_eq = np.repeat(z_target[:, None, :], A, axis=1)
    for t in (0.1, 1.0, 10.0):
        l_eq = _action_swap_infonce_loss_and_grad(
            pred_eq, z_target, targets, tau=t)[0]
        assert l_eq == pytest.approx(np.log(A), rel=1e-12, abs=1e-12)

    # Temperature: when the true action is the exact target, a sharper
    # (smaller) tau gives a lower loss than a flatter one.
    pred_good = pred.copy()
    pred_good[np.arange(B), targets] = z_target
    l_sharp = _action_swap_infonce_loss_and_grad(
        pred_good, z_target, targets, tau=0.2)[0]
    l_flat = _action_swap_infonce_loss_and_grad(
        pred_good, z_target, targets, tau=2.0)[0]
    assert l_sharp < l_flat

    # Temperature derivative: lag = -d2/tau, dL/dtau = sum(g_logits*d2)/tau^2.
    eps_tau = 1e-6
    lp = _action_swap_infonce_loss_and_grad(
        pred, z_target, targets, tau=tau + eps_tau)[0]
    lm = _action_swap_infonce_loss_and_grad(
        pred, z_target, targets, tau=tau - eps_tau)[0]
    num_tau = (lp - lm) / (2 * eps_tau)
    g_logits = probs.copy()
    g_logits[np.arange(B), targets] -= 1.0
    g_logits /= B
    ana_tau = float(np.sum(g_logits * d2) / (tau ** 2))
    assert abs(num_tau - ana_tau) <= 1e-5 * abs(ana_tau) + 1e-9

    # Input and temperature validation.
    for bad_tau in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            _action_swap_infonce_loss_and_grad(
                pred, z_target, targets, tau=bad_tau)
    with pytest.raises(ValueError):
        _action_swap_infonce_loss_and_grad(pred[0], z_target, targets)
    with pytest.raises(ValueError):
        _action_swap_infonce_loss_and_grad(pred, z_target[:2], targets)
    with pytest.raises(ValueError):
        _action_swap_infonce_loss_and_grad(
            pred, z_target, np.array([0, 1, 5, 2]))


def test_pred_action_swap_validation_and_defaults():
    model = TinyJEPA(latent_dim=6, n_actions=5, seed=3, pred_residual=True)
    tr = _Trainer(model)
    assert tr.pred_action_swap is False
    assert tr.action_swap_weight == 0.1
    assert tr.action_swap_tau == 1.0
    # Disabled: weight/tau are validated but otherwise inert.
    tr_off = _Trainer(model, pred_action_swap=False,
                      action_swap_weight=0.0, action_swap_tau=0.5)
    assert tr_off.pred_action_swap is False
    tr_on = _Trainer(model, pred_action_swap=True,
                     action_swap_weight=0.2, action_swap_tau=0.5)
    assert tr_on.pred_action_swap is True
    assert tr_on.action_swap_weight == 0.2
    assert tr_on.action_swap_tau == 0.5
    # Requires the residual predictor.
    non_resid = TinyJEPA(latent_dim=6, n_actions=5, seed=3,
                         pred_residual=False)
    with pytest.raises(ValueError):
        _Trainer(non_resid, pred_action_swap=True)
    # Weight validation: non-negative always, strictly positive when enabled.
    with pytest.raises(ValueError):
        _Trainer(model, action_swap_weight=-0.1)
    with pytest.raises(ValueError):
        _Trainer(model, pred_action_swap=True, action_swap_weight=0.0)
    # Temperature validation: positive and finite whether on or off.
    for bad_tau in (0.0, -0.5, np.nan, np.inf):
        with pytest.raises(ValueError):
            _Trainer(model, action_swap_tau=bad_tau)
        with pytest.raises(ValueError):
            _Trainer(model, pred_action_swap=True, action_swap_tau=bad_tau)
    # The option is trainer-owned: no model parameters or checkpoint keys.
    ref = TinyJEPA(latent_dim=6, n_actions=5, seed=3, pred_residual=True)
    for name in model.nets:
        assert (sorted(model.nets[name].parameters())
                == sorted(ref.nets[name].parameters()))


def test_pred_action_swap_loss_grads_match_finite_differences():
    model = TinyJEPA(latent_dim=4, n_actions=5, seed=2, pred_residual=True)
    trainer = _Trainer(model, pred_action_swap=True,
                       action_swap_weight=0.3, action_swap_tau=0.8)
    pred = model.nets["pred"]
    rng = np.random.default_rng(17)
    B, D = 4, 4
    z = rng.normal(size=(B, D)).astype(np.float32)
    zt = rng.normal(size=(B, D)).astype(np.float32)
    targets = rng.integers(0, 5, size=B)
    # Nonzero grads already present on entry must be preserved (merge).
    sentinels = []
    for l in pred.layers:
        l.gW[:] = rng.normal(size=l.gW.shape).astype(np.float32) * 0.01
        l.gb[:] = rng.normal(size=l.gb.shape).astype(np.float32) * 0.01
        sentinels.append((l.gW.copy(), l.gb.copy()))
    loss, g_z, acc = trainer._action_swap_loss(z, targets, zt, scale=1.0)
    assert np.isfinite(loss) and loss > 0.0 and 0.0 <= acc <= 1.0
    assert np.linalg.norm(g_z) > 0.0
    W_swap = [l.gW - s[0] for l, s in zip(pred.layers, sentinels)]
    b_swap = [l.gb - s[1] for l, s in zip(pred.layers, sentinels)]
    assert any(np.abs(w).max() > 0.0 for w in W_swap)
    assert any(np.abs(b).max() > 0.0 for b in b_swap)
    w = trainer.action_swap_weight
    tau = trainer.action_swap_tau

    def swap_objective(z_in):
        preds = np.empty((B, 5, D), dtype=np.float32)
        for a in range(5):
            pa = np.concatenate(
                [z_in, one_hot(np.full(B, a), 5)], axis=1)
            preds[:, a, :] = pred.forward_residual(pa)[2]
        return w * _action_swap_infonce_loss_and_grad(
            preds, zt, targets, tau=tau, weight=1.0)[0]

    eps = 1e-3
    # Gradient w.r.t. the online latent z side.
    for bi, di in ((0, 0), (1, 2), (2, 3)):
        zp = z.copy()
        zp[bi, di] += eps
        lp = swap_objective(zp)
        zm = z.copy()
        zm[bi, di] -= eps
        lm = swap_objective(zm)
        num = (lp - lm) / (2 * eps)
        assert abs(float(g_z[bi, di]) - num) <= 3e-2 * abs(num) + 3e-3
    # Predictor W grads: all 5 candidate-action passes accumulate.
    for li, i, j in ((0, 0, 0), (0, 2, 5), (1, 0, 0), (1, 2, 3)):
        W = pred.layers[li].W
        orig = W[i, j]
        W[i, j] = orig + eps
        lp = swap_objective(z)
        W[i, j] = orig - eps
        lm = swap_objective(z)
        W[i, j] = orig
        num = (lp - lm) / (2 * eps)
        assert abs(float(W_swap[li][i, j]) - num) <= 3e-2 * abs(num) + 3e-3
    for li, j in ((0, 0), (0, 5), (1, 0), (1, 3)):
        b = pred.layers[li].b
        orig = b[j]
        b[j] = orig + eps
        lp = swap_objective(z)
        b[j] = orig - eps
        lm = swap_objective(z)
        b[j] = orig
        num = (lp - lm) / (2 * eps)
        assert abs(float(b_swap[li][j]) - num) <= 3e-2 * abs(num) + 3e-3


def test_pred_action_swap_full_step_grads_match_finite_differences(
        monkeypatch):
    kw_on = dict(
        pred_action_swap=True, action_swap_weight=0.25, action_swap_tau=0.8,
        sigreg_weight=0.03, sadl_weight=0.01,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", rollout_steps=2, rollout_weight=0.5)
    kw_off = dict(kw_on)
    kw_off["pred_action_swap"] = False
    model_on = _small_encoder_model()
    model_off = _small_encoder_model()
    tr_on = _Trainer(model_on, **kw_on)
    tr_off = _Trainer(model_off, **kw_off)

    class _NoopOpt:
        def __init__(self, params):
            self.params = params

        def step(self):
            pass

    for tr in (tr_on, tr_off):
        tr.ema = 1.0
        tr.opt = _NoopOpt(tr.opt.params)
    monkeypatch.setattr("tiny_jepa.train._clip_global_norm",
                        lambda grads, max_norm: None)
    rng = np.random.default_rng(21)
    B = 4
    ft = rng.random((B, 32, 32), dtype=np.float32)
    fn = rng.random((B, 32, 32), dtype=np.float32)
    fa = rng.integers(0, 5, size=B)
    seq = (rng.integers(0, 5, size=(B, 2)),
           rng.random((B, 2, 32, 32), dtype=np.float32))
    shaped = rng.random(B).astype(np.float32)
    rft = rng.random((B, 32, 32), dtype=np.float32)
    rfa = rng.integers(0, 5, size=B)
    rshaped = rng.random(B).astype(np.float32)
    pxy = np.zeros((B, 2), np.float32)
    axy = np.zeros((B, 2), np.float32)

    def zero_grads(m):
        for name in ("enc", "pred"):
            for l in m.nets[name].layers:
                l.gW[:] = 0.0
                l.gb[:] = 0.0

    def step_stats(tr, m):
        zero_grads(m)
        return tr.step(ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy,
                       seq=seq)

    st_on = step_stats(tr_on, model_on)
    st_off = step_stats(tr_off, model_off)
    assert np.isfinite(st_on["loss"]) and st_on["action_swap"] > 0.0
    assert 0.0 <= st_on["action_swap_acc"] <= 1.0
    assert "action_swap" in st_on and "action_swap_acc" in st_on
    assert "action_swap" not in st_off and "action_swap_acc" not in st_off
    # The assembled scalar loss adds weight * action_swap on top of the
    # unchanged base objective.
    assert st_on["loss"] - st_off["loss"] == pytest.approx(
        tr_on.action_swap_weight * st_on["action_swap"], rel=1e-5, abs=1e-5)

    # Stop-grad: the EMA target encoder is never differentiated.
    for l in tr_on.enc_tgt.layers:
        assert not np.any(l.gW) and not np.any(l.gb)

    # Action-swap-only gradients = difference between the enabled and
    # disabled full steps (identical weights, inputs and frozen EMA target).
    dW = {}
    db = {}
    for name in ("enc", "pred"):
        la = model_on.nets[name].layers
        lb = model_off.nets[name].layers
        dW[name] = [x.gW - y.gW for x, y in zip(la, lb)]
        db[name] = [x.gb - y.gb for x, y in zip(la, lb)]
    assert any(np.abs(w).max() > 0.0 for w in dW["enc"])
    assert any(np.abs(w).max() > 0.0 for w in dW["pred"])
    assert any(np.abs(w).max() > 0.0 for w in db["enc"])
    assert any(np.abs(w).max() > 0.0 for w in db["pred"])

    def delta_loss():
        return (step_stats(tr_on, model_on)["loss"]
                - step_stats(tr_off, model_off)["loss"])

    eps = 1e-3
    # Online encoder weights (z_t path of the swap objective).
    la_on = model_on.nets["enc"].layers
    la_off = model_off.nets["enc"].layers
    for li, i, j in ((0, 0, 0), (0, 2, 5), (1, 0, 0), (1, 2, 3)):
        Wo, Wf = la_on[li].W, la_off[li].W
        orig = Wo[i, j]
        assert Wf[i, j] == orig
        Wo[i, j] = orig + eps
        Wf[i, j] = orig + eps
        lp = delta_loss()
        Wo[i, j] = orig - eps
        Wf[i, j] = orig - eps
        lm = delta_loss()
        Wo[i, j] = orig
        Wf[i, j] = orig
        num = (lp - lm) / (2 * eps)
        ana = float(dW["enc"][li][i, j])
        assert abs(ana - num) <= 5e-2 * abs(num) + 3e-3
    for li, j in ((0, 0), (0, 5), (1, 0), (1, 3)):
        bo, bf = la_on[li].b, la_off[li].b
        orig = bo[j]
        bo[j] = orig + eps
        bf[j] = orig + eps
        lp = delta_loss()
        bo[j] = orig - eps
        bf[j] = orig - eps
        lm = delta_loss()
        bo[j] = orig
        bf[j] = orig
        num = (lp - lm) / (2 * eps)
        ana = float(db["enc"][li][j])
        assert abs(ana - num) <= 5e-2 * abs(num) + 3e-3
    # Predictor weights (all 5 candidate-action forwards).
    la_on = model_on.nets["pred"].layers
    la_off = model_off.nets["pred"].layers
    for li, i, j in ((0, 0, 0), (0, 2, 5), (1, 0, 0), (1, 2, 3)):
        Wo, Wf = la_on[li].W, la_off[li].W
        orig = Wo[i, j]
        assert Wf[i, j] == orig
        Wo[i, j] = orig + eps
        Wf[i, j] = orig + eps
        lp = delta_loss()
        Wo[i, j] = orig - eps
        Wf[i, j] = orig - eps
        lm = delta_loss()
        Wo[i, j] = orig
        Wf[i, j] = orig
        num = (lp - lm) / (2 * eps)
        ana = float(dW["pred"][li][i, j])
        assert abs(ana - num) <= 5e-2 * abs(num) + 3e-3
    for li, j in ((0, 0), (0, 5), (1, 0), (1, 3)):
        bo, bf = la_on[li].b, la_off[li].b
        orig = bo[j]
        bo[j] = orig + eps
        bf[j] = orig + eps
        lp = delta_loss()
        bo[j] = orig - eps
        bf[j] = orig - eps
        lm = delta_loss()
        bo[j] = orig
        bf[j] = orig
        num = (lp - lm) / (2 * eps)
        ana = float(db["pred"][li][j])
        assert abs(ana - num) <= 5e-2 * abs(num) + 3e-3


def test_pred_action_swap_not_applied_in_rollout_branch():
    m_on = _small_encoder_model()
    m_off = _small_encoder_model()
    tr_on = _Trainer(m_on, pred_action_swap=True, action_swap_weight=0.2,
                     rollout_steps=2, rollout_weight=0.5)
    tr_off = _Trainer(m_off, pred_action_swap=False, rollout_steps=2,
                      rollout_weight=0.5)
    rng = np.random.default_rng(7)
    z0 = rng.normal(size=(4, m_on.latent_dim)).astype(np.float32)
    fa_seq = rng.integers(0, 5, size=(4, 2))
    fn_seq = rng.random((4, 2, 32, 32), dtype=np.float32)
    for m in (m_on, m_off):
        for l in m.nets["pred"].layers:
            l.gW[:] = 0.0
            l.gb[:] = 0.0
    out_on = tr_on._rollout_branch(z0, fa_seq, fn_seq)
    out_off = tr_off._rollout_branch(z0, fa_seq, fn_seq)
    assert out_on[0] == out_off[0]
    np.testing.assert_array_equal(out_on[1], out_off[1])
    for a, b in zip(out_on[2:], out_off[2:]):
        assert a == b
    for l, lf in zip(m_on.nets["pred"].layers, m_off.nets["pred"].layers):
        np.testing.assert_array_equal(l.gW, lf.gW)
        np.testing.assert_array_equal(l.gb, lf.gb)
    # The swap objective is applied in step() even without rollout steps.
    m_single = _small_encoder_model()
    tr_single = _Trainer(m_single, pred_action_swap=True,
                         action_swap_weight=0.2)
    rng2 = np.random.default_rng(9)
    B = 4
    ft = rng2.random((B, 32, 32), dtype=np.float32)
    fn = rng2.random((B, 32, 32), dtype=np.float32)
    fa = rng2.integers(0, 5, size=B)
    st = tr_single.step(
        ft, fa, fn, np.zeros(B, np.float32),
        ft, fa, np.zeros(B, np.float32),
        np.zeros((B, 2), np.float32), np.zeros((B, 2), np.float32))
    assert st["action_swap"] > 0.0 and 0.0 <= st["action_swap_acc"] <= 1.0


def test_pred_action_swap_train_on_data_smoke_and_model_unchanged():
    frames, actions, shaped, px, ax = _random_data()
    hist = []
    kw = dict(steps=4, batch=16, seed=0, log_every=0, pred_residual=True,
              rollout_steps=2, pellet_xy=px, agent_xy=ax)
    m_base = train_on_data(frames, actions, shaped, **kw)
    m_swap = train_on_data(
        frames, actions, shaped, pred_action_swap=True,
        action_swap_weight=0.1, action_swap_tau=1.0, history=hist, **kw)
    assert len(hist) == 4
    for key in ("action_swap", "action_swap_acc", "roll", "loss"):
        assert key in hist[-1] and np.isfinite(hist[-1][key])
    assert 0.0 <= hist[-1]["action_swap_acc"] <= 1.0
    assert list(hist[-1].keys())[-2:] == ["action_swap", "action_swap_acc"]
    # No new parameters, nets, or checkpoint keys.
    assert _param_count(m_swap) == _param_count(m_base)
    assert set(m_swap.nets) == set(m_base.nets)
    for name in m_swap.nets:
        assert (sorted(m_swap.nets[name].parameters())
                == sorted(m_base.nets[name].parameters()))
    with tempfile.TemporaryDirectory() as tmp:
        p0 = os.path.join(tmp, "base.npz")
        p1 = os.path.join(tmp, "swap.npz")
        m_base.save(p0)
        m_swap.save(p1)
        with np.load(p0, allow_pickle=True) as a, \
                np.load(p1, allow_pickle=True) as b:
            assert sorted(a.files) == sorted(b.files)
    # Both the online encoder and the predictor weights move differently.
    enc_changed = any(
        not np.array_equal(a, b)
        for la, lb in zip(m_base.nets["enc"].layers,
                          m_swap.nets["enc"].layers)
        for a, b in ((la.W, lb.W), (la.b, lb.b)))
    pred_changed = any(
        not np.array_equal(a, b)
        for la, lb in zip(m_base.nets["pred"].layers,
                          m_swap.nets["pred"].layers)
        for a, b in ((la.W, lb.W), (la.b, lb.b)))
    assert enc_changed and pred_changed
    # Arm C configuration: action swap + SADL@residual runs cleanly.
    hist_c = []
    m_c = train_on_data(
        frames, actions, shaped, pred_action_swap=True,
        action_swap_weight=0.1, action_swap_tau=1.0,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", history=hist_c, **kw)
    assert len(hist_c) == 4
    assert all(np.isfinite(v) for h in hist_c for v in h.values())
    assert "action_swap" in hist_c[-1] and "pred_sadl" in hist_c[-1]
    assert _param_count(m_c) == _param_count(m_base)


def test_pred_action_swap_golden_and_off_paths_unchanged():
    rng = np.random.default_rng(123)
    frames = rng.random((10, 7, 32, 32), dtype=np.float32)
    actions = rng.integers(0, 5, size=(10, 6))
    shaped = np.zeros((10, 6), dtype=np.float32)
    shaped[:, 0] = 1.0
    zeros = np.zeros((10, 7, 2), dtype=np.float32)
    common = dict(pellet_xy=zeros, agent_xy=zeros, steps=6, batch=16,
                  seed=0, log_every=0)
    # Golden hashes captured at HEAD 110e59f (v6), before pred_action_swap
    # existed: flag off (also with non-default weight/tau) is bitwise
    # identical on the rollout and v6 encoder_transition paths.
    h_roll = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        **common))
    assert h_roll == (
        "3f7baa0fcee5ba4795660b1c1552c28ce19def3ff0b404fe5e1de6f452f36f81")
    h_off = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        pred_action_swap=False, action_swap_weight=0.3, action_swap_tau=0.5,
        **common))
    assert h_off == h_roll
    h_roll_sadl = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", **common))
    assert h_roll_sadl == (
        "31f8057392ab240c627e3ad35a7df012f518175bfc2b73bc4811ba8be96aff66")
    h_v6 = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        action_aux=True, action_aux_weight=0.1,
        action_aux_site="encoder_transition", pred_action_swap=False,
        **common))
    assert h_v6 == (
        "bef0b9a0d177c22174ba4ec85bcd733c55b97f56491d2814e7fe5f80f2b2df8b")
    # Enabled: the opt-in objective changes the trained parameters.
    h_swap = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        pred_action_swap=True, action_swap_weight=0.1, action_swap_tau=1.0,
        **common))
    assert h_swap != h_roll
    h_swap_sadl = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        pred_action_swap=True, action_swap_weight=0.1, action_swap_tau=1.0,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", **common))
    assert h_swap_sadl != h_roll_sadl


def test_history_summary_whitelists_include_action_swap_keys():
    """v7 recording-gap fix: action_swap/action_swap_acc must be summarized.

    The frozen v7 screening.json is not rewritten; only future runs use the
    updated whitelist.  Both example summary helpers expose the keys.
    """
    import sys

    examples_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)
    import sadl_trial_compare as v1
    import sadl_v2_compare as v2

    for mod in (v1, v2):
        assert "action_swap" in mod.HISTORY_KEYS
        assert "action_swap_acc" in mod.HISTORY_KEYS

    hist = [
        {"loss": 1.0, "action_swap": 1.4, "action_swap_acc": 0.4},
        {"loss": 0.5, "action_swap": 1.2, "action_swap_acc": 0.6},
    ]
    for mod in (v1, v2):
        summ = mod._summarize_history(hist)
        assert set(summ["action_swap"]) == {"mean", "std", "first", "last"}
        assert summ["action_swap"]["first"] == pytest.approx(1.4)
        assert summ["action_swap"]["last"] == pytest.approx(1.2)
        assert summ["action_swap"]["mean"] == pytest.approx(1.3)
        assert summ["action_swap_acc"]["mean"] == pytest.approx(0.5)
        # Keys absent from history (e.g. disabled arms) are omitted, not NaN.
        off = mod._summarize_history([{"loss": 0.5}])
        assert "action_swap" not in off
        assert "action_swap_acc" not in off

    # End-to-end: training with pred_action_swap=True records both keys and
    # the summary helper surfaces them (the v7 gap was exactly this drop).
    frames, actions, shaped, zeros, _ = _random_data(n_ep=4, ep_len=4, seed=3)
    hist_live = []
    train_on_data(
        frames, actions, shaped, pellet_xy=zeros, agent_xy=zeros,
        steps=4, batch=8, seed=0, log_every=0, history=hist_live,
        pred_residual=True, rollout_steps=2, pred_action_swap=True,
        action_swap_weight=0.1, action_swap_tau=1.0)
    summ_live = v2._summarize_history(hist_live)
    assert "action_swap" in summ_live and "action_swap_acc" in summ_live
    assert summ_live["action_swap"]["last"] == pytest.approx(
        hist_live[-1]["action_swap"])
    assert summ_live["action_swap_acc"]["last"] == pytest.approx(
        hist_live[-1]["action_swap_acc"])
