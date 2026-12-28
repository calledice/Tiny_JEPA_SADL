"""Tests for pred_target='online_stop_grad' and latent geometry diagnostics.

Covers:
  * pred_target validation; default/explicit "ema" bitwise golden regression
    and train_on_data regression (same historical golden hash as v6/v7).
  * online_stop_grad target comes from the online encoder (not enc_tgt) as a
    stop-grad constant: predictor and prediction-side encoder gradients match
    finite differences with the target held fixed; target-side/EMA grads are
    zero; rollout target and gradients match.
  * latent_geometry_diagnostics reports online H/Z and EMA Z effective rank,
    centered-energy/top-eigen shares, and flags a collapsed encoder.
"""

import hashlib

import numpy as np
import pytest

from tiny_jepa import TinyJEPA
from tiny_jepa.model import one_hot, to_patches
from tiny_jepa.nn import MLP
from tiny_jepa.sadl import effective_rank
from tiny_jepa.train import (
    _Trainer, latent_geometry_diagnostics, train_on_data)

GOLDEN_ROLLOUT_V6 = (
    "3f7baa0fcee5ba4795660b1c1552c28ce19def3ff0b404fe5e1de6f452f36f81")


def _param_hash(model):
    h = hashlib.sha256()
    for name in ("enc", "pred", "reward", "dec", "pellet", "agenth"):
        params = model.nets[name].parameters()
        for key in sorted(params):
            h.update(key.encode())
            h.update(np.ascontiguousarray(params[key]).tobytes())
    return h.hexdigest()


def _zero_grads(model):
    for name in ("enc", "pred", "reward", "dec", "pellet", "agenth"):
        for layer in model.nets[name].layers:
            layer.gW[:] = 0.0
            layer.gb[:] = 0.0


def _zero_target_grads(trainer):
    for layer in trainer.enc_tgt.layers:
        layer.gW[:] = 0.0
        layer.gb[:] = 0.0


def _target_grads_zero(trainer):
    return all(
        not np.any(layer.gW) and not np.any(layer.gb)
        for layer in trainer.enc_tgt.layers)


def _small_encoder_model(seed=5, enc_seed=11, latent_dim=4):
    model = TinyJEPA(latent_dim=latent_dim, n_actions=5, seed=seed,
                     pred_residual=True)
    model.arch["enc"] = [1024, 8, latent_dim]
    model.nets["enc"] = MLP([1024, 8, latent_dim], seed=enc_seed)
    return model


class _NoopOpt:
    def __init__(self, params):
        self.params = params

    def step(self):
        pass


def _make_batch(seed=21, B=4):
    rng = np.random.default_rng(seed)
    ft = rng.random((B, 32, 32), dtype=np.float32)
    fn = rng.random((B, 32, 32), dtype=np.float32)
    fa = rng.integers(0, 5, size=B)
    shaped = rng.random(B).astype(np.float32)
    rft = rng.random((B, 32, 32), dtype=np.float32)
    rfa = rng.integers(0, 5, size=B)
    rshaped = rng.random(B).astype(np.float32)
    pxy = np.zeros((B, 2), np.float32)
    axy = np.zeros((B, 2), np.float32)
    return ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy


def test_pred_target_validation_and_ema_golden_regression():
    model = TinyJEPA(latent_dim=4, n_actions=5, seed=0)
    with pytest.raises(ValueError):
        _Trainer(model, pred_target="bogus")
    with pytest.raises(ValueError):
        _Trainer(model, pred_target="EMA")

    rng = np.random.default_rng(123)
    frames = rng.random((10, 7, 32, 32), dtype=np.float32)
    actions = rng.integers(0, 5, size=(10, 6))
    shaped = np.zeros((10, 6), dtype=np.float32)
    shaped[:, 0] = 1.0
    zeros = np.zeros((10, 7, 2), dtype=np.float32)
    common = dict(pellet_xy=zeros, agent_xy=zeros, steps=6, batch=16,
                  seed=0, log_every=0)
    with pytest.raises(ValueError):
        train_on_data(frames, actions, shaped, pred_target="bogus", **common)

    # Default omitted, explicit "ema": historical golden hash unchanged.
    h_default = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        **common))
    assert h_default == GOLDEN_ROLLOUT_V6
    h_ema = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        pred_target="ema", **common))
    assert h_ema == GOLDEN_ROLLOUT_V6

    # Optional trainer_out diagnostics hook does not change ema training.
    out = {}
    h_sink = _param_hash(train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        pred_target="ema", trainer_out=out, **common))
    assert h_sink == GOLDEN_ROLLOUT_V6
    assert isinstance(out.get("trainer"), _Trainer)
    assert out["trainer"].pred_target == "ema"

    # Opt-in online_stop_grad changes the optimized parameters, stays finite
    # and records the original default history keys/order.
    hist = []
    model_online = train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        pred_target="online_stop_grad", history=hist, **common)
    h_online = _param_hash(model_online)
    assert h_online != h_default
    assert len(hist) == 6
    assert list(hist[0]) == [
        "step", "loss", "pred", "rew", "dec", "var", "pel", "agt", "sig",
        "roll"]
    assert all(np.isfinite(v) for h in hist for v in h.values())
    # Same parameter count / keys (no checkpoint or parameter changes).
    ref = train_on_data(
        frames, actions, shaped, pred_residual=True, rollout_steps=3,
        **common)
    for name in model_online.nets:
        assert (sorted(model_online.nets[name].parameters())
                == sorted(ref.nets[name].parameters()))


def test_online_stop_grad_target_source_and_zero_target_grads(monkeypatch):
    model = _small_encoder_model()
    trainer = _Trainer(
        model, lr=0.0, pred_target="online_stop_grad",
        reward_weight=0.0, dec_weight=0.0, variance_weight=0.0)
    trainer.ema = 1.0
    trainer.opt = _NoopOpt(trainer.opt.params)
    monkeypatch.setattr("tiny_jepa.train._clip_global_norm",
                        lambda grads, max_norm: None)
    ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy = _make_batch()

    # Make EMA target visibly different from the online encoder.
    enc = model.nets["enc"]
    for l, lt in zip(enc.layers, trainer.enc_tgt.layers):
        lt.W[:] = l.W + 0.013
        lt.b[:] = l.b + 0.017
    z_online = enc.forward(to_patches(fn)).copy()
    z_ema = trainer.enc_tgt.forward(to_patches(fn)).copy()
    assert not np.array_equal(z_online, z_ema)
    # The online target is read from the online encoder, not enc_tgt.
    np.testing.assert_array_equal(trainer._predictor_target(fn), z_online)

    _zero_grads(model)
    _zero_target_grads(trainer)
    stats = trainer.step(
        ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy,
        aux_weight=0.0, seq=None)
    assert np.isfinite(stats["loss"])
    # EMA target encoder never receives gradient in online_stop_grad mode.
    assert _target_grads_zero(trainer)

    # Manual single-step prediction loss uses the online target as constant.
    z_t = enc.forward(to_patches(ft))
    pa = np.concatenate([z_t, one_hot(fa, 5)], axis=1)
    _, _, pred_z = model.nets["pred"].forward_residual(pa)
    manual = float(np.mean((pred_z - z_online) ** 2))
    assert stats["pred"] == pytest.approx(manual, rel=1e-5, abs=1e-6)
    assert stats["loss"] == pytest.approx(manual, rel=1e-5, abs=1e-6)


def test_online_stop_grad_step_grads_match_finite_differences_fixed_target(
        monkeypatch):
    model = _small_encoder_model()
    trainer = _Trainer(
        model, lr=0.0, pred_target="online_stop_grad",
        reward_weight=0.0, dec_weight=0.0, variance_weight=0.0)
    trainer.ema = 1.0
    trainer.opt = _NoopOpt(trainer.opt.params)
    monkeypatch.setattr("tiny_jepa.train._clip_global_norm",
                        lambda grads, max_norm: None)
    enc = model.nets["enc"]
    pred = model.nets["pred"]
    ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy = _make_batch()

    # Stop-grad semantics: hold the target latent fixed while differentiating
    # the objective w.r.t. encoder and predictor parameters.  A step gradient
    # that accidentally backpropagated into the target-side encoder would not
    # match this frozen-target finite difference.
    target0 = enc.forward(to_patches(fn)).copy()
    monkeypatch.setattr(trainer, "_predictor_target",
                        lambda frames: target0)

    def run_step():
        _zero_grads(model)
        _zero_target_grads(trainer)
        return trainer.step(
            ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy,
            aux_weight=0.0, seq=None)

    stats = run_step()
    assert np.isfinite(stats["loss"])
    assert _target_grads_zero(trainer)
    gW_enc = [l.gW.copy() for l in enc.layers]
    gb_enc = [l.gb.copy() for l in enc.layers]
    gW_pred = [l.gW.copy() for l in pred.layers]
    gb_pred = [l.gb.copy() for l in pred.layers]
    assert any(np.abs(g).max() > 0.0 for g in gW_enc)
    assert any(np.abs(g).max() > 0.0 for g in gW_pred)

    eps = 1e-3

    def objective():
        return float(run_step()["loss"])

    # Predictor parameters: target and encoder are unchanged by predictor
    # perturbations.
    for li, i, j in ((0, 0, 0), (0, 2, 5), (1, 0, 0), (1, 2, 1)):
        W = pred.layers[li].W
        orig = W[i, j]
        W[i, j] = orig + eps
        lp = objective()
        W[i, j] = orig - eps
        lm = objective()
        W[i, j] = orig
        num = (lp - lm) / (2 * eps)
        ana = float(gW_pred[li][i, j])
        assert abs(ana - num) <= 5e-2 * abs(num) + 3e-3
    for li, j in ((0, 0), (0, 5), (1, 2)):
        b = pred.layers[li].b
        orig = b[j]
        b[j] = orig + eps
        lp = objective()
        b[j] = orig - eps
        lm = objective()
        b[j] = orig
        num = (lp - lm) / (2 * eps)
        ana = float(gb_pred[li][j])
        assert abs(ana - num) <= 5e-2 * abs(num) + 3e-3

    # Online encoder prediction side (context z_t on ft): with target0 fixed
    # the finite difference matches the stop-grad encoder gradient.
    for li, i, j in ((0, 0, 0), (0, 3, 7), (1, 0, 0), (1, 2, 1)):
        W = enc.layers[li].W
        orig = W[i, j]
        W[i, j] = orig + eps
        lp = objective()
        W[i, j] = orig - eps
        lm = objective()
        W[i, j] = orig
        num = (lp - lm) / (2 * eps)
        ana = float(gW_enc[li][i, j])
        assert abs(ana - num) <= 5e-2 * abs(num) + 3e-3
    for li, j in ((0, 0), (0, 5), (1, 2)):
        b = enc.layers[li].b
        orig = b[j]
        b[j] = orig + eps
        lp = objective()
        b[j] = orig - eps
        lm = objective()
        b[j] = orig
        num = (lp - lm) / (2 * eps)
        ana = float(gb_enc[li][j])
        assert abs(ana - num) <= 5e-2 * abs(num) + 3e-3

    # EMA target remains untouched even after repeated optimizer-free steps.
    assert _target_grads_zero(trainer)


def test_online_stop_grad_rollout_uses_online_target_and_fd_grads(monkeypatch):
    model = TinyJEPA(latent_dim=6, n_actions=5, seed=3, pred_residual=True)
    rollout_weight = 0.7
    trainer = _Trainer(
        model, rollout_steps=3, rollout_weight=rollout_weight,
        pred_target="online_stop_grad")
    rng = np.random.default_rng(11)
    B, D, H = 5, 6, 3
    z0 = rng.normal(size=(B, D)).astype(np.float32)
    fa_seq = rng.integers(0, 5, size=(B, H))
    fn_seq = rng.random((B, H, 32, 32), dtype=np.float32)
    pred = model.nets["pred"]
    enc = model.nets["enc"]

    # Independent online-target forward: decayed mean of per-step MSE.
    zt = enc.forward(
        to_patches(fn_seq.reshape(-1, 32, 32))).reshape(B, H, D)
    z = z0
    expected_loss = 0.0
    for k in range(H):
        pa = np.concatenate([z, one_hot(fa_seq[:, k], 5)], axis=1)
        _, _, z = pred.forward_residual(pa)
        expected_loss += (0.9 ** (H - 1 - k)) * float(
            np.mean((z - zt[:, k]) ** 2)) / H
    # The online target differs from enc_tgt after a small EMA perturbation.
    for l, lt in zip(enc.layers, trainer.enc_tgt.layers):
        lt.W[:] = l.W + 0.01
        lt.b[:] = l.b + 0.01
    zt_online = enc.forward(
        to_patches(fn_seq.reshape(-1, 32, 32))).reshape(B, H, D)
    np.testing.assert_array_equal(zt, zt_online)

    # _rollout_branch must not write/backprop into encoder or EMA target.
    for l in enc.layers:
        l.gW[:] = 0.25
        l.gb[:] = -0.5
    enc_grads_before = [(l.gW.copy(), l.gb.copy()) for l in enc.layers]
    _zero_target_grads(trainer)

    def zero_pred_grads():
        for layer in pred.layers:
            layer.gW[:] = 0.0
            layer.gb[:] = 0.0

    zero_pred_grads()
    loss, gz0, sig_loss, sadl_loss, aux_loss = trainer._rollout_branch(
        z0, fa_seq, fn_seq)
    assert sig_loss == 0.0 and sadl_loss == 0.0 and aux_loss == 0.0
    assert loss == pytest.approx(expected_loss, rel=1e-5, abs=1e-6)
    assert _target_grads_zero(trainer)
    for l, (gw, gb) in zip(enc.layers, enc_grads_before):
        np.testing.assert_array_equal(l.gW, gw)
        np.testing.assert_array_equal(l.gb, gb)
    saved_gW = [layer.gW.copy() for layer in pred.layers]

    def objective(x):
        zero_pred_grads()
        l, _, _, _, _ = trainer._rollout_branch(x, fa_seq, fn_seq)
        return rollout_weight * l

    eps = 1e-3
    num = np.zeros_like(gz0)
    for i in range(B):
        for j in range(D):
            orig = z0[i, j]
            z0[i, j] = orig + eps
            lp = objective(z0)
            z0[i, j] = orig - eps
            lm = objective(z0)
            z0[i, j] = orig
            num[i, j] = (lp - lm) / (2 * eps)
    np.testing.assert_allclose(gz0, num, rtol=5e-2, atol=3e-3)

    for li, i, j in ((0, 0, 0), (len(pred.layers) - 1, 1, 2)):
        W = pred.layers[li].W
        orig = W[i, j]
        W[i, j] = orig + eps
        lp = objective(z0)
        W[i, j] = orig - eps
        lm = objective(z0)
        W[i, j] = orig
        num_w = (lp - lm) / (2 * eps)
        assert abs(saved_gW[li][i, j] - num_w) <= 5e-2 * abs(num_w) + 3e-3


def test_latent_geometry_diagnostics_online_ema_and_collapse():
    model = TinyJEPA(latent_dim=8, n_actions=5, seed=0)
    target = MLP(model.arch["enc"], seed=999)
    frames = np.random.default_rng(0).random(
        (24, 32, 32), dtype=np.float32)
    diag = latent_geometry_diagnostics(model, frames, target)
    h, z = model.encode_with_hidden_batch(frames)
    h_stats = effective_rank(h)
    z_stats = effective_rank(z)
    assert diag["online_h_effective_rank"] == pytest.approx(
        h_stats["effective_rank"], rel=1e-12)
    assert diag["online_z_effective_rank"] == pytest.approx(
        z_stats["effective_rank"], rel=1e-12)
    assert diag["online_h_top_eigen_share"] == pytest.approx(
        h_stats["top_eigen_share"], rel=1e-12)
    assert diag["online_z_centered_energy_fraction"] == pytest.approx(
        z_stats["centered_energy_fraction"], rel=1e-12)
    assert diag["online_z_effective_rank"] > 0.0
    assert diag["online_z_rms"] > 0.0
    ze = target.forward(to_patches(frames))
    e_stats = effective_rank(ze)
    assert diag["ema_z_effective_rank"] == pytest.approx(
        e_stats["effective_rank"], rel=1e-12)
    assert diag["ema_z_top_eigen_share"] == pytest.approx(
        e_stats["top_eigen_share"], rel=1e-12)
    assert diag["ema_z_centered_energy_fraction"] == pytest.approx(
        e_stats["centered_energy_fraction"], rel=1e-12)
    assert diag["online_ema_z_mse"] == pytest.approx(
        float(np.mean((z.astype(np.float64) - ze.astype(np.float64)) ** 2)),
        rel=1e-12)
    assert np.isfinite(diag["online_ema_z_cosine"])
    assert np.isfinite(diag["online_ema_z_rms_ratio"])
    # Without a target encoder only online keys are emitted.
    diag_online = latent_geometry_diagnostics(model, frames)
    assert "online_z_effective_rank" in diag_online
    assert "ema_z_effective_rank" not in diag_online

    # A constant-output encoder is reported as fully collapsed (rank 0 and
    # centered-energy fraction 0), independent of prediction MSE.
    collapsed = TinyJEPA(latent_dim=8, n_actions=5, seed=0)
    for layer in collapsed.nets["enc"].layers:
        layer.W[:] = 0.0
        layer.b[:] = 0.0
    dc = latent_geometry_diagnostics(collapsed, frames)
    assert dc["online_h_effective_rank"] == 0.0
    assert dc["online_z_effective_rank"] == 0.0
    assert dc["online_h_centered_energy_fraction"] == 0.0
    assert dc["online_z_centered_energy_fraction"] == 0.0
    assert dc["online_z_top_eigen_share"] == 0.0
    assert dc["online_z_rms"] == 0.0
