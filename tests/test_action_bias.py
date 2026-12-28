"""Tests for the opt-in residual predictor action-bias channel.

Covers:
  * validation, zero initialisation, direct E[a] effect, and forward parity
    with the existing residual predictor (including planner imagination);
  * default/explicit action_bias=False bitwise golden regression and
    train_on_data regression (same historical golden as v6/v7);
  * param count, checkpoint keys/config (old no-bias checkpoints unchanged;
    action-bias checkpoints add only ``pred.action_bias``) and load/save;
  * single-step + rollout finite-difference gradients for E and predictor
    parameters, including the action-swap gradient merge path.
"""

import hashlib

import numpy as np
import pytest

from tiny_jepa import TinyJEPA
from tiny_jepa.model import one_hot
from tiny_jepa.nn import MLP, ResidualMLP, ActionBiasResidualMLP
from tiny_jepa.planning_latent import imagine_batch as planner_imagine_batch
from tiny_jepa.train import _Trainer, train_on_data

GOLDEN_ROLLOUT_V6 = (
    "3f7baa0fcee5ba4795660b1c1552c28ce19def3ff0b404fe5e1de6f452f36f81")
BASE_PARAM_COUNT_32 = 219461
ACTION_BIAS_PARAM_COUNT_32 = BASE_PARAM_COUNT_32 + 5 * 32


def _param_hash(model):
    h = hashlib.sha256()
    for name in ("enc", "pred", "reward", "dec", "pellet", "agenth"):
        params = model.nets[name].parameters()
        for key in sorted(params):
            h.update(key.encode())
            h.update(np.ascontiguousarray(params[key]).tobytes())
    return h.hexdigest()


def _param_count(model):
    return sum(
        int(p.size)
        for name in ("enc", "pred", "reward", "dec", "pellet", "agenth")
        for p, _ in model.nets[name].params_and_grads())


class _NoopOpt:
    def __init__(self, params):
        self.params = params

    def step(self):
        pass


def _small_encoder_model(seed=5, enc_seed=11, latent_dim=4):
    model = TinyJEPA(latent_dim=latent_dim, n_actions=5, seed=seed,
                     pred_residual=True, action_bias=True)
    model.arch["enc"] = [1024, 8, latent_dim]
    model.nets["enc"] = MLP([1024, 8, latent_dim], seed=enc_seed)
    return model


def _make_batch(seed=21, B=5):
    rng = np.random.default_rng(seed)
    ft = rng.random((B, 32, 32), dtype=np.float32)
    fn = rng.random((B, 32, 32), dtype=np.float32)
    fa = np.arange(B) % 5
    shaped = rng.random(B).astype(np.float32)
    rft = rng.random((B, 32, 32), dtype=np.float32)
    rfa = (np.arange(B) + 2) % 5
    rshaped = rng.random(B).astype(np.float32)
    pxy = np.zeros((B, 2), np.float32)
    axy = np.zeros((B, 2), np.float32)
    return ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy


def _zero_grads(model, trainer=None):
    for name in ("enc", "pred", "reward", "dec", "pellet", "agenth"):
        for layer in model.nets[name].layers:
            layer.gW[:] = 0.0
            layer.gb[:] = 0.0
    bias_g = getattr(model.nets["pred"], "g_action_bias", None)
    if bias_g is not None:
        bias_g[:] = 0.0
    if trainer is not None:
        for layer in trainer.enc_tgt.layers:
            layer.gW[:] = 0.0
            layer.gb[:] = 0.0


def test_action_bias_validation_init_and_direct_channel():
    with pytest.raises(ValueError):
        TinyJEPA(pred_residual=False, action_bias=True)
    with pytest.raises(ValueError):
        ActionBiasResidualMLP([32, 64, 32], seed=0, skip_dim=32, n_actions=5)

    plain = TinyJEPA(seed=3, pred_residual=True)
    biased = TinyJEPA(seed=3, pred_residual=True, action_bias=True)
    assert plain.action_bias is False and biased.action_bias is True
    assert isinstance(plain.nets["pred"], ResidualMLP)
    assert isinstance(biased.nets["pred"], ActionBiasResidualMLP)
    assert _param_count(plain) == BASE_PARAM_COUNT_32
    assert _param_count(biased) == ACTION_BIAS_PARAM_COUNT_32
    assert sorted(plain.nets["pred"].parameters()) == [
        "0.W", "0.b", "1.W", "1.b"]
    assert sorted(biased.nets["pred"].parameters()) == [
        "0.W", "0.b", "1.W", "1.b", "action_bias"]
    # Zero initialisation: MLP weights are identical for the same seed and
    # the action table is exactly zero; startup predictions are bitwise equal.
    for key, val in plain.nets["pred"].parameters().items():
        np.testing.assert_array_equal(
            biased.nets["pred"].mlp.parameters()[key], val)
    np.testing.assert_array_equal(
        biased.nets["pred"].action_bias,
        np.zeros((5, biased.latent_dim), dtype=np.float32))

    rng = np.random.default_rng(4)
    z = rng.normal(size=(5, biased.latent_dim)).astype(np.float32)
    actions = rng.integers(0, 5, size=5)
    np.testing.assert_array_equal(
        biased.predict_batch(z, actions), plain.predict_batch(z, actions))
    np.testing.assert_array_equal(
        biased.predict_with_residual_batch(z, actions)[2],
        plain.predict_with_residual_batch(z, actions)[2])
    z0 = z[0]
    seqs = rng.integers(0, 5, size=(4, 3))
    np.testing.assert_array_equal(
        biased.imagine_batch(z0, seqs), plain.imagine_batch(z0, seqs))
    np.testing.assert_array_equal(
        biased.imagine(z0, seqs[0].tolist()),
        plain.imagine(z0, seqs[0].tolist()))

    # Explicit E[a]: delta = MLP(z,a) + E[a], Z = z + delta on every path,
    # including planner-side imagination (which calls nets["pred"].forward).
    table = rng.normal(scale=0.13, size=(5, biased.latent_dim)).astype(
        np.float32)
    biased.nets["pred"].action_bias[:] = table
    base = plain.predict_batch(z, actions).astype(np.float64)
    moved = biased.predict_batch(z, actions).astype(np.float64)
    np.testing.assert_allclose(
        moved - base, table[actions].astype(np.float64), rtol=1e-6, atol=1e-6)
    h, delta, zpred = biased.predict_with_residual_batch(z, actions)
    _, base_delta, _ = plain.predict_with_residual_batch(z, actions)
    np.testing.assert_allclose(
        delta - base_delta, table[actions], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(zpred, z + delta, rtol=1e-6, atol=1e-6)
    h2, z2 = biased.predict_with_hidden_batch(z, actions)
    np.testing.assert_array_equal(h, h2)
    np.testing.assert_allclose(z2, zpred, rtol=1e-6, atol=1e-6)
    traj = biased.imagine_batch(z0, seqs)
    ref = planner_imagine_batch(biased, z0, seqs)
    np.testing.assert_allclose(traj, ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        traj[0], biased.imagine(z0, seqs[0].tolist()), rtol=1e-5, atol=1e-5)


def test_action_bias_checkpoint_keys_and_roundtrip():
    import tempfile

    plain = TinyJEPA(seed=7, pred_residual=True)
    biased = TinyJEPA(seed=7, pred_residual=True, action_bias=True)
    rng = np.random.default_rng(9)
    biased.nets["pred"].action_bias[:] = rng.normal(
        scale=0.05, size=(5, biased.latent_dim)).astype(np.float32)
    z = rng.normal(size=(6, biased.latent_dim)).astype(np.float32)
    acts = rng.integers(0, 5, size=6)

    with tempfile.TemporaryDirectory() as tmp:
        p_plain = tmp + "/plain.npz"
        p_bias = tmp + "/bias.npz"
        plain.save(p_plain)
        biased.save(p_bias)
        with np.load(p_plain, allow_pickle=True) as a, \
                np.load(p_bias, allow_pickle=True) as b:
            a_files, b_files = sorted(a.files), sorted(b.files)
            a_cfg = str(a["config"].item())
            b_cfg = str(b["config"].item())
        assert "pred.action_bias" not in a_files
        assert "pred.action_bias" in b_files
        assert "action_bias" not in a_cfg
        assert '"action_bias": true' in b_cfg
        assert set(b_files) == set(a_files) | {"pred.action_bias"}
        loaded_plain = TinyJEPA.load(p_plain)
        loaded_bias = TinyJEPA.load(p_bias)
        assert loaded_plain.action_bias is False
        assert loaded_bias.action_bias is True
        np.testing.assert_array_equal(
            loaded_plain.predict_batch(z, acts),
            plain.predict_batch(z, acts))
        np.testing.assert_array_equal(
            loaded_bias.predict_batch(z, acts),
            biased.predict_batch(z, acts))
        np.testing.assert_array_equal(
            loaded_bias.nets["pred"].action_bias,
            biased.nets["pred"].action_bias)
        assert _param_count(loaded_bias) == ACTION_BIAS_PARAM_COUNT_32

    # Backward-compatible constructor shape validation.
    with pytest.raises(ValueError):
        ActionBiasResidualMLP([32, 64, 32], seed=0, skip_dim=32, n_actions=5)
    with pytest.raises(ValueError):
        ActionBiasResidualMLP([37, 64, 32], seed=0, skip_dim=32, n_actions=0)
    with pytest.raises((KeyError, ValueError)):
        biased.nets["pred"].load_parameters({})


def test_action_bias_default_golden_and_train_on_data_regression():
    rng = np.random.default_rng(123)
    frames = rng.random((10, 7, 32, 32), dtype=np.float32)
    actions = rng.integers(0, 5, size=(10, 6))
    shaped = np.zeros((10, 6), dtype=np.float32)
    shaped[:, 0] = 1.0
    zeros = np.zeros((10, 7, 2), dtype=np.float32)
    common = dict(pellet_xy=zeros, agent_xy=zeros, steps=6, batch=16,
                  seed=0, log_every=0, pred_residual=True, rollout_steps=3)
    h_default = _param_hash(train_on_data(frames, actions, shaped, **common))
    assert h_default == GOLDEN_ROLLOUT_V6
    h_false = _param_hash(train_on_data(
        frames, actions, shaped, action_bias=False, **common))
    assert h_false == GOLDEN_ROLLOUT_V6

    hist = []
    model = train_on_data(
        frames, actions, shaped, action_bias=True, history=hist, **common)
    h_true = _param_hash(model)
    assert h_true != h_default
    assert len(hist) == 6
    assert list(hist[0]) == [
        "step", "loss", "pred", "rew", "dec", "var", "pel", "agt", "sig",
        "roll"]
    assert all(np.isfinite(v) for h in hist for v in h.values())
    assert _param_count(model) == ACTION_BIAS_PARAM_COUNT_32
    table = model.nets["pred"].action_bias
    assert table.shape == (5, model.latent_dim)
    assert np.all(np.isfinite(table))
    assert np.any(np.abs(table) > 0.0)


def test_action_bias_backward_from_sites_exact_and_hidden_independent():
    rm = ActionBiasResidualMLP([9, 6, 4], seed=5, skip_dim=4, n_actions=5)
    rng = np.random.default_rng(8)
    z = rng.normal(size=(3, 4)).astype(np.float32)
    acts = rng.integers(0, 5, size=3)
    x = np.concatenate([z, one_hot(acts, 5)], axis=1)
    rm.action_bias[:] = rng.normal(scale=0.2, size=(5, 4)).astype(np.float32)
    h, delta, zpred = rm.forward_residual(x)
    gz = rng.normal(size=(3, 4)).astype(np.float32)
    gh = rng.normal(size=h.shape).astype(np.float32)
    gx = rm.backward_from_sites(gz, gh)
    gE = rm.g_action_bias.copy()
    expected = one_hot(acts, 5).T @ gz
    np.testing.assert_allclose(gE, expected, rtol=1e-6, atol=1e-6)
    # Hidden-site gradient does not alter the direct action-bias gradient,
    # while backward_from_sites still propagates it through the MLP.
    saved_W = rm.layers[0].gW.copy()
    rm.g_action_bias[:] = 0.0
    rm.backward_from_sites(gz, None)
    np.testing.assert_allclose(rm.g_action_bias, gE, rtol=1e-6, atol=1e-6)
    assert not np.array_equal(saved_W, rm.layers[0].gW)
    assert gx.shape == x.shape

    eps = 1e-3

    def scalar(xx):
        hh, _, zz = rm.forward_residual(xx)
        return float(np.sum(gz * zz) + np.sum(gh * hh))

    # Finite difference w.r.t E under the same fixed gradients.
    for a, d in ((0, 0), (1, 2), (4, 3)):
        orig = rm.action_bias[a, d]
        rm.action_bias[a, d] = orig + eps
        lp = scalar(x)
        rm.action_bias[a, d] = orig - eps
        lm = scalar(x)
        rm.action_bias[a, d] = orig
        num = (lp - lm) / (2 * eps)
        assert abs(float(gE[a, d]) - num) <= 2e-2 * abs(num) + 2e-3


def test_action_bias_step_and_rollout_grads_match_finite_differences(
        monkeypatch):
    model = _small_encoder_model()
    trainer = _Trainer(
        model, lr=0.0, reward_weight=0.0, dec_weight=0.0,
        variance_weight=0.0, rollout_steps=2, rollout_weight=0.7)
    trainer.ema = 1.0
    trainer.opt = _NoopOpt(trainer.opt.params)
    monkeypatch.setattr("tiny_jepa.train._clip_global_norm",
                        lambda grads, max_norm: None)
    rng = np.random.default_rng(33)
    pred = model.nets["pred"]
    enc = model.nets["enc"]
    pred.action_bias[:] = rng.normal(scale=0.12, size=(5, 4)).astype(
        np.float32)
    ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy = _make_batch()
    fa_seq = np.stack([fa, np.roll(fa, 1)], axis=1)
    fn_seq = np.stack([fn, np.roll(fn, 1, axis=0)], axis=1)

    def run_step():
        _zero_grads(model, trainer)
        return trainer.step(
            ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy,
            aux_weight=0.0, seq=(fa_seq, fn_seq))

    stats = run_step()
    assert np.isfinite(stats["loss"])
    gE = pred.g_action_bias.copy()
    assert np.all(np.abs(gE) > 0.0)
    gW_pred = [l.gW.copy() for l in pred.layers]
    gb_pred = [l.gb.copy() for l in pred.layers]
    gW_enc = [l.gW.copy() for l in enc.layers]
    assert any(np.abs(g).max() > 0.0 for g in gW_pred)
    assert any(np.abs(g).max() > 0.0 for g in gW_enc)

    eps = 1e-3

    def objective():
        return float(run_step()["loss"])

    # E receives the direct gradient from single-step MSE and the rollout
    # branch (BPTT); both are merged, so the total matches finite differences.
    for a, d in ((0, 0), (1, 2), (2, 1), (4, 3)):
        orig = pred.action_bias[a, d]
        pred.action_bias[a, d] = orig + eps
        lp = objective()
        pred.action_bias[a, d] = orig - eps
        lm = objective()
        pred.action_bias[a, d] = orig
        num = (lp - lm) / (2 * eps)
        ana = float(gE[a, d])
        assert abs(ana - num) <= 5e-2 * abs(num) + 3e-3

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
    for li, i, j in ((0, 0, 0), (1, 2, 1)):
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


def test_action_bias_action_swap_gradient_merge_matches_finite_differences(
        monkeypatch):
    # Even though the screening protocol does not enable action_swap, the
    # optional path must preserve/merge E gradients like the MLP layer grads.
    model = _small_encoder_model()
    pred = model.nets["pred"]
    rng = np.random.default_rng(44)
    pred.action_bias[:] = rng.normal(scale=0.1, size=(5, 4)).astype(np.float32)
    trainer = _Trainer(
        model, lr=0.0, reward_weight=0.0, dec_weight=0.0,
        variance_weight=0.0, pred_action_swap=True, action_swap_weight=0.2)
    trainer.ema = 1.0
    trainer.opt = _NoopOpt(trainer.opt.params)
    monkeypatch.setattr("tiny_jepa.train._clip_global_norm",
                        lambda grads, max_norm: None)
    ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy = _make_batch()

    def run_step():
        _zero_grads(model, trainer)
        return trainer.step(
            ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy,
            aux_weight=0.0, seq=None)

    stats = run_step()
    assert np.isfinite(stats["loss"])
    assert np.isfinite(stats["action_swap"])
    gE = pred.g_action_bias.copy()
    assert np.all(np.abs(gE) > 0.0)
    eps = 1e-3
    for a, d in ((0, 1), (2, 3), (4, 0)):
        orig = pred.action_bias[a, d]
        pred.action_bias[a, d] = orig + eps
        lp = float(run_step()["loss"])
        pred.action_bias[a, d] = orig - eps
        lm = float(run_step()["loss"])
        pred.action_bias[a, d] = orig
        num = (lp - lm) / (2 * eps)
        ana = float(gE[a, d])
        assert abs(ana - num) <= 5e-2 * abs(num) + 3e-3
