"""Tests for the opt-in CNN Action-Conditioned JEPA architecture.

Covers:
  * ``TinyJEPA(architecture="cnn")`` configuration, parameter counts,
    default MLP bitwise compatibility and checkpoint serialization.
  * CNN building blocks (Conv2d, GroupNorm, LayerNorm, activations,
    ActionEmbedding, ActionConditionedResidualPredictor, CNNEncoderNet)
    forward layout, kernel orientation, finite-difference gradients and the
    H/Z site split (a ``grad_h`` injection leaves the projector untouched).
  * Trainer: CNN step gradients (single-step + rollout + reward + done +
    decoder + variance) vs finite differences; Smooth-L1 helper and trainer
    gradient; SADL H-only routing with differing H/Z widths; EMA target
    clone/sync and ``pred_target`` modes.
  * ``train_on_data`` / ``train_on_env`` smoke, done target derivation from
    ``valid``, explicit ``done`` shape validation.
  * Planning (``imagine_batch``, ``plan_latent_cem``, ``LatentValue``) and
    PPO (``encoder_from_world_model``, ``ActorCritic``,
    ``ppo_loss_and_grads``, tiny ``train_ppo``) compatibility.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from tiny_jepa import SADLRegularizer, TinyJEPA, to_patches
from tiny_jepa.cnn import (
    ActionConditionedResidualPredictor,
    ActionEmbedding,
    CNNEncoderBackbone,
    CNNEncoderNet,
    Conv2d,
    GroupNorm,
    LayerNorm,
    gelu,
    gelu_backward,
    sigmoid,
    silu,
    silu_backward,
)
from tiny_jepa.envs import OrbyWorld
from tiny_jepa.model import (
    ARCH,
    CNN_ACTION_DIM,
    CNN_ENCODER_DIM,
    CNN_LATENT_DIM,
    CNN_PRED_HIDDEN,
    CNN_SUBJECTS,
    SUBJECTS,
    cnn_arch_spec,
    one_hot,
)
from tiny_jepa.nn import MLP
from tiny_jepa.planning_latent import LatentValue, plan_latent_cem
from tiny_jepa.planning_latent import imagine_batch as planner_imagine_batch
from tiny_jepa.ppo import (
    ActorCritic,
    encoder_from_world_model,
    ppo_loss_and_grads,
    train_ppo,
)
from tiny_jepa.train import (
    _Trainer,
    _done_from_valid,
    _smooth_l1_loss_and_grad,
    train_on_data,
    train_on_env,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

class _NoopOpt:
    def __init__(self, params):
        self.params = params

    def step(self):
        pass


def _argmax_entry(arr):
    return np.unravel_index(int(np.argmax(np.abs(arr))), arr.shape)


def _fd_param(func, param, idx, eps=1e-3):
    old = param[idx]
    param[idx] = np.float32(old + eps)
    lp = float(func())
    param[idx] = np.float32(old - eps)
    lm = float(func())
    param[idx] = old
    return (lp - lm) / (2.0 * eps)


def _fd_array(func, arr, idx, eps=1e-3):
    old = arr[idx]
    arr[idx] = np.float32(old + eps)
    lp = float(func())
    arr[idx] = np.float32(old - eps)
    lm = float(func())
    arr[idx] = old
    return (lp - lm) / (2.0 * eps)


def _assert_fd(ana, num, rtol=5e-2, atol=1e-3, what=""):
    assert np.isfinite(ana) and np.isfinite(num), (what, ana, num)
    assert abs(ana - num) <= rtol * abs(num) + atol, (
        f"{what}: analytic {ana} vs finite-diff {num}")


def _zero_grads(model):
    for name in model.subjects:
        for layer in model.nets[name].layers:
            layer.gW[:] = 0.0
            layer.gb[:] = 0.0


def _small_cnn_model(seed=0, latent_dim=6, encoder_dim=8, action_dim=4,
                     pred_hidden=8, n_actions=4):
    """Fast CNN model: small channels / widths, same code paths as default."""
    model = TinyJEPA(
        architecture="cnn", latent_dim=latent_dim, n_actions=n_actions,
        seed=seed, encoder_dim=encoder_dim, action_dim=action_dim,
        pred_hidden=pred_hidden)
    model.nets["enc"] = CNNEncoderNet(
        encoder_dim=encoder_dim, latent_dim=latent_dim,
        conv_channels=(8, 16, 24), groups=(4, 8, 8), seed=seed + 11)
    model.arch["enc"] = [1024, encoder_dim, latent_dim]
    model.hidden_dim = encoder_dim
    return model


def _make_cnn_batch(seed=21, B=3, n_actions=4, H=2):
    rng = np.random.default_rng(seed)
    ft = rng.random((B, 32, 32), dtype=np.float32)
    fn = rng.random((B, 32, 32), dtype=np.float32)
    fa = rng.integers(0, n_actions, size=B)
    shaped = rng.random(B).astype(np.float32)
    rft = rng.random((B, 32, 32), dtype=np.float32)
    rfa = rng.integers(0, n_actions, size=B)
    rshaped = rng.random(B).astype(np.float32)
    pxy = rng.uniform(2.0, 30.0, size=(B, 2)).astype(np.float32)
    axy = rng.uniform(2.0, 30.0, size=(B, 2)).astype(np.float32)
    done = np.zeros(B, dtype=np.float32)
    done[1::3] = 1.0
    fa_seq = rng.integers(0, n_actions, size=(B, H))
    fn_seq = rng.random((B, H, 32, 32), dtype=np.float32)
    return (ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy, done,
            (fa_seq, fn_seq))


# ---------------------------------------------------------------------------
# TinyJEPA configuration / default compatibility
# ---------------------------------------------------------------------------

def test_cnn_architecture_config_dims_and_param_count():
    model = TinyJEPA(architecture="cnn", seed=0)
    assert model.architecture == "cnn"
    assert model.latent_dim == CNN_LATENT_DIM == 128
    assert model.hidden_dim == CNN_ENCODER_DIM == 128
    assert model.encoder_dim == 128
    assert model.action_dim == CNN_ACTION_DIM == 32
    assert model.pred_hidden == CNN_PRED_HIDDEN == 256
    assert model.pred_residual is True
    assert model.action_bias is False
    assert model.capacity == "default"
    assert model.subjects == CNN_SUBJECTS
    assert list(model.nets) == list(CNN_SUBJECTS)
    assert model.arch == cnn_arch_spec()
    assert isinstance(model.nets["enc"], CNNEncoderNet)
    assert isinstance(model.nets["pred"], ActionConditionedResidualPredictor)
    for k in ("reward", "done", "dec", "pellet", "agenth"):
        assert isinstance(model.nets[k], MLP)
        assert model.nets[k].sizes == model.arch[k]
    assert model.nets["enc"].sizes == [1024, 128, 128]
    assert model.nets["pred"].sizes == [160, 256, 256, 128]
    assert model.nets["pred"].sizes[-2] == 256  # H_pred width exposed

    counts = {
        "enc": 120544, "pred": 140352, "reward": 17281, "done": 17281,
        "dec": 148608, "pellet": 16770, "agenth": 16770,
    }
    total = 0
    for name in CNN_SUBJECTS:
        n = sum(int(p.size) for p, _ in model.nets[name].params_and_grads())
        assert n == counts[name], (name, n)
        total += n
    assert total == 477606


def test_cnn_validation_and_custom_dims():
    for kwargs in (dict(architecture="cnn", capacity="expanded"),
                   dict(architecture="cnn", action_bias=True),
                   dict(architecture="bogus")):
        with pytest.raises(ValueError):
            TinyJEPA(**kwargs)
    m = TinyJEPA(architecture="cnn", latent_dim=10, encoder_dim=12,
                 action_dim=6, pred_hidden=14, n_actions=4, seed=1)
    assert m.arch == cnn_arch_spec(12, 10, 4, 6, 14)
    assert m.nets["enc"].projector_hidden == 12
    assert m.nets["enc"].sizes == [1024, 12, 10]
    assert m.nets["pred"].sizes == [16, 14, 14, 10]
    assert m.nets["pred"].sizes[-2] == 14
    assert m.pred_residual is True
    frames = np.random.default_rng(0).random((2, 32, 32), dtype=np.float32)
    h, z = m.encode_with_hidden_batch(frames)
    assert h.shape == (2, 12) and z.shape == (2, 10)
    assert m.predict_with_hidden_batch(z, [0, 1])[0].shape == (2, 14)


def test_default_mlp_architecture_is_unchanged():
    a = TinyJEPA(seed=3)
    b = TinyJEPA(seed=3, architecture="mlp")
    assert a.architecture == "mlp"
    assert a.subjects == SUBJECTS
    assert "done" not in a.nets
    assert a.arch == ARCH
    assert a.latent_dim == 32 and a.hidden_dim == 64
    assert list(a.nets) == list(SUBJECTS)
    assert not hasattr(a, "encoder_dim")
    for name in SUBJECTS:
        pa, pb = a.nets[name].parameters(), b.nets[name].parameters()
        assert sorted(pa) == sorted(pb)
        for k in pa:
            np.testing.assert_array_equal(pa[k], pb[k])
    with pytest.raises(ValueError):
        a.predict_done(np.zeros(32, dtype=np.float32), 0)


# ---------------------------------------------------------------------------
# CNN layers
# ---------------------------------------------------------------------------

def test_cnn_activations_match_finite_differences():
    assert float(silu(np.float32(0.0))) == 0.0
    assert float(gelu(np.float32(0.0))) == 0.0
    s = sigmoid(np.array([-100.0, -1.0, 0.0, 1.0, 100.0], dtype=np.float32))
    assert np.all(np.isfinite(s))
    assert s[0] < 1e-6 and s[-1] == 1.0 and s[2] == 0.5

    rng = np.random.default_rng(2)
    x = (rng.standard_normal((3, 5)) * 1.3).astype(np.float32)
    g = rng.standard_normal((3, 5)).astype(np.float32)
    for fn, bwd in ((silu, silu_backward), (gelu, gelu_backward)):
        ana = bwd(g, x)
        num = np.zeros_like(x)
        for idx in np.ndindex(x.shape):
            old = x[idx]
            x[idx] = np.float32(old + 1e-3)
            fp = float(np.sum(g * fn(x)))
            x[idx] = np.float32(old - 1e-3)
            fm = float(np.sum(g * fn(x)))
            x[idx] = old
            num[idx] = (fp - fm) / 2e-3
        np.testing.assert_allclose(ana, num, rtol=5e-2, atol=3e-3)


def test_layernorm_and_groupnorm_gradients():
    rng = np.random.default_rng(1)
    # ---- LayerNorm -----------------------------------------------------
    ln = LayerNorm(5)
    ln.W[:] = rng.uniform(0.5, 1.5, 5).astype(np.float32)
    ln.b[:] = rng.uniform(-0.2, 0.2, 5).astype(np.float32)
    x = rng.standard_normal((3, 5)).astype(np.float32)
    g = rng.standard_normal((3, 5)).astype(np.float32)
    y = ln.forward(x)
    assert y.shape == x.shape
    dx = ln.backward(g)

    def obj_ln():
        return float(np.sum(g * ln.forward(x)))

    for idx in np.ndindex(ln.gW.shape):
        _assert_fd(float(ln.gW[idx]), _fd_param(obj_ln, ln.W, idx),
                   atol=2e-3, what="ln.W")
    for idx in np.ndindex(ln.gb.shape):
        _assert_fd(float(ln.gb[idx]), _fd_param(obj_ln, ln.b, idx),
                   atol=2e-3, what="ln.b")
    i = _argmax_entry(dx)
    _assert_fd(float(dx[i]), _fd_array(obj_ln, x, i, eps=1e-3),
               atol=2e-3, what="ln.dx")

    with pytest.raises(ValueError):
        LayerNorm(5).forward(np.zeros((2, 4), dtype=np.float32))

    # ---- GroupNorm -----------------------------------------------------
    gn = GroupNorm(2, 4)
    gn.W[:] = rng.uniform(0.5, 1.5, 4).astype(np.float32)
    gn.b[:] = rng.uniform(-0.2, 0.2, 4).astype(np.float32)
    xg = rng.standard_normal((2, 4, 3, 3)).astype(np.float32)
    gg = rng.standard_normal(xg.shape).astype(np.float32)
    yg = gn.forward(xg)
    assert yg.shape == xg.shape
    dxg = gn.backward(gg)

    def obj_gn():
        return float(np.sum(gg * gn.forward(xg)))

    i = _argmax_entry(gn.gW)
    _assert_fd(float(gn.gW[i]), _fd_param(obj_gn, gn.W, i),
               atol=2e-3, what="gn.W")
    i = _argmax_entry(gn.gb)
    _assert_fd(float(gn.gb[i]), _fd_param(obj_gn, gn.b, i),
               atol=2e-3, what="gn.b")
    i = _argmax_entry(dxg)
    _assert_fd(float(dxg[i]), _fd_array(obj_gn, xg, i, eps=1e-3),
               atol=2e-3, what="gn.dx")
    with pytest.raises(ValueError):
        GroupNorm(3, 4)


def test_conv2d_geometry_and_gradients():
    # Center delta kernel keeps the pixel in place.
    conv = Conv2d(1, 1, 3, stride=1, padding=1, rng=np.random.default_rng(0))
    conv.W[:] = 0.0
    conv.b[:] = 0.0
    x = np.zeros((1, 1, 4, 4), dtype=np.float32)
    x[0, 0, 2, 2] = 1.0
    conv.W[0, 0, 1, 1] = 1.0
    y = conv.forward(x)
    assert y.shape == (1, 1, 4, 4)
    np.testing.assert_array_equal(y[0, 0], x[0, 0])

    # Cross-correlation orientation: kernel top-left reads lower-right input
    # (a flipped convolution would put the response at (1, 1) instead).
    conv.W[:] = 0.0
    conv.W[0, 0, 0, 0] = 1.0
    y = conv.forward(x)
    assert y[0, 0, 3, 3] == 1.0
    assert y[0, 0, 1, 1] == 0.0

    # Stride-2 geometry with a center delta kernel = subsampling at (2i, 2j).
    c2 = Conv2d(1, 1, 3, stride=2, padding=1,
                rng=np.random.default_rng(0))
    c2.W[:] = 0.0
    c2.b[:] = 0.0
    c2.W[0, 0, 1, 1] = 1.0
    xs = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    ys = c2.forward(xs)
    assert ys.shape == (1, 1, 2, 2)
    np.testing.assert_array_equal(ys[0, 0], xs[0, 0, ::2, ::2])

    # Finite-difference gradients for stride 1 and stride 2.
    rng = np.random.default_rng(4)
    for stride, shape in ((1, (2, 3, 4, 5)), (2, (2, 3, 6, 7))):
        layer = Conv2d(3, 2, 3, stride=stride, padding=1,
                       rng=np.random.default_rng(9))
        layer.b[:] = rng.uniform(-0.1, 0.1, 2).astype(np.float32)
        xin = rng.standard_normal(shape).astype(np.float32)
        out = layer.forward(xin)
        gout = rng.standard_normal(out.shape).astype(np.float32)
        dx = layer.backward(gout)

        def obj_conv():
            return float(np.sum(gout * layer.forward(xin)))

        i = _argmax_entry(layer.gW)
        _assert_fd(float(layer.gW[i]), _fd_param(obj_conv, layer.W, i),
                   atol=2e-3, what=f"conv{stride}.W")
        i = _argmax_entry(layer.gb)
        _assert_fd(float(layer.gb[i]), _fd_param(obj_conv, layer.b, i),
                   atol=2e-3, what=f"conv{stride}.b")
        i = _argmax_entry(dx)
        _assert_fd(float(dx[i]), _fd_array(obj_conv, xin, i, eps=1e-3),
                   atol=2e-3, what=f"conv{stride}.dx")
    with pytest.raises(ValueError):
        Conv2d(2, 2, 3).forward(np.zeros((1, 3, 4, 4), dtype=np.float32))


def test_action_embedding_and_predictor_forward():
    emb = ActionEmbedding(4, 5, rng=np.random.default_rng(3))
    a_oh = one_hot(np.array([0, 2, 3]), 4)
    e = emb.forward(a_oh)
    np.testing.assert_array_equal(e, emb.W[[0, 2, 3]])
    g = np.random.default_rng(4).standard_normal(e.shape).astype(np.float32)
    dx = emb.backward(g)
    np.testing.assert_allclose(dx, g @ emb.W.T, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(emb.gb, np.zeros(5, dtype=np.float32))
    assert emb.gW.shape == emb.W.shape
    with pytest.raises(ValueError):
        emb.forward(np.zeros((3, 3), dtype=np.float32))

    pred = ActionConditionedResidualPredictor(
        latent_dim=6, n_actions=4, action_dim=5, hidden=7, seed=3)
    rng = np.random.default_rng(5)
    z = rng.standard_normal((4, 6)).astype(np.float32)
    actions = np.arange(4)
    x = np.concatenate([z, one_hot(actions, 4)], axis=1)
    h2, delta, zp = pred.forward_residual(x)
    assert h2.shape == (4, 7) and delta.shape == (4, 6) and zp.shape == (4, 6)
    h2b, zpb = pred.forward_with_hidden(x)
    np.testing.assert_array_equal(h2, h2b)
    np.testing.assert_array_equal(zp, zpb)
    np.testing.assert_array_equal(pred.forward(x), zp)

    # Manual forward: e = W[a], SiLU chain, LayerNorm(z + delta).
    u = np.concatenate([z, pred.emb.W[actions]], axis=1)
    h1 = silu(u @ pred.lin1.W + pred.lin1.b)
    h2_ref = silu(h1 @ pred.lin2.W + pred.lin2.b)
    delta_ref = h2_ref @ pred.lin3.W + pred.lin3.b
    np.testing.assert_allclose(h2, h2_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(delta, delta_ref, rtol=1e-5, atol=1e-5)
    ln_ref = LayerNorm(6)
    np.testing.assert_allclose(zp, ln_ref.forward(z + delta_ref),
                               rtol=1e-5, atol=1e-5)
    # LayerNorm output has zero mean and unit variance per row.
    np.testing.assert_allclose(zp.mean(axis=1), 0.0, atol=1e-5)
    np.testing.assert_allclose(zp.var(axis=1), 1.0, atol=1e-3)
    # Explicit z + delta skip: delta alone is not LayerNorm-ed; zp is.
    pred.ln.W[:] = np.array([2.0] * 6, dtype=np.float32)
    pred.ln.b[:] = np.array([0.1] * 6, dtype=np.float32)
    _, delta2, zp2 = pred.forward_residual(x)
    np.testing.assert_allclose(
        zp2, pred.ln.W[None] * ln_ref.forward(z + delta2) + pred.ln.b[None],
        rtol=1e-5, atol=1e-5)

    with pytest.raises(ValueError):
        pred.forward(np.zeros((3, 9), dtype=np.float32))


def test_predictor_gradients_match_finite_differences():
    pred = ActionConditionedResidualPredictor(
        latent_dim=6, n_actions=4, action_dim=5, hidden=7, seed=3)
    rng = np.random.default_rng(6)
    z = rng.standard_normal((4, 6)).astype(np.float32)
    actions = np.arange(4)
    x = np.concatenate([z, one_hot(actions, 4)], axis=1)
    gz = rng.standard_normal((4, 6)).astype(np.float32)
    gh = rng.standard_normal((4, 7)).astype(np.float32)

    h2, _, zp = pred.forward_residual(x)
    dx = pred.backward_from_sites(gz, gh)
    assert dx.shape == x.shape
    # Action one-hot columns receive no gradient (embedding consumes them).
    np.testing.assert_array_equal(dx[:, 6:], 0.0)

    def obj():
        hh, _, zz = pred.forward_residual(x)
        return float(np.sum(gz * zz) + np.sum(gh * hh))

    # Input gradient on the z columns.
    i = np.unravel_index(
        int(np.argmax(np.abs(dx[:, :6]))), dx[:, :6].shape)
    _assert_fd(float(dx[i]), _fd_array(obj, x, i, eps=1e-3),
               atol=2e-3, what="pred.dx")
    # Parameter gradients across all layers, including grad_h at H_pred.
    checks = [
        (pred.emb, "W"), (pred.lin1, "W"), (pred.lin1, "b"),
        (pred.lin2, "W"), (pred.lin3, "W"), (pred.lin3, "b"),
        (pred.ln, "W"), (pred.ln, "b"),
    ]
    for layer, kind in checks:
        grad = getattr(layer, "gW" if kind == "W" else "gb").copy()
        param = getattr(layer, kind)
        idx = _argmax_entry(grad)
        _assert_fd(float(grad[idx]), _fd_param(obj, param, idx),
                   atol=3e-3, what=f"pred.{type(layer).__name__}.{kind}")

    # backward(gz) and backward_from_sites(gz, None) are identical.
    pred.forward_residual(x)
    dx_a = pred.backward(gz)
    pred.forward_residual(x)
    dx_b = pred.backward_from_sites(gz, None)
    np.testing.assert_array_equal(dx_a, dx_b)
    with pytest.raises(ValueError):
        pred.backward_from_sites(gz, gh[:, :3])
    with pytest.raises(ValueError):
        ActionConditionedResidualPredictor(6, 4, 5, 7, seed=0).backward(gz)
    assert pred.layers == [pred.emb, pred.lin1, pred.lin2, pred.lin3,
                           pred.ln]
    params = pred.parameters()
    assert sorted(params) == ["0.W", "0.b", "1.W", "1.b", "2.W", "2.b",
                              "3.W", "3.b", "4.W", "4.b"]


def test_cnn_encoder_layout_clone_and_gradients():
    enc = CNNEncoderNet(encoder_dim=8, latent_dim=6,
                        conv_channels=(8, 16, 24), groups=(4, 8, 8),
                        seed=5)
    rng = np.random.default_rng(7)
    frames = rng.random((3, 32, 32), dtype=np.float32)
    patches = to_patches(frames)
    h, z = enc.forward_with_hidden(patches)
    assert h.shape == (3, 8) and z.shape == (3, 6)
    np.testing.assert_array_equal(enc.forward(patches), z)
    assert len(enc.layers) == 11
    assert enc.sizes == [1024, 8, 6]
    np.testing.assert_allclose(h.mean(axis=1), 0.0, atol=1e-5)
    np.testing.assert_allclose(z.mean(axis=1), 0.0, atol=1e-5)
    np.testing.assert_allclose(z.var(axis=1), 1.0, atol=1e-3)

    # _to_nchw is the exact inverse of to_patches.
    frame0 = rng.random((32, 32), dtype=np.float32)
    nchw = CNNEncoderNet._to_nchw(to_patches(frame0[None]))
    np.testing.assert_array_equal(nchw[0, 0], frame0)

    # clone(): bitwise equal outputs, independent parameters.
    c = enc.clone()
    hc, zc = c.forward_with_hidden(patches)
    np.testing.assert_array_equal(h, hc)
    np.testing.assert_array_equal(z, zc)
    for l1, l2 in zip(enc.layers, c.layers):
        assert l1 is not l2
        np.testing.assert_array_equal(l1.W, l2.W)
        np.testing.assert_array_equal(l1.b, l2.b)
    w0_before = enc.layers[0].W.copy()
    c.layers[0].W[:] += 0.5
    c.layers[8].W[:] += 0.5
    np.testing.assert_array_equal(enc.layers[0].W, w0_before)
    h2, z2 = enc.forward_with_hidden(patches)
    np.testing.assert_array_equal(h, h2)
    np.testing.assert_array_equal(z, z2)
    c2 = enc.clone()
    np.testing.assert_array_equal(c2.layers[0].W, enc.layers[0].W)
    assert not np.array_equal(c.layers[0].W, enc.layers[0].W)

    # Non-trivial norm affine parameters, then finite-difference checks on
    # the full bundle with both grad_z and grad_h.
    for l in (enc.gn1, enc.gn2, enc.gn3, enc.ln_h, enc.ln_z):
        l.W[:] = rng.uniform(0.7, 1.3, l.W.shape).astype(np.float32)
        l.b[:] = rng.uniform(-0.1, 0.1, l.b.shape).astype(np.float32)
    gz = rng.standard_normal((3, 6)).astype(np.float32)
    gh = rng.standard_normal((3, 8)).astype(np.float32)
    h, z = enc.forward_with_hidden(patches)
    dx = enc.backward_from_sites(gz, gh)
    assert dx.shape == patches.shape

    def obj():
        hh, zz = enc.forward_with_hidden(patches)
        return float(np.sum(gz * zz) + np.sum(gh * hh))

    checks = [
        (0, "W"), (1, "W"), (1, "b"), (4, "W"), (5, "W"), (6, "W"),
        (7, "W"), (7, "b"), (8, "W"), (9, "W"), (10, "b"),
    ]
    for li, kind in checks:
        layer = enc.layers[li]
        grad = getattr(layer, "gW" if kind == "W" else "gb").copy()
        param = getattr(layer, kind)
        idx = _argmax_entry(grad)
        _assert_fd(float(grad[idx]), _fd_param(obj, param, idx),
                   rtol=5e-2, atol=8e-3,
                   what=f"enc[{li}].{type(layer).__name__}.{kind}")
    i = _argmax_entry(dx)
    _assert_fd(float(dx[i]), _fd_array(obj, patches, i, eps=1e-3),
               rtol=5e-2, atol=8e-3, what="enc.dx")

    # backward(gz) == backward_from_sites(gz, None), bitwise.
    enc.forward_with_hidden(patches)
    dx_a = enc.backward(gz)
    enc.forward_with_hidden(patches)
    dx_b = enc.backward_from_sites(gz, None)
    np.testing.assert_array_equal(dx_a, dx_b)
    with pytest.raises(ValueError):
        enc.backward_from_sites(gz, gh[:, :3])
    with pytest.raises(ValueError):
        CNNEncoderNet(encoder_dim=8, latent_dim=6,
                      conv_channels=(8, 16, 24),
                      groups=(4, 8, 8)).backward(gz)


def test_cnn_h_site_grad_h_leaves_projector_untouched():
    enc = CNNEncoderNet(encoder_dim=8, latent_dim=6,
                        conv_channels=(8, 16, 24), groups=(4, 8, 8),
                        seed=5)
    rng = np.random.default_rng(9)
    patches = to_patches(rng.random((3, 32, 32), dtype=np.float32))
    gz = rng.standard_normal((3, 6)).astype(np.float32)
    gh = rng.standard_normal((3, 8)).astype(np.float32)

    enc.forward_with_hidden(patches)
    enc.backward_from_sites(gz, None)
    base = [(l.gW.copy(), l.gb.copy()) for l in enc.layers]
    enc.forward_with_hidden(patches)
    enc.backward_from_sites(gz, gh)
    # Projector (proj1, proj2, ln_z = layers 8..10) is untouched by grad_h:
    # the H-site gradient is added after the projector backward pass.
    for li in (8, 9, 10):
        np.testing.assert_array_equal(enc.layers[li].gW, base[li][0])
        np.testing.assert_array_equal(enc.layers[li].gb, base[li][1])
    # The convolutional trunk (layers 0..7) does receive the H-site gradient.
    for li in range(8):
        changed = (not np.array_equal(enc.layers[li].gW, base[li][0])
                   or not np.array_equal(enc.layers[li].gb, base[li][1]))
        assert changed, f"trunk layer {li} was not reached by grad_h"


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

def test_cnn_trainer_validation_and_ema_target(monkeypatch):
    model = _small_cnn_model(seed=2)
    for kwargs in (dict(jepa_loss="huber"), dict(smooth_l1_beta=0.0),
                   dict(smooth_l1_beta=float("nan")),
                   dict(done_weight=-0.1), dict(pred_target="bogus"),
                   dict(sadl_weight=-0.01)):
        with pytest.raises(ValueError):
            _Trainer(model, **kwargs)

    trainer = _Trainer(model, lr=0.0, ema=0.9, reward_weight=0.0,
                       dec_weight=0.0, variance_weight=0.0, done_weight=0.0,
                       rollout_steps=0)
    assert trainer.has_done is True
    assert trainer.jepa_loss == "mse"
    assert isinstance(trainer.enc_tgt, CNNEncoderNet)
    enc = model.nets["enc"]
    tgt = trainer.enc_tgt
    assert tgt is not enc
    for l, lt in zip(enc.layers, tgt.layers):
        assert l is not lt
        np.testing.assert_array_equal(l.W, lt.W)
        np.testing.assert_array_equal(l.b, lt.b)
    # Optimizer covers every subject, including the done head.
    opt_params = [p for p, _ in trainer.opt.params]
    assert any(p is model.nets["done"].layers[0].W for p in opt_params)

    trainer.opt = _NoopOpt(trainer.opt.params)
    monkeypatch.setattr("tiny_jepa.train._clip_global_norm",
                        lambda grads, max_norm: None)
    w_before = [lt.W.copy() for lt in tgt.layers]
    for l in enc.layers:
        l.W[:] = l.W + 0.01
    ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy, done, seq = \
        _make_cnn_batch(seed=51)
    stats = trainer.step(ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy,
                         aux_weight=0.0, seq=None, done=None)
    assert np.isfinite(stats["loss"])
    assert "done" not in stats  # done=None leaves the head untrained
    for l, lt, wb in zip(enc.layers, tgt.layers, w_before):
        np.testing.assert_allclose(lt.W, 0.9 * wb + 0.1 * l.W,
                                   rtol=1e-5, atol=1e-6)
        assert not np.any(lt.gW) and not np.any(lt.gb)

    # pred_target="online_stop_grad" reads the online encoder as a constant.
    trainer_osg = _Trainer(
        model, lr=0.0, pred_target="online_stop_grad", reward_weight=0.0,
        dec_weight=0.0, variance_weight=0.0, done_weight=0.0,
        rollout_steps=0)
    for lt in trainer_osg.enc_tgt.layers:
        lt.W[:] = lt.W + 0.05
    z_online = enc.forward(to_patches(fn))
    z_tgt = trainer_osg.enc_tgt.forward(to_patches(fn))
    assert not np.allclose(z_online, z_tgt)
    np.testing.assert_array_equal(trainer_osg._predictor_target(fn),
                                  z_online)
    trainer_osg.opt = _NoopOpt(trainer_osg.opt.params)
    _zero_grads(model)
    stats = trainer_osg.step(ft, fa, fn, shaped, rft, rfa, rshaped, pxy,
                             axy, aux_weight=0.0, seq=None, done=None)
    assert np.isfinite(stats["loss"])
    assert all(not np.any(lt.gW) and not np.any(lt.gb)
               for lt in trainer_osg.enc_tgt.layers)


def test_cnn_trainer_step_gradients_match_finite_differences(monkeypatch):
    model = _small_cnn_model(seed=0)
    trainer = _Trainer(
        model, lr=0.0, ema=1.0, reward_weight=1.0, dec_weight=0.25,
        variance_weight=0.5, rollout_steps=2, rollout_weight=0.7,
        done_weight=0.6)
    trainer.opt = _NoopOpt(trainer.opt.params)
    monkeypatch.setattr("tiny_jepa.train._clip_global_norm",
                        lambda grads, max_norm: None)
    ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy, done, seq = \
        _make_cnn_batch(seed=21)
    done_target = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    def run_step():
        _zero_grads(model)
        return trainer.step(ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy,
                            aux_weight=1.0, seq=seq, done=done_target)

    stats = run_step()
    assert np.isfinite(stats["loss"])
    for key in ("pred", "rew", "dec", "var", "pel", "agt", "sig", "roll",
                "done", "done_acc"):
        assert key in stats and np.isfinite(stats[key])
    assert stats["roll"] > 0.0 and stats["done"] > 0.0
    assert 0.0 <= stats["done_acc"] <= 1.0
    assert all(not np.any(l.gW) and not np.any(l.gb)
               for l in trainer.enc_tgt.layers)

    # Manual BCE check for the done head (parameters unchanged by NoopOpt).
    h0, z0 = model.nets["enc"].forward_with_hidden(to_patches(ft))
    pa0 = np.concatenate([z0, one_hot(fa, model.n_actions)], axis=1)
    logits0 = model.nets["done"].forward(pa0).ravel().astype(np.float64)
    manual_done = float(np.mean(
        np.logaddexp(0.0, logits0) - done_target.astype(np.float64) * logits0))
    assert stats["done"] == pytest.approx(manual_done, rel=1e-5, abs=1e-6)

    enc = model.nets["enc"]
    pred = model.nets["pred"]
    checks = [
        (enc.layers[0], "W"), (enc.layers[1], "W"), (enc.layers[1], "b"),
        (enc.layers[4], "W"), (enc.layers[5], "W"), (enc.layers[6], "W"),
        (enc.layers[7], "W"), (enc.layers[7], "b"), (enc.layers[8], "W"),
        (enc.layers[9], "W"), (enc.layers[10], "b"),
        (pred.layers[0], "W"), (pred.layers[1], "W"), (pred.layers[2], "W"),
        (pred.layers[3], "W"), (pred.layers[3], "b"), (pred.layers[4], "W"),
        (model.nets["reward"].layers[0], "W"),
        (model.nets["reward"].layers[1], "b"),
        (model.nets["done"].layers[0], "W"),
        (model.nets["done"].layers[1], "b"),
        (model.nets["dec"].layers[0], "W"),
        (model.nets["pellet"].layers[0], "W"),
        (model.nets["agenth"].layers[1], "b"),
    ]
    captured = []
    for layer, kind in checks:
        grad = getattr(layer, "gW" if kind == "W" else "gb").copy()
        captured.append((layer, kind, grad))
    for layer, kind, grad in captured:
        idx = _argmax_entry(grad)
        ana = float(grad[idx])
        assert abs(ana) > 0.0, f"zero analytic grad for {type(layer).__name__}"
        num = _fd_param(lambda: run_step()["loss"], getattr(layer, kind),
                        idx, eps=1e-3)
        _assert_fd(ana, num, rtol=5e-2, atol=3e-3,
                   what=f"trainer {type(layer).__name__}.{kind}")


def test_smooth_l1_helper_and_trainer_gradient(monkeypatch):
    # Exact values on a mixed quadratic/linear vector (beta=1).
    diff = np.array([[-2.0, -0.1, 0.05, 1.5]], dtype=np.float32)
    loss, grad = _smooth_l1_loss_and_grad(diff, beta=1.0)
    assert loss == pytest.approx(0.6265625, rel=1e-6, abs=1e-7)
    np.testing.assert_allclose(
        grad, np.array([[-0.25, -0.025, 0.0125, 0.25]], dtype=np.float32),
        rtol=1e-6, atol=1e-7)

    rng = np.random.default_rng(11)
    for beta in (1.0, 0.3):
        d = (rng.standard_normal((4, 5)) * 1.5).astype(np.float32)
        lv, gv = _smooth_l1_loss_and_grad(d, beta)
        ad = np.abs(d)
        ref = float(np.mean(np.where(ad <= beta, 0.5 * d * d / beta,
                                     ad - 0.5 * beta)))
        assert lv == pytest.approx(ref, rel=1e-5, abs=1e-6)
        assert gv.shape == d.shape and gv.dtype == np.float32
        i = _argmax_entry(gv)
        old = d[i]
        eps = 1e-3
        d[i] = np.float32(old + eps)
        lp = _smooth_l1_loss_and_grad(d, beta)[0]
        d[i] = np.float32(old - eps)
        lm = _smooth_l1_loss_and_grad(d, beta)[0]
        d[i] = old
        _assert_fd(float(gv[i]), (lp - lm) / (2 * eps),
                   atol=2e-3, what="smooth_l1 helper")

    model = _small_cnn_model(seed=0)
    trainer = _Trainer(
        model, lr=0.0, ema=1.0, reward_weight=0.0, dec_weight=0.0,
        variance_weight=0.0, rollout_steps=2, rollout_weight=0.7,
        jepa_loss="smooth_l1", smooth_l1_beta=0.5)
    assert trainer.jepa_loss == "smooth_l1"
    assert trainer.smooth_l1_beta == 0.5
    trainer.opt = _NoopOpt(trainer.opt.params)
    monkeypatch.setattr("tiny_jepa.train._clip_global_norm",
                        lambda grads, max_norm: None)
    ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy, done, seq = \
        _make_cnn_batch(seed=31)

    def run_step():
        _zero_grads(model)
        return trainer.step(ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy,
                            aux_weight=0.0, seq=seq, done=None)

    stats = run_step()
    assert np.isfinite(stats["loss"]) and stats["pred"] > 0.0
    assert stats["roll"] > 0.0
    enc = model.nets["enc"]
    pred = model.nets["pred"]
    for layer, kind in ((pred.layers[1], "W"), (pred.layers[3], "W"),
                        (enc.layers[8], "W"), (enc.layers[0], "W")):
        grad = getattr(layer, "gW" if kind == "W" else "gb").copy()
        idx = _argmax_entry(grad)
        num = _fd_param(lambda: run_step()["loss"], getattr(layer, kind),
                        idx, eps=1e-3)
        _assert_fd(float(grad[idx]), num, rtol=5e-2, atol=3e-3,
                   what=f"smooth_l1 trainer {type(layer).__name__}.{kind}")


class _FakeSADL:
    """Constant SADL supply with an explicit per-sample grad_h."""

    def __init__(self, grad_h):
        self.grad_h = grad_h
        self.calls = []

    def loss_and_grad(self, h, z):
        self.calls.append((h.shape, z.shape))
        return 1.0, self.grad_h.copy(), {
            "sadl_loss": 1.0, "sadl_gap": 1.0, "bridge_active": 1.0,
            "h_effective_rank": float(h.shape[1]),
            "z_effective_rank": float(z.shape[1]),
            "active_supply": "excitation"}


def test_cnn_trainer_sadl_routes_gradient_only_to_h(monkeypatch):
    model = _small_cnn_model(seed=0, latent_dim=6, encoder_dim=8)
    trainer = _Trainer(model, lr=0.0, ema=1.0, sadl_weight=0.5,
                       reward_weight=1.0, dec_weight=0.0, variance_weight=0.0,
                       done_weight=0.0)
    assert isinstance(trainer.sadl, SADLRegularizer)
    trainer.opt = _NoopOpt(trainer.opt.params)
    monkeypatch.setattr("tiny_jepa.train._clip_global_norm",
                        lambda grads, max_norm: None)
    ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy, done, seq = \
        _make_cnn_batch(seed=41)
    gh = np.random.default_rng(1).standard_normal((3, 8)).astype(np.float32)
    fake = _FakeSADL(gh)

    def run(sadl):
        trainer.sadl = sadl
        _zero_grads(model)
        stats = trainer.step(ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy,
                             aux_weight=0.0, seq=None, done=None)
        grads = {name: [(l.gW.copy(), l.gb.copy())
                        for l in model.nets[name].layers]
                 for name in model.subjects}
        return stats, grads

    stats_h, grads_h = run(fake)
    assert fake.calls == [((3, 8), (3, 6))]
    assert stats_h["sadl"] == pytest.approx(1.0)
    assert stats_h["sadl_gap"] == pytest.approx(1.0)
    assert stats_h["h_effective_rank"] == 8.0
    assert stats_h["z_effective_rank"] == 6.0
    assert stats_h["sadl_uses_excitation"] == 1.0
    stats_0, grads_0 = run(None)
    assert "sadl" not in stats_0
    assert stats_h["loss"] == pytest.approx(stats_0["loss"] + 0.5,
                                            rel=1e-5, abs=1e-6)
    enc_changed = []
    for name in model.subjects:
        for i, ((w1, b1), (w0, b0)) in enumerate(zip(grads_h[name],
                                                     grads_0[name])):
            same = np.array_equal(w1, w0) and np.array_equal(b1, b0)
            if name == "enc" and i <= 7:
                if not same:
                    enc_changed.append(i)
                # Trunk gradients changed (or at least some of them).
            else:
                assert same, f"{name} layer {i} changed under H-only SADL"
    # H-site supply leaves the projector (8..10) and every other net equal.
    assert enc_changed, "grad_h never reached the convolutional trunk"


def test_cnn_trainer_sadl_and_sigreg_finite_with_differing_dims():
    model = _small_cnn_model(seed=1, latent_dim=6, encoder_dim=8)
    trainer = _Trainer(
        model, lr=1e-3, ema=0.99, sigreg_weight=0.03, sadl_weight=0.01,
        rollout_steps=2, reward_weight=1.0, dec_weight=0.1,
        variance_weight=0.5, done_weight=0.5)
    assert isinstance(trainer.sadl, SADLRegularizer)
    assert trainer.sigreg.dim == 6  # demand acts on Z (latent_dim)
    ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy, done, seq = \
        _make_cnn_batch(seed=42, B=4)
    stats = trainer.step(ft, fa, fn, shaped, rft, rfa, rshaped, pxy, axy,
                         aux_weight=1.0, seq=seq, done=done)
    for key in ("loss", "sadl", "sadl_gap", "q", "k", "k_exc", "k_tr",
                "h_effective_rank", "z_effective_rank", "bridge_active",
                "sadl_uses_excitation", "done", "done_acc", "roll"):
        assert key in stats, key
        assert np.isfinite(stats[key]), key
    for name in model.subjects:
        for p, _ in model.nets[name].params_and_grads():
            assert np.all(np.isfinite(p)), name
    # EMA target moved (ema=0.99) while online encoder was updated.
    assert not np.array_equal(model.nets["enc"].layers[0].W,
                              trainer.enc_tgt.layers[0].W)


# ---------------------------------------------------------------------------
# Checkpoint persistence
# ---------------------------------------------------------------------------

def test_cnn_checkpoint_save_load_and_config_keys(tmp_path):
    model = TinyJEPA(architecture="cnn", latent_dim=10, encoder_dim=12,
                     action_dim=6, pred_hidden=14, n_actions=4, seed=3)
    path = str(tmp_path / "cnn.npz")
    model.save(path)
    data = np.load(path, allow_pickle=True)
    cfg = json.loads(str(data["config"]))
    assert cfg["architecture"] == "cnn"
    assert cfg["encoder_dim"] == 12
    assert cfg["action_dim"] == 6
    assert cfg["pred_hidden"] == 14
    assert cfg["latent_dim"] == 10 and cfg["n_actions"] == 4
    assert cfg["subjects"] == list(CNN_SUBJECTS)
    assert cfg["pred_residual"] is True
    assert "capacity" not in cfg and "action_bias" not in cfg
    assert "enc.0.W" in data.files and "done.0.W" in data.files
    assert "pred.4.W" in data.files

    loaded = TinyJEPA.load(path)
    assert loaded.architecture == "cnn"
    assert (loaded.encoder_dim, loaded.action_dim, loaded.pred_hidden) == \
        (12, 6, 14)
    assert loaded.latent_dim == 10 and loaded.n_actions == 4
    assert loaded.subjects == CNN_SUBJECTS
    assert isinstance(loaded.nets["enc"], CNNEncoderNet)
    assert isinstance(loaded.nets["pred"], ActionConditionedResidualPredictor)

    rng = np.random.default_rng(12)
    frames = rng.random((2, 32, 32), dtype=np.float32)
    actions = np.array([0, 2])
    h0, z0 = model.encode_with_hidden_batch(frames)
    h1, z1 = loaded.encode_with_hidden_batch(frames)
    np.testing.assert_array_equal(h0, h1)
    np.testing.assert_array_equal(z0, z1)
    np.testing.assert_allclose(model.encode(frames[0]), z0[0],
                               rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(model.encode_batch(frames), z0)
    np.testing.assert_array_equal(model.predict_batch(z0, actions),
                                  loaded.predict_batch(z1, actions))
    np.testing.assert_array_equal(
        model.predict_with_hidden_batch(z0, actions)[0],
        loaded.predict_with_hidden_batch(z1, actions)[0])
    np.testing.assert_array_equal(
        model.predict_with_residual_batch(z0, actions)[1],
        loaded.predict_with_residual_batch(z1, actions)[1])
    assert model.predict_reward(z0[0], 1) == loaded.predict_reward(z1[0], 1)
    assert model.predict_done(z0[0], 1) == loaded.predict_done(z1[0], 1)
    np.testing.assert_array_equal(model.decode(z0[0]), loaded.decode(z1[0]))
    np.testing.assert_array_equal(model.perceive_pellet(frames[0]),
                                  loaded.perceive_pellet(frames[0]))
    np.testing.assert_array_equal(model.perceive_agent(frames[0]),
                                  loaded.perceive_agent(frames[0]))
    np.testing.assert_array_equal(model.imagine(z0[0], [1, 2]),
                                  loaded.imagine(z1[0], [1, 2]))


def test_default_mlp_checkpoint_format_and_legacy_load(tmp_path):
    m = TinyJEPA(seed=4)
    path = str(tmp_path / "mlp.npz")
    m.save(path)
    data = np.load(path, allow_pickle=True)
    cfg = json.loads(str(data["config"]))
    assert set(cfg) == {"latent_dim", "n_actions", "arch", "subjects",
                        "pred_residual"}
    assert cfg["subjects"] == list(SUBJECTS)
    assert "architecture" not in cfg
    assert not any(k.startswith("done.") for k in data.files)
    loaded = TinyJEPA.load(path)
    assert loaded.architecture == "mlp"
    assert loaded.subjects == SUBJECTS
    assert "done" not in loaded.nets

    # A shipped MLP checkpoint still loads as the original architecture.
    legacy_path = (Path(__file__).resolve().parents[1] / "tiny_jepa"
                   / "checkpoints" / "orby_v1.npz")
    legacy = TinyJEPA.load(str(legacy_path))
    assert legacy.architecture == "mlp"
    assert legacy.latent_dim == 32 and legacy.hidden_dim == 64
    assert legacy.n_actions == 5
    assert legacy.subjects == SUBJECTS
    with pytest.raises(ValueError):
        legacy.predict_done(np.zeros(32, dtype=np.float32), 0)


# ---------------------------------------------------------------------------
# train_on_data / train_on_env
# ---------------------------------------------------------------------------

def test_done_from_valid_markers_and_validation():
    valid = np.array([[1, 1, 0, 0],
                      [1, 1, 1, 1],
                      [1, 1, 1, 0],
                      [0, 0, 0, 0]], dtype=bool)
    done = _done_from_valid(valid)
    expected = np.array([[0, 1, 0, 0],
                         [0, 0, 0, 0],
                         [0, 0, 1, 0],
                         [0, 0, 0, 0]], dtype=np.float32)
    assert done.shape == valid.shape and done.dtype == np.float32
    np.testing.assert_array_equal(done, expected)
    # Single-column windows never mark a terminal transition.
    np.testing.assert_array_equal(
        _done_from_valid(np.array([[1]], dtype=bool)),
        np.zeros((1, 1), dtype=np.float32))
    with pytest.raises(ValueError):
        _done_from_valid(np.array([1, 0, 1]))

    rng = np.random.default_rng(0)
    N, T = 4, 3
    frames = rng.random((N, T + 1, 32, 32), dtype=np.float32)
    actions = rng.integers(0, 4, size=(N, T))
    shaped = rng.random((N, T), dtype=np.float32)
    pxy = np.zeros((N, T + 1, 2), dtype=np.float32)
    axy = np.zeros((N, T + 1, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        train_on_data(frames, actions, shaped, pxy, axy, steps=1,
                      architecture="bogus")
    with pytest.raises(ValueError):
        train_on_data(frames, actions, shaped, pxy, axy, steps=1,
                      architecture="cnn", done=np.zeros((N, T + 1),
                                                         np.float32))
    with pytest.raises(ValueError):
        train_on_data(frames, actions, shaped, pxy, axy, steps=1,
                      architecture="cnn",
                      valid=np.ones((N, T + 1), dtype=bool))
    with pytest.raises(ValueError):
        train_on_env(lambda seed: OrbyWorld(seed=seed), steps=1,
                     architecture="bogus")


def test_cnn_train_on_data_smoke_done_head_and_history():
    rng = np.random.default_rng(13)
    N, T = 8, 5
    frames = rng.random((N, T + 1, 32, 32), dtype=np.float32)
    actions = rng.integers(0, 4, size=(N, T))
    shaped = rng.random((N, T), dtype=np.float32)
    pxy = rng.uniform(1, 31, size=(N, T + 1, 2)).astype(np.float32)
    axy = rng.uniform(1, 31, size=(N, T + 1, 2)).astype(np.float32)
    valid = np.zeros((N, T), dtype=bool)
    valid[:, :4] = True
    valid[1, :] = True
    hist = []
    model = train_on_data(
        frames, actions, shaped, pxy, axy, valid=valid, steps=3, batch=4,
        rollout_steps=2, sigreg_weight=0.01, sadl_weight=0.005,
        jepa_loss="smooth_l1", smooth_l1_beta=0.5, architecture="cnn",
        latent_dim=6, encoder_dim=8, action_dim=4, pred_hidden=8,
        n_actions=4, log_every=0, seed=0, history=hist)
    assert len(hist) == 3
    assert model.architecture == "cnn"
    assert model.latent_dim == 6 and model.hidden_dim == 8
    assert model.nets["enc"].sizes == [1024, 8, 6]
    assert "done" in model.nets
    required = ("step", "loss", "pred", "rew", "dec", "var", "pel", "agt",
                "sig", "roll", "done", "done_acc", "sadl", "sadl_gap",
                "h_effective_rank", "z_effective_rank", "bridge_active")
    for row in hist:
        for key in required:
            assert key in row, key
            assert np.isfinite(row[key]), (key, row[key])
    h, z = model.encode_with_hidden_batch(frames[:2, 0])
    assert h.shape == (2, 8) and z.shape == (2, 6)
    p_done = model.predict_done(z[0], 0)
    assert 0.0 <= p_done <= 1.0

    # Explicit done targets override valid-derived markers.
    explicit_done = np.zeros((N, T), dtype=np.float32)
    hist2 = []
    model2 = train_on_data(
        frames, actions, shaped, pxy, axy, valid=valid, done=explicit_done,
        steps=2, batch=4, rollout_steps=0, architecture="cnn",
        latent_dim=6, encoder_dim=8, action_dim=4, pred_hidden=8,
        n_actions=4, log_every=0, seed=0, history=hist2)
    assert len(hist2) == 2
    assert all(np.isfinite(r["done"]) for r in hist2)


def test_cnn_train_on_env_smoke():
    hist = []
    model = train_on_env(
        lambda seed: OrbyWorld(seed=seed), steps=2, batch=4, ep_len=4,
        log_every=0, architecture="cnn", latent_dim=6, encoder_dim=8,
        action_dim=4, pred_hidden=8, n_actions=5, rollout_steps=2,
        history=hist)
    assert len(hist) == 2
    assert model.architecture == "cnn"
    assert model.n_actions == 5
    for row in hist:
        for key in ("loss", "pred", "rew", "done", "done_acc", "roll"):
            assert key in row and np.isfinite(row[key])


# ---------------------------------------------------------------------------
# Planning and PPO compatibility
# ---------------------------------------------------------------------------

def test_cnn_planning_interfaces_and_value_head(tmp_path):
    model = _small_cnn_model(seed=4, latent_dim=10, encoder_dim=12,
                             action_dim=6, pred_hidden=9, n_actions=4)
    rng = np.random.default_rng(14)
    frames = rng.random((3, 32, 32), dtype=np.float32)
    actions = np.array([0, 1, 2])
    h, z = model.encode_with_hidden_batch(frames)
    assert h.shape == (3, 12) and z.shape == (3, 10)
    np.testing.assert_array_equal(model.encode_batch(frames), z)
    np.testing.assert_allclose(model.encode(frames[0]), z[0],
                               rtol=1e-5, atol=1e-6)
    h1, z1 = model.encode_with_hidden(frames[0])
    np.testing.assert_allclose(h1, h[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(z1, z[0], rtol=1e-5, atol=1e-6)

    zp_batch = model.predict_batch(z, actions)
    assert zp_batch.shape == (3, 10)
    np.testing.assert_allclose(model.predict_batch(z[0], actions[0]),
                               zp_batch[0], rtol=1e-5, atol=1e-6)
    hpred, zpred = model.predict_with_hidden_batch(z, actions)
    assert hpred.shape == (3, 9)
    np.testing.assert_array_equal(zpred, zp_batch)
    hpred2, delta, zp_res = model.predict_with_residual_batch(z, actions)
    np.testing.assert_array_equal(hpred2, hpred)
    np.testing.assert_array_equal(zp_res, zp_batch)
    ln_ref = LayerNorm(10)
    np.testing.assert_allclose(zp_res, ln_ref.forward(z + delta),
                               rtol=1e-5, atol=1e-5)
    # Single-latent prediction equals the batch row (up to BLAS batching).
    np.testing.assert_allclose(
        model.predict_batch(z[0:1], actions[0:1])[0], zp_batch[0],
        rtol=1e-5, atol=1e-6)
    # Actions out of range are rejected.
    with pytest.raises(ValueError):
        model.predict_batch(z, np.array([0, 1, 4]))
    with pytest.raises(ValueError):
        model.predict_with_residual_batch(z[:, :5], actions)

    # Imagination: TinyJEPA.imagine_batch == planning_latent.imagine_batch.
    seqs = np.array([[1, 2], [0, 3], [2, 2]])
    traj = model.imagine_batch(z[0], seqs)
    assert traj.shape == (3, 2, 10)
    np.testing.assert_array_equal(traj,
                                  planner_imagine_batch(model, z[0], seqs))
    traj_h, hidden = model.imagine_batch(z[0], seqs, return_hidden=True)
    np.testing.assert_array_equal(traj_h, traj)
    assert hidden.shape == (3, 2, 9)
    np.testing.assert_allclose(model.imagine(z[0], [1, 2]), traj[0],
                               rtol=1e-5, atol=1e-6)

    # Decoder and perception heads.
    img = model.decode(z[0])
    assert img.shape == (32, 32) and img.min() >= 0.0 and img.max() <= 1.0
    assert model.perceive_pellet(frames[0]).shape == (2,)
    assert model.perceive_agent(frames[0]).shape == (2,)
    assert len(model.dream(frames[0], [1, 2])) == 2
    assert np.isfinite(model.predict_reward(z[0], 1))
    assert 0.0 <= model.predict_done(z[0], 1) <= 1.0

    # LatentValue fits on CNN Z latents, saves/loads, and plans in latent space.
    Z = np.asarray(rng.standard_normal((24, 10)), dtype=np.float32)
    y = Z[:, 0] + 0.1 * Z[:, 1]
    vh = LatentValue(latent_dim=10, hidden=8, seed=0).fit(
        Z, y, steps=15, batch=8, lr=1e-2)
    assert np.isfinite(vh.predict(Z).astype(np.float64)).all()
    vpath = str(tmp_path / "vh.npz")
    vh.save(vpath)
    vh2 = LatentValue.load(vpath)
    np.testing.assert_array_equal(vh.predict(Z[:2]), vh2.predict(Z[:2]))

    for kwargs in (dict(z_goal=z[1]), dict(value_head=vh),
                   dict(use_reward_head=True)):
        action, info = plan_latent_cem(
            model, frames[0], horizon=2, n_samples=6, n_elite=2, n_iters=1,
            seed=0, return_info=True, **kwargs)
        assert 0 <= action < 4
        assert isinstance(info, dict)
    action = plan_latent_cem(model, frames[0], value_head=vh, horizon=2,
                             n_samples=6, n_elite=2, n_iters=1, seed=0)
    assert isinstance(action, int) and 0 <= action < 4
    # Deterministic given seed.
    assert action == plan_latent_cem(model, frames[0], value_head=vh,
                                     horizon=2, n_samples=6, n_elite=2,
                                     n_iters=1, seed=0)


def test_cnn_ppo_encoder_actor_critic_and_tiny_training():
    model = _small_cnn_model(seed=6, latent_dim=10, encoder_dim=12,
                             action_dim=6, pred_hidden=9, n_actions=4)
    enc = encoder_from_world_model(model)
    assert isinstance(enc, CNNEncoderBackbone)
    assert enc is not model.nets["enc"]
    assert set(enc.parameters()) == {
        f"{i}.{kind}" for i in range(8) for kind in ("W", "b")}
    for k, v in enc.parameters().items():
        np.testing.assert_array_equal(
            v, model.nets["enc"].parameters()[k])

    rng = np.random.default_rng(15)
    frames = rng.random((4, 32, 32), dtype=np.float32)
    ac = ActorCritic(enc, n_actions=4, hidden=8, seed=0)
    assert ac.latent_dim == 12  # H, not the 10-d JEPA projector Z
    actions, logp, values = ac.act(frames, rng=np.random.default_rng(0))
    assert actions.shape == (4,) and logp.shape == (4,)
    assert values.shape == (4,)
    det_actions, _, _ = ac.act(frames, deterministic=True)
    np.testing.assert_array_equal(
        det_actions, np.argmax(ac.forward(frames)[0], axis=1))
    returns = values + 0.1
    stats = ppo_loss_and_grads(ac, frames, actions, logp,
                               advantages=returns - values, returns=returns,
                               clip=0.2, vf_coef=0.5, ent_coef=0.01)
    for key in ("loss", "pg_loss", "v_loss", "entropy", "clip_frac",
                "ratio_mean"):
        assert key in stats and np.isfinite(stats[key])
    enc_grads = [g for _, g in enc.params_and_grads()]
    assert any(float(np.abs(g).max()) > 0.0 for g in enc_grads)
    assert all(np.all(np.isfinite(g)) for g in enc_grads)

    # Tiny end-to-end train_ppo smoke with the CNN encoder.
    enc2 = encoder_from_world_model(model)
    hist = {}
    out = train_ppo(
        enc2, seed=0, steps=4, n_envs=2, rollout=2, epochs=1, minibatch=4,
        eval_every_updates=1, eval_episodes=2, head_hidden=8, max_steps=10,
        random_layouts=False, curriculum=False, layout_ids=[0, 1],
        eval_layouts=[90, 91], history=hist)
    assert out["n_updates"] == 1 and out["global_steps"] == 4
    assert len(hist["train"]) == 1
    assert len(hist["eval"]) == 1
    assert out["final_eval"] is not None
    assert out["actor_critic"].latent_dim == 12
    for layer in enc2.layers:
        assert np.all(np.isfinite(layer.W)) and np.all(np.isfinite(layer.b))
