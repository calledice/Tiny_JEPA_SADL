"""Tests for the explicit H/Z encoder interface and the SADL bridge."""

import math
import os

import numpy as np
import pytest

from tiny_jepa import (
    OrbyWorld,
    SADLRegularizer,
    TinyJEPA,
    canonical_capacity,
    effective_rank,
    relative_excitation_capacity,
)
from tiny_jepa.nn import MLP
from tiny_jepa.sadl import _canonical_capacity_and_grad, _excitation_capacity_and_grad
from tiny_jepa.sigreg import SIGReg
from tiny_jepa.train import train_on_data


def _checkpoint():
    return os.path.join(
        os.path.dirname(__file__), "..", "tiny_jepa", "checkpoints",
        "orby_v1.npz")


# ---------------------------------------------------------------------------
# H / Z interface and legacy compatibility
# ---------------------------------------------------------------------------

def test_hidden_and_output_sites_match_original_encode(tmp_path):
    model = TinyJEPA.load(_checkpoint())
    frames = np.stack([OrbyWorld(seed=i).render() for i in range(4)])
    h, z = model.encode_with_hidden_batch(frames)
    assert h.shape == (4, model.hidden_dim)
    assert model.hidden_dim == 64
    assert z.shape == (4, model.latent_dim)
    np.testing.assert_array_equal(z, model.encode_batch(frames))
    # Single-frame and batched forward passes differ only by BLAS rounding.
    np.testing.assert_allclose(z[0], model.encode(frames[0]),
                               rtol=1e-6, atol=1e-6)
    h1, z1 = model.encode_with_hidden(frames[0])
    np.testing.assert_allclose(h1, h[0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(z1, z[0], rtol=1e-6, atol=1e-6)

    # Checkpoint format carries no new state: save/load is bitwise identical.
    path = str(tmp_path / "model.npz")
    model.save(path)
    reloaded = TinyJEPA.load(path)
    h2, z2 = reloaded.encode_with_hidden_batch(frames)
    np.testing.assert_array_equal(h2, h)
    np.testing.assert_array_equal(z2, z)


@pytest.mark.parametrize("sizes", [[6, 9, 4], [6, 7, 3], [5, 8, 6, 3]])
def test_forward_with_hidden_and_backward_from_sites_match_legacy(sizes):
    rng = np.random.default_rng(4)
    mlp = MLP(sizes, seed=2)
    x = rng.normal(size=(5, sizes[0])).astype(np.float32)
    grad = rng.normal(size=(5, sizes[-1])).astype(np.float32)
    y = mlp.forward(x)
    mlp.backward(grad)
    old = [(layer.gW.copy(), layer.gb.copy()) for layer in mlp.layers]
    gx_ref = mlp.backward(grad).copy()

    h, y2 = mlp.forward_with_hidden(x)
    assert h.shape == (5, sizes[-2])
    np.testing.assert_array_equal(y, y2)
    # H is the post-ReLU activation of the final hidden layer.
    cur = x.astype(np.float32)
    for layer in mlp.layers[:-1]:
        cur = np.maximum(layer.forward(cur), 0.0)
    np.testing.assert_array_equal(h, cur)

    float_grad = grad.copy()
    mlp.forward_with_hidden(x)
    gx = mlp.backward_from_sites(grad)
    new = [(layer.gW.copy(), layer.gb.copy()) for layer in mlp.layers]
    for (ow, ob), (nw, nb) in zip(old, new):
        np.testing.assert_array_equal(ow, nw)
        np.testing.assert_array_equal(ob, nb)
    np.testing.assert_array_equal(gx, gx_ref)

    # No hidden-site gradient: same as legacy backward in a fresh call.
    mlp.forward(x)
    gx_ref2 = mlp.backward(float_grad)
    mlp.forward_with_hidden(x)
    gx_sites = mlp.backward_from_sites(float_grad)
    np.testing.assert_array_equal(gx_ref2, gx_sites)


@pytest.mark.parametrize("sizes", [[6, 9, 4], [5, 8, 6, 3]])
def test_backward_from_sites_injects_grad_h_only_into_encoder_layers(sizes):
    rng = np.random.default_rng(11)
    mlp = MLP(sizes, seed=3)
    x = rng.normal(size=(5, sizes[0])).astype(np.float32)
    grad_z = rng.normal(size=(5, sizes[-1])).astype(np.float32)
    grad_h = rng.normal(size=(5, sizes[-2])).astype(np.float32)

    mlp.forward_with_hidden(x)
    gx = mlp.backward_from_sites(grad_z, grad_h)
    last_gw = mlp.layers[-1].gW.copy()
    last_gb = mlp.layers[-1].gb.copy()
    lower_with_h = [(l.gW.copy(), l.gb.copy()) for l in mlp.layers[:-1]]

    # The projector (last layer) must see only grad_z, never grad_h.
    mlp.forward_with_hidden(x)
    mlp.backward_from_sites(grad_z, None)
    np.testing.assert_array_equal(last_gw, mlp.layers[-1].gW)
    np.testing.assert_array_equal(last_gb, mlp.layers[-1].gb)
    lower_no_h = [(l.gW.copy(), l.gb.copy()) for l in mlp.layers[:-1]]
    assert any(not np.array_equal(a[0], b[0])
               for a, b in zip(lower_with_h, lower_no_h))

    # The input gradient equals finite differences of
    #   f(x) = <grad_z, Z(x)> + <grad_h, H(x)>.
    def scalar(xx):
        hh, zz = mlp.forward_with_hidden(xx)
        return float(np.sum(grad_z * zz) + np.sum(grad_h * hh))

    eps = 1e-3
    num = np.zeros_like(x, dtype=np.float64)
    for idx in np.ndindex(x.shape):
        xp = x.astype(np.float64).copy(); xp[idx] += eps
        xm = x.astype(np.float64).copy(); xm[idx] -= eps
        num[idx] = (scalar(xp) - scalar(xm)) / (2.0 * eps)
    np.testing.assert_allclose(gx, num, atol=2e-3, rtol=2e-3)


# ---------------------------------------------------------------------------
# SADL formulas and gradients
# ---------------------------------------------------------------------------

def _direct_excitation(values, snr, eps, normalization):
    u = np.asarray(values, dtype=np.float64)
    n, d = u.shape
    centered = u - u.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / n
    energy = max(float(np.mean(u * u)), eps)
    _, logdet = np.linalg.slogdet(
        np.eye(d) + snr * cov / energy)
    if normalization == "paper":
        m = min(d, n - 1)
        denom = m * math.log1p(snr * d / m)
    else:
        denom = d * math.log1p(snr)
    return float(np.clip(logdet / denom, 0.0, 1.0))


def _direct_canonical(h, z, ridge, snr, eps, normalization):
    h = np.asarray(h, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    n, dh = h.shape
    dz = z.shape[1]
    hc = h - h.mean(axis=0, keepdims=True)
    zc = z - z.mean(axis=0, keepdims=True)
    cov_h = hc.T @ hc / n
    cov_z = zc.T @ zc / n
    cov_hz = hc.T @ zc / n
    tau_h = max(np.trace(cov_h) / dh, eps)
    tau_z = max(np.trace(cov_z) / dz, eps)
    a_h = cov_h + ridge * tau_h * np.eye(dh)
    a_z = cov_z + ridge * tau_z * np.eye(dz)

    def inv_sqrt(a):
        w, v = np.linalg.eigh(a)
        return (v * (w ** -0.5)) @ v.T

    k = inv_sqrt(a_h) @ cov_hz @ inv_sqrt(a_z)
    s = np.linalg.svd(k, compute_uv=False)
    logdet = float(np.sum(np.log1p(snr * s * s)))
    if normalization == "paper":
        m = min(dh, dz, n - 1)
    else:
        m = min(dh, dz)
    return float(np.clip(logdet / (m * math.log1p(snr)), 0.0, 1.0))


def _fd_grad(loss_of_h, h, eps=1e-6):
    h = np.asarray(h, dtype=np.float64)
    g = np.zeros_like(h)
    for idx in np.ndindex(h.shape):
        hp = h.copy(); hp[idx] += eps
        hm = h.copy(); hm[idx] -= eps
        g[idx] = (loss_of_h(hp) - loss_of_h(hm)) / (2.0 * eps)
    return g


def test_capacity_formulas_match_direct_reference():
    rng = np.random.default_rng(3)
    for n, dh, dz in ((12, 5, 3), (7, 3, 5), (6, 6, 4), (6, 4, 3)):
        h = rng.normal(size=(n, dh)) * 0.8 + 0.5
        z = rng.normal(size=(n, dz))
        for normalization in ("paper", "official_code"):
            got_exc = relative_excitation_capacity(
                h, snr=9.0, eps=1e-6, normalization=normalization)
            ref_exc = _direct_excitation(h, 9.0, 1e-6, normalization)
            assert got_exc == pytest.approx(ref_exc, abs=1e-10)
            got_tr = canonical_capacity(
                h, z, ridge=1e-2, snr=9.0, eps=1e-6,
                normalization=normalization)
            ref_tr = _direct_canonical(
                h, z, 1e-2, 9.0, 1e-6, normalization)
            assert got_tr == pytest.approx(ref_tr, abs=1e-10)
            assert 0.0 <= got_exc <= 1.0
            assert 0.0 <= got_tr <= 1.0


def test_capacity_normalizations_coincide_when_batch_supports_all_modes():
    rng = np.random.default_rng(5)
    h = rng.normal(size=(40, 8))
    z = rng.normal(size=(40, 5))
    assert relative_excitation_capacity(
        h, normalization="paper") == pytest.approx(
            relative_excitation_capacity(h, normalization="official_code"),
            abs=1e-12)
    assert canonical_capacity(
        h, z, ridge=1e-2, normalization="paper") == pytest.approx(
            canonical_capacity(h, z, ridge=1e-2,
                               normalization="official_code"),
            abs=1e-12)
    # For N - 1 < d the paper normalizes by the supported modes and differs.
    small_h = h[:4, :8]
    assert abs(relative_excitation_capacity(small_h, normalization="paper")
               - relative_excitation_capacity(
                   small_h, normalization="official_code")) > 1e-3


def _probe_points():
    """(name, expected_branch, h, z, ridge, snr, eps, normalization)."""
    rng = np.random.default_rng(21)
    points = []
    n = 10
    for normalization in ("paper", "official_code"):
        for dh, dz in ((4, 3), (3, 4)):
            z_healthy = rng.normal(size=(n, dz))
            # Excitation-limited: H is dominated by a shared mean.
            h_mean = 2.0 + 0.08 * rng.normal(size=(n, dh))
            points.append((f"exc-{dh}x{dz}-{normalization}", "excitation",
                           h_mean, z_healthy, 1e-2, 9.0, 1e-6,
                           normalization))
            # Transmission-limited: healthy H, independent Z.
            h_healthy = rng.normal(size=(n, dh))
            z_indep = rng.normal(size=(n, dz))
            points.append((f"canon-{dh}x{dz}-{normalization}", "canonical",
                           h_healthy, z_indep, 1e-2, 9.0, 1e-6,
                           normalization))
    return points


@pytest.mark.parametrize("normalization", ["paper", "official_code"])
@pytest.mark.parametrize("n,dh,dz", [(4, 6, 4), (4, 4, 6), (5, 7, 4)])
def test_small_batch_capacity_gradients_match_finite_differences(
        n, dh, dz, normalization):
    """N - 1 < max(d_H, d_Z): paper and official-code denominators differ."""
    rng = np.random.default_rng(31 + n + dh + dz)
    h = rng.normal(size=(n, dh))
    z = rng.normal(size=(n, dz))

    def exc(hh):
        return _excitation_capacity_and_grad(
            hh, 9.0, 1e-6, normalization=normalization)[0]

    def tr(hh):
        return _canonical_capacity_and_grad(
            hh, z, 1e-2, 9.0, 1e-6, normalization=normalization)[0]

    for fn, with_grad in (
        (lambda hh: _excitation_capacity_and_grad(
            hh, 9.0, 1e-6, normalization=normalization), exc),
        (lambda hh: _canonical_capacity_and_grad(
            hh, z, 1e-2, 9.0, 1e-6, normalization=normalization), tr),
    ):
        cap, grad = fn(h)[:2]
        assert 0.0 < cap < 1.0
        numerical = _fd_grad(with_grad, h)
        scale = max(1e-3, float(np.max(np.abs(numerical))))
        assert float(np.max(np.abs(grad))) > 1e-6
        np.testing.assert_allclose(grad, numerical, atol=2e-4 * scale,
                                   rtol=2e-3)


@pytest.mark.parametrize("point", _probe_points(),
                         ids=lambda p: p[0])
def test_sadl_gradient_matches_finite_differences_all_branches(point):
    name, expected_branch, h, z, ridge, snr, eps, normalization = point
    sadl = SADLRegularizer(
        SIGReg(z.shape[1], m=16, seed=0), ridge=ridge, snr=snr, eps=eps,
        capacity_normalization=normalization)
    loss, grad_h, diag = sadl.loss_and_grad(h, z)
    assert diag["bridge_active"] == 1.0, name
    assert diag["active_supply"] == expected_branch, (name, diag)
    assert loss > 0.0
    assert 0.0 <= diag["q"] <= 1.0
    assert 0.0 <= diag["k"] <= 1.0
    assert grad_h.shape == h.shape
    assert np.all(np.isfinite(grad_h))

    numerical = _fd_grad(lambda hh: sadl.loss_and_grad(hh, z)[0], h)
    scale = max(1.0, float(np.max(np.abs(numerical))))
    np.testing.assert_allclose(
        grad_h.astype(np.float64), numerical,
        atol=2e-4 * scale, rtol=2e-3,
        err_msg=f"SADL gradient mismatch on {name}")


def test_sadl_gradient_is_zero_when_bridge_inactive():
    # Supply already exceeds demand: healthy H, and Z collapsed onto a large
    # constant mean with tiny variance (q_reg = 0 -> q is O(sqrt(eps))).
    rng = np.random.default_rng(9)
    h = rng.normal(size=(32, 4))
    z = 5.0 + 0.1 * rng.normal(size=(32, 3))
    sadl = SADLRegularizer(SIGReg(3, m=16, seed=0), ridge=1e-2)
    loss, grad_h, diag = sadl.loss_and_grad(h, z)
    assert diag["q_reg"] == 0.0
    assert diag["k"] > diag["q"]
    assert diag["bridge_active"] == 0.0
    assert loss == 0.0
    assert np.array_equal(grad_h, np.zeros_like(grad_h))


def test_sadl_boundary_and_paper_vs_official_demand_smoothing():
    # Constant H (zero covariance) and all-zero Z give q_reg=q_exc=0 and k=0.
    h = np.full((8, 5), 1.5)
    z = np.zeros((8, 3))
    paper = SADLRegularizer(SIGReg(3, m=16, seed=0),
                            demand_smoothing="paper")
    loss_p, grad_p, diag_p = paper.loss_and_grad(h, z)
    assert diag_p["q"] == pytest.approx(1e-6, rel=1e-9)
    assert diag_p["k"] == 0.0
    assert loss_p == pytest.approx(math.log(2.0) ** 2, abs=1e-12)
    assert np.array_equal(grad_p, np.zeros_like(grad_p))

    code = SADLRegularizer(SIGReg(3, m=16, seed=0),
                           demand_smoothing="official_code")
    loss_c, grad_c, diag_c = code.loss_and_grad(h, z)
    assert diag_c["q"] == 0.0
    assert diag_c["k"] == 0.0
    assert loss_c == 0.0
    assert np.array_equal(grad_c, np.zeros_like(grad_c))


def test_sadl_paper_and_official_code_modes_agree_in_interior_large_batch():
    rng = np.random.default_rng(13)
    h = rng.normal(size=(64, 8))
    z = rng.normal(size=(64, 4))
    a = SADLRegularizer(SIGReg(4, m=32, seed=0), ridge=1e-2)
    b = SADLRegularizer(SIGReg(4, m=32, seed=0), ridge=1e-2,
                        capacity_normalization="official_code",
                        demand_smoothing="official_code")
    la, ga, da = a.loss_and_grad(h, z)
    lb, gb, db = b.loss_and_grad(h, z)
    # Capacity terms coincide when N-1 >= max(d_H, d_Z).
    for key in ("q_exc", "k_exc", "k_tr", "k"):
        assert da[key] == pytest.approx(db[key], abs=1e-12)
    # Demand smoothing differs only by O(eps) away from zero demand.
    assert da["q"] == pytest.approx(db["q"], abs=1e-4)
    assert la == pytest.approx(lb, abs=2e-4)
    np.testing.assert_allclose(ga, gb, atol=2e-4, rtol=2e-3)


def test_sigreg_loss_helper_and_effective_rank_diagnostics():
    rng = np.random.default_rng(2)
    reg = SIGReg(8, m=32, seed=0)
    z = rng.normal(size=(16, 8)).astype(np.float32)
    loss_grad, grad = reg.loss_and_grad(z)
    assert reg.loss(z) == pytest.approx(loss_grad, abs=1e-7)
    ref = reg.loss(np.zeros((16, 8), dtype=np.float32))
    assert ref > 0.9 and np.all(np.isfinite(grad))

    # Isotropic centered data: full effective rank, all energy centered.
    base = rng.normal(size=(8, 4))
    base -= base.mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(base)
    iso = q * np.sqrt(8.0)
    stats = effective_rank(iso)
    assert stats["effective_rank"] == pytest.approx(4.0, rel=1e-9)
    assert stats["centered_energy_fraction"] == pytest.approx(1.0, rel=1e-9)
    assert stats["top_eigen_share"] == pytest.approx(0.25, rel=1e-9)

    const = np.full((6, 4), 3.0)
    zero = effective_rank(const)
    assert zero == {"effective_rank": 0.0, "top_eigen_share": 0.0,
                    "centered_energy_fraction": 0.0}

    t = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    rank1 = t[:, None] * np.array([1.0, 0.5, -1.0, 0.25])[None, :]
    r1 = effective_rank(rank1)
    assert r1["effective_rank"] == pytest.approx(1.0, rel=1e-6)
    assert r1["top_eigen_share"] == pytest.approx(1.0, rel=1e-9)


def test_sadl_metrics_on_pretrained_model():
    model = TinyJEPA.load(_checkpoint())
    frames = np.stack([OrbyWorld(seed=i).render() for i in range(16)])
    h, z = model.encode_with_hidden_batch(frames)
    sadl = SADLRegularizer(SIGReg(model.latent_dim, m=64, seed=0))
    loss, diag = sadl.loss(h, z)
    assert np.isfinite(loss)
    assert set(diag) >= {
        "sadl_loss", "sadl_gap", "bridge_active", "q_reg", "q_exc", "q",
        "k_exc", "k_tr", "k", "h_effective_rank", "z_effective_rank",
        "h_centered_energy_fraction", "z_centered_energy_fraction",
        "active_supply",
    }
    assert 0.0 <= diag["q"] <= 1.0
    assert 0.0 <= diag["k"] <= 1.0
    assert 0.0 <= diag["q_reg"] <= 1.0 and 0.0 <= diag["q_exc"] <= 1.0
    assert 0.0 < diag["h_effective_rank"] <= 64.0
    assert 0.0 < diag["z_effective_rank"] <= 32.0
    assert diag["active_supply"] in {"excitation", "canonical"}
    assert relative_excitation_capacity(h) >= 0.0
    assert canonical_capacity(h, z) >= 0.0
    assert effective_rank(h)["effective_rank"] > 0.0


# ---------------------------------------------------------------------------
# Training integration
# ---------------------------------------------------------------------------

def _toy_data(seed=0, n=4, t=8):
    rng = np.random.default_rng(seed)
    frames = rng.random((n, t + 1, 32, 32), dtype=np.float32)
    actions = rng.integers(0, 5, size=(n, t))
    shaped = rng.random((n, t), dtype=np.float32) * 0.1
    return frames, actions, shaped


def test_default_training_keys_and_determinism():
    frames, actions, shaped = _toy_data()
    h1, h2 = [], []
    m1 = train_on_data(frames, actions, shaped, steps=4, batch=32,
                       seed=0, log_every=0, history=h1)
    m2 = train_on_data(frames, actions, shaped, steps=4, batch=32,
                       seed=0, log_every=0, history=h2)
    assert list(h1[0]) == [
        "step", "loss", "pred", "rew", "dec", "var", "pel", "agt", "sig",
        "roll"]
    assert h1 == h2
    frame = frames[0, 0]
    np.testing.assert_array_equal(m1.encode(frame), m2.encode(frame))


def test_zero_sadl_weight_matches_sigreg_only_training():
    frames, actions, shaped = _toy_data(seed=1)
    h_sig, h_zero = [], []
    m_sig = train_on_data(
        frames, actions, shaped, steps=4, batch=32, seed=0, log_every=0,
        sigreg_weight=0.05, history=h_sig)
    m_zero = train_on_data(
        frames, actions, shaped, steps=4, batch=32, seed=0, log_every=0,
        sigreg_weight=0.05, sadl_weight=0.0, history=h_zero)
    assert "sadl" not in h_sig[0]
    assert h_sig == h_zero
    np.testing.assert_array_equal(
        m_sig.encode(frames[0, 0]), m_zero.encode(frames[0, 0]))


def test_training_with_sadl_runs_and_records_history():
    frames, actions, shaped = _toy_data(seed=0)
    history = []
    model = train_on_data(
        frames, actions, shaped, steps=60, batch=32, log_every=0,
        sigreg_weight=0.05, sadl_weight=0.01, history=history)
    z = model.encode(frames[0, 0])
    assert np.all(np.isfinite(z))
    assert len(history) == 60
    assert all(np.isfinite(item["loss"]) for item in history)
    assert {"sadl", "q", "k", "k_exc", "k_tr", "sadl_gap", "bridge_active",
            "sadl_uses_excitation"} <= set(history[0])
    assert any(item["bridge_active"] > 0.0 for item in history)
    # With the same seed/data, an active bridge must alter the encoder update.
    ref = train_on_data(
        frames, actions, shaped, steps=60, batch=32, seed=0, log_every=0,
        sigreg_weight=0.05)
    a = model.encode_with_hidden_batch(frames[:, 0])[0]
    b = ref.encode_with_hidden_batch(frames[:, 0])[0]
    assert not np.array_equal(a, b)
