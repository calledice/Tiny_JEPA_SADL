"""Tests for the opt-in world-model capacity expansion.

The default TinyJEPA path must remain bitwise unchanged (architecture,
parameter initialisation, training golden hashes and checkpoint config).
``capacity="expanded"`` is an opt-in wider world model used for the
data/capacity comparison: encoder hidden 128->64 becomes 256->128, predictor
hidden 64->128, reward/decoder hidden 64->128; the 1024 input layer and
latent_dim=32 are unchanged; the auxiliary perception heads stay default.
"""

import hashlib
import json

import numpy as np
import pytest

from tiny_jepa import TinyJEPA
from tiny_jepa.model import CAPACITIES, arch_spec
from tiny_jepa.train import train_on_data

SUBJECTS = ("enc", "pred", "reward", "dec", "pellet", "agenth")


def _param_count(model):
    total = 0
    for name in SUBJECTS:
        for p, _ in model.nets[name].params_and_grads():
            total += int(p.size)
    return total


def _param_hash(model):
    h = hashlib.sha256()
    for name in SUBJECTS:
        params = model.nets[name].parameters()
        for key in sorted(params):
            h.update(key.encode())
            h.update(np.ascontiguousarray(params[key]).tobytes())
    return h.hexdigest()


def _random_data(n_ep=10, ep_len=6, seed=123):
    rng = np.random.default_rng(seed)
    frames = rng.random((n_ep, ep_len + 1, 32, 32), dtype=np.float32)
    actions = rng.integers(0, 5, size=(n_ep, ep_len))
    shaped = np.zeros((n_ep, ep_len), dtype=np.float32)
    shaped[:, 0] = 1.0
    zeros = np.zeros((n_ep, ep_len + 1, 2), dtype=np.float32)
    return frames, actions, shaped, zeros, zeros.copy()


def test_capacity_arch_spec_and_param_counts():
    assert CAPACITIES == ("default", "expanded")
    default_arch = arch_spec("default")
    expanded_arch = arch_spec("expanded")
    assert default_arch == {
        "enc": [1024, 128, 64, 32],
        "pred": [37, 64, 32],
        "reward": [37, 64, 1],
        "dec": [32, 64, 1024],
        "pellet": [32, 32, 2],
        "agenth": [32, 32, 2],
    }
    assert expanded_arch == {
        "enc": [1024, 256, 128, 32],
        "pred": [37, 128, 32],
        "reward": [37, 128, 1],
        "dec": [32, 128, 1024],
        "pellet": [32, 32, 2],
        "agenth": [32, 32, 2],
    }
    assert expanded_arch["enc"][0] == 1024
    assert expanded_arch["enc"][-1] == expanded_arch["pred"][-1] == 32

    default = TinyJEPA(seed=0)
    expanded = TinyJEPA(seed=0, capacity="expanded")
    assert default.arch == default_arch
    assert expanded.arch == expanded_arch
    assert default.hidden_dim == 64
    assert expanded.hidden_dim == 128
    # Exact parameter counts: default 219,461; expanded 451,973 (~2.06x).
    assert _param_count(default) == 219461
    assert _param_count(expanded) == 451973
    assert _param_count(expanded) / _param_count(default) == pytest.approx(
        2.059468424913766, rel=1e-12)
    # Only the world-model widths grow; perception heads and latent width do
    # not.
    for name in ("pellet", "agenth"):
        assert expanded.arch[name] == default.arch[name]

    with pytest.raises(ValueError):
        TinyJEPA(capacity="wide")
    with pytest.raises(ValueError):
        arch_spec("2x")


def test_expanded_forward_and_checkpoint_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    model = TinyJEPA(seed=3, pred_residual=True, capacity="expanded")
    frames = rng.random((4, 32, 32), dtype=np.float32)
    z = model.encode_batch(frames)
    assert z.shape == (4, 32)
    h, z2 = model.encode_with_hidden_batch(frames)
    assert h.shape == (4, 128)
    assert z2.shape == (4, 32)
    np.testing.assert_array_equal(z, z2)

    actions = np.array([0, 1, 4, 3])
    h_pred, delta, z_pred = model.predict_with_residual_batch(z, actions)
    assert h_pred.shape == (4, 128)
    assert delta.shape == (4, 32)
    assert z_pred.shape == (4, 32)
    np.testing.assert_allclose(z_pred, z + delta, rtol=1e-6, atol=1e-6)

    path = str(tmp_path / "expanded.npz")
    model.save(path)
    data = np.load(path, allow_pickle=True)
    cfg = json.loads(str(data["config"]))
    assert cfg["capacity"] == "expanded"
    assert cfg["arch"]["enc"] == [1024, 256, 128, 32]
    loaded = TinyJEPA.load(path)
    assert loaded.capacity == "expanded"
    assert loaded.arch == model.arch
    assert _param_hash(loaded) == _param_hash(model)
    assert np.array_equal(loaded.encode_batch(frames), z)
    assert np.array_equal(loaded.predict_batch(z, actions),
                          model.predict_batch(z, actions))

    # Default checkpoint serialized form keeps omitting capacity.
    dpath = str(tmp_path / "default.npz")
    TinyJEPA(seed=3).save(dpath)
    dcfg = json.loads(str(np.load(dpath, allow_pickle=True)["config"]))
    assert "capacity" not in dcfg
    assert TinyJEPA.load(dpath).capacity == "default"


def test_default_training_golden_hashes_unchanged():
    frames, actions, shaped, px, ax = _random_data()
    common = dict(pellet_xy=px, agent_xy=ax, steps=6, batch=16, seed=0,
                  log_every=0)
    default = train_on_data(frames, actions, shaped, **common)
    assert _param_hash(default) == (
        "13851156cd7a86ec15d0ed1407b22e5eb50dfd515422fbd605d2b00f08b1f283")
    explicit = train_on_data(frames, actions, shaped, capacity="default",
                             **common)
    assert _param_hash(explicit) == _param_hash(default)
    assert _param_count(default) == 219461
    resid = train_on_data(
        frames, actions, shaped, pred_residual=True,
        pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
        pred_sadl_site="residual", **common)
    assert _param_hash(resid) == (
        "099f05120ad694b656cd2e5cd46415169652d99e2865f420657600da6e379e2f")
    assert _param_count(resid) == 219461


@pytest.mark.parametrize("arm_kwargs", [
    {"pred_residual": True},
    {"pred_residual": True, "pred_sigreg_weight": 0.03,
     "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"},
])
def test_expanded_training_smoke_and_finite(arm_kwargs):
    frames, actions, shaped, px, ax = _random_data()
    hist = []
    common = dict(pellet_xy=px, agent_xy=ax, steps=3, batch=16, seed=0,
                  log_every=0)
    model_exp = train_on_data(frames, actions, shaped, capacity="expanded",
                              history=hist, **arm_kwargs, **common)
    assert _param_count(model_exp) == 451973
    assert len(hist) == 3
    for row in hist:
        assert all(np.isfinite(v) for v in row.values())
    z = model_exp.encode_batch(frames[:2, 0])
    assert z.shape == (2, 32) and np.all(np.isfinite(z))
    hp, zp = model_exp.predict_with_hidden_batch(
        z, actions[:2, 0])
    assert hp.shape == (2, 128) and zp.shape == (2, 32)
    h, z_out = model_exp.encode_with_hidden_batch(frames[:2, 0])
    assert h.shape == (2, 128) and z_out.shape == (2, 32)

    # Expanded training must differ from the default path (sanity that the
    # opt-in is actually active), while the default path is unchanged.
    model_def = train_on_data(frames, actions, shaped, **arm_kwargs, **common)
    assert _param_count(model_def) == 219461
    assert _param_hash(model_exp) != _param_hash(model_def)


def test_invalid_capacity_rejected_by_training():
    frames, actions, shaped, px, ax = _random_data(n_ep=2, ep_len=2)
    with pytest.raises(ValueError):
        train_on_data(frames, actions, shaped, pellet_xy=px, agent_xy=ax,
                      steps=1, batch=4, seed=0, log_every=0, capacity="wide")
