"""Equivalence and smoke tests for the optional PyTorch/GPU PPO backend."""

import numpy as np
import pytest

from tiny_jepa.cnn import CNNEncoderBackbone
from tiny_jepa import to_patches
from tiny_jepa.ppo import (
    ActorCritic,
    _log_softmax,
    ppo_loss_and_grads,
)


def _backbone(seed=3):
    return CNNEncoderBackbone(
        encoder_dim=8, conv_channels=(2, 4, 6), groups=(1, 2, 2), seed=seed)


def test_torch_encoder_and_policy_init_match_numpy_actor_critic():
    torch = pytest.importorskip("torch")
    from tiny_jepa.ppo_torch import (
        TorchActorCritic,
        TorchCNNEncoder,
    )

    backbone = _backbone()
    ac_np = ActorCritic(backbone.clone(), n_actions=4, hidden=6, seed=5)
    encoder = TorchCNNEncoder.from_numpy_backbone(backbone, device="cpu")
    policy = TorchActorCritic(
        encoder, n_actions=4, hidden=6, seed=5, encoder_trainable=True,
        device="cpu")
    rng = np.random.default_rng(11)
    frames = rng.random((4, 32, 32), dtype=np.float32)
    with torch.no_grad():
        h_torch = encoder(torch.from_numpy(frames)).cpu().numpy()
        logits_torch, values_torch = policy.forward_frames(
            torch.from_numpy(frames))
        logits_torch = logits_torch.cpu().numpy()
        values_torch = values_torch.cpu().numpy()
    h_np = ac_np.encoder.forward(to_patches(frames))
    logits_np, values_np, _ = ac_np.forward(frames)
    np.testing.assert_allclose(h_torch, h_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(logits_torch, logits_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(values_torch, values_np, rtol=1e-5, atol=1e-5)


def test_torch_ppo_loss_and_gradients_match_numpy():
    torch = pytest.importorskip("torch")
    from tiny_jepa.ppo_torch import (
        TorchActorCritic,
        TorchCNNEncoder,
        ppo_loss_torch,
    )

    rng = np.random.default_rng(5)
    frames = rng.random((5, 32, 32), dtype=np.float32)
    actions = np.array([0, 2, 1, 0, 1], dtype=np.int64)
    adv = np.array([0.7, -0.4, 1.1, -0.2, 0.5], dtype=np.float32)
    backbone = _backbone(seed=3)
    ac_np = ActorCritic(backbone.clone(), n_actions=4, hidden=6, seed=5)
    torch.manual_seed(0)
    encoder = TorchCNNEncoder.from_numpy_backbone(backbone, device="cpu")
    policy = TorchActorCritic(
        encoder, n_actions=4, hidden=6, seed=5, encoder_trainable=True,
        device="cpu")

    logits_np, values_np, _ = ac_np.forward(frames)
    old = _log_softmax(logits_np)[np.arange(5), actions]
    ret = (values_np + 0.1).astype(np.float32)
    kwargs = dict(clip=0.2, vf_coef=0.5, ent_coef=0.003)
    stats_np = ppo_loss_and_grads(
        ac_np, frames, actions, old, adv, ret, **kwargs)

    logits_t, values_t = policy.forward_frames(torch.from_numpy(frames))
    loss_t, stats_t = ppo_loss_torch(
        logits_t, values_t, torch.from_numpy(actions),
        torch.from_numpy(old), torch.from_numpy(adv), torch.from_numpy(ret),
        **kwargs)
    loss_t.backward()
    for key in ("loss", "pg_loss", "v_loss", "entropy", "clip_frac",
                "ratio_mean"):
        assert stats_t[key] == pytest.approx(stats_np[key], rel=1e-4, abs=1e-5)

    # Actor/critic: NumPy stores W as (in, out), torch as (out, in).
    for layer_np, layer_t in (
            (ac_np.actor.layers[0], policy.actor[0]),
            (ac_np.actor.layers[1], policy.actor[2]),
            (ac_np.critic.layers[0], policy.critic[0]),
            (ac_np.critic.layers[1], policy.critic[2])):
        np.testing.assert_allclose(
            layer_t.weight.grad.cpu().numpy(), layer_np.gW.T,
            rtol=2e-4, atol=2e-5)
        np.testing.assert_allclose(
            layer_t.bias.grad.cpu().numpy(), layer_np.gb,
            rtol=2e-4, atol=2e-5)
    # Encoder: conv/GN tensors have the same layout; Linear is transposed.
    enc_layers_np = ac_np.encoder.layers
    for i in (0, 2, 4):
        torch_layer = encoder.conv1 if i == 0 else (
            encoder.conv2 if i == 2 else encoder.conv3)
        np.testing.assert_allclose(
            torch_layer.weight.grad.cpu().numpy(), enc_layers_np[i].gW,
            rtol=2e-4, atol=2e-5)
    np.testing.assert_allclose(
        encoder.fc.weight.grad.cpu().numpy(),
        enc_layers_np[6].gW.T, rtol=2e-4, atol=2e-5)
    np.testing.assert_allclose(
        encoder.ln_h.weight.grad.cpu().numpy(),
        enc_layers_np[7].gW, rtol=2e-4, atol=2e-5)


def test_torch_ppo_frozen_and_finetune_training_smoke():
    torch = pytest.importorskip("torch")
    from tiny_jepa.ppo_torch import TorchCNNEncoder, train_ppo_torch

    def run(freeze):
        backbone = _backbone(seed=3)
        reference = TorchCNNEncoder.from_numpy_backbone(
            backbone, device="cpu")
        before = {k: v.detach().clone()
                  for k, v in reference.state_dict().items()}
        history = {}
        out = train_ppo_torch(
            backbone, seed=1, steps=16, n_envs=2, rollout=4, epochs=1,
            minibatch=8, lr=1e-3, encoder_lr=1e-2, freeze_encoder=freeze,
            head_hidden=6, max_steps=4, eval_every_updates=1,
            eval_episodes=1, eval_layouts=[90], random_layouts=False,
            curriculum=False, layout_ids=[0, 1], history=history,
            device="cpu")
        after = out["actor_critic"].encoder.state_dict()
        return before, after, out, history

    before, after, out, hist = run(True)
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert out["n_updates"] == 2 and out["global_steps"] == 16
    assert out["backend"] == "torch"
    assert hist["config"]["encoder_trainable"] is False
    assert hist["config"]["backend"] == "torch"
    assert {"success_rate", "apples_eaten", "return", "length"} <= set(
        out["final_eval"])
    assert np.isfinite(out["final_eval"]["success_rate"])

    before_ft, after_ft, out_ft, _ = run(False)
    assert any(not torch.equal(before_ft[k], after_ft[k])
               for k in before_ft)
    assert out_ft["actor_critic"].encoder_trainable is True


def test_formal_torch_runner_builds_paired_job_matrix(tmp_path):
    pytest.importorskip("torch")
    import importlib.util
    from collections import Counter
    from pathlib import Path
    import json

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "ppo_torch_formal_runner", root / "examples" / "ppo_torch_formal.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    jepa_dir = root / "experiments" / "jepa_ppo_staged" / "formal"
    formal = json.loads((jepa_dir / "results.json").read_text(
        encoding="utf-8"))
    cfg = dict(formal["config"])
    cfg["seeds"] = [701, 702]
    cfg["device"] = "cuda"
    jobs = module._build_jobs(cfg, jepa_dir, formal["jepa"], tmp_path)
    assert len(jobs) == 10
    assert len({(j["mode"], j["arm"], j["seed"]) for j in jobs}) == 10
    counts = Counter((j["mode"], j["arm"]) for j in jobs)
    assert counts == {
        ("scratch", None): 2,
        ("frozen", "sadl_off"): 2, ("frozen", "sadl_on"): 2,
        ("finetune", "sadl_off"): 2, ("finetune", "sadl_on"): 2,
    }
    for job in jobs:
        if job["mode"] == "scratch":
            assert job["checkpoint"] is None
        else:
            assert Path(job["checkpoint"]).is_file()
            assert job["encoder_source"].startswith("jepa/")
    stripped = module._ppo_kwargs(cfg["ppo"])
    assert "encoder_lr" not in stripped and "freeze_encoder" not in stripped
