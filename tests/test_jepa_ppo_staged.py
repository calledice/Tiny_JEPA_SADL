"""Tests for the staged JEPA-pretrain -> PPO transfer architecture.

The stages deliberately have separate contracts:

* JEPA trains without any policy-gradient loss.
* PPO consumes the pretrained CNN encoder output ``H`` (not the projector
  output ``Z``), and can either freeze or fine-tune that encoder.
* The staged runner keeps representation, world-model prediction and policy
  metrics in separate artifacts so they can be compared without coupling the
  two training loops.
"""

import json
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tiny_jepa import TinyJEPA, to_patches
from tiny_jepa.cnn import CNNEncoderNet
from tiny_jepa.ppo import ActorCritic, encoder_from_world_model, train_ppo


def _tiny_cnn_model(seed=6):
    model = TinyJEPA(
        architecture="cnn", encoder_dim=12, latent_dim=10, action_dim=6,
        pred_hidden=8, n_actions=4, seed=seed)
    model.nets["enc"] = CNNEncoderNet(
        encoder_dim=12, latent_dim=10, conv_channels=(4, 8, 12),
        groups=(1, 2, 4), seed=seed + 17)
    return model


def test_cnn_encoder_backbone_is_h_only_and_matches_full_encoder():
    from tiny_jepa.cnn import CNNEncoderBackbone

    model = _tiny_cnn_model()
    backbone = encoder_from_world_model(model)
    assert isinstance(backbone, CNNEncoderBackbone)
    assert backbone.encoder_dim == 12
    assert backbone.sizes == [1024, 12]

    encoder_keys = set(model.nets["enc"].parameters())
    backbone_keys = set(backbone.parameters())
    # CNNEncoderNet lays out layers 0..7 = encoder trunk, 8..10 = projector.
    assert backbone_keys == {f"{i}.{kind}" for i in range(8)
                             for kind in ("W", "b")}
    assert not (backbone_keys & {"8.W", "9.W", "10.W"})
    assert backbone_keys < encoder_keys
    for key in backbone_keys:
        np.testing.assert_array_equal(
            backbone.parameters()[key], model.nets["enc"].parameters()[key])

    rng = np.random.default_rng(3)
    frames = rng.random((5, 32, 32), dtype=np.float32)
    h_full, z_full = model.encode_with_hidden_batch(frames)
    h_backbone = backbone.forward(to_patches(frames))
    np.testing.assert_allclose(h_backbone, h_full, rtol=0, atol=0)
    assert h_full.shape == (5, 12) and z_full.shape == (5, 10)

    # The trunk backward must match the full bundle's H-site backward.
    upstream = rng.standard_normal(h_full.shape).astype(np.float32)
    model.nets["enc"].forward_with_hidden(to_patches(frames))
    model.nets["enc"].backward_from_sites(
        np.zeros(z_full.shape, dtype=np.float32), upstream)
    full_grads = {
        key: value.copy()
        for key, value in model.nets["enc"].parameters().items()}
    full_w_grads = [l.gW.copy() for l in model.nets["enc"].layers[:8]]
    backbone.forward(to_patches(frames))
    dx = backbone.backward(upstream)
    assert dx.shape == (5, 1024) and np.isfinite(dx).all()
    for i, layer in enumerate(backbone.layers):
        np.testing.assert_allclose(
            layer.gW, full_w_grads[i], rtol=1e-4, atol=1e-5)
    assert full_grads  # keep the captured parameters meaningful

    clone = backbone.clone()
    clone.layers[0].W[:] = 0.0
    assert np.abs(backbone.layers[0].W).max() > 0.0

    ac = ActorCritic(backbone, n_actions=4, hidden=8, seed=0)
    assert ac.latent_dim == 12
    logits, values, z = ac.forward(frames)
    assert logits.shape == (5, 4) and values.shape == (5,)
    assert z.shape == (5, 12)


def test_ppo_frozen_encoder_is_unchanged_and_finetune_updates_it():
    from tiny_jepa.cnn import CNNEncoderBackbone

    def build():
        return CNNEncoderBackbone(
            encoder_dim=8, conv_channels=(2, 4, 6), groups=(1, 2, 2),
            seed=3)

    common = dict(
        seed=1, steps=16, n_envs=2, rollout=4, epochs=1, minibatch=8,
        head_hidden=4, max_steps=4, eval_every_updates=1,
        eval_episodes=1, eval_layouts=[90], random_layouts=False,
        curriculum=False, layout_ids=[0, 1])

    enc_frozen = build()
    before = {k: v.copy() for k, v in enc_frozen.parameters().items()}
    hist = {}
    out_frozen = train_ppo(
        enc_frozen, freeze_encoder=True, history=hist, **common)
    after = enc_frozen.parameters()
    assert all(np.array_equal(before[k], after[k]) for k in before)
    assert out_frozen["actor_critic"].encoder_trainable is False
    assert hist["config"]["freeze_encoder"] is True
    assert hist["config"]["encoder_trainable"] is False
    assert any(float(np.abs(layer.gW).sum()) > 0.0
               for layer in out_frozen["actor_critic"].actor.layers)

    enc_ft = build()
    before_ft = {k: v.copy() for k, v in enc_ft.parameters().items()}
    out_ft = train_ppo(
        enc_ft, freeze_encoder=False, lr=1e-3, encoder_lr=1e-2, **common)
    after_ft = enc_ft.parameters()
    assert any(not np.array_equal(before_ft[k], after_ft[k])
               for k in before_ft)
    assert out_ft["actor_critic"].encoder_trainable is True


def test_ppo_frozen_skips_encoder_gradient_computation():
    from tiny_jepa.cnn import CNNEncoderBackbone
    from tiny_jepa.ppo import ppo_loss_and_grads

    enc = CNNEncoderBackbone(
        encoder_dim=8, conv_channels=(2, 4, 6), groups=(1, 2, 2), seed=3)
    ac = ActorCritic(enc, n_actions=4, hidden=4, seed=0,
                     encoder_trainable=False)
    assert len(ac.parameters_list()) == 8  # actor 4 + critic 4, no encoder
    rng = np.random.default_rng(5)
    frames = rng.random((4, 32, 32), dtype=np.float32)
    actions = np.array([0, 2, 1, 3], dtype=np.int64)
    logits, values, z = ac.forward(frames)
    m = logits - logits.max(axis=1, keepdims=True)
    logp = m - np.log(np.exp(m).sum(axis=1, keepdims=True))
    old = logp[np.arange(4), actions].astype(np.float32)
    adv = np.array([0.7, -0.4, 1.1, -0.2], dtype=np.float32)
    ret = values + 0.1
    stats = ppo_loss_and_grads(
        ac, frames, actions, old, adv, ret.astype(np.float32),
        clip=0.2, vf_coef=0.5, ent_coef=0.003)
    assert np.isfinite(stats["loss"])
    assert all(np.all(g == 0.0) for _, g in enc.params_and_grads())
    assert any(float(np.abs(layer.gW).sum()) > 0.0
               for layer in ac.actor.layers)


def test_jepa_trainer_is_independent_of_ppo_objective():
    trainer_source = Path(__file__).resolve().parents[1].joinpath(
        "tiny_jepa", "train.py").read_text(encoding="utf-8")
    assert "ppo_loss" not in trainer_source
    assert "train_ppo" not in trainer_source


def test_staged_experiment_trains_evaluates_and_compares_encoder_modes(
        tmp_path):
    from tiny_jepa.staged import (
        JEPA_ARM_NAMES,
        PPO_ENCODER_MODES,
        default_config,
        run_staged_experiment,
    )

    assert JEPA_ARM_NAMES == ("sadl_off", "sadl_on")
    assert PPO_ENCODER_MODES == ("scratch", "frozen", "finetune")

    cfg = default_config()
    cfg["seeds"] = [0]
    cfg["data"].update(
        train_episodes=4, train_ep_len=6, train_seed=11, greedy_prob=0.5,
        eval_episodes=2, eval_ep_len=6, eval_seed=12, grid=4, n_apples=2)
    cfg["jepa"].update(
        steps=2, batch=4, lr=0.001, encoder_dim=4, latent_dim=4,
        action_dim=2, pred_hidden=4, sigreg_m=4, sigreg_weight=0.03,
        sadl_weight=0.01, reward_weight=2.0, dec_weight=0.25,
        variance_weight=1.0, done_weight=0.5, rollout_steps=0,
        jepa_loss="mse", smooth_l1_beta=1.0)
    cfg["jepa"]["arms"] = {
        "sadl_off": {"sadl_weight": 0.0},
        "sadl_on": {"sadl_weight": 0.01},
    }
    cfg["ppo"].update(
        steps=32, n_envs=2, rollout=4, epochs=1, minibatch=4,
        lr=0.001, encoder_lr=0.0005, max_steps=4, head_hidden=4,
        eval_every_updates=1, eval_episodes=1, random_layouts=False,
        curriculum=False, layout_ids=[0, 1], eval_layouts=[90, 91])

    out_dir = tmp_path / "staged"
    results = run_staged_experiment(
        cfg, out_dir=out_dir, stages=("jepa", "ppo"), overwrite=True,
        log_fn=None, jobs=2)
    assert results["protocol"]["ppo_in_world_model_loss"] is False
    assert results["protocol"]["stages"] == [
        "independent_jepa_pretraining", "independent_ppo_transfer"]
    assert len(results["jepa"]) == 2
    assert {entry["arm"] for entry in results["jepa"]} == {
        "sadl_off", "sadl_on"}
    assert len(results["policy"]) == 5
    assert {(entry["mode"], entry["arm"])
            for entry in results["policy"]} == {
        ("scratch", None),
        ("frozen", "sadl_off"), ("frozen", "sadl_on"),
        ("finetune", "sadl_off"), ("finetune", "sadl_on"),
    }

    required_jepa = {
        "h_effective_rank", "z_effective_rank", "probe_h_mean_r2",
        "probe_z_mean_r2", "pred_mse_ema_1step", "pred_norm_mse_ema",
        "pred_mse_online_1step", "pred_norm_mse_online", "reward_mse",
        "done_bce", "done_acc", "online_ema_z_mse", "sadl_loss",
    }
    for entry in results["jepa"]:
        checkpoint = out_dir / entry["checkpoint"]
        assert checkpoint.is_file()
        assert required_jepa <= set(entry["metrics"])
        assert entry["sadl_enabled"] is (
            entry["arm"] == "sadl_on")
        for key in required_jepa:
            value = entry["metrics"][key]
            assert value is None or np.isfinite(value), (key, value)
        loaded = TinyJEPA.load(str(checkpoint))
        assert loaded.architecture == "cnn"
        # Projector output is not the RL interface; PPO reads H.
        backbone = encoder_from_world_model(loaded)
        assert backbone.sizes == [1024, 4]
    off = next(e for e in results["jepa"] if e["arm"] == "sadl_off")
    on = next(e for e in results["jepa"] if e["arm"] == "sadl_on")
    assert "final_sadl" not in off["history_summary"]
    assert "final_sadl" in on["history_summary"]

    required_eval = {
        "success_rate", "apples_eaten", "return", "length", "n_episodes"}
    for entry in results["policy"]:
        assert required_eval <= set(entry["final_eval"])
        assert isinstance(entry["encoder_trainable"], bool)
        assert entry["encoder_trainable"] is (entry["mode"] != "frozen")
        assert entry["final_eval"]["n_episodes"] == 1
    assert (out_dir / "results.json").is_file()
    disk = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert disk["schema_version"] == 1
    assert len(disk["jepa"]) == 2 and len(disk["policy"]) == 5


def test_evaluate_jepa_can_use_a_pretrained_model_checkpoint(tmp_path):
    from tiny_jepa.staged import (
        collect_staged_datasets, evaluate_jepa, default_config,
    )

    cfg = default_config()
    cfg["data"].update(
        train_episodes=3, train_ep_len=4, train_seed=1, greedy_prob=0.5,
        eval_episodes=2, eval_ep_len=4, eval_seed=2, grid=4, n_apples=2)
    train_data, heldout = collect_staged_datasets(cfg)
    model = TinyJEPA(
        architecture="cnn", encoder_dim=12, latent_dim=10, action_dim=6,
        pred_hidden=8, n_actions=4, seed=3)
    # A fresh trainer is unnecessary for evaluator tests: use the online
    # encoder as a stand-in target so the EMA code path is exercised.
    target = model.nets["enc"].clone()
    path = tmp_path / "model.npz"
    model.save(str(path))
    loaded = TinyJEPA.load(str(path))
    metrics = evaluate_jepa(
        loaded, train_data, heldout, target_encoder=target,
        encode_chunk=2, max_pred_samples=8)
    assert "pred_mse_ema_1step" in metrics
    assert "pred_norm_mse_ema" in metrics
    assert "online_ema_z_cosine" in metrics
    assert all(
        v is None or isinstance(v, str)
        or (isinstance(v, (int, float, np.number)) and np.isfinite(v))
        for v in metrics.values())


def _load_staged_cli():
    root = Path(__file__).resolve().parents[1]
    path = root / "examples" / "jepa_ppo_staged.py"
    spec = importlib.util.spec_from_file_location("jepa_ppo_staged_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_config_applies_explicit_overrides_and_smoke_preset():
    cli = _load_staged_cli()
    parser = cli.build_parser()
    args = parser.parse_args([
        "--out-dir", "unused", "--seeds", "7", "--jepa-steps", "3",
        "--jepa-loss", "smooth_l1", "--ppo-steps", "8",
        "--ppo-encoder-lr", "0.002", "--lr-warmup", "6",
        "--lr-schedule", "cosine"])
    cfg = cli.args_to_config(args)
    assert cfg["seeds"] == [7]
    assert cfg["jepa"]["steps"] == 3
    assert cfg["jepa"]["jepa_loss"] == "smooth_l1"
    assert cfg["jepa"]["lr_warmup"] == 6
    assert cfg["jepa"]["lr_schedule"] == "cosine"
    assert cfg["ppo"]["steps"] == 8
    assert cfg["ppo"]["encoder_lr"] == 0.002

    smoke = parser.parse_args([
        "--out-dir", "unused", "--preset", "smoke", "--ppo-steps", "12"])
    cfg_smoke = cli.args_to_config(smoke)
    assert cfg_smoke["seeds"] == [0]
    assert cfg_smoke["jepa"]["steps"] < 16
    assert cfg_smoke["jepa"]["encoder_dim"] <= 32
    assert cfg_smoke["ppo"]["steps"] == 12


def test_cli_report_contains_stage_separation_tables_and_deltas():
    cli = _load_staged_cli()
    jepa = []
    policy = []
    for seed in (0, 1):
        for index, arm in enumerate(("sadl_off", "sadl_on")):
            jepa.append({
                "arm": arm, "seed": seed, "sadl_enabled": arm == "sadl_on",
                "metrics": {
                    "h_effective_rank": 10.0 + index,
                    "pred_norm_mse_ema": 0.8 - 0.1 * index,
                    "reward_mse": 0.2, "done_bce": 0.3,
                    "pred_norm_mse_online": 0.7,
                },
                "history_summary": {
                    "final_loss": 1.0, "bridge_active_fraction": 0.0},
            })
        for mode, arm, win in (
                ("scratch", None, 0.1), ("frozen", "sadl_off", 0.2),
                ("frozen", "sadl_on", 0.3), ("finetune", "sadl_off", 0.25),
                ("finetune", "sadl_on", 0.35)):
            policy.append({
                "mode": mode, "arm": arm, "seed": seed,
                "final_eval": {
                    "success_rate": win, "apples_eaten": 2.0,
                    "return": 2.5, "length": 15.0, "n_episodes": 4},
                "encoder_trainable": mode != "frozen",
            })
    results = {
        "protocol": {
            "stages": ["independent_jepa_pretraining",
                       "independent_ppo_transfer"],
            "ppo_in_world_model_loss": False,
            "encoder_site_for_ppo": "h",
        },
        "config": {"seeds": [0, 1], "jepa": {"steps": 2, "batch": 4},
                   "ppo": {"steps": 16, "n_envs": 2}},
        "jepa": jepa,
        "policy": policy,
    }
    report = cli.render_report(results)
    assert "SADL" in report and "PPO" in report
    assert "h_effective_rank" in report
    assert "pred_norm_mse_ema" in report
    assert "success_rate" in report
    assert "bridge_active_fraction" in report
    assert "未激活" in report
    assert cli._paired_delta(jepa, "h_effective_rank") == "1 ± 0"
    assert "单侧精确 p" in report
    for mode in ("scratch", "frozen", "finetune"):
        assert mode in report
    assert "sadl_on - sadl_off" in report
    assert "0.1" in report  # paired +0.1 success-rate delta
    assert "|" in report


def test_exact_sign_flip_p_matches_small_enumeration():
    cli = _load_staged_cli()
    assert cli.exact_sign_flip_p([1, 1, 1], "greater") == pytest.approx(0.125)
    assert cli.exact_sign_flip_p([1, 1, -1], "greater") == pytest.approx(0.5)
    assert cli.exact_sign_flip_p([1, 1, -1], "less") == pytest.approx(0.875)
    assert cli.exact_sign_flip_p([1, 1, -1], "two-sided") == pytest.approx(1.0)
    assert cli.exact_sign_flip_p([0, 0, 0], "greater") == pytest.approx(1.0)
    assert cli.exact_sign_flip_p([], "greater") is None


def _load_formal_analysis():
    root = Path(__file__).resolve().parents[1]
    path = root / "examples" / "jepa_ppo_staged_analysis.py"
    spec = importlib.util.spec_from_file_location(
        "jepa_ppo_staged_analysis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _verdict_fixture(bridge=0.8, success_off=0.2, success_on=0.3):
    jepa = []
    policy = []
    for seed in range(5):
        for arm in ("sadl_off", "sadl_on"):
            on = arm == "sadl_on"
            jepa.append({
                "arm": arm, "seed": seed,
                "metrics": {
                    "h_effective_rank": 5.0 + (0.2 if on else 0.0),
                    "probe_h_mean_r2": 0.4 + (0.05 if on else 0.0),
                    "pred_norm_mse_ema": 0.8 - (0.1 if on else 0.0),
                },
                "history_summary": {
                    "bridge_active_fraction": bridge if on else 0.0},
            })
            for mode in ("frozen", "finetune"):
                policy.append({
                    "mode": mode, "arm": arm, "seed": seed,
                    "final_eval": {
                        "success_rate": success_on if on else success_off,
                        "apples_eaten": 1.0, "return": 0.5, "length": 20.0},
                })
    for seed in range(5):
        policy.append({
            "mode": "scratch", "arm": None, "seed": seed,
            "final_eval": {"success_rate": 0.1, "apples_eaten": 1.0,
                           "return": 0.5, "length": 20.0},
        })
    return {"jepa": jepa, "policy": policy}


def test_formal_analysis_verdicts_respect_bridge_gate_and_zero_policy_floor():
    mod = _load_formal_analysis()
    summary = mod.compute_formal_summary(_verdict_fixture())
    assert summary["bridge_triggered"] is True
    assert summary["verdicts"]["representation"] == "stable_improvement"
    assert summary["verdicts"]["prediction"] == "stable_improvement"
    assert summary["verdicts"]["control"]["frozen"] == "stable_improvement"
    assert summary["verdicts"]["control"]["finetune"] == "stable_improvement"

    inactive = mod.compute_formal_summary(_verdict_fixture(bridge=0.0))
    assert inactive["bridge_triggered"] is False
    assert inactive["verdicts"]["representation"] == "not_triggered"
    assert inactive["verdicts"]["prediction"] == "not_triggered"

    floor = mod.compute_formal_summary(
        _verdict_fixture(success_off=0.0, success_on=0.0))
    assert floor["verdicts"]["control"]["frozen"] == \
        "inconclusive_zero_success"
    assert floor["verdicts"]["control"]["finetune"] == \
        "inconclusive_zero_success"
    md, _ = mod.build_formal_report(_verdict_fixture())
    assert "正式实验" in md and "stable_improvement" in md


def test_cli_warns_when_sadl_bridge_is_inactive():
    cli = _load_staged_cli()
    inactive = {"jepa": [{
        "arm": "sadl_on", "seed": 0,
        "history_summary": {"bridge_active_fraction": 0.0}}]}
    warning = cli.sadl_activation_warning(inactive)
    assert warning is not None
    assert "bridge_active_fraction" in warning and "never active" in warning

    active = {"jepa": [{
        "arm": "sadl_on", "seed": 0,
        "history_summary": {"bridge_active_fraction": 0.25}}]}
    assert cli.sadl_activation_warning(active) is None


def test_cli_resume_uses_saved_config_unless_explicitly_overridden(tmp_path):
    cli = _load_staged_cli()
    cfg = cli.default_config()
    cfg["seeds"] = [5]
    cfg["jepa"]["steps"] = 9
    cfg["jepa"]["encoder_dim"] = 24
    cfg["ppo"]["steps"] = 77
    out_dir = tmp_path / "resume"
    out_dir.mkdir()
    (out_dir / "config.json").write_text(
        json.dumps(cfg), encoding="utf-8")
    parser = cli.build_parser()

    args = parser.parse_args([
        "--out-dir", str(out_dir), "--stages", "ppo"])
    resumed = cli.resolve_config(args, out_dir)
    assert resumed["seeds"] == [5]
    assert resumed["jepa"]["steps"] == 9
    assert resumed["jepa"]["encoder_dim"] == 24
    assert resumed["ppo"]["steps"] == 77

    args = parser.parse_args([
        "--out-dir", str(out_dir), "--stages", "jepa",
        "--jepa-steps", "3"])
    resumed = cli.resolve_config(args, out_dir)
    assert resumed["seeds"] == [5]
    assert resumed["jepa"]["steps"] == 3
    assert resumed["jepa"]["encoder_dim"] == 24
    assert resumed["ppo"]["steps"] == 77

    args = parser.parse_args([
        "--out-dir", str(out_dir), "--stages", "ppo", "--preset", "smoke"])
    with pytest.raises(SystemExit):
        cli.resolve_config(args, out_dir)
