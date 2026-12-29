"""Tests for Stage 2: fixed Stage-1 best world model, value-head capacity and
planning-scoring comparison (pre-registered for seeds 139-141)."""

import copy
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

import sadl_valuehead_planning_compare as vp  # noqa: E402


def _wm_dict():
    return {
        "selected_config_id": "original",
        "train_episodes": 64,
        "train_transitions": 2048,
        "capacity": "default",
        "arm": "residual",
        "param_count": 219461,
        "train_kwargs": {"pred_residual": True, "capacity": "default"},
    }


def _reuse_audit():
    return {
        "world_models_trained": 1,
        "value_heads_trained": 3,
        "planning_runs": 7,
        "value_heads_trained_by_hidden": {"64": 1, "128": 1, "256": 1},
        "shared_head_options_by_hidden": {
            "64": ["value_only_h64", "reward_plus_value_h64"],
            "128": ["value_only_h128", "reward_plus_value_h128"],
            "256": ["value_only_h256", "reward_plus_value_h256"],
        },
        "value_only_and_reward_plus_value_share_head": {
            "64": True, "128": True, "256": True},
        "world_model_params_unchanged_after_planning": True,
        "all_value_head_params_unchanged_after_planning": True,
        "planning_options_evaluated": list(vp.OPTION_ORDER),
    }


def _model(seed, real=0.55, imag=0.40, reward_corr=0.35):
    vhs = {}
    for h in vp.VALUE_HIDDENS:
        vhs[str(h)] = {
            "hidden": h,
            "param_count": vp.EXPECTED_VALUE_HEAD_PARAMS[h],
            "train_count": 1,
            "train_seconds": 1.0,
            "train_info": {
                "n_real_latents": 2048, "n_imagined_latents": 4000,
                "sigma": 8.0, "steps": 1500, "initial_mse": 1.0,
                "final_mse": 0.8,
            },
            "diagnostics": {
                "value_real_corr": real,
                "value_imag1_corr": imag,
            },
            "used_by_options": [
                f"value_only_h{h}", f"reward_plus_value_h{h}"],
            "param_digest_before_planning": "a" * 64,
            "param_digest_after_planning": "a" * 64,
            "params_unchanged_after_planning": True,
        }
    return {
        "seed": int(seed),
        "status": "completed",
        "steps": 600,
        "world_model": _wm_dict(),
        "train_episodes": 64,
        "train_transitions": 2048,
        "param_count": 219461,
        "reward_head_param_count": 2497,
        "train_seconds": 10.0,
        "train_history_summary": {},
        "world_model_diagnostics": {
            "action_explained_latent_variance_fraction": 0.01,
            "predictor_action_to_state_variance_ratio": 0.005,
            "pred_mse_1step": 0.2,
            "copy_latent_mse_1step": 0.2,
            "pred_norm_mse": 1.0,
        },
        "representation_diagnostics": {
            "z_effective_rank": 2.6,
            "h_effective_rank": 3.1,
            "pred_z_effective_rank": 2.7,
            "pred_h_effective_rank": 3.2,
        },
        "reward_head_precheck": {
            "n": 1024, "n_eat": 100, "n_non_eat": 924,
            "corr": float(reward_corr), "auc": 0.80, "mse": 0.01,
            "r2": 0.20, "target_mean": 0.1, "pred_mean": 0.1,
            "mean_pred_eat": 0.3, "mean_pred_non_eat": 0.05,
            "finite": True,
        },
        "value_heads": vhs,
        "strict_view_permission_check": {
            "passed": True, "checks": {"allows_encode": True,
                                       "forbids_reward_when_disabled": True},
            "errors": [],
        },
        "model_param_digest_before_planning": "b" * 64,
        "model_param_digest_after_planning": "b" * 64,
        "model_params_unchanged_after_planning": True,
        "reuse_audit": _reuse_audit(),
        "total_seed_seconds": 15.0,
    }


def _run(option_id, seed, pellets, dist=15.0, plan_seconds=2.0):
    spec = vp.OPTION_SPECS[option_id]
    k = int(round(float(pellets) * 24))
    vals = [1] * k + [0] * (24 - k)
    mean_p = float(sum(vals)) / 24.0
    use_value = bool(spec["use_value_head"])
    return {
        "option_id": option_id,
        "option_order_index": int(spec["option_order_index"]),
        "scorer": spec["scorer"],
        "value_head_hidden": spec["value_head_hidden"],
        "value_head_param_count": spec["value_head_param_count"],
        "use_value_head": use_value,
        "use_reward_head": bool(spec["use_reward_head"]),
        "reward_value_weight": spec["reward_value_weight"],
        "strict_view_allow_reward": bool(spec["allow_reward"]),
        "seed": int(seed),
        "status": "completed",
        "world_model": _wm_dict(),
        "world_model_param_digest": "c" * 64,
        "value_head_reused_from": (
            f"value_heads.{spec['value_head_hidden']}" if use_value else None),
        "value_head_train_count": 1 if use_value else None,
        "value_head_param_digest": "d" * 64 if use_value else None,
        "value_head_train_seconds": 1.0 if use_value else None,
        "metrics": {
            vp.METRIC_PLAN: mean_p,
            vp.METRIC_DIST: float(dist),
        },
        "diagnostics": {
            vp.METRIC_VALUE_REAL: 0.55 if use_value else None,
            vp.METRIC_VALUE_IMAG: 0.40 if use_value else None,
            vp.METRIC_REWARD_CORR: 0.35,
            vp.METRIC_REWARD_AUC: 0.80,
            vp.METRIC_REWARD_R2: 0.20,
            vp.METRIC_REWARD_MSE: 0.01,
        },
        "per_episode_pellets": vals,
        "mean_distance_per_episode": [float(dist)] * 24,
        "action_histogram": [0.2, 0.2, 0.2, 0.2, 0.2],
        "plan_seconds": float(plan_seconds),
    }


def _synth_result(mode, plan_by_option, complete=True):
    seeds = [vp.HEALTHCHECK_SEED] if mode == "healthcheck" else list(vp.SEEDS)
    options = (list(vp.HEALTHCHECK_OPTIONS) if mode == "healthcheck"
               else list(vp.OPTION_ORDER))
    planned = len(seeds) * len(options)
    out = {
        "mode": mode,
        "seeds": seeds,
        "option_order": list(vp.OPTION_ORDER),
        "models": [_model(s) for s in seeds],
        "option_results": {},
        "run_status": {
            "complete": bool(complete),
            "completed_runs": planned,
            "planned_runs": planned,
            "aborted_reason": None,
            "exceeded": False,
            "wall_seconds": 80.0,
        },
        "integrity_before": {
            "frozen_key_files_all_unchanged": True,
            "prior_screening_historical_hashes": {
                "all_unchanged": True, "count": 48},
        },
        "integrity_after": {
            "frozen_key_files_all_unchanged": True,
            "prior_screening_historical_hashes": {
                "all_unchanged": True, "count": 48},
        },
    }
    for oid in options:
        vals = plan_by_option[oid]
        if not isinstance(vals, (list, tuple)):
            vals = [vals] * len(seeds)
        runs = [_run(oid, s, v) for s, v in zip(seeds, vals)]
        if not complete and oid == options[-1]:
            runs = runs[:-1]
        out["option_results"][oid] = {
            "runs": runs,
            "summary": (
                {vp.METRIC_PLAN: sum(float(v) for v in vals) / len(vals),
                 vp.METRIC_DIST: 15.0} if vals else {}),
        }
    return out


def test_constants_option_specs_and_param_counts():
    assert vp.SEEDS == [139, 140, 141]
    assert vp.HEALTHCHECK_SEED == 139
    assert vp.VALUE_HIDDENS == [64, 128, 256]
    assert vp.OPTION_ORDER == [
        "value_only_h64", "value_only_h128", "value_only_h256",
        "reward_only", "reward_plus_value_h64", "reward_plus_value_h128",
        "reward_plus_value_h256",
    ]
    assert len(vp.OPTION_ORDER) == 7
    assert vp.EXPECTED_WORLD_MODEL_PARAMS == 219461
    assert vp.EXPECTED_VALUE_HEAD_PARAMS == {
        64: 6337, 128: 20865, 256: 74497}
    assert vp.EXPECTED_REWARD_HEAD_PARAMS == 2497
    for i, oid in enumerate(vp.OPTION_ORDER):
        spec = vp.OPTION_SPECS[oid]
        assert spec["option_order_index"] == i
        if oid.startswith("value_only"):
            assert spec["use_value_head"] and not spec["use_reward_head"]
            assert spec["allow_reward"] is False
            assert spec["reward_value_weight"] is None
        elif oid == "reward_only":
            assert not spec["use_value_head"] and spec["use_reward_head"]
            assert spec["allow_reward"] is True
            assert spec["value_head_hidden"] is None
        else:
            assert spec["use_value_head"] and spec["use_reward_head"]
            assert spec["allow_reward"] is True
            assert spec["reward_value_weight"] == 1.0
            assert spec["value_head_hidden"] in vp.VALUE_HIDDENS
    cfg = vp.FIXED_CONFIG
    assert (cfg["steps"], cfg["batch"], cfg["lr"]) == (600, 128, 3e-4)
    assert cfg["rollout_steps"] == 0
    assert cfg["sigreg_m"] == 128
    assert cfg["train_episodes"] == 64 and cfg["train_ep_len"] == 32
    assert cfg["train_seed"] == 12345
    assert cfg["value_sigma"] == 8.0
    assert cfg["value_imagined"] == 4000
    assert cfg["value_max_rollout"] == 5
    assert cfg["value_steps"] == 1500
    assert cfg["value_batch"] == 128 and cfg["value_lr"] == 1e-3
    assert cfg["value_seed"] == 0
    assert cfg["value_hiddens"] == [64, 128, 256]
    assert cfg["plan_episodes"] == 24 and cfg["plan_ep_len"] == 64
    assert cfg["plan_seed"] == 9000
    assert cfg["plan_horizon"] == 4
    assert cfg["plan_n_samples"] == 64
    assert cfg["plan_n_elite"] == 16
    assert cfg["plan_n_iters"] == 3
    assert cfg["plan_gamma"] == 1.0
    assert cfg["reward_value_weight"] == 1.0
    assert cfg["value_score_mode"] == "sum"
    assert cfg["reward_score_mode"] == "sum"
    assert cfg["max_seconds"] == 1800.0


def test_protocol_pre_registered_and_frozen_hashes_intact():
    path = os.path.join(ROOT, vp.PROTOCOL_REL)
    assert os.path.exists(path)
    text = open(path, "r", encoding="utf-8").read()
    for token in (
            "seeds 139–141", "original", "residual", "64 episodes",
            "2048 transitions", "219,461", "600 training steps",
            "value_only_h64", "value_only_h128", "value_only_h256",
            "reward_only", "reward_plus_value_h64",
            "reward_plus_value_h128", "reward_plus_value_h256",
            "hidden=64", "hidden=128", "hidden=256",
            "6,337", "20,865", "74,497", "2,497",
            "21 planning runs", "pre-action", "β=1.0", "β = 1.0",
            "VALUE_HEAD_CAPACITY_IMPROVES_BOTH_SCORERS",
            "VALUE_HEAD_CAPACITY_IMPROVES_ONE_SCORER",
            "NO_VALUE_HEAD_CAPACITY_IMPROVEMENT",
            "NON_VALUE_SCORING_BEATS_BEST_VALUE_ONLY",
            "BEST_SCORER_IS_VALUE_ONLY_OR_TIED",
            "NEITHER_VALUE_HEAD_CAPACITY_NOR_SCORING_IMPROVES_PLANNING",
            "VALUE_HEAD_CAPACITY_IMPROVES_PLANNING_ONLY",
            "SCORING_IMPROVES_PLANNING_ONLY",
            "BOTH_VALUE_HEAD_CAPACITY_AND_SCORING_IMPROVE_PLANNING",
            "no 0.75 floor", "no p-value", "1800",
            "healthcheck", "diagnostic only"):
        assert token in text, token
    script_sha = vp._sha(os.path.join(
        ROOT, "examples", "sadl_valuehead_planning_compare.py"))
    assert script_sha in text
    assert "ac9a798069c5f53507fecfd17fb8881f7d0f9682e22721ba2af048671018fe75" in text
    snap = vp._integrity_snapshot()
    assert snap["frozen_key_files_all_unchanged"] is True
    assert len(vp.FROZEN_HASHES) >= 49
    assert len(snap["frozen_key_files"]) >= 49
    assert snap["prior_screening_historical_hashes"]["all_unchanged"] is True
    assert snap["prior_screening_historical_hashes"]["count"] == 48
    assert vp._integrity_ok(snap) is True


def test_stage1_selection_validation_real_and_mutated():
    path = os.path.join(ROOT, vp.STAGE1_RESULTS_REL)
    with open(path, "r", encoding="utf-8") as f:
        stage1 = json.load(f)
    sha = vp._sha(path)
    info = vp.validate_stage1_selection(stage1, sha)
    assert info["source_stage1_selected_config_id"] == "original"
    assert info["source_sha256"] == vp.STAGE1_RESULTS_SHA256
    assert info["frozen_selected_config"]["param_count"] == 219461
    with pytest.raises(ValueError):
        vp.validate_stage1_selection(stage1, "0" * 64)
    bad = copy.deepcopy(stage1)
    bad["best_world_model"]["selected_config_id"] = "data_only"
    with pytest.raises(ValueError):
        vp.validate_stage1_selection(bad, sha)
    bad2 = copy.deepcopy(stage1)
    bad2["best_world_model"]["selected_config"]["param_count"] = 451973
    with pytest.raises(ValueError):
        vp.validate_stage1_selection(bad2, sha)
    bad3 = copy.deepcopy(stage1)
    bad3["best_world_model"]["selection"]["selection_reason"] = "tie"
    with pytest.raises(ValueError):
        vp.validate_stage1_selection(bad3, sha)


def test_select_best_option_unique_and_tie_break():
    vals = {
        "value_only_h64": 0.3, "value_only_h128": 0.4,
        "value_only_h256": 0.35, "reward_only": 0.38,
        "reward_plus_value_h64": 0.2, "reward_plus_value_h128": 0.3,
        "reward_plus_value_h256": 0.25,
    }
    sel = vp.select_best_option(vals)
    assert sel["selected_option_id"] == "value_only_h128"
    assert sel["selection_reason"] == (
        "unique_highest_mean_pellets_per_episode")
    assert sel["candidates"] == ["value_only_h128"]
    vo = vp.select_best_option(
        vals, order=vp.VALUE_ONLY_OPTIONS, group="value_only")
    assert vo["selected_option_id"] == "value_only_h128"
    rpv = vp.select_best_option(
        vals, order=vp.REWARD_PLUS_VALUE_OPTIONS,
        group="reward_plus_value")
    assert rpv["selected_option_id"] == "reward_plus_value_h128"
    tie_vals = {oid: 0.5 for oid in vp.OPTION_ORDER}
    tie_vals["reward_plus_value_h256"] = 0.5 + 5e-13
    tie = vp.select_best_option(tie_vals)
    assert tie["selected_option_id"] == "value_only_h64"
    assert tie["selection_reason"] == "tie_broken_by_fixed_option_order"
    # Diagnostics are not an input to selection at all.
    assert set(tie["inputs"].keys()) == {"mean_pellets_per_episode"}
    # Explicit two-way tie inside one scorer group is broken by fixed order.
    tie2 = {oid: 0.2 for oid in vp.OPTION_ORDER}
    tie2["reward_plus_value_h128"] = 0.4
    tie2["reward_plus_value_h256"] = 0.4 + 2e-13
    sel2 = vp.select_best_option(
        tie2, order=vp.REWARD_PLUS_VALUE_OPTIONS, group="reward_plus_value")
    assert sel2["selected_option_id"] == "reward_plus_value_h128"
    assert sel2["selection_reason"] == "tie_broken_by_fixed_option_order"
    assert sel2["candidates"] == [
        "reward_plus_value_h128", "reward_plus_value_h256"]


def test_decide_all_four_verdicts_and_incomplete():
    # Both-value-head-capacity and scoring improve (integer pellets per 24).
    plan_both = {
        "value_only_h64": 1 / 6, "value_only_h128": 1 / 3,
        "value_only_h256": 1 / 4, "reward_only": 1 / 2,
        "reward_plus_value_h64": 1 / 6, "reward_plus_value_h128": 1 / 2,
        "reward_plus_value_h256": 1 / 4,
    }
    d = vp.decide(_synth_result("formal", plan_both))
    assert d["complete"] is True
    assert d["verdict"] == "BOTH_VALUE_HEAD_CAPACITY_AND_SCORING_IMPROVE_PLANNING"
    assert d["value_head_capacity_verdict"] == (
        "VALUE_HEAD_CAPACITY_IMPROVES_BOTH_SCORERS")
    assert d["scoring_verdict"] == "NON_VALUE_SCORING_BEATS_BEST_VALUE_ONLY"
    assert d["best_scoring_option_id"] == "reward_only"
    assert d["value_head_capacity_effect_value_only"] == pytest.approx(1 / 6)
    assert d["value_head_capacity_effect_reward_plus_value"] == pytest.approx(1 / 3)
    assert d["reward_only_minus_best_value_only"] == pytest.approx(1 / 6)

    # Neither: all tied -> fixed order best value_only_h64.
    plan_none = {oid: 0.25 for oid in vp.OPTION_ORDER}
    d0 = vp.decide(_synth_result("formal", plan_none))
    assert d0["verdict"] == (
        "NEITHER_VALUE_HEAD_CAPACITY_NOR_SCORING_IMPROVES_PLANNING")
    assert d0["value_head_capacity_verdict"] == (
        "NO_VALUE_HEAD_CAPACITY_IMPROVEMENT")
    assert d0["scoring_verdict"] == "BEST_SCORER_IS_VALUE_ONLY_OR_TIED"
    assert d0["best_scoring_option_id"] == "value_only_h64"
    assert d0["best_value_only_option"]["selection_reason"] == (
        "tie_broken_by_fixed_option_order")

    # Capacity only, one scorer.
    plan_cap = {oid: 0.2 for oid in vp.OPTION_ORDER}
    plan_cap["value_only_h128"] = 0.4
    dc = vp.decide(_synth_result("formal", plan_cap))
    assert dc["value_head_capacity_verdict"] == (
        "VALUE_HEAD_CAPACITY_IMPROVES_ONE_SCORER")
    assert dc["verdict"] == "VALUE_HEAD_CAPACITY_IMPROVES_PLANNING_ONLY"
    assert dc["best_scoring_option_id"] == "value_only_h128"

    # Capacity only, both scorers.
    plan_cap2 = {oid: 0.2 for oid in vp.OPTION_ORDER}
    plan_cap2["value_only_h128"] = 0.4
    plan_cap2["reward_plus_value_h256"] = 0.35
    dc2 = vp.decide(_synth_result("formal", plan_cap2))
    assert dc2["value_head_capacity_verdict"] == (
        "VALUE_HEAD_CAPACITY_IMPROVES_BOTH_SCORERS")
    assert dc2["verdict"] == "VALUE_HEAD_CAPACITY_IMPROVES_PLANNING_ONLY"
    assert dc2["best_scoring_option_id"] == "value_only_h128"

    # Scoring only (reward_only beats; reward+value flat across hiddens).
    plan_sc = {oid: 1 / 6 for oid in vp.OPTION_ORDER}
    plan_sc["reward_only"] = 1 / 2
    plan_sc["reward_plus_value_h64"] = 1 / 4
    plan_sc["reward_plus_value_h128"] = 1 / 4
    plan_sc["reward_plus_value_h256"] = 1 / 4
    ds = vp.decide(_synth_result("formal", plan_sc))
    assert ds["value_head_capacity_verdict"] == (
        "NO_VALUE_HEAD_CAPACITY_IMPROVEMENT")
    assert ds["scoring_verdict"] == "NON_VALUE_SCORING_BEATS_BEST_VALUE_ONLY"
    assert ds["verdict"] == "SCORING_IMPROVES_PLANNING_ONLY"
    assert ds["best_scoring_option_id"] == "reward_only"

    # Scoring only via reward_plus_value beating best value_only.
    plan_sc2 = {oid: 1 / 6 for oid in vp.OPTION_ORDER}
    plan_sc2["reward_plus_value_h64"] = 1 / 3
    plan_sc2["reward_plus_value_h128"] = 1 / 3
    plan_sc2["reward_plus_value_h256"] = 1 / 3
    ds2 = vp.decide(_synth_result("formal", plan_sc2))
    assert ds2["best_scoring_option_id"] == "reward_plus_value_h64"
    assert ds2["verdict"] == "SCORING_IMPROVES_PLANNING_ONLY"

    # Incomplete runs: no statement from partial data.
    inc = _synth_result("formal", plan_both, complete=False)
    di = vp.decide(inc)
    assert di["complete"] is False
    assert di["verdict"] == "INCOMPLETE"
    assert di["bottleneck_verdict"] == "INCOMPLETE"
    assert di["best_overall_option"] is None
    assert di["mean_pellets_by_option"] is None


def test_evaluate_option_dispatch_strict_view_and_beta(monkeypatch):
    calls = []
    views = []

    class FakeView:
        def __init__(self, model, allow_reward=True):
            self.model = model
            self.allow_reward = allow_reward
            views.append(self)

    def fake_plan(view, frame, **kwargs):
        calls.append({"view": view, "frame": frame, **kwargs})
        return 0

    def fake_eval(make_action, episodes, ep_len, plan_seed):
        assert (episodes, ep_len, plan_seed) == (24, 64, 9000)
        for ep_i in range(2):
            action_fn = make_action(ep_i)
            for step in range(2):
                action_fn(None, step)
        return {"pellets_per_episode": 1.5,
                "mean_distance_px": 12.0,
                "per_episode_pellets": [1] * 24,
                "mean_distance_per_episode": [12.0] * 24,
                "action_histogram": [0.2] * 5}

    monkeypatch.setattr(vp.lpe, "_PlanningModelView", FakeView)
    monkeypatch.setattr(vp, "plan_latent_cem", fake_plan)
    monkeypatch.setattr(vp.lpe, "evaluate_policy", fake_eval)

    model = object()
    sentinel_head = object()
    for oid in vp.OPTION_ORDER:
        calls.clear()
        views.clear()
        out = vp._evaluate_option(model, sentinel_head, oid)
        assert out["pellets_per_episode"] == 1.5
        assert len(views) == 1
        spec = vp.OPTION_SPECS[oid]
        assert views[0].model is model
        assert views[0].allow_reward is spec["allow_reward"]
        assert len(calls) == 4
        for i, call in enumerate(calls):
            assert call["view"] is views[0]
            assert call["horizon"] == 4
            assert call["n_samples"] == 64
            assert call["n_elite"] == 16
            assert call["n_iters"] == 3
            assert call["gamma"] == 1.0
            assert call["seed"] == vp.lpe._decision_seed(
                9000, i // 2, i % 2)
            if spec["scorer"] == "value_only":
                assert call["value_head"] is sentinel_head
                assert "use_reward_head" not in call
                assert "reward_value_weight" not in call
                assert call["value_score_mode"] == "sum"
            elif spec["scorer"] == "reward_only":
                assert "value_head" not in call
                assert call["use_reward_head"] is True
                assert call["reward_score_mode"] == "sum"
            else:
                assert call["value_head"] is sentinel_head
                assert call["use_reward_head"] is True
                assert call["reward_value_weight"] == 1.0
                assert call["value_score_mode"] == "sum"
                assert call["reward_score_mode"] == "sum"


def test_healthcheck_validator_healthy_and_mutations():
    plan = {oid: 0.5 for oid in vp.OPTION_ORDER}
    res = _synth_result("healthcheck", plan)
    hc = vp.validate_healthcheck(res)
    assert hc["passed"] is True
    assert hc["technical_only"] is True
    assert len(hc["checks"]) == 13
    assert len(hc["expected_runs"]) == 7
    assert all(r["seed"] == 139 for r in hc["expected_runs"])

    bad = copy.deepcopy(res)
    bad["models"][0]["param_count"] = 451973
    assert vp.validate_healthcheck(bad)["passed"] is False

    bad2 = copy.deepcopy(res)
    bad2["option_results"]["value_only_h64"]["runs"] = []
    assert vp.validate_healthcheck(bad2)["passed"] is False

    bad3 = copy.deepcopy(res)
    bad3["models"][0]["reuse_audit"]["value_heads_trained"] = 2
    assert vp.validate_healthcheck(bad3)["passed"] is False

    bad4 = copy.deepcopy(res)
    bad4["models"][0]["value_heads"]["128"]["diagnostics"][
        "value_real_corr"] = float("nan")
    assert vp.validate_healthcheck(bad4)["passed"] is False

    bad5 = copy.deepcopy(res)
    bad5["models"][0]["value_heads"]["64"][
        "param_digest_after_planning"] = "e" * 64
    assert vp.validate_healthcheck(bad5)["passed"] is False

    bad6 = copy.deepcopy(res)
    bad6["option_results"]["reward_only"]["runs"][0][
        "value_head_param_digest"] = "d" * 64
    assert vp.validate_healthcheck(bad6)["passed"] is False

    bad7 = copy.deepcopy(res)
    bad7["integrity_after"]["frozen_key_files_all_unchanged"] = False
    assert vp.validate_healthcheck(bad7)["passed"] is False

    bad8 = copy.deepcopy(res)
    bad8["mode"] = "formal"
    assert vp.validate_healthcheck(bad8)["passed"] is False
