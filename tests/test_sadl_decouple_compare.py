"""Tests for stage 1: seeds 136-138 2x2 data/capacity decoupling."""

import copy
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

import sadl_decouple_compare as sd  # noqa: E402
import sadl_v2_compare as v2  # noqa: E402
from tiny_jepa import TinyJEPA  # noqa: E402


def _param_count(model):
    return sum(
        int(p.size)
        for name in ("enc", "pred", "reward", "dec", "pellet", "agenth")
        for p, _ in model.nets[name].params_and_grads())


def _run(config_id, seed, pellets, pred_norm=1.0, train_seconds=10.0):
    spec = sd.CONFIG_SPECS[config_id]
    m = {
        sd.METRIC_PLAN: float(pellets),
        sd.METRIC_DIST: 15.0,
        sd.METRIC_PRED: float(pred_norm),
        sd.METRIC_PRED_RAW: 0.2 * pred_norm,
        sd.METRIC_COPY_RAW: 0.2,
        "action_explained_latent_variance_fraction": 0.01,
        "predictor_action_to_state_variance_ratio": 0.005,
        "value_real_corr": 0.55,
        "value_imag1_corr": 0.4,
        "z_effective_rank": 2.6,
        "h_effective_rank": 3.1,
        "pred_z_effective_rank": 2.7,
        "pred_h_effective_rank": 3.2,
    }
    n_one = int(round(pellets * 24))
    return {
        "config_id": config_id,
        "seed": seed,
        "steps": 600,
        "data_tier": spec["data_tier"],
        "train_episodes": spec["train_episodes"],
        "train_transitions": spec["train_episodes"] * 32,
        "capacity": spec["capacity"],
        "arm": spec["arm"],
        "train_kwargs": dict(spec["train_kwargs"]),
        "param_count": sd.EXPECTED_PARAM_COUNTS[spec["capacity"]],
        "value_head_hidden": 64,
        "value_head_param_count": 6337,
        "metrics": m,
        "train_seconds": train_seconds,
        "value_head_seconds": 2.0,
        "diagnostics_seconds": 1.5,
        "plan_seconds": 3.0,
        "total_seconds": train_seconds + 6.5,
        "per_episode_pellets": [1] * n_one + [0] * (24 - n_one),
        "mean_distance_per_episode": [15.0] * 24,
        "action_histogram": {"0": 1},
    }


def _synth_formal(plan_by_cid, pred_norm_by_cid=None, complete=True):
    pred_norm_by_cid = pred_norm_by_cid or {}
    out = {
        "mode": "formal",
        "best_world_model": None,
        "run_status": {"complete": complete, "completed_runs": 12,
                       "planned_runs": 12, "aborted_reason": None,
                       "exceeded": False},
        "config_results": {},
    }
    for cid in sd.CONFIG_ORDER:
        vals = plan_by_cid[cid]
        pns = pred_norm_by_cid.get(cid, [1.0, 1.0, 1.0])
        runs = [_run(cid, seed, v, pn)
                for seed, v, pn in zip(sd.SEEDS, vals, pns)]
        if not complete and cid == sd.CONFIG_ORDER[-1]:
            runs = runs[:-1]
        out["config_results"][cid] = {
            "runs": runs,
            "summary": v2._summary_numeric(runs),
            "cost_summary": v2._cost_summary(runs),
        }
    return out


def test_constants_and_implemented_architecture_align():
    assert sd.SEEDS == [136, 137, 138]
    assert sd.HEALTHCHECK_SEED == 136
    assert sd.HEALTHCHECK_CONFIGS == ["original", "both"]
    assert sd.CONFIG_ORDER == [
        "original", "data_only", "capacity_only", "both"]
    expected = {
        "original": (64, "default"),
        "data_only": (256, "default"),
        "capacity_only": (64, "expanded"),
        "both": (256, "expanded"),
    }
    for cid, (episodes, capacity) in expected.items():
        spec = sd.CONFIG_SPECS[cid]
        assert spec["train_episodes"] == episodes
        assert spec["capacity"] == capacity
        assert spec["arm"] == "residual"
        assert spec["train_kwargs"] == {
            "pred_residual": True, "capacity": capacity}
        assert sd.EXPECTED_TRAIN_EPISODES[cid] == episodes
        assert sd.EXPECTED_CAPACITY[cid] == capacity
    cfg = sd.FIXED_CONFIG
    assert cfg["steps"] == 600
    assert cfg["batch"] == 128
    assert cfg["lr"] == 3e-4
    assert cfg["rollout_steps"] == 0
    assert cfg["sigreg_m"] == 128
    assert cfg["train_ep_len"] == 32
    assert cfg["train_seed"] == 12345
    assert cfg["eval_episodes"] == 16 and cfg["eval_ep_len"] == 32
    assert cfg["eval_seed"] == 54321
    assert cfg["plan_episodes"] == 24 and cfg["plan_ep_len"] == 64
    assert cfg["plan_seed"] == 9000
    assert cfg["plan_horizon"] == 4
    assert cfg["plan_n_samples"] == 64
    assert cfg["plan_n_elite"] == 16
    assert cfg["plan_n_iters"] == 3
    assert cfg["plan_gamma"] == 1.0
    assert cfg["value_score_mode"] == "sum"
    assert cfg["allow_reward"] is False
    assert cfg["value_hidden"] == 64
    assert cfg["value_seed"] == 0
    assert cfg["max_seconds"] == 2400.0
    default = TinyJEPA(seed=0, pred_residual=True)
    expanded = TinyJEPA(seed=0, pred_residual=True, capacity="expanded")
    assert _param_count(default) == 219461
    assert _param_count(expanded) == 451973
    assert sd.EXPECTED_PARAM_COUNTS == {
        "default": 219461, "expanded": 451973}
    assert sd.EXPECTED_VALUE_HEAD_HIDDEN == 64
    assert sd.EXPECTED_VALUE_HEAD_PARAMS == 6337


def test_protocol_pre_registered_and_frozen_hashes_intact():
    path = os.path.join(ROOT, sd.PROTOCOL_REL)
    assert os.path.exists(path)
    text = open(path, "r", encoding="utf-8").read()
    for token in (
            "seeds 136–138", "original", "data_only", "capacity_only", "both",
            "64 episodes", "256 episodes", "2048", "8192",
            "219,461", "451,973", "600 training steps", "rollout_steps=0",
            "hidden=64", "24 episodes × 64 steps", "plan_seed=9000",
            "pred_norm_mse", "diagnostic only", "no 0.75 floor",
            "no p-value", "2400", "healthcheck", "select_best",
            "DATA_ONLY_EFFECTIVE_DESCRIPTIVE",
            "CAPACITY_ONLY_EFFECTIVE_DESCRIPTIVE",
            "BOTH_DATA_AND_CAPACITY_EFFECTIVE_DESCRIPTIVE",
            "NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE"):
        assert token in text, token
    # The protocol is immutable and keeps the pre-registration hashes.  The
    # formal script is unchanged after pre-registration; make_summary.py was
    # fixed post-run (figure/text only, disclosed in report.md), so assert
    # the pre-registered make_summary hash token rather than its current hash.
    assert sd._sha(os.path.join(ROOT, "examples",
                                "sadl_decouple_compare.py")) in text
    assert "3ac8bbf62980586920807852dc1feb4901ea962e5791da41dc42428dc4889196" in text
    assert "76d93b840699c82a8f9435278a4220220fa82316334fe49b38d7a50c8afae4de" in text
    snap = sd._integrity_snapshot()
    assert snap["frozen_key_files_all_unchanged"]
    assert len(snap["frozen_key_files"]) >= 31
    assert snap["prior_screening_historical_hashes"]["all_unchanged"]
    assert snap["prior_screening_historical_hashes"]["count"] == 48
    assert "experiments/sadl_capacity_compare/results.json" in sd.FROZEN_HASHES
    assert "examples/sadl_capacity_compare.py" in sd.FROZEN_HASHES
    assert "experiments/sadl_budget_compare/results.json" in sd.FROZEN_HASHES


def test_synthetic_analysis_data_only_effective_and_tie_break():
    plan = {
        "original": [0.2, 0.2, 0.2],
        "data_only": [0.4, 0.4, 0.4],
        "capacity_only": [0.2, 0.2, 0.2],
        "both": [0.4, 0.4, 0.4],
    }
    pred = {
        "original": [1.0, 1.0, 1.0],
        "data_only": [0.9, 0.9, 0.9],
        "capacity_only": [1.0, 1.0, 1.0],
        "both": [1.1, 1.1, 1.1],
    }
    res = _synth_formal(plan, pred)
    analysis = sd.compute_analysis(res)
    assert analysis["all_configs_complete"]
    assert analysis["by_config"]["data_only"]["arm_means"][
        sd.METRIC_PLAN]["mean"] == pytest.approx(0.4)
    assert analysis["comparisons"]["data_only_vs_original"][
        "primary_planning_comparison"]["second_minus_first_mean"] == (
            pytest.approx(0.2))
    assert analysis["comparisons"]["both_vs_capacity_only"][
        "primary_planning_comparison"]["second_minus_first_mean"] == (
            pytest.approx(0.2))
    diag = analysis["comparisons"]["data_only_vs_original"][
        "diagnostic_comparisons"][sd.METRIC_PRED]
    assert diag["higher_is_better"] is False
    assert diag["mean_difference_improvement_direction"] == pytest.approx(0.1)
    dec = sd.decide(res, analysis)
    assert dec["complete"]
    assert dec["verdict"] == "DATA_ONLY_EFFECTIVE_DESCRIPTIVE"
    assert dec["data_main_effect"] == pytest.approx(0.2)
    assert dec["capacity_main_effect"] == pytest.approx(0.0)
    assert dec["data_main_effect_positive"] is True
    assert dec["capacity_main_effect_positive"] is False
    assert dec["interaction_primary_descriptive"] == pytest.approx(0.0)
    assert dec["single_factor_verdict"] == (
        "DATA_ONLY_BETTER_THAN_CAPACITY_ONLY")
    best = dec["best_world_model_selection"]
    assert best["status"] == "SELECTED"
    # data_only and both tie on mean pellets; lower pred_norm_mse picks data_only.
    assert best["selected_config_id"] == "data_only"
    assert best["selection"]["selection_reason"] == (
        "tie_on_mean_pellets_broken_by_lower_mean_pred_norm_mse")
    assert res["best_world_model"] is None  # decide never mutates input


def test_synthetic_capacity_only_and_both_effective():
    cap_plan = {
        "original": [0.2, 0.2, 0.2],
        "data_only": [0.2, 0.2, 0.2],
        "capacity_only": [0.5, 0.5, 0.5],
        "both": [0.5, 0.5, 0.5],
    }
    res = _synth_formal(cap_plan)
    dec = sd.decide(res)
    assert dec["verdict"] == "CAPACITY_ONLY_EFFECTIVE_DESCRIPTIVE"
    assert dec["data_main_effect"] == pytest.approx(0.0)
    assert dec["capacity_main_effect"] == pytest.approx(0.3)
    assert dec["single_factor_verdict"] == (
        "CAPACITY_ONLY_BETTER_THAN_DATA_ONLY")
    # capacity_only/both tie mean+pred_norm+params -> fixed order picks capacity_only.
    assert dec["best_world_model_selection"]["selected_config_id"] == (
        "capacity_only")
    assert dec["best_world_model_selection"]["selection"][
        "selection_reason"] == "tie_broken_by_fixed_config_order"

    both_plan = {
        "original": [0.2, 0.2, 0.2],
        "data_only": [0.35, 0.35, 0.35],
        "capacity_only": [0.4, 0.4, 0.4],
        "both": [0.55, 0.55, 0.55],
    }
    dec2 = sd.decide(_synth_formal(both_plan))
    assert dec2["verdict"] == "BOTH_DATA_AND_CAPACITY_EFFECTIVE_DESCRIPTIVE"
    assert dec2["data_main_effect"] == pytest.approx(0.15)
    assert dec2["capacity_main_effect"] == pytest.approx(0.2)
    assert dec2["best_world_model_selection"]["selected_config_id"] == "both"
    assert dec2["best_world_model_selection"]["selection"][
        "selection_reason"] == "unique_highest_mean_pellets_per_episode"


def test_select_best_rule_and_tolerance():
    order = ["original", "data_only", "capacity_only", "both"]
    params = {"original": 219461, "data_only": 219461,
              "capacity_only": 451973, "both": 451973}
    # All tied within tolerance -> fixed order first.
    sel = sd.select_best_from_means(
        {"original": 0.3, "data_only": 0.3 + 5e-13,
         "capacity_only": 0.3 - 5e-13, "both": 0.3},
        {"original": 1.0, "data_only": 1.0, "capacity_only": 1.0, "both": 1.0},
        params, order=order)
    assert sel["selected_config_id"] == "original"
    assert sel["selection_reason"] == (
        "tie_on_mean_pellets_and_pred_norm_mse_narrowed_by_fewer_parameters_"
        "then_fixed_config_order")
    # Complete tie including parameters -> fixed config order.
    sel0 = sd.select_best_from_means(
        {"original": 0.3, "data_only": 0.3,
         "capacity_only": 0.3, "both": 0.3},
        {"original": 1.0, "data_only": 1.0,
         "capacity_only": 1.0, "both": 1.0},
        {"original": 100, "data_only": 100,
         "capacity_only": 100, "both": 100}, order=order)
    assert sel0["selected_config_id"] == "original"
    assert sel0["selection_reason"] == "tie_broken_by_fixed_config_order"
    # Lower pred_norm breaks mean tie.
    sel2 = sd.select_best_from_means(
        {"original": 0.3, "data_only": 0.3, "capacity_only": 0.3, "both": 0.3},
        {"original": 1.0, "data_only": 1.0, "capacity_only": 0.8, "both": 0.9},
        params, order=order)
    assert sel2["selected_config_id"] == "capacity_only"
    assert sel2["selection_reason"] == (
        "tie_on_mean_pellets_broken_by_lower_mean_pred_norm_mse")
    # Fewer params breaks mean+pred tie.
    sel3 = sd.select_best_from_means(
        {"original": 0.3, "data_only": 0.2, "capacity_only": 0.3, "both": 0.2},
        {"original": 0.9, "data_only": 1.0, "capacity_only": 0.9, "both": 1.0},
        params, order=order)
    assert sel3["selected_config_id"] == "original"
    assert sel3["selection_reason"] == (
        "tie_on_mean_pellets_and_pred_norm_mse_broken_by_fewer_parameters")
    # Still tied after fewer parameters -> fixed order within remaining ties.
    sel3b = sd.select_best_from_means(
        {"original": 0.3, "data_only": 0.3, "capacity_only": 0.3, "both": 0.3},
        {"original": 0.9, "data_only": 0.9, "capacity_only": 0.9, "both": 0.9},
        params, order=order)
    assert sel3b["selected_config_id"] == "original"
    assert sel3b["selection_reason"] == (
        "tie_on_mean_pellets_and_pred_norm_mse_narrowed_by_fewer_parameters_"
        "then_fixed_config_order")
    # Diagnostics cannot affect a unique highest mean.
    sel4 = sd.select_best_from_means(
        {"original": 0.2, "data_only": 0.4, "capacity_only": 0.3, "both": 0.5},
        {"original": 0.1, "data_only": 0.1, "capacity_only": 0.1, "both": 9.0},
        params, order=order)
    assert sel4["selected_config_id"] == "both"
    assert sel4["selection_reason"] == (
        "unique_highest_mean_pellets_per_episode")


def test_decide_neither_and_incomplete():
    flat = {cid: [0.3, 0.3, 0.3] for cid in sd.CONFIG_ORDER}
    dec = sd.decide(_synth_formal(flat))
    assert dec["verdict"] == "NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE"
    assert dec["single_factor_verdict"] == "DATA_ONLY_TIED_WITH_CAPACITY_ONLY"
    assert dec["best_world_model_selection"]["selected_config_id"] == (
        "original")
    inc = _synth_formal(flat, complete=False)
    inc["run_status"]["complete"] = False
    d_inc = sd.decide(inc)
    assert d_inc["verdict"] == "INCOMPLETE"
    assert d_inc["complete"] is False
    assert d_inc["factor_verdict"] == "INCOMPLETE"
    assert d_inc["data_main_effect"] is None
    assert d_inc["best_world_model_selection"]["status"] == "INCOMPLETE"
    assert d_inc["best_world_model_selection"]["selected_config_id"] is None


def _health_result():
    ok_snap = {
        "frozen_key_files_all_unchanged": True,
        "prior_screening_historical_hashes": {"all_unchanged": True},
    }
    runs = {}
    for cid, pellets in (("original", 0.5), ("both", 0.75)):
        run = _run(cid, sd.HEALTHCHECK_SEED, pellets)
        n_one = int(round(pellets * 24))
        run["per_episode_pellets"] = [1] * n_one + [0] * (24 - n_one)
        runs[cid] = {"runs": [run]}
    return {
        "mode": "healthcheck",
        "run_status": {"complete": True, "completed_runs": 2,
                       "planned_runs": 2, "aborted_reason": None,
                       "exceeded": False, "wall_seconds": 50.0},
        "integrity_before": ok_snap,
        "integrity_after": ok_snap,
        "config_results": runs,
    }


def test_healthcheck_validator_healthy_and_mutations():
    res = _health_result()
    hc = sd.validate_healthcheck(res)
    assert hc["passed"] is True
    assert hc["technical_only"] is True
    assert hc["expected_runs"] == [
        {"seed": 136, "config_id": "original", "steps": 600},
        {"seed": 136, "config_id": "both", "steps": 600},
    ]
    bad = copy.deepcopy(res)
    bad["config_results"]["both"]["runs"][0]["param_count"] = 219461
    assert sd.validate_healthcheck(bad)["passed"] is False
    bad2 = copy.deepcopy(res)
    bad2["config_results"]["original"]["runs"] = []
    assert sd.validate_healthcheck(bad2)["passed"] is False
    bad3 = copy.deepcopy(res)
    bad3["integrity_after"]["frozen_key_files_all_unchanged"] = False
    assert sd.validate_healthcheck(bad3)["passed"] is False
    bad4 = copy.deepcopy(res)
    bad4["config_results"]["both"]["runs"][0]["value_head_hidden"] = 128
    assert sd.validate_healthcheck(bad4)["passed"] is False
