"""Tests for the pre-registered seeds 133-135 data + capacity comparison."""

import copy
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

import sadl_capacity_compare as sc  # noqa: E402
import sadl_planning_recheck as rk  # noqa: E402
import sadl_v2_compare as v2  # noqa: E402
from tiny_jepa import TinyJEPA  # noqa: E402
from tiny_jepa.train import train_on_data, train_on_env  # noqa: E402


def _param_count(model):
    return sum(
        int(p.size)
        for name in ("enc", "pred", "reward", "dec", "pellet", "agenth")
        for p, _ in model.nets[name].params_and_grads())


def _run(config_id, seed, pellets, pred_norm=1.0, train_seconds=10.0):
    spec = sc.CONFIG_SPECS[config_id]
    m = {
        sc.METRIC_PLAN: float(pellets),
        sc.METRIC_DIST: 15.0,
        sc.METRIC_PRED: float(pred_norm),
        sc.METRIC_PRED_RAW: 0.2 * pred_norm,
        sc.METRIC_COPY_RAW: 0.2,
        "action_explained_latent_variance_fraction": 0.01,
        "predictor_action_to_state_variance_ratio": 0.005,
        "value_real_corr": 0.55,
        "value_imag1_corr": 0.4,
        "z_effective_rank": 2.6,
        "h_effective_rank": 3.1,
        "pred_z_effective_rank": 2.7,
        "pred_h_effective_rank": 3.2,
    }
    return {
        "config_id": config_id,
        "seed": seed,
        "steps": 600,
        "data_tier": spec["data_tier"],
        "train_episodes": spec["train_episodes"],
        "train_transitions": spec["train_episodes"] * 32,
        "capacity": spec["capacity"],
        "arm": spec["arm"],
        "param_count": sc.EXPECTED_PARAM_COUNTS[spec["capacity"]],
        "value_head_hidden": 64,
        "value_head_param_count": 6337,
        "metrics": m,
        "train_seconds": train_seconds,
        "value_head_seconds": 2.0,
        "diagnostics_seconds": 1.5,
        "plan_seconds": 3.0,
        "total_seconds": train_seconds + 6.5,
        "per_episode_pellets": ([1] * int(round(pellets * 24))
                                + [0] * (24 - int(round(pellets * 24)))),
        "mean_distance_per_episode": [15.0] * 24,
    }


def _synth_formal(plan_by_cid, pred_norm_by_cid=None, complete=True):
    pred_norm_by_cid = pred_norm_by_cid or {}
    out = {
        "mode": "formal",
        "run_status": {"complete": complete, "completed_runs": 12,
                       "planned_runs": 12, "aborted_reason": None,
                       "exceeded": False},
        "config_results": {},
    }
    for cid in sc.CONFIG_ORDER:
        vals = plan_by_cid[cid]
        pns = pred_norm_by_cid.get(cid, [1.0, 1.0, 1.0])
        runs = [_run(cid, seed, v, pn)
                for seed, v, pn in zip(sc.SEEDS, vals, pns)]
        if not complete and cid == sc.CONFIG_ORDER[-1]:
            runs = runs[:-1]
        out["config_results"][cid] = {"runs": runs}
    return out


def test_constants_and_implemented_architecture_align():
    assert sc.SEEDS == [133, 134, 135]
    assert sc.CONFIG_ORDER == [
        "original_residual", "original_sadl_residual",
        "expanded_residual", "expanded_sadl_residual"]
    for cid, spec in sc.CONFIG_SPECS.items():
        base = dict(v2.TRIAL_ARMS[spec["arm"]])
        base["capacity"] = spec["capacity"]
        assert spec["train_kwargs"] == base
        assert spec["train_episodes"] == (
            64 if spec["data_tier"] == "original" else 256)
        assert spec["capacity"] == (
            "default" if spec["data_tier"] == "original" else "expanded")
    assert sc.FIXED_CONFIG["steps"] == 600
    assert sc.FIXED_CONFIG["batch"] == 128
    assert sc.FIXED_CONFIG["lr"] == 3e-4
    assert sc.FIXED_CONFIG["train_episodes_original"] == 64
    assert sc.FIXED_CONFIG["train_episodes_expanded"] == 256
    assert sc.FIXED_CONFIG["train_ep_len"] == 32
    assert sc.FIXED_CONFIG["value_hidden"] == 64
    assert sc.FIXED_CONFIG["plan_episodes"] == 24
    assert sc.FIXED_CONFIG["plan_ep_len"] == 64
    assert sc.FIXED_CONFIG["plan_seed"] == 9000
    # Parameter counts pinned by the implementation tests.
    default = TinyJEPA(seed=0, pred_residual=True)
    expanded = TinyJEPA(seed=0, pred_residual=True, capacity="expanded")
    assert _param_count(default) == sc.EXPECTED_PARAM_COUNTS["default"] == 219461
    assert _param_count(expanded) == sc.EXPECTED_PARAM_COUNTS["expanded"] == 451973
    assert sc.EXPECTED_VALUE_HEAD_HIDDEN == 64
    assert sc.EXPECTED_VALUE_HEAD_PARAMS == 6337


def test_protocol_pre_registered_and_frozen_hashes_intact():
    path = os.path.join(ROOT, sc.PROTOCOL_REL)
    assert os.path.exists(path)
    text = open(path, "r", encoding="utf-8").read()
    for token in (
            "seeds 133–135", "original_residual", "original_sadl_residual",
            "expanded_residual", "expanded_sadl_residual",
            "64 episodes", "256 episodes", "2048", "8192",
            "219,461", "451,973", "600 training steps",
            "hidden=64", "24 episodes × 64 steps", "plan_seed=9000",
            "pred_norm_mse", "diagnostic only", "no 0.75 floor",
            "2400", "healthcheck", "SADL_ADVANTAGE",
            "EXPANSION_IMPROVES_PLANNING"):
        assert token in text, token
    snap = sc._integrity_snapshot()
    assert snap["frozen_key_files_all_unchanged"]
    assert snap["prior_screening_historical_hashes"]["all_unchanged"]
    assert snap["prior_screening_historical_hashes"]["count"] == 48
    # Capacity kwargs are passed through train_on_data/train_on_env surfaces.
    import inspect
    for fn in (train_on_data, train_on_env):
        assert "capacity" in inspect.signature(fn).parameters


def test_synthetic_analysis_and_decision_both_arms_improve():
    plan = {
        "original_residual": [0.2, 0.3, 0.4],
        "original_sadl_residual": [0.3, 0.4, 0.5],
        "expanded_residual": [0.4, 0.5, 0.6],
        "expanded_sadl_residual": [0.5, 0.6, 0.7],
    }
    pred = {
        "original_residual": [1.2, 1.2, 1.2],
        "original_sadl_residual": [0.9, 0.9, 0.9],
        "expanded_residual": [1.1, 1.1, 1.1],
        "expanded_sadl_residual": [0.8, 0.8, 0.8],
    }
    res = _synth_formal(plan, pred)
    analysis = sc.compute_analysis(res)
    assert analysis["all_configs_complete"]
    assert analysis["by_config"]["original_residual"]["arm_means"][
        sc.METRIC_PLAN]["mean"] == pytest.approx(0.3)
    assert analysis["by_config"]["expanded_sadl_residual"]["arm_means"][
        sc.METRIC_PLAN]["mean"] == pytest.approx(0.6)
    assert analysis["comparisons"]["expansion_residual"][
        "primary_planning_comparison"]["second_minus_first_mean"] == pytest.approx(0.2)
    assert analysis["comparisons"]["expansion_sadl_residual"][
        "primary_planning_comparison"]["second_minus_first_mean"] == pytest.approx(0.2)
    assert analysis["comparisons"]["sadl_original"][
        "primary_planning_comparison"]["second_minus_first_mean"] == pytest.approx(0.1)
    diag = analysis["comparisons"]["sadl_expanded"][
        "diagnostic_comparisons"][sc.METRIC_PRED]
    assert diag["higher_is_better"] is False
    assert diag["mean_difference_improvement_direction"] == pytest.approx(0.3)

    dec = sc.decide(res, analysis)
    assert dec["complete"]
    assert dec["verdict"] == "EXPANSION_IMPROVES_PLANNING_BOTH_ARMS"
    assert dec["planning_expansion_verdict"] == (
        "EXPANSION_IMPROVES_PLANNING_BOTH_ARMS")
    assert dec["sadl_advantage_verdict"] == (
        "SADL_ADVANTAGE_MAINTAINED_BOTH_CONFIGS")
    assert dec["expansion_minus_original_pellets_by_arm"] == pytest.approx(
        {"residual": 0.2, "sadl_residual": 0.2})
    assert dec["sadl_minus_residual_pellets_by_config"] == pytest.approx(
        {"original": 0.1, "expanded": 0.1})
    assert dec["predictor_beats_copy_by_config_diagnostic_only"] == {
        "original_residual": False,
        "original_sadl_residual": True,
        "expanded_residual": False,
        "expanded_sadl_residual": True,
    }
    assert dec["predictor_beats_copy_expanded_both_arms_diagnostic_only"] is False
    assert dec["pred_norm_mse_is_diagnostic_only"] is True


def test_decide_one_arm_tie_and_not_maintained():
    plan = {
        "original_residual": [0.2, 0.2, 0.2],
        "original_sadl_residual": [0.2, 0.2, 0.2],  # tie -> not positive
        "expanded_residual": [0.2, 0.2, 0.2 + 1e-13],  # within tol -> tie
        "expanded_sadl_residual": [0.3, 0.3, 0.3],
    }
    res = _synth_formal(plan)
    dec = sc.decide(res)
    assert dec["complete"]
    assert dec["expansion_improves_planning_by_arm"] == {
        "residual": False, "sadl_residual": True}
    assert dec["verdict"] == "EXPANSION_IMPROVES_PLANNING_ONE_ARM"
    assert dec["sadl_advantage_positive_by_config"] == {
        "original": False, "expanded": True}
    assert dec["sadl_advantage_verdict"] == (
        "SADL_ADVANTAGE_NOT_MAINTAINED_BOTH_CONFIGS")
    assert dec["sadl_advantage_maintained_all_configs"] is False


def test_decide_no_improvement_and_incomplete():
    plan = {
        "original_residual": [0.3, 0.3, 0.3],
        "original_sadl_residual": [0.4, 0.4, 0.4],
        "expanded_residual": [0.25, 0.25, 0.25],
        "expanded_sadl_residual": [0.35, 0.35, 0.35],
    }
    dec = sc.decide(_synth_formal(plan))
    assert dec["verdict"] == "NO_EXPANSION_PLANNING_IMPROVEMENT"
    assert dec["sadl_advantage_verdict"] == (
        "SADL_ADVANTAGE_MAINTAINED_BOTH_CONFIGS")

    inc = _synth_formal(plan, complete=False)
    inc["run_status"]["complete"] = False
    d_inc = sc.decide(inc)
    assert d_inc["verdict"] == "INCOMPLETE"
    assert d_inc["complete"] is False
    assert d_inc["sadl_advantage_verdict"] == "INCOMPLETE"
    assert d_inc["sadl_minus_residual_pellets_by_config"] is None


def _health_result():
    ok_snap = {
        "frozen_key_files_all_unchanged": True,
        "prior_screening_historical_hashes": {"all_unchanged": True},
    }
    cfg = sc.FIXED_CONFIG
    runs = {}
    for cid, pellets in (("original_residual", 0.5),
                         ("expanded_sadl_residual", 0.75)):
        run = _run(cid, sc.HEALTHCHECK_SEED, pellets)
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
    hc = sc.validate_healthcheck(res)
    assert hc["passed"] is True
    assert hc["technical_only"] is True
    assert hc["expected_runs"] == [
        {"seed": 133, "config_id": "original_residual", "steps": 600},
        {"seed": 133, "config_id": "expanded_sadl_residual", "steps": 600},
    ]
    bad = copy.deepcopy(res)
    bad["config_results"]["expanded_sadl_residual"]["runs"][0][
        "param_count"] = 219461
    assert sc.validate_healthcheck(bad)["passed"] is False
    bad2 = copy.deepcopy(res)
    bad2["config_results"]["original_residual"]["runs"] = []
    assert sc.validate_healthcheck(bad2)["passed"] is False
    bad3 = copy.deepcopy(res)
    bad3["integrity_after"]["frozen_key_files_all_unchanged"] = False
    assert sc.validate_healthcheck(bad3)["passed"] is False
    bad4 = copy.deepcopy(res)
    bad4["config_results"]["expanded_sadl_residual"]["runs"][0][
        "value_head_hidden"] = 128
    assert sc.validate_healthcheck(bad4)["passed"] is False
