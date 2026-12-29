"""Tests for the training-budget comparison on fresh seeds 130-132.

These tests never train seeds 130-132 models and never touch frozen formal
results.  They check fixed constants / v2 parity, the pre-registered
protocol tokens, the read-only historical integrity snapshot, the
mean-only per-budget + trend analysis and decision rules on synthetic
results, and the technical-only health-check validator.
"""

import copy
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sadl_budget_compare as bc  # noqa: E402
import sadl_planning_recheck as rk  # noqa: E402
import sadl_v2_compare as v2  # noqa: E402


def _run(seed, steps, pellets, pred_norm, copy_mse=0.5, dist=15.0,
         action_frac=0.01, action_var=0.005, value_real=0.5,
         value_imag=0.4):
    return {
        "seed": seed,
        "steps": steps,
        "metrics": {
            "pred_mse_1step": float(pred_norm * copy_mse),
            "copy_latent_mse_1step": float(copy_mse),
            "pred_norm_mse": float(pred_norm),
            "latent_value_cem_pellets_per_episode": float(pellets),
            "latent_value_cem_mean_distance_px": float(dist),
            "action_explained_latent_variance_fraction": float(action_frac),
            "predictor_action_to_state_variance_ratio": float(action_var),
            "value_real_corr": float(value_real),
            "value_imag1_corr": float(value_imag),
        },
    }


def _synthetic_formal(pel_res, pel_sadl, norm_res, norm_sadl,
                      complete=True, seeds=None):
    """pel_*/norm_* map str(steps) -> list of per-seed values."""
    seeds = list(bc.SEEDS if seeds is None else seeds)
    budgets = {}
    completed = 0
    for steps in bc.TRAINING_BUDGETS:
        arms = {}
        for arm, pel_map, norm_map in (
                ("residual", pel_res, norm_res),
                ("sadl_residual", pel_sadl, norm_sadl)):
            runs = []
            for i, seed in enumerate(seeds):
                runs.append(_run(
                    seed, steps, pel_map[str(steps)][i],
                    norm_map[str(steps)][i]))
                completed += 1
            arms[arm] = {
                "config": {"train_kwargs": dict(bc.TRIAL_ARMS[arm]),
                           "steps": steps},
                "runs": runs,
                "summary": {},
                "cost_summary": {},
            }
        budgets[str(steps)] = {"steps": steps, "arms": arms}
    return {
        "mode": "formal",
        "seeds": seeds,
        "training_budgets_steps": list(bc.TRAINING_BUDGETS),
        "run_status": {
            "complete": bool(complete),
            "exceeded": False,
            "aborted_reason": None,
            "wall_seconds": 10.0,
            "completed_runs": completed,
            "planned_runs": 18,
            "max_seconds": 2400.0,
        },
        "budget_results": budgets,
    }


def _healthy_healthcheck():
    snap = bc._integrity_snapshot()
    budgets = {}
    for steps in bc.HEALTHCHECK_STEPS:
        pellets = [0] * 18 + [1] * 6  # 24 episodes, mean 0.25
        run = {
            "seed": bc.HEALTHCHECK_SEED,
            "steps": steps,
            "metrics": {
                "pred_mse_1step": 0.5,
                "copy_latent_mse_1step": 0.5,
                "pred_norm_mse": 1.0,
                "latent_value_cem_pellets_per_episode": 0.25,
                "latent_value_cem_mean_distance_px": 15.0,
                "action_explained_latent_variance_fraction": 0.01,
                "predictor_action_to_state_variance_ratio": 0.005,
                "value_real_corr": 0.5,
                "value_imag1_corr": 0.4,
                "z_effective_rank": 2.5,
            },
            "per_episode_pellets": pellets,
            "mean_distance_per_episode": [15.0] * 24,
        }
        budgets[str(steps)] = {
            "steps": steps,
            "arms": {
                bc.HEALTHCHECK_ARM: {
                    "config": {"train_kwargs": dict(
                        bc.TRIAL_ARMS[bc.HEALTHCHECK_ARM]),
                        "steps": steps},
                    "runs": [run],
                    "summary": {},
                    "cost_summary": {},
                },
            },
        }
    return {
        "mode": "healthcheck",
        "seeds": [bc.HEALTHCHECK_SEED],
        "training_budgets_steps": list(bc.HEALTHCHECK_STEPS),
        "run_status": {
            "complete": True,
            "exceeded": False,
            "aborted_reason": None,
            "wall_seconds": 10.0,
            "completed_runs": 2,
            "planned_runs": 2,
            "max_seconds": 2400.0,
        },
        "integrity_before": snap,
        "integrity_after": snap,
        "budget_results": budgets,
    }


def test_constants_arms_and_config_match_frozen_v2_and_recheck():
    assert bc.SEEDS == [130, 131, 132]
    assert bc.ARMS == ["residual", "sadl_residual"]
    assert bc.TRAINING_BUDGETS == [600, 1200, 2400]
    assert bc.HEALTHCHECK_SEED == 130
    assert bc.HEALTHCHECK_ARM == "sadl_residual"
    assert bc.HEALTHCHECK_STEPS == [1200, 2400]
    for arm in bc.ARMS:
        assert bc.TRIAL_ARMS[arm] == v2.TRIAL_ARMS[arm]
        assert bc.TRIAL_ARMS[arm] == rk.TRIAL_ARMS[arm]
    assert set(bc.FIXED_CONFIG) == set(rk.CONFIG) - {"steps"}
    for key, val in bc.FIXED_CONFIG.items():
        assert val == rk.CONFIG[key]
    assert bc.FIXED_CONFIG["max_seconds"] == 2400.0
    assert bc.FROZEN_HASHES == rk.FROZEN_HASHES
    assert bc.PROTOCOL_REL == "experiments/sadl_budget_compare/protocol.md"


def test_protocol_file_exists_and_states_budget_criterion():
    path = os.path.join(ROOT, bc.PROTOCOL_REL)
    assert os.path.exists(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    for token in ("130", "131", "132", "600", "1200", "2400",
                  "residual", "sadl_residual", "18", "0.75",
                  "pred_norm_mse", "copy", "healthcheck",
                  "latent_value_cem_pellets_per_episode"):
        assert token in text


def test_integrity_snapshot_frozen_files_unchanged():
    snap = bc._integrity_snapshot()
    assert snap["frozen_key_files_all_unchanged"] is True
    prior = snap["prior_screening_historical_hashes"]
    assert prior["present"] is True
    assert prior["count"] == 48
    assert prior["all_unchanged"] is True


def test_compute_analysis_primary_trend_and_copy_diagnostics():
    pel_res = {"600": [0.2, 0.4, 0.6],
               "1200": [0.3, 0.5, 0.7],
               "2400": [0.4, 0.6, 0.8]}
    pel_sadl = {"600": [0.3, 0.5, 0.7],
                "1200": [0.4, 0.6, 0.8],
                "2400": [0.5, 0.7, 0.9]}
    norm_res = {"600": [1.05, 1.05, 1.05],
                "1200": [1.05, 1.05, 1.05],
                "2400": [1.05, 1.05, 1.05]}
    norm_sadl = {"600": [1.02, 1.02, 1.02],
                 "1200": [0.99, 0.99, 0.99],
                 "2400": [0.95, 0.95, 0.95]}
    res = _synthetic_formal(pel_res, pel_sadl, norm_res, norm_sadl)
    before = copy.deepcopy(res)
    analysis = bc.compute_analysis(res)
    assert res == before  # pure function, input unchanged
    assert analysis["all_budgets_complete"] is True

    residual_means = {"600": 0.4, "1200": 0.5, "2400": 0.6}
    for steps in bc.TRAINING_BUDGETS:
        entry = analysis["by_budget"][str(steps)]
        comp = entry["primary_planning_comparison"]
        base = residual_means[str(steps)]
        assert comp["first_arm_mean"] == pytest.approx(base)
        assert comp["second_arm_mean"] == pytest.approx(base + 0.1)
        assert comp["second_minus_first_mean"] == pytest.approx(0.1)
        assert comp["improved_seeds"] == 3
        assert comp["background_only"] is True
        assert comp["exact_one_sided_sign_flip_p_background_only"] == (
            pytest.approx(0.125))

    # lower-is-better diagnostic: positive improvement-direction diff means
    # sadl_residual has lower (better) pred_norm_mse.
    diag600 = analysis["by_budget"]["600"][
        "diagnostic_prediction_comparison"]
    assert diag600["second_minus_first_mean"] == pytest.approx(-0.03)
    assert diag600["mean_difference_improvement_direction"] == (
        pytest.approx(0.03))

    tr = analysis["trends_by_arm"]
    assert tr["residual"]["mean_by_budget"]["600"] == pytest.approx(0.4)
    assert tr["residual"]["mean_by_budget"]["2400"] == pytest.approx(0.6)
    assert tr["residual"]["delta_2400_minus_600"] == pytest.approx(0.2)
    assert tr["residual"]["monotonic_increasing"] is True
    assert tr["residual"]["overall_improves_600_to_2400"] is True
    assert tr["residual"]["direction_600_to_2400"] == "increasing"
    assert tr["sadl_residual"]["mean_by_budget"]["2400"] == (
        pytest.approx(0.7))

    copy_diag = analysis["copy_baseline_diagnostics"]
    assert copy_diag["residual"]["2400"][
        "beats_copy_by_mean_pred_norm_lt_1"] is False
    assert copy_diag["residual"]["2400"][
        "n_runs_pred_norm_mse_lt_1"] == 0
    assert copy_diag["sadl_residual"]["600"][
        "beats_copy_by_mean_pred_norm_lt_1"] is False
    assert copy_diag["sadl_residual"]["1200"][
        "beats_copy_by_mean_pred_norm_lt_1"] is True
    assert copy_diag["sadl_residual"]["2400"][
        "beats_copy_by_mean_pred_norm_lt_1"] is True
    assert copy_diag["sadl_residual"]["2400"][
        "n_runs_pred_norm_mse_lt_1"] == 3
    assert copy_diag["sadl_residual"]["2400"][
        "per_seed_pred_norm_mse"] == pytest.approx([0.95, 0.95, 0.95])
    assert copy_diag["sadl_residual"]["600"]["diagnostic_only"] is True

    decision = bc.decide(res, analysis)
    assert decision["verdict"] == "SADL_ADVANTAGE_MAINTAINED_ALL_BUDGETS"
    assert decision["complete"] is True
    assert decision["sadl_mean_advantage_maintained_all_budgets"] is True
    assert decision["sadl_mean_advantage_positive_by_budget"] == {
        "600": True, "1200": True, "2400": True}
    diffs = decision["sadl_minus_residual_mean_by_budget"]
    assert diffs["600"] == pytest.approx(0.1)
    assert diffs["1200"] == pytest.approx(0.1)
    assert diffs["2400"] == pytest.approx(0.1)
    assert decision[
        "longer_training_improves_planning_600_to_2400_by_arm"] == {
            "residual": True, "sadl_residual": True}
    assert decision["longer_training_monotonic_by_arm"] == {
        "residual": True, "sadl_residual": True}
    assert decision[
        "predictor_beats_copy_at_2400_diagnostic_only"] == {
            "residual": False, "sadl_residual": True}
    assert decision["pred_norm_mse_is_diagnostic_only"] is True


def test_decide_uses_only_mean_sign_and_handles_tie_and_not_maintained():
    pel_res = {"600": [0.2, 0.4, 0.6],
               "1200": [0.3, 0.5, 0.7],
               "2400": [0.4, 0.6, 0.8]}
    pel_sadl = {"600": [0.3, 0.5, 0.7],       # +0.10
                "1200": [0.3, 0.5, 0.7],      # tie (0.0) -> not positive
                "2400": [0.3, 0.5, 0.7]}      # -0.10
    norm_res = {str(s): [1.2, 1.2, 1.2] for s in bc.TRAINING_BUDGETS}
    norm_sadl = {str(s): [0.8, 0.8, 0.8] for s in bc.TRAINING_BUDGETS}
    res = _synthetic_formal(pel_res, pel_sadl, norm_res, norm_sadl)
    analysis = bc.compute_analysis(res)
    decision = bc.decide(res, analysis)
    assert decision["verdict"] == (
        "SADL_ADVANTAGE_NOT_MAINTAINED_ALL_BUDGETS")
    assert decision["sadl_mean_advantage_maintained_all_budgets"] is False
    assert decision["sadl_mean_advantage_positive_by_budget"] == {
        "600": True, "1200": False, "2400": False}
    assert decision["sadl_minus_residual_mean_by_budget"]["1200"] == (
        pytest.approx(0.0))
    assert decision["sadl_minus_residual_mean_by_budget"]["2400"] == (
        pytest.approx(-0.1))
    # Copy diagnostic is better for sadl at every budget, but it never
    # changes the planning sign decision above.
    assert decision["predictor_beats_copy_at_2400_diagnostic_only"] == {
        "residual": False, "sadl_residual": True}
    tr = analysis["trends_by_arm"]
    assert tr["residual"]["direction_600_to_2400"] == "increasing"
    assert tr["sadl_residual"]["direction_600_to_2400"] == "flat"
    assert tr["sadl_residual"]["overall_improves_600_to_2400"] is False


def test_decide_incomplete_on_partial_or_mismatched_results():
    pel_res = {str(s): [0.2, 0.4, 0.6] for s in bc.TRAINING_BUDGETS}
    pel_sadl = {str(s): [0.3, 0.5, 0.7] for s in bc.TRAINING_BUDGETS}
    norm = {str(s): [1.0, 1.0, 1.0] for s in bc.TRAINING_BUDGETS}
    res = _synthetic_formal(pel_res, pel_sadl, norm, norm)
    res["run_status"]["complete"] = False
    analysis = bc.compute_analysis(res)
    assert analysis["all_budgets_complete"] is True
    decision = bc.decide(res, analysis)
    assert decision["verdict"] == "INCOMPLETE"
    assert decision["complete"] is False
    assert decision["sadl_mean_advantage_maintained_all_budgets"] is None

    # Missing one run at one budget -> partial analysis and INCOMPLETE.
    res2 = _synthetic_formal(pel_res, pel_sadl, norm, norm)
    res2["budget_results"]["2400"]["arms"]["sadl_residual"]["runs"].pop()
    res2["run_status"]["complete"] = True
    analysis2 = bc.compute_analysis(res2)
    assert analysis2["all_budgets_complete"] is False
    assert analysis2["trends_by_arm"] == {}
    assert analysis2["by_budget"]["2400"][
        "primary_planning_comparison"] is None
    decision2 = bc.decide(res2, analysis2)
    assert decision2["verdict"] == "INCOMPLETE"
    assert decision2["sadl_minus_residual_mean_by_budget"] is None


def test_healthcheck_validator_accepts_healthy_and_rejects_problems():
    good = _healthy_healthcheck()
    out = bc.validate_healthcheck(good)
    assert out["passed"] is True
    assert out["technical_only"] is True
    assert all(out["checks"].values())
    assert out["expected_runs"] == [
        {"seed": 130, "arm": "sadl_residual", "steps": 1200},
        {"seed": 130, "arm": "sadl_residual", "steps": 2400},
    ]

    bad_norm = copy.deepcopy(good)
    bad_norm["budget_results"]["1200"]["arms"]["sadl_residual"]["runs"][0][
        "metrics"]["pred_norm_mse"] = 1.2
    out_bad = bc.validate_healthcheck(bad_norm)
    assert out_bad["passed"] is False
    assert out_bad["checks"]["all_records_valid"] is False

    bad_nan = copy.deepcopy(good)
    bad_nan["budget_results"]["2400"]["arms"]["sadl_residual"]["runs"][0][
        "metrics"]["pred_mse_1step"] = float("nan")
    assert bc.validate_healthcheck(bad_nan)["passed"] is False

    bad_episodes = copy.deepcopy(good)
    bad_episodes["budget_results"]["2400"]["arms"]["sadl_residual"][
        "runs"][0]["per_episode_pellets"] = [0] * 23
    assert bc.validate_healthcheck(bad_episodes)["passed"] is False

    bad_timeout = copy.deepcopy(good)
    bad_timeout["run_status"]["exceeded"] = True
    bad_timeout["run_status"]["complete"] = False
    bad_timeout["run_status"]["aborted_reason"] = "wall timeout"
    out_t = bc.validate_healthcheck(bad_timeout)
    assert out_t["passed"] is False
    assert out_t["checks"]["not_exceeded"] is False
    assert out_t["checks"]["run_status_complete"] is False
    assert out_t["checks"]["no_aborted_reason"] is False

    missing = copy.deepcopy(good)
    missing["budget_results"]["2400"]["arms"]["sadl_residual"]["runs"] = []
    out_m = bc.validate_healthcheck(missing)
    assert out_m["passed"] is False
    assert out_m["checks"]["expected_runs_present"] is False

    bad_integrity = copy.deepcopy(good)
    bad_integrity["integrity_after"][
        "frozen_key_files_all_unchanged"] = False
    out_i = bc.validate_healthcheck(bad_integrity)
    assert out_i["passed"] is False
    assert out_i["checks"]["integrity_after_ok"] is False
