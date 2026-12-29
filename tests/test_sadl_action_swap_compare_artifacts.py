"""Read-only artifact checks for Stage-4 action-swap comparison (seeds 142-144)."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sadl_action_swap_compare as asw  # noqa: E402

EXP = os.path.join(ROOT, "experiments", "sadl_action_swap_compare")
RESULTS = os.path.join(EXP, "results.json")
HEALTHCHECK = os.path.join(EXP, "healthcheck.json")
PARITY = os.path.join(EXP, "healthcheck_parity.json")
REPORT = os.path.join(EXP, "report.md")
README = os.path.join(ROOT, "README.md")

PINNED_HASHES = {
    "examples/sadl_action_swap_compare.py":
        "53caf4c7762d0c0339d03fe87ab25b99b1f404949e58febb0c078aee27a1c5fe",
    "tests/test_sadl_action_swap_compare.py":
        "b1d7ff2c6380f89850884d8ff82e71ab31c0c451fb5c0108ce567c7cb901c697",
    "experiments/sadl_action_swap_compare/protocol.md":
        "5457498e5cc2ebef30b78d706338e2b9e32f30c839d1e6d7430d691947d73d4a",
    "experiments/sadl_action_swap_compare/make_summary.py":
        "ec6617c0498efe75885d3bae92fd8692ba0923d967cca7ff9ee8dda29d6ace68",
    "experiments/sadl_action_swap_compare/results.json":
        "32d15cf42c0f1ea0fbc50ba96443fa3934db92984ae6b498541704fc15d7c67d",
    "experiments/sadl_action_swap_compare/run.log":
        "ac4117872e2eaf3d24aabdee8fb5973f0b2ab59baa7d53aecc724815b1fe4b2f",
    "experiments/sadl_action_swap_compare/healthcheck.json":
        "0684adbb1c9baaec5213850ee62b638960a1c4ac02bdd540f33dbb07ae01172c",
    "experiments/sadl_action_swap_compare/healthcheck.log":
        "79da564328eccf07ec3f936924230ad2cd6343c1ba808d9c8822e994ca0d5bb7",
    "experiments/sadl_action_swap_compare/healthcheck_parity.json":
        "289a49241853a530cc4aee550d7a50ec4eb78281824d5e5948bee9c4862b5783",
    "experiments/sadl_action_swap_compare/summary_table.csv":
        "3db94cfd6aca8d1b326d6ffff8be3cb08a27c28d33080620eb4355241247e4de",
    "experiments/sadl_action_swap_compare/action_swap_contrasts.csv":
        "a8e7b3bb1d0c950a2922a80af66ac55f5df99192d71be7e61a186bc625da7363",
    "experiments/sadl_action_swap_compare/per_seed_metrics.csv":
        "68553af809270cee11b871b109188757a51c82cec0c9cf0a6859811d8c43eebe",
    "experiments/sadl_action_swap_compare/model_diagnostics.csv":
        "8ceb550a8df00e996dc9ee11fef2460ba04dfdbbb4e6a5751a11ee284c613510",
    "experiments/sadl_action_swap_compare/action_swap_planning_summary.png":
        "4f11484fe46c5465692b9197bd2071fc1985cf62a27de57b256d27afce1d10d5",
    "experiments/sadl_action_swap_compare/make_summary.log":
        "e43dafcffab477d50e7dc5308d1cc3a48f2cc96e4989d5709a6b551e861452f5",
    "experiments/sadl_action_swap_compare/report.md":
        "81a38c6a40cd6a3b7195d8052d8bb256ca92faa832c91d7d61b8cee10cadfe59",
    "experiments/sadl_action_swap_compare/attempts/"
    "healthcheck_attempt1_keyerror/healthcheck.log":
        "94ee81156e4ddccb4306d2dc419bf0edec2bfe57cc2565be2d1337898abe57c1",
    "experiments/sadl_action_swap_compare/attempts/"
    "healthcheck_attempt2_reward_key_check/healthcheck.json":
        "a193b72e2a49ec41bc6383998ed346012b716dce4167ebab089132084d9efc13",
    "experiments/sadl_action_swap_compare/attempts/"
    "healthcheck_attempt2_reward_key_check/healthcheck.log":
        "43d1f721a61225723b977abc4f92da383cff5af33dda796e256ecc43c9c83d0a",
}


def _load_ms():
    spec = importlib.util.spec_from_file_location(
        "asw_artifacts_ms", os.path.join(EXP, "make_summary.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _csv_rows(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_pinned_hashes():
    for rel, expected in PINNED_HASHES.items():
        path = os.path.join(ROOT, rel)
        assert os.path.exists(path), rel
        assert asw._sha(path) == expected, rel
    # test_run.log is produced by the test invocation itself; must exist.
    assert os.path.exists(os.path.join(EXP, "test_run.log"))


def test_frozen_integrity_still_90_plus_48():
    snap = asw._integrity_snapshot()
    assert snap["frozen_key_files_count"] == 90
    assert snap["frozen_key_files_all_unchanged"] is True
    assert snap["prior_screening_historical_hashes"]["count"] == 48
    assert snap["prior_screening_historical_hashes"]["all_unchanged"] is True
    assert asw._integrity_ok(snap) is True


def test_formal_results_exact_structure_and_verdict():
    res = _load(RESULTS)
    assert res["mode"] == "formal"
    assert res["seeds"] == [142, 143, 144]
    assert res["arm_order"] == ["residual", "residual_action_swap"]
    assert res["scorer_order"] == [
        "value_only_h256", "reward_plus_value_h64"]
    assert res["cell_order"] == asw.CELL_ORDER
    status = res["run_status"]
    assert status["complete"] is True and status["exceeded"] is False
    assert status["planned_runs"] == 12 and status["completed_runs"] == 12
    assert status["wall_seconds"] <= 1200.0
    assert status["aborted_reason"] is None
    assert len(res["models"]) == 6
    for m in res["models"]:
        assert asw._model_record_ok(
            m, asw.FIXED_CONFIG, int(m["seed"]))
        assert m["strict_view_permission_check"]["passed"] is True
        assert m["param_count"] == 219461
        assert m["reward_head_param_count"] == 2497
        assert set(m["value_heads"]) == {"64", "256"}
        assert m["value_heads"]["64"]["param_count"] == 6337
        assert m["value_heads"]["256"]["param_count"] == 74497
        assert m["model_params_unchanged_after_planning"] is True
        sw = m["action_swap_train_stats"]
        assert sw["enabled"] == (
            m["arm"] == "residual_action_swap")
        assert sw["weight"] == 0.5 and sw["tau"] == 1.0
        if m["arm"] == "residual":
            assert sw["loss"] is None and sw["accuracy"] is None
            assert "action_swap" not in m["train_history_summary"]
        else:
            assert sw["loss"] is not None and sw["accuracy"] is not None
            assert "action_swap" in m["train_history_summary"]
            assert "action_swap_acc" in m["train_history_summary"]
    assert asw._models_aligned(res) is True
    total = 0
    for cell in asw.CELL_ORDER:
        assert asw._cell_aligned(res, cell) is True
        runs = asw._runs_for_cell(res, cell)
        assert [int(r["seed"]) for r in runs] == [142, 143, 144]
        for r in runs:
            assert asw._run_record_ok(
                r, cell, asw.FIXED_CONFIG, int(r["seed"])) is True
            assert r["deployable"] is True
            assert r["diagnostic_only"] is False
            assert r["uses_simulator_true_dynamics"] is False
            total += 1
    assert total == 12
    anim = res["analysis"]
    assert anim["all_cells_aligned"] is True
    ok, info = asw._analysis_matches(res, asw.FIXED_CONFIG)
    assert ok is True and info["max_abs_diff"] == 0.0
    dec = res["decision"]
    assert dec["verdict"] == "PREDICTOR_ACTION_SWAP_IMPROVES_MEAN_PLANNING"
    assert dec["complete"] is True
    assert dec["primary_option_id"] == "reward_plus_value_h64"
    assert dec["secondary_option_id"] == "value_only_h256"
    assert dec["residual_mean_pellets_per_episode"] == pytest.approx(
        0.29166666666666663, abs=1e-12)
    assert dec["action_swap_mean_pellets_per_episode"] == pytest.approx(
        0.4305555555555555, abs=1e-12)
    assert dec["action_swap_minus_residual_mean"] == pytest.approx(
        0.1388888888888889, abs=1e-12)
    assert dec["positive"] is True
    assert dec["secondary_action_swap_minus_residual_mean"] == \
        pytest.approx(-0.08333333333333331, abs=1e-12)
    assert dec["secondary_descriptive"] == \
        "VALUE_ONLY_ACTION_SWAP_MEAN_NOT_BETTER"
    assert dec["complete_rule_used"] is False
    assert dec["p_value_used"] is False
    assert dec["per_seed_gate_used"] is False
    assert dec["oracle_dynamics_used"] is False
    diff = asw.s3._compare_exact(dec, asw.decide(res, anim), prefix="dec")
    assert diff["all_exact"] is True


def test_healthcheck_parity_and_validators():
    res = _load(RESULTS)
    hc = _load(HEALTHCHECK)
    assert hc["mode"] == "healthcheck"
    assert hc["seeds"] == [142]
    assert hc["decision"] is None
    assert hc["run_status"]["complete"] is True
    assert hc["run_status"]["completed_runs"] == 4
    assert hc["run_status"]["wall_seconds"] <= 1200.0
    assert len(hc["models"]) == 2
    val = asw.validate_healthcheck(hc, asw.FIXED_CONFIG)
    assert val["passed"] is True, val["errors"]
    assert len(val["checks"]) == 31
    assert all(val["checks"].values())
    assert hc["healthcheck"]["passed"] is True
    assert hc["healthcheck"]["checks"] == val["checks"]
    assert hc["healthcheck"]["errors"] == []
    parity = _load(PARITY)
    assert parity["seed"] == 142
    assert parity["arms_compared"] == ["residual", "residual_action_swap"]
    assert parity["cells_compared"] == asw.CELL_ORDER
    assert parity["n_numeric_fields"] == 613
    assert parity["max_abs_diff"] == 0.0
    assert parity["all_exact"] is True
    assert parity["issues"] == []
    assert parity["healthcheck_sha256"] == asw._sha(HEALTHCHECK)
    assert parity["formal_sha256"] == asw._sha(RESULTS)
    ms = _load_ms()
    ms.validate_healthcheck_document(hc)
    ms.validate_results(res)


def test_csv_tables():
    res = _load(RESULTS)
    summary = _csv_rows(os.path.join(EXP, "summary_table.csv"))
    assert len(summary) == 4
    assert [r["cell_id"] for r in summary] == asw.CELL_ORDER
    assert [r["readout_role"] for r in summary] == [
        "secondary", "primary", "secondary", "primary"]
    for r in summary:
        assert r["seeds_n"] == "3"
        assert "planning_pellets_per_episode ↑_mean" in r
        assert "planning_mean_distance_px ↓_mean" in r
        for key in ("pred_norm_mse ↓_mean",
                    "predictor_action_swap_mse_gap ↑_mean",
                    "action_explained_latent_variance_fraction ↑_mean",
                    "value_imag1_corr ↑_mean"):
            assert r[key] != ""

    contrasts = _csv_rows(os.path.join(EXP, "action_swap_contrasts.csv"))
    assert len(contrasts) == 2
    by_oid = {r["option_id"]: r for r in contrasts}
    prim = by_oid["reward_plus_value_h64"]
    sec = by_oid["value_only_h256"]
    assert prim["primary_gate"] == "True"
    assert sec["primary_gate"] == "False"
    assert prim["descriptive_verdict"] == \
        "PREDICTOR_ACTION_SWAP_IMPROVES_MEAN_PLANNING"
    assert sec["descriptive_verdict"] == \
        "VALUE_ONLY_ACTION_SWAP_MEAN_NOT_BETTER"
    assert float(prim["residual_mean_pellets_per_episode ↑"]) == \
        pytest.approx(0.2916666667, abs=1e-9)
    assert float(prim["action_swap_mean_pellets_per_episode ↑"]) == \
        pytest.approx(0.4305555556, abs=1e-9)
    assert float(
        prim["action_swap_minus_residual_pellets_per_episode ↑"]) == \
        pytest.approx(0.1388888889, abs=1e-9)
    assert float(prim["diff_seed142 ↑"]) == pytest.approx(-0.0416666667)
    assert float(prim["diff_seed143 ↑"]) == pytest.approx(-0.0416666667)
    assert float(prim["diff_seed144 ↑"]) == pytest.approx(0.5)
    assert float(
        sec["action_swap_minus_residual_pellets_per_episode ↑"]) == \
        pytest.approx(-0.0833333333, abs=1e-9)

    per_seed = _csv_rows(os.path.join(EXP, "per_seed_metrics.csv"))
    assert len(per_seed) == 12
    assert [(int(r["seed"]), r["cell_id"]) for r in per_seed] == [
        (s, c) for s in asw.SEEDS for c in asw.CELL_ORDER]
    for r in per_seed:
        assert r["planning_pellets_per_episode ↑"] != ""
        assert r["planning_mean_distance_px ↓"] != ""
        assert r["world_model_param_digest ↔"]
        assert r["value_head_param_digest ↔"]
    # Spot-check raw CSV values against results.json.
    for r in per_seed:
        runs = [x for x in asw._runs_for_cell(res, r["cell_id"])
                if int(x["seed"]) == int(r["seed"])]
        assert len(runs) == 1
        assert float(r["planning_pellets_per_episode ↑"]) == pytest.approx(
            runs[0]["metrics"][asw.METRIC_PLAN], abs=1e-8)
        assert float(r["planning_mean_distance_px ↓"]) == pytest.approx(
            runs[0]["metrics"][asw.METRIC_DIST], abs=1e-8)
        assert float(r["plan_seconds ↔"]) == pytest.approx(
            runs[0]["plan_seconds"], rel=1e-8, abs=1e-9)

    models = _csv_rows(os.path.join(EXP, "model_diagnostics.csv"))
    assert len(models) == 6
    assert [(r["arm"], int(r["seed"])) for r in models] == [
        (arm, seed) for arm in asw.ARM_ORDER for seed in asw.SEEDS]
    assert all(r["world_model_param_count ↔"] == "219461" for r in models)
    assert all(r["reward_head_param_count ↔"] == "2497" for r in models)
    assert all(r["strict_view_passed ↔"] == "True" for r in models)
    assert all(r["reward_head_corr ↑"] != "" for r in models)
    a_rows = [r for r in models if r["arm"] == "residual"]
    b_rows = [r for r in models if r["arm"] == "residual_action_swap"]
    assert all(r["train_action_swap_last ↔"] == "" for r in a_rows)
    assert all(r["train_action_swap_last ↔"] != "" for r in b_rows)
    assert all(r["train_action_swap_acc_last ↔"] != "" for r in b_rows)


def test_figure_logs_report_and_readme():
    png = os.path.join(EXP, "action_swap_planning_summary.png")
    assert os.path.getsize(png) > 50000
    with open(png, "rb") as f:
        assert f.read(8) == b"\x89PNG\r\n\x1a\n"
    hc_log = open(os.path.join(EXP, "healthcheck.log"),
                  encoding="utf-8").read()
    assert "passed=True checks=31/31" in hc_log
    assert "wall_s=38.481338" in hc_log
    run_log = open(os.path.join(EXP, "run.log"), encoding="utf-8").read()
    assert "completed=12/12" in run_log
    assert "wall_s=109.836133" in run_log
    assert "verdict=PREDICTOR_ACTION_SWAP_IMPROVES_MEAN_PLANNING" in run_log
    assert "B_minus_A=0.1388888888888889" in run_log
    ms_log = open(os.path.join(EXP, "make_summary.log"),
                  encoding="utf-8").read()
    assert "max_abs_diff\": 0.0" in ms_log
    assert "all_exact\": true" in ms_log
    report = open(REPORT, encoding="utf-8").read()
    for needle in (
            "PREDICTOR_ACTION_SWAP_IMPROVES_MEAN_PLANNING",
            "B − A 均值差 = +0.1389",
            "VALUE_ONLY_ACTION_SWAP_MEAN_NOT_BETTER",
            "0.4306 ± 0.2295", "0.2917 ± 0.1502",
            "seed 144", "109.836133", "38.481338", "613",
            "attempts/healthcheck_attempt1_keyerror",
            "attempts/healthcheck_attempt2_reward_key_check",
            "ec6617c0498efe75885d3bae92fd8692ba0923d967cca7ff9ee8dda29d6ace68",
            "未使用 oracle", "done", "unverified"):
        assert needle in report, needle
    readme = open(README, encoding="utf-8").read()
    assert "Stage 4" in readme or "Stage-4" in readme
    assert "142–144" in readme
    assert "PREDICTOR_ACTION_SWAP_IMPROVES_MEAN_PLANNING" in readme
    assert "+0.1389" in readme


def test_failed_attempts_disclosed_and_preserved():
    a1 = open(os.path.join(
        EXP, "attempts", "healthcheck_attempt1_keyerror",
        "healthcheck.log"), encoding="utf-8").read()
    assert "KeyError: 'value_real_corr'" in a1
    a2 = _load(os.path.join(
        EXP, "attempts", "healthcheck_attempt2_reward_key_check",
        "healthcheck.json"))
    assert a2["healthcheck"]["passed"] is False
    assert a2["healthcheck"]["checks"]["result_complete"] is False
    assert a2["healthcheck"]["errors"] == ["result_complete"]
    report = open(REPORT, encoding="utf-8").read()
    assert "KeyError: 'value_real_corr'" in report
    assert "_model_record_ok" in report
    assert "figure-only" in report or "图件" in report
