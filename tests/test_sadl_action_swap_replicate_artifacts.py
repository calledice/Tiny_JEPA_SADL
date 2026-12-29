"""Read-only artifact checks for Stage-5 action-swap replication (seeds 145-149)."""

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

import sadl_action_swap_replicate as asw  # noqa: E402

EXP = os.path.join(ROOT, "experiments", "sadl_action_swap_replicate")
RESULTS = os.path.join(EXP, "results.json")
HEALTHCHECK = os.path.join(EXP, "healthcheck.json")
PARITY = os.path.join(EXP, "healthcheck_parity.json")
REPORT = os.path.join(EXP, "report.md")
README = os.path.join(ROOT, "README.md")

PINNED_HASHES = {
    "examples/sadl_action_swap_replicate.py":
        "0619d608c60140144d7144dd442c6a300ab57ddeee4f679c24ad8297cbbad8ab",
    "tests/test_sadl_action_swap_replicate.py":
        "d66cbd012189e4f64d164025cf3fbe52ff957c0289f6ee2c1dadfb0d5c199db7",
    "experiments/sadl_action_swap_replicate/protocol.md":
        "74b07bfd4de59d59c7f4fd39a4fa8f37d3d3fd700300974e92fc3da4c499e4c8",
    "experiments/sadl_action_swap_replicate/make_summary.py":
        "c23f955c595eb5ba16408b5ae1bca6f23c3e8e3ecfb174001ca0e926f0f6f0ad",
    "experiments/sadl_action_swap_replicate/results.json":
        "f4f83412a1798830ef7fc0e49d70211c81621634df3c147e1e3168fe9db13bb4",
    "experiments/sadl_action_swap_replicate/run.log":
        "5d8451f986a6f785652b323a5f0cde0a4c9b4696b2dc3d4251365560a0b5aa00",
    "experiments/sadl_action_swap_replicate/healthcheck.json":
        "ee814e64492db52fc605694f2bfc77be4994df5465504090926fc00b95005ebe",
    "experiments/sadl_action_swap_replicate/healthcheck.log":
        "9eb95e941124cb909e51fe47352d05dc223d143005b08aa7effe00a42cc7346c",
    "experiments/sadl_action_swap_replicate/healthcheck_parity.json":
        "ef3d7233493746086eccd44a83f0740a9b230e18b3c041b1318b257c535463cd",
    "experiments/sadl_action_swap_replicate/summary_table.csv":
        "35f3ee4ae694ef02d7c0884d05047a9d39fb36b87e20df24e6090358b1877a78",
    "experiments/sadl_action_swap_replicate/action_swap_contrasts.csv":
        "4d0b1425f429d82c38840fe1a6bef8dc2b7b655d4590c901c3b3107e3e876781",
    "experiments/sadl_action_swap_replicate/per_seed_metrics.csv":
        "df1498859ad6aa5f6c01323a930ccd7fbe31f03aa3ed3b84e6a6857f50eabf57",
    "experiments/sadl_action_swap_replicate/model_diagnostics.csv":
        "c41e5212a760502fa81f1a25e9225d3e41307d3af0b7c427eb2aa01fa5ac3735",
    "experiments/sadl_action_swap_replicate/action_swap_planning_summary.png":
        "a76a4b23500d73adae68ca1473ea714ce9984d86ef192c1c5d56493c026e4016",
    "experiments/sadl_action_swap_replicate/make_summary.log":
        "d282f830f3018a535c8031c8ce8d236460a488150947ab97985719d2ca759d8b",
    "experiments/sadl_action_swap_replicate/report.md":
        "1d0291c816b4d6aaf2a28e84463c93bb66a14a25fcd5c7463d841fb9a8500920",
}


def _load_ms():
    spec = importlib.util.spec_from_file_location(
        "asw_replicate_artifacts_ms", os.path.join(EXP, "make_summary.py"))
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


def test_frozen_integrity_still_111_plus_48():
    snap = asw._integrity_snapshot()
    assert snap["frozen_key_files_count"] == 111
    assert snap["frozen_key_files_all_unchanged"] is True
    assert snap["prior_screening_historical_hashes"]["count"] == 48
    assert snap["prior_screening_historical_hashes"]["all_unchanged"] is True
    assert asw._integrity_ok(snap) is True


def test_formal_results_exact_structure_and_verdict():
    res = _load(RESULTS)
    assert res["experiment"] == "sadl_action_swap_replicate"
    assert res["mode"] == "formal"
    assert res["seeds"] == [145, 146, 147, 148, 149]
    assert res["arm_order"] == ["residual", "residual_action_swap"]
    assert res["scorer_order"] == [
        "value_only_h256", "reward_plus_value_h64"]
    assert res["cell_order"] == asw.CELL_ORDER
    assert res["protocol_sha256"] == asw._sha(
        os.path.join(EXP, "protocol.md"))
    assert res["script_sha256"] == asw._sha(
        os.path.join(ROOT, "examples", "sadl_action_swap_replicate.py"))
    assert res["protocol_sha256"] == PINNED_HASHES[
        "experiments/sadl_action_swap_replicate/protocol.md"]
    assert res["script_sha256"] == PINNED_HASHES[
        "examples/sadl_action_swap_replicate.py"]
    status = res["run_status"]
    assert status["complete"] is True and status["exceeded"] is False
    assert status["planned_runs"] == 20 and status["completed_runs"] == 20
    assert status["wall_seconds"] <= 1200.0
    assert status["aborted_reason"] is None
    for key in ("integrity_before", "integrity_after"):
        integ = res[key]
        assert integ["frozen_key_files_count"] == 111
        assert integ["frozen_key_files_all_unchanged"] is True
        assert integ["prior_screening_historical_hashes"]["count"] == 48
        assert integ["prior_screening_historical_hashes"][
            "all_unchanged"] is True
    assert len(res["models"]) == 10
    assert [(m["arm"], int(m["seed"])) for m in res["models"]] == [
        (arm, seed) for seed in asw.SEEDS for arm in asw.ARM_ORDER]
    for m in res["models"]:
        assert asw._model_record_ok(
            m, asw.FIXED_CONFIG, int(m["seed"]))
        assert m["strict_view_permission_check"]["passed"] is True
        assert m["param_count"] == 219461
        assert m["reward_head_param_count"] == 2497
        assert set(m["value_heads"]) == {"64", "256"}
        assert m["value_heads"]["64"]["param_count"] == 6337
        assert m["value_heads"]["256"]["param_count"] == 74497
        for vh in m["value_heads"].values():
            assert vh["train_count"] == 1
            assert vh["params_unchanged_after_planning"] is True
            assert vh["param_digest_before_planning"] == \
                vh["param_digest_after_planning"]
        assert m["model_params_unchanged_after_planning"] is True
        sw = m["action_swap_train_stats"]
        assert sw["enabled"] == (m["arm"] == "residual_action_swap")
        assert sw["weight"] == 0.5 and sw["tau"] == 1.0
        if m["arm"] == "residual":
            assert sw["loss"] is None and sw["accuracy"] is None
            assert "action_swap" not in m["train_history_summary"]
            assert "action_swap_acc" not in m["train_history_summary"]
        else:
            assert sw["loss"] is not None and sw["accuracy"] is not None
            assert "last" in sw["loss"] and "last" in sw["accuracy"]
            assert "action_swap" in m["train_history_summary"]
            assert "action_swap_acc" in m["train_history_summary"]
    assert asw._models_aligned(res) is True
    total = 0
    for cell in asw.CELL_ORDER:
        assert asw._cell_aligned(res, cell) is True
        runs = asw._runs_for_cell(res, cell)
        assert [int(r["seed"]) for r in runs] == [145, 146, 147, 148, 149]
        for r in runs:
            assert asw._run_record_ok(
                r, cell, asw.FIXED_CONFIG, int(r["seed"])) is True
            assert r["deployable"] is True
            assert r["diagnostic_only"] is False
            assert r["uses_simulator_true_dynamics"] is False
            assert r["value_head_train_count"] == 1
            total += 1
    assert total == 20
    anim = res["analysis"]
    assert anim["all_cells_aligned"] is True
    ok, info = asw._analysis_matches(res, asw.FIXED_CONFIG)
    assert ok is True and info["max_abs_diff"] == 0.0
    dec = res["decision"]
    assert dec["verdict"] == "PREDICTOR_ACTION_SWAP_REPLICATED_MEAN_PLANNING"
    assert dec["complete"] is True
    assert dec["primary_option_id"] == "reward_plus_value_h64"
    assert dec["secondary_option_id"] == "value_only_h256"
    assert dec["residual_mean_pellets_per_episode"] == pytest.approx(
        0.375, abs=1e-12)
    assert dec["action_swap_mean_pellets_per_episode"] == pytest.approx(
        0.38333333333333336, abs=1e-12)
    assert dec["action_swap_minus_residual_mean"] == pytest.approx(
        0.00833333333333336, abs=1e-12)
    assert dec["positive"] is True
    assert dec["secondary_action_swap_minus_residual_mean"] == \
        pytest.approx(-0.008333333333333304, abs=1e-12)
    assert dec["secondary_descriptive"] == \
        "VALUE_ONLY_ACTION_SWAP_MEAN_NOT_BETTER"
    assert dec["complete_rule_used"] is False
    assert dec["p_value_used"] is False
    assert dec["per_seed_gate_used"] is False
    assert dec["oracle_dynamics_used"] is False
    assert isinstance(dec["diagnostics_not_gating"], list)
    assert "pred_norm_mse" in dec["diagnostics_not_gating"]
    assert "planning_mean_distance_px" in dec["diagnostics_not_gating"]
    diff = asw.s3._compare_exact(dec, asw.decide(res, anim), prefix="dec")
    assert diff["all_exact"] is True


def test_healthcheck_parity_and_validators():
    res = _load(RESULTS)
    hc = _load(HEALTHCHECK)
    assert hc["experiment"] == "sadl_action_swap_replicate"
    assert hc["mode"] == "healthcheck"
    assert hc["seeds"] == [145]
    assert hc["decision"] is None
    assert hc["protocol_sha256"] == PINNED_HASHES[
        "experiments/sadl_action_swap_replicate/protocol.md"]
    assert hc["script_sha256"] == PINNED_HASHES[
        "examples/sadl_action_swap_replicate.py"]
    assert hc["run_status"]["complete"] is True
    assert hc["run_status"]["completed_runs"] == 4
    assert hc["run_status"]["planned_runs"] == 4
    assert hc["run_status"]["wall_seconds"] <= 1200.0
    assert hc["run_status"]["wall_seconds"] == pytest.approx(
        37.51767921447754, abs=1e-9)
    assert len(hc["models"]) == 2
    val = asw.validate_healthcheck(hc, asw.FIXED_CONFIG)
    assert val["passed"] is True, val["errors"]
    assert len(val["checks"]) == 31
    assert all(val["checks"].values())
    assert hc["healthcheck"]["passed"] is True
    assert hc["healthcheck"]["checks"] == val["checks"]
    assert hc["healthcheck"]["errors"] == []
    parity = _load(PARITY)
    assert parity["seed"] == 145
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
        assert r["seeds_n"] == "5"
        assert "planning_pellets_per_episode ↑_mean" in r
        assert "planning_mean_distance_px ↓_mean" in r
        for key in ("pred_norm_mse ↓_mean",
                    "predictor_action_swap_mse_gap ↑_mean",
                    "action_explained_latent_variance_fraction ↑_mean",
                    "value_imag1_corr ↑_mean", "reward_head_corr ↑_mean"):
            assert r[key] != ""

    contrasts = _csv_rows(os.path.join(EXP, "action_swap_contrasts.csv"))
    assert len(contrasts) == 2
    by_oid = {r["option_id"]: r for r in contrasts}
    prim = by_oid["reward_plus_value_h64"]
    sec = by_oid["value_only_h256"]
    assert prim["primary_gate"] == "True"
    assert sec["primary_gate"] == "False"
    assert prim["descriptive_verdict"] == \
        "PREDICTOR_ACTION_SWAP_REPLICATED_MEAN_PLANNING"
    assert prim["pre_registered_primary_verdict"] == \
        "PREDICTOR_ACTION_SWAP_REPLICATED_MEAN_PLANNING"
    assert sec["descriptive_verdict"] == \
        "VALUE_ONLY_ACTION_SWAP_MEAN_NOT_BETTER"
    assert float(prim["residual_mean_pellets_per_episode ↑"]) == \
        pytest.approx(0.375, abs=1e-9)
    assert float(prim["action_swap_mean_pellets_per_episode ↑"]) == \
        pytest.approx(0.3833333333, abs=1e-9)
    assert float(
        prim["action_swap_minus_residual_pellets_per_episode ↑"]) == \
        pytest.approx(0.008333333333, abs=1e-9)
    assert float(prim["diff_seed145 ↑"]) == pytest.approx(0.1666666667)
    assert float(prim["diff_seed146 ↑"]) == pytest.approx(0.125)
    assert float(prim["diff_seed147 ↑"]) == pytest.approx(0.04166666667)
    assert float(prim["diff_seed148 ↑"]) == pytest.approx(-0.25)
    assert float(prim["diff_seed149 ↑"]) == pytest.approx(-0.04166666667)
    assert float(
        sec["action_swap_minus_residual_pellets_per_episode ↑"]) == \
        pytest.approx(-0.008333333333, abs=1e-9)
    assert float(sec["diff_seed145 ↑"]) == pytest.approx(0.2083333333)
    assert float(sec["diff_seed146 ↑"]) == pytest.approx(0.04166666667)
    assert float(sec["diff_seed147 ↑"]) == pytest.approx(0.08333333333)
    assert float(sec["diff_seed148 ↑"]) == pytest.approx(-0.25)
    assert float(sec["diff_seed149 ↑"]) == pytest.approx(-0.125)

    per_seed = _csv_rows(os.path.join(EXP, "per_seed_metrics.csv"))
    assert len(per_seed) == 20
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
    assert len(models) == 10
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
    assert "wall_s=37.517679" in hc_log
    run_log = open(os.path.join(EXP, "run.log"), encoding="utf-8").read()
    assert "completed=20/20" in run_log
    assert "wall_s=184.312629" in run_log
    assert "verdict=PREDICTOR_ACTION_SWAP_REPLICATED_MEAN_PLANNING" in run_log
    assert "B_minus_A=0.00833333333333336" in run_log
    assert "secondary_B_minus_A=-0.008333333333333304" in run_log
    assert "VALUE_ONLY_ACTION_SWAP_MEAN_NOT_BETTER" in run_log
    ms_log = open(os.path.join(EXP, "make_summary.log"),
                  encoding="utf-8").read()
    assert "stage5 summaries written" in ms_log
    assert "max_abs_diff\": 0.0" in ms_log
    assert "all_exact\": true" in ms_log
    assert "PREDICTOR_ACTION_SWAP_REPLICATED_MEAN_PLANNING" in ms_log
    report = open(REPORT, encoding="utf-8").read()
    for needle in (
            "PREDICTOR_ACTION_SWAP_REPLICATED_MEAN_PLANNING",
            "B − A 均值差 = +0.00833",
            "VALUE_ONLY_ACTION_SWAP_MEAN_NOT_BETTER",
            "0.3750 ± 0.1350", "0.3833 ± 0.1941",
            "−0.00833", "部分复现", "3/5",
            "seed 145", "184.312629", "37.517679", "613",
            "2e4e0c9e89f4e57866f08e139d5c9c40de769138a4524bf8b2cc22a37a9293c4",
            "c23f955c595eb5ba16408b5ae1bca6f23c3e8e3ecfb174001ca0e926f0f6f0ad",
            "未使用 oracle", "done", "unverified"):
        assert needle in report, needle
    readme = open(README, encoding="utf-8").read()
    assert "Stage 5" in readme
    assert "145–149" in readme
    assert "PREDICTOR_ACTION_SWAP_REPLICATED_MEAN_PLANNING" in readme
    assert "+0.0083" in readme and "−0.0083" in readme
    assert "f4f83412" in readme
    assert "c23f955c" in readme
    assert "111 frozen entries" in readme
