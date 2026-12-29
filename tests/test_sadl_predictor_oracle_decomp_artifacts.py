"""Read-only artifact checks for Stage-3 predictor-oracle decomposition.

Never trains a model and never modifies artifacts or frozen results.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
EXP_REL = "experiments/sadl_predictor_oracle_decomp"
EXP_DIR = os.path.join(ROOT, EXP_REL)
for _p in (ROOT, EXAMPLES, EXP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sadl_predictor_oracle_decomp as s3  # noqa: E402
import make_summary as ms  # noqa: E402

SEEDS = [139, 140, 141]
CELLS = list(s3.CELL_ORDER)
OPTIONS = list(s3.SELECTED_OPTIONS)

PROTOCOL_SHA = (
    "70fd16e984b37085ad7062be536878e3888fb4a9830e90fcdee9ff092874d473")
SCRIPT_SHA = (
    "e7d929f7849af192707f6c27bf2e81a7e6f56aa0cc35d410185347150f697a4b")
UNIT_TEST_SHA = (
    "1b3990d1fb443b10837845f22b4b98ef036783ba8ae632393db6e4d4d88e3a06")
MAKE_SUMMARY_PRE_SHA = (
    "d55ddd5f36d2a661d23baecfc94d98614b576e5c24823a3e7c202340d0559d71")
MAKE_SUMMARY_FINAL_SHA = (
    "9f6f6bd03329c43daf517665ab6200837889a1dab85b27886b2d734f56ff835c")
RESULTS_SHA = (
    "78c9635c0473c71250b87158a024b0a74d3f60063db1289f74da12b5c8cab239")
RUN_LOG_SHA = (
    "548ef61271d25d871b8f08e349a2dfb72ed37419a6f330ba24fd50074f6ada65")
HEALTHCHECK_SHA = (
    "a2c37d5546bb415038035c79421eed3e754c89849ad2076ba9144cdb2185421a")
HEALTHCHECK_LOG_SHA = (
    "a67528810edd26d9e01beb7838430c700a5be3e5d192a69ace8867305a1ed457")
HEALTHCHECK_PARITY_SHA = (
    "ea42a55ac592b3859de2d89705e8f43a121d0e190931fe5cfe0a7a4d9b0c6ea4")
ATTEMPT1_RESULTS_SHA = (
    "18584f97c4f67a66d911b87e78bfe6c97089b70ec0f33a24966810ec82ca958a")
ATTEMPT1_LOG_SHA = (
    "afd5d754cb4918304649e0131bb67160bbea16e2c81616d60bc976c334e88bd3")
ATTEMPT1_MANIFEST_SHA = (
    "a16935ce8729c8d509b804ba0e0c8213ff09dba4195ecbc855fec0399b124008")
ATTEMPT_PARITY_SHA = (
    "e537e76698b821cc7d9074bf2785b4acf56ef9fc52d4092d2bd014b501d064d9")
SUMMARY_CSV_SHA = (
    "14227154c962e8f65c44511c70096ae5be8c51e3d0a2abc2527c0fabdbe93f0c")
CONTRAST_CSV_SHA = (
    "03e9213d341b98639d1207d8649851e20d72f036b4f47b04cd6dbd53c5e67a1e")
PER_SEED_CSV_SHA = (
    "cd2d7d781b099a0da6a714c8089736754beaadac41755db9c6d8309853c02e58")
MODEL_DIAG_CSV_SHA = (
    "c2955484c748564a6fe1f715c4dcfdba1e40de4b5ce64477b9074499f66a9869")
PNG_SHA = (
    "e7721168b98645b6b8a1172114e08ea6dcd310ea30e1e02a8d91c745b8d35c74")
STAGE2_RESULTS_SHA = (
    "583e64585500e047972ffce8ed8fcec05856fba580833ced64013cc5d9dc8c96")


def _load(name, base=EXP_DIR):
    with open(os.path.join(base, name), "r", encoding="utf-8") as f:
        return json.load(f)


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _finite_tree(obj):
    if isinstance(obj, dict):
        return all(_finite_tree(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_finite_tree(v) for v in obj)
    if isinstance(obj, float):
        return math.isfinite(obj)
    return True


def test_formal_results_12_runs_stage2_parity_and_integrity():
    res = _load("results.json")
    ms.validate_results(res)
    assert res["mode"] == "formal"
    st = res["run_status"]
    assert st["complete"] is True
    assert st["completed_runs"] == 12
    assert st["planned_runs"] == 12
    assert st["aborted_reason"] is None
    assert st["exceeded"] is False
    assert st["wall_seconds"] <= 1200.0
    assert res["protocol_sha256"] == PROTOCOL_SHA
    assert res["script_sha256"] == SCRIPT_SHA
    assert res["environment"]["git_commit"] == (
        "9d2e697d2f91f67c570c8ec53aae5f5df8a27531")
    assert res["seeds"] == SEEDS
    assert res["selected_options"] == OPTIONS
    assert res["dynamics_order"] == ["learned", "oracle_dynamics"]
    assert list(res["cell_results"].keys()) == CELLS
    assert _finite_tree(res)

    assert _sha(os.path.join(EXP_DIR, "protocol.md")) == PROTOCOL_SHA
    assert _sha(os.path.join(EXP_DIR, "results.json")) == RESULTS_SHA
    assert _sha(os.path.join(EXP_DIR, "run.log")) == RUN_LOG_SHA
    assert _sha(os.path.join(EXP_DIR, "healthcheck.json")) == HEALTHCHECK_SHA
    assert _sha(os.path.join(EXP_DIR, "healthcheck.log")) == (
        HEALTHCHECK_LOG_SHA)
    assert _sha(os.path.join(EXP_DIR, "healthcheck_parity.json")) == (
        HEALTHCHECK_PARITY_SHA)
    assert _sha(os.path.join(EXP_DIR, "summary_table.csv")) == SUMMARY_CSV_SHA
    assert _sha(os.path.join(EXP_DIR, "oracle_dynamics_contrasts.csv")) == (
        CONTRAST_CSV_SHA)
    assert _sha(os.path.join(EXP_DIR, "per_seed_metrics.csv")) == (
        PER_SEED_CSV_SHA)
    assert _sha(os.path.join(EXP_DIR, "model_diagnostics.csv")) == (
        MODEL_DIAG_CSV_SHA)
    assert _sha(os.path.join(EXP_DIR, "predictor_oracle_summary.png")) == (
        PNG_SHA)
    assert _sha(os.path.join(EXP_DIR, "attempt1_attempt2_parity.json")) == (
        ATTEMPT_PARITY_SHA)
    assert _sha(os.path.join(ROOT, "examples",
                             "sadl_predictor_oracle_decomp.py")) == SCRIPT_SHA
    assert _sha(os.path.join(ROOT, "tests",
                             "test_sadl_predictor_oracle_decomp.py")) == (
        UNIT_TEST_SHA)
    assert _sha(os.path.join(EXP_DIR, "make_summary.py")) == (
        MAKE_SUMMARY_FINAL_SHA)
    assert _sha(os.path.join(EXP_DIR, "make_summary.py")) != (
        MAKE_SUMMARY_PRE_SHA)
    assert MAKE_SUMMARY_PRE_SHA in open(
        os.path.join(EXP_DIR, "protocol.md"), encoding="utf-8").read()

    dec = res["decision"]
    assert dec["complete"] is True
    assert dec["verdict"] == "ORACLE_DYNAMICS_IMPROVES_BOTH_SCORERS"
    assert dec["predictor_error_contribution_verdict"] == (
        "PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_BOTH_SCORERS")
    assert dec["oracle_minus_learned_positive_by_option"] == {
        "value_only_h256": True, "reward_plus_value_h64": True}
    assert dec["deployability"]["learned"] is True
    assert dec["deployability"]["oracle_dynamics"] is False
    assert dec["oracle_minus_learned_by_option"]["value_only_h256"] == (
        pytest.approx(0.3888888888888889, abs=1e-15))
    assert dec["oracle_minus_learned_by_option"]["reward_plus_value_h64"] == (
        pytest.approx(0.15277777777777785, abs=1e-15))

    for key in ("integrity_before", "integrity_after"):
        snap = res[key]
        assert s3._integrity_ok(snap) is True
        assert snap["frozen_key_files_all_unchanged"] is True
        assert snap["frozen_key_files_count"] == 68
        assert len(snap["frozen_key_files"]) == 68
        prior = snap["prior_screening_historical_hashes"]
        assert prior["all_unchanged"] is True
        assert prior["count"] == 48
    cur = s3._integrity_snapshot()
    assert s3._integrity_ok(cur) is True
    assert cur["frozen_key_files_count"] == 68
    assert len(s3.FROZEN_HASHES) == 68
    assert _sha(os.path.join(ROOT, s3.STAGE2_RESULTS_REL)) == (
        STAGE2_RESULTS_SHA)

    models = res["models"]
    assert [m["seed"] for m in models] == SEEDS
    for m in models:
        assert s3._model_record_ok(m, s3.FIXED_CONFIG, m["seed"])
        assert m["status"] == "completed"
        assert m["param_count"] == 219461
        assert m["world_model"]["selected_config_id"] == "original"
        assert m["world_model"]["arm"] == "residual"
        assert m["stage2_reconstruction_parity"]["all_exact"] is True
        assert m["stage2_reconstruction_parity"][
            "model_digest_exact"] is True
        assert m["stage2_reconstruction_parity"][
            "value_head_digests_exact"] is True
        assert m["stage2_reconstruction_parity"]["model_core_exact"] is True
        assert m["stage2_reconstruction_parity"][
            "all_learned_plans_exact"] is True
        assert m["oracle_adapter_selfcheck"]["passed"] is True
        assert m["oracle_adapter_selfcheck"][
            "max_abs_diff_vs_true_step_encode"] == 0.0
        assert m["oracle_adapter_selfcheck"]["source_world_unchanged"] is True
        assert m["oracle_view_interface_check"]["passed"] is True
        assert m["strict_view_permission_check"]["passed"] is True
        assert m["model_params_unchanged_after_planning"] is True
        assert m["model_param_digest_before_planning"] == (
            m["model_param_digest_after_planning"])
        audit = m["reuse_audit"]
        assert audit["world_model_train_calls"] == 1
        assert audit["value_heads_train_calls_by_hidden"] == {
            "64": 1, "256": 1}
        assert audit["planning_runs"] == 4
        assert audit["oracle_dynamics_training_runs"] == 0
        assert audit["oracle_dynamics_deployable"] is False
        assert audit["oracle_dynamics_diagnostic_only"] is True
        for h in (64, 256):
            vh = m["value_heads"][str(h)]
            assert vh["param_digest_before_planning"] == (
                vh["param_digest_after_planning"])
            assert vh["params_unchanged_after_planning"] is True

    total_runs = 0
    for cell in CELLS:
        runs = s3._runs_for_cell(res, cell)
        assert [r["seed"] for r in runs] == SEEDS
        total_runs += len(runs)
        is_oracle = cell.endswith("::oracle_dynamics")
        for run in runs:
            assert s3._run_record_ok(
                run, cell, s3.FIXED_CONFIG, run["seed"])
            assert run["deployable"] is (not is_oracle)
            assert run["diagnostic_only"] is is_oracle
            assert run["uses_simulator_true_dynamics"] is is_oracle
            if is_oracle:
                ot = run["oracle_transition_stats"]
                assert ot["matches_expected"] is True
                assert ot["decisions"] == 1536
                assert ot["forward_calls"] == 18432
                assert ot["world_steps"] == 1179648
                assert ot["frames_encoded"] == 1179648
                assert ot["encoding_calls"] == 18432
                assert ot["decision_resets"] == 4608
                assert ot["live_world_unchanged_during_plan"] is True
            else:
                assert run["oracle_transition_stats"] is None
    assert total_runs == 12


def test_healthcheck_and_seed139_parity():
    hc = _load("healthcheck.json")
    res = _load("results.json")
    ms.validate_healthcheck_document(hc)
    assert hc["mode"] == "healthcheck"
    assert hc["run_status"]["complete"] is True
    assert hc["run_status"]["completed_runs"] == 4
    assert hc["run_status"]["planned_runs"] == 4
    assert hc["run_status"]["exceeded"] is False
    assert hc["run_status"]["wall_seconds"] <= 1200.0
    assert hc["decision"] is None
    assert hc["seeds"] == [139]
    hh = hc["healthcheck"]
    assert hh["passed"] is True
    assert len(hh["checks"]) == 32
    assert all(hh["checks"].values())
    assert hh["errors"] == []
    assert len(hc["models"]) == 1
    assert hc["models"][0]["stage2_reconstruction_parity"]["all_exact"] is True

    stored = _load("healthcheck_parity.json")
    assert stored["healthcheck_sha256"] == HEALTHCHECK_SHA
    assert stored["formal_sha256"] == RESULTS_SHA
    assert stored["seed"] == 139
    assert stored["cells_compared"] == CELLS
    assert stored["n_numeric_fields"] == 6640
    assert stored["max_abs_diff"] == 0.0
    assert stored["all_exact"] is True
    assert stored["issues"] == []
    recomputed = ms.compute_healthcheck_parity(hc, res)
    diff = s3._compare_exact(stored, recomputed, prefix="stored_parity")
    assert diff["all_exact"] is True, diff["issues"]


def test_attempt1_preserved_and_attempt_parity():
    a1_dir = os.path.join(EXP_DIR, "attempts", "attempt1_wall_exceeded")
    assert _sha(os.path.join(a1_dir, "results.json")) == ATTEMPT1_RESULTS_SHA
    assert _sha(os.path.join(a1_dir, "run.log")) == ATTEMPT1_LOG_SHA
    assert _sha(os.path.join(a1_dir, "manifest.json")) == ATTEMPT1_MANIFEST_SHA
    a1 = _load("results.json", a1_dir)
    res = _load("results.json")
    assert a1["mode"] == "formal"
    st = a1["run_status"]
    assert st["exceeded"] is True
    assert st["complete"] is False
    assert st["completed_runs"] == 12
    assert st["planned_runs"] == 12
    assert st["wall_seconds"] > 1200.0
    assert "wall_seconds_exceeded_after_run" in st["aborted_reason"]
    assert a1["decision"]["verdict"] == "INCOMPLETE"
    assert a1["decision"]["complete"] is False
    assert a1["decision"]["oracle_minus_learned_by_option"] is None
    assert sum(len(v["runs"]) for v in a1["cell_results"].values()) == 12
    # anomalous single run preserved in attempt 1
    r140 = [r for r in s3._runs_for_cell(
        a1, "reward_plus_value_h64::oracle_dynamics")
        if r["seed"] == 140][0]
    assert r140["plan_seconds"] == pytest.approx(638.8305554389954,
                                                 abs=1e-6)

    man = _load("manifest.json", a1_dir)
    assert man["files"][0]["sha256"] == ATTEMPT1_RESULTS_SHA
    assert man["files"][1]["sha256"] == ATTEMPT1_LOG_SHA
    assert man["attempt2"]["results_sha256"] == RESULTS_SHA
    assert man["attempt2"]["run_log_sha256"] == RUN_LOG_SHA
    assert man["parity"]["all_exact"] is True
    assert man["parity"]["max_abs_diff"] == 0.0

    par = _load("attempt1_attempt2_parity.json")
    assert par["attempt1_sha256"] == ATTEMPT1_RESULTS_SHA
    assert par["attempt1_log_sha256"] == ATTEMPT1_LOG_SHA
    assert par["attempt2_sha256"] == RESULTS_SHA
    assert par["attempt2_log_sha256"] == RUN_LOG_SHA
    assert par["attempt1_run_status"]["complete"] is False
    assert par["attempt2_run_status"]["complete"] is True
    assert par["attempt2_run_status"]["wall_seconds"] == pytest.approx(
        680.2792987823486, abs=1e-6)
    assert par["n_numeric_fields"] == 19941
    assert par["max_abs_diff"] == 0.0
    assert par["all_exact"] is True
    assert par["issues"] == []
    a1s = ms._strip_timings(
        {"models": a1["models"], "cell_results": a1["cell_results"]})
    a2s = ms._strip_timings(
        {"models": res["models"], "cell_results": res["cell_results"]})
    diff = s3._compare_exact(a2s, a1s, prefix="recomputed_attempts")
    assert diff["all_exact"] is True
    assert diff["max_abs_diff"] == 0.0
    assert diff["n_numeric_fields"] == 19941


def test_csvs_figure_report_and_readme():
    res = _load("results.json")

    def rows(name):
        with open(os.path.join(EXP_DIR, name), "r", encoding="utf-8-sig",
                  newline="") as f:
            return list(csv.DictReader(f))

    summary = rows("summary_table.csv")
    assert len(summary) == 4
    assert [r["cell_id"] for r in summary] == CELLS
    assert "planning_pellets_per_episode ↑_mean" in summary[0]
    assert "planning_mean_distance_px ↓_mean" in summary[0]
    assert "stepwise_action_agreement_vs_learned ↔_mean (oracle only)" in (
        summary[0])
    assert "reward_head_mse ↓_mean" in summary[0]
    for r, cell in zip(summary, CELLS):
        is_oracle = cell.endswith("::oracle_dynamics")
        assert r["deployable"] == ("false" if is_oracle else "true")
        assert r["diagnostic_only"] == ("true" if is_oracle else "false")
        assert r["uses_simulator_true_dynamics"] == (
            "true" if is_oracle else "false")
        dec_mean = res["decision"]["mean_pellets_by_cell"][cell]
        assert float(r["planning_pellets_per_episode ↑_mean"]) == (
            pytest.approx(dec_mean, abs=1e-9))

    contrasts = rows("oracle_dynamics_contrasts.csv")
    assert len(contrasts) == 2
    assert [r["option_id"] for r in contrasts] == OPTIONS
    assert "oracle_minus_learned_pellets_per_episode ↑_mean (positive=oracle better)" in (
        contrasts[0])
    assert "oracle_minus_learned_mean_distance_px ↓_mean (negative=oracle closer)" in (
        contrasts[0])
    assert "oracle_action_agreement_vs_learned ↔_mean" in contrasts[0]
    for r, oid in zip(contrasts, OPTIONS):
        assert r["direction_verdict"] == (
            "ORACLE_DYNAMICS_BETTER_THAN_LEARNED")
        assert r["oracle_dynamics_deployable"] == "false"
        assert r["oracle_dynamics_diagnostic_only"] == "true"
        assert float(r["oracle_minus_learned_pellets_per_episode ↑_mean (positive=oracle better)"]) == (
            pytest.approx(
                res["decision"]["oracle_minus_learned_by_option"][oid],
                abs=1e-9))

    per_seed = rows("per_seed_metrics.csv")
    assert len(per_seed) == 12
    assert sorted(int(r["seed"]) for r in per_seed) == sorted(SEEDS * 4)
    assert "planning_pellets_per_episode ↑" in per_seed[0]
    assert "planning_mean_distance_px ↓" in per_seed[0]
    assert "stepwise_action_agreement_vs_learned ↔" in per_seed[0]
    assert "preregistered_primary_metric" in per_seed[0]
    for r in per_seed:
        assert r["preregistered_primary_metric"] == "true"
        assert r["oracle_transitions_world_steps ↔"] == (
            "1179648" if r["dynamics"] == "oracle_dynamics" else "")
    oracle_rows = [r for r in per_seed if r["dynamics"] == "oracle_dynamics"]
    assert len(oracle_rows) == 6
    for r in oracle_rows:
        assert 0.0 <= float(
            r["stepwise_action_agreement_vs_learned ↔"]) <= 1.0

    model_rows = rows("model_diagnostics.csv")
    assert len(model_rows) == 3
    assert [int(r["seed"]) for r in model_rows] == SEEDS
    for r in model_rows:
        assert r["stage2_reconstruction_all_exact ↔"] == "true"
        assert r["oracle_adapter_selfcheck_passed ↔"] == "true"
        assert r["oracle_adapter_selfcheck_max_abs_diff ↓"] == "0"
        assert r["strict_view_permission_check_passed ↔"] == "true"
        assert r["oracle_view_interface_check_passed ↔"] == "true"

    png = os.path.join(EXP_DIR, "predictor_oracle_summary.png")
    with open(png, "rb") as f:
        sig = f.read(8)
    assert sig == b"\x89PNG\r\n\x1a\n"
    assert os.path.getsize(png) > 20000

    report = open(os.path.join(EXP_DIR, "report.md"), encoding="utf-8").read()
    for needle in (
            "ORACLE_DYNAMICS_IMPROVES_BOTH_SCORERS",
            "PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_BOTH_SCORERS",
            "value_only_h256", "reward_plus_value_h64",
            "+0.3889", "+0.1528", "仅诊断", "不是可部署",
            "attempt 1", "attempt 2", "1208.519858", "638.83",
            "attempt1_attempt2_parity.json", "19941",
            MAKE_SUMMARY_PRE_SHA, MAKE_SUMMARY_FINAL_SHA,
            "pred_action_swap", "action_swap_weight=0.5",
            "action_swap_tau=1.0", "142、143、144",
            "PREDICTOR_ACTION_SWAP_IMPROVES_MEAN_PLANNING",
            "PREDICTOR_ACTION_SWAP_NO_MEAN_IMPROVEMENT",
            "不实现、不运行", "未实现未运行"):
        assert needle in report, needle
    assert "68" in report and "48" in report
    assert "REPORT_SHA" not in report

    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    for needle in (
            "Stage 3 predictor-oracle planning decomposition",
            "ORACLE_DYNAMICS_IMPROVES_BOTH_SCORERS",
            "PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_BOTH_SCORERS",
            "pred_action_swap", "sadl_predictor_oracle_decomp"):
        assert needle in readme, needle


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
