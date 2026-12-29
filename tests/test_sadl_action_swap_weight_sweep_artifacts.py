"""Read-only artifact checks for Stage-6 action-swap weight sweep (seeds 150-152)."""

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

import sadl_action_swap_weight_sweep as asw  # noqa: E402

EXP = os.path.join(ROOT, "experiments", "sadl_action_swap_weight_sweep")
RESULTS = os.path.join(EXP, "results.json")
HEALTHCHECK = os.path.join(EXP, "healthcheck.json")
PARITY = os.path.join(EXP, "healthcheck_parity.json")
REPORT = os.path.join(EXP, "report.md")
README = os.path.join(ROOT, "README.md")

PINNED_HASHES = {
    "examples/sadl_action_swap_weight_sweep.py":
        "ad8afb497604b04050e0e95847c54d5fa41e37f69bcddfee5e8f7d907e37b719",
    "tests/test_sadl_action_swap_weight_sweep.py":
        "eaab179ad62f280aaa9c70534b97a04da54bf664d935b4550897008d94e42d51",
    "experiments/sadl_action_swap_weight_sweep/protocol.md":
        "3214e40541a929715463ed661fe407b9dd8f9891079e2aef5bee6e895af5712e",
    "experiments/sadl_action_swap_weight_sweep/make_summary.py":
        "c32dc6793f442795f38aa6ded4d72b6894b791fb9ba495cf642ddcc180b43612",
    "experiments/sadl_action_swap_weight_sweep/results.json":
        "ef3b226ad6d1a63006c037064a0c6e5314e8f82e37ebfc5ae3c5b04abb3ae180",
    "experiments/sadl_action_swap_weight_sweep/run.log":
        "2583596dde45ec7f66ef4d6c485aaa39e745fa566d99527054d8a5e8d3f65a98",
    "experiments/sadl_action_swap_weight_sweep/healthcheck.json":
        "34e267b30a0d4ef64e8fe564fd621db4bf6bd130b62049334a17cf29ef66389d",
    "experiments/sadl_action_swap_weight_sweep/healthcheck.log":
        "fadf46d93e04b9d2cd989e447ccfbb017bf3a205ca7f38c32c5fbdecd4e28c68",
    "experiments/sadl_action_swap_weight_sweep/healthcheck_parity.json":
        "69fbe88b94e073b4b83c0aae20b6325879eaa07441b37150ecc0f0ad839e1822",
    "experiments/sadl_action_swap_weight_sweep/summary_table.csv":
        "fc70187068ad02f71a2accf8c09101b0841f8b4295bf10812a05d96a915e0f07",
    "experiments/sadl_action_swap_weight_sweep/weight_contrasts.csv":
        "af4c8d0cafcaae159d41c7172bdae10b6ba67fea5ccdbc013c8ec32b601e745e",
    "experiments/sadl_action_swap_weight_sweep/per_seed_metrics.csv":
        "40bfe9294010bcd1249fc18af0ac92632f75028e298874dd2519254c9b31c2b7",
    "experiments/sadl_action_swap_weight_sweep/model_diagnostics.csv":
        "a70d478f0d5c1829eb2dcdddd5368c0c7baee8a7b0755415ea1f01d0b500f0a1",
    "experiments/sadl_action_swap_weight_sweep/action_swap_weight_sweep.png":
        "4e59c32ecf0348c315c0f9e4efe0c506a0ad8be31be20ea492a639472572a400",
    "experiments/sadl_action_swap_weight_sweep/make_summary.log":
        "eb81f23de1dc61b719983c6196ae5c522d9e92a73a40a83292d290390c6c913c",
    "experiments/sadl_action_swap_weight_sweep/report.md":
        "14b335081cb28a49f4faf4f8908fa86d98d067bf8b22925c7d27491a7fdf4a85",
}


def _load_ms():
    spec = importlib.util.spec_from_file_location(
        "asw_weight_artifacts_ms", os.path.join(EXP, "make_summary.py"))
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


def test_frozen_integrity_still_129_plus_48():
    snap = asw._integrity_snapshot()
    assert snap["frozen_key_files_count"] == 129
    assert snap["frozen_key_files_all_unchanged"] is True
    assert snap["prior_screening_historical_hashes"]["count"] == 48
    assert snap["prior_screening_historical_hashes"]["all_unchanged"] is True
    assert asw._integrity_ok(snap) is True


def test_formal_results_exact_structure_and_verdict():
    res = _load(RESULTS)
    assert res["experiment"] == "sadl_action_swap_weight_sweep"
    assert res["mode"] == "formal"
    assert res["seeds"] == [150, 151, 152]
    assert res["healthcheck_seed"] == 150
    assert res["arm_order"] == asw.ARM_ORDER
    assert res["scorer_order"] == asw.SCORER_ORDER
    assert res["cell_order"] == asw.CELL_ORDER
    assert list(res["cells"]) == asw.CELL_ORDER
    assert list(res["cell_results"]) == asw.CELL_ORDER
    assert res["protocol_sha256"] == asw._sha(
        os.path.join(EXP, "protocol.md"))
    assert res["script_sha256"] == asw._sha(
        os.path.join(ROOT, "examples", "sadl_action_swap_weight_sweep.py"))
    assert res["protocol_sha256"] == PINNED_HASHES[
        "experiments/sadl_action_swap_weight_sweep/protocol.md"]
    assert res["script_sha256"] == PINNED_HASHES[
        "examples/sadl_action_swap_weight_sweep.py"]
    assert res["intervention"]["single_variable"] == "action_swap_weight"
    assert res["intervention"]["weights"] == [0.0, 0.1, 0.25, 0.5]
    assert res["intervention"]["baseline_pred_action_swap"] is False
    assert res["intervention"]["arm_train_kwargs_differ_only_in"] == [
        "pred_action_swap", "action_swap_weight"]
    assert res["intervention"]["active_weight_arms_differ_only_in"] == [
        "action_swap_weight"]
    status = res["run_status"]
    assert status["complete"] is True and status["exceeded"] is False
    assert status["planned_runs"] == 24 and status["completed_runs"] == 24
    assert status["wall_seconds"] <= 1200.0
    assert status["wall_seconds"] == pytest.approx(
        219.95169401168823, abs=1e-9)
    assert status["aborted_reason"] is None
    for key in ("integrity_before", "integrity_after"):
        integ = res[key]
        assert integ["frozen_key_files_count"] == 129
        assert integ["frozen_key_files_all_unchanged"] is True
        assert integ["prior_screening_historical_hashes"]["count"] == 48
        assert integ["prior_screening_historical_hashes"][
            "all_unchanged"] is True
    assert len(res["models"]) == 12
    assert [(int(m["seed"]), m["arm"]) for m in res["models"]] == [
        (seed, arm) for seed in asw.SEEDS for arm in asw.ARM_ORDER]
    for m in res["models"]:
        assert m["status"] == "completed"
        assert int(m["steps"]) == 600
        assert int(m["train_episodes"]) == 64
        assert int(m["train_transitions"]) == 2048
        assert asw._model_record_ok(
            m, asw.FIXED_CONFIG, int(m["seed"])) is True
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
        spec = asw.ARM_SPECS[m["arm"]]
        sw = m["action_swap_train_stats"]
        assert sw["enabled"] is (m["arm"] != asw.BASELINE_ARM)
        assert sw["weight"] == spec["action_swap_weight"]
        assert sw["tau"] == 1.0
        if m["arm"] == asw.BASELINE_ARM:
            assert spec["pred_action_swap"] is False
            assert sw["loss"] is None and sw["accuracy"] is None
            assert "action_swap" not in m["train_history_summary"]
            assert "action_swap_acc" not in m["train_history_summary"]
        else:
            assert spec["pred_action_swap"] is True
            assert sw["loss"] is not None and sw["accuracy"] is not None
            assert sw["loss"] == m["train_history_summary"]["action_swap"]
            assert sw["accuracy"] == \
                m["train_history_summary"]["action_swap_acc"]
            assert "last" in sw["loss"] and "last" in sw["accuracy"]
            assert "action_swap" in m["train_history_summary"]
            assert "action_swap_acc" in m["train_history_summary"]
    assert asw._models_aligned(res) is True
    total = 0
    for cell in asw.CELL_ORDER:
        assert asw._cell_aligned(res, cell) is True
        runs = asw._runs_for_cell(res, cell)
        assert [int(r["seed"]) for r in runs] == [150, 151, 152]
        for r in runs:
            assert asw._run_record_ok(
                r, cell, asw.FIXED_CONFIG, int(r["seed"])) is True
            assert r["deployable"] is True
            assert r["diagnostic_only"] is False
            assert r["uses_simulator_true_dynamics"] is False
            assert r["value_head_train_count"] == 1
            total += 1
    assert total == 24
    anim = res["analysis"]
    assert anim["all_cells_aligned"] is True
    assert anim["baseline_arm"] == asw.BASELINE_ARM
    assert anim["weights_evaluated"] == [0.0, 0.1, 0.25, 0.5]
    ok, info = asw._analysis_matches(res, asw.FIXED_CONFIG)
    assert ok is True and info["max_abs_diff"] == 0.0
    primary = anim["by_scorer"]["reward_plus_value_h64"]
    secondary = anim["by_scorer"]["value_only_h256"]
    assert primary["arms"]["weight_0.0"]["pellets_per_episode"][
        "mean"] == pytest.approx(0.5, abs=1e-12)
    assert primary["arms"]["weight_0.1"]["pellets_per_episode"][
        "mean"] == pytest.approx(0.40277777777777785, abs=1e-12)
    assert primary["arms"]["weight_0.25"]["pellets_per_episode"][
        "mean"] == pytest.approx(0.2916666666666667, abs=1e-12)
    assert primary["arms"]["weight_0.5"]["pellets_per_episode"][
        "mean"] == pytest.approx(0.2777777777777778, abs=1e-12)
    assert secondary["arms"]["weight_0.0"]["pellets_per_episode"][
        "mean"] == pytest.approx(0.5138888888888888, abs=1e-12)
    assert primary["diagnostics"]["pred_norm_mse"]["weight_0.0"][
        "mean"] == pytest.approx(1.04450429, abs=1e-7)
    assert primary["diagnostics"]["pred_norm_mse"]["weight_0.1"][
        "mean"] == pytest.approx(1.144262, abs=1e-5)
    assert primary["diagnostics"]["predictor_action_swap_mse_gap"][
        "weight_0.5"]["mean"] == pytest.approx(0.0428229, abs=1e-5)
    dec = res["decision"]
    assert dec["verdict"] == "NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE"
    assert dec["complete"] is True
    assert dec["primary_option_id"] == "reward_plus_value_h64"
    assert dec["secondary_option_id"] == "value_only_h256"
    assert dec["baseline_arm"] == "weight_0.0"
    assert dec["baseline_weight"] == 0.0
    assert dec["weights_evaluated"] == [0.0, 0.1, 0.25, 0.5]
    assert dec["best_weight"] == 0.0
    assert dec["best_arm"] == "weight_0.0"
    assert dec["best_mean_pellets_per_episode"] == pytest.approx(
        0.5, abs=1e-12)
    assert dec["baseline_mean_pellets_per_episode"] == pytest.approx(
        0.5, abs=1e-12)
    assert dec["best_minus_baseline_mean"] == pytest.approx(0.0, abs=1e-12)
    assert dec["any_weight_beats_baseline"] is False
    assert dec["positive"] is False
    assert dec["beating_weights"] == []
    assert dec["max_nonzero_weight_mean_pellets_per_episode"] == \
        pytest.approx(0.40277777777777785, abs=1e-12)
    assert dec["max_nonzero_minus_baseline_mean"] == pytest.approx(
        -0.0972222222222221, abs=1e-12)
    assert dec["primary_arm_means_pellets_per_episode"] == \
        pytest.approx({
            "weight_0.0": 0.5, "weight_0.1": 0.40277777777777785,
            "weight_0.25": 0.2916666666666667,
            "weight_0.5": 0.2777777777777778}, abs=1e-12)
    assert dec["primary_arm_minus_baseline_by_seed"]["weight_0.1"] == \
        pytest.approx({"150": -0.20833333333333331,
                       "151": -0.04166666666666663,
                       "152": -0.041666666666666685}, abs=1e-12)
    assert dec["secondary_best_weight_descriptive"] == 0.0
    assert dec["secondary_best_mean_descriptive"] == pytest.approx(
        0.5138888888888888, abs=1e-12)
    assert dec["secondary_arm_means_pellets_per_episode"] == \
        pytest.approx({
            "weight_0.0": 0.5138888888888888,
            "weight_0.1": 0.47222222222222215,
            "weight_0.25": 0.2777777777777778,
            "weight_0.5": 0.2916666666666667}, abs=1e-12)
    assert dec["secondary_arm_minus_baseline"]["weight_0.1"] == \
        pytest.approx(-0.041666666666666685, abs=1e-12)
    assert dec["complete_rule_used"] is False
    assert dec["p_value_used"] is False
    assert dec["per_seed_gate_used"] is False
    assert dec["oracle_dynamics_used"] is False
    assert dec["all_arms_learned_and_deployable"] is True
    assert isinstance(dec["diagnostics_not_gating"], list)
    for key in ("pred_norm_mse", "value_imag1_corr",
                "planning_mean_distance_px",
                "predictor_action_swap_mse_gap",
                "action_explained_latent_variance_fraction",
                "predictor_action_to_state_variance_ratio",
                "reward_head_corr", "reward_head_r2", "reward_head_mse"):
        assert key in dec["diagnostics_not_gating"]
    diff = asw.s3._compare_exact(dec, asw.decide(res, anim), prefix="dec")
    assert diff["all_exact"] is True


def test_healthcheck_parity_and_validators():
    res = _load(RESULTS)
    hc = _load(HEALTHCHECK)
    assert hc["experiment"] == "sadl_action_swap_weight_sweep"
    assert hc["mode"] == "healthcheck"
    assert hc["seeds"] == [150]
    assert hc["decision"] is None
    assert hc["protocol_sha256"] == PINNED_HASHES[
        "experiments/sadl_action_swap_weight_sweep/protocol.md"]
    assert hc["script_sha256"] == PINNED_HASHES[
        "examples/sadl_action_swap_weight_sweep.py"]
    assert hc["run_status"]["complete"] is True
    assert hc["run_status"]["completed_runs"] == 8
    assert hc["run_status"]["planned_runs"] == 8
    assert hc["run_status"]["wall_seconds"] <= 1200.0
    assert hc["run_status"]["wall_seconds"] == pytest.approx(
        87.9895601272583, abs=1e-9)
    assert len(hc["models"]) == 4
    assert len(hc["cell_results"]) == 8
    assert [(int(m["seed"]), m["arm"]) for m in hc["models"]] == [
        (150, arm) for arm in asw.ARM_ORDER]
    val = asw.validate_healthcheck(hc, asw.FIXED_CONFIG)
    assert val["passed"] is True, val["errors"]
    assert len(val["checks"]) == 31
    assert all(val["checks"].values())
    assert hc["healthcheck"]["passed"] is True
    assert hc["healthcheck"]["checks"] == val["checks"]
    assert hc["healthcheck"]["errors"] == []
    parity = _load(PARITY)
    assert parity["seed"] == 150
    assert parity["arms_compared"] == asw.ARM_ORDER
    assert parity["cells_compared"] == asw.CELL_ORDER
    assert parity["n_numeric_fields"] == 1241
    assert parity["max_abs_diff"] == 0.0
    assert parity["all_exact"] is True
    assert parity["issues"] == []
    assert parity["healthcheck_sha256"] == asw._sha(HEALTHCHECK)
    assert parity["formal_sha256"] == asw._sha(RESULTS)
    assert parity["healthcheck_sha256"] == PINNED_HASHES[
        "experiments/sadl_action_swap_weight_sweep/healthcheck.json"]
    assert parity["formal_sha256"] == PINNED_HASHES[
        "experiments/sadl_action_swap_weight_sweep/results.json"]
    ms = _load_ms()
    ms.validate_healthcheck_document(hc)
    ms.validate_results(res)


def test_csv_tables():
    res = _load(RESULTS)
    summary = _csv_rows(os.path.join(EXP, "summary_table.csv"))
    assert len(summary) == 8
    assert [r["cell_id"] for r in summary] == asw.CELL_ORDER
    assert [r["readout_role"] for r in summary] == [
        "secondary", "primary", "secondary", "primary",
        "secondary", "primary", "secondary", "primary"]
    assert [r["action_swap_weight ↔"] for r in summary] == [
        "0", "0", "0.1", "0.1", "0.25", "0.25", "0.5", "0.5"]
    for r in summary:
        assert r["seeds_n"] == "3"
        assert r["planning_pellets_per_episode ↑_mean"] != ""
        assert r["planning_mean_distance_px ↓_mean"] != ""
        for key in ("pred_norm_mse ↓_mean",
                    "value_imag1_corr ↑_mean",
                    "reward_head_corr ↑_mean",
                    "reward_head_r2 ↑_mean",
                    "reward_head_mse ↓_mean",
                    "predictor_action_swap_mse_gap ↑_mean",
                    "action_explained_latent_variance_fraction ↑_mean",
                    "predictor_action_to_state_variance_ratio ↑_mean",
                    "z_effective_rank ↔_mean",
                    "pred_h_effective_rank ↔_mean"):
            assert r[key] != "", key

    contrasts = _csv_rows(os.path.join(EXP, "weight_contrasts.csv"))
    assert len(contrasts) == 8
    assert [(r["option_id"], r["arm"]) for r in contrasts] == [
        (oid, arm) for oid in asw.SCORER_ORDER for arm in asw.ARM_ORDER]
    by = {(r["option_id"], r["arm"]): r for r in contrasts}
    for oid in asw.SCORER_ORDER:
        for arm in asw.ARM_ORDER:
            row = by[(oid, arm)]
            assert row["is_baseline"] == str(arm == asw.BASELINE_ARM)
            assert row["primary_scorer"] == str(
                oid == asw.PRIMARY_OPTION)
            assert row["descriptive_best_weight_for_scorer"] == "0"
            if arm == asw.BASELINE_ARM:
                assert float(row["minus_baseline_pellets_per_episode ↑"]) == 0
                assert float(row["minus_baseline_pred_norm_mse ↓"]) == 0
                assert float(row["minus_baseline_value_imag1 ↑"]) == 0
                assert row["is_selected_best_arm"] == str(
                    oid == asw.PRIMARY_OPTION)
            else:
                assert row["is_selected_best_arm"] == "False"
    prim = {arm: by[("reward_plus_value_h64", arm)] for arm in asw.ARM_ORDER}
    sec = {arm: by[("value_only_h256", arm)] for arm in asw.ARM_ORDER}
    for arm, expected in (
            ("weight_0.1", -0.0972222222222221),
            ("weight_0.25", -0.20833333333333326),
            ("weight_0.5", -0.22222222222222215)):
        assert prim[arm]["pre_registered_verdict_for_primary"] == \
            "NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE"
        assert float(prim[arm]["minus_baseline_pellets_per_episode ↑"]) == \
            pytest.approx(expected, abs=1e-8)
    assert sec["weight_0.0"]["pre_registered_verdict_for_primary"] == ""
    assert float(sec["weight_0.1"][
        "minus_baseline_pellets_per_episode ↑"]) == \
        pytest.approx(-0.041666666666666685, abs=1e-8)
    assert float(sec["weight_0.25"][
        "minus_baseline_pellets_per_episode ↑"]) == \
        pytest.approx(-0.23611111111111105, abs=1e-8)
    assert float(sec["weight_0.5"][
        "minus_baseline_pellets_per_episode ↑"]) == \
        pytest.approx(-0.22222222222222215, abs=1e-8)
    assert float(prim["weight_0.1"]["minus_baseline_pred_norm_mse ↓"]) == \
        pytest.approx(0.099753833, abs=1e-6)
    assert float(prim["weight_0.5"]["minus_baseline_pred_norm_mse ↓"]) == \
        pytest.approx(0.5182047464, abs=1e-6)
    assert float(prim["weight_0.1"]["minus_baseline_swap_gap ↑"]) == \
        pytest.approx(0.0147496, abs=1e-6)
    assert float(prim["weight_0.5"]["minus_baseline_swap_gap ↑"]) == \
        pytest.approx(0.0367013, abs=1e-6)
    assert float(prim["weight_0.1"]["minus_baseline_value_imag1 ↑"]) == \
        pytest.approx(-0.06386925173, abs=1e-6)
    assert float(sec["weight_0.5"]["minus_baseline_value_imag1 ↑"]) == \
        pytest.approx(-0.08961627913, abs=1e-6)

    per_seed = _csv_rows(os.path.join(EXP, "per_seed_metrics.csv"))
    assert len(per_seed) == 24
    assert [(int(r["seed"]), r["cell_id"]) for r in per_seed] == [
        (s, c) for s in asw.SEEDS for c in asw.CELL_ORDER]
    for r in per_seed:
        runs = [x for x in asw._runs_for_cell(res, r["cell_id"])
                if int(x["seed"]) == int(r["seed"])]
        assert len(runs) == 1
        run = runs[0]
        assert float(r["planning_pellets_per_episode ↑"]) == \
            pytest.approx(run["metrics"][asw.METRIC_PLAN], abs=1e-8)
        assert float(r["planning_mean_distance_px ↓"]) == \
            pytest.approx(run["metrics"][asw.METRIC_DIST], abs=1e-8)
        assert float(r["value_imag1_corr ↑"]) == pytest.approx(
            run["diagnostics"]["value_imag1_corr"], abs=1e-8)
        assert float(r["pred_norm_mse ↓"]) == pytest.approx(
            run["diagnostics"]["pred_norm_mse"], abs=1e-8)
        assert float(r["plan_seconds ↔"]) == pytest.approx(
            run["plan_seconds"], rel=1e-8, abs=1e-9)
        assert r["action_swap_enabled ↔"] == str(
            run["arm"] != asw.BASELINE_ARM)
        assert r["world_model_param_digest ↔"]
        assert r["value_head_param_digest ↔"]

    models = _csv_rows(os.path.join(EXP, "model_diagnostics.csv"))
    assert len(models) == 12
    assert [(int(r["seed"]), r["arm"]) for r in models] == [
        (seed, arm) for arm in asw.ARM_ORDER for seed in asw.SEEDS]
    assert all(r["world_model_param_count ↔"] == "219461" for r in models)
    assert all(r["reward_head_param_count ↔"] == "2497" for r in models)
    assert all(r["strict_view_passed ↔"] == "True" for r in models)
    assert all(r["reward_head_corr ↑"] != "" for r in models)
    model_by = {(int(m["seed"]), m["arm"]): m for m in res["models"]}
    for r in models:
        m = model_by[(int(r["seed"]), r["arm"])]
        assert float(r["pred_norm_mse ↓"]) == pytest.approx(
            m["world_model_diagnostics"]["pred_norm_mse"], abs=1e-8)
        assert float(r["predictor_action_swap_mse_gap ↑"]) == \
            pytest.approx(
                m["action_swap_diagnostics"][
                    "predictor_action_swap_mse_gap"], abs=1e-8)
        assert float(r["reward_head_corr ↑"]) == pytest.approx(
            m["reward_head_precheck"]["corr"], abs=1e-8)
        assert r["world_model_param_digest ↔"] == \
            m["model_param_digest_before_planning"]
        if r["arm"] == asw.BASELINE_ARM:
            assert r["train_action_swap_last ↔"] == ""
            assert r["train_action_swap_acc_last ↔"] == ""
        else:
            assert r["train_action_swap_last ↔"] != ""
            assert r["train_action_swap_acc_last ↔"] != ""


def test_figure_logs_report_and_readme():
    png = os.path.join(EXP, "action_swap_weight_sweep.png")
    assert os.path.getsize(png) > 50000
    with open(png, "rb") as f:
        assert f.read(8) == b"\x89PNG\r\n\x1a\n"
    hc_log = open(os.path.join(EXP, "healthcheck.log"),
                  encoding="utf-8").read()
    assert "passed=True checks=31/31" in hc_log
    assert "wall_s=87.989560" in hc_log
    assert "frozen=129 prior=48" in hc_log
    run_log = open(os.path.join(EXP, "run.log"), encoding="utf-8").read()
    assert "completed=24/24" in run_log
    assert "wall_s=219.951694" in run_log
    assert "verdict=NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE" in run_log
    assert "best_weight=0.0" in run_log
    assert "best_minus_baseline=0.0" in run_log
    assert "max_nonzero_minus_baseline=-0.0972222222222221" in run_log
    assert "PRIMARY_ARMS weight_0.0=0.500000 weight_0.1=0.402778 " \
        "weight_0.25=0.291667 weight_0.5=0.277778" in run_log
    assert "SECONDARY_ARMS weight_0.0=0.513889 weight_0.1=0.472222 " \
        "weight_0.25=0.277778 weight_0.5=0.291667" in run_log
    assert "no non-zero action-swap weight beats the weight=0.0 baseline" \
        in run_log
    assert "frozen=129 prior=48" in run_log
    ms_log = open(os.path.join(EXP, "make_summary.log"),
                  encoding="utf-8").read()
    assert "stage6 summaries written" in ms_log
    assert "max_abs_diff\": 0.0" in ms_log
    assert "all_exact\": true" in ms_log
    assert "n_numeric_fields\": 1241" in ms_log
    assert "NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE" in ms_log
    report = open(REPORT, encoding="utf-8").read()
    for needle in (
            "NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE",
            "最佳权重：`0.0`",
            "0.5000 ± 0.2732", "0.4028 ± 0.2774",
            "−0.0972", "0.2917 ± 0.2165", "0.2778 ± 0.2055",
            "0.5139 ± 0.1273", "0.4722 ± 0.1463",
            "1.0445 ± 0.0300", "1.14426", "1.26107", "1.56271",
            "0.3898 ± 0.0768", "0.3259", "0.4149", "0.3527",
            "15.5834", "17.0942", "14.9580", "16.2328",
            "0.00612", "0.02087", "0.03142", "0.04282",
            "0.00983", "0.01284", "0.01563",
            "0.00486", "0.01476", "0.02462", "0.05152",
            "pred_action_swap=False", "3214e40541a92971",
            "219.951694", "87.989560", "1,241", "129 个冻结文件",
            "48 个历史哈希", "未使用 oracle", "done", "unverified"):
        assert needle in report, needle
    readme = open(README, encoding="utf-8").read()
    assert "Stage 6" in readme
    assert "150–152" in readme
    assert "NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE" in readme
    assert "best weight 0.0" in readme
    assert "−0.0972" in readme
    assert "0.5000 ± 0.2732" in readme
    assert "ef3b226a" in readme
    assert "3214e405" in readme
    assert "ad8afb49" in readme
    assert "c32dc679" in readme
    assert "129 frozen entries" in readme
    assert "pred_action_swap=False" in readme
