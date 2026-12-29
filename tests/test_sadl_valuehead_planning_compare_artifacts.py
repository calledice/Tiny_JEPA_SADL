"""Read-only artifact checks for completed Stage 2 (seeds 139-141).

Never trains a model and never modifies frozen artifacts.
"""

import csv
import hashlib
import json
import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

import sadl_valuehead_planning_compare as vp  # noqa: E402

EXP_DIR = os.path.join(ROOT, "experiments", "sadl_valuehead_planning_compare")
OPTIONS = list(vp.OPTION_ORDER)
SEEDS = [139, 140, 141]

PROTOCOL_SHA = "088d3cc598581a0bef76a207f1084652f5255df2284f53a5311ea481b50e3b71"
SCRIPT_SHA = "617e5522605962ed30dcb9b792e175e241f6d4dfdad8f067d77795e0436cb587"
UNIT_TEST_SHA = "52ddeb2cf174360c1a0701cfacc8090c86aa802c0a684a2f4b80fcdeb20622f5"
MAKE_SUMMARY_PRE_SHA = (
    "ac9a798069c5f53507fecfd17fb8881f7d0f9682e22721ba2af048671018fe75")
MAKE_SUMMARY_FINAL_SHA = (
    "2f5a114d2719e74fb7a1eee9d6dab5fc6af0cc31857bce8922458a9d9ddecafa")
RESULTS_SHA = "583e64585500e047972ffce8ed8fcec05856fba580833ced64013cc5d9dc8c96"
HEALTHCHECK_SHA = (
    "98a06890a5eb612b4af2ce2ef9bc6555f29a5af9c8cc379d9c6e65747a3e6381")
PARITY_SHA = "5097cd94e1ce9dffa99074641b25af62ea9aee0f6b60fcbc1144d0842567e20f"
SUMMARY_SHA = "0abab2804be41d46ae9b2996d9630f8fce2d71ceb3f95ee84ba01da1a405b759"
PER_SEED_SHA = (
    "130644b443196c136c1ba69b9c645efd8e80cc28210b95232e8ea0a6a9cfec8b")
VALUE_HEAD_SHA = (
    "e8332271eeb38a189f43b7ecc9ad8c827337f0bc9a06f08bb379cd95c8cd85b0")
REWARD_HEAD_SHA = (
    "f4f9048d81c1489581239bf9cbf39901a47fca6fb84a551aa0274d7f85833d31")
MODEL_DIAG_SHA = (
    "e5f142dbae070773cd739fea32fe156284ed0837b86410d12b98db36273ad51f")
PNG_SHA = "9fd50daf393f08107ae686af1b49d5d8bbbe3a2f1bab1f51b96043e58b209e1c"


def _load(name):
    with open(os.path.join(EXP_DIR, name), "r", encoding="utf-8") as f:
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


def test_formal_results_21_runs_hashes_reuse_and_integrity():
    res = _load("results.json")
    assert res["mode"] == "formal"
    st = res["run_status"]
    assert st["complete"] is True
    assert st["completed_runs"] == 21
    assert st["planned_runs"] == 21
    assert st["aborted_reason"] is None
    assert st["exceeded"] is False
    assert st["wall_seconds"] <= 1800.0
    assert res["protocol_sha256"] == PROTOCOL_SHA
    assert res["script_sha256"] == SCRIPT_SHA
    assert res["environment"]["git_commit"] == (
        "4cd1afcea761ce44dc2d2720dc5fcfa0ecb1e2fc")
    assert _sha(os.path.join(EXP_DIR, "protocol.md")) == PROTOCOL_SHA
    assert _sha(os.path.join(EXP_DIR, "results.json")) == RESULTS_SHA
    assert _sha(os.path.join(EXP_DIR, "healthcheck.json")) == HEALTHCHECK_SHA
    assert _sha(os.path.join(EXP_DIR, "healthcheck_parity.json")) == PARITY_SHA
    assert _sha(os.path.join(EXP_DIR, "make_summary.py")) == (
        MAKE_SUMMARY_FINAL_SHA)
    assert _sha(os.path.join(EXP_DIR, "make_summary.py")) != (
        MAKE_SUMMARY_PRE_SHA)
    assert MAKE_SUMMARY_PRE_SHA in open(
        os.path.join(EXP_DIR, "protocol.md"), encoding="utf-8").read()
    assert _sha(os.path.join(
        ROOT, "examples", "sadl_valuehead_planning_compare.py")) == SCRIPT_SHA
    assert _sha(os.path.join(
        ROOT, "tests", "test_sadl_valuehead_planning_compare.py")) == (
            UNIT_TEST_SHA)
    assert res["stage1_selection"]["source_sha256"] == (
        "a19745fb6596483792468600d4e574943067749a0cfc9e3e751c599dd723acc0")
    assert res["stage1_selection"]["source_stage1_selected_config_id"] == (
        "original")
    assert res["world_model_fixed_spec"]["selected_config_id"] == "original"
    assert res["world_model_fixed_spec"]["param_count"] == 219461
    assert res["seeds"] == SEEDS
    assert res["option_order"] == OPTIONS
    assert list(res["option_results"].keys()) == OPTIONS
    assert _finite_tree(res)

    for key in ("integrity_before", "integrity_after"):
        snap = res[key]
        assert vp._integrity_ok(snap) is True
        assert snap["frozen_key_files_all_unchanged"] is True
        assert len(snap["frozen_key_files"]) >= 49
        prior = snap["prior_screening_historical_hashes"]
        assert prior["all_unchanged"] is True
        assert prior["count"] == 48
    snap = vp._integrity_snapshot()
    assert vp._integrity_ok(snap) is True
    assert len(vp.FROZEN_HASHES) >= 49
    assert len(snap["frozen_key_files"]) >= 49
    assert snap["prior_screening_historical_hashes"]["count"] == 48
    assert _sha(os.path.join(ROOT, vp.STAGE1_RESULTS_REL)) == (
        vp.STAGE1_RESULTS_SHA256)

    models = res["models"]
    assert [m["seed"] for m in models] == SEEDS
    for m in models:
        assert vp._model_record_ok(m, vp.FIXED_CONFIG, m["seed"])
        assert m["param_count"] == 219461
        assert m["world_model"]["param_count"] == 219461
        assert m["reward_head_param_count"] == 2497
        assert m["strict_view_permission_check"]["passed"] is True
        assert len(m["strict_view_permission_check"]["checks"]) == 18
        assert m["reward_head_precheck"]["finite"] is True
        assert m["model_params_unchanged_after_planning"] is True
        audit = m["reuse_audit"]
        assert audit["world_models_trained"] == 1
        assert audit["value_heads_trained"] == 3
        assert audit["planning_runs"] == 7
        assert audit["value_heads_trained_by_hidden"] == {
            "64": 1, "128": 1, "256": 1}
        assert audit["value_only_and_reward_plus_value_share_head"] == {
            "64": True, "128": True, "256": True}
        assert audit["planning_options_evaluated"] == OPTIONS
        for h in (64, 128, 256):
            vh = m["value_heads"][str(h)]
            assert vh["hidden"] == h
            assert vh["param_count"] == vp.EXPECTED_VALUE_HEAD_PARAMS[h]
            assert vh["train_count"] == 1
            assert vh["used_by_options"] == [
                f"value_only_h{h}", f"reward_plus_value_h{h}"]
            assert vh["param_digest_before_planning"] == (
                vh["param_digest_after_planning"])
            assert vh["params_unchanged_after_planning"] is True

    for oid in OPTIONS:
        runs = res["option_results"][oid]["runs"]
        assert [r["seed"] for r in runs] == SEEDS
        for run in runs:
            assert vp._run_record_ok(
                run, oid, vp.FIXED_CONFIG, run["seed"])
            model = next(m for m in models if m["seed"] == run["seed"])
            assert run["world_model_param_digest"] == (
                model["model_param_digest_before_planning"])
            spec = vp.OPTION_SPECS[oid]
            if spec["use_value_head"]:
                h = spec["value_head_hidden"]
                vh = model["value_heads"][str(h)]
                assert run["value_head_param_digest"] == (
                    vh["param_digest_before_planning"])
                assert run["value_head_reused_from"] == f"value_heads.{h}"
                assert run["value_head_train_count"] == 1
            else:
                assert run["value_head_reused_from"] is None
                assert run["value_head_train_count"] is None
                assert run["value_head_param_digest"] is None
                assert run["diagnostics"]["value_real_corr"] is None
                assert run["diagnostics"]["value_imag1_corr"] is None


def test_decision_numbers_and_report_tokens():
    res = _load("results.json")
    dec = res["decision"]
    assert dec["complete"] is True
    assert dec["verdict"] == (
        "BOTH_VALUE_HEAD_CAPACITY_AND_SCORING_IMPROVE_PLANNING")
    assert dec["bottleneck_verdict"] == dec["verdict"]
    assert dec["value_head_capacity_verdict"] == (
        "VALUE_HEAD_CAPACITY_IMPROVES_ONE_SCORER")
    assert dec["scoring_verdict"] == (
        "NON_VALUE_SCORING_BEATS_BEST_VALUE_ONLY")
    assert abs(dec["value_head_capacity_effect_value_only"] - 0.2083333333333) < 1e-9
    assert abs(dec["value_head_capacity_effect_reward_plus_value"]
               - (-0.0138888888889)) < 1e-9
    assert abs(dec["reward_only_minus_best_value_only"]
               - (-0.0416666666667)) < 1e-9
    assert abs(dec["best_reward_plus_value_minus_best_value_only"]
               - 0.0138888888889) < 1e-9
    assert dec["best_value_only_option"]["selected_option_id"] == (
        "value_only_h256")
    assert dec["best_reward_plus_value_option"]["selected_option_id"] == (
        "reward_plus_value_h64")
    assert dec["best_overall_option"]["selected_option_id"] == (
        "reward_plus_value_h64")
    assert dec["best_scoring_option_id"] == "reward_plus_value_h64"
    assert dec["non_value_scoring_beats_best_value_only"] is True
    assert vp.decide(res, res["analysis"]) == dec
    means = dec["mean_pellets_by_option"]
    expected = {
        "value_only_h64": 0.125,
        "value_only_h128": 0.2638888888888889,
        "value_only_h256": 0.3333333333333333,
        "reward_only": 0.2916666666666667,
        "reward_plus_value_h64": 0.34722222222222215,
        "reward_plus_value_h128": 0.3333333333333333,
        "reward_plus_value_h256": 0.2638888888888889,
    }
    for oid in OPTIONS:
        assert abs(means[oid] - expected[oid]) < 1e-12

    by = res["analysis"]["by_option"]
    assert abs(by["value_only_h64"]["metrics"][
        "planning_pellets_per_episode"]["mean"] - 0.125) < 1e-12
    assert abs(by["reward_plus_value_h64"]["metrics"][
        "planning_pellets_per_episode"]["mean"] - 0.34722222222) < 1e-9
    assert by["reward_only"]["diagnostics"]["value_real_corr"] is None
    assert by["reward_plus_value_h128"]["metrics"][
        "planning_pellets_per_episode"]["mean"] == pytest.approx(
            0.3333333333333333)
    assert abs(res["analysis"]["model_level"]["world_model_metrics"][
        "pred_norm_mse"]["mean"] - 1.006499454) < 1e-6
    assert abs(res["analysis"]["model_level"]["reward_head_metrics"][
        "reward_head_r2"]["mean"] - (-0.5137991191)) < 1e-6

    report = open(os.path.join(EXP_DIR, "report.md"), encoding="utf-8").read()
    for token in (
            "BOTH_VALUE_HEAD_CAPACITY_AND_SCORING_IMPROVE_PLANNING",
            "VALUE_HEAD_CAPACITY_IMPROVES_ONE_SCORER",
            "NON_VALUE_SCORING_BEATS_BEST_VALUE_ONLY",
            "NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE",
            "original", "unique_highest_mean_pellets_per_episode",
            "0.1250", "0.2639", "0.3333", "0.2917", "0.3472",
            "0.0833", "0.1049", "0.1909", "0.2774",
            "+0.2083", "-0.0139", "+0.0139", "-0.0417",
            "1 pellet", "72", "0.0", "585", "13/13", "7/7",
            "98.74", "33.06", "1800", "21/21",
            "219,461", "6,337", "20,865", "74,497", "2,497",
            "49", "48", "0.75", "p-value", "β=1.0", "pre-action",
            "predictor-oracle", "Done", "Unverified",
            PROTOCOL_SHA, SCRIPT_SHA, RESULTS_SHA, HEALTHCHECK_SHA,
            PARITY_SHA, MAKE_SUMMARY_PRE_SHA, MAKE_SUMMARY_FINAL_SHA):
        assert token in report, token
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    for token in (
            "Seeds 136–138 Stage 1", "Seeds 139–141 Stage 2",
            "BOTH_VALUE_HEAD_CAPACITY_AND_SCORING_IMPROVE_PLANNING",
            "VALUE_HEAD_CAPACITY_IMPROVES_ONE_SCORER",
            "NON_VALUE_SCORING_BEATS_BEST_VALUE_ONLY",
            "NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE",
            "0.3472", "+0.2083", "predictor-oracle",
            "make_summary", "figure-layout fix"):
        assert token in readme, token


def test_healthcheck_passed_and_seed139_parity_exact():
    hc = _load("healthcheck.json")
    res = _load("results.json")
    parity = _load("healthcheck_parity.json")
    assert hc["mode"] == "healthcheck"
    assert hc["healthcheck"]["passed"] is True
    assert hc["healthcheck"]["technical_only"] is True
    assert len(hc["healthcheck"]["checks"]) == 13
    assert all(hc["healthcheck"]["checks"].values())
    assert len(hc["healthcheck"]["expected_runs"]) == 7
    assert all(r["seed"] == 139 for r in hc["healthcheck"]["expected_runs"])
    assert hc["run_status"]["complete"] is True
    assert hc["run_status"]["completed_runs"] == 7
    assert hc["run_status"]["planned_runs"] == 7
    assert hc["run_status"]["wall_seconds"] <= 1800.0
    assert _sha(os.path.join(EXP_DIR, "healthcheck.json")) == HEALTHCHECK_SHA
    assert parity["all_exact"] is True
    assert parity["overall_max_abs_diff"] == 0.0
    assert parity["total_numeric_fields"] == 585
    assert parity["healthcheck_passed"] is True
    assert parity["healthcheck_json_sha256"] == HEALTHCHECK_SHA
    assert parity["model_coordinate"]["present"] is True
    assert parity["model_coordinate"]["all_exact"] is True
    assert parity["model_coordinate"]["max_abs_diff"] == 0.0
    assert parity["model_coordinate"]["n_numeric_fields"] == 104
    assert [c["option_id"] for c in parity["option_coordinates"]] == OPTIONS
    for coord in parity["option_coordinates"]:
        assert coord["present"] is True
        assert coord["all_exact"] is True
        assert coord["max_abs_diff"] == 0.0
        assert coord["n_numeric_fields"] >= 64

    hm = [m for m in hc["models"] if m["seed"] == 139][0]
    fm = [m for m in res["models"] if m["seed"] == 139][0]
    assert hm["param_count"] == fm["param_count"] == 219461
    assert hm["reward_head_precheck"] == fm["reward_head_precheck"]
    assert hm["world_model_diagnostics"] == fm["world_model_diagnostics"]
    assert hm["representation_diagnostics"] == (
        fm["representation_diagnostics"])
    assert hm["model_param_digest_before_planning"] == (
        fm["model_param_digest_before_planning"])
    for h in ("64", "128", "256"):
        a, b = hm["value_heads"][h], fm["value_heads"][h]
        for key in ("param_count", "train_count", "train_info",
                    "diagnostics", "used_by_options",
                    "param_digest_before_planning",
                    "param_digest_after_planning",
                    "params_unchanged_after_planning"):
            assert a[key] == b[key]
    for oid in OPTIONS:
        hr = [r for r in hc["option_results"][oid]["runs"]
              if r["seed"] == 139][0]
        fr = [r for r in res["option_results"][oid]["runs"]
              if r["seed"] == 139][0]
        for key in ("metrics", "diagnostics", "per_episode_pellets",
                    "mean_distance_per_episode", "action_histogram",
                    "world_model_param_digest", "value_head_param_digest",
                    "value_head_reused_from", "value_head_train_count"):
            assert hr[key] == fr[key], (oid, key)


def test_summary_csvs_figure_and_diagnostics_match_results():
    res = _load("results.json")
    an = res["analysis"]
    by = an["by_option"]
    for name, sha in (
            ("summary_table.csv", SUMMARY_SHA),
            ("per_seed_metrics.csv", PER_SEED_SHA),
            ("value_head_diagnostics.csv", VALUE_HEAD_SHA),
            ("reward_head_diagnostics.csv", REWARD_HEAD_SHA),
            ("model_diagnostics.csv", MODEL_DIAG_SHA),
            ("valuehead_planning_summary.png", PNG_SHA)):
        path = os.path.join(EXP_DIR, name)
        assert os.path.exists(path) and os.path.getsize(path) > 0
        assert _sha(path) == sha
    for name in ("run.log", "healthcheck.log", "make_summary.log",
                 "test_run.log"):
        path = os.path.join(EXP_DIR, name)
        assert os.path.exists(path) and os.path.getsize(path) > 0

    with open(os.path.join(EXP_DIR, "summary_table.csv"), "r",
              encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = list(reader)
    assert len(rows) == 7
    assert [r["option_id"] for r in rows] == OPTIONS
    for col in (
            "planning_pellets_per_episode ↑_mean",
            "planning_pellets_per_episode ↑_std",
            "planning_mean_distance_px ↓_mean",
            "value_real_corr ↑_mean", "value_imag1_corr ↑_mean",
            "reward_head_corr ↑ (model-level)_mean",
            "reward_head_auc ↑ (model-level)_mean",
            "reward_head_r2 ↑ (model-level)_mean",
            "pred_norm_mse ↓ (model-level)_mean",
            "plan_seconds_mean", "value_head_train_seconds_mean",
            "world_model_train_seconds_mean"):
        assert col in fields, col
    for row in rows:
        oid = row["option_id"]
        spec = vp.OPTION_SPECS[oid]
        assert row["seeds_n"] == "3"
        assert row["scorer"] == spec["scorer"]
        assert row["value_head_hidden"] == (
            "" if spec["value_head_hidden"] is None
            else str(spec["value_head_hidden"]))
        assert row["value_head_param_count"] == (
            "" if spec["value_head_param_count"] is None
            else str(spec["value_head_param_count"]))
        assert row["use_value_head"] == str(
            bool(spec["use_value_head"])).lower()
        assert row["use_reward_head"] == str(
            bool(spec["use_reward_head"])).lower()
        means = by[oid]["metrics"]
        assert abs(float(
            row["planning_pellets_per_episode ↑_mean"])
            - means["planning_pellets_per_episode"]["mean"]) < 1e-6
        assert abs(float(
            row["planning_mean_distance_px ↓_mean"])
            - means["planning_mean_distance_px"]["mean"]) < 1e-6
        if spec["use_value_head"]:
            assert abs(float(row["value_real_corr ↑_mean"])
                       - by[oid]["diagnostics"]["value_real_corr"][
                           "mean"]) < 1e-6
            assert abs(float(row["value_imag1_corr ↑_mean"])
                       - by[oid]["diagnostics"]["value_imag1_corr"][
                           "mean"]) < 1e-6
        else:
            assert row["value_real_corr ↑_mean"] == ""
            assert row["value_imag1_corr ↑_mean"] == ""
            assert row["value_head_train_seconds_mean"] == ""
        assert abs(float(row["pred_norm_mse ↓ (model-level)_mean"])
                   - an["model_level"]["world_model_metrics"][
                       "pred_norm_mse"]["mean"]) < 1e-6

    with open(os.path.join(EXP_DIR, "per_seed_metrics.csv"), "r",
              encoding="utf-8", newline="") as f:
        per_fields = next(csv.reader(f))
        f.seek(0)
        per_rows = list(csv.DictReader(f))
    assert len(per_rows) == 21
    assert len({(r["option_id"], r["seed"]) for r in per_rows}) == 21
    assert "planning_pellets_per_episode ↑" in per_fields
    assert "planning_mean_distance_px ↓" in per_fields
    assert "reward_head_r2 ↑" in per_fields
    assert "pred_norm_mse ↓" in per_fields
    for row in per_rows:
        oid, seed = row["option_id"], int(row["seed"])
        run = next(r for r in res["option_results"][oid]["runs"]
                   if r["seed"] == seed)
        assert row["world_model_selected_config_id"] == "original"
        assert int(row["world_model_param_count"]) == 219461
        assert abs(float(row["planning_pellets_per_episode ↑"])
                   - run["metrics"]["planning_pellets_per_episode"]) < 1e-8
        assert abs(float(row["reward_head_r2 ↑"])
                   - run["diagnostics"]["reward_head_r2"]) < 1e-8
        if vp.OPTION_SPECS[oid]["use_value_head"]:
            assert abs(float(row["value_real_corr ↑"])
                       - run["diagnostics"]["value_real_corr"]) < 1e-8
        else:
            assert row["value_real_corr ↑"] == ""
            assert row["value_imag1_corr ↑"] == ""
            assert row["value_head_param_count"] == ""

    with open(os.path.join(EXP_DIR, "value_head_diagnostics.csv"), "r",
              encoding="utf-8", newline="") as f:
        vh_rows = list(csv.DictReader(f))
    assert len(vh_rows) == 9
    assert len({(r["seed"], r["hidden"]) for r in vh_rows}) == 9
    for row in vh_rows:
        assert int(row["train_count ↔"]) == 1
        assert int(row["n_real_latents ↔"]) == 2112
        assert int(row["n_imagined_latents ↔"]) == 3742
        h = int(row["hidden"])
        assert int(row["value_head_param_count ↔"]) == (
            vp.EXPECTED_VALUE_HEAD_PARAMS[h])
        assert row["used_by_options"] == (
            f"value_only_h{h};reward_plus_value_h{h}")

    with open(os.path.join(EXP_DIR, "reward_head_diagnostics.csv"), "r",
              encoding="utf-8", newline="") as f:
        rw_rows = list(csv.DictReader(f))
    assert len(rw_rows) == 3
    assert [int(r["seed"]) for r in rw_rows] == SEEDS
    for row in rw_rows:
        assert row["finite"] == "true"
        assert int(row["n ↔"]) == 1024
        assert int(row["n_eat ↔"]) + int(row["n_non_eat ↔"]) == 1024
        assert math.isfinite(float(row["reward_head_r2 ↑"]))
        assert float(row["reward_head_r2 ↑"]) < 0.0

    with open(os.path.join(EXP_DIR, "model_diagnostics.csv"), "r",
              encoding="utf-8", newline="") as f:
        m_rows = list(csv.DictReader(f))
    assert len(m_rows) == 3
    assert [int(r["seed"]) for r in m_rows] == SEEDS
    for row in m_rows:
        assert row["world_model_selected_config_id"] == "original"
        assert row["capacity"] == "default"
        assert row["arm"] == "residual"
        assert int(row["param_count ↔"]) == 219461
        assert float(row["pred_norm_mse ↓"]) > 0.0
