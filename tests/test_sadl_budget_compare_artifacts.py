"""Artifact checks for the completed seeds 130-132 budget comparison.

Read-only checks on the committed formal results, health check, CSV tables,
figure and report.  These tests never train any model and never modify
frozen artifacts.
"""

import csv
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.path.join(ROOT, "experiments", "sadl_budget_compare")


def _load(name):
    with open(os.path.join(EXP_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def test_formal_results_complete_18_runs_and_hashes_match():
    res = _load("results.json")
    assert res["mode"] == "formal"
    status = res["run_status"]
    assert status["complete"] is True
    assert status["completed_runs"] == 18
    assert status["planned_runs"] == 18
    assert status["exceeded"] is False
    assert status["aborted_reason"] is None
    assert status["wall_seconds"] <= 2400.0
    assert res["protocol_sha256"] == (
        "4e23446430770cf5d1983301e51a2dd54ca6ba19b2d596be30fa555f330a96dc")
    assert res["script_sha256"] == (
        "b85bc0612654d063a472cf2c5ec99ef39f163c8b140c45c426950cbce89cdf2b")
    assert res["environment"]["git_commit"].startswith("b04a252")
    for key in ("integrity_before", "integrity_after"):
        snap = res[key]
        assert snap["frozen_key_files_all_unchanged"] is True
        prior = snap["prior_screening_historical_hashes"]
        assert prior["all_unchanged"] is True
        assert prior["count"] == 48
    seeds = res["seeds"]
    for steps in res["training_budgets_steps"]:
        for arm in ("residual", "sadl_residual"):
            runs = res["budget_results"][str(steps)]["arms"][arm]["runs"]
            assert [int(r["seed"]) for r in runs] == seeds
            for r in runs:
                assert int(r["steps"]) == int(steps)
                for m in r["metrics"].values():
                    if isinstance(m, (int, float)) and not isinstance(m, bool):
                        assert math.isfinite(float(m))
                assert len(r["per_episode_pellets"]) == 24
                assert all(0 <= int(x) <= 64 for x in r["per_episode_pellets"])


def test_primary_numbers_and_decision_match_report():
    res = _load("results.json")
    dec = res["decision"]
    assert dec["verdict"] == "SADL_ADVANTAGE_MAINTAINED_ALL_BUDGETS"
    assert dec["sadl_mean_advantage_maintained_all_budgets"] is True
    assert dec["sadl_mean_advantage_positive_by_budget"] == {
        "600": True, "1200": True, "2400": True}
    diffs = dec["sadl_minus_residual_mean_by_budget"]
    assert abs(diffs["600"] - 0.20833333333333331) < 1e-12
    assert abs(diffs["1200"] - 0.027777777777777735) < 1e-12
    assert abs(diffs["2400"] - 0.1527777777777778) < 1e-12
    assert dec["longer_training_improves_planning_600_to_2400_by_arm"] == {
        "residual": False, "sadl_residual": False}
    assert dec["longer_training_monotonic_by_arm"] == {
        "residual": False, "sadl_residual": False}
    assert dec["predictor_beats_copy_at_2400_diagnostic_only"] == {
        "residual": False, "sadl_residual": False}
    assert dec["predictor_beats_copy_by_budget_diagnostic_only"] == {
        "residual": {"600": False, "1200": False, "2400": False},
        "sadl_residual": {"600": False, "1200": False, "2400": False},
    }

    an = res["training_budget_analysis"]
    expected_pellets = {
        "600": {"residual": 0.3611111111111111,
                "sadl_residual": 0.5694444444444444},
        "1200": {"residual": 0.2916666666666667,
                 "sadl_residual": 0.3194444444444444},
        "2400": {"residual": 0.3055555555555555,
                 "sadl_residual": 0.4583333333333333},
    }
    expected_norm = {
        "600": {"residual": 1.0166622668863647,
                "sadl_residual": 1.0211967355807225},
        "1200": {"residual": 1.0229744683978652,
                 "sadl_residual": 1.013446171470911},
        "2400": {"residual": 1.2640819724717565,
                 "sadl_residual": 1.36377749872422},
    }
    for steps, arms in expected_pellets.items():
        for arm, val in arms.items():
            got = an["by_budget"][steps]["arm_means"][arm][
                "latent_value_cem_pellets_per_episode"]["mean"]
            assert abs(got - val) < 1e-12
            got_n = an["by_budget"][steps]["arm_means"][arm][
                "pred_norm_mse"]["mean"]
            assert abs(got_n - expected_norm[steps][arm]) < 1e-12

    with open(os.path.join(EXP_DIR, "report.md"), "r",
              encoding="utf-8") as f:
        report = f.read()
    for token in ("SADL_ADVANTAGE_MAINTAINED_ALL_BUDGETS", "+0.208333",
                  "+0.027778", "+0.152778", "1.2641", "1.3638", "0.75",
                  "Unverified", "pred_norm_mse ↓"):
        assert token in report


def test_healthcheck_passed_and_matches_formal_seed130_exactly():
    hc = _load("healthcheck.json")
    res = _load("results.json")
    assert hc["mode"] == "healthcheck"
    assert hc["healthcheck"]["passed"] is True
    assert all(hc["healthcheck"]["checks"].values())
    assert hc["run_status"]["complete"] is True
    assert hc["run_status"]["completed_runs"] == 2
    assert hc["run_status"]["wall_seconds"] <= 2400.0
    for steps in (1200, 2400):
        hr = hc["budget_results"][str(steps)]["arms"]["sadl_residual"][
            "runs"][0]
        matches = [
            r for r in res["budget_results"][str(steps)]["arms"][
                "sadl_residual"]["runs"] if int(r["seed"]) == 130]
        assert len(matches) == 1
        fr = matches[0]
        for key, val in hr["metrics"].items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                assert float(val) == float(fr["metrics"][key])
        assert hr["per_episode_pellets"] == fr["per_episode_pellets"]


def test_summary_csvs_and_figure_exist_and_match_results():
    res = _load("results.json")
    summary_path = os.path.join(EXP_DIR, "summary_table.csv")
    per_seed_path = os.path.join(EXP_DIR, "per_seed_metrics.csv")
    figure_path = os.path.join(EXP_DIR, "budget_planning_summary.png")
    assert os.path.exists(summary_path) and os.path.getsize(summary_path) > 0
    assert os.path.exists(per_seed_path) and os.path.getsize(per_seed_path) > 0
    assert os.path.exists(figure_path) and os.path.getsize(figure_path) > 10000

    with open(summary_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    for row in rows:
        steps = row["training_steps"]
        arm = row["arm"]
        assert row["n_seeds"] == "3"
        stats = res["training_budget_analysis"]["by_budget"][steps][
            "arm_means"][arm]
        assert abs(float(row["pellets_per_episode_mean_up"])
                   - stats["latent_value_cem_pellets_per_episode"]["mean"]) \
            < 1e-6
        assert abs(float(row["pred_norm_mse_mean_down"])
                   - stats["pred_norm_mse"]["mean"]) < 1e-6
        assert abs(float(row["value_real_corr_mean_up"])
                   - res["budget_results"][steps]["arms"][arm]["summary"][
                       "value_real_corr"]["mean"]) < 1e-6

    with open(per_seed_path, "r", encoding="utf-8", newline="") as f:
        per_seed = list(csv.DictReader(f))
    assert len(per_seed) == 18
    keys = {(r["training_steps"], r["arm"], r["seed"]) for r in per_seed}
    assert len(keys) == 18
