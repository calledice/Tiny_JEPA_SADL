"""Artifact checks for the completed seeds 133-135 data/capacity comparison.

Read-only checks on the committed formal results, health check, CSV tables,
figure and report.  These tests never train any model and never modify
frozen artifacts.
"""

import csv
import hashlib
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.path.join(ROOT, "experiments", "sadl_capacity_compare")
CONFIGS = [
    "original_residual",
    "original_sadl_residual",
    "expanded_residual",
    "expanded_sadl_residual",
]
SEEDS = [133, 134, 135]


def _load(name):
    with open(os.path.join(EXP_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _runs(res):
    return [
        run
        for cid in CONFIGS
        for run in res["config_results"][cid]["runs"]
    ]


def test_formal_results_complete_12_runs_and_hashes_match():
    res = _load("results.json")
    assert res["mode"] == "formal"
    status = res["run_status"]
    assert status["complete"] is True
    assert status["completed_runs"] == 12
    assert status["planned_runs"] == 12
    assert status["exceeded"] is False
    assert status["aborted_reason"] is None
    assert status["wall_seconds"] <= 2400.0
    assert res["protocol_sha256"] == (
        "7545b20a2ee6106993b8f133ef6375e89178be37242b4b878f64f1add3dfa8b9")
    assert res["script_sha256"] == (
        "7f5cefea7048b2eb6efc56ff01d8b1a4caddce220b2d39d800a840d2e9fe5a2e")
    assert res["environment"]["git_commit"] == (
        "c4049cbe65faa14f959f1c2e2be988b9c8ea5839")
    assert _sha256(os.path.join(EXP_DIR, "protocol.md")) == (
        "7545b20a2ee6106993b8f133ef6375e89178be37242b4b878f64f1add3dfa8b9")
    assert _sha256(os.path.join(
        ROOT, "examples", "sadl_capacity_compare.py")) == (
        "7f5cefea7048b2eb6efc56ff01d8b1a4caddce220b2d39d800a840d2e9fe5a2e")
    assert _sha256(os.path.join(EXP_DIR, "make_summary.py")) == (
        "9375789aa906c19f1f9e22318ac1197664fe332d8824a627728f1bc64067074f")
    assert _sha256(os.path.join(EXP_DIR, "results.json")) == (
        "2713e461c0debf560629b9484323756e26836d34aa073f1fdfd2148108560710")

    for key in ("integrity_before", "integrity_after"):
        snap = res[key]
        assert snap["frozen_key_files_all_unchanged"] is True
        assert len(snap["frozen_key_files"]) == 14
        prior = snap["prior_screening_historical_hashes"]
        assert prior["all_unchanged"] is True
        assert prior["count"] == 48

    assert res["seeds"] == SEEDS
    assert list(res["config_results"].keys()) == CONFIGS
    expected = {
        "original_residual": (64, 2048, "default", "residual", 219461),
        "original_sadl_residual": (64, 2048, "default", "sadl_residual", 219461),
        "expanded_residual": (256, 8192, "expanded", "residual", 451973),
        "expanded_sadl_residual": (
            256, 8192, "expanded", "sadl_residual", 451973),
    }
    for cid in CONFIGS:
        runs = res["config_results"][cid]["runs"]
        assert [int(r["seed"]) for r in runs] == SEEDS
        for r in runs:
            episodes, transitions, capacity, arm, params = expected[cid]
            assert int(r["train_episodes"]) == episodes
            assert int(r["train_transitions"]) == transitions
            assert r["capacity"] == capacity
            assert r["arm"] == arm
            assert int(r["param_count"]) == params
            assert int(r["value_head_hidden"]) == 64
            assert int(r["value_head_param_count"]) == 6337
            for m in r["metrics"].values():
                if isinstance(m, (int, float)) and not isinstance(m, bool):
                    assert math.isfinite(float(m))
            pellets = r["per_episode_pellets"]
            assert len(pellets) == 24
            assert all(isinstance(v, int) and 0 <= v <= 64 for v in pellets)
            assert abs(sum(pellets) / 24.0 - r["metrics"][
                "latent_value_cem_pellets_per_episode"]) < 1e-12
            assert len(r["mean_distance_per_episode"]) == 24
            assert all(math.isfinite(float(v))
                       for v in r["mean_distance_per_episode"])


def test_primary_numbers_and_decision_match_report():
    res = _load("results.json")
    dec = res["decision"]
    assert dec["complete"] is True
    assert dec["verdict"] == "EXPANSION_IMPROVES_PLANNING_ONE_ARM"
    assert dec["planning_expansion_verdict"] == (
        "EXPANSION_IMPROVES_PLANNING_ONE_ARM")
    assert dec["sadl_advantage_verdict"] == (
        "SADL_ADVANTAGE_NOT_MAINTAINED_BOTH_CONFIGS")
    assert dec["expansion_improves_planning_by_arm"] == {
        "residual": True, "sadl_residual": False}
    assert dec["sadl_advantage_positive_by_config"] == {
        "original": False, "expanded": False}
    exp_diffs = dec["expansion_minus_original_pellets_by_arm"]
    assert abs(exp_diffs["residual"] - 0.02777777777777779) < 1e-12
    assert abs(exp_diffs["sadl_residual"] - (-0.013888888888888895)) < 1e-12
    sadl_diffs = dec["sadl_minus_residual_pellets_by_config"]
    assert abs(sadl_diffs["original"] - (-0.06944444444444442)) < 1e-12
    assert abs(sadl_diffs["expanded"] - (-0.1111111111111111)) < 1e-12
    assert dec["predictor_beats_copy_by_config_diagnostic_only"] == {
        "original_residual": False,
        "original_sadl_residual": True,
        "expanded_residual": True,
        "expanded_sadl_residual": True,
    }
    assert dec["predictor_beats_copy_expanded_both_arms_diagnostic_only"] is True

    an = res["capacity_analysis"]
    expected_pellets = {
        "original_residual": 0.3333333333333333,
        "original_sadl_residual": 0.2638888888888889,
        "expanded_residual": 0.3611111111111111,
        "expanded_sadl_residual": 0.25,
    }
    expected_pred_norm = {
        "original_residual": 1.0133368906557114,
        "original_sadl_residual": 0.9982328706134197,
        "expanded_residual": 0.9828452694858086,
        "expanded_sadl_residual": 0.998444898778463,
    }
    for cid in CONFIGS:
        means = an["by_config"][cid]["arm_means"]
        got_p = means["latent_value_cem_pellets_per_episode"]["mean"]
        got_n = means["pred_norm_mse"]["mean"]
        assert abs(got_p - expected_pellets[cid]) < 1e-12
        assert abs(got_n - expected_pred_norm[cid]) < 1e-12
        assert an["by_config"][cid]["param_count"] == (
            219461 if cid.startswith("original_") else 451973)

    with open(os.path.join(EXP_DIR, "report.md"), "r",
              encoding="utf-8") as f:
        report = f.read()
    for token in (
        "EXPANSION_IMPROVES_PLANNING_ONE_ARM",
        "SADL_ADVANTAGE_NOT_MAINTAINED_BOTH_CONFIGS",
        "+0.027778",
        "-0.013889",
        "-0.069444",
        "-0.111111",
        "1.0133",
        "0.9828",
        "0.9984",
        "219,461",
        "451,973",
        "0.75",
        "Unverified",
        "pred_norm_mse ↓",
        "q/k",
        "Done",
    ):
        assert token in report, token


def test_healthcheck_passed_and_matches_formal_seed133_exactly():
    hc = _load("healthcheck.json")
    res = _load("results.json")
    assert hc["mode"] == "healthcheck"
    assert hc["healthcheck"]["passed"] is True
    assert all(hc["healthcheck"]["checks"].values())
    assert len(hc["healthcheck"]["checks"]) == 10
    assert hc["run_status"]["complete"] is True
    assert hc["run_status"]["completed_runs"] == 2
    assert hc["run_status"]["wall_seconds"] <= 2400.0
    assert _sha256(os.path.join(EXP_DIR, "healthcheck.json")) == (
        "8a69f0f23e1dd084260726d9861a344f04d054e26e9534c95d39d05857a88ce4")
    for cid in ("original_residual", "expanded_sadl_residual"):
        hr = hc["config_results"][cid]["runs"][0]
        assert int(hr["seed"]) == 133
        matches = [
            r for r in res["config_results"][cid]["runs"]
            if int(r["seed"]) == 133
        ]
        assert len(matches) == 1
        fr = matches[0]
        numeric = 0
        for key, val in hr["metrics"].items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                numeric += 1
                assert float(val) == float(fr["metrics"][key])
        assert numeric >= 40
        assert hr["per_episode_pellets"] == fr["per_episode_pellets"]
        assert hr["mean_distance_per_episode"] == (
            fr["mean_distance_per_episode"])


def test_summary_csvs_and_figure_exist_and_match_results():
    res = _load("results.json")
    an = res["capacity_analysis"]
    summary_path = os.path.join(EXP_DIR, "summary_table.csv")
    per_seed_path = os.path.join(EXP_DIR, "per_seed_metrics.csv")
    figure_path = os.path.join(EXP_DIR, "capacity_planning_summary.png")
    assert os.path.exists(summary_path) and os.path.getsize(summary_path) > 0
    assert os.path.exists(per_seed_path) and os.path.getsize(per_seed_path) > 0
    assert os.path.exists(figure_path) and os.path.getsize(figure_path) > 10000

    with open(summary_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    assert len(rows) == 4
    assert [r["config_id"] for r in rows] == CONFIGS
    for direction_col in (
        "latent_value_cem_pellets_per_episode ↑_mean",
        "pred_norm_mse ↓_mean",
        "action_explained_latent_variance_fraction ↑_mean",
        "value_real_corr ↑_mean",
        "z_effective_rank ↔_mean",
    ):
        assert direction_col in fieldnames
    for row in rows:
        cid = row["config_id"]
        assert row["seeds_n"] == "3"
        means = an["by_config"][cid]["arm_means"]
        assert abs(float(
            row["latent_value_cem_pellets_per_episode ↑_mean"])
            - means["latent_value_cem_pellets_per_episode"]["mean"]) < 1e-6
        assert abs(float(row["pred_norm_mse ↓_mean"])
                   - means["pred_norm_mse"]["mean"]) < 1e-6
        assert abs(float(row["value_real_corr ↑_mean"])
                   - means["value_real_corr"]["mean"]) < 1e-6
        assert int(row["param_count"]) == an["by_config"][cid]["param_count"]

    with open(per_seed_path, "r", encoding="utf-8", newline="") as f:
        per_seed = list(csv.DictReader(f))
    assert len(per_seed) == 12
    keys = {(r["config_id"], r["seed"]) for r in per_seed}
    assert len(keys) == 12
    for r in per_seed:
        assert r["value_head_hidden"] == "64"
        assert r["value_head_param_count"] == "6337"
