"""Artifact checks for the completed Stage 1 seeds 136-138 decoupling.

Read-only checks on the committed formal results, health check, parity,
CSV tables, figure and report.  These tests never train any model and never
modify frozen artifacts.
"""

import csv
import hashlib
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

import sadl_decouple_compare as sd  # noqa: E402

EXP_DIR = os.path.join(ROOT, "experiments", "sadl_decouple_compare")
CONFIGS = ["original", "data_only", "capacity_only", "both"]
SEEDS = [136, 137, 138]


def _load(name):
    with open(os.path.join(EXP_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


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
        "ef155dcce7626e899a4825e33b29e490baa0ad58823b0e61458ec8f7fd3191d0")
    assert res["script_sha256"] == (
        "4cb6b545e91478c846c1538bd01b6fdc73ecab37b02c1461a54795fc1a27e353")
    assert res["environment"]["git_commit"] == (
        "d8980679b3b5abee77c83568425d1654c1dbbdab")
    assert _sha256(os.path.join(EXP_DIR, "protocol.md")) == (
        "ef155dcce7626e899a4825e33b29e490baa0ad58823b0e61458ec8f7fd3191d0")
    assert _sha256(os.path.join(
        ROOT, "examples", "sadl_decouple_compare.py")) == (
        "4cb6b545e91478c846c1538bd01b6fdc73ecab37b02c1461a54795fc1a27e353")
    assert _sha256(os.path.join(EXP_DIR, "make_summary.py")) == (
        "70238dc7140fae494baea040fa99c7ed63da0c3fe777f6aee8e1a077cfdc1de3")
    assert _sha256(os.path.join(EXP_DIR, "results.json")) == (
        "a19745fb6596483792468600d4e574943067749a0cfc9e3e751c599dd723acc0")

    for key in ("integrity_before", "integrity_after"):
        snap = res[key]
        assert snap["frozen_key_files_all_unchanged"] is True
        assert len(snap["frozen_key_files"]) >= 31
        prior = snap["prior_screening_historical_hashes"]
        assert prior["all_unchanged"] is True
        assert prior["count"] == 48

    assert res["seeds"] == SEEDS
    assert list(res["config_results"].keys()) == CONFIGS
    expected = {
        "original": (64, 2048, "default", "residual", 219461),
        "data_only": (256, 8192, "default", "residual", 219461),
        "capacity_only": (64, 2048, "expanded", "residual", 451973),
        "both": (256, 8192, "expanded", "residual", 451973),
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
            assert r["train_kwargs"]["pred_residual"] is True
            assert r["train_kwargs"]["capacity"] == capacity
            assert "pred_sadl_weight" not in r["train_kwargs"]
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


def test_primary_numbers_decision_and_selection_match_report():
    res = _load("results.json")
    dec = res["decision"]
    assert dec["complete"] is True
    assert dec["verdict"] == "NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE"
    assert dec["factor_verdict"] == "NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE"
    assert dec["data_main_effect_positive"] is False
    assert dec["capacity_main_effect_positive"] is False
    assert dec["data_only_vs_capacity_only"] == pytest_approx(
        -0.05555555555555547)
    assert dec["single_factor_verdict"] == (
        "CAPACITY_ONLY_BETTER_THAN_DATA_ONLY")
    assert abs(dec["data_effect_default_capacity"] - (-0.2916666666666666)) < 1e-12
    assert abs(dec["data_effect_expanded_capacity"]) <= 1e-12
    assert abs(dec["data_main_effect"] - (-0.14583333333333323)) < 1e-12
    assert abs(dec["capacity_effect_64_episodes"] - (-0.2361111111111111)) < 1e-12
    assert abs(dec["capacity_effect_256_episodes"] - 0.05555555555555558) < 1e-12
    assert abs(dec["capacity_main_effect"] - (-0.09027777777777776)) < 1e-12

    best = res["best_world_model"]
    assert best == dec["best_world_model_selection"]
    assert best["status"] == "SELECTED"
    assert best["selected_config_id"] == "original"
    assert best["selection"]["selection_reason"] == (
        "unique_highest_mean_pellets_per_episode")
    assert best["selected_config"] == {
        "config_id": "original",
        "train_episodes": 64,
        "train_transitions": 2048,
        "capacity": "default",
        "param_count": 219461,
        "arm": "residual",
        "train_kwargs": {"pred_residual": True, "capacity": "default"},
    }
    assert best["selected_metrics"]["mean_pellets_per_episode"] == pytest_approx(
        0.5833333333333333)
    # Recompute selection from raw run means via the pre-registered rule.
    recomputed = sd.select_best_world_model(res, res["decouple_analysis"])
    assert recomputed == best

    an = res["decouple_analysis"]
    expected_pellets = {
        "original": 0.5833333333333333,
        "data_only": 0.2916666666666667,
        "capacity_only": 0.34722222222222215,
        "both": 0.34722222222222227,
    }
    expected_pred_norm = {
        "original": 1.0466280634181682,
        "data_only": 1.025031578315905,
        "capacity_only": 1.0617102987600993,
        "both": 1.010059118735635,
    }
    for cid in CONFIGS:
        means = an["by_config"][cid]["arm_means"]
        got_p = means["latent_value_cem_pellets_per_episode"]["mean"]
        got_n = means["pred_norm_mse"]["mean"]
        assert abs(got_p - expected_pellets[cid]) < 1e-12
        assert abs(got_n - expected_pred_norm[cid]) < 1e-12
        assert an["by_config"][cid]["param_count"] == (
            219461 if cid in ("original", "data_only") else 451973)
        assert an["by_config"][cid]["aligned"] is True
    assert all(
        d["beats_copy_by_mean_pred_norm_lt_1"] is False
        for d in an["copy_baseline_diagnostics"].values())

    with open(os.path.join(EXP_DIR, "report.md"), "r",
              encoding="utf-8") as f:
        report = f.read()
    for token in (
        "NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE",
        "CAPACITY_ONLY_BETTER_THAN_DATA_ONLY",
        "original",
        "unique_highest_mean_pellets_per_episode",
        "-0.145833",
        "-0.090278",
        "-0.291667",
        "-0.236111",
        "+0.055556",
        "0.5833",
        "0.2917",
        "0.3472",
        "1.0466",
        "1.0101",
        "219,461",
        "451,973",
        "0.75",
        "pred_norm_mse ↓",
        "Done",
        "Unverified",
    ):
        assert token in report, token


def test_healthcheck_passed_and_matches_formal_seed136_exactly():
    hc = _load("healthcheck.json")
    res = _load("results.json")
    parity = _load("healthcheck_parity.json")
    assert hc["mode"] == "healthcheck"
    assert hc["healthcheck"]["passed"] is True
    assert all(hc["healthcheck"]["checks"].values())
    assert len(hc["healthcheck"]["checks"]) == 10
    assert hc["run_status"]["complete"] is True
    assert hc["run_status"]["completed_runs"] == 2
    assert hc["run_status"]["wall_seconds"] <= 2400.0
    assert _sha256(os.path.join(EXP_DIR, "healthcheck.json")) == (
        "9a8d36f8a803bfc55b3d8c9989bb826b2de5e1a5926cdaeef6d192757819ede2")
    assert _sha256(os.path.join(EXP_DIR, "healthcheck_parity.json")) == (
        "e17daa5eb8e0409d7c774ba05c7925865e3ff110ec3872ab7b28462849d344ce")
    assert parity["all_exact"] is True
    assert parity["overall_max_abs_diff"] == 0.0
    assert parity["healthcheck_passed"] is True
    for cid in ("original", "both"):
        hr = hc["config_results"][cid]["runs"][0]
        assert int(hr["seed"]) == 136
        matches = [
            r for r in res["config_results"][cid]["runs"]
            if int(r["seed"]) == 136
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
    coords = {c["config_id"]: c for c in parity["coordinates"]}
    assert set(coords) == {"original", "both"}
    for c in coords.values():
        assert c["present"] is True
        assert c["max_abs_diff"] == 0.0
        assert c["all_exact"] is True
        assert c["n_numeric_fields"] >= 100


def test_summary_csvs_and_figure_exist_and_match_results():
    res = _load("results.json")
    an = res["decouple_analysis"]
    summary_path = os.path.join(EXP_DIR, "summary_table.csv")
    per_seed_path = os.path.join(EXP_DIR, "per_seed_metrics.csv")
    figure_path = os.path.join(EXP_DIR, "decouple_planning_summary.png")
    assert os.path.exists(summary_path) and os.path.getsize(summary_path) > 0
    assert os.path.exists(per_seed_path) and os.path.getsize(per_seed_path) > 0
    assert os.path.exists(figure_path) and os.path.getsize(figure_path) > 10000
    assert _sha256(summary_path) == (
        "70ce64614ab6a0dbdfeb7567a478508bf7155a00341c421a616856abb0409dbb")
    assert _sha256(per_seed_path) == (
        "df73e6ca664165f712e6b3acd5bd0c07e4e4f07ab28d886688449297a7c4fc92")
    assert _sha256(figure_path) == (
        "77cdfb422f69d4a1fef5a77e56e70e31b89453ffb8e004afa2fba22b962e37a5")

    with open(summary_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    assert len(rows) == 4
    assert [r["config_id"] for r in rows] == CONFIGS
    for direction_col in (
        "latent_value_cem_pellets_per_episode ↑_mean",
        "latent_value_cem_mean_distance_px ↓_mean",
        "pred_norm_mse ↓_mean",
        "action_explained_latent_variance_fraction ↑_mean",
        "value_real_corr ↑_mean",
        "value_imag1_corr ↑_mean",
        "z_effective_rank ↔_mean",
        "total_seconds_mean",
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
        assert r["arm"] == "residual"


def pytest_approx(value, tol=1e-12):
    """Tiny approx helper to avoid test-only pytest import surprises."""
    class _Approx:
        def __eq__(self, other):
            return abs(float(other) - float(value)) <= tol
    return _Approx()
