"""Artifact and consistency tests for Snake Stage 3 (18 configs, seeds 411-415)."""

import csv
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments", "snake_sadl_stage3")
EXAMPLES = os.path.join(ROOT, "examples")
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

VERDICT = "SNAKE_SADL_NO_DOWNSTREAM_GAIN_IN_MAJORITY_OF_CONFIGS"
STAGE = "snake_sadl_stage3"
CONFIGS = [
    "default_600", "default_2000", "residual_600", "residual_2000",
    "action_aux_600", "action_aux_trans_600",
    "expanded_residual_action_aux_600",
    "expanded_residual_action_aux_2000", "action_bias_residual_600",
    "rollout2_600", "online_target_600", "latent64_600", "env_grid4",
    "env_grid16", "env_apples3", "env_apples8", "env_greedy0p5",
    "data_episodes256",
]
SEEDS = [411, 412, 413, 414, 415]
ARMS = ["control", "sadl"]


def _load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def results():
    return _load_json(os.path.join(EXP, "results.json"))


@pytest.fixture(scope="module")
def s3():
    import snake_sadl_stage3 as _s3
    return _s3


@pytest.fixture(scope="module")
def ms():
    return _load_module(
        "snake_sadl_stage3_make_summary",
        os.path.join(EXP, "make_summary.py"))


@pytest.fixture(scope="module")
def s1():
    import snake_sadl_compare as _s1
    return _s1


def _stable_counts(results, s1, metric):
    imp = 0
    wor = 0
    for cfg in CONFIGS:
        sc = {r["seed"]: r for r in results["runs"]
              if r["config"] == cfg and r["arm"] == "control"}
        ss = {r["seed"]: r for r in results["runs"]
              if r["config"] == cfg and r["arm"] == "sadl"}
        b = [sc[s]["metrics"][metric] for s in SEEDS]
        s = [ss[s]["metrics"][metric] for s in SEEDS]
        imp += int(results["contrasts"][cfg][metric]["stable_improvement"])
        wor += int(s1.paired_gate(
            b, s, higher_is_better=not results["metric_directions"][metric],
            min_improved=5)["stable_improvement"])
    return imp, wor


def test_protocol_registered_hashes_unchanged(results):
    with open(os.path.join(EXP, "protocol.md"), "r", encoding="utf-8") as fh:
        proto = fh.read()
    assert VERDICT in proto
    assert "SNAKE_SADL_DOWNSTREAM_GAIN_IN_MAJORITY_OF_CONFIGS" in proto
    assert "SNAKE_SADL_SPLIT_NO_MAJORITY" in proto
    assert len(results["file_hashes"]) == 7
    for rel, digest in results["file_hashes"].items():
        assert digest in proto, f"hash for {rel} missing from protocol.md"
        assert _sha256(os.path.join(ROOT, rel)) == digest, (
            f"{rel} changed after pre-registration")


def test_results_structure_completeness_and_finiteness(results, ms, s3, s1):
    assert results["stage"] == STAGE
    assert results["formal_seeds"] == SEEDS
    assert results["healthcheck_seed"] == 411
    assert results["healthcheck_configs"] == [
        "default_600", "default_2000", "env_grid16",
        "expanded_residual_action_aux_600"]
    assert results["config_order"] == CONFIGS
    assert results["primary_metric"] == "planning_apples_per_episode"
    assert results["min_improved_seeds"] == 5
    runs = results["runs"]
    assert len(runs) == 180
    expected = {(seed, cfg, arm) for seed in SEEDS
                for cfg in CONFIGS for arm in ARMS}
    observed = [(int(r["seed"]), r["config"], r["arm"]) for r in runs]
    assert len(observed) == len(set(observed))
    assert set(observed) == expected
    assert results["verification"]["formal_run_count"] == 180
    for r in runs:
        assert s1._nonfinite_paths(r) == [], (r["seed"], r["config"], r["arm"])
        steps = int(r["train_kwargs"]["steps"])
        assert int(r["history_rows"]) == steps
        assert int(r["history_summary"]["n_history_rows"]) == steps
        assert r["train_kwargs"] == s3.resolved_train_config(
            r["config"], r["arm"])
        assert r["data_config"] == s3.merged_data_config(
            s3.CONFIGS[r["config"]].get("data"))
        assert r["train_kwargs"]["sigreg_weight"] == 0.1
        if r["arm"] == "control":
            assert not any(k.startswith("sadl_")
                           for k in r["train_kwargs"])
            assert "final_sadl" not in r["history_summary"]
            assert r["metrics"]["train_bridge_active_fraction"] == 0.0
        else:
            for k, v in s3.SADL.items():
                assert r["train_kwargs"][k] == v
            assert "final_sadl" in r["history_summary"]
            assert r["metrics"]["train_bridge_active_fraction"] > 0.0
        assert r["planning_info"]["budget"]["grid"] == r["data_config"]["grid"]
        assert r["planning_info"]["budget"]["n_apples"] == \
            r["data_config"]["n_apples"]
        assert r["planning_info"]["budget"]["episodes"] == 24
        assert len(r["planning"]["latent_value_cem"][
            "per_episode_apples"]) == 24
        assert len(r["planning"]["random"]["per_episode_apples"]) == 24
        assert len(r["planning"]["greedy_reference"][
            "per_episode_apples"]) == 24
        assert r["planning"]["greedy_reference"]["privileged"] is True
        assert r["metrics"]["planning_success_rate"] == 0.0
    # Deterministic references and identical data stats within each config.
    for cfg in CONFIGS:
        cruns = [r for r in runs if r["config"] == cfg]
        assert len(cruns) == 10
        assert len({tuple(r["planning"]["random"]["per_episode_apples"])
                    for r in cruns}) == 1
        assert len({tuple(r["planning"]["greedy_reference"][
            "per_episode_apples"]) for r in cruns}) == 1
        assert len({json.dumps(r["data_stats"], sort_keys=True)
                    for r in cruns}) == 1
    assert results["env_reference_check"]["env_grid16"][
        "planning_grid"] == 16
    assert results["env_reference_check"]["env_grid4"]["planning_grid"] == 4
    assert results["env_reference_check"]["env_apples3"][
        "planning_n_apples"] == 3
    assert results["env_reference_check"]["env_apples8"][
        "planning_n_apples"] == 8


def test_healthcheck_and_verification_checks(results, ms):
    hc = _load_json(os.path.join(EXP, "healthcheck.json"))
    assert len(hc["runs"]) == 8
    assert hc["seeds"] == [411]
    hc_checks = ms.healthcheck_checks(hc)
    assert all(hc_checks.values())
    assert hc_checks == results["healthcheck"]["checks"]
    parity = ms.healthcheck_parity(hc, results["runs"])
    assert parity == results["healthcheck"]["parity"]
    assert parity["exact_match"] is True
    assert parity["max_abs_diff"] == 0.0
    assert parity["n_compared"] == 8
    assert results["healthcheck"]["all_checks_passed"] is True
    assert results["verification"]["all_checks_passed"] is True
    assert results["verification"]["n_failed_checks"] == []
    assert len(results["verification"]["checks"]) == 22
    assert all(results["verification"]["checks"].values())


def test_contrasts_recomputed_verdict_and_meta(results, ms, s1):
    rec = ms.compute_config_contrasts(results["runs"])
    diff, where = s1._max_abs_diff(rec, results["contrasts"], "contrasts")
    assert diff == 0.0, where
    rec_cls = ms.classify_configs(results["runs"], rec)
    diff, where = s1._max_abs_diff(
        rec_cls, results["primary_classification"],
        "primary_classification")
    assert diff == 0.0, where
    rec_head = ms.headroom_summary(results["runs"], rec_cls)
    diff, where = s1._max_abs_diff(rec_head, results["headroom"], "headroom")
    assert diff == 0.0, where
    assert ms.decide_verdict(True, rec_cls) == VERDICT
    assert results["verdict"] == VERDICT
    assert ms.decide_verdict(False, rec_cls) == "INCOMPLETE"

    cs = results["classification_summary"]
    assert cs["n_configs"] == 18
    assert cs["n_improved"] == 1
    assert cs["n_worsened"] == 0
    assert cs["n_neutral"] == 17
    assert cs["n_no_gain"] == 17
    assert cs["improved_configs"] == ["action_bias_residual_600"]
    assert cs["worsened_configs"] == []
    assert len(cs["neutral_configs"]) == 17

    gate = results["contrasts"]["action_bias_residual_600"][
        "planning_apples_per_episode"]
    assert gate["improved_seeds"] == 5
    assert gate["worsened_seeds"] == 0
    assert gate["mean_difference_improvement"] == pytest.approx(
        0.208333, abs=1e-5)
    assert gate["exact_one_sided_sign_flip_p"] == pytest.approx(
        0.03125, abs=1e-7)
    assert gate["stable_improvement"] is True
    assert results["primary_classification"]["action_bias_residual_600"][
        "worsening_gate"]["stable_improvement"] is False
    for cfg in CONFIGS:
        if cfg == "action_bias_residual_600":
            continue
        assert results["primary_classification"][cfg][
            "classification"] == "no_stable_difference"
        assert results["contrasts"][cfg][
            "planning_apples_per_episode"]["stable_improvement"] is False
        assert results["primary_classification"][cfg][
            "worsening_gate"]["stable_improvement"] is False


def test_mechanism_representation_prediction_gates(results, s1):
    # Mechanism: SADL bridge active in all 18 configs.
    bs = results["bridge_summary"]
    assert bs["control"]["mean_train_bridge_active_fraction"] == 0.0
    assert bs["sadl"]["n_runs_train_bridge_active"] == 90
    assert bs["sadl"]["mean_train_bridge_active_fraction"] == \
        pytest.approx(0.846707, abs=1e-5)
    assert bs["sadl"]["min_train_bridge_active_fraction"] > 0.2
    assert bs["sadl"]["n_runs_eval_bridge_active"] == 90
    assert results["contrasts"]["default_600"][
        "train_bridge_active_fraction"]["stable_improvement"] is True

    # Representation geometry/capacity: stable improvements in many configs.
    for metric, expected in [
            ("h_effective_rank", (18, 0)),
            ("k_exc", (18, 0)),
            ("z_effective_rank", (12, 0)),
            ("q", (15, 0)),
            ("k_tr", (15, 0)),
            ("h_top_eigen_share", (14, 0)),
            ("h_centered_energy_fraction", (16, 0))]:
        assert _stable_counts(results, s1, metric) == expected, metric

    # Prediction/value metrics: no majority stable gain; several worsened.
    for metric, expected in [
            ("pred_norm_mse", (0, 0)),
            ("pred_mse_1step", (3, 2)),
            ("copy_latent_mse_1step", (2, 1)),
            ("action_explained_latent_variance_fraction", (0, 5)),
            ("value_real_corr", (0, 0)),
            ("value_imag1_corr", (0, 0)),
            ("reward_corr", (0, 1)),
            ("agent_err_px", (0, 3)),
            ("probe_h_direction_r2", (0, 0)),
            ("probe_z_direction_r2", (0, 0))]:
        assert _stable_counts(results, s1, metric) == expected, metric
    assert _stable_counts(
        results, s1, "planning_apples_per_episode") == (1, 0)

    # Headroom caveat: control above random in only 3/18 configs.
    hm = results["headroom"]["_meta"]
    assert hm["n_configs_control_above_random"] == 3
    assert hm["n_configs_sadl_above_random"] == 2
    above = [c for c in CONFIGS
             if results["headroom"][c]["control_above_random"]]
    assert above == ["default_2000", "expanded_residual_action_aux_600",
                     "env_grid4"]
    sadl_above = [c for c in CONFIGS
                  if results["headroom"][c]["sadl_above_random"]]
    assert sadl_above == ["action_bias_residual_600", "env_grid4"]
    assert results["headroom"]["default_600"]["random_reference_apples"] == \
        pytest.approx(2.0 / 3.0)
    assert results["headroom"]["default_600"]["greedy_reference_apples"] == \
        pytest.approx(5.0)


def test_tables_and_report_exist(results):
    with open(os.path.join(EXP, "summary_table.csv"), newline="",
              encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 36
    assert {(r["config"], r["arm"]) for r in rows} == {
        (c, a) for c in CONFIGS for a in ARMS}
    row = [r for r in rows if r["config"] == "default_600"
           and r["arm"] == "control"][0]
    assert float(row["planning_apples_per_episode_mean"]) == pytest.approx(
        results["summary"]["default_600"]["control"][
            "planning_apples_per_episode"]["mean"], abs=1e-9)

    with open(os.path.join(EXP, "config_classification.csv"), newline="",
              encoding="utf-8") as fh:
        crows = list(csv.DictReader(fh))
    assert len(crows) == 18
    cdict = {r["config"]: r for r in crows}
    assert cdict["action_bias_residual_600"]["classification"] == "improved"
    assert sum(1 for r in crows
               if r["classification"] == "no_stable_difference") == 17
    assert sum(1 for r in crows
               if r["control_above_random"] == "True") == 3

    n_metrics = len(results["metric_directions"])
    assert n_metrics == 42
    with open(os.path.join(EXP, "contrasts.csv"), newline="",
              encoding="utf-8") as fh:
        conrows = list(csv.DictReader(fh))
    assert len(conrows) == 18 * n_metrics
    prim = [r for r in conrows if r["config"] == "action_bias_residual_600"
            and r["metric"] == "planning_apples_per_episode"][0]
    assert prim["stable_improvement"] == "True"
    assert int(prim["improved_seeds"]) == 5
    pn = [r for r in conrows if r["config"] == "default_600"
          and r["metric"] == "pred_norm_mse"][0]
    assert pn["stable_improvement"] == "False"
    assert int(pn["improved_seeds"]) == 2
    assert int(pn["worsened_seeds"]) == 3

    with open(os.path.join(EXP, "per_seed_metrics.csv"), newline="",
              encoding="utf-8") as fh:
        per_seed = list(csv.DictReader(fh))
    assert len(per_seed) == 180
    rec = [r for r in per_seed if int(r["seed"]) == 412
           and r["config"] == "env_grid16" and r["arm"] == "sadl"][0]
    f412 = [r for r in results["runs"] if int(r["seed"]) == 412
            and r["config"] == "env_grid16" and r["arm"] == "sadl"][0]
    assert float(rec["planning_apples_per_episode"]) == pytest.approx(
        f412["metrics"]["planning_apples_per_episode"], abs=1e-6)
    assert float(rec["h_effective_rank"]) == pytest.approx(
        f412["metrics"]["h_effective_rank"], abs=1e-6)

    with open(os.path.join(EXP, "report.md"), encoding="utf-8") as fh:
        report = fh.read()
    assert VERDICT in report
    assert "action_bias_residual_600" in report
    assert "17/18" in report
    assert "0.8467" in report
    assert "0.6917" in report
    assert "3/18" in report
    assert "planning_apples_per_episode ↑" in report
    assert "pred_norm_mse ↓" in report
    assert "h_effective_rank ↑" in report
    for name in ("protocol.md", "healthcheck.json", "healthcheck.log",
                 "results.json", "summary_table.csv",
                 "config_classification.csv", "contrasts.csv",
                 "per_seed_metrics.csv", "make_summary.py",
                 "make_summary.log", "report.md"):
        assert os.path.exists(os.path.join(EXP, name)), name
    for seed in SEEDS:
        jpath = os.path.join(EXP, "parts", f"seed{seed}.json")
        lpath = os.path.join(EXP, "parts", f"seed{seed}.log")
        assert os.path.exists(jpath) and os.path.exists(lpath)
        with open(lpath, encoding="utf-8") as fh:
            assert len(fh.read().splitlines()) == 36
    assert os.path.exists(os.path.join(
        ROOT, "experiments", "snake_sadl_explore",
        "config_screen_seed201.json"))
