"""Artifact and consistency tests for Snake Stage 1 (seeds 201-210)."""

import csv
import hashlib
import importlib.util
import json
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments", "snake_sadl_stage1")
VERDICT = "SNAKE_SADL_NO_STABLE_PRED_NORM_IMPROVEMENT"


def _load_json(name):
    with open(os.path.join(EXP, name), "r", encoding="utf-8") as f:
        return json.load(f)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_make_summary():
    path = os.path.join(EXP, "make_summary.py")
    spec = importlib.util.spec_from_file_location("snake_make_summary", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def results():
    return _load_json("results.json")


def test_protocol_registered_hashes_unchanged(results):
    proto_path = os.path.join(EXP, "protocol.md")
    with open(proto_path, "r", encoding="utf-8") as f:
        proto = f.read()
    assert "SNAKE_SADL_NO_STABLE_PRED_NORM_IMPROVEMENT" in proto or \
        "pred_norm_mse" in proto
    assert len(results["file_hashes"]) == 6
    for rel, digest in results["file_hashes"].items():
        assert digest in proto, f"hash for {rel} missing from protocol.md"
        assert _sha256(os.path.join(ROOT, rel)) == digest, (
            f"{rel} changed after pre-registration")


def test_results_structure_and_verdict(results):
    assert results["stage"] == "snake_sadl_stage1"
    assert results["seeds"] == list(range(201, 211))
    assert results["verdict"] == VERDICT
    assert sorted(results["arms"]) == ["baseline", "sigreg", "sigreg_sadl"]
    for arm in ("baseline", "sigreg", "sigreg_sadl"):
        runs = results["arms"][arm]["runs"]
        assert [int(r["seed"]) for r in runs] == results["seeds"]
        for run in runs:
            for key, value in run["metrics"].items():
                assert isinstance(value, (int, float))
                assert np.isfinite(value), (arm, run["seed"], key, value)
            assert run["history_summary"]["n_history_rows"] == 600
            assert run["planning"]["latent_value_cem"]["success_rate"] == 0.0
            assert run["planning"]["greedy_reference"]["success_rate"] == 1.0
            assert run["planning"]["greedy_reference"][
                "apples_per_episode"] == 5.0
            assert run["planning"]["random"]["apples_per_episode"] == \
                pytest.approx(2.0 / 3.0)
            assert len(run["planning"]["latent_value_cem"][
                "action_histogram"]) == 4
            assert abs(sum(run["planning"]["latent_value_cem"][
                "action_histogram"]) - 1.0) < 1e-9
    # baseline/sigreg have no SADL history; sadl arm does.
    for arm in ("baseline", "sigreg"):
        for run in results["arms"][arm]["runs"]:
            assert "final_sadl" not in run["history_summary"]
    for run in results["arms"]["sigreg_sadl"]["runs"]:
        assert "final_sadl" in run["history_summary"]


def test_healthcheck_and_parity(results):
    hc = _load_json("healthcheck.json")
    assert hc["healthcheck"]["passed"] is True
    assert hc["seeds"] == [201]
    assert all(v is True for k, v in hc["healthcheck"].items()
               if k != "passed")
    assert hc["file_hashes"] == results["file_hashes"]
    parity = results["healthcheck_parity"]
    assert parity["seed"] == 201
    assert parity["exact_match"] is True
    assert parity["max_abs_diff"] == 0.0
    for arm in ("baseline", "sigreg", "sigreg_sadl"):
        h = hc["arms"][arm]["runs"][0]
        f = [r for r in results["arms"][arm]["runs"]
             if int(r["seed"]) == 201][0]
        assert h["metrics"] == f["metrics"]
        assert h["planning"] == f["planning"]


def test_bridge_precheck_and_data_stats(results):
    sadl_runs = results["arms"]["sigreg_sadl"]["runs"]
    active_train = [r["seed"] for r in sadl_runs
                    if r["metrics"]["train_bridge_active_fraction"] > 0.0]
    assert active_train == list(range(202, 211))
    active_eval = [r["seed"] for r in sadl_runs
                   if r["metrics"]["bridge_active"] > 0.5]
    assert active_eval == [203, 205, 207, 208]
    assert results["data_stats"]["train"]["valid_transitions"] == 2184
    assert results["data_stats"]["train"]["padded_transitions"] == 1912
    assert results["data_stats"]["heldout"]["valid_transitions"] == 593
    assert results["data_stats"]["heldout"]["padded_transitions"] == 431


def test_corrected_contrasts_match_make_summary(results):
    ms = _load_make_summary()
    recomputed = ms.compute_contrasts(results["seeds"], {
        a: results["arms"][a]["runs"]
        for a in ("baseline", "sigreg", "sigreg_sadl")})
    assert ms.decide_verdict(results, recomputed) == VERDICT
    for pair, entry in recomputed.items():
        stored = results["contrasts"][pair]
        for key in ("pred_norm_mse", "planning_apples_per_episode",
                    "h_effective_rank", "z_effective_rank", "k_exc"):
            a, b = stored[key], entry[key]
            assert a["improved_seeds"] == b["improved_seeds"]
            assert a["worsened_seeds"] == b["worsened_seeds"]
            assert a["tied_seeds"] == b["tied_seeds"]
            assert a["stable_improvement"] == b["stable_improvement"]
            assert a["mean_difference_improvement"] == pytest.approx(
                b["mean_difference_improvement"], abs=1e-12)
            assert a["exact_one_sided_sign_flip_p"] == pytest.approx(
                b["exact_one_sided_sign_flip_p"], abs=1e-12)

    # Pre-registered primary gate outcome (treatment vs reference).
    g = results["contrasts"]["sigreg_sadl_vs_sigreg"]["pred_norm_mse"]
    assert g["improved_seeds"] == 5 and g["worsened_seeds"] == 4
    assert g["tied_seeds"] == 1
    assert g["mean_difference_improvement"] == pytest.approx(
        0.00137, abs=2e-5)
    assert g["exact_one_sided_sign_flip_p"] == pytest.approx(
        0.1387, abs=5e-4)
    assert g["stable_improvement"] is False

    # SIGReg vs baseline: representation/capacity stable, pred_norm not.
    c = results["contrasts"]["sigreg_vs_baseline"]
    assert c["h_effective_rank"]["improved_seeds"] == 10
    assert c["h_effective_rank"]["stable_improvement"] is True
    assert c["z_effective_rank"]["improved_seeds"] == 9
    assert c["z_effective_rank"]["stable_improvement"] is True
    assert c["pred_norm_mse"]["improved_seeds"] == 2
    assert c["pred_norm_mse"]["mean_difference_improvement"] < 0.0
    assert c["pred_norm_mse"]["stable_improvement"] is False
    assert c["pred_mse_1step"]["improved_seeds"] == 10
    assert c["pred_mse_1step"]["stable_improvement"] is True

    # SADL vs SIGReg: H rank and k_exc move, primary prediction/planning not.
    s = results["contrasts"]["sigreg_sadl_vs_sigreg"]
    assert s["h_effective_rank"]["improved_seeds"] == 8
    assert s["h_effective_rank"]["stable_improvement"] is True
    assert s["k_exc"]["improved_seeds"] == 9
    assert s["k_exc"]["stable_improvement"] is True
    assert s["z_effective_rank"]["improved_seeds"] == 7
    assert s["z_effective_rank"]["stable_improvement"] is False
    assert s["planning_apples_per_episode"]["improved_seeds"] == 4
    assert s["planning_apples_per_episode"]["worsened_seeds"] == 3
    assert s["planning_apples_per_episode"]["tied_seeds"] == 3
    assert s["planning_apples_per_episode"]["stable_improvement"] is False

    # Original swapped-argument block preserved for audit.
    orig = results["contrasts_original_swapped_args"][
        "sigreg_sadl_vs_sigreg"]["pred_norm_mse"]
    assert orig["improved_seeds"] == 4
    assert orig["worsened_seeds"] == 5
    assert results["post_registration_changes"]
    assert results["post_registration_changes"][-1][
        "raw_runs_modified"] is False


def test_tables_and_report_exist():
    with open(os.path.join(EXP, "summary_table.csv"), newline="",
              encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    metrics = {r["metric"] for r in rows}
    assert {"pred_norm_mse", "h_effective_rank", "z_effective_rank",
            "q", "k_exc", "k_tr", "planning_apples_per_episode"} <= metrics
    with open(os.path.join(EXP, "per_seed_metrics.csv"), newline="",
              encoding="utf-8") as f:
        per_seed = list(csv.DictReader(f))
    assert len(per_seed) == 30
    with open(os.path.join(EXP, "contrasts_corrected.json"), encoding="utf-8") \
            as f:
        cc = json.load(f)
    assert cc["verdict"] == VERDICT
    with open(os.path.join(EXP, "report.md"), encoding="utf-8") as f:
        report = f.read()
    assert VERDICT in report
    assert "post" in report.lower() or "修正" in report
    with open(os.path.join(EXP, "run.log"), encoding="utf-8") as f:
        log = f.read()
    assert "exact_match': True" in log
