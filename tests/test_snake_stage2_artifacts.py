"""Artifact and consistency tests for Snake Stage 2 (seeds 301-310)."""

import csv
import hashlib
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments", "snake_sadl_stage2")
EXAMPLES = os.path.join(ROOT, "examples")
if EXAMPLES not in sys.path:
    sys.path.insert(0, EXAMPLES)

VERDICT = "SNAKE_SADL_BRIDGE_OPEN_NO_STABLE_PRED_NORM_IMPROVEMENT"
SADL_ARMS = [
    "sigreg_0p03_sadl", "sigreg_0p1_sadl",
    "sigreg_0p1_sadl_strong", "sigreg_0p3_sadl",
]
NO_SADL_ARMS = ["baseline", "sigreg_0p03", "sigreg_0p1", "sigreg_0p3"]


def _load_json(name):
    with open(os.path.join(EXP, name), "r", encoding="utf-8") as f:
        return json.load(f)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def results():
    return _load_json("results.json")


@pytest.fixture(scope="module")
def s2():
    import snake_sadl_stage2 as _s2
    return _s2


def test_protocol_registered_hashes_unchanged(results):
    with open(os.path.join(EXP, "protocol.md"), "r", encoding="utf-8") as f:
        proto = f.read()
    assert "SNAKE_SADL_BRIDGE_OPEN_NO_STABLE_PRED_NORM_IMPROVEMENT" in proto
    assert "sigreg_0p1_sadl" in proto
    assert len(results["file_hashes"]) == 7
    for rel, digest in results["file_hashes"].items():
        assert digest in proto, f"hash for {rel} missing from protocol.md"
        assert _sha256(os.path.join(ROOT, rel)) == digest, (
            f"{rel} changed after pre-registration")


def test_results_structure_and_verdict(results, s2):
    assert results["stage"] == "snake_sadl_stage2"
    assert results["seeds"] == list(range(301, 311))
    assert results["verdict"] == VERDICT
    assert list(results["arms"].keys()) == s2.ARM_ORDER
    assert sorted(results["arms"]) == sorted(SADL_ARMS + NO_SADL_ARMS)
    for arm in s2.ARM_ORDER:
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
    for arm in NO_SADL_ARMS:
        for run in results["arms"][arm]["runs"]:
            assert "final_sadl" not in run["history_summary"]
    for arm in SADL_ARMS:
        for run in results["arms"][arm]["runs"]:
            assert "final_sadl" in run["history_summary"]
    # Arm parameters as registered.
    for arm in s2.ARM_ORDER:
        kw = results["arms"][arm]["runs"][0]["train_kwargs"]
        assert kw.get("sigreg_weight", 0.0) == \
            s2.ARMS[arm].get("sigreg_weight", 0.0)
        assert kw.get("sadl_weight", 0.0) == \
            s2.ARMS[arm].get("sadl_weight", 0.0)


def test_healthcheck_and_parity(results):
    hc = _load_json("healthcheck.json")
    assert hc["healthcheck"]["passed"] is True
    assert hc["seeds"] == [301]
    assert all(v is True for k, v in hc["healthcheck"].items()
               if k != "passed")
    assert hc["file_hashes"] == results["file_hashes"]
    parity = results["healthcheck_parity"]
    assert parity["seed"] == 301
    assert parity["exact_match"] is True
    assert parity["max_abs_diff"] == 0.0
    for arm in results["arms"]:
        h = hc["arms"][arm]["runs"][0]
        f = [r for r in results["arms"][arm]["runs"]
             if int(r["seed"]) == 301][0]
        assert h["metrics"] == f["metrics"]
        assert h["planning"] == f["planning"]


def test_bridge_dose_response(results):
    bs = results["bridge_summary"]
    # Bridge opens monotonically with SIGReg strength in the SADL arms.
    f03 = bs["sigreg_0p03_sadl"]["mean_train_bridge_active_fraction"]
    f10 = bs["sigreg_0p1_sadl"]["mean_train_bridge_active_fraction"]
    f30 = bs["sigreg_0p3_sadl"]["mean_train_bridge_active_fraction"]
    assert 0.4 < f03 < f10 < f30
    assert f03 == pytest.approx(0.4660, abs=5e-4)
    assert f10 == pytest.approx(0.8232, abs=5e-4)
    assert f30 == pytest.approx(0.8863, abs=5e-4)
    for arm in SADL_ARMS:
        assert bs[arm]["n_seeds_train_bridge_active"] == 10
    assert bs["sigreg_0p1_sadl"]["n_seeds_eval_bridge_active"] == 10
    assert bs["sigreg_0p3_sadl"]["n_seeds_eval_bridge_active"] == 10
    assert bs["sigreg_0p1"]["n_seeds_eval_bridge_active"] == 10
    assert bs["sigreg_0p03_sadl"]["n_seeds_eval_bridge_active"] == 5
    # Demand cannot support SADL without SIGReg: baseline q << k.
    assert bs["baseline"]["mean_eval_q"] < bs["baseline"]["mean_eval_k_exc"]
    assert bs["sigreg_0p1"]["mean_eval_q_minus_k"] > 0.0
    assert bs["sigreg_0p3"]["mean_eval_q_minus_k"] > 0.1


def test_data_stats(results):
    tr = results["data_stats"]["train"]
    ho = results["data_stats"]["heldout"]
    assert tr["valid_transitions"] == 2184
    assert tr["padded_transitions"] == 1912
    assert ho["valid_transitions"] == 593
    assert ho["padded_transitions"] == 431


def test_contrasts_recomputed_and_primary_gate(results, s2):
    import snake_sadl_compare as s1
    rec = s2.compute_contrasts(results)
    diff, where = s1._max_abs_diff(rec, results["contrasts"], "contrasts")
    assert diff == 0.0, where
    assert s2.decide_verdict(results, rec) == VERDICT

    # Primary pre-registered gate: sigreg_0p1_sadl vs sigreg_0p1.
    g = results["contrasts"][
        "sigreg_0p1_sadl_vs_sigreg_0p1"]["pred_norm_mse"]
    assert g["improved_seeds"] == 3
    assert g["worsened_seeds"] == 7
    assert g["tied_seeds"] == 0
    assert g["mean_difference_improvement"] == pytest.approx(
        -0.003119, abs=2e-5)
    assert g["exact_one_sided_sign_flip_p"] == pytest.approx(
        0.95996, abs=5e-4)
    assert g["stable_improvement"] is False
    assert g["per_seed_diffs_positive_is_improvement"][3] > 0  # seed 304
    assert g["per_seed_diffs_positive_is_improvement"][4] > 0  # seed 305
    assert g["per_seed_diffs_positive_is_improvement"][9] > 0  # seed 310

    # Other SADL-vs-no-SADL pred_norm gates (descriptive).
    g03 = results["contrasts"][
        "sigreg_0p03_sadl_vs_sigreg_0p03"]["pred_norm_mse"]
    assert g03["improved_seeds"] == 7 and g03["worsened_seeds"] == 3
    assert g03["mean_difference_improvement"] == pytest.approx(
        0.00302, abs=2e-5)
    assert g03["stable_improvement"] is False
    g30 = results["contrasts"][
        "sigreg_0p3_sadl_vs_sigreg_0p3"]["pred_norm_mse"]
    assert g30["improved_seeds"] == 6 and g30["worsened_seeds"] == 4
    assert g30["mean_difference_improvement"] == pytest.approx(
        -0.000867, abs=2e-5)
    assert g30["stable_improvement"] is False


def test_representation_effects_dose_dependent(results):
    c = results["contrasts"]
    # SIGReg 0.03: H rank and k_exc stable; Z rank not.
    b03 = c["sigreg_0p03_sadl_vs_sigreg_0p03"]
    assert b03["h_effective_rank"]["improved_seeds"] == 8
    assert b03["h_effective_rank"]["stable_improvement"] is True
    assert b03["h_effective_rank"]["mean_difference_improvement"] == \
        pytest.approx(0.05938, abs=5e-4)
    assert b03["z_effective_rank"]["improved_seeds"] == 8
    assert b03["z_effective_rank"]["stable_improvement"] is False
    assert b03["k_exc"]["improved_seeds"] == 10
    assert b03["k_exc"]["stable_improvement"] is True

    # SIGReg 0.1: H rank, Z rank, k_exc, q all stable.
    b10 = c["sigreg_0p1_sadl_vs_sigreg_0p1"]
    assert b10["h_effective_rank"]["improved_seeds"] == 9
    assert b10["h_effective_rank"]["stable_improvement"] is True
    assert b10["h_effective_rank"]["mean_difference_improvement"] == \
        pytest.approx(0.21655, abs=5e-4)
    assert b10["z_effective_rank"]["improved_seeds"] == 10
    assert b10["z_effective_rank"]["stable_improvement"] is True
    assert b10["k_exc"]["improved_seeds"] == 9
    assert b10["k_exc"]["stable_improvement"] is True
    assert b10["q"]["improved_seeds"] == 9
    assert b10["q"]["stable_improvement"] is True
    assert b10["pred_mse_1step"]["stable_improvement"] is False
    assert b10["planning_apples_per_episode"][
        "stable_improvement"] is False
    assert b10["probe_h_direction_r2"]["stable_improvement"] is False
    assert b10["value_real_corr"]["stable_improvement"] is False

    # SIGReg 0.3: all three geometry metrics stable in 10/10 seeds.
    b30 = c["sigreg_0p3_sadl_vs_sigreg_0p3"]
    assert b30["h_effective_rank"]["improved_seeds"] == 10
    assert b30["h_effective_rank"]["mean_difference_improvement"] == \
        pytest.approx(0.38055, abs=5e-4)
    assert b30["z_effective_rank"]["improved_seeds"] == 10
    assert b30["k_exc"]["improved_seeds"] == 10
    assert b30["h_effective_rank"]["stable_improvement"] is True
    assert b30["z_effective_rank"]["stable_improvement"] is True
    assert b30["k_exc"]["stable_improvement"] is True

    # SADL strong dose: geometry strongly increases, pred_norm 0/10.
    st = c["sigreg_0p1_sadl_strong_vs_sigreg_0p1"]
    assert st["h_effective_rank"]["improved_seeds"] == 10
    assert st["h_effective_rank"]["mean_difference_improvement"] == \
        pytest.approx(1.90814, abs=1e-3)
    assert st["k_exc"]["improved_seeds"] == 10
    assert st["k_exc"]["mean_difference_improvement"] == \
        pytest.approx(0.04428, abs=1e-3)
    assert st["pred_norm_mse"]["improved_seeds"] == 0
    assert st["pred_norm_mse"]["worsened_seeds"] == 10
    assert st["pred_norm_mse"]["mean_difference_improvement"] == \
        pytest.approx(-0.023823, abs=5e-5)
    assert st["pred_norm_mse"]["exact_one_sided_sign_flip_p"] == 1.0
    assert st["pred_norm_mse"]["stable_improvement"] is False
    st2 = c["sigreg_0p1_sadl_strong_vs_sigreg_0p1_sadl"]
    assert st2["pred_norm_mse"]["improved_seeds"] == 0
    assert st2["pred_norm_mse"]["mean_difference_improvement"] == \
        pytest.approx(-0.020705, abs=5e-5)
    assert st2["pred_mse_1step"]["improved_seeds"] == 0

    # SIGReg dose vs baseline: pred_mse improves, pred_norm worsens.
    for arm, imp_norm in (("sigreg_0p03", 6), ("sigreg_0p1", 1),
                          ("sigreg_0p3", 0)):
        blk = c[f"{arm}_vs_baseline"]
        assert blk["pred_mse_1step"]["stable_improvement"] is True
        assert blk["copy_latent_mse_1step"]["stable_improvement"] is True
        assert blk["pred_norm_mse"]["improved_seeds"] == imp_norm
        assert blk["pred_norm_mse"]["stable_improvement"] is False
        assert blk["h_effective_rank"]["stable_improvement"] is True


def test_planning_is_descriptive_only(results):
    for arm in results["arms"]:
        vals = [r["metrics"]["planning_apples_per_episode"]
                for r in results["arms"][arm]["runs"]]
        assert 0.4 < float(np.mean(vals)) < 0.6
        assert all(r["metrics"]["planning_success_rate"] == 0.0
                   for r in results["arms"][arm]["runs"])
    g = results["contrasts"]["sigreg_0p1_sadl_vs_sigreg_0p1"][
        "planning_apples_per_episode"]
    assert g["stable_improvement"] is False


def test_tables_and_report_exist(results):
    with open(os.path.join(EXP, "summary_table.csv"), newline="",
              encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    metrics = {r["metric"] for r in rows}
    assert {"pred_norm_mse", "h_effective_rank", "z_effective_rank",
            "q", "q_reg", "q_exc", "k_exc", "k_tr",
            "planning_apples_per_episode"} <= metrics
    for arm in results["arms"]:
        assert f"{arm}_mean" in rows[0] and f"{arm}_std" in rows[0]

    with open(os.path.join(EXP, "per_seed_metrics.csv"), newline="",
              encoding="utf-8") as f:
        per_seed = list(csv.DictReader(f))
    assert len(per_seed) == 80
    rec = [r for r in per_seed if int(r["seed"]) == 301
           and r["arm"] == "sigreg_0p1_sadl"][0]
    f301 = [r for r in results["arms"]["sigreg_0p1_sadl"]["runs"]
            if int(r["seed"]) == 301][0]
    assert float(rec["pred_norm_mse"]) == pytest.approx(
        f301["metrics"]["pred_norm_mse"], abs=1e-6)
    assert float(rec["h_effective_rank"]) == pytest.approx(
        f301["metrics"]["h_effective_rank"], abs=1e-6)

    with open(os.path.join(EXP, "bridge_dose_table.csv"), newline="",
              encoding="utf-8") as f:
        dose = {r["arm"]: r for r in csv.DictReader(f)}
    assert set(dose) == set(results["arms"])
    assert float(dose["sigreg_0p1_sadl"][
        "mean_train_bridge_active_fraction"]) == pytest.approx(
            0.8232, abs=5e-4)

    with open(os.path.join(EXP, "contrasts.csv"), newline="",
              encoding="utf-8") as f:
        crows = list(csv.DictReader(f))
    assert len(crows) > 100
    prim = [r for r in crows if r["treatment"] == "sigreg_0p1_sadl"
            and r["reference"] == "sigreg_0p1"
            and r["metric"] == "pred_norm_mse"][0]
    assert prim["stable_improvement"] == "False"
    assert int(prim["improved_seeds"]) == 3

    with open(os.path.join(EXP, "report.md"), encoding="utf-8") as f:
        report = f.read()
    assert VERDICT in report
    assert "sigreg_0p1_sadl" in report
    assert "0.8232" in report
    for name in ("healthcheck.log", "run.log", "make_summary.log",
                 "make_summary.py"):
        assert os.path.exists(os.path.join(EXP, name))
    with open(os.path.join(EXP, "run.log"), encoding="utf-8") as f:
        log = f.read()
    assert "exact_match': True" in log
    assert VERDICT in log
