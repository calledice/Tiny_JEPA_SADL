"""Tests for the frozen-v2 three-arm visualization artifacts.

These tests are read-only with respect to frozen v2 results and never
retrain any seed.  They verify:
  * frozen results.json still has the expected sha256;
  * 10-seed summary / pairwise CSVs and JSON are computed from frozen JSON
    with the right improvement-direction signs;
  * the fixed seed 0 / episode 0 trajectory records match the frozen seed 0
    run exactly (all 24 episodes + pred_norm_mse + ep0), use an identical
    initial world across arms, and cover 0..64 steps;
  * both PNGs and the report exist and are valid.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import struct
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIS_DIR = os.path.join(
    ROOT, "experiments", "baseline_residual_sadl_visualization")
for _p in (ROOT, os.path.join(ROOT, "examples"), VIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import make_figures as mf  # noqa: E402
from tiny_jepa._orby import OrbyWorld  # noqa: E402

ARMS = ["baseline", "residual", "sadl_residual"]
CORE = [
    "pred_norm_mse",
    "latent_value_cem_pellets_per_episode",
    "latent_value_cem_mean_distance_px",
]


def _load_json(name):
    with open(os.path.join(VIS_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_csv(name):
    with open(os.path.join(VIS_DIR, name), "r", encoding="utf-8",
              newline="") as f:
        return list(csv.DictReader(f))


def _png_size(path):
    with open(path, "rb") as f:
        sig = f.read(8)
        assert sig == b"\x89PNG\r\n\x1a\n"
        length = struct.unpack(">I", f.read(4))[0]
        chunk = f.read(4)
        assert chunk == b"IHDR"
        data = f.read(length)
        width, height = struct.unpack(">II", data[:8])
    return width, height


def test_frozen_results_sha_and_recompute_checks():
    path = os.path.join(ROOT, mf.FROZEN_REL)
    assert _sha256(path) == mf.FROZEN_SHA256
    frozen = mf.load_and_verify_frozen(path)
    data = _load_json("visualization_data.json")
    assert data["source"]["frozen_results_sha256"] == mf.FROZEN_SHA256
    assert data["source"]["frozen_results_sha256_actual"] == mf.FROZEN_SHA256
    assert data["source"]["budget_complete"] is True
    assert data["source"]["frozen_decision_verdict"] == frozen[
        "decision"]["verdict"] == "ARCHITECTURE_ONLY"
    assert data["summary_recompute_check"]["all_match"] is True
    assert data["summary_recompute_check"][
        "max_abs_diff_vs_frozen_summary"] == 0.0
    assert data["pairwise_vs_frozen_paired_tests_check"]["all_match"] is True
    assert data["pairwise_vs_frozen_paired_tests_check"]["checked"] == 6
    assert (data["pairwise_vs_frozen_paired_tests_check"]["max_abs_diff"]
            < 1e-12)


def test_summary_values_and_direction_signs():
    data = _load_json("visualization_data.json")
    frozen = mf.load_and_verify_frozen(os.path.join(ROOT, mf.FROZEN_REL))
    for arm in ARMS:
        for key in CORE + ["value_imag1_corr", "pred_h_effective_rank"]:
            got = data["summary"][arm][key]
            fz = frozen["arms"][arm]["summary"][key]
            assert got["mean"] == pytest.approx(fz["mean"], abs=1e-15)
            assert got["std"] == pytest.approx(fz["std"], abs=1e-15)
            assert got["n"] == 10
            assert len(got["values"]) == 10

    pair = data["pairwise_differences"]
    def imp(pair_label, metric):
        return pair[pair_label]["metrics"][metric]

    # pellets ↑: raw difference and improvement-direction difference agree.
    assert imp("residual_minus_baseline",
               "latent_value_cem_pellets_per_episode")[
        "improvement_direction_diff"] == pytest.approx(
            0.4375 - 0.3958333333333333, abs=1e-12)
    assert imp("sadl_residual_minus_baseline",
               "latent_value_cem_pellets_per_episode")[
        "improvement_direction_diff"] == pytest.approx(
            0.4875 - 0.3958333333333333, abs=1e-12)
    assert imp("sadl_residual_minus_residual",
               "latent_value_cem_pellets_per_episode")[
        "improvement_direction_diff"] == pytest.approx(0.05, abs=1e-12)
    # pred_norm_mse ↓: residual improves over baseline; SADL worsens slightly
    # vs residual, so improvement-direction difference is negative there.
    assert imp("residual_minus_baseline", "pred_norm_mse")[
        "improvement_direction_diff"] > 0.0
    assert imp("sadl_residual_minus_baseline", "pred_norm_mse")[
        "improvement_direction_diff"] > 0.0
    assert imp("sadl_residual_minus_residual", "pred_norm_mse")[
        "improvement_direction_diff"] == pytest.approx(
            -0.0046273929, abs=1e-8)
    # mean distance ↓: residual is slightly worse than baseline; SADL is
    # better than both baseline and residual.
    assert imp("residual_minus_baseline",
               "latent_value_cem_mean_distance_px")[
        "improvement_direction_diff"] < 0.0
    assert imp("sadl_residual_minus_baseline",
               "latent_value_cem_mean_distance_px")[
        "improvement_direction_diff"] > 0.0
    assert imp("sadl_residual_minus_residual",
               "latent_value_cem_mean_distance_px")[
        "improvement_direction_diff"] > 0.0

    # For every comparison, improvement diff = +- raw diff per metric
    # direction, and seed counts sum to 10.
    for label, entry in pair.items():
        for key, m in entry["metrics"].items():
            raw = m["raw_diff_second_minus_first"]
            expected = raw if m["higher_is_better"] else -raw
            assert m["improvement_direction_diff"] == pytest.approx(
                expected, abs=1e-15)
            assert (m["improved_seeds"] + m["worsened_seeds"]
                    + m["tied_seeds"]) == 10
            assert len(m["per_seed_raw_diffs_second_minus_first"]) == 10


def test_csv_artifacts_match_json_and_frozen():
    data = _load_json("visualization_data.json")
    frozen = mf.load_and_verify_frozen(os.path.join(ROOT, mf.FROZEN_REL))

    rows = _read_csv("summary_table.csv")
    assert len(rows) == 5  # 3 core + 2 optional diagnostics
    by_metric = {r["metric"]: r for r in rows}
    for key in CORE:
        assert key in by_metric
        assert by_metric[key]["is_core"] == "true"
        for arm in ARMS:
            got = data["summary"][arm][key]
            assert float(by_metric[key][f"{arm}_mean"]) == pytest.approx(
                got["mean"], abs=1e-15)
            assert float(by_metric[key][f"{arm}_std"]) == pytest.approx(
                got["std"], abs=1e-15)
            assert int(by_metric[key][f"{arm}_n"]) == 10
    assert by_metric["value_imag1_corr"]["is_core"] == "false"
    assert by_metric["pred_h_effective_rank"]["is_core"] == "false"

    pair_rows = _read_csv("pairwise_differences.csv")
    assert len(pair_rows) == 3 * 5
    for row in pair_rows:
        mine = data["pairwise_differences"][row["comparison"]][
            "metrics"][row["metric"]]
        assert float(row["raw_diff_second_minus_first"]) == pytest.approx(
            mine["raw_diff_second_minus_first"], abs=1e-15)
        assert float(row["improvement_direction_diff"]) == pytest.approx(
            mine["improvement_direction_diff"], abs=1e-15)
        assert int(row["improved_seeds"]) == mine["improved_seeds"]
        assert int(row["worsened_seeds"]) == mine["worsened_seeds"]
        assert int(row["tied_seeds"]) == mine["tied_seeds"]

    per_rows = _read_csv("per_seed_metrics.csv")
    assert len(per_rows) == 30
    seen = set()
    for row in per_rows:
        arm = row["arm"]
        seed = int(row["seed"])
        seen.add((arm, seed))
        fz_run = [r for r in frozen["arms"][arm]["runs"]
                  if int(r["seed"]) == seed][0]
        for key in CORE:
            assert float(row[key]) == pytest.approx(
                fz_run["metrics"][key], abs=1e-15)
        assert float(row["per_episode_pellets_ep0"]) == (
            fz_run["per_episode_pellets"][0])
        assert float(row["mean_distance_px_ep0"]) == pytest.approx(
            fz_run["mean_distance_per_episode"][0], abs=1e-15)
    assert seen == {(a, s) for a in ARMS for s in range(10)}


def test_seed0_episode0_reproduction_matches_frozen_exactly():
    traj = _load_json("seed0_episode0_trajectories.json")
    frozen = mf.load_and_verify_frozen(os.path.join(ROOT, mf.FROZEN_REL))
    assert traj["source"]["frozen_results_sha256"] == mf.FROZEN_SHA256
    assert traj["setup"]["seed"] == 0
    assert traj["setup"]["episode"] == 0
    assert traj["setup"]["plan_seed"] == 9000
    assert traj["setup"]["world_seed"] == 9000
    assert traj["setup"]["episode_length"] == 64
    assert traj["initial_state_identical_across_arms"] is True

    # Verify the stored initial state really is OrbyWorld(seed=9000).
    world = OrbyWorld(seed=9000)
    assert world.state_vector() == traj["initial_state_vector"]
    first_agent = traj["arms"]["baseline"]["episode0"]["initial_agent_xy"]
    first_pellet = traj["arms"]["baseline"]["episode0"]["initial_pellet_xy"]
    assert first_agent == pytest.approx([world.agent[0], world.agent[1]],
                                        abs=1e-12)
    assert first_pellet == pytest.approx([world.pellet[0], world.pellet[1]],
                                         abs=1e-12)

    for arm in ARMS:
        block = traj["arms"][arm]
        ep0 = block["episode0"]
        ver = block["verification_against_frozen_seed0"]
        fz_run = [r for r in frozen["arms"][arm]["runs"]
                  if int(r["seed"]) == 0][0]
        fz_metrics = fz_run["metrics"]

        assert ver["all_match"] is True
        assert ver["tolerance"] == 1e-12
        for key in ("pred_norm_mse",
                    "latent_value_cem_pellets_per_episode",
                    "latent_value_cem_mean_distance_px"):
            assert ver[key]["abs_diff"] == 0.0
            assert ver[key]["reproduced"] == pytest.approx(
                fz_metrics[key], abs=1e-15)
        assert ver["per_episode_pellets_max_abs_diff"] == 0.0
        assert ver["mean_distance_per_episode_max_abs_diff"] == 0.0
        assert ver["action_histogram_max_abs_diff"] == 0.0
        assert ver["value_head_final_mse"]["abs_diff"] == 0.0
        assert ver["episode0_pellets_per_episode"]["reproduced"] == (
            fz_run["per_episode_pellets"][0])
        assert ver["episode0_mean_distance_px"]["reproduced"] == pytest.approx(
            fz_run["mean_distance_per_episode"][0], abs=1e-15)

        assert ep0["pellets_per_episode"] == fz_run[
            "per_episode_pellets"][0] == 0.0
        assert ep0["mean_distance_px"] == pytest.approx(
            fz_run["mean_distance_per_episode"][0], abs=1e-15)
        assert len(ep0["trajectory_xy"]) == 65
        assert len(ep0["actions"]) == 64
        assert len(ep0["rewards"]) == 64
        assert len(ep0["cumulative_pellets"]) == 65
        assert len(ep0["distance_to_current_pellet_px"]) == 65
        assert ep0["cumulative_pellets"][0] == 0
        assert ep0["cumulative_pellets"][-1] == 0
        assert all(0 <= a < 5 for a in ep0["actions"])
        assert all(r == 0.0 for r in ep0["rewards"])
        assert ep0["eaten_pellets"] == []
        assert ep0["min_distance_to_pellet_px"] > 4.5
        # Same initial agent/pellet/balls across arms.
        assert ep0["initial_agent_xy"] == first_agent
        assert ep0["initial_pellet_xy"] == first_pellet

    # Descriptive differences on this fixed episode, from frozen data.
    d_base = traj["arms"]["baseline"]["episode0"]["mean_distance_px"]
    d_res = traj["arms"]["residual"]["episode0"]["mean_distance_px"]
    d_sadl = traj["arms"]["sadl_residual"]["episode0"][
        "mean_distance_px"]
    assert d_res > d_base > d_sadl


def test_trajectory_points_csv_matches_json():
    traj = _load_json("seed0_episode0_trajectories.json")
    rows = _read_csv("seed0_trajectory_points.csv")
    assert len(rows) == 3 * 65
    for arm in ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm]
        assert len(arm_rows) == 65
        ep0 = traj["arms"][arm]["episode0"]
        assert [int(r["step"]) for r in arm_rows] == list(range(65))
        for i in (0, 1, 32, 64):
            r = arm_rows[i]
            assert float(r["x"]) == pytest.approx(
                ep0["trajectory_xy"][i][0], abs=1e-12)
            assert float(r["y"]) == pytest.approx(
                ep0["trajectory_xy"][i][1], abs=1e-12)
            assert int(r["cumulative_pellets"]) == (
                ep0["cumulative_pellets"][i])
            assert float(r["distance_to_current_pellet_px"]) == pytest.approx(
                ep0["distance_to_current_pellet_px"][i], abs=1e-12)
            if i > 0:
                assert int(r["action_to_reach"]) == ep0["actions"][i - 1]
                assert float(r["reward_on_reach"]) == 0.0


def test_png_artifacts_exist_and_report_documents_result():
    for name, min_w, min_h in (
        ("three_arm_10seed_summary.png", 1800, 800),
        ("seed0_episode0_trajectories.png", 1800, 1200),
    ):
        path = os.path.join(VIS_DIR, name)
        assert os.path.getsize(path) > 50_000
        w, h = _png_size(path)
        assert w >= min_w and h >= min_h

    report_path = os.path.join(VIS_DIR, "report.md")
    with open(report_path, "r", encoding="utf-8") as f:
        text = f.read()
    for token in (
        "ARCHITECTURE_ONLY", mf.FROZEN_SHA256,
        "pred_norm_mse ↓", "latent_value_cem_pellets_per_episode ↑",
        "latent_value_cem_mean_distance_px ↓",
        "seed 0", "episode 0", "plan_seed 9000",
        "0.4875", "0.3958", "1.0266", "1.1119",
        "0.0", "三臂均未吃到 pellet",
    ):
        assert token in text
