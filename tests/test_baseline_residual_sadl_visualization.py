"""Tests for the frozen-v2 three-arm visualization artifacts.

These tests are read-only with respect to frozen v2 results and never
retrain any seed.  They verify:
  * frozen results.json still has the expected sha256;
  * 10-seed summary / pairwise CSVs and JSON are computed from frozen JSON
    with the right improvement-direction signs;
  * the fixed seed 0 / episode 0 figure and CSV remain unchanged and its
    trajectory records match the frozen seed 0 run exactly;
  * the pre-registered representative-case rule selects seed 0 / episode 1
    from frozen per-episode pellets, and its trajectory records match the
    frozen seed 0 run exactly (all 24 episodes + pred_norm_mse + ep0 + ep1),
    use an identical initial world across arms, and cover 0..64 steps;
  * all PNGs and the report exist and are valid, and the report documents
    the selection rule and the episode-0 / episode-1 distinction.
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
EP0_FROZEN_HASHES = {
    "seed0_episode0_trajectories.png":
        "046d9a2454ff4fefeb66df6712a99c4c94490566fafd4cf6447a2bca86ad5ea0",
    "seed0_trajectory_points.csv":
        "610039c1de152ad1a915b78636356c6f1d8be267905a7cc66dc8f1cb1f169aa6",
}
EP1_PELLETS = {"baseline": 1, "residual": 0, "sadl_residual": 2}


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
        ("seed0_episode1_trajectories.png", 1800, 1200),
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


def test_episode0_artifacts_remain_unchanged():
    # The fixed episode-0 figure and point CSV are byte-identical to the
    # previously committed files.  The JSON trajectory content is verified
    # semantically below; only source.reproduction_repo_head can change if
    # the full script is rerun at a different git HEAD.
    for name, expected in EP0_FROZEN_HASHES.items():
        assert _sha256(os.path.join(VIS_DIR, name)) == expected
    traj = _load_json("seed0_episode0_trajectories.json")
    assert traj["source"]["frozen_results_sha256"] == mf.FROZEN_SHA256
    assert traj["setup"]["episode"] == 0
    assert traj["initial_state_identical_across_arms"] is True


def test_representative_episode_selection_rule_from_frozen():
    frozen = mf.load_and_verify_frozen(os.path.join(ROOT, mf.FROZEN_REL))
    rule = mf.select_representative_episode(frozen)
    fz_sadl = [r for r in frozen["arms"]["sadl_residual"]["runs"]
               if int(r["seed"]) == 0][0]["per_episode_pellets"]
    assert [int(x) for x in fz_sadl] == rule[
        "sadl_residual_per_episode_pellets"]
    assert rule["nonzero_sadl_residual_pellets"] == [2, 1, 3, 1, 3, 2, 1, 1]
    assert rule["nonzero_sorted"] == [1, 1, 1, 1, 2, 2, 3, 3]
    # Exact median is 1.5; half-up rounding gives 2, the brief's value.
    assert rule["nonzero_median_exact"] == 1.5
    assert rule["nonzero_median_rounded_half_up"] == 2
    assert rule["brief_recorded_median"] == 2
    assert rule["target_value"] == 2
    assert rule["indices_with_sadl_equal_target"] == [1, 16]
    assert rule["indices_with_target_and_three_arms_distinct"] == [1]
    assert rule["selected_episode"] == 1
    assert rule["selected_episode_pellets_by_arm"] == EP1_PELLETS
    assert rule["tie_break"] == "smallest episode index"
    assert rule["not_cherry_picked"] is True

    # Frozen arm counts at index 16 are 0/0/2 (not pairwise distinct);
    # at index 1 they are 1/0/2 (selected).
    by_arm = {}
    for arm in ARMS:
        run = [r for r in frozen["arms"][arm]["runs"]
               if int(r["seed"]) == 0][0]
        by_arm[arm] = [int(x) for x in run["per_episode_pellets"]]
    assert [by_arm[a][16] for a in ARMS] == [0, 0, 2]
    assert [by_arm[a][1] for a in ARMS] == [1, 0, 2]

    traj = _load_json("seed0_episode1_trajectories.json")
    assert traj["selection_rule"] == rule


def test_seed0_episode1_reproduction_matches_frozen_exactly():
    traj = _load_json("seed0_episode1_trajectories.json")
    frozen = mf.load_and_verify_frozen(os.path.join(ROOT, mf.FROZEN_REL))
    assert traj["source"]["frozen_results_sha256"] == mf.FROZEN_SHA256
    assert traj["source"]["frozen_decision_verdict"] == "ARCHITECTURE_ONLY"
    assert traj["setup"]["seed"] == 0
    assert traj["setup"]["episode"] == 1
    assert traj["setup"]["plan_seed"] == 9000
    assert traj["setup"]["world_seed"] == 9001
    assert traj["setup"]["episode_length"] == 64
    assert traj["initial_state_identical_across_arms"] is True
    assert traj["selection_rule"]["selected_episode"] == 1

    # Verify the stored initial state really is OrbyWorld(seed=9001).
    world = OrbyWorld(seed=9001)
    assert world.state_vector() == traj["initial_state_vector"]
    first_agent = traj["arms"]["baseline"]["episode1"]["initial_agent_xy"]
    first_pellet = traj["arms"]["baseline"]["episode1"]["initial_pellet_xy"]
    assert first_agent == pytest.approx([world.agent[0], world.agent[1]],
                                        abs=1e-12)
    assert first_pellet == pytest.approx([world.pellet[0], world.pellet[1]],
                                         abs=1e-12)

    for arm in ARMS:
        block = traj["arms"][arm]
        ep1 = block["episode1"]
        ver = block["verification_against_frozen_seed0"]
        fz_run = [r for r in frozen["arms"][arm]["runs"]
                  if int(r["seed"]) == 0][0]
        fz_metrics = fz_run["metrics"]
        expected_pellets = float(EP1_PELLETS[arm])

        assert ver["all_match"] is True
        assert ver["tolerance"] == 1e-12
        for key in CORE:
            assert ver[key]["abs_diff"] == 0.0
            assert ver[key]["reproduced"] == pytest.approx(
                fz_metrics[key], abs=1e-15)
        assert ver["per_episode_pellets_max_abs_diff"] == 0.0
        assert ver["mean_distance_per_episode_max_abs_diff"] == 0.0
        assert ver["action_histogram_max_abs_diff"] == 0.0
        assert ver["value_head_final_mse"]["abs_diff"] == 0.0
        assert ver["episode1_pellets_per_episode"]["reproduced"] == (
            fz_run["per_episode_pellets"][1]) == expected_pellets
        assert ver["episode1_mean_distance_px"]["reproduced"] == (
            pytest.approx(fz_run["mean_distance_per_episode"][1],
                          abs=1e-15))

        assert ep1["episode_index"] == 1
        assert ep1["world_seed"] == 9001
        assert ep1["steps"] == 64
        assert ep1["pellets_per_episode"] == expected_pellets
        assert ep1["pellets_per_episode"] == fz_run[
            "per_episode_pellets"][1]
        assert ep1["mean_distance_px"] == pytest.approx(
            fz_run["mean_distance_per_episode"][1], abs=1e-15)

        assert len(ep1["trajectory_xy"]) == 65
        assert len(ep1["actions"]) == 64
        assert len(ep1["rewards"]) == 64
        assert len(ep1["cumulative_pellets"]) == 65
        assert len(ep1["distance_to_current_pellet_px"]) == 65
        assert all(0 <= a < 5 for a in ep1["actions"])
        assert all(r in (0.0, 1.0) for r in ep1["rewards"])
        assert sum(ep1["rewards"]) == expected_pellets
        cum = ep1["cumulative_pellets"]
        assert cum[0] == 0
        assert cum[-1] == int(expected_pellets)
        assert all(cum[i] >= cum[i - 1] for i in range(1, 65))
        for step in range(1, 65):
            assert cum[step] == cum[step - 1] + int(
                ep1["rewards"][step - 1] > 0.5)
        jump_steps = [step for step in range(1, 65)
                      if ep1["rewards"][step - 1] > 0.5]
        assert [rec["step"] for rec in ep1["eaten_pellets"]] == jump_steps
        assert len(ep1["eaten_pellets"]) == int(expected_pellets)
        eaten_steps = {rec["step"] for rec in ep1["eaten_pellets"]}
        for step in eaten_steps:
            matches = [p for p in ep1["pellet_positions"]
                       if p["eaten_step"] == step]
            assert len(matches) == 1
            rec = [r for r in ep1["eaten_pellets"]
                   if r["step"] == step][0]
            assert rec["x"] == pytest.approx(matches[0]["x"], abs=1e-12)
            assert rec["y"] == pytest.approx(matches[0]["y"], abs=1e-12)
        assert len(ep1["pellet_positions"]) == int(expected_pellets) + 1
        eaten_flags = [p["eaten"] for p in ep1["pellet_positions"]]
        assert eaten_flags == [True] * int(expected_pellets) + [False]
        assert ep1["min_distance_to_pellet_px"] == pytest.approx(
            min(ep1["distance_to_current_pellet_px"]), abs=1e-15)
        assert ep1["max_distance_to_pellet_px"] == pytest.approx(
            max(ep1["distance_to_current_pellet_px"]), abs=1e-15)

        # Same initial agent/pellet across arms.
        assert ep1["initial_agent_xy"] == first_agent
        assert ep1["initial_pellet_xy"] == first_pellet

    # Exact frozen seed-0 episode-1 values and expected ordering.
    md = {arm: traj["arms"][arm]["episode1"]["mean_distance_px"]
          for arm in ARMS}
    assert md["baseline"] == pytest.approx(15.295912029797698, abs=1e-12)
    assert md["residual"] == pytest.approx(20.302958530220543, abs=1e-12)
    assert md["sadl_residual"] == pytest.approx(14.752293556470558, abs=1e-12)
    assert md["sadl_residual"] < md["baseline"] < md["residual"]

    # The code selection rule and frozen seed-0 data select index 1.
    assert mf.select_representative_episode(frozen)[
        "selected_episode_pellets_by_arm"] == EP1_PELLETS


def test_seed0_episode1_csv_png_and_report():
    traj = _load_json("seed0_episode1_trajectories.json")
    rows = _read_csv("seed0_episode1_trajectory_points.csv")
    assert len(rows) == 3 * 65
    for arm in ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm]
        assert len(arm_rows) == 65
        ep1 = traj["arms"][arm]["episode1"]
        assert [int(r["step"]) for r in arm_rows] == list(range(65))
        for i, row in enumerate(arm_rows):
            assert float(row["x"]) == pytest.approx(
                ep1["trajectory_xy"][i][0], abs=1e-12)
            assert float(row["y"]) == pytest.approx(
                ep1["trajectory_xy"][i][1], abs=1e-12)
            assert int(row["cumulative_pellets"]) == (
                ep1["cumulative_pellets"][i])
            assert float(row["distance_to_current_pellet_px"]) == pytest.approx(
                ep1["distance_to_current_pellet_px"][i], abs=1e-12)
            if i > 0:
                assert int(row["action_to_reach"]) == ep1["actions"][i - 1]
                assert float(row["reward_on_reach"]) == pytest.approx(
                    ep1["rewards"][i - 1], abs=1e-15)
            else:
                assert row["action_to_reach"] == ""
                assert row["reward_on_reach"] == ""
        assert int(arm_rows[-1]["cumulative_pellets"]) == EP1_PELLETS[arm]

    path = os.path.join(VIS_DIR, "seed0_episode1_trajectories.png")
    assert os.path.getsize(path) > 50_000
    w, h = _png_size(path)
    assert (w, h) == (2950, 1863)

    report_path = os.path.join(VIS_DIR, "report.md")
    with open(report_path, "r", encoding="utf-8") as f:
        text = f.read()
    for token in (
        "seed0_episode1_trajectories.png",
        "rule-selected representative case",
        "episode 0 是固定首例",
        "episode 1 是按预先固定规则选出的代表例",
        "都不替代 10-seed 总览",
        "[2,1,3,1,3,2,1,1]",
        "1.5", "四舍五入",
        "baseline=1", "residual=0", "sadl_residual=2",
        "9001", "第 18、53 步",
        "15.295912029797698", "20.302958530220543",
        "14.752293556470558",
    ):
        assert token in text
