#!/usr/bin/env python3
"""Build read-only visualizations of the frozen v2 10-seed SADL trial.

Outputs into this directory (or --out-dir):
  * summary_table.csv, pairwise_differences.csv, per_seed_metrics.csv
  * visualization_data.json
  * seed0_episode0_trajectories.json, seed0_trajectory_points.csv
  * seed0_episode1_trajectories.json, seed0_episode1_trajectory_points.csv
  * three_arm_10seed_summary.png
  * seed0_episode0_trajectories.png
  * seed0_episode1_trajectories.png

The 10-seed tables and the overall mean +/- std figure are computed from
experiments/sadl_trial_v2/results.json (read-only; frozen sha256 checked).

Two seed 0 trajectory cases are supported, both reproducing the three arms
with the exact frozen v2 training / value-head / strict planning
configuration and recording reproduced metrics against the frozen seed-0
run (mismatches are recorded honestly, never hidden):
  * episode 0: fixed first episode (plan_seed=9000, world_seed=9000),
    not cherry-picked; all three arms eat 0 pellets.
  * episode 1: rule-selected representative case (plan_seed=9000,
    world_seed=9001): on seed 0's 24 episodes, select the smallest episode
    index where sadl_residual's frozen episode pellets equal the pre-fixed
    target value 2 (the brief's median; exact unrounded nonzero median is
    1.5, rounding half-up to 2) and all three arm counts are pairwise
    distinct -> episode 1 (baseline=1, residual=0, sadl_residual=2).

Run:
  python experiments/baseline_residual_sadl_visualization/make_figures.py
  # rebuild only one case:
  python experiments/baseline_residual_sadl_visualization/make_figures.py \
      --episode 1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

import latent_planning_eval as lpe  # noqa: E402
import sadl_v2_compare as v2  # noqa: E402
from tiny_jepa._orby import OrbyWorld, collect_episodes  # noqa: E402
from tiny_jepa.planning_latent import plan_latent_cem  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

FROZEN_REL = "experiments/sadl_trial_v2/results.json"
FROZEN_SHA256 = (
    "b0b1a20e28eb9baf2311cd2fa32538cfb966fb7d88d90bd9e80f305364cbcb05"
)
ARMS = ["baseline", "residual", "sadl_residual"]
ARM_COLORS = {
    "baseline": "#0072B2",       # Okabe-Ito blue
    "residual": "#E69F00",       # Okabe-Ito orange
    "sadl_residual": "#009E73",  # Okabe-Ito bluish green
}
ARM_DASHES = {
    "baseline": "-",
    "residual": (0, (5, 2)),
    "sadl_residual": (0, (2, 2)),
}
SEEDS = list(range(10))

CORE_METRICS = [
    {
        "key": "latent_value_cem_pellets_per_episode",
        "short": "pellets/episode",
        "symbol": "↑",
        "direction": "higher_is_better",
        "higher_is_better": True,
        "figure_title": "latent_value_cem_pellets_per_episode ↑",
        "y_label": "pellets / episode ↑",
    },
    {
        "key": "pred_norm_mse",
        "short": "pred_norm_mse",
        "symbol": "↓",
        "direction": "lower_is_better",
        "higher_is_better": False,
        "figure_title": "pred_norm_mse ↓",
        "y_label": "pred_norm_mse ↓",
    },
    {
        "key": "latent_value_cem_mean_distance_px",
        "short": "mean_distance_px",
        "symbol": "↓",
        "direction": "lower_is_better",
        "higher_is_better": False,
        "figure_title": "latent_value_cem_mean_distance_px ↓",
        "y_label": "mean distance to pellet (px) ↓",
    },
]
OPTIONAL_METRICS = [
    {
        "key": "value_imag1_corr",
        "short": "value_imag1_corr",
        "symbol": "↑",
        "direction": "higher_is_better",
        "higher_is_better": True,
    },
    {
        "key": "pred_h_effective_rank",
        "short": "pred_h_effective_rank",
        "symbol": "↑",
        "direction": "higher_is_better",
        "higher_is_better": True,
    },
]
PAIRWISE_PAIRS = [
    ("residual_minus_baseline", "baseline", "residual"),
    ("sadl_residual_minus_baseline", "baseline", "sadl_residual"),
    ("sadl_residual_minus_residual", "residual", "sadl_residual"),
]

# Frozen v2 fixed configuration (asserted against results.json).
EXPECTED_FROZEN_CONFIG = {
    "steps": 600,
    "batch": 128,
    "lr": 3e-4,
    "sigreg_m": 128,
    "rollout_steps": 0,
    "train_data": {"episodes": 64, "ep_len": 32, "seed": 12345,
                   "transitions": 2048},
    "heldout_data": {"episodes": 16, "ep_len": 32, "seed": 54321},
    "planning": {
        "episodes": 24, "ep_len": 64, "plan_seed": 9000,
        "planner": "latent_value_cem", "horizon": 4,
        "n_samples": 64, "n_elite": 16, "n_iters": 3,
        "uses_forbidden_shortcuts": False,
        "strict_view": "encode + nets['pred'] only",
    },
    "value_head": {
        "sigma": 8.0, "imagined_latents": 4000, "max_rollout": 5,
        "fit_steps": 1500, "hidden": 64, "lr": 1e-3, "seed": 0,
    },
}
MATCH_TOL = 1e-12


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def _clean_float(x) -> float:
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"non-finite value: {x!r}")
    return x


def load_and_verify_frozen(path: str) -> dict:
    actual_sha = sha256(path)
    if actual_sha != FROZEN_SHA256:
        raise SystemExit(
            f"frozen results sha256 mismatch: expected {FROZEN_SHA256}, "
            f"got {actual_sha} ({path})")
    with open(path, "r", encoding="utf-8") as f:
        result = json.load(f)
    if result.get("budget", {}).get("complete") is not True:
        raise SystemExit("frozen results are not complete")
    cfg = result["config"]
    if cfg.get("seeds") != SEEDS:
        raise SystemExit(f"unexpected frozen seeds: {cfg.get('seeds')}")
    for key, expected in EXPECTED_FROZEN_CONFIG.items():
        if key == "planning":
            for k, v in expected.items():
                if cfg["planning"].get(k) != v:
                    raise SystemExit(
                        f"frozen planning.{k} mismatch: {cfg['planning'].get(k)!r}"
                        f" != {v!r}")
        elif key == "value_head":
            for k, v in expected.items():
                if cfg["value_head"].get(k) != v:
                    raise SystemExit(
                        f"frozen value_head.{k} mismatch: "
                        f"{cfg['value_head'].get(k)!r} != {v!r}")
        else:
            if cfg.get(key) != expected:
                raise SystemExit(
                    f"frozen config.{key} mismatch: {cfg.get(key)!r} "
                    f"!= {expected!r}")
    if list(result["arms"].keys()) != ARMS:
        raise SystemExit(f"frozen arms mismatch: {list(result['arms'].keys())}")
    for arm in ARMS:
        block = result["arms"][arm]
        if block["config"]["train_kwargs"] != v2.TRIAL_ARMS[arm]:
            raise SystemExit(
                f"frozen train_kwargs mismatch for {arm}: "
                f"{block['config']['train_kwargs']!r} != "
                f"{v2.TRIAL_ARMS[arm]!r}")
        runs = block["runs"]
        if [int(r["seed"]) for r in runs] != SEEDS:
            raise SystemExit(f"frozen seeds mismatch for {arm}")
        if len(runs) != 10:
            raise SystemExit(f"expected 10 runs for {arm}, got {len(runs)}")
    return result


def _summarize_values(values):
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
        "values": [float(v) for v in arr],
    }


def compute_summary_data(frozen: dict) -> dict:
    metric_defs = CORE_METRICS + OPTIONAL_METRICS
    summary = {arm: {} for arm in ARMS}
    max_summary_diff = 0.0
    for arm in ARMS:
        runs = frozen["arms"][arm]["runs"]
        for m in metric_defs:
            key = m["key"]
            vals = [float(r["metrics"][key]) for r in runs]
            s = _summarize_values(vals)
            fz = frozen["arms"][arm]["summary"][key]
            diffs = [
                abs(s["mean"] - float(fz["mean"])),
                abs(s["std"] - float(fz["std"])),
                abs(s["n"] - int(fz["n"])),
            ]
            max_summary_diff = max(max_summary_diff, max(diffs))
            s["frozen_summary_mean"] = float(fz["mean"])
            s["frozen_summary_std"] = float(fz["std"])
            s["frozen_summary_n"] = int(fz["n"])
            s["max_abs_diff_vs_frozen_summary"] = float(max(diffs))
            summary[arm][key] = s

    pairwise = {}
    for label, first, second in PAIRWISE_PAIRS:
        entry = {
            "first_arm": first,
            "second_arm": second,
            "raw_definition": "second_arm - first_arm",
            "improvement_direction_definition":
                "positive means second_arm is better than first_arm given "
                "the metric direction",
            "metrics": {},
        }
        first_runs = {int(r["seed"]): r for r in frozen["arms"][first]["runs"]}
        second_runs = {int(r["seed"]): r for r in frozen["arms"][second]["runs"]}
        for m in metric_defs:
            key = m["key"]
            per_seed_raw = [
                float(second_runs[s]["metrics"][key]
                      - first_runs[s]["metrics"][key]) for s in SEEDS
            ]
            per_seed_imp = [
                d if m["higher_is_better"] else -d for d in per_seed_raw
            ]
            improved = int(sum(d > 1e-12 for d in per_seed_imp))
            worsened = int(sum(d < -1e-12 for d in per_seed_imp))
            tied = len(per_seed_imp) - improved - worsened
            first_mean = summary[first][key]["mean"]
            second_mean = summary[second][key]["mean"]
            raw_diff = second_mean - first_mean
            imp_diff = raw_diff if m["higher_is_better"] else -raw_diff
            entry["metrics"][key] = {
                "higher_is_better": bool(m["higher_is_better"]),
                "first_arm_mean": float(first_mean),
                "second_arm_mean": float(second_mean),
                "raw_diff_second_minus_first": float(raw_diff),
                "improvement_direction_diff": float(imp_diff),
                "per_seed_raw_diffs_second_minus_first": per_seed_raw,
                "per_seed_improvement_direction_diffs": per_seed_imp,
                "improved_seeds": improved,
                "worsened_seeds": worsened,
                "tied_seeds": tied,
                "n": len(SEEDS),
            }
        pairwise[label] = entry

    # Cross-check pairwise improvement diffs/counts against frozen paired_tests.
    frozen_refs = {
        ("residual_minus_baseline", "pred_norm_mse"):
            ("descriptive_baseline_vs_residual", "pred_norm_mse"),
        ("residual_minus_baseline", "latent_value_cem_pellets_per_episode"):
            ("descriptive_baseline_vs_residual",
             "latent_value_cem_pellets_per_episode"),
        ("sadl_residual_minus_baseline", "pred_norm_mse"):
            ("gate_A_pipeline", "pred_norm_mse"),
        ("sadl_residual_minus_baseline", "latent_value_cem_pellets_per_episode"):
            ("gate_A_pipeline", "latent_value_cem_pellets_per_episode"),
        ("sadl_residual_minus_residual", "pred_norm_mse"):
            ("gate_B_sadl_incremental", "pred_norm_mse"),
        ("sadl_residual_minus_residual", "latent_value_cem_pellets_per_episode"):
            ("gate_B_sadl_incremental", "latent_value_cem_pellets_per_episode"),
    }
    pair_check = {"checked": 0, "max_abs_diff": 0.0, "all_match": True}
    for (pair_label, metric_key), (gate_key, sub_key) in frozen_refs.items():
        mine = pairwise[pair_label]["metrics"][metric_key]
        fz = frozen["paired_tests"][gate_key][sub_key]
        checks = [
            abs(mine["improvement_direction_diff"]
                - float(fz["mean_difference_improvement"])),
            abs(mine["improved_seeds"] - int(fz["improved_seeds"])),
            abs(mine["worsened_seeds"] - int(fz["worsened_seeds"])),
            abs(mine["tied_seeds"] - int(fz["tied_seeds"])),
        ]
        pair_check["checked"] += 1
        pair_check["max_abs_diff"] = max(
            pair_check["max_abs_diff"], max(checks))
        if max(checks) > MATCH_TOL:
            pair_check["all_match"] = False
    pair_check["max_abs_diff"] = float(pair_check["max_abs_diff"])
    pair_check["max_abs_diff"] = float(pair_check["max_abs_diff"])
    pair_check["all_match"] = bool(pair_check["all_match"])

    data = {
        "experiment": "read-only visualization of frozen v2 three-arm SADL trial",
        "source": {
            "frozen_results_path": FROZEN_REL,
            "frozen_results_sha256": FROZEN_SHA256,
            "frozen_results_sha256_actual": sha256(
                os.path.join(ROOT, FROZEN_REL)),
            "recorded_git_commit": frozen.get("environment", {}).get(
                "git_commit"),
            "arms": ARMS,
            "seeds": SEEDS,
            "runs_per_arm": 10,
            "budget_complete": bool(frozen["budget"]["complete"]),
            "frozen_decision_verdict": frozen["decision"]["verdict"],
            "note": "frozen v2 pre-registered verdict is unchanged; this "
                    "directory only visualizes its frozen results",
        },
        "metric_definitions": {
            m["key"]: {
                "direction": m["direction"],
                "symbol": m["symbol"],
                "higher_is_better": bool(m["higher_is_better"]),
                "is_core": m in CORE_METRICS,
            }
            for m in metric_defs
        },
        "arm_colors": ARM_COLORS,
        "summary": summary,
        "pairwise_differences": pairwise,
        "summary_recompute_check": {
            "max_abs_diff_vs_frozen_summary": float(max_summary_diff),
            "all_match": bool(max_summary_diff <= MATCH_TOL),
        },
        "pairwise_vs_frozen_paired_tests_check": pair_check,
    }
    return data


def write_summary_csvs(data: dict, out_dir: str) -> None:
    summary_path = os.path.join(out_dir, "summary_table.csv")
    with open(summary_path, "w", encoding="utf-8", newline="") as f:
        fields = [
            "metric", "short", "direction", "symbol", "is_core",
            "baseline_mean", "baseline_std", "baseline_n",
            "residual_mean", "residual_std", "residual_n",
            "sadl_residual_mean", "sadl_residual_std", "sadl_residual_n",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        defs = data["metric_definitions"]
        for m in CORE_METRICS + OPTIONAL_METRICS:
            key = m["key"]
            row = {
                "metric": key,
                "short": m["short"],
                "direction": m["direction"],
                "symbol": m["symbol"],
                "is_core": "true" if m in CORE_METRICS else "false",
            }
            for arm in ARMS:
                s = data["summary"][arm][key]
                row[f"{arm}_mean"] = f"{s['mean']:.17g}"
                row[f"{arm}_std"] = f"{s['std']:.17g}"
                row[f"{arm}_n"] = s["n"]
            w.writerow(row)

    pair_path = os.path.join(out_dir, "pairwise_differences.csv")
    with open(pair_path, "w", encoding="utf-8", newline="") as f:
        fields = [
            "comparison", "first_arm", "second_arm", "metric", "direction",
            "higher_is_better", "first_arm_mean", "second_arm_mean",
            "raw_diff_second_minus_first", "improvement_direction_diff",
            "improved_seeds", "worsened_seeds", "tied_seeds", "n",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for label, _, _ in PAIRWISE_PAIRS:
            entry = data["pairwise_differences"][label]
            for m in CORE_METRICS + OPTIONAL_METRICS:
                key = m["key"]
                x = entry["metrics"][key]
                w.writerow({
                    "comparison": label,
                    "first_arm": entry["first_arm"],
                    "second_arm": entry["second_arm"],
                    "metric": key,
                    "direction": m["direction"],
                    "higher_is_better": (
                        "true" if x["higher_is_better"] else "false"),
                    "first_arm_mean": f"{x['first_arm_mean']:.17g}",
                    "second_arm_mean": f"{x['second_arm_mean']:.17g}",
                    "raw_diff_second_minus_first":
                        f"{x['raw_diff_second_minus_first']:.17g}",
                    "improvement_direction_diff":
                        f"{x['improvement_direction_diff']:.17g}",
                    "improved_seeds": x["improved_seeds"],
                    "worsened_seeds": x["worsened_seeds"],
                    "tied_seeds": x["tied_seeds"],
                    "n": x["n"],
                })

    frozen = load_and_verify_frozen(os.path.join(ROOT, FROZEN_REL))
    per_seed_path = os.path.join(out_dir, "per_seed_metrics.csv")
    with open(per_seed_path, "w", encoding="utf-8", newline="") as f:
        fields = (
            ["arm", "seed"]
            + [m["key"] for m in CORE_METRICS + OPTIONAL_METRICS]
            + ["per_episode_pellets_ep0", "mean_distance_px_ep0"]
        )
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for arm in ARMS:
            for run in frozen["arms"][arm]["runs"]:
                row = {"arm": arm, "seed": int(run["seed"])}
                for m in CORE_METRICS + OPTIONAL_METRICS:
                    row[m["key"]] = f"{run['metrics'][m['key']]:.17g}"
                row["per_episode_pellets_ep0"] = run[
                    "per_episode_pellets"][0]
                row["mean_distance_px_ep0"] = (
                    f"{run['mean_distance_per_episode'][0]:.17g}")
                w.writerow(row)


def select_representative_episode(frozen: dict, seed: int = 0) -> dict:
    """Apply the pre-registered deterministic representative-case rule.

    Rule (fixed before reading the result): on seed 0's 24 episodes, take
    sadl_residual's nonzero per-episode pellet rewards; use target value 2
    (the brief records their median as 2; the exact unrounded median of the
    8 values is 1.5, which rounds half-up to 2), and select the smallest
    episode index where sadl_residual == 2 and all three arms' pellet counts
    are pairwise distinct.
    """
    by_arm = {}
    for arm in ARMS:
        runs = [r for r in frozen["arms"][arm]["runs"]
                if int(r["seed"]) == int(seed)]
        if len(runs) != 1:
            raise ValueError(
                f"expected exactly one frozen run for {arm} seed {seed}")
        by_arm[arm] = [int(x) for x in runs[0]["per_episode_pellets"]]
    n_episodes = len(by_arm["sadl_residual"])
    if any(len(v) != n_episodes for v in by_arm.values()):
        raise ValueError("inconsistent per_episode_pellets lengths")

    sadl = by_arm["sadl_residual"]
    nonzero = [x for x in sadl if x != 0]
    if not nonzero:
        raise ValueError("sadl_residual has no nonzero episode pellets")
    ordered = sorted(nonzero)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        median_exact = float(ordered[mid])
    else:
        median_exact = (ordered[mid - 1] + ordered[mid]) / 2.0
    rounded_median = int(math.floor(median_exact + 0.5))
    target_value = 2  # pre-registered value from the task brief
    if target_value != rounded_median:
        raise ValueError(
            f"pre-registered target {target_value} != rounded median "
            f"{rounded_median} (exact {median_exact})")
    target_candidates = [i for i, v in enumerate(sadl)
                         if v == target_value]
    rule_matches = [
        i for i in target_candidates
        if len({by_arm[arm][i] for arm in ARMS}) == 3
    ]
    selected = int(rule_matches[0]) if rule_matches else None
    return {
        "rule_id":
            "seed0_sadl_nonzero_median_target_and_three_arms_distinct",
        "seed": int(seed),
        "description": (
            "On seed 0's 24 episodes, take sadl_residual's nonzero "
            "episode pellet rewards, use the pre-fixed target value 2 "
            "(the brief's recorded median; exact unrounded median of the "
            "8 nonzero values is 1.5, rounding half-up to 2), and select "
            "the smallest episode index where sadl_residual == 2 and "
            "all three arm pellet counts are pairwise distinct."
        ),
        "source": "frozen v2 results.json, seed 0 per_episode_pellets",
        "sadl_residual_per_episode_pellets": sadl,
        "nonzero_sadl_residual_pellets": nonzero,
        "nonzero_sorted": ordered,
        "nonzero_median_exact": median_exact,
        "nonzero_median_rounded_half_up": rounded_median,
        "brief_recorded_median": 2,
        "target_value": target_value,
        "indices_with_sadl_equal_target": target_candidates,
        "indices_with_target_and_three_arms_distinct": rule_matches,
        "selected_episode": selected,
        "selected_episode_pellets_by_arm": (
            {arm: by_arm[arm][selected] for arm in ARMS}
            if selected is not None else None
        ),
        "tie_break": "smallest episode index",
        "not_cherry_picked": True,
    }


def reproduce_planning_with_episode_trace(model, value_head,
                                          target_episode=0, n_episodes=24,
                                          ep_len=64, plan_seed=9000):
    """Mirror latent_planning_eval.evaluate_policy and record target_episode."""
    target_episode = int(target_episode)
    if not (0 <= target_episode < n_episodes):
        raise ValueError(
            f"target_episode {target_episode} out of range 0..{n_episodes-1}")
    view = lpe._PlanningModelView(model, allow_reward=False)
    pellets = []
    mean_dists = []
    actions_all = []
    target = None
    for ep_i in range(n_episodes):
        world = OrbyWorld(seed=plan_seed + ep_i)
        frame = world.render()
        is_target = (ep_i == target_episode)
        if is_target:
            init_state_vec = world.state_vector()
            init_agent = world.agent.copy()
            init_pellet = world.pellet.copy()
            init_balls = world.balls.copy()
            init_bvel = world.bvel.copy()
            traj = [world.agent.copy()]
            dists = [float(np.linalg.norm(world.agent - world.pellet))]
            target_actions = []
            target_rewards = []
            cumulative = [0]
            eaten_positions = []
            pellet_positions = [{
                "x": float(world.pellet[0]), "y": float(world.pellet[1]),
                "spawn_step": 0, "eaten_step": None, "eaten": False,
            }]
        eaten = 0
        dist_sum = 0.0
        for step in range(ep_len):
            def act_fn(fr, st, ep_idx=ep_i):
                return plan_latent_cem(
                    view, fr, value_head=value_head,
                    horizon=4, n_samples=64, n_elite=16, n_iters=3,
                    value_score_mode="sum", gamma=1.0,
                    seed=lpe._decision_seed(plan_seed, ep_idx, st))

            action = int(act_fn(frame, step))
            if not (0 <= action < 5):
                raise ValueError(f"invalid action {action}")
            actions_all.append(action)
            pre_pellet = world.pellet.copy() if is_target else None
            frame, reward = world.step(action)
            eaten += int(reward > 0.5)
            dist_sum += float(np.linalg.norm(world.agent - world.pellet))
            if is_target:
                target_actions.append(action)
                target_rewards.append(float(reward > 0.5))
                traj.append(world.agent.copy())
                dists.append(float(np.linalg.norm(world.agent - world.pellet)))
                cumulative.append(int(eaten))
                if reward > 0.5:
                    eaten_positions.append({
                        "x": float(pre_pellet[0]),
                        "y": float(pre_pellet[1]),
                        "step": int(step + 1),
                    })
                    for rec in reversed(pellet_positions):
                        if not rec["eaten"]:
                            rec["eaten"] = True
                            rec["eaten_step"] = int(step + 1)
                            break
                    pellet_positions.append({
                        "x": float(world.pellet[0]),
                        "y": float(world.pellet[1]),
                        "spawn_step": int(step + 1),
                        "eaten_step": None, "eaten": False,
                    })
        pellets.append(int(eaten))
        mean_dists.append(float(dist_sum / ep_len))
        if is_target:
            target = {
                "episode_index": target_episode,
                "world_seed": int(plan_seed + target_episode),
                "steps": int(ep_len),
                "initial_state_vector": init_state_vec,
                "initial_agent_xy": [float(init_agent[0]),
                                     float(init_agent[1])],
                "initial_pellet_xy": [float(init_pellet[0]),
                                      float(init_pellet[1])],
                "initial_balls_xy": init_balls.tolist(),
                "initial_balls_velocity": init_bvel.tolist(),
                "trajectory_xy": [[float(p[0]), float(p[1])] for p in traj],
                "actions": [int(a) for a in target_actions],
                "rewards": [float(r) for r in target_rewards],
                "cumulative_pellets": [int(c) for c in cumulative],
                "distance_to_current_pellet_px": [float(d) for d in dists],
                "eaten_pellets": eaten_positions,
                "pellet_positions": pellet_positions,
                "pellets_per_episode": float(pellets[target_episode]),
                "mean_distance_px": float(mean_dists[target_episode]),
                "min_distance_to_pellet_px": float(min(dists)),
                "max_distance_to_pellet_px": float(max(dists)),
            }
    hist = np.bincount(np.asarray(actions_all), minlength=5)
    hist = (hist / max(1, hist.sum())).astype(float)
    plan = {
        "pellets_per_episode": float(np.mean(pellets)),
        "mean_distance_px": float(np.mean(mean_dists)),
        "per_episode_pellets": pellets,
        "mean_distance_per_episode": mean_dists,
        "action_histogram": [float(x) for x in hist],
    }
    return plan, target


def reproduce_planning_with_episode0_trace(model, value_head,
                                           n_episodes=24, ep_len=64,
                                           plan_seed=9000):
    """Backward-compatible wrapper for the fixed episode 0 trace."""
    return reproduce_planning_with_episode_trace(
        model, value_head, target_episode=0, n_episodes=n_episodes,
        ep_len=ep_len, plan_seed=plan_seed)


def reproduce_seed0_case(frozen: dict, target_episode: int = 0) -> dict:
    target_episode = int(target_episode)
    selection_rule = None
    if target_episode == 1:
        selection_rule = select_representative_episode(frozen, seed=0)
        if selection_rule["selected_episode"] != 1:
            raise ValueError(
                "pre-registered rule did not select episode 1: "
                f"{selection_rule['selected_episode']}")
    elif target_episode != 0:
        raise ValueError(f"unsupported target_episode {target_episode}")

    ep_label = f"episode{target_episode}"
    plan_seed = 9000
    world_seed = int(plan_seed + target_episode)
    print("collecting fixed training/heldout data ...", flush=True)
    train_data = collect_episodes(64, 32, seed=12345)
    heldout = collect_episodes(16, 32, seed=54321)
    arms_out = {}
    init_vectors = []
    for arm in ARMS:
        kwargs = v2.TRIAL_ARMS[arm]
        print(f"--- reproducing seed 0 / episode {target_episode}: "
              f"{arm} {kwargs} ---", flush=True)
        t0 = time.time()
        hist = []
        model = train_on_data(
            train_data["frames"], train_data["actions"],
            train_data["shaped"],
            pellet_xy=train_data["pellet"],
            agent_xy=train_data["agentxy"],
            steps=600, batch=128, seed=0, log_every=0, sigreg_m=128,
            history=hist, **kwargs)
        t_train = time.time() - t0
        value_head, v_info = lpe.build_latent_value(
            model, train_data, sigma=8.0, n_imagined=4000, steps=1500,
            batch=128, lr=1e-3, seed=0, hidden=64)
        diag = lpe.latent_geometry_diagnostics(
            model, train_data, heldout, value_head,
            pred_samples=1024, pred_seed=777, sigma=8.0)
        pred_norm = float(diag["pred_mse_1step"]
                          / diag["copy_latent_mse_1step"])
        t_plan0 = time.time()
        plan, target_trace = reproduce_planning_with_episode_trace(
            model, value_head, target_episode=target_episode,
            n_episodes=24, ep_len=64, plan_seed=plan_seed)
        t_plan = time.time() - t_plan0

        frozen_run = [r for r in frozen["arms"][arm]["runs"]
                      if int(r["seed"]) == 0][0]
        fz_metrics = frozen_run["metrics"]
        fz_pe = frozen_run["per_episode_pellets"]
        fz_md = frozen_run["mean_distance_per_episode"]

        def metric_check(name, reproduced, frozen_value):
            diff = abs(float(reproduced) - float(frozen_value))
            return {
                "reproduced": float(reproduced),
                "frozen": float(frozen_value),
                "abs_diff": float(diff),
                "match": bool(diff <= MATCH_TOL),
            }

        ver = {
            "pred_norm_mse": metric_check(
                "pred_norm_mse", pred_norm, fz_metrics["pred_norm_mse"]),
            "latent_value_cem_pellets_per_episode": metric_check(
                "latent_value_cem_pellets_per_episode",
                plan["pellets_per_episode"],
                fz_metrics["latent_value_cem_pellets_per_episode"]),
            "latent_value_cem_mean_distance_px": metric_check(
                "latent_value_cem_mean_distance_px",
                plan["mean_distance_px"],
                fz_metrics["latent_value_cem_mean_distance_px"]),
            f"{ep_label}_pellets_per_episode": metric_check(
                f"{ep_label}_pellets_per_episode",
                plan["per_episode_pellets"][target_episode],
                fz_pe[target_episode]),
            f"{ep_label}_mean_distance_px": metric_check(
                f"{ep_label}_mean_distance_px",
                plan["mean_distance_per_episode"][target_episode],
                fz_md[target_episode]),
            "value_head_final_mse": metric_check(
                "value_head_final_mse", v_info["final_mse"],
                frozen_run["value_head_train"]["final_mse"]),
        }
        pe_diff = max(abs(float(a) - float(b))
                      for a, b in zip(plan["per_episode_pellets"], fz_pe))
        md_diff = max(abs(float(a) - float(b))
                      for a, b in zip(plan["mean_distance_per_episode"], fz_md))
        ah_diff = max(abs(float(a) - float(b))
                      for a, b in zip(plan["action_histogram"],
                                      frozen_run["action_histogram"]))
        ver["per_episode_pellets_max_abs_diff"] = float(pe_diff)
        ver["mean_distance_per_episode_max_abs_diff"] = float(md_diff)
        ver["action_histogram_max_abs_diff"] = float(ah_diff)
        ver["all_match"] = bool(
            all(v["match"] for v in ver.values() if isinstance(v, dict))
            and pe_diff <= MATCH_TOL and md_diff <= MATCH_TOL
            and ah_diff <= MATCH_TOL)
        ver["tolerance"] = MATCH_TOL
        ver["reproduced_full_24episode_metrics"] = {
            "pred_norm_mse": pred_norm,
            "latent_value_cem_pellets_per_episode":
                plan["pellets_per_episode"],
            "latent_value_cem_mean_distance_px": plan["mean_distance_px"],
            "value_head_final_mse": float(v_info["final_mse"]),
        }
        ver["frozen_seed0_metrics"] = {
            "pred_norm_mse": float(fz_metrics["pred_norm_mse"]),
            "latent_value_cem_pellets_per_episode":
                float(fz_metrics["latent_value_cem_pellets_per_episode"]),
            "latent_value_cem_mean_distance_px":
                float(fz_metrics["latent_value_cem_mean_distance_px"]),
        }
        arms_out[arm] = {
            "train_kwargs": kwargs,
            ep_label: target_trace,
            "verification_against_frozen_seed0": ver,
        }
        init_vectors.append(target_trace["initial_state_vector"])
        print(
            f"  {arm}: pred_norm={pred_norm:.10f} "
            f"pellets={plan['pellets_per_episode']:.10f} "
            f"dist={plan['mean_distance_px']:.10f} "
            f"{ep_label}_pellets={target_trace['pellets_per_episode']:.1f} "
            f"{ep_label}_dist={target_trace['mean_distance_px']:.6f} "
            f"all_match={ver['all_match']} "
            f"(train {t_train:.1f}s, plan {t_plan:.2f}s)",
            flush=True)

    first = init_vectors[0]
    identical = all(vec == first for vec in init_vectors[1:])
    # Also verify exact agent/pellet/balls coordinates match across arms.
    for key in ("initial_agent_xy", "initial_pellet_xy",
                "initial_balls_xy", "initial_balls_velocity"):
        vals = [arms_out[a][ep_label][key] for a in ARMS]
        identical = identical and all(v == vals[0] for v in vals[1:])
    if target_episode == 0:
        selection_text = ("fixed seed 0 / episode 0 / plan_seed=9000, "
                          "not cherry-picked")
    else:
        selection_text = (
            "rule-selected seed 0 / episode 1 / plan_seed=9000, "
            "pre-fixed rule: smallest episode index where sadl_residual "
            "== 2 and three arms are pairwise distinct; not cherry-picked")
    result = {
        "source": {
            "frozen_results_path": FROZEN_REL,
            "frozen_results_sha256": FROZEN_SHA256,
            "recorded_git_commit": frozen.get("environment", {}).get(
                "git_commit"),
            "reproduction_repo_head": git_commit(),
            "frozen_decision_verdict": frozen["decision"]["verdict"],
        },
        "setup": {
            "seed": 0,
            "episode": target_episode,
            "plan_seed": plan_seed,
            "world_seed": world_seed,
            "episode_length": 64,
            "planner": "latent_value_cem",
            "strict_view": "encode + nets['pred'] only",
            "horizon": 4,
            "n_samples": 64,
            "n_elite": 16,
            "n_iters": 3,
            "value_score_mode": "sum",
            "gamma": 1.0,
            "decision_seed_formula":
                "(plan_seed*100003 + episode*1009 + step) % (2^31-1)",
            "arms": ARMS,
            "arm_colors": ARM_COLORS,
            "training_config": "identical to frozen v2 (seeds 0-9 config; "
                              "seed=0 run reproduced)",
            "selection": selection_text,
            "reproduction_tolerance": MATCH_TOL,
        },
        "initial_state_identical_across_arms": bool(identical),
        "initial_state_vector": first,
        "arms": arms_out,
    }
    if target_episode == 1:
        result["selection_rule"] = selection_rule
    return result


def reproduce_seed0_episode0(frozen: dict) -> dict:
    """Backward-compatible wrapper for the fixed episode 0 reproduction."""
    return reproduce_seed0_case(frozen, target_episode=0)


def trajectory_artifact_paths(episode_index: int) -> dict:
    """Return the standardized artifact filenames for a seed-0 case."""
    episode_index = int(episode_index)
    if episode_index == 0:
        return {
            "json": "seed0_episode0_trajectories.json",
            "csv": "seed0_trajectory_points.csv",
            "png": "seed0_episode0_trajectories.png",
        }
    return {
        "json": f"seed0_episode{episode_index}_trajectories.json",
        "csv": f"seed0_episode{episode_index}_trajectory_points.csv",
        "png": f"seed0_episode{episode_index}_trajectories.png",
    }


def write_trajectory_json_and_csv(traj_data: dict, out_dir: str,
                                  episode_index: int | None = None) -> None:
    if episode_index is None:
        episode_index = int(traj_data["setup"]["episode"])
    episode_index = int(episode_index)
    ep_key = f"episode{episode_index}"
    names = trajectory_artifact_paths(episode_index)
    with open(os.path.join(out_dir, names["json"]),
              "w", encoding="utf-8") as f:
        json.dump(traj_data, f, indent=2, ensure_ascii=False)

    path = os.path.join(out_dir, names["csv"])
    with open(path, "w", encoding="utf-8", newline="") as f:
        fields = [
            "arm", "step", "x", "y", "action_to_reach", "reward_on_reach",
            "cumulative_pellets", "distance_to_current_pellet_px",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for arm in ARMS:
            ep = traj_data["arms"][arm][ep_key]
            xy = ep["trajectory_xy"]
            actions = ep["actions"]
            rewards = ep["rewards"]
            cum = ep["cumulative_pellets"]
            dist = ep["distance_to_current_pellet_px"]
            for step, (x, y) in enumerate(xy):
                w.writerow({
                    "arm": arm,
                    "step": step,
                    "x": f"{x:.17g}",
                    "y": f"{y:.17g}",
                    "action_to_reach": "" if step == 0 else actions[step - 1],
                    "reward_on_reach": "" if step == 0 else (
                        f"{rewards[step - 1]:.17g}"),
                    "cumulative_pellets": cum[step],
                    "distance_to_current_pellet_px":
                        f"{dist[step]:.17g}",
                })


def _style_axes(ax):
    ax.set_facecolor("#FCFCFC")
    ax.grid(True, color="#E4E4E4", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#777777")
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors="#333333", labelsize=8)


def make_summary_figure(data: dict, out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.3), dpi=200)
    for ax, m in zip(axes, CORE_METRICS):
        key = m["key"]
        x = np.arange(len(ARMS))
        means = [data["summary"][arm][key]["mean"] for arm in ARMS]
        stds = [data["summary"][arm][key]["std"] for arm in ARMS]
        colors = [ARM_COLORS[arm] for arm in ARMS]
        ax.bar(
            x, means, width=0.62, color=colors, edgecolor="#333333",
            linewidth=0.7, zorder=2,
            yerr=stds, capsize=4,
            error_kw={"ecolor": "#222222", "elinewidth": 1.2,
                      "capthick": 1.1, "zorder": 4})
        jitter = np.linspace(-0.16, 0.16, 10)
        for xi, arm in zip(x, ARMS):
            vals = data["summary"][arm][key]["values"]
            ax.scatter(
                xi + jitter, vals, s=15, facecolors="white",
                edgecolors="#222222", linewidths=0.7, zorder=6, alpha=0.95)
        top = max(mn + sd for mn, sd in zip(means, stds))
        top = max(top, 0.0)
        if top <= 0:
            top = 1.0
        ymax = top * 1.30
        ax.set_ylim(0.0, ymax)
        for xi, mn, sd in zip(x, means, stds):
            ax.text(
                xi, mn + sd + ymax * 0.035,
                f"{mn:.4f}\n±{sd:.4f}", ha="center", va="bottom",
                fontsize=7.6, color="#222222", linespacing=1.15, zorder=7)
        ax.set_xticks(x)
        ax.set_xticklabels(ARMS, fontsize=8.5)
        ax.set_ylabel(m["y_label"], fontsize=9)
        ax.set_title(m["figure_title"], fontsize=10, pad=8)
        direction_note = "higher is better" if m["higher_is_better"] \
            else "lower is better"
        ax.text(
            0.015, 0.975, direction_note, transform=ax.transAxes,
            ha="left", va="top", fontsize=7.6, color="#666666", zorder=8)
        _style_axes(ax)
    fig.suptitle(
        "Frozen v2 10-seed comparison: baseline vs residual vs sadl_residual",
        fontsize=14.5, fontweight="bold", y=0.995)
    fig.text(
        0.5, 0.925,
        "Bars: mean ± sample std (n=10 seeds, seeds 0–9); open dots: "
        "individual seeds. Fixed arm colors.",
        ha="center", fontsize=9.2, color="#444444")
    fig.text(
        0.5, 0.018,
        f"Source (read-only): {FROZEN_REL} | sha256 "
        f"{FROZEN_SHA256[:16]}… | frozen verdict unchanged: "
        f"{data['source']['frozen_decision_verdict']}",
        ha="center", fontsize=7.6, color="#666666")
    fig.tight_layout(rect=(0.01, 0.045, 0.99, 0.895), w_pad=2.2)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_trajectory_figure(traj_data: dict, out_path: str,
                           episode_index: int | None = None) -> None:
    if episode_index is None:
        episode_index = int(traj_data["setup"]["episode"])
    episode_index = int(episode_index)
    ep_key = f"episode{episode_index}"
    plan_seed = int(traj_data["setup"]["plan_seed"])
    world_seed = int(traj_data["setup"]["world_seed"])
    ep_len = int(traj_data["setup"]["episode_length"])

    fig = plt.figure(figsize=(15.2, 9.4), dpi=200)
    gs = fig.add_gridspec(
        2, 3, height_ratios=[3.55, 1.25], hspace=0.34, wspace=0.16,
        left=0.055, right=0.985, top=0.82, bottom=0.075)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ax_cum = fig.add_subplot(gs[1, :])

    for ax, arm in zip(axes, ARMS):
        ep = traj_data["arms"][arm][ep_key]
        color = ARM_COLORS[arm]
        xy = np.asarray(ep["trajectory_xy"], dtype=float)
        ax.set_facecolor("#FCFCFC")
        ax.grid(True, color="#E7E7E7", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        # eat-radius circle around each pellet position
        for rec in ep["pellet_positions"]:
            ax.add_patch(Circle(
                (rec["x"], rec["y"]), 4.5, fill=False, edgecolor="#8A8A8A",
                linestyle=(0, (3, 2)), linewidth=0.85, zorder=1))
        ax.plot(
            xy[:, 0], xy[:, 1], color=color, linewidth=2.0, alpha=0.95,
            zorder=3, solid_capstyle="round")
        # Mark quarter-step dots lightly to show elapsed steps along path.
        ax.scatter(
            xy[8::8, 0], xy[8::8, 1], s=9, color=color, alpha=0.55,
            zorder=4, linewidths=0)
        # Pellet positions, eaten pellets, start and end.
        for rec in ep["pellet_positions"]:
            ax.scatter(
                [rec["x"]], [rec["y"]], s=115, marker="o",
                facecolor="#F0E442", edgecolor="#222222", linewidths=1.15,
                zorder=8)
        for rec in ep["eaten_pellets"]:
            ax.scatter(
                [rec["x"]], [rec["y"]], s=135, marker="X",
                color="#D55E00", edgecolor="#222222", linewidths=0.7,
                zorder=9)
            if episode_index != 0:
                ax.annotate(
                    f"eaten step {rec['step']}",
                    xy=(rec["x"], rec["y"]), xytext=(5, -9),
                    textcoords="offset points", fontsize=6.6,
                    color="#8A2A00", zorder=12,
                    bbox={"boxstyle": "round,pad=0.14",
                          "facecolor": "white", "edgecolor": "none",
                          "alpha": 0.78})
        x0, y0 = xy[0]
        x1, y1 = xy[-1]
        ax.scatter(
            [x0], [y0], s=230, marker="*", color=color, edgecolor="black",
            linewidths=0.8, zorder=10)
        ax.scatter(
            [x1], [y1], s=78, marker="s", color=color, edgecolor="black",
            linewidths=0.9, zorder=10)
        # Direct labels near start/end with clipping off handled by bounds.
        ax.annotate(
            "start", xy=(x0, y0), xytext=(6, 5), textcoords="offset points",
            fontsize=7.2, color="#333333", zorder=11)
        ax.annotate(
            "end", xy=(x1, y1), xytext=(-6, 5), textcoords="offset points",
            fontsize=7.2, color="#333333", ha="right", zorder=11)
        ax.set_xlim(0, 32)
        ax.set_ylim(32, 0)  # y down to match the 32x32 world canvas
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([0, 8, 16, 24, 32])
        ax.set_yticks([0, 8, 16, 24, 32])
        ax.tick_params(labelsize=7.5, colors="#444444")
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_color("#666666")
            ax.spines[side].set_linewidth(0.8)
        eaten_n = len(ep["eaten_pellets"])
        pellets_ep = ep["pellets_per_episode"]
        ax.set_title(
            f"{arm}  |  pellets/episode ↑ = {pellets_ep:.3f}",
            fontsize=10.5, fontweight="bold", pad=21)
        ax.text(
            0.5, 1.015,
            f"ep{episode_index} mean dist ↓ {ep['mean_distance_px']:.2f} px | "
            f"min dist {ep['min_distance_to_pellet_px']:.2f} px | "
            f"eaten {eaten_n}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=8,
            color="#555555")
        if eaten_n == 0:
            ax.text(
                0.5, 0.025,
                f"No pellet eaten in ep{episode_index} "
                "(initial pellet uneaten)",
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.8, color="#555555",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white",
                      "edgecolor": "#DDDDDD", "alpha": 0.9})

    # Shared marker legend.
    handles = [
        Line2D([0], [0], color="#555555", lw=2, label="agent trajectory"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#888888",
               markeredgecolor="black", markersize=12, label="agent start"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#888888",
               markeredgecolor="black", markersize=7,
               label=f"agent end (step {ep_len})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#F0E442",
               markeredgecolor="black", markersize=9, label="pellet position"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="#D55E00",
               markeredgecolor="black", markersize=9, label="eaten pellet"),
        Line2D([0], [0], color="#8A8A8A", lw=0.9, linestyle=(0, (3, 2)),
               label="eat radius 4.5 px"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.905),
        ncol=6, frameon=False, fontsize=8.2, handletextpad=0.45,
        columnspacing=1.2)

    # Cumulative pellets curve (0-64 steps).
    all_zero = all(
        traj_data["arms"][arm][ep_key]["pellets_per_episode"] == 0
        for arm in ARMS)
    for arm in ARMS:
        ep = traj_data["arms"][arm][ep_key]
        cum = ep["cumulative_pellets"]
        ax_cum.plot(
            np.arange(len(cum)), cum, color=ARM_COLORS[arm], linewidth=2.2,
            linestyle=ARM_DASHES[arm], label=arm, zorder=3)
        if not all_zero:
            jumps = [i for i in range(1, len(cum))
                     if int(cum[i]) > int(cum[i - 1])]
            if jumps:
                ax_cum.scatter(
                    jumps, [cum[i] for i in jumps], s=42,
                    color=ARM_COLORS[arm], edgecolor="#222222",
                    linewidths=0.6, zorder=5)
    ax_cum.set_xlim(0, 64)
    ax_cum.set_xticks(np.arange(0, 65, 8))
    if all_zero:
        ax_cum.set_ylim(-0.15, 1.15)
        ax_cum.set_yticks([0, 1])
        ax_cum.text(
            32, 0.56,
            "All three arms overlap at 0 cumulative pellets: "
            f"episode {episode_index} has 0 pellets eaten in every arm.",
            ha="center", va="center", fontsize=8.6, color="#444444",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white",
                  "edgecolor": "#DDDDDD", "alpha": 0.95})
    else:
        max_cum = max(
            int(traj_data["arms"][arm][ep_key]["cumulative_pellets"][-1])
            for arm in ARMS)
        ax_cum.set_ylim(-0.15, max(1.0, max_cum + 0.35))
        ax_cum.set_yticks(np.arange(0, max(1, max_cum) + 1))
    ax_cum.set_xlabel("step", fontsize=9)
    ax_cum.set_ylabel("cumulative pellets ↑", fontsize=9)
    ax_cum.set_title(
        f"Cumulative pellets over 0–64 steps (seed 0 / episode "
        f"{episode_index}, plan_seed={plan_seed})", fontsize=10, pad=6)
    ax_cum.legend(
        loc="upper left", bbox_to_anchor=(0.006, 0.985), ncol=3,
        frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=8)
    _style_axes(ax_cum)
    ax_cum.tick_params(labelsize=8)
    ax_cum.spines["left"].set_visible(True)
    ax_cum.spines["bottom"].set_visible(True)

    if episode_index == 0:
        case_title = ("Seed 0 / Episode 0 trajectories — fixed case "
                      "(not cherry-picked), identical initial world for "
                      "all three arms")
    else:
        case_title = (f"Seed 0 / Episode {episode_index} trajectories — "
                      "rule-selected representative case, identical "
                      "initial world for all three arms")
    fig.suptitle(
        case_title,
        fontsize=13.8, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.945,
        f"{ep_len} steps; world seed = plan_seed + episode = {world_seed}; "
        "strict latent_value_cem (horizon=4, samples=64, elite=16, iters=3); "
        "y-axis increases downward as in the 32×32 world canvas.",
        ha="center", fontsize=8.5, color="#555555")
    # Verification footer.
    any_bad = [
        arm for arm in ARMS
        if not traj_data["arms"][arm]["verification_against_frozen_seed0"][
            "all_match"]
    ]
    if any_bad:
        ver_note = "WARNING: reproduction mismatch for " + ", ".join(any_bad)
    else:
        ver_note = ("Reproduced seed-0 run matches frozen v2 results "
                    "(all 24 episodes + pred_norm_mse; max abs diff ≤ 1e-12)")
    fig.text(
        0.5, 0.018,
        f"Source: {FROZEN_REL} | {ver_note}",
        ha="center", fontsize=7.6,
        color="#B22222" if any_bad else "#666666")
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", default=SCRIPT_DIR)
    parser.add_argument(
        "--skip-reproduce", action="store_true",
        help="only rebuild the 10-seed summary tables/figure and trajectory "
             "figures from existing trajectory JSON(s); no retraining")
    parser.add_argument(
        "--episode", choices=["0", "1", "all"], default="all",
        help="seed-0 trajectory case(s) to build: fixed episode 0, "
             "rule-selected representative episode 1, or all (default)")
    args = parser.parse_args(argv)

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    frozen_path = os.path.join(ROOT, FROZEN_REL)
    print("verifying frozen v2 results ...", flush=True)
    frozen = load_and_verify_frozen(frozen_path)
    print("frozen sha256 ok:", FROZEN_SHA256, flush=True)

    data = compute_summary_data(frozen)
    if not data["summary_recompute_check"]["all_match"]:
        print("WARNING: recomputed summary differs from frozen summary",
              flush=True)
    if not data["pairwise_vs_frozen_paired_tests_check"]["all_match"]:
        print("WARNING: pairwise check differs from frozen paired_tests",
              flush=True)
    with open(os.path.join(out_dir, "visualization_data.json"),
              "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    write_summary_csvs(data, out_dir)
    make_summary_figure(
        data, os.path.join(out_dir, "three_arm_10seed_summary.png"))

    targets = [0, 1] if args.episode == "all" else [int(args.episode)]
    traj_by_episode = {}
    for target in targets:
        names = trajectory_artifact_paths(target)
        traj_path = os.path.join(out_dir, names["json"])
        if args.skip_reproduce:
            if not os.path.exists(traj_path):
                raise SystemExit(
                    f"--skip-reproduce needs existing {names['json']}")
            with open(traj_path, "r", encoding="utf-8") as f:
                traj_data = json.load(f)
        else:
            traj_data = reproduce_seed0_case(frozen, target_episode=target)
            write_trajectory_json_and_csv(traj_data, out_dir,
                                          episode_index=target)
        traj_by_episode[target] = traj_data
        make_trajectory_figure(
            traj_data, os.path.join(out_dir, names["png"]),
            episode_index=target)

    print("\n=== 10-seed core summary (mean +/- sample std) ===")
    for m in CORE_METRICS:
        key = m["key"]
        print(f"{key} {m['symbol']} ({m['direction']})")
        for arm in ARMS:
            s = data["summary"][arm][key]
            print(f"  {arm:14s} {s['mean']:.6f} +/- {s['std']:.6f} "
                  f"(n={s['n']})")
    print("\n=== pairwise improvement-direction differences ===")
    for label, _, _ in PAIRWISE_PAIRS:
        entry = data["pairwise_differences"][label]
        print(f"{label}:")
        for m in CORE_METRICS:
            x = entry["metrics"][m["key"]]
            print(f"  {m['key']:42s} raw={x['raw_diff_second_minus_first']:+.6f} "
                  f"improvement={x['improvement_direction_diff']:+.6f} "
                  f"seeds +{x['improved_seeds']}/-{x['worsened_seeds']}/"
                  f"={x['tied_seeds']}")
    for target in sorted(traj_by_episode):
        traj_data = traj_by_episode[target]
        ep_key = f"episode{target}"
        print(f"\n=== seed 0 / episode {target} reproduction checks ===")
        if target == 1:
            rule = traj_data["selection_rule"]
            print("selection rule: nonzero sadl_residual =",
                  rule["nonzero_sadl_residual_pellets"],
                  "exact median =", rule["nonzero_median_exact"],
                  "rounded/target =", rule["target_value"],
                  "indices sadl==target =",
                  rule["indices_with_sadl_equal_target"],
                  "selected episode =", rule["selected_episode"],
                  "pellets by arm =",
                  rule["selected_episode_pellets_by_arm"])
        for arm in ARMS:
            ep = traj_data["arms"][arm][ep_key]
            ver = traj_data["arms"][arm]["verification_against_frozen_seed0"]
            print(f"{arm}: pellets_ep{target}={ep['pellets_per_episode']} "
                  f"mean_distance_ep{target}={ep['mean_distance_px']:.10f} "
                  f"eaten_positions={len(ep['eaten_pellets'])} "
                  f"all_match={ver['all_match']} "
                  f"pred_norm_diff={ver['pred_norm_mse']['abs_diff']:.3g} "
                  f"per_episode_max_diff="
                  f"{ver['per_episode_pellets_max_abs_diff']:.3g}")
        print("initial_state_identical_across_arms:",
              traj_data["initial_state_identical_across_arms"])
    print("\nwrote outputs to", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
