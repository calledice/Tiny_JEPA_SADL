"""User-requested training-budget comparison on fresh seeds 130-132.

NOT the frozen v2 pre-registered verdict.  This script implements the
user-specified budget check (see experiments/sadl_budget_compare/protocol.md):

  * Arms (only two, fixed order): residual, sadl_residual -- identical
    training kwargs to the frozen v2 trial (examples/sadl_v2_compare.py).
  * Fresh seeds: 130, 131, 132 (no overlap with formal seeds 0-9, screening
    100-126, or recheck seeds 127-129).
  * Training budgets (steps): 600, 1200, 2400; 2 arms x 3 seeds x 3 budgets
    = 18 formal runs.  Every other v2 setting is held fixed: batch 128,
    lr 3e-4, same train/held-out/pred/value-head seeds, value head, and
    strict latent-value CEM planning (24 episodes x 64 steps, horizon=4,
    n_samples=64, n_elite=16, n_iters=3, allow_reward=False).
  * Primary descriptive criterion ONLY: mean latent_value_cem_pellets_per_
    episode ↑ of sadl_residual vs residual at each training budget, and the
    600 -> 1200 -> 2400 trend of each arm's mean.  No 0.75 floor, no p-value
    threshold, no per-seed-count threshold.
  * pred_norm_mse ↓ (= pred_mse_1step / copy_latent_mse_1step, <1 means the
    predictor beats the copy baseline), pred_mse_1step ↓ and
    copy_latent_mse_1step ↓ are diagnostics only and never gate anything.
  * Wall-clock cap: 2400 s for the formal run; any technical failure or
    timeout stops the batch immediately and records INCOMPLETE honestly.
  * Health check (--healthcheck): seed 130, arm sadl_residual, steps 1200
    and 2400, 2 runs, written to a separate output (default
    experiments/sadl_budget_compare/healthcheck.json).  Health-check runs
    are NOT merged into the formal 18 runs; the formal run reruns all 18.

Run (pure numpy):

    # 1) minimal health check before the full batch
    /c/ProgramData/miniforge3/python examples/sadl_budget_compare.py \
        --healthcheck \
        --out experiments/sadl_budget_compare/healthcheck.json \
        2>&1 | tee experiments/sadl_budget_compare/healthcheck.log

    # 2) formal 18-run batch (only after health check passed)
    /c/ProgramData/miniforge3/python examples/sadl_budget_compare.py \
        --out experiments/sadl_budget_compare/results.json \
        2>&1 | tee experiments/sadl_budget_compare/run.log
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import latent_planning_eval as lpe  # noqa: E402
import sadl_planning_recheck as rk  # noqa: E402
import sadl_v2_compare as v2  # noqa: E402
from tiny_jepa._orby import collect_episodes  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

SEEDS = [130, 131, 132]
ARMS = ["residual", "sadl_residual"]
TRAINING_BUDGETS = [600, 1200, 2400]
TRIAL_ARMS = {
    "residual": {"pred_residual": True},
    "sadl_residual": {
        "pred_residual": True,
        "pred_sigreg_weight": 0.03,
        "pred_sadl_weight": 0.01,
        "pred_sadl_site": "residual",
    },
}

PROTOCOL_REL = "experiments/sadl_budget_compare/protocol.md"
RESULTS_REL = "experiments/sadl_budget_compare/results.json"
HEALTHCHECK_REL = "experiments/sadl_budget_compare/healthcheck.json"
HEALTHCHECK_SEED = 130
HEALTHCHECK_ARM = "sadl_residual"
HEALTHCHECK_STEPS = [1200, 2400]

METRIC_PLAN = "latent_value_cem_pellets_per_episode"
METRIC_PRED = "pred_norm_mse"
METRIC_PRED_RAW = "pred_mse_1step"
METRIC_COPY_RAW = "copy_latent_mse_1step"
METRIC_DIST = "latent_value_cem_mean_distance_px"
TIE_TOL = 1e-12

# Fixed v2 configuration, copied verbatim from the frozen v2 trial /
# examples/sadl_planning_recheck.py.  Only ``steps`` varies (TRAINING_BUDGETS).
FIXED_CONFIG = {
    "batch": 128,
    "lr": 3e-4,
    "sigreg_m": 128,
    "rollout_steps": 0,
    "train_episodes": 64,
    "train_ep_len": 32,
    "train_seed": 12345,
    "eval_episodes": 16,
    "eval_ep_len": 32,
    "eval_seed": 54321,
    "plan_episodes": 24,
    "plan_ep_len": 64,
    "plan_seed": 9000,
    "pred_samples": 1024,
    "pred_seed": 777,
    "value_sigma": 8.0,
    "value_imagined": 4000,
    "value_steps": 1500,
    "value_hidden": 64,
    "value_lr": 1e-3,
    "value_seed": 0,
    "max_seconds": 2400.0,
}

# Frozen artifacts that must stay byte-identical across this run.
FROZEN_HASHES = dict(rk.FROZEN_HASHES)
_sha = rk._sha
_integrity_snapshot = rk._integrity_snapshot
_compare = rk._compare

REQUIRED_HEALTH_METRICS = (
    METRIC_PRED_RAW,
    METRIC_COPY_RAW,
    METRIC_PRED,
    METRIC_PLAN,
    METRIC_DIST,
    "action_explained_latent_variance_fraction",
    "predictor_action_to_state_variance_ratio",
    "value_real_corr",
    "value_imag1_corr",
)


def _run_one(cfg, train_data, heldout, arm, seed, steps):
    """Train one model at one budget and run all fixed diagnostics/planning."""
    kwargs = TRIAL_ARMS[arm]
    t0 = time.time()
    hist = []
    model = train_on_data(
        train_data["frames"], train_data["actions"], train_data["shaped"],
        pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
        steps=steps, batch=cfg["batch"], seed=seed,
        log_every=0, sigreg_m=cfg["sigreg_m"], history=hist, **kwargs)
    t_train = time.time() - t0
    params = v2._param_count(model)

    t1 = time.time()
    value_head, v_info = lpe.build_latent_value(
        model, train_data, sigma=cfg["value_sigma"],
        n_imagined=cfg["value_imagined"], steps=cfg["value_steps"],
        batch=cfg["batch"], lr=cfg["value_lr"], seed=cfg["value_seed"],
        hidden=cfg["value_hidden"])
    t_value = time.time() - t1

    t2 = time.time()
    diag = lpe.latent_geometry_diagnostics(
        model, train_data, heldout, value_head,
        pred_samples=cfg["pred_samples"], pred_seed=cfg["pred_seed"],
        sigma=cfg["value_sigma"])
    rep = v2._representation_diagnostics(
        model, heldout, cfg["pred_samples"], cfg["pred_seed"])
    t_diag = time.time() - t2
    pred_mse = float(diag[METRIC_PRED_RAW])
    copy_mse = float(diag[METRIC_COPY_RAW])
    pred_norm = float(pred_mse / copy_mse)

    t3 = time.time()
    plan = v2._evaluate_planning(
        model, value_head, cfg["plan_episodes"], cfg["plan_ep_len"],
        cfg["plan_seed"])
    t_plan = time.time() - t3

    metrics = {
        METRIC_PRED_RAW: pred_mse,
        METRIC_COPY_RAW: copy_mse,
        METRIC_PRED: pred_norm,
        METRIC_PLAN: float(plan["pellets_per_episode"]),
        METRIC_DIST: float(plan["mean_distance_px"]),
        "action_explained_latent_variance_fraction": float(
            diag["action_explained_latent_variance_fraction"]),
        "predictor_action_to_state_variance_ratio": float(
            diag["predictor_action_to_state_variance_ratio"]),
        "value_real_corr": float(diag["value_real_corr"]),
        "value_imag1_corr": float(diag["value_imag1_corr"]),
    }
    metrics.update(rep)

    return {
        "seed": seed,
        "steps": steps,
        "param_count": params,
        "train_seconds": t_train,
        "value_head_seconds": t_value,
        "diagnostics_seconds": t_diag,
        "plan_seconds": t_plan,
        "total_seconds": t_train + t_value + t_diag + t_plan,
        "value_head_train": v_info,
        "diagnostics": diag,
        "representation_diagnostics": rep,
        "metrics": metrics,
        "per_episode_pellets": plan["per_episode_pellets"],
        "mean_distance_per_episode": plan["mean_distance_per_episode"],
        "action_histogram": plan["action_histogram"],
        "train_history_summary": v2._summarize_history(hist),
    }


def _active_scope(mode):
    if mode == "healthcheck":
        return list(HEALTHCHECK_STEPS), [HEALTHCHECK_ARM]
    return list(TRAINING_BUDGETS), list(ARMS)


def _expected_seeds(mode):
    return [HEALTHCHECK_SEED] if mode == "healthcheck" else list(SEEDS)


def _runs_for(result, steps, arm):
    br = (result.get("budget_results") or {}).get(str(steps), {})
    runs = ((br.get("arms") or {}).get(arm) or {}).get("runs", [])
    return runs if isinstance(runs, list) else []


def _aligned(result, steps, arm):
    runs = _runs_for(result, steps, arm)
    return (
        [int(r.get("seed", -1)) for r in runs] == _expected_seeds(
            result.get("mode", "formal"))
        and all(
            isinstance(r.get("metrics"), dict)
            and METRIC_PLAN in r["metrics"]
            and METRIC_PRED in r["metrics"]
            and METRIC_PRED_RAW in r["metrics"]
            and METRIC_COPY_RAW in r["metrics"]
            for r in runs)
    )


def _metric_stats(runs, metric):
    vals = np.asarray([r["metrics"][metric] for r in runs], dtype=np.float64)
    return {
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        "n": int(vals.size),
        "values": [float(v) for v in vals],
    }


def _copy_baseline_diagnostic(runs):
    """Diagnostic-only comparison of predictor 1-step MSE against copy."""
    norm = np.asarray([r["metrics"][METRIC_PRED] for r in runs],
                      dtype=np.float64)
    pred = np.asarray([r["metrics"][METRIC_PRED_RAW] for r in runs],
                      dtype=np.float64)
    copy = np.asarray([r["metrics"][METRIC_COPY_RAW] for r in runs],
                      dtype=np.float64)
    lt_one = norm < (1.0 - TIE_TOL)
    return {
        "diagnostic_only": True,
        "definition": "pred_norm_mse = pred_mse_1step / copy_latent_mse_1step; "
                      "values < 1 mean predictor 1-step MSE is below the "
                      "copy-last-latent baseline",
        "pred_norm_mse_mean": float(norm.mean()),
        "pred_norm_mse_std": float(norm.std(ddof=1)) if norm.size > 1 else 0.0,
        "pred_mse_1step_mean": float(pred.mean()),
        "copy_latent_mse_1step_mean": float(copy.mean()),
        "mean_pred_minus_copy_mse_lower_is_better": float(
            (pred - copy).mean()),
        "n_runs": int(norm.size),
        "n_runs_pred_norm_mse_lt_1": int(np.sum(lt_one)),
        "fraction_runs_pred_norm_mse_lt_1": float(np.mean(lt_one)),
        "per_seed_pred_norm_mse": [float(v) for v in norm],
        "per_seed_pred_norm_mse_lt_1": [bool(v) for v in lt_one],
        "beats_copy_by_mean_pred_norm_lt_1": bool(
            norm.mean() < (1.0 - TIE_TOL)),
    }


def _trend_for_arm(series_by_budget):
    """Descriptive trend of an arm's mean pellets/episode ↑ across budgets."""
    b0, b1, b2 = TRAINING_BUDGETS
    m0, m1, m2 = (float(series_by_budget[str(b)]["mean"]) for b in (b0, b1, b2))
    d01 = m1 - m0
    d12 = m2 - m1
    d02 = m2 - m0
    if d02 > TIE_TOL:
        direction = "increasing"
    elif d02 < -TIE_TOL:
        direction = "decreasing"
    else:
        direction = "flat"
    return {
        "metric": METRIC_PLAN,
        "higher_is_better": True,
        "mean_by_budget": {str(b): float(v) for b, v in
                           zip((b0, b1, b2), (m0, m1, m2))},
        "delta_1200_minus_600": float(d01),
        "delta_2400_minus_1200": float(d12),
        "delta_2400_minus_600": float(d02),
        "monotonic_increasing": bool(d01 > TIE_TOL and d12 > TIE_TOL),
        "overall_improves_600_to_2400": bool(d02 > TIE_TOL),
        "direction_600_to_2400": direction,
        "tie_tolerance": TIE_TOL,
    }


def compute_analysis(result):
    """Compute per-budget means/differences, trends and copy diagnostics.

    Pure function of a (possibly partial) result dict; never mutates input.
    Primary numbers use ONLY the mean of pellet counts; prediction/copy
    numbers are diagnostic only.
    """
    mode = result.get("mode", "formal")
    active_budgets, active_arms = _active_scope(mode)
    out = {
        "mode": mode,
        "primary_metric": {
            "key": METRIC_PLAN,
            "direction": "higher_is_better",
            "symbol": "↑",
            "sole_primary_criterion": True,
            "criterion": "compare arm means per training budget; no 0.75 "
                         "floor, no p-value threshold, no per-seed-count "
                         "threshold",
        },
        "diagnostic_metric": {
            "key": METRIC_PRED,
            "direction": "lower_is_better",
            "symbol": "↓",
            "definition": "pred_mse_1step / copy_latent_mse_1step",
            "diagnostic_only": True,
        },
        "by_budget": {},
        "all_budgets_complete": False,
        "trends_by_arm": {},
        "copy_baseline_diagnostics": {},
    }
    all_ok = True
    for steps in active_budgets:
        entry = {
            "steps": steps,
            "aligned": {},
            "arm_means": {},
            "primary_planning_comparison": None,
            "diagnostic_prediction_comparison": None,
            "diagnostic_pred_mse_comparison": None,
            "diagnostic_copy_mse_comparison": None,
            "diagnostic_mean_distance_comparison": None,
            "copy_baseline_diagnostics": {},
        }
        for arm in active_arms:
            runs = _runs_for(result, steps, arm)
            aligned = _aligned(result, steps, arm)
            entry["aligned"][arm] = bool(aligned)
            if aligned:
                entry["arm_means"][arm] = {
                    METRIC_PLAN: _metric_stats(runs, METRIC_PLAN),
                    METRIC_PRED: _metric_stats(runs, METRIC_PRED),
                    METRIC_PRED_RAW: _metric_stats(runs, METRIC_PRED_RAW),
                    METRIC_COPY_RAW: _metric_stats(runs, METRIC_COPY_RAW),
                    METRIC_DIST: _metric_stats(runs, METRIC_DIST),
                    "action_explained_latent_variance_fraction":
                        _metric_stats(
                            runs, "action_explained_latent_variance_fraction"),
                    "predictor_action_to_state_variance_ratio":
                        _metric_stats(
                            runs,
                            "predictor_action_to_state_variance_ratio"),
                }
                entry["copy_baseline_diagnostics"][arm] = (
                    _copy_baseline_diagnostic(runs))
        aligned_both = (
            len(active_arms) == 2
            and all(entry["aligned"].get(a) is True for a in active_arms))
        if aligned_both:
            res_runs = _runs_for(result, steps, "residual")
            sadl_runs = _runs_for(result, steps, "sadl_residual")
            entry["primary_planning_comparison"] = _compare(
                res_runs, sadl_runs, METRIC_PLAN, higher_is_better=True)
            entry["diagnostic_prediction_comparison"] = _compare(
                res_runs, sadl_runs, METRIC_PRED, higher_is_better=False)
            entry["diagnostic_pred_mse_comparison"] = _compare(
                res_runs, sadl_runs, METRIC_PRED_RAW, higher_is_better=False)
            entry["diagnostic_copy_mse_comparison"] = _compare(
                res_runs, sadl_runs, METRIC_COPY_RAW, higher_is_better=False)
            entry["diagnostic_mean_distance_comparison"] = _compare(
                res_runs, sadl_runs, METRIC_DIST, higher_is_better=False)
        else:
            all_ok = False
        out["by_budget"][str(steps)] = entry

    if mode == "formal" and all_ok:
        series = {arm: {} for arm in ARMS}
        for steps in TRAINING_BUDGETS:
            for arm in ARMS:
                series[arm][str(steps)] = (
                    out["by_budget"][str(steps)]["arm_means"][arm][
                        METRIC_PLAN])
        out["trends_by_arm"] = {
            arm: _trend_for_arm(series[arm]) for arm in ARMS}
        # Keep the per-budget copy diagnostic map clean: keyed by arm first.
        copy_by_arm = {}
        for arm in ARMS:
            copy_by_arm[arm] = {}
            for steps in TRAINING_BUDGETS:
                diag = out["by_budget"][str(steps)][
                    "copy_baseline_diagnostics"][arm]
                copy_by_arm[arm][str(steps)] = diag
        out["copy_baseline_diagnostics"] = copy_by_arm
    else:
        copy_by_arm = {}
        for arm in active_arms:
            copy_by_arm[arm] = {}
            for steps in active_budgets:
                diag = out["by_budget"][str(steps)][
                    "copy_baseline_diagnostics"].get(arm)
                if diag is not None:
                    copy_by_arm[arm][str(steps)] = diag
        out["copy_baseline_diagnostics"] = copy_by_arm
    out["all_budgets_complete"] = bool(
        all_ok and mode == "formal"
        and all(str(b) in out["by_budget"] for b in TRAINING_BUDGETS))
    return out


def decide(result, analysis=None):
    """Descriptive answers to the three user questions; no gating.

    Decision uses ONLY mean pellets/episode ↑ comparisons (per budget and
    600 -> 1200 -> 2400 trend).  pred_norm_mse ↓ / copy-baseline numbers are
    returned for wording the diagnostic answer only and never gate anything.
    """
    if analysis is None:
        analysis = result.get("training_budget_analysis")
    if analysis is None:
        analysis = compute_analysis(result)
    run_status = result.get("run_status", {}) or {}
    complete = bool(
        result.get("mode", "formal") == "formal"
        and run_status.get("complete")
        and analysis.get("all_budgets_complete"))
    if not complete:
        return {
            "verdict": "INCOMPLETE",
            "complete": False,
            "sadl_advantage_verdict": "INCOMPLETE",
            "sadl_minus_residual_mean_by_budget": None,
            "sadl_mean_advantage_positive_by_budget": None,
            "sadl_mean_advantage_maintained_all_budgets": None,
            "longer_training_improves_planning_600_to_2400_by_arm": None,
            "longer_training_monotonic_by_arm": None,
            "predictor_beats_copy_at_2400_diagnostic_only": None,
            "predictor_beats_copy_by_budget_diagnostic_only": None,
            "criterion": "incomplete runs; no statement is made from "
                         "partial results",
            "pred_norm_mse_is_diagnostic_only": True,
            "tie_tolerance": TIE_TOL,
        }

    by_budget = analysis["by_budget"]
    diffs = {}
    positive = {}
    for steps in TRAINING_BUDGETS:
        diff = float(by_budget[str(steps)]["primary_planning_comparison"][
            "second_minus_first_mean"])
        diffs[str(steps)] = diff
        positive[str(steps)] = bool(diff > TIE_TOL)
    maintained = bool(all(positive.values()))

    trends = analysis["trends_by_arm"]
    improves = {
        arm: bool(trends[arm]["overall_improves_600_to_2400"])
        for arm in ARMS}
    monotonic = {
        arm: bool(trends[arm]["monotonic_increasing"]) for arm in ARMS}

    copy_beats_2400 = {}
    copy_beats_by_budget = {}
    for arm in ARMS:
        copy_beats_by_budget[arm] = {}
        for steps in TRAINING_BUDGETS:
            diag = analysis["copy_baseline_diagnostics"][arm][str(steps)]
            copy_beats_by_budget[arm][str(steps)] = bool(
                diag["beats_copy_by_mean_pred_norm_lt_1"])
        copy_beats_2400[arm] = copy_beats_by_budget[arm][
            str(TRAINING_BUDGETS[-1])]

    verdict = (
        "SADL_ADVANTAGE_MAINTAINED_ALL_BUDGETS" if maintained
        else "SADL_ADVANTAGE_NOT_MAINTAINED_ALL_BUDGETS")
    return {
        "verdict": verdict,
        "complete": True,
        "sadl_advantage_verdict": verdict,
        "sadl_minus_residual_mean_by_budget": diffs,
        "sadl_mean_advantage_positive_by_budget": positive,
        "sadl_mean_advantage_maintained_all_budgets": maintained,
        "longer_training_improves_planning_600_to_2400_by_arm": improves,
        "longer_training_monotonic_by_arm": monotonic,
        "planning_trend_direction_by_arm": {
            arm: trends[arm]["direction_600_to_2400"] for arm in ARMS},
        "planning_delta_2400_minus_600_by_arm": {
            arm: float(trends[arm]["delta_2400_minus_600"]) for arm in ARMS},
        "predictor_beats_copy_at_2400_diagnostic_only": copy_beats_2400,
        "predictor_beats_copy_by_budget_diagnostic_only": copy_beats_by_budget,
        "criterion": (
            "descriptive only: per-budget mean(latent_value_cem_pellets_per_"
            "episode ↑ | sadl_residual) - mean(... | residual) against "
            "tolerance 1e-12; trend compares arm means 600 -> 1200 -> 2400; "
            "no 0.75 floor, no p-value threshold, no per-seed-count "
            "threshold; pred_norm_mse ↓ / copy baseline <1 is diagnostic only"),
        "pred_norm_mse_is_diagnostic_only": True,
        "tie_tolerance": TIE_TOL,
    }


def _all_metrics_finite(metrics):
    if not isinstance(metrics, dict):
        return False
    for key, val in metrics.items():
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)) and not math.isfinite(float(val)):
            return False
    for key in REQUIRED_HEALTH_METRICS:
        if key not in metrics or not isinstance(
                metrics[key], (int, float)) or isinstance(metrics[key], bool):
            return False
        if not math.isfinite(float(metrics[key])):
            return False
    return True


def _run_health_record_ok(run, steps, cfg):
    if not isinstance(run.get("metrics"), dict):
        return False
    if int(run.get("seed", -1)) != HEALTHCHECK_SEED:
        return False
    if int(run.get("steps", -1)) != int(steps):
        return False
    if not _all_metrics_finite(run["metrics"]):
        return False
    m = run["metrics"]
    pred_norm_ok = False
    if m[METRIC_COPY_RAW] != 0:
        pred_norm_ok = abs(
            float(m[METRIC_PRED])
            - float(m[METRIC_PRED_RAW]) / float(m[METRIC_COPY_RAW])) <= 1e-9
    pellets = run.get("per_episode_pellets")
    eps_ok = (
        isinstance(pellets, list)
        and len(pellets) == int(cfg["plan_episodes"])
        and all(
            isinstance(x, int) and not isinstance(x, bool)
            and 0 <= x <= int(cfg["plan_ep_len"]) for x in pellets))
    pellets_mean_ok = bool(
        eps_ok and abs(float(np.mean(pellets)) - float(m[METRIC_PLAN]))
        <= 1e-12)
    dists = run.get("mean_distance_per_episode")
    dist_ok = (
        isinstance(dists, list)
        and len(dists) == int(cfg["plan_episodes"])
        and all(isinstance(x, (int, float)) and math.isfinite(float(x))
                for x in dists))
    return bool(pred_norm_ok and eps_ok and pellets_mean_ok and dist_ok)


def validate_healthcheck(result, cfg=None):
    """Technical-only health-check validation (never a scientific gate)."""
    cfg = FIXED_CONFIG if cfg is None else cfg
    active_budgets, active_arms = _active_scope("healthcheck")
    run_status = result.get("run_status", {}) or {}
    before = result.get("integrity_before", {}) or {}
    after = result.get("integrity_after", {}) or {}

    def _integrity_ok(snap):
        frozen = bool(snap.get("frozen_key_files_all_unchanged"))
        prior = (snap.get("prior_screening_historical_hashes") or {})
        return bool(frozen and prior.get("all_unchanged"))

    expected_count = len(active_budgets) * len(active_arms) * 1
    found = []
    record_ok = []
    for steps in active_budgets:
        for arm in active_arms:
            runs = _runs_for(result, steps, arm)
            for run in runs:
                found.append((steps, arm, run.get("seed")))
                record_ok.append(
                    _run_health_record_ok(run, steps, cfg))
    aligned = (
        len(found) == expected_count
        and all(seed == HEALTHCHECK_SEED for _, _, seed in found)
        and all(_aligned(result, steps, arm)
                for steps in active_budgets for arm in active_arms))
    checks = {
        "mode_is_healthcheck": bool(result.get("mode") == "healthcheck"),
        "run_status_complete": bool(run_status.get("complete")),
        "no_aborted_reason": bool(
            run_status.get("aborted_reason") is None),
        "not_exceeded": bool(not run_status.get("exceeded")),
        "wall_within_cap": bool(
            run_status.get("wall_seconds") is not None
            and float(run_status["wall_seconds"])
            <= float(cfg["max_seconds"])),
        "expected_runs_present": bool(aligned),
        "completed_runs_match": bool(
            int(run_status.get("completed_runs", -1)) == expected_count),
        "all_records_valid": bool(
            len(record_ok) == expected_count and all(record_ok)),
        "integrity_before_ok": _integrity_ok(before),
        "integrity_after_ok": _integrity_ok(after),
    }
    return {
        "passed": bool(all(checks.values())),
        "technical_only": True,
        "expected_runs": [
            {"seed": HEALTHCHECK_SEED, "arm": arm, "steps": steps}
            for steps in active_budgets for arm in active_arms],
        "checks": checks,
        "note": "health-check runs are separate from the formal 18 runs; a "
                "failed health check stops expansion and no formal batch is "
                "run from partial checks",
    }


def _new_result(mode, cfg, protocol_sha, script_sha, train_data, t_start):
    active_budgets, active_arms = _active_scope(mode)
    seeds = _expected_seeds(mode)
    planned = len(active_budgets) * len(active_arms) * len(seeds)
    if mode == "healthcheck":
        experiment = (
            "user-requested minimal health check for training-budget "
            "comparison: seed 130 sadl_residual at 1200 and 2400 steps")
        note = (
            "Technical health check only; separate from the formal 18-run "
            "budget comparison (fresh seeds 130-132, 2 arms, 3 budgets). "
            "It verifies the longer-budget code path runs without technical "
            "failure/timeout before expanding.")
    else:
        experiment = (
            "user-requested training-budget comparison on fresh seeds "
            "130-132: residual vs sadl_residual at 600/1200/2400 steps")
        note = (
            "Post-hoc, user-specified budget check; NOT the frozen v2 "
            "pre-registered verdict. Only two arms, fresh seeds 130-132, "
            "v2 fixed config with only training steps varied. Primary "
            "descriptive metric is mean pellets/episode ↑ per budget and "
            "its trend over 600 -> 1200 -> 2400; no 0.75 floor, no p-value "
            "or per-seed-count gate; pred_norm_mse ↓ and copy baseline are "
            "diagnostic only.")
    return {
        "mode": mode,
        "experiment": experiment,
        "note": note,
        "protocol_file": PROTOCOL_REL,
        "protocol_sha256": protocol_sha,
        "script_file": "examples/sadl_budget_compare.py",
        "script_sha256": script_sha,
        "arms_config": {a: TRIAL_ARMS[a] for a in active_arms},
        "seeds": list(seeds),
        "training_budgets_steps": list(active_budgets),
        "fixed_config": {k: v for k, v in cfg.items() if k != "steps"},
        "config": {
            "steps_grid": list(active_budgets),
            "batch": cfg["batch"],
            "lr": cfg["lr"],
            "optimizer": "Adam (train.py default)",
            "seeds": list(seeds),
            "sigreg_m": cfg["sigreg_m"],
            "rollout_steps": cfg["rollout_steps"],
            "architecture": "TinyJEPA default (enc 1024-128-64-32, "
                            "pred 37-64-32); residual arms add an additive "
                            "skip z + delta (no new parameters)",
            "train_data": {
                "episodes": cfg["train_episodes"],
                "ep_len": cfg["train_ep_len"],
                "seed": cfg["train_seed"],
                "transitions": int(train_data["actions"].size),
            },
            "heldout_data": {
                "episodes": cfg["eval_episodes"],
                "ep_len": cfg["eval_ep_len"],
                "seed": cfg["eval_seed"],
            },
            "planning": {
                "episodes": cfg["plan_episodes"],
                "ep_len": cfg["plan_ep_len"],
                "plan_seed": cfg["plan_seed"],
                "seed_formula": "(plan_seed*100003 + ep*1009 + step) % "
                                "(2^31-1)",
                "planner": "latent_value_cem",
                "horizon": 4,
                "n_samples": 64,
                "n_elite": 16,
                "n_iters": 3,
                "candidate_rollouts_per_decision": 64 * 3,
                "action_budget": cfg["plan_episodes"] * cfg["plan_ep_len"],
                "uses_forbidden_shortcuts": False,
                "strict_view": "encode + nets['pred'] only",
            },
            "value_head": {
                "target": "proximity exp(-||pellet-agent||^2/(2*sigma^2)) "
                          "from TRAINING labels only",
                "sigma": cfg["value_sigma"],
                "imagined_latents": cfg["value_imagined"],
                "max_rollout": 5,
                "fit_steps": cfg["value_steps"],
                "hidden": cfg["value_hidden"],
                "lr": cfg["value_lr"],
                "seed": cfg["value_seed"],
            },
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "git_commit": v2._git_commit(),
        },
        "run_status": {
            "max_seconds": cfg["max_seconds"],
            "exceeded": False,
            "completed_runs": 0,
            "planned_runs": planned,
            "complete": False,
            "wall_seconds": None,
            "aborted_reason": None,
        },
        "integrity_before": _integrity_snapshot(),
        "budget_results": {},
        "training_budget_analysis": None,
        "decision": None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--healthcheck", action="store_true",
                        help="run the separate 2-run technical health check "
                             "(seed 130, sadl_residual, 1200/2400)")
    parser.add_argument("--out", default=None,
                        help="output JSON path (default: results.json for "
                             "formal, healthcheck.json for --healthcheck)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    mode = "healthcheck" if args.healthcheck else "formal"
    out_path = args.out
    if out_path is None:
        out_path = os.path.join(
            ROOT, HEALTHCHECK_REL if mode == "healthcheck" else RESULTS_REL)
    if os.path.exists(out_path) and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite existing {out_path} without --overwrite")

    protocol_path = os.path.join(ROOT, PROTOCOL_REL)
    if not os.path.exists(protocol_path):
        raise SystemExit(f"missing pre-registered protocol {PROTOCOL_REL}")
    protocol_sha = _sha(protocol_path)
    script_sha = _sha(os.path.abspath(__file__))

    integrity_before = _integrity_snapshot()
    if not (integrity_before["frozen_key_files_all_unchanged"]
            and integrity_before["prior_screening_historical_hashes"][
                "all_unchanged"]):
        raise SystemExit(
            "frozen historical sha256 mismatch before run; refusing to run")

    cfg = FIXED_CONFIG
    t_start = time.time()
    print(f"collecting training data: {cfg['train_episodes']} x "
          f"{cfg['train_ep_len']} (seed {cfg['train_seed']})", flush=True)
    train_data = collect_episodes(
        cfg["train_episodes"], cfg["train_ep_len"], seed=cfg["train_seed"])
    heldout = collect_episodes(
        cfg["eval_episodes"], cfg["eval_ep_len"], seed=cfg["eval_seed"])

    result = _new_result(
        mode, cfg, protocol_sha, script_sha, train_data, t_start)
    active_budgets, active_arms = _active_scope(mode)
    seeds = _expected_seeds(mode)

    for steps in active_budgets:
        result["budget_results"][str(steps)] = {
            "steps": steps,
            "arms": {
                arm: {
                    "config": {
                        "train_kwargs": dict(TRIAL_ARMS[arm]),
                        "steps": steps,
                    },
                    "runs": [],
                    "summary": {},
                    "cost_summary": {},
                }
                for arm in active_arms
            },
        }

    t_run_start = time.time()
    aborted_reason = None
    exceeded = False
    for steps in active_budgets:
        if aborted_reason is not None or exceeded:
            break
        for arm in active_arms:
            if aborted_reason is not None or exceeded:
                break
            kwargs = TRIAL_ARMS[arm]
            print(f"=== steps={steps} arm={arm}: {kwargs} ===", flush=True)
            for seed in seeds:
                elapsed = time.time() - t_run_start
                if elapsed > cfg["max_seconds"]:
                    exceeded = True
                    aborted_reason = (
                        "wall_seconds_exceeded_before_run: "
                        f"{elapsed:.3f}s > {cfg['max_seconds']}s")
                    print("  " + aborted_reason + "; stopping", flush=True)
                    break
                try:
                    run = _run_one(cfg, train_data, heldout, arm, seed, steps)
                except Exception as e:  # stop the whole batch immediately
                    aborted_reason = (
                        f"run_error at steps={steps} arm={arm} seed={seed}: "
                        f"{e!r}")
                    print("  " + aborted_reason + "; stopping", flush=True)
                    result["budget_results"][str(steps)]["arms"][arm][
                        "runs"].append(
                            {"seed": seed, "steps": steps,
                             "error": repr(e)})
                    break

                m = run["metrics"]
                print(
                    f"  seed {seed}: train={run['train_seconds']:.1f}s "
                    f"value={run['value_head_seconds']:.1f}s "
                    f"diag={run['diagnostics_seconds']:.1f}s "
                    f"plan={run['plan_seconds']:.1f}s "
                    f"pred_norm={m[METRIC_PRED]:.4f} "
                    f"pellets={m[METRIC_PLAN]:.3f} "
                    f"actfrac="
                    f"{m['action_explained_latent_variance_fraction']:.4f} "
                    f"actvar="
                    f"{m['predictor_action_to_state_variance_ratio']:.4f} "
                    f"v_imag={m['value_imag1_corr']:.3f} "
                    f"z_erank="
                    f"{run['representation_diagnostics']['z_effective_rank']:.2f} "
                    f"pred_erank="
                    f"{run['representation_diagnostics']['pred_z_effective_rank']:.2f}",
                    flush=True)
                result["budget_results"][str(steps)]["arms"][arm][
                    "runs"].append(run)
                result["run_status"]["completed_runs"] += 1

                elapsed = time.time() - t_run_start
                if elapsed > cfg["max_seconds"]:
                    exceeded = True
                    aborted_reason = (
                        "wall_seconds_exceeded_after_run: "
                        f"{elapsed:.3f}s > {cfg['max_seconds']}s")
                    print("  " + aborted_reason + "; stopping", flush=True)
                    break

    # Summaries per budget x arm (even when partial; only completed runs count).
    for steps in active_budgets:
        for arm in active_arms:
            cell = result["budget_results"][str(steps)]["arms"][arm]
            runs = cell["runs"]
            cell["summary"] = v2._summary_numeric(runs)
            cell["cost_summary"] = v2._cost_summary(runs)

    expected_ok = True
    for steps in active_budgets:
        for arm in active_arms:
            if not _aligned(result, steps, arm):
                expected_ok = False
    status = result["run_status"]
    complete = bool(
        aborted_reason is None and not exceeded
        and status["completed_runs"] == status["planned_runs"]
        and expected_ok)
    status["complete"] = complete
    status["exceeded"] = bool(exceeded)
    status["aborted_reason"] = aborted_reason
    status["wall_seconds"] = float(time.time() - t_start)
    status["runs_wall_seconds"] = float(time.time() - t_run_start)
    status["note_if_incomplete"] = (
        None if complete else
        "incomplete batch; no retry/fill/selection is performed")

    analysis = compute_analysis(result)
    result["training_budget_analysis"] = analysis
    if mode == "healthcheck":
        result["integrity_after"] = _integrity_snapshot()
        result["healthcheck"] = validate_healthcheck(result, cfg)
        result["decision"] = None
    else:
        result["decision"] = decide(result, analysis)
        result["integrity_after"] = _integrity_snapshot()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)),
                exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {out_path}")

    if mode == "healthcheck":
        hc = result["healthcheck"]
        print("\n=== health check (technical only) ===")
        print("passed:", hc["passed"])
        for key, val in hc["checks"].items():
            print(f"  {key}: {val}")
        print("status:", json.dumps(status))
        after = result["integrity_after"]
        print("integrity after:",
              after["frozen_key_files_all_unchanged"],
              after["prior_screening_historical_hashes"].get(
                  "all_unchanged"),
              after["prior_screening_historical_hashes"].get("count"))
        if not hc["passed"]:
            raise SystemExit(2)
        return

    print("\n=== summary by training budget "
          "(mean +/- std over seeds 130-132) ===")
    for steps in TRAINING_BUDGETS:
        print(f"[steps={steps}]")
        for arm in ARMS:
            cell = result["budget_results"][str(steps)]["arms"][arm]
            summ = cell["summary"]
            print(f"  [{arm}]")
            for key in (METRIC_PRED_RAW, METRIC_COPY_RAW, METRIC_PRED,
                        METRIC_PLAN, METRIC_DIST,
                        "action_explained_latent_variance_fraction",
                        "predictor_action_to_state_variance_ratio",
                        "value_real_corr", "value_imag1_corr",
                        "z_effective_rank", "pred_z_effective_rank"):
                if key in summ:
                    m = summ[key]
                    print(f"    {key:44s} {m['mean']:.4f} +/- "
                          f"{m['std']:.4f}")
    for steps in TRAINING_BUDGETS:
        entry = analysis["by_budget"][str(steps)]
        comp = entry["primary_planning_comparison"]
        if comp is not None:
            print(f"\nprimary planning comparison steps={steps} "
                  f"(sadl_residual vs residual):", json.dumps(comp))
            print(f"copy diagnostic steps={steps}:",
                  json.dumps(entry["copy_baseline_diagnostics"]))
    print("\ndecision:", json.dumps(result["decision"]))
    print("status:", json.dumps(status))
    after = result["integrity_after"]
    print("integrity after:",
          after["frozen_key_files_all_unchanged"],
          after["prior_screening_historical_hashes"].get("all_unchanged"),
          after["prior_screening_historical_hashes"].get("count"))


if __name__ == "__main__":
    main()
