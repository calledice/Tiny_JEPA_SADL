"""User-requested data + capacity comparison on fresh seeds 133-135.

NOT the frozen v2 pre-registered verdict.  This script implements the
user-specified bounded 2x2 check (see experiments/sadl_capacity_compare/
protocol.md):

  * Four configs, fixed order:
      original_residual          train_episodes=64,  capacity=default,
                                 pred_residual=True
      original_sadl_residual     train_episodes=64,  capacity=default,
                                 pred_residual=True + v2 residual-site SADL
      expanded_residual          train_episodes=256, capacity=expanded,
                                 pred_residual=True
      expanded_sadl_residual     train_episodes=256, capacity=expanded,
                                 pred_residual=True + v2 residual-site SADL
  * Data: 64 -> 256 episodes (4x; 2048 -> 8192 transitions), same
    train_ep_len=32, train_seed=12345, evaluation data generator (held-out
    16 x 32, seed 54321) and same fixed data collection function.
  * Capacity (opt-in, default path bitwise unchanged): the 1024 input layer
    and latent_dim=32 stay fixed; encoder hidden 128->64 becomes 256->128,
    predictor hidden 64->128, reward/decoder hidden uniform 64->128;
    pellet/agenth auxiliary heads stay default.  Parameter count:
    219,461 (default) -> 451,973 (expanded, ~2.06x).
  * Training budget fixed at 600 steps, batch=128, lr=3e-4, rollout_steps=0,
    sigreg_m=128.  The evaluation value head stays hidden=64 (same 64-64-1
    MLP, same sigma/steps/batch/lr/seed), and strict latent-value CEM
    planning stays 24 episodes x 64 steps, plan_seed=9000, horizon=4,
    n_samples=64, n_elite=16, n_iters=3, allow_reward=False.
  * Fresh seeds 133, 134, 135; 4 configs x 3 seeds = 12 formal runs.
  * Primary descriptive criterion ONLY: mean latent_value_cem_pellets_per_
    episode ↑.  Compare (1) expanded_residual vs original_residual,
    (2) expanded_sadl_residual vs original_sadl_residual, and (3)
    sadl_residual vs residual within each data/capacity config.  No 0.75
    floor, no p-value threshold, no per-seed-count threshold.
  * pred_norm_mse ↓, copy baseline, action_explained_latent_variance_
    fraction ↑, predictor_action_to_state_variance_ratio ↑, value_real_corr
    ↑, value_imag1_corr ↑ are diagnostics only and never gate anything.
  * Wall-clock cap: 2400 s for the formal run; any technical failure or
    timeout stops the batch immediately and records INCOMPLETE honestly.
  * Health check (--healthcheck): seed 133, configs original_residual and
    expanded_sadl_residual, 2 runs written to a separate output (default
    experiments/sadl_capacity_compare/healthcheck.json).  Health-check runs
    are NOT merged into the formal 12 runs; the formal run reruns all 12.

Run (pure numpy):

    # 1) minimal health check before the full batch
    /c/ProgramData/miniforge3/python examples/sadl_capacity_compare.py \
        --healthcheck \
        --out experiments/sadl_capacity_compare/healthcheck.json \
        2>&1 | tee experiments/sadl_capacity_compare/healthcheck.log

    # 2) formal 12-run batch (only after health check passed)
    /c/ProgramData/miniforge3/python examples/sadl_capacity_compare.py \
        --out experiments/sadl_capacity_compare/results.json \
        2>&1 | tee experiments/sadl_capacity_compare/run.log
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

SEEDS = [133, 134, 135]

BASE_ARMS = {
    "residual": {"pred_residual": True},
    "sadl_residual": {
        "pred_residual": True,
        "pred_sigreg_weight": 0.03,
        "pred_sadl_weight": 0.01,
        "pred_sadl_site": "residual",
    },
}
CAPACITY_BY_TIER = {"original": "default", "expanded": "expanded"}
EPISODES_BY_TIER = {"original": 64, "expanded": 256}


def _train_kwargs(arm, capacity):
    kw = dict(BASE_ARMS[arm])
    kw["capacity"] = capacity
    return kw


CONFIG_ORDER = [
    "original_residual",
    "original_sadl_residual",
    "expanded_residual",
    "expanded_sadl_residual",
]
CONFIG_SPECS = {}
for _tier in ("original", "expanded"):
    for _arm in ("residual", "sadl_residual"):
        _cid = f"{_tier}_{_arm}"
        CONFIG_SPECS[_cid] = {
            "config_id": _cid,
            "data_tier": _tier,
            "train_episodes": EPISODES_BY_TIER[_tier],
            "capacity": CAPACITY_BY_TIER[_tier],
            "arm": _arm,
            "train_kwargs": _train_kwargs(
                _arm, CAPACITY_BY_TIER[_tier]),
        }

EXPECTED_PARAM_COUNTS = {"default": 219461, "expanded": 451973}
EXPECTED_VALUE_HEAD_PARAMS = 6337
EXPECTED_VALUE_HEAD_HIDDEN = 64

PROTOCOL_REL = "experiments/sadl_capacity_compare/protocol.md"
RESULTS_REL = "experiments/sadl_capacity_compare/results.json"
HEALTHCHECK_REL = "experiments/sadl_capacity_compare/healthcheck.json"
HEALTHCHECK_SEED = 133
HEALTHCHECK_CONFIGS = ["original_residual", "expanded_sadl_residual"]

METRIC_PLAN = "latent_value_cem_pellets_per_episode"
METRIC_PRED = "pred_norm_mse"
METRIC_PRED_RAW = "pred_mse_1step"
METRIC_COPY_RAW = "copy_latent_mse_1step"
METRIC_DIST = "latent_value_cem_mean_distance_px"
TIE_TOL = 1e-12

FIXED_CONFIG = {
    "steps": 600,
    "batch": 128,
    "lr": 3e-4,
    "sigreg_m": 128,
    "rollout_steps": 0,
    "train_episodes_original": 64,
    "train_episodes_expanded": 256,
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
FROZEN_HASHES.update({
    "experiments/sadl_budget_compare/protocol.md":
        "4e23446430770cf5d1983301e51a2dd54ca6ba19b2d596be30fa555f330a96dc",
    "experiments/sadl_budget_compare/results.json":
        "22c128c8d0689d3b13a3048ae328956cdba5ef7dd84ff5b2471f8591631451bb",
    "experiments/sadl_budget_compare/healthcheck.json":
        "2612bfcf2aae0d7c9036cd1bc9fc721324117ed88a031263d63dbbef04c04558",
    "experiments/sadl_budget_compare/report.md":
        "2e9f01c145cac66ad651945f243831c649c2ac80f81eca486ad57489ad60e650",
    "experiments/sadl_budget_compare/summary_table.csv":
        "a632efdc048a9af08641bd1df8889c07c1af9dc422a3f71acd67238950410a65",
    "experiments/sadl_budget_compare/per_seed_metrics.csv":
        "4498262c8f586f105c1984608f797a963ab8d13c5636cfee7cab9982e7ebcc89",
    "experiments/sadl_budget_compare/budget_planning_summary.png":
        "c58dc0fd2e363168c2bb1a0977e2efda10b3e66d6a9d62181811b31552573e70",
})
_sha = rk._sha
_compare = rk._compare

PAIR_COMPARISONS = {
    "expansion_residual": ("original_residual", "expanded_residual"),
    "expansion_sadl_residual": (
        "original_sadl_residual", "expanded_sadl_residual"),
    "sadl_original": ("original_residual", "original_sadl_residual"),
    "sadl_expanded": ("expanded_residual", "expanded_sadl_residual"),
}

DIAGNOSTIC_COMPARISON_METRICS = [
    (METRIC_PRED, False),
    (METRIC_PRED_RAW, False),
    (METRIC_COPY_RAW, False),
    (METRIC_DIST, False),
    ("action_explained_latent_variance_fraction", True),
    ("predictor_action_to_state_variance_ratio", True),
    ("value_real_corr", True),
    ("value_imag1_corr", True),
]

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


def _integrity_snapshot():
    """Read-only sha256 snapshot of frozen artifacts + prior screening."""
    frozen = {}
    for rel, expected in FROZEN_HASHES.items():
        path = os.path.join(ROOT, rel)
        actual = _sha(path) if os.path.exists(path) else None
        frozen[rel] = {
            "expected": expected,
            "actual": actual,
            "unchanged": bool(actual == expected),
        }
    prior = {"present": False, "count": 0, "all_unchanged": False,
             "files": {}}
    prior_path = os.path.join(ROOT, rk.PRIOR_SCREEN_REL)
    if os.path.exists(prior_path):
        try:
            with open(prior_path, "r", encoding="utf-8") as f:
                screen = json.load(f)
            hist = (screen.get("integrity", {}) or {}).get(
                "historical_hashes_before", {}) or {}
            changed = 0
            for rel, rec in sorted(hist.items()):
                expected = rec.get("expected") if isinstance(rec, dict) else None
                if expected is None:
                    continue
                path = os.path.join(ROOT, rel)
                actual = _sha(path) if os.path.exists(path) else None
                ok = bool(actual == expected)
                changed += int(not ok)
                prior["files"][rel] = {
                    "expected": expected, "actual": actual, "unchanged": ok}
            prior["present"] = True
            prior["count"] = len(prior["files"])
            prior["all_unchanged"] = bool(
                prior["files"] and changed == 0)
        except Exception as e:  # pragma: no cover - diagnostic only
            prior["error"] = repr(e)
    return {
        "frozen_key_files": frozen,
        "frozen_key_files_all_unchanged": bool(
            frozen and all(r["unchanged"] for r in frozen.values())),
        "prior_screening_historical_hashes": prior,
    }


def _integrity_ok(snap):
    frozen = bool(snap.get("frozen_key_files_all_unchanged"))
    prior = (snap.get("prior_screening_historical_hashes") or {})
    return bool(frozen and prior.get("all_unchanged"))


def _run_one(cfg, train_data, heldout, config_id, seed):
    """Train one config and run all fixed diagnostics/planning."""
    spec = CONFIG_SPECS[config_id]
    t0 = time.time()
    hist = []
    model = train_on_data(
        train_data["frames"], train_data["actions"], train_data["shaped"],
        pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
        steps=cfg["steps"], batch=cfg["batch"], seed=seed,
        log_every=0, sigreg_m=cfg["sigreg_m"], history=hist,
        **spec["train_kwargs"])
    t_train = time.time() - t0
    params = v2._param_count(model)
    value_param_count = sum(
        int(p.size) for p, _ in lpe.LatentValue(
            latent_dim=model.latent_dim, hidden=cfg["value_hidden"],
            seed=0).net.params_and_grads())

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
        "config_id": config_id,
        "seed": seed,
        "steps": cfg["steps"],
        "data_tier": spec["data_tier"],
        "train_episodes": spec["train_episodes"],
        "train_transitions": int(train_data["actions"].size),
        "capacity": spec["capacity"],
        "arm": spec["arm"],
        "train_kwargs": dict(spec["train_kwargs"]),
        "param_count": params,
        "value_head_hidden": int(cfg["value_hidden"]),
        "value_head_param_count": int(value_param_count),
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
        return list(HEALTHCHECK_CONFIGS), [HEALTHCHECK_SEED]
    return list(CONFIG_ORDER), list(SEEDS)


def _runs_for_config(result, config_id):
    runs = (((result.get("config_results") or {}).get(config_id) or {})
            .get("runs", []))
    return runs if isinstance(runs, list) else []


def _expected_seeds(result):
    mode = result.get("mode", "formal")
    return [HEALTHCHECK_SEED] if mode == "healthcheck" else list(SEEDS)


def _aligned(result, config_id):
    runs = _runs_for_config(result, config_id)
    expected = _expected_seeds(result)
    return (
        [int(r.get("seed", -1)) for r in runs] == expected
        and all(
            isinstance(r.get("metrics"), dict)
            and METRIC_PLAN in r["metrics"]
            and METRIC_PRED in r["metrics"]
            and METRIC_PRED_RAW in r["metrics"]
            and METRIC_COPY_RAW in r["metrics"]
            and int(r.get("param_count", -1))
            == EXPECTED_PARAM_COUNTS[CONFIG_SPECS[config_id]["capacity"]]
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


ARM_MEAN_METRICS = (
    METRIC_PLAN,
    METRIC_PRED,
    METRIC_PRED_RAW,
    METRIC_COPY_RAW,
    METRIC_DIST,
    "action_explained_latent_variance_fraction",
    "predictor_action_to_state_variance_ratio",
    "value_real_corr",
    "value_imag1_corr",
    "z_effective_rank",
    "pred_z_effective_rank",
    "h_effective_rank",
    "pred_h_effective_rank",
)


def compute_analysis(result):
    """Compute per-config means and pairwise descriptive comparisons.

    Pure function of a (possibly partial) result dict; never mutates input.
    Primary comparisons use ONLY the mean of pellet counts; prediction/copy/
    action/value diagnostics never gate anything.
    """
    mode = result.get("mode", "formal")
    active_configs, _ = _active_scope(mode)
    out = {
        "mode": mode,
        "primary_metric": {
            "key": METRIC_PLAN,
            "direction": "higher_is_better",
            "symbol": "↑",
            "sole_primary_criterion": True,
            "criterion": "compare config means; no 0.75 floor, no p-value "
                         "threshold, no per-seed-count threshold",
        },
        "diagnostic_metric": {
            "key": METRIC_PRED,
            "direction": "lower_is_better",
            "symbol": "↓",
            "definition": "pred_mse_1step / copy_latent_mse_1step",
            "diagnostic_only": True,
        },
        "by_config": {},
        "comparisons": {},
        "copy_baseline_diagnostics": {},
        "all_configs_complete": False,
    }
    all_ok = True
    for cid in active_configs:
        runs = _runs_for_config(result, cid)
        aligned = bool(_aligned(result, cid))
        entry = {
            "config_id": cid,
            "spec": dict(CONFIG_SPECS.get(cid, {})),
            "aligned": aligned,
            "arm_means": {},
            "copy_baseline_diagnostics": None,
            "param_count": None,
            "cost_summary": {},
        }
        if aligned:
            entry["arm_means"] = {
                key: _metric_stats(runs, key) for key in ARM_MEAN_METRICS}
            entry["copy_baseline_diagnostics"] = (
                _copy_baseline_diagnostic(runs))
            out["copy_baseline_diagnostics"][cid] = (
                entry["copy_baseline_diagnostics"])
            entry["param_count"] = int(runs[0]["param_count"])
            entry["cost_summary"] = v2._cost_summary(runs)
        else:
            all_ok = False
        out["by_config"][cid] = entry

    for pair, (first_cid, second_cid) in PAIR_COMPARISONS.items():
        if not all(cid in active_configs for cid in (first_cid, second_cid)):
            continue
        if not (_aligned(result, first_cid)
                and _aligned(result, second_cid)):
            continue
        first_runs = _runs_for_config(result, first_cid)
        second_runs = _runs_for_config(result, second_cid)
        comp = {
            "first_config": first_cid,
            "second_config": second_cid,
            "metric": METRIC_PLAN,
            "higher_is_better": True,
            "primary_planning_comparison": _compare(
                first_runs, second_runs, METRIC_PLAN, higher_is_better=True),
            "diagnostic_comparisons": {},
        }
        for metric, higher_is_better in DIAGNOSTIC_COMPARISON_METRICS:
            comp["diagnostic_comparisons"][metric] = _compare(
                first_runs, second_runs, metric,
                higher_is_better=higher_is_better)
        out["comparisons"][pair] = comp

    out["all_configs_complete"] = bool(
        mode == "formal"
        and all(_aligned(result, cid) for cid in CONFIG_ORDER)
        and len(out["comparisons"]) == len(PAIR_COMPARISONS))
    return out


def _planning_diff(analysis, pair):
    return float(analysis["comparisons"][pair][
        "primary_planning_comparison"]["second_minus_first_mean"])


def decide(result, analysis=None):
    """Descriptive answers to the three user questions; no gating.

    Uses ONLY config-mean pellets/episode ↑ comparisons with tolerance
    1e-12.  pred_norm_mse ↓ / copy-baseline / action diagnostics are
    returned for wording the diagnostic answer only and never gate anything.
    """
    if analysis is None:
        analysis = result.get("capacity_analysis")
    if analysis is None:
        analysis = compute_analysis(result)
    run_status = result.get("run_status", {}) or {}
    complete = bool(
        result.get("mode", "formal") == "formal"
        and run_status.get("complete")
        and analysis.get("all_configs_complete"))
    if not complete:
        return {
            "verdict": "INCOMPLETE",
            "complete": False,
            "sadl_advantage_verdict": "INCOMPLETE",
            "planning_expansion_verdict": "INCOMPLETE",
            "expansion_minus_original_pellets_by_arm": None,
            "expansion_improves_planning_by_arm": None,
            "sadl_minus_residual_pellets_by_config": None,
            "sadl_advantage_positive_by_config": None,
            "sadl_advantage_maintained_all_configs": None,
            "sadl_effect_change_with_expansion": None,
            "predictor_beats_copy_by_config_diagnostic_only": None,
            "predictor_beats_copy_expanded_both_arms_diagnostic_only": None,
            "criterion": "incomplete runs; no statement is made from "
                         "partial results",
            "pred_norm_mse_is_diagnostic_only": True,
            "tie_tolerance": TIE_TOL,
        }

    exp_res = _planning_diff(analysis, "expansion_residual")
    exp_sadl = _planning_diff(analysis, "expansion_sadl_residual")
    sadl_orig = _planning_diff(analysis, "sadl_original")
    sadl_exp = _planning_diff(analysis, "sadl_expanded")
    exp_by_arm = {
        "residual": exp_res,
        "sadl_residual": exp_sadl,
    }
    exp_improves = {
        "residual": bool(exp_res > TIE_TOL),
        "sadl_residual": bool(exp_sadl > TIE_TOL),
    }
    sadl_by_cfg = {
        "original": sadl_orig,
        "expanded": sadl_exp,
    }
    sadl_positive = {
        "original": bool(sadl_orig > TIE_TOL),
        "expanded": bool(sadl_exp > TIE_TOL),
    }
    maintained = bool(all(sadl_positive.values()))
    if exp_improves["residual"] and exp_improves["sadl_residual"]:
        plan_verdict = "EXPANSION_IMPROVES_PLANNING_BOTH_ARMS"
    elif exp_improves["residual"] or exp_improves["sadl_residual"]:
        plan_verdict = "EXPANSION_IMPROVES_PLANNING_ONE_ARM"
    else:
        plan_verdict = "NO_EXPANSION_PLANNING_IMPROVEMENT"
    sadl_verdict = (
        "SADL_ADVANTAGE_MAINTAINED_BOTH_CONFIGS" if maintained
        else "SADL_ADVANTAGE_NOT_MAINTAINED_BOTH_CONFIGS")

    copy_beats = {}
    for cid in CONFIG_ORDER:
        diag = analysis["copy_baseline_diagnostics"][cid]
        copy_beats[cid] = bool(diag["beats_copy_by_mean_pred_norm_lt_1"])
    copy_expanded_both = bool(
        copy_beats["expanded_residual"]
        and copy_beats["expanded_sadl_residual"])

    return {
        "verdict": plan_verdict,
        "complete": True,
        "planning_expansion_verdict": plan_verdict,
        "sadl_advantage_verdict": sadl_verdict,
        "expansion_minus_original_pellets_by_arm": exp_by_arm,
        "expansion_improves_planning_by_arm": exp_improves,
        "expansion_improves_planning_any_arm": bool(any(exp_improves.values())),
        "expansion_improves_planning_both_arms": bool(
            all(exp_improves.values())),
        "sadl_minus_residual_pellets_by_config": sadl_by_cfg,
        "sadl_advantage_positive_by_config": sadl_positive,
        "sadl_advantage_maintained_all_configs": maintained,
        "sadl_effect_change_with_expansion": float(sadl_exp - sadl_orig),
        "predictor_beats_copy_by_config_diagnostic_only": copy_beats,
        "predictor_beats_copy_expanded_both_arms_diagnostic_only": (
            copy_expanded_both),
        "criterion": (
            "descriptive only: mean(latent_value_cem_pellets_per_episode ↑ | "
            "second) - mean(... | first) against tolerance 1e-12 for "
            "expanded_residual vs original_residual, expanded_sadl_residual "
            "vs original_sadl_residual, and sadl_residual vs residual within "
            "each config; no 0.75 floor, no p-value threshold, no "
            "per-seed-count threshold; pred_norm_mse ↓ / copy baseline <1 "
            "is diagnostic only"),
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


def _run_health_record_ok(run, config_id, cfg):
    spec = CONFIG_SPECS[config_id]
    if not isinstance(run.get("metrics"), dict):
        return False
    if int(run.get("seed", -1)) != HEALTHCHECK_SEED:
        return False
    if int(run.get("steps", -1)) != int(cfg["steps"]):
        return False
    if run.get("config_id") != config_id:
        return False
    if run.get("capacity") != spec["capacity"]:
        return False
    if int(run.get("train_episodes", -1)) != int(spec["train_episodes"]):
        return False
    if int(run.get("param_count", -1)) != int(
            EXPECTED_PARAM_COUNTS[spec["capacity"]]):
        return False
    if int(run.get("value_head_hidden", -1)) != EXPECTED_VALUE_HEAD_HIDDEN:
        return False
    if int(run.get("value_head_param_count", -1)) != (
            EXPECTED_VALUE_HEAD_PARAMS):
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
    active_configs, active_seeds = _active_scope("healthcheck")
    run_status = result.get("run_status", {}) or {}
    before = result.get("integrity_before", {}) or {}
    after = result.get("integrity_after", {}) or {}

    expected_count = len(active_configs) * len(active_seeds)
    found = []
    record_ok = []
    for cid in active_configs:
        runs = _runs_for_config(result, cid)
        for run in runs:
            found.append((cid, run.get("seed")))
            record_ok.append(_run_health_record_ok(run, cid, cfg))
    aligned = (
        len(found) == expected_count
        and all(seed == HEALTHCHECK_SEED for _, seed in found)
        and all(_aligned(result, cid)
                for cid in active_configs))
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
            {"seed": seed, "config_id": cid, "steps": cfg["steps"]}
            for cid in active_configs for seed in active_seeds],
        "checks": checks,
        "note": "health-check runs are separate from the formal 12 runs; a "
                "failed health check stops expansion and no formal batch is "
                "run from partial checks",
    }


def _config_descriptor(tier, cfg):
    capacity = CAPACITY_BY_TIER[tier]
    episodes = EPISODES_BY_TIER[tier]
    arch_text = (
        "TinyJEPA default enc 1024-128-64-32, pred 37-64-32, "
        "reward 37-64-1, dec 32-64-1024, pellet/agenth 32-32-2"
        if capacity == "default" else
        "TinyJEPA expanded enc 1024-256-128-32, pred 37-128-32, "
        "reward 37-128-1, dec 32-128-1024, pellet/agenth 32-32-2")
    return {
        "data_tier": tier,
        "train_episodes": episodes,
        "train_ep_len": cfg["train_ep_len"],
        "train_transitions": episodes * cfg["train_ep_len"],
        "capacity": capacity,
        "architecture": arch_text,
        "expected_param_count": EXPECTED_PARAM_COUNTS[capacity],
    }


def _new_result(mode, cfg, protocol_sha, script_sha, train_data_by_tier,
                t_start):
    active_configs, seeds = _active_scope(mode)
    planned = len(active_configs) * len(seeds)
    if mode == "healthcheck":
        experiment = (
            "user-requested minimal health check for data + capacity "
            "comparison: seed 133 original_residual and "
            "expanded_sadl_residual at 600 steps")
        note = (
            "Technical health check only; separate from the formal 12-run "
            "2x2 comparison (fresh seeds 133-135; original/expanded x "
            "residual/sadl_residual).  It verifies both capacity paths, both "
            "data sizes, both arms, SADL and the value head/planning "
            "pipeline run without technical failure/timeout before "
            "expanding.")
    else:
        experiment = (
            "user-requested data + capacity comparison on fresh seeds "
            "133-135: (64 episodes, default width) vs (256 episodes, "
            "expanded width) x residual vs sadl_residual, 600 training steps")
        note = (
            "Post-hoc, user-specified bounded 2x2 check; NOT the frozen v2 "
            "pre-registered verdict.  Data increases 4x (64 -> 256 episodes, "
            "2048 -> 8192 transitions) and the opt-in world-model capacity "
            "is ~2.06x (default 219,461 vs expanded 451,973 parameters); "
            "input layer 1024 and latent_dim 32 are unchanged, reward/"
            "decoder hidden layers widen 64 -> 128, auxiliary perception "
            "heads stay default, and the evaluation value head stays "
            "hidden=64.  Training is fixed at 600 steps, batch 128, lr 3e-4. "
            "Primary descriptive metric is mean pellets/episode ↑; "
            "pred_norm_mse ↓ / copy baseline / action and value diagnostics "
            "are diagnostic only; no 0.75 floor, no p-value or per-seed "
            "gate.")
    return {
        "mode": mode,
        "experiment": experiment,
        "note": note,
        "protocol_file": PROTOCOL_REL,
        "protocol_sha256": protocol_sha,
        "script_file": "examples/sadl_capacity_compare.py",
        "script_sha256": script_sha,
        "configs": {
            cid: {
                "config_id": cid,
                "train_kwargs": dict(CONFIG_SPECS[cid]["train_kwargs"]),
                "data_tier": CONFIG_SPECS[cid]["data_tier"],
                "train_episodes": CONFIG_SPECS[cid]["train_episodes"],
                "capacity": CONFIG_SPECS[cid]["capacity"],
                "arm": CONFIG_SPECS[cid]["arm"],
            } for cid in active_configs
        },
        "seeds": list(seeds),
        "fixed_config": dict(cfg),
        "config": {
            "steps": cfg["steps"],
            "steps_grid": [cfg["steps"]],
            "batch": cfg["batch"],
            "lr": cfg["lr"],
            "optimizer": "Adam (train.py default)",
            "seeds": list(seeds),
            "sigreg_m": cfg["sigreg_m"],
            "rollout_steps": cfg["rollout_steps"],
            "data_tiers": {
                tier: _config_descriptor(tier, cfg)
                for tier in ("original", "expanded")
            },
            "actual_train_data": {
                tier: {
                    "episodes": EPISODES_BY_TIER[tier],
                    "ep_len": cfg["train_ep_len"],
                    "seed": cfg["train_seed"],
                    "transitions": int(d["actions"].size),
                } for tier, d in train_data_by_tier.items()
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
                                "(2**31-1)",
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
                "param_count": EXPECTED_VALUE_HEAD_PARAMS,
                "trained_on": "train_data latents for the run's data tier "
                              "(64 or 256 episodes); hidden=64 fixed",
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
            "runs_wall_seconds": None,
            "aborted_reason": None,
        },
        "integrity_before": _integrity_snapshot(),
        "config_results": {},
        "capacity_analysis": None,
        "decision": None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--healthcheck", action="store_true",
                        help="run the separate 2-run technical health check "
                             "(seed 133, original_residual and "
                             "expanded_sadl_residual)")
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
    if not _integrity_ok(integrity_before):
        raise SystemExit(
            "frozen historical sha256 mismatch before run; refusing to run")

    cfg = FIXED_CONFIG
    t_start = time.time()
    train_data_by_tier = {}
    for tier in ("original", "expanded"):
        n_ep = EPISODES_BY_TIER[tier]
        print(f"collecting {tier} training data: {n_ep} x "
              f"{cfg['train_ep_len']} (seed {cfg['train_seed']})", flush=True)
        train_data_by_tier[tier] = collect_episodes(
            n_ep, cfg["train_ep_len"], seed=cfg["train_seed"])
    print(f"collecting heldout data: {cfg['eval_episodes']} x "
          f"{cfg['eval_ep_len']} (seed {cfg['eval_seed']})", flush=True)
    heldout = collect_episodes(
        cfg["eval_episodes"], cfg["eval_ep_len"], seed=cfg["eval_seed"])

    result = _new_result(
        mode, cfg, protocol_sha, script_sha, train_data_by_tier, t_start)
    active_configs, seeds = _active_scope(mode)

    for cid in active_configs:
        result["config_results"][cid] = {
            "config_id": cid,
            "config": {
                "train_kwargs": dict(CONFIG_SPECS[cid]["train_kwargs"]),
                "steps": cfg["steps"],
                "data_tier": CONFIG_SPECS[cid]["data_tier"],
                "train_episodes": CONFIG_SPECS[cid]["train_episodes"],
                "capacity": CONFIG_SPECS[cid]["capacity"],
                "arm": CONFIG_SPECS[cid]["arm"],
            },
            "runs": [],
            "summary": {},
            "cost_summary": {},
        }

    t_run_start = time.time()
    aborted_reason = None
    exceeded = False
    for cid in active_configs:
        if aborted_reason is not None or exceeded:
            break
        spec = CONFIG_SPECS[cid]
        train_data = train_data_by_tier[spec["data_tier"]]
        print(f"=== config={cid} capacity={spec['capacity']} "
              f"episodes={spec['train_episodes']} arm={spec['arm']}: "
              f"{spec['train_kwargs']} ===", flush=True)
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
                run = _run_one(cfg, train_data, heldout, cid, seed)
            except Exception as e:  # stop the whole batch immediately
                aborted_reason = (
                    f"run_error at config={cid} seed={seed}: {e!r}")
                print("  " + aborted_reason + "; stopping", flush=True)
                result["config_results"][cid]["runs"].append(
                    {"config_id": cid, "seed": seed,
                     "steps": cfg["steps"], "error": repr(e)})
                break

            m = run["metrics"]
            print(
                f"  seed {seed}: train={run['train_seconds']:.1f}s "
                f"value={run['value_head_seconds']:.1f}s "
                f"diag={run['diagnostics_seconds']:.1f}s "
                f"plan={run['plan_seconds']:.1f}s "
                f"params={run['param_count']} "
                f"pred_norm={m[METRIC_PRED]:.4f} "
                f"pellets={m[METRIC_PLAN]:.3f} "
                f"actfrac="
                f"{m['action_explained_latent_variance_fraction']:.4f} "
                f"actvar="
                f"{m['predictor_action_to_state_variance_ratio']:.4f} "
                f"v_real={m['value_real_corr']:.3f} "
                f"v_imag={m['value_imag1_corr']:.3f} "
                f"z_erank="
                f"{run['representation_diagnostics']['z_effective_rank']:.2f} "
                f"pred_erank="
                f"{run['representation_diagnostics']['pred_z_effective_rank']:.2f}",
                flush=True)
            result["config_results"][cid]["runs"].append(run)
            result["run_status"]["completed_runs"] += 1

            elapsed = time.time() - t_run_start
            if elapsed > cfg["max_seconds"]:
                exceeded = True
                aborted_reason = (
                    "wall_seconds_exceeded_after_run: "
                    f"{elapsed:.3f}s > {cfg['max_seconds']}s")
                print("  " + aborted_reason + "; stopping", flush=True)
                break

    for cid in active_configs:
        cell = result["config_results"][cid]
        runs = cell["runs"]
        cell["summary"] = v2._summary_numeric(runs)
        cell["cost_summary"] = v2._cost_summary(runs)

    expected_ok = all(_aligned(result, cid) for cid in active_configs)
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
    result["capacity_analysis"] = analysis
    if mode == "healthcheck":
        result["integrity_after"] = _integrity_snapshot()
        result["healthcheck"] = validate_healthcheck(result, cfg)
        result["decision"] = None
    else:
        result["decision"] = decide(result, analysis)
        result["integrity_after"] = _integrity_snapshot()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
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

    print("\n=== summary by config "
          "(mean +/- std over seeds 133-135) ===")
    for cid in CONFIG_ORDER:
        cell = result["config_results"][cid]
        summ = cell["summary"]
        print(f"[{cid}] params={cell['runs'][0]['param_count']}"
              if cell["runs"] else f"[{cid}] (no runs)")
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
    for pair, comp in analysis["comparisons"].items():
        print(f"\ncomparison {pair} "
              f"({comp['first_config']} -> {comp['second_config']}):",
              json.dumps(comp["primary_planning_comparison"]))
    print("\ncopy diagnostics:", json.dumps(
        analysis["copy_baseline_diagnostics"]))
    print("\ndecision:", json.dumps(result["decision"]))
    print("status:", json.dumps(status))
    after = result["integrity_after"]
    print("integrity after:",
          after["frozen_key_files_all_unchanged"],
          after["prior_screening_historical_hashes"].get("all_unchanged"),
          after["prior_screening_historical_hashes"].get("count"))


if __name__ == "__main__":
    main()
