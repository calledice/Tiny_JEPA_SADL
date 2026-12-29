"""Stage 1: 2x2 decoupling of training data (4x) and model capacity (~2x).

Pre-registered bounded comparison on fresh seeds 136-138, residual arm only
(no SADL).  See experiments/sadl_decouple_compare/protocol.md.

  * Four configs, fixed order (all arm="residual", pred_residual=True):
      original       train_episodes=64,  capacity=default  (219,461 params)
      data_only      train_episodes=256, capacity=default  (4x data)
      capacity_only  train_episodes=64,  capacity=expanded (~2.06x params)
      both           train_episodes=256, capacity=expanded
  * Fixed training/eval/planning protocol (same as capacity compare):
    600 steps, batch=128, lr=3e-4, sigreg_m=128, rollout_steps=0,
    train_ep_len=32, train_seed=12345, heldout 16x32 seed=54321,
    strict value_only latent-value CEM planning: 24 episodes x 64 steps,
    plan_seed=9000, horizon=4, n_samples=64, n_elite=16, n_iters=3,
    gamma=1.0, value_score_mode="sum", allow_reward=False; value head
    hidden=64, sigma=8.0, imagined=4000, steps=1500, batch=128, lr=1e-3,
    seed=0.
  * Fresh seeds 136, 137, 138; 4 configs x 3 seeds = 12 formal runs.
  * Sole primary criterion: mean latent_value_cem_pellets_per_episode ↑.
    Best world model is selected by the pre-registered rule (highest mean,
    ties broken by lower mean pred_norm_mse ↓, then fewer parameters).
    No 0.75 floor, no p-value threshold, no per-seed-count threshold.
  * Diagnostics only: pred_norm_mse ↓, raw pred/copy MSE, distance,
    action_explained_latent_variance_fraction ↑,
    predictor_action_to_state_variance_ratio ↑, value_real_corr ↑,
    value_imag1_corr ↑, effective ranks, parameter counts, timings.
  * Wall-clock cap: 2400 s for the formal batch including data collection.
  * Health check (--healthcheck): seed 136, configs original and both (the
    two diagonal extremes), written separately to healthcheck.json.  The
    formal batch reruns all 12 runs including those two coordinates.

Run (pure NumPy, PYTHONIOENCODING=utf-8):

    /c/ProgramData/miniforge3/python examples/sadl_decouple_compare.py \
        --healthcheck \
        --out experiments/sadl_decouple_compare/healthcheck.json \
        2>&1 | tee experiments/sadl_decouple_compare/healthcheck.log

    /c/ProgramData/miniforge3/python examples/sadl_decouple_compare.py \
        --out experiments/sadl_decouple_compare/results.json \
        2>&1 | tee experiments/sadl_decouple_compare/run.log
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
import sadl_capacity_compare as cap  # noqa: E402
import sadl_planning_recheck as rk  # noqa: E402
import sadl_v2_compare as v2  # noqa: E402
from tiny_jepa._orby import collect_episodes  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

SEEDS = [136, 137, 138]
HEALTHCHECK_SEED = 136
HEALTHCHECK_CONFIGS = ["original", "both"]

CONFIG_ORDER = ["original", "data_only", "capacity_only", "both"]
CONFIG_SPECS = {
    "original": {
        "config_id": "original",
        "data_tier": "64ep",
        "train_episodes": 64,
        "capacity": "default",
        "arm": "residual",
        "train_kwargs": {"pred_residual": True, "capacity": "default"},
    },
    "data_only": {
        "config_id": "data_only",
        "data_tier": "256ep",
        "train_episodes": 256,
        "capacity": "default",
        "arm": "residual",
        "train_kwargs": {"pred_residual": True, "capacity": "default"},
    },
    "capacity_only": {
        "config_id": "capacity_only",
        "data_tier": "64ep",
        "train_episodes": 64,
        "capacity": "expanded",
        "arm": "residual",
        "train_kwargs": {"pred_residual": True, "capacity": "expanded"},
    },
    "both": {
        "config_id": "both",
        "data_tier": "256ep",
        "train_episodes": 256,
        "capacity": "expanded",
        "arm": "residual",
        "train_kwargs": {"pred_residual": True, "capacity": "expanded"},
    },
}

EXPECTED_TRAIN_EPISODES = {"original": 64, "data_only": 256,
                           "capacity_only": 64, "both": 256}
EXPECTED_CAPACITY = {"original": "default", "data_only": "default",
                     "capacity_only": "expanded", "both": "expanded"}
EXPECTED_PARAM_COUNTS = {"default": 219461, "expanded": 451973}
EXPECTED_VALUE_HEAD_PARAMS = 6337
EXPECTED_VALUE_HEAD_HIDDEN = 64

PROTOCOL_REL = "experiments/sadl_decouple_compare/protocol.md"
RESULTS_REL = "experiments/sadl_decouple_compare/results.json"
HEALTHCHECK_REL = "experiments/sadl_decouple_compare/healthcheck.json"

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
    "train_episodes_low": 64,
    "train_episodes_high": 256,
    "data_multiplier": 4,
    "train_ep_len": 32,
    "train_seed": 12345,
    "eval_episodes": 16,
    "eval_ep_len": 32,
    "eval_seed": 54321,
    "plan_episodes": 24,
    "plan_ep_len": 64,
    "plan_seed": 9000,
    "plan_horizon": 4,
    "plan_n_samples": 64,
    "plan_n_elite": 16,
    "plan_n_iters": 3,
    "plan_gamma": 1.0,
    "value_score_mode": "sum",
    "allow_reward": False,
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

# Existing frozen artifacts: rk.FROZEN_HASHES (7) + budget artifacts (7)
# from cap.FROZEN_HASHES, plus all capacity-compare artifacts/scripts/tests
# and the capacity implementation files (read-only for this experiment).
FROZEN_HASHES = dict(cap.FROZEN_HASHES)
FROZEN_HASHES.update({
    "experiments/sadl_capacity_compare/protocol.md":
        "7545b20a2ee6106993b8f133ef6375e89178be37242b4b878f64f1add3dfa8b9",
    "experiments/sadl_capacity_compare/results.json":
        "2713e461c0debf560629b9484323756e26836d34aa073f1fdfd2148108560710",
    "experiments/sadl_capacity_compare/healthcheck.json":
        "8a69f0f23e1dd084260726d9861a344f04d054e26e9534c95d39d05857a88ce4",
    "experiments/sadl_capacity_compare/report.md":
        "423d8d4b300d3f917e092b04e3dc3cb9ecc96e8fae076b2027b079dd39d879d0",
    "experiments/sadl_capacity_compare/summary_table.csv":
        "a402679aab461a143a64cf22168557b42d3442e98903710835f4bb477d212a6f",
    "experiments/sadl_capacity_compare/per_seed_metrics.csv":
        "0cf451d384556de83023f71016f166344925402b86f9a8ea3a47c9555e4a919e",
    "experiments/sadl_capacity_compare/capacity_planning_summary.png":
        "b2cf9a99f933013f29743ef15f444166679caf7f4f075d16d91c9e563246c193",
    "experiments/sadl_capacity_compare/make_summary.py":
        "9375789aa906c19f1f9e22318ac1197664fe332d8824a627728f1bc64067074f",
    "experiments/sadl_capacity_compare/run.log":
        "fb6aa4e6ebac5fe5cd77dcdf545ef0a00ab262a191f66557fede2b342057b586",
    "experiments/sadl_capacity_compare/healthcheck.log":
        "c841bc8be6a674044556b261a50d5c3df92a120795c180ae0fb54686ee3585a2",
    "experiments/sadl_capacity_compare/make_summary.log":
        "86c194d46173c2e019a00f0b577b8771e91ec0b3c3c49086b33e474d2ad3ca76",
    "experiments/sadl_capacity_compare/test_run.log":
        "d584285ff08c3f9dfc9a1086397b16073cb0f17b7afab6b1e92f842a329fe621",
    "examples/sadl_capacity_compare.py":
        "7f5cefea7048b2eb6efc56ff01d8b1a4caddce220b2d39d800a840d2e9fe5a2e",
    "tests/test_sadl_capacity_compare.py":
        "cadfb6e2caadcd474414b15700569606ebcf07267c78759e739fccd39727d384",
    "tests/test_sadl_capacity_compare_artifacts.py":
        "3dcc43b8fd1f7202960130055451cb4349dcb8f3cbe1d3af8e0b20dc98f2e187",
    "tiny_jepa/model.py":
        "f131c19d5a23503288c0f9047b055d7a1bee29bb2f530e840a6eaf150a0b6e35",
    "tiny_jepa/train.py":
        "b3a3ec5a2960c427ca8c7ffc82003689e538b8b1807d130d09e2f5dd1c6f958e",
})
_sha = rk._sha

PAIR_COMPARISONS = {
    "data_only_vs_original": ("original", "data_only"),
    "both_vs_capacity_only": ("capacity_only", "both"),
    "capacity_only_vs_original": ("original", "capacity_only"),
    "both_vs_data_only": ("data_only", "both"),
    "both_vs_original": ("original", "both"),
    "data_only_vs_capacity_only": ("capacity_only", "data_only"),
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

SELECTION_RULE = (
    "Across all 4 configs (3 seeds each), select the config with the highest "
    "mean latent_value_cem_pellets_per_episode ↑ (mean over seeds). Ties "
    "within 1e-12 are broken by lower mean pred_norm_mse ↓; if still tied, "
    "by fewer world-model parameters; if still tied, by fixed config order "
    "(original, data_only, capacity_only, both). No other metric is used."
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
    spec = CONFIG_SPECS[config_id]
    return (
        [int(r.get("seed", -1)) for r in runs] == expected
        and all(
            isinstance(r.get("metrics"), dict)
            and METRIC_PLAN in r["metrics"]
            and METRIC_PRED in r["metrics"]
            and METRIC_PRED_RAW in r["metrics"]
            and METRIC_COPY_RAW in r["metrics"]
            and int(r.get("param_count", -1))
            == EXPECTED_PARAM_COUNTS[spec["capacity"]]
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


def _mean_compare(first_runs, second_runs, metric, higher_is_better):
    """Descriptive mean comparison only (no p-value, no gate)."""
    a = np.asarray([r["metrics"][metric] for r in first_runs],
                   dtype=np.float64)
    b = np.asarray([r["metrics"][metric] for r in second_runs],
                   dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired runs must have the same shape")
    diffs = (b - a) if higher_is_better else (a - b)
    return {
        "first_config_mean": float(a.mean()),
        "second_config_mean": float(b.mean()),
        "first_config_std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "second_config_std": float(b.std(ddof=1)) if b.size > 1 else 0.0,
        "second_minus_first_mean": float(b.mean() - a.mean()),
        "mean_difference_improvement_direction": float(diffs.mean()),
        "higher_is_better": bool(higher_is_better),
        "note": "descriptive mean comparison only; no p-value, no gate",
    }


def compute_analysis(result):
    """Compute per-config means and descriptive comparisons.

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
            "criterion": "compare config means; no 0.75 floor, no p-value, "
                         "no per-seed-count threshold",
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
            "primary_planning_comparison": _mean_compare(
                first_runs, second_runs, METRIC_PLAN, higher_is_better=True),
            "diagnostic_comparisons": {},
        }
        for metric, higher_is_better in DIAGNOSTIC_COMPARISON_METRICS:
            comp["diagnostic_comparisons"][metric] = _mean_compare(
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


def select_best_from_means(mean_pellets, mean_pred_norm, param_counts,
                           order=CONFIG_ORDER, tie_tol=TIE_TOL):
    """Pure pre-registered best-world-model selection rule.

    Rule: highest mean pellets/episode ↑; ties (within tie_tol) broken by
    lower mean pred_norm_mse ↓; still tied by fewer parameters; still tied
    by fixed config order.  Inputs are dicts keyed by config id.
    """
    for cid in order:
        if cid not in mean_pellets or cid not in mean_pred_norm \
                or cid not in param_counts:
            raise KeyError(f"missing selection input for {cid}")
    max_plan = max(float(mean_pellets[cid]) for cid in order)
    stage1 = [cid for cid in order
              if abs(float(mean_pellets[cid]) - max_plan) <= tie_tol]
    if len(stage1) > 1:
        min_pred = min(float(mean_pred_norm[cid]) for cid in stage1)
        stage2 = [cid for cid in stage1
                  if abs(float(mean_pred_norm[cid]) - min_pred) <= tie_tol]
    else:
        stage2 = list(stage1)
    if len(stage2) > 1:
        min_params = min(int(param_counts[cid]) for cid in stage2)
        stage3 = [cid for cid in stage2
                  if int(param_counts[cid]) == min_params]
    else:
        stage3 = list(stage2)
    selected = stage3[0]
    if len(stage1) == 1:
        reason = "unique_highest_mean_pellets_per_episode"
    elif len(stage2) == 1:
        reason = "tie_on_mean_pellets_broken_by_lower_mean_pred_norm_mse"
    elif len(stage3) == 1:
        reason = ("tie_on_mean_pellets_and_pred_norm_mse_broken_by_fewer_"
                  "parameters")
    elif len(stage3) < len(stage2):
        reason = ("tie_on_mean_pellets_and_pred_norm_mse_narrowed_by_fewer_"
                  "parameters_then_fixed_config_order")
    else:
        reason = "tie_broken_by_fixed_config_order"
    return {
        "selected_config_id": selected,
        "selection_reason": reason,
        "selection_rule": SELECTION_RULE,
        "tie_tolerance": tie_tol,
        "fixed_config_order": list(order),
        "stages": {
            "1_highest_mean_pellets_candidates": stage1,
            "2_lower_mean_pred_norm_mse_candidates": stage2,
            "3_fewer_parameters_candidates": stage3,
        },
        "inputs": {
            "mean_pellets_per_episode": {
                cid: float(mean_pellets[cid]) for cid in order},
            "mean_pred_norm_mse": {
                cid: float(mean_pred_norm[cid]) for cid in order},
            "param_count": {cid: int(param_counts[cid]) for cid in order},
        },
    }


def select_best_world_model(result, analysis=None):
    """Apply the pre-registered selection rule if the formal batch is complete."""
    if analysis is None:
        analysis = result.get("decouple_analysis")
    if analysis is None:
        analysis = compute_analysis(result)
    run_status = result.get("run_status", {}) or {}
    complete = bool(
        result.get("mode", "formal") == "formal"
        and run_status.get("complete")
        and analysis.get("all_configs_complete"))
    if not complete:
        return {
            "status": "INCOMPLETE",
            "selected_config_id": None,
            "selection_rule": SELECTION_RULE,
            "tie_tolerance": TIE_TOL,
            "selection": None,
            "selected_config": None,
        }
    by = analysis["by_config"]
    mean_pellets = {
        cid: by[cid]["arm_means"][METRIC_PLAN]["mean"] for cid in CONFIG_ORDER}
    mean_pred = {
        cid: by[cid]["arm_means"][METRIC_PRED]["mean"] for cid in CONFIG_ORDER}
    params = {cid: int(by[cid]["param_count"]) for cid in CONFIG_ORDER}
    selection = select_best_from_means(mean_pellets, mean_pred, params)
    selected = selection["selected_config_id"]
    spec = CONFIG_SPECS[selected]
    return {
        "status": "SELECTED",
        "selected_config_id": selected,
        "selection_rule": SELECTION_RULE,
        "tie_tolerance": TIE_TOL,
        "selection": selection,
        "selected_config": {
            "config_id": selected,
            "train_episodes": int(spec["train_episodes"]),
            "train_transitions": int(spec["train_episodes"]
                                      * FIXED_CONFIG["train_ep_len"]),
            "capacity": spec["capacity"],
            "param_count": int(params[selected]),
            "arm": spec["arm"],
            "train_kwargs": dict(spec["train_kwargs"]),
        },
        "selected_metrics": {
            "mean_pellets_per_episode": float(mean_pellets[selected]),
            "mean_pred_norm_mse": float(mean_pred[selected]),
            "param_count": int(params[selected]),
        },
    }


def decide(result, analysis=None):
    """Descriptive 2x2 factor verdict + pre-registered best-world-model rule.

    Uses ONLY config-mean pellets/episode ↑ comparisons with tolerance
    1e-12.  Diagnostics never gate anything.  No 0.75 floor, no p-value,
    no per-seed-count threshold.
    """
    if analysis is None:
        analysis = result.get("decouple_analysis")
    if analysis is None:
        analysis = compute_analysis(result)
    run_status = result.get("run_status", {}) or {}
    complete = bool(
        result.get("mode", "formal") == "formal"
        and run_status.get("complete")
        and analysis.get("all_configs_complete"))
    best = select_best_world_model(result, analysis)
    if not complete:
        return {
            "verdict": "INCOMPLETE",
            "complete": False,
            "factor_verdict": "INCOMPLETE",
            "data_effect_default_capacity": None,
            "data_effect_expanded_capacity": None,
            "data_main_effect": None,
            "capacity_effect_64_episodes": None,
            "capacity_effect_256_episodes": None,
            "capacity_main_effect": None,
            "interaction_primary_descriptive": None,
            "data_only_vs_capacity_only": None,
            "single_factor_verdict": "INCOMPLETE",
            "best_world_model_selection": best,
            "criterion": "incomplete runs; no statement is made from "
                         "partial results",
            "tie_tolerance": TIE_TOL,
        }

    data_by_cap = {
        "default_capacity": _planning_diff(
            analysis, "data_only_vs_original"),
        "expanded_capacity": _planning_diff(
            analysis, "both_vs_capacity_only"),
    }
    cap_by_ep = {
        "64_episodes": _planning_diff(
            analysis, "capacity_only_vs_original"),
        "256_episodes": _planning_diff(
            analysis, "both_vs_data_only"),
    }
    data_main = float(np.mean(list(data_by_cap.values())))
    cap_main = float(np.mean(list(cap_by_ep.values())))
    interaction = float(
        data_by_cap["expanded_capacity"] - data_by_cap["default_capacity"])
    data_only_minus_cap_only = _planning_diff(
        analysis, "data_only_vs_capacity_only")
    data_pos = bool(data_main > TIE_TOL)
    cap_pos = bool(cap_main > TIE_TOL)
    if data_pos and cap_pos:
        factor_verdict = "BOTH_DATA_AND_CAPACITY_EFFECTIVE_DESCRIPTIVE"
    elif data_pos:
        factor_verdict = "DATA_ONLY_EFFECTIVE_DESCRIPTIVE"
    elif cap_pos:
        factor_verdict = "CAPACITY_ONLY_EFFECTIVE_DESCRIPTIVE"
    else:
        factor_verdict = "NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE"
    if data_only_minus_cap_only > TIE_TOL:
        single_factor_verdict = "DATA_ONLY_BETTER_THAN_CAPACITY_ONLY"
    elif data_only_minus_cap_only < -TIE_TOL:
        single_factor_verdict = "CAPACITY_ONLY_BETTER_THAN_DATA_ONLY"
    else:
        single_factor_verdict = "DATA_ONLY_TIED_WITH_CAPACITY_ONLY"

    return {
        "verdict": factor_verdict,
        "complete": True,
        "factor_verdict": factor_verdict,
        "data_effect_default_capacity": float(
            data_by_cap["default_capacity"]),
        "data_effect_expanded_capacity": float(
            data_by_cap["expanded_capacity"]),
        "data_effects_by_capacity": data_by_cap,
        "data_main_effect": data_main,
        "data_main_effect_positive": data_pos,
        "capacity_effect_64_episodes": float(cap_by_ep["64_episodes"]),
        "capacity_effect_256_episodes": float(cap_by_ep["256_episodes"]),
        "capacity_effects_by_episodes": cap_by_ep,
        "capacity_main_effect": cap_main,
        "capacity_main_effect_positive": cap_pos,
        "interaction_primary_descriptive": interaction,
        "data_only_vs_capacity_only": float(data_only_minus_cap_only),
        "single_factor_verdict": single_factor_verdict,
        "best_world_model_selection": best,
        "factor_verdict_rule": (
            "data_main_effect = mean(data_only-original, "
            "both-capacity_only); capacity_main_effect = "
            "mean(capacity_only-original, both-data_only); using mean "
            "latent_value_cem_pellets_per_episode ↑ with tolerance 1e-12. "
            "Each is positive iff > 1e-12. Both positive -> "
            "BOTH_DATA_AND_CAPACITY_EFFECTIVE_DESCRIPTIVE; only data -> "
            "DATA_ONLY_EFFECTIVE_DESCRIPTIVE; only capacity -> "
            "CAPACITY_ONLY_EFFECTIVE_DESCRIPTIVE; neither -> "
            "NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE."),
        "criterion": (
            "descriptive only: config-mean latent_value_cem_pellets_per_"
            "episode ↑; no 0.75 floor, no p-value, no per-seed-count "
            "threshold; pred_norm_mse ↓ and all other metrics are "
            "diagnostic only"),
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


def _config_descriptor(config_id, cfg):
    spec = CONFIG_SPECS[config_id]
    capacity = spec["capacity"]
    arch_text = (
        "TinyJEPA default enc 1024-128-64-32, pred 37-64-32, "
        "reward 37-64-1, dec 32-64-1024, pellet/agenth 32-32-2"
        if capacity == "default" else
        "TinyJEPA expanded enc 1024-256-128-32, pred 37-128-32, "
        "reward 37-128-1, dec 32-128-1024, pellet/agenth 32-32-2")
    return {
        "config_id": config_id,
        "train_episodes": int(spec["train_episodes"]),
        "train_ep_len": cfg["train_ep_len"],
        "train_transitions": int(spec["train_episodes"]
                                 * cfg["train_ep_len"]),
        "capacity": capacity,
        "architecture": arch_text,
        "expected_param_count": EXPECTED_PARAM_COUNTS[capacity],
        "arm": spec["arm"],
    }


def _new_result(mode, cfg, protocol_sha, script_sha, train_data_by_episodes,
                actual_train):
    active_configs, seeds = _active_scope(mode)
    planned = len(active_configs) * len(seeds)
    if mode == "healthcheck":
        experiment = (
            "user-requested minimal health check for 2x2 data/capacity "
            "decoupling: seed 136 original and both at 600 steps")
        note = (
            "Technical health check only; separate from the formal 12-run "
            "2x2 decoupling comparison (fresh seeds 136-138; residual only; "
            "original/data_only/capacity_only/both). It verifies both "
            "capacity paths, both data sizes and the value head/planning "
            "pipeline run without technical failure/timeout before "
            "expanding.")
    else:
        experiment = (
            "user-requested 2x2 decoupling of data 4x (64 vs 256 episodes) "
            "and capacity ~2x (default 219,461 vs expanded 451,973 params) "
            "on fresh seeds 136-138, residual only, 600 training steps")
        note = (
            "Post-hoc, user-specified bounded 2x2 decoupling; NOT the frozen "
            "v2 pre-registered verdict. All four cells use residual arm only "
            "(pred_residual=True, no SADL), 600 steps, batch 128, lr 3e-4, "
            "rollout_steps=0, sigreg_m=128. Primary descriptive metric is "
            "mean pellets/episode ↑; best world model is selected by the "
            "pre-registered mean rule (highest mean pellets; ties by lower "
            "mean pred_norm_mse ↓; then fewer parameters). pred_norm_mse ↓, "
            "copy baseline, action/value diagnostics are diagnostic only; no "
            "0.75 floor, no p-value or per-seed gate.")
    return {
        "mode": mode,
        "experiment": experiment,
        "note": note,
        "protocol_file": PROTOCOL_REL,
        "protocol_sha256": protocol_sha,
        "script_file": "examples/sadl_decouple_compare.py",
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
            "design_2x2": {
                "factors": {
                    "data_episodes": {
                        "low": cfg["train_episodes_low"],
                        "high": cfg["train_episodes_high"],
                        "multiplier": cfg["data_multiplier"],
                    },
                    "capacity": {
                        "default_params": EXPECTED_PARAM_COUNTS["default"],
                        "expanded_params": EXPECTED_PARAM_COUNTS["expanded"],
                        "ratio": float(
                            EXPECTED_PARAM_COUNTS["expanded"]
                            / EXPECTED_PARAM_COUNTS["default"]),
                    },
                },
                "cells": {
                    cid: _config_descriptor(cid, cfg) for cid in CONFIG_ORDER},
            },
            "actual_train_data": {
                str(n): {
                    "episodes": int(n),
                    "ep_len": cfg["train_ep_len"],
                    "seed": cfg["train_seed"],
                    "transitions": int(actual_train[int(n)]["actions"].size),
                } for n in sorted(actual_train)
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
                "scoring": "value_only",
                "horizon": cfg["plan_horizon"],
                "n_samples": cfg["plan_n_samples"],
                "n_elite": cfg["plan_n_elite"],
                "n_iters": cfg["plan_n_iters"],
                "gamma": cfg["plan_gamma"],
                "value_score_mode": cfg["value_score_mode"],
                "allow_reward": bool(cfg["allow_reward"]),
                "candidate_rollouts_per_decision": (
                    cfg["plan_n_samples"] * cfg["plan_n_iters"]),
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
        "decouple_analysis": None,
        "decision": None,
        "best_world_model": None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--healthcheck", action="store_true",
                        help="run the separate 2-run technical health check "
                             "(seed 136, original and both)")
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
    train_data_by_episodes = {}
    for n_ep in (cfg["train_episodes_low"], cfg["train_episodes_high"]):
        print(f"collecting training data: {n_ep} x {cfg['train_ep_len']} "
              f"(seed {cfg['train_seed']})", flush=True)
        train_data_by_episodes[n_ep] = collect_episodes(
            n_ep, cfg["train_ep_len"], seed=cfg["train_seed"])
    print(f"collecting heldout data: {cfg['eval_episodes']} x "
          f"{cfg['eval_ep_len']} (seed {cfg['eval_seed']})", flush=True)
    heldout = collect_episodes(
        cfg["eval_episodes"], cfg["eval_ep_len"], seed=cfg["eval_seed"])

    result = _new_result(
        mode, cfg, protocol_sha, script_sha, train_data_by_episodes,
        train_data_by_episodes)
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
        train_data = train_data_by_episodes[spec["train_episodes"]]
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
                f"dist={m[METRIC_DIST]:.1f} "
                f"actfrac="
                f"{m['action_explained_latent_variance_fraction']:.4f} "
                f"v_real={m['value_real_corr']:.3f} "
                f"v_imag={m['value_imag1_corr']:.3f} "
                f"z_erank="
                f"{run['representation_diagnostics']['z_effective_rank']:.2f}",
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
    result["decouple_analysis"] = analysis
    if mode == "healthcheck":
        result["integrity_after"] = _integrity_snapshot()
        result["healthcheck"] = validate_healthcheck(result, cfg)
        result["decision"] = None
        result["best_world_model"] = None
    else:
        result["decision"] = decide(result, analysis)
        result["best_world_model"] = result["decision"][
            "best_world_model_selection"]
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
          "(mean +/- std over seeds 136-138) ===")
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
              f"({comp['first_config']} -> {comp['second_config']}): "
              f"primary={comp['primary_planning_comparison']}")
    print("\ndecision:", json.dumps(result["decision"]))
    print("status:", json.dumps(status))
    after = result["integrity_after"]
    print("integrity after:",
          after["frozen_key_files_all_unchanged"],
          after["prior_screening_historical_hashes"].get("all_unchanged"),
          after["prior_screening_historical_hashes"].get("count"))


if __name__ == "__main__":
    main()
