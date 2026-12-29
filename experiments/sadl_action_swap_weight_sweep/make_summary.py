"""Build Stage-6 action-swap weight-sweep CSVs, figure and healthcheck parity.

Reads the completed formal ``results.json`` (seeds 150-152; four world-model
arms ``weight_0.0``, ``weight_0.1``, ``weight_0.25``, ``weight_0.5`` x two
readouts ``value_only_h256`` and ``reward_plus_value_h64`` = 12 models, 24
planning runs) and the separate seed-150 technical ``healthcheck.json``;
validates structure/integrity/pre-registered decision; writes:

  * summary_table.csv               (8 cells: mean +/- sample std over seeds)
  * weight_contrasts.csv            (2 readouts x 4 weights vs weight=0.0)
  * per_seed_metrics.csv            (24 planning runs)
  * model_diagnostics.csv           (12 world models: arm/seed diagnostics)
  * action_swap_weight_sweep.png    (9-panel weight sweep figure)
  * healthcheck_parity.json         (healthcheck vs formal seed 150,
                                     timings excluded, expected diff 0.0)

Run (pure numpy + matplotlib):
    /c/ProgramData/miniforge3/python \
        experiments/sadl_action_swap_weight_sweep/make_summary.py
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sadl_action_swap_weight_sweep as asw  # noqa: E402

RESULTS = os.path.join(HERE, "results.json")
HEALTHCHECK = os.path.join(HERE, "healthcheck.json")
SUMMARY_CSV = os.path.join(HERE, "summary_table.csv")
CONTRAST_CSV = os.path.join(HERE, "weight_contrasts.csv")
PER_SEED_CSV = os.path.join(HERE, "per_seed_metrics.csv")
MODEL_CSV = os.path.join(HERE, "model_diagnostics.csv")
FIGURE = os.path.join(HERE, "action_swap_weight_sweep.png")
PARITY_JSON = os.path.join(HERE, "healthcheck_parity.json")

ARM_ORDER = list(asw.ARM_ORDER)
SCORER_ORDER = list(asw.SCORER_ORDER)
CELL_ORDER = list(asw.CELL_ORDER)
BASELINE_ARM = asw.BASELINE_ARM

TIMING_KEYS = (
    "train_seconds",
    "total_seed_seconds",
    "value_head_train_seconds",
    "plan_seconds",
    "wall_seconds",
    "runs_wall_seconds",
    "data_seconds",
)


def _sha(path):
    return asw._sha(path)


def _models_for_seed(res, seed):
    return sorted(
        [m for m in (res.get("models") or [])
         if m.get("status") == "completed"
         and int(m.get("seed", -1)) == int(seed)],
        key=lambda m: ARM_ORDER.index(m["arm"]))


def validate_healthcheck_document(hc):
    errors = []
    if hc.get("mode") != "healthcheck":
        errors.append("healthcheck mode mismatch")
    stored = hc.get("healthcheck") or {}
    recomputed = asw.validate_healthcheck(hc, asw.FIXED_CONFIG)
    if recomputed.get("passed") is not True:
        errors.append(
            "healthcheck validator failed: "
            + ", ".join(k for k, v in recomputed.get("checks", {}).items()
                        if not v)
            + f" errors={recomputed.get('errors')}")
    if stored.get("passed") is not True:
        errors.append("stored healthcheck.passed is not true")
    if stored.get("errors"):
        errors.append(f"stored healthcheck.errors={stored['errors']}")
    if recomputed.get("checks") != stored.get("checks"):
        errors.append("stored vs recomputed healthcheck checks differ")
    if errors:
        raise SystemExit(
            "healthcheck validation failed: " + "; ".join(errors))


def validate_results(res):
    """Raise SystemExit on any structural/integrity/decision problem."""
    errors = []
    if res.get("mode") != "formal":
        errors.append("mode is not formal")
    status = res.get("run_status", {}) or {}
    if status.get("complete") is not True:
        errors.append("run_status.complete is not true")
    if status.get("aborted_reason") is not None:
        errors.append(f"aborted_reason={status.get('aborted_reason')!r}")
    if status.get("exceeded"):
        errors.append("wall-clock exceeded")
    if int(status.get("planned_runs", -1)) != 24:
        errors.append("planned_runs != 24")
    if int(status.get("completed_runs", -1)) != 24:
        errors.append("completed_runs != 24")
    if not (asw._is_finite_num(status.get("wall_seconds"))
            and float(status["wall_seconds"])
            <= float(asw.FIXED_CONFIG["max_seconds"])):
        errors.append("wall_seconds exceeds cap or missing")
    if [int(s) for s in res.get("seeds", [])] != asw.SEEDS:
        errors.append("seeds mismatch")
    if list(res.get("arm_order") or []) != ARM_ORDER:
        errors.append("arm_order mismatch")
    if list(res.get("scorer_order") or []) != SCORER_ORDER:
        errors.append("scorer_order mismatch")
    if list(res.get("cell_order") or []) != CELL_ORDER:
        errors.append("cell_order mismatch")
    if list((res.get("cell_results") or {}).keys()) != CELL_ORDER:
        errors.append("cell_results key order mismatch")
    if res.get("fixed_config") != asw.FIXED_CONFIG:
        errors.append("fixed_config mismatch")
    if res.get("world_model_base") != asw.WORLD_MODEL_BASE:
        errors.append("world_model_base mismatch")
    if res.get("arm_specs") != asw._arm_payload():
        errors.append("arm_specs mismatch")
    if res.get("primary_option_id") != asw.PRIMARY_OPTION:
        errors.append("primary_option_id mismatch")
    if res.get("secondary_option_id") != asw.SECONDARY_OPTION:
        errors.append("secondary_option_id mismatch")
    if res.get("seeds_for_formal") != list(asw.SEEDS):
        errors.append("seeds_for_formal mismatch")
    if res.get("value_hiddens") != list(asw.VALUE_HIDDENS):
        errors.append("value_hiddens mismatch")

    inter = res.get("intervention") or {}
    if inter.get("single_variable") != "action_swap_weight":
        errors.append("intervention single_variable mismatch")
    if inter.get("baseline_arm") != BASELINE_ARM:
        errors.append("intervention baseline_arm mismatch")
    if inter.get("baseline_weight") != 0.0:
        errors.append("intervention baseline_weight mismatch")
    if inter.get("weights") != list(asw.ARM_WEIGHTS):
        errors.append("intervention weights mismatch")
    if inter.get("arms") != ARM_ORDER:
        errors.append("intervention arms mismatch")
    if inter.get("arm_weights") != {
            arm: float(asw.ARM_SPECS[arm]["action_swap_weight"])
            for arm in ARM_ORDER}:
        errors.append("intervention arm_weights mismatch")
    if inter.get("action_swap_tau") != 1.0:
        errors.append("intervention action_swap_tau mismatch")
    if inter.get("sadl_enabled") is not False:
        errors.append("intervention sadl_enabled mismatch")
    if inter.get("baseline_pred_action_swap") is not False:
        errors.append("intervention baseline_pred_action_swap mismatch")
    if inter.get("arm_train_kwargs_differ_only_in") != [
            "pred_action_swap", "action_swap_weight"]:
        errors.append("intervention train kwargs diff declaration mismatch")
    if inter.get("active_weight_arms_differ_only_in") != [
            "action_swap_weight"]:
        errors.append(
            "intervention active-weight train kwargs diff declaration "
            "mismatch")
    # Empirically verify the single-variable structure of ARM_SPECS.
    base_kw = asw.ARM_SPECS[BASELINE_ARM]["train_kwargs"]
    if base_kw.get("pred_action_swap") is not False or \
            base_kw.get("action_swap_weight") != 0.0 or \
            base_kw.get("action_swap_tau") != 1.0:
        errors.append("baseline train_kwargs not inert weight=0.0")
    for arm in ARM_ORDER:
        kw = asw.ARM_SPECS[arm]["train_kwargs"]
        diff = sorted(k for k in set(kw) | set(base_kw)
                      if kw.get(k) != base_kw.get(k))
        if arm == BASELINE_ARM:
            if diff:
                errors.append("baseline train_kwargs differ from itself")
        else:
            if diff != ["action_swap_weight", "pred_action_swap"]:
                errors.append(
                    f"{arm} train_kwargs differ from baseline in {diff}")
            if kw.get("pred_action_swap") is not True or \
                    kw.get("action_swap_weight") != float(
                        asw.ARM_SPECS[arm]["action_swap_weight"]):
                errors.append(f"{arm} active weight kwargs mismatch")
    active = [a for a in ARM_ORDER if a != BASELINE_ARM]
    for i, a in enumerate(active):
        ka = asw.ARM_SPECS[a]["train_kwargs"]
        for b in active[i + 1:]:
            kb = asw.ARM_SPECS[b]["train_kwargs"]
            diff = sorted(k for k in set(ka) | set(kb)
                          if ka.get(k) != kb.get(k))
            if diff != ["action_swap_weight"]:
                errors.append(
                    f"active arms {a}/{b} differ in {diff} (expected only "
                    "action_swap_weight)")

    models = res.get("models") or []
    expected_model_keys = [(arm, s) for s in asw.SEEDS
                           for arm in ARM_ORDER]
    seen = [(m.get("arm"), int(m.get("seed", -1))) for m in models]
    if sorted(seen, key=str) != sorted(expected_model_keys, key=str):
        errors.append("model arm/seed alignment mismatch")
    for model in models:
        if not asw._model_record_ok(
                model, asw.FIXED_CONFIG, int(model.get("seed", -1))):
            errors.append(
                f"model record invalid arm={model.get('arm')} "
                f"seed={model.get('seed')}")
    if not asw._models_aligned(res):
        errors.append("models not aligned")

    for cell in CELL_ORDER:
        runs = asw._runs_for_cell(res, cell)
        if [int(r.get("seed", -1)) for r in runs] != asw.SEEDS:
            errors.append(f"{cell}: seed alignment mismatch")
        if not asw._cell_aligned(res, cell):
            errors.append(f"{cell}: cell not aligned")
        for run in runs:
            if not asw._run_record_ok(
                    run, cell, asw.FIXED_CONFIG, int(run.get("seed", -1))):
                errors.append(
                    f"{cell}: invalid run seed={run.get('seed')}")
        cell_summary = ((res.get("cell_results") or {}).get(cell) or {}).get(
            "summary") or {}
        if asw.METRIC_PLAN not in cell_summary \
                or asw.METRIC_DIST not in cell_summary:
            errors.append(f"{cell}: missing summary metrics")

    if res.get("protocol_sha256") != _sha(
            os.path.join(ROOT, asw.PROTOCOL_REL)):
        errors.append("protocol sha256 mismatch")
    if res.get("script_sha256") != _sha(
            os.path.join(EXAMPLES, "sadl_action_swap_weight_sweep.py")):
        errors.append("script sha256 mismatch")
    if not asw._integrity_ok(res.get("integrity_before", {}) or {}):
        errors.append("integrity_before not ok")
    if not asw._integrity_ok(res.get("integrity_after", {}) or {}):
        errors.append("integrity_after not ok")
    if not asw._result_complete(res, asw.FIXED_CONFIG):
        errors.append("result_complete false")
    analysis = res.get("analysis")
    if not isinstance(analysis, dict):
        errors.append("analysis missing")
    else:
        ok_a, info = asw._analysis_matches(res, asw.FIXED_CONFIG)
        if not ok_a:
            errors.append(
                "analysis != recomputed analysis: "
                f"{info.get('issues', [])[:3]}")
    dec = res.get("decision", {}) or {}
    if dec.get("complete") is not True:
        errors.append("decision not complete")
    else:
        recomputed = asw.decide(res, analysis)
        diff = asw.s3._compare_exact(recomputed, dec, prefix="decision")
        if not diff["all_exact"]:
            errors.append(
                "decision != recomputed pre-registered decision: "
                f"{diff['issues'][:3]}")
        if dec.get("verdict") not in (
                asw.VERDICT_BEST, asw.VERDICT_NO_WEIGHT):
            errors.append(f"unexpected verdict {dec.get('verdict')!r}")
        if dec.get("best_weight") not in list(asw.ARM_WEIGHTS):
            errors.append(f"unexpected best_weight {dec.get('best_weight')!r}")
    if res.get("healthcheck") is not None:
        errors.append("formal results unexpectedly embeds healthcheck block")
    if errors:
        raise SystemExit("results validation failed: " + "; ".join(errors))


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.10g}"
    return str(value)


def _stat_pair(stats):
    if stats is None:
        return "", ""
    return f"{float(stats['mean']):.10g}", f"{float(stats['std']):.10g}"


def _write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_csvs(res):
    analysis = res["analysis"]
    by = analysis["by_scorer"]
    dec = res["decision"]
    model_by = analysis["model_level_by_arm"]

    # 1. summary_table.csv (8 cells, metrics + diagnostics mean/std)
    sfields = [
        "cell_id", "arm", "action_swap_weight ↔", "option_id", "scorer",
        "value_head_hidden", "readout_role", "seeds_n"]
    diag_metrics = [
        (asw.METRIC_PLAN, "planning_pellets_per_episode ↑"),
        (asw.METRIC_DIST, "planning_mean_distance_px ↓"),
        (asw.METRIC_VALUE_REAL, "value_real_corr ↑"),
        (asw.METRIC_VALUE_IMAG, "value_imag1_corr ↑"),
        (asw.METRIC_REWARD_CORR, "reward_head_corr ↑"),
        (asw.METRIC_REWARD_AUC, "reward_head_auc ↑"),
        (asw.METRIC_REWARD_R2, "reward_head_r2 ↑"),
        (asw.METRIC_REWARD_MSE, "reward_head_mse ↓"),
        (asw.METRIC_PRED, "pred_norm_mse ↓"),
        (asw.METRIC_PRED_RAW, "pred_mse_1step ↓"),
        (asw.METRIC_COPY_RAW, "copy_latent_mse_1step ↓"),
        (asw.METRIC_ACTION_EXPLAINED,
         "action_explained_latent_variance_fraction ↑"),
        (asw.METRIC_ACTION_TO_STATE,
         "predictor_action_to_state_variance_ratio ↑"),
        (asw.METRIC_SWAP_GAP, "predictor_action_swap_mse_gap ↑"),
        (asw.METRIC_SWAP_GAP_NORM,
         "predictor_action_swap_mse_gap_normalized ↑"),
        (asw.METRIC_SWAP_TRUE_MSE, "predictor_action_swap_true_mse ↓"),
        (asw.METRIC_SWAP_OTHER_MSE, "predictor_action_swap_other_mse ↓"),
        ("z_effective_rank", "z_effective_rank ↔"),
        ("h_effective_rank", "h_effective_rank ↔"),
        ("pred_z_effective_rank", "pred_z_effective_rank ↔"),
        ("pred_h_effective_rank", "pred_h_effective_rank ↔"),
    ]
    for _k, label in diag_metrics:
        sfields.extend([f"{label}_mean", f"{label}_std"])
    sfields.extend(["plan_seconds ↔_mean", "plan_seconds ↔_std"])
    srows = []
    for cell in CELL_ORDER:
        arm, oid = asw._parse_cell_id(cell)
        spec = asw.OPTION_SPECS[oid]
        row = {
            "cell_id": cell,
            "arm": arm,
            "action_swap_weight ↔": _fmt(
                asw.ARM_SPECS[arm]["action_swap_weight"]),
            "option_id": oid,
            "scorer": spec["scorer"],
            "value_head_hidden": int(spec["value_head_hidden"]),
            "readout_role": ("primary" if oid == asw.PRIMARY_OPTION
                             else "secondary"),
            "seeds_n": len(asw._runs_for_cell(res, cell)),
        }
        for key, label in diag_metrics:
            if key == asw.METRIC_PLAN:
                st = by[oid]["arms"][arm]["pellets_per_episode"]
            elif key == asw.METRIC_DIST:
                st = by[oid]["arms"][arm]["mean_distance_px"]
            else:
                st = by[oid]["diagnostics"][key][arm]
            mean, std = _stat_pair(st)
            row[f"{label}_mean"] = mean
            row[f"{label}_std"] = std
        ps = res["cell_results"][cell]["summary"]["plan_seconds"]
        mean, std = _stat_pair(ps)
        row["plan_seconds ↔_mean"] = mean
        row["plan_seconds ↔_std"] = std
        srows.append(row)
    _write_csv(SUMMARY_CSV, sfields, srows)

    # 2. weight_contrasts.csv (2 readouts x 4 weights vs weight=0.0)
    cfields = [
        "option_id", "scorer", "value_head_hidden", "readout_role",
        "action_swap_weight ↔", "arm", "is_baseline", "primary_scorer",
        "is_selected_best_arm", "n_seeds",
        "arm_mean_pellets_per_episode ↑",
        "baseline_mean_pellets_per_episode ↑",
        "minus_baseline_pellets_per_episode ↑",
        *[f"diff_seed{s} ↑" for s in asw.SEEDS],
        "diff_by_seed_std ↔",
        "arm_mean_distance_px ↓",
        "baseline_mean_distance_px ↓",
        "minus_baseline_distance_px ↓",
        "minus_baseline_pred_norm_mse ↓",
        "minus_baseline_swap_gap ↑",
        "minus_baseline_action_explained ↑",
        "minus_baseline_action_to_state ↑",
        "minus_baseline_value_imag1 ↑",
        "minus_baseline_reward_head_corr ↑",
        "minus_baseline_reward_head_r2 ↑",
        "minus_baseline_reward_head_mse ↓",
        "descriptive_best_weight_for_scorer",
        "pre_registered_verdict_for_primary",
    ]
    crows = []
    for oid in SCORER_ORDER:
        b = by[oid]
        for arm in ARM_ORDER:
            a = b["arms"][arm]
            base_a = b["arms"][BASELINE_ARM]
            d = b["difference_vs_baseline"][arm]
            diff_by_seed = d["pellets_per_episode_difference_by_seed"]
            stats_pair = d["pellets_per_episode_difference_by_seed_stats"]
            std = stats_pair["std"] if stats_pair else None
            diag = b["diagnostics"]

            def dmean(key):
                sa = diag[key][arm]
                sb = diag[key][BASELINE_ARM]
                if sa is None or sb is None:
                    return None
                return float(sa["mean"] - sb["mean"])

            if oid == asw.PRIMARY_OPTION:
                best_w = dec["best_weight"]
            else:
                best_w = dec["secondary_best_weight_descriptive"]
            row = {
                "option_id": oid,
                "scorer": b["scorer"],
                "value_head_hidden": int(b["value_head_hidden"]),
                "readout_role": b["readout_role"],
                "action_swap_weight ↔": _fmt(
                    asw.ARM_SPECS[arm]["action_swap_weight"]),
                "arm": arm,
                "is_baseline": arm == BASELINE_ARM,
                "primary_scorer": oid == asw.PRIMARY_OPTION,
                "is_selected_best_arm": bool(
                    oid == asw.PRIMARY_OPTION
                    and arm == dec["best_arm"]),
                "n_seeds": len(asw._runs_for_cell(
                    res, asw._cell_id(arm, oid))),
                "arm_mean_pellets_per_episode ↑": _fmt(
                    a["pellets_per_episode"]["mean"]),
                "baseline_mean_pellets_per_episode ↑": _fmt(
                    base_a["pellets_per_episode"]["mean"]),
                "minus_baseline_pellets_per_episode ↑": _fmt(
                    d["pellets_per_episode_difference"]),
                **{f"diff_seed{s} ↑": _fmt(diff_by_seed.get(str(s)))
                   for s in asw.SEEDS},
                "diff_by_seed_std ↔": _fmt(std),
                "arm_mean_distance_px ↓": _fmt(
                    a["mean_distance_px"]["mean"]),
                "baseline_mean_distance_px ↓": _fmt(
                    base_a["mean_distance_px"]["mean"]),
                "minus_baseline_distance_px ↓": _fmt(
                    d["mean_distance_px_difference"]),
                "minus_baseline_pred_norm_mse ↓": _fmt(
                    dmean(asw.METRIC_PRED)),
                "minus_baseline_swap_gap ↑": _fmt(
                    dmean(asw.METRIC_SWAP_GAP)),
                "minus_baseline_action_explained ↑": _fmt(
                    dmean(asw.METRIC_ACTION_EXPLAINED)),
                "minus_baseline_action_to_state ↑": _fmt(
                    dmean(asw.METRIC_ACTION_TO_STATE)),
                "minus_baseline_value_imag1 ↑": _fmt(
                    dmean(asw.METRIC_VALUE_IMAG)),
                "minus_baseline_reward_head_corr ↑": _fmt(
                    dmean(asw.METRIC_REWARD_CORR)),
                "minus_baseline_reward_head_r2 ↑": _fmt(
                    dmean(asw.METRIC_REWARD_R2)),
                "minus_baseline_reward_head_mse ↓": _fmt(
                    dmean(asw.METRIC_REWARD_MSE)),
                "descriptive_best_weight_for_scorer": _fmt(best_w),
                "pre_registered_verdict_for_primary": (
                    dec["verdict"] if oid == asw.PRIMARY_OPTION else ""),
            }
            crows.append(row)
    _write_csv(CONTRAST_CSV, cfields, crows)

    # 3. per_seed_metrics.csv (24 runs)
    pfields = [
        "seed", "cell_id", "arm", "action_swap_enabled ↔",
        "action_swap_weight ↔", "option_id", "scorer",
        "value_head_hidden", "readout_role",
        "planning_pellets_per_episode ↑",
        "planning_mean_distance_px ↓",
        "value_real_corr ↑", "value_imag1_corr ↑",
        "reward_head_corr ↑", "reward_head_auc ↑", "reward_head_r2 ↑",
        "reward_head_mse ↓",
        "pred_norm_mse ↓", "pred_mse_1step ↓",
        "copy_latent_mse_1step ↓",
        "action_explained_latent_variance_fraction ↑",
        "predictor_action_to_state_variance_ratio ↑",
        "predictor_action_swap_mse_gap ↑",
        "predictor_action_swap_mse_gap_normalized ↑",
        "predictor_action_swap_true_mse ↓",
        "predictor_action_swap_other_mse ↓",
        "z_effective_rank ↔", "h_effective_rank ↔",
        "pred_z_effective_rank ↔", "pred_h_effective_rank ↔",
        "plan_seconds ↔", "per_episode_pellets_sum ↔",
        "world_model_param_digest ↔", "value_head_param_digest ↔",
    ]
    prows = []
    for seed in asw.SEEDS:
        for cell in CELL_ORDER:
            runs = [r for r in asw._runs_for_cell(res, cell)
                    if int(r["seed"]) == int(seed)]
            if len(runs) != 1:
                raise SystemExit(
                    f"expected one run for seed {seed} cell {cell}")
            r = runs[0]
            d = r["diagnostics"]
            arm, oid = asw._parse_cell_id(cell)
            row = {
                "seed": int(seed),
                "cell_id": cell,
                "arm": arm,
                "action_swap_enabled ↔": bool(
                    asw.ARM_SPECS[arm]["pred_action_swap"]),
                "action_swap_weight ↔": _fmt(
                    asw.ARM_SPECS[arm]["action_swap_weight"]),
                "option_id": oid,
                "scorer": r["scorer"],
                "value_head_hidden": int(r["value_head_hidden"]),
                "readout_role": ("primary" if oid == asw.PRIMARY_OPTION
                                 else "secondary"),
                "planning_pellets_per_episode ↑": _fmt(
                    r["metrics"][asw.METRIC_PLAN]),
                "planning_mean_distance_px ↓": _fmt(
                    r["metrics"][asw.METRIC_DIST]),
                "value_real_corr ↑": _fmt(d[asw.METRIC_VALUE_REAL]),
                "value_imag1_corr ↑": _fmt(d[asw.METRIC_VALUE_IMAG]),
                "reward_head_corr ↑": _fmt(d[asw.METRIC_REWARD_CORR]),
                "reward_head_auc ↑": _fmt(d[asw.METRIC_REWARD_AUC]),
                "reward_head_r2 ↑": _fmt(d[asw.METRIC_REWARD_R2]),
                "reward_head_mse ↓": _fmt(d[asw.METRIC_REWARD_MSE]),
                "pred_norm_mse ↓": _fmt(d[asw.METRIC_PRED]),
                "pred_mse_1step ↓": _fmt(d[asw.METRIC_PRED_RAW]),
                "copy_latent_mse_1step ↓": _fmt(d[asw.METRIC_COPY_RAW]),
                "action_explained_latent_variance_fraction ↑": _fmt(
                    d[asw.METRIC_ACTION_EXPLAINED]),
                "predictor_action_to_state_variance_ratio ↑": _fmt(
                    d[asw.METRIC_ACTION_TO_STATE]),
                "predictor_action_swap_mse_gap ↑": _fmt(
                    d[asw.METRIC_SWAP_GAP]),
                "predictor_action_swap_mse_gap_normalized ↑": _fmt(
                    d[asw.METRIC_SWAP_GAP_NORM]),
                "predictor_action_swap_true_mse ↓": _fmt(
                    d[asw.METRIC_SWAP_TRUE_MSE]),
                "predictor_action_swap_other_mse ↓": _fmt(
                    d[asw.METRIC_SWAP_OTHER_MSE]),
                "z_effective_rank ↔": _fmt(d["z_effective_rank"]),
                "h_effective_rank ↔": _fmt(d["h_effective_rank"]),
                "pred_z_effective_rank ↔": _fmt(
                    d["pred_z_effective_rank"]),
                "pred_h_effective_rank ↔": _fmt(
                    d["pred_h_effective_rank"]),
                "plan_seconds ↔": _fmt(r["plan_seconds"]),
                "per_episode_pellets_sum ↔": str(sum(
                    int(v) for v in r["per_episode_pellets"])),
                "world_model_param_digest ↔": r["world_model_param_digest"],
                "value_head_param_digest ↔": r["value_head_param_digest"],
            }
            prows.append(row)
    _write_csv(PER_SEED_CSV, pfields, prows)

    # 4. model_diagnostics.csv (12 models)
    mfields = [
        "seed", "arm", "action_swap_enabled ↔",
        "action_swap_weight ↔", "action_swap_tau ↔",
        "world_model_param_count ↔", "reward_head_param_count ↔",
        "train_seconds ↔", "train_loss_last ↔", "train_pred_last ↔",
        "train_action_swap_last ↔", "train_action_swap_acc_last ↔",
        "pred_norm_mse ↓", "pred_mse_1step ↓", "copy_latent_mse_1step ↓",
        "action_explained_latent_variance_fraction ↑",
        "predictor_action_to_state_variance_ratio ↑",
        "predictor_action_swap_mse_gap ↑",
        "predictor_action_swap_mse_gap_normalized ↑",
        "predictor_action_swap_true_mse ↓",
        "predictor_action_swap_other_mse ↓",
        "z_effective_rank ↔", "h_effective_rank ↔",
        "pred_z_effective_rank ↔", "pred_h_effective_rank ↔",
        "value_h256_final_mse ↓",
        "value_h256_value_real_corr ↑",
        "value_h256_value_imag1_corr ↑",
        "value_h64_final_mse ↓",
        "value_h64_value_real_corr ↑",
        "value_h64_value_imag1_corr ↑",
        "reward_head_corr ↑", "reward_head_auc ↑",
        "reward_head_r2 ↑", "reward_head_mse ↓",
        "strict_view_passed ↔",
        "world_model_param_digest ↔",
        "value_head_h64_digest ↔", "value_head_h256_digest ↔",
    ]
    mrows = []
    for arm in ARM_ORDER:
        for seed in asw.SEEDS:
            ms = [m for m in _models_for_seed(res, seed)
                  if m.get("arm") == arm]
            if len(ms) != 1:
                raise SystemExit(
                    f"expected one model arm={arm} seed={seed}")
            m = ms[0]
            st = m["action_swap_train_stats"]
            d = m["world_model_diagnostics"]
            sw = m["action_swap_diagnostics"]
            rep = m["representation_diagnostics"]
            pc = m["reward_head_precheck"]
            hs = m["train_history_summary"]
            v64 = m["value_heads"]["64"]
            v256 = m["value_heads"]["256"]
            row = {
                "seed": int(seed),
                "arm": arm,
                "action_swap_enabled ↔": st["enabled"],
                "action_swap_weight ↔": _fmt(st["weight"]),
                "action_swap_tau ↔": _fmt(st["tau"]),
                "world_model_param_count ↔": int(m["param_count"]),
                "reward_head_param_count ↔": int(
                    m["reward_head_param_count"]),
                "train_seconds ↔": _fmt(m["train_seconds"]),
                "train_loss_last ↔": _fmt(hs.get("loss", {}).get("last")),
                "train_pred_last ↔": _fmt(hs.get("pred", {}).get("last")),
                "train_action_swap_last ↔": _fmt(
                    st["loss"]["last"] if st.get("loss") else None),
                "train_action_swap_acc_last ↔": _fmt(
                    st["accuracy"]["last"] if st.get("accuracy") else None),
                "pred_norm_mse ↓": _fmt(d[asw.METRIC_PRED]),
                "pred_mse_1step ↓": _fmt(d[asw.METRIC_PRED_RAW]),
                "copy_latent_mse_1step ↓": _fmt(d[asw.METRIC_COPY_RAW]),
                "action_explained_latent_variance_fraction ↑": _fmt(
                    d[asw.METRIC_ACTION_EXPLAINED]),
                "predictor_action_to_state_variance_ratio ↑": _fmt(
                    d[asw.METRIC_ACTION_TO_STATE]),
                "predictor_action_swap_mse_gap ↑": _fmt(
                    sw[asw.METRIC_SWAP_GAP]),
                "predictor_action_swap_mse_gap_normalized ↑": _fmt(
                    sw[asw.METRIC_SWAP_GAP_NORM]),
                "predictor_action_swap_true_mse ↓": _fmt(
                    sw[asw.METRIC_SWAP_TRUE_MSE]),
                "predictor_action_swap_other_mse ↓": _fmt(
                    sw[asw.METRIC_SWAP_OTHER_MSE]),
                "z_effective_rank ↔": _fmt(rep["z_effective_rank"]),
                "h_effective_rank ↔": _fmt(rep["h_effective_rank"]),
                "pred_z_effective_rank ↔": _fmt(
                    rep["pred_z_effective_rank"]),
                "pred_h_effective_rank ↔": _fmt(
                    rep["pred_h_effective_rank"]),
                "value_h256_final_mse ↓": _fmt(
                    v256["train_info"]["final_mse"]),
                "value_h256_value_real_corr ↑": _fmt(
                    v256["diagnostics"][asw.METRIC_VALUE_REAL]),
                "value_h256_value_imag1_corr ↑": _fmt(
                    v256["diagnostics"][asw.METRIC_VALUE_IMAG]),
                "value_h64_final_mse ↓": _fmt(
                    v64["train_info"]["final_mse"]),
                "value_h64_value_real_corr ↑": _fmt(
                    v64["diagnostics"][asw.METRIC_VALUE_REAL]),
                "value_h64_value_imag1_corr ↑": _fmt(
                    v64["diagnostics"][asw.METRIC_VALUE_IMAG]),
                "reward_head_corr ↑": _fmt(pc["corr"]),
                "reward_head_auc ↑": _fmt(pc["auc"]),
                "reward_head_r2 ↑": _fmt(pc["r2"]),
                "reward_head_mse ↓": _fmt(pc["mse"]),
                "strict_view_passed ↔": bool(
                    m["strict_view_permission_check"]["passed"]),
                "world_model_param_digest ↔":
                    m["model_param_digest_before_planning"],
                "value_head_h64_digest ↔":
                    v64["param_digest_before_planning"],
                "value_head_h256_digest ↔":
                    v256["param_digest_before_planning"],
            }
            mrows.append(row)
    _write_csv(MODEL_CSV, mfields, mrows)


def _weight_labels():
    return [f"{w}\n(baseline)" if w == 0.0 else str(w)
            for w in asw.ARM_WEIGHTS]


def make_figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    analysis = res["analysis"]
    by = analysis["by_scorer"]
    dec = res["decision"]
    model_by = analysis["model_level_by_arm"]
    labels = _weight_labels()
    x = np.arange(len(ARM_ORDER))
    blue = "#4C78A8"
    orange = "#F58518"
    green = "#54A24B"
    red = "#E45756"

    fig, axes = plt.subplots(3, 3, figsize=(16.5, 12.6))

    def bar_panel(ax, stats_by_arm, ylabel, title, color=blue):
        means, stds, vmax = [], [], []
        for arm in ARM_ORDER:
            st = stats_by_arm[arm]
            if st is None:
                raise SystemExit(f"missing stats for arm={arm} in {title}")
            means.append(float(st["mean"]))
            stds.append(float(st["std"]))
            vals = [float(v) for v in st.get("values", [])]
            vmax.append(max(vals) if vals else float(st["mean"]))
            ax.scatter(
                np.full(len(vals), x[ARM_ORDER.index(arm)]),
                vals, s=24, color="black", zorder=3)
        ax.bar(x, means, 0.58, yerr=stds, capsize=4,
               color=color, alpha=0.85)
        top = max(
            max(means) + max(stds), max(vmax) if vmax else 0.0, 0.0)
        if top == 0.0:
            top = 1.0
        for xi, m, sd, vm in zip(x, means, stds, vmax):
            ax.text(xi, max(m + sd, vm) + 0.035 * top, f"{m:.4g}",
                    ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylim(min(0.0, min(means) * 1.15 - 0.02),
                    top * 1.32 if top > 0 else 1.0)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="y", labelsize=8)

    def line_panel(ax, series, ylabel, title):
        # series: list of (label, stats_by_arm, color)
        all_vals = []
        for si, (_lab, stats_by_arm, color) in enumerate(series):
            means, stds = [], []
            for j, arm in enumerate(ARM_ORDER):
                st = stats_by_arm[arm]
                if st is None:
                    raise SystemExit(
                        f"missing stats for arm={arm} in {title}")
                means.append(float(st["mean"]))
                stds.append(float(st["std"]))
                vals = [float(v) for v in st.get("values", [])]
                all_vals.extend(vals)
                # small horizontal offset to avoid overplotting seed dots
                off = (si - (len(series) - 1) / 2.0) * 0.12
                ax.scatter(
                    np.full(len(vals), x[j] + off), vals,
                    s=18, color="black", alpha=0.65, zorder=3)
            ax.errorbar(
                x, means, yerr=stds, marker="o", capsize=4,
                linewidth=1.8, markersize=5, label=_lab, color=color)
        lo = min(all_vals) if all_vals else 0.0
        hi = max(all_vals) if all_vals else 1.0
        span = max(hi - lo, abs(hi) * 0.1, 1e-6)
        pad = 0.18 * span
        ax.set_ylim(lo - pad, hi + pad)
        ax.axhline(0.0, color="gray", linewidth=0.8, alpha=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="y", labelsize=8)
        ax.legend(fontsize=7, loc="best", frameon=False)

    prim = by[asw.PRIMARY_OPTION]
    sec = by[asw.SECONDARY_OPTION]

    bar_panel(
        axes[0, 0],
        {arm: prim["arms"][arm]["pellets_per_episode"]
         for arm in ARM_ORDER},
        "pellets / episode ↑ (higher is better)",
        "PRIMARY: planning pellets / episode ↑\n"
        f"({asw.PRIMARY_OPTION}, seeds 150-152, mean ± std)")
    bar_panel(
        axes[0, 1],
        {arm: sec["arms"][arm]["pellets_per_episode"]
         for arm in ARM_ORDER},
        "pellets / episode ↑ (higher is better)",
        "Secondary: planning pellets / episode ↑\n"
        f"({asw.SECONDARY_OPTION}, seeds 150-152, mean ± std)",
        color=orange)
    bar_panel(
        axes[0, 2],
        {arm: prim["arms"][arm]["mean_distance_px"]
         for arm in ARM_ORDER},
        "mean distance px ↓ (lower is better)",
        "PRIMARY: planning mean_distance_px ↓\n"
        f"({asw.PRIMARY_OPTION}, seeds 150-152, mean ± std)")
    bar_panel(
        axes[1, 0],
        {arm: model_by[arm]["diagnostics"][asw.METRIC_PRED]
         for arm in ARM_ORDER},
        "pred_norm_mse ↓ (lower is better)",
        "Diagnostic: pred_norm_mse ↓\n"
        "(model-level, seeds 150-152, mean ± std)",
        color=red)
    line_panel(
        axes[1, 1],
        [
            (f"{asw.PRIMARY_OPTION} (h64) ↑",
             {arm: prim["diagnostics"][asw.METRIC_VALUE_IMAG][arm]
              for arm in ARM_ORDER}, blue),
            (f"{asw.SECONDARY_OPTION} (h256) ↑",
             {arm: sec["diagnostics"][asw.METRIC_VALUE_IMAG][arm]
              for arm in ARM_ORDER}, orange),
        ],
        "value_imag1_corr ↑ (higher is better)",
        "Diagnostic: value_imag1_corr ↑\n"
        "(per readout, seeds 150-152, mean ± std)")
    line_panel(
        axes[1, 2],
        [
            ("reward_head_corr ↑",
             {arm: model_by[arm]["diagnostics"][asw.METRIC_REWARD_CORR]
              for arm in ARM_ORDER}, green),
            ("reward_head_r2 ↑",
             {arm: model_by[arm]["diagnostics"][asw.METRIC_REWARD_R2]
              for arm in ARM_ORDER}, red),
        ],
        "reward head corr / R² ↑ (higher is better)",
        "Diagnostic: reward head corr ↑ & R² ↑\n"
        "(model-level, seeds 150-152, mean ± std)")
    bar_panel(
        axes[2, 0],
        {arm: model_by[arm]["diagnostics"][asw.METRIC_SWAP_GAP]
         for arm in ARM_ORDER},
        "action-swap MSE gap ↑ (diagnostic only)",
        "Diagnostic: predictor_action_swap_mse_gap ↑\n"
        "(model-level, seeds 150-152, mean ± std)",
        color=green)
    bar_panel(
        axes[2, 1],
        {arm: model_by[arm]["diagnostics"][asw.METRIC_ACTION_EXPLAINED]
         for arm in ARM_ORDER},
        "action-explained latent variance fraction ↑\n"
        "(diagnostic only)",
        "Diagnostic: action_explained_latent_variance_fraction ↑\n"
        "(model-level, seeds 150-152, mean ± std)",
        color=green)
    bar_panel(
        axes[2, 2],
        {arm: model_by[arm]["diagnostics"][asw.METRIC_ACTION_TO_STATE]
         for arm in ARM_ORDER},
        "action-to-state variance ratio ↑\n(diagnostic only)",
        "Diagnostic: predictor_action_to_state_variance_ratio ↑\n"
        "(model-level, seeds 150-152, mean ± std)",
        color=green)

    fig.suptitle(
        "Stage-6 action-swap weight sweep on the fixed original residual "
        "world model (seeds 150-152; deployable, no oracle)\n"
        f"PRIMARY ({asw.PRIMARY_OPTION}, pellets ↑): "
        f"verdict={dec['verdict']} | best_weight="
        f"{dec['best_weight']} | best_mean="
        f"{dec['best_mean_pellets_per_episode']:.4f} | "
        f"best-baseline(weight 0.0)={dec['best_minus_baseline_mean']:+.4f}",
        fontsize=10.5, y=0.992)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)


def _strip_timings(obj):
    if isinstance(obj, dict):
        return {k: _strip_timings(v) for k, v in obj.items()
                if k not in TIMING_KEYS}
    if isinstance(obj, list):
        return [_strip_timings(v) for v in obj]
    return obj


def _seed_payload(res, seed):
    models = _models_for_seed(res, seed)
    if len(models) != len(ARM_ORDER):
        raise ValueError(
            f"expected {len(ARM_ORDER)} model records for seed {seed}, "
            f"got {len(models)}")
    runs = {}
    for cell in CELL_ORDER:
        cell_runs = [r for r in asw._runs_for_cell(res, cell)
                     if int(r.get("seed", -1)) == int(seed)]
        if len(cell_runs) != 1:
            raise ValueError(
                f"expected one run for seed {seed} cell {cell}")
        runs[cell] = cell_runs[0]
    return {
        "seed": int(seed),
        "models": [_strip_timings(m) for m in models],
        "cell_runs": _strip_timings(runs),
    }


def compute_healthcheck_parity(hc, res):
    hp = _seed_payload(hc, asw.HEALTHCHECK_SEED)
    fp = _seed_payload(res, asw.HEALTHCHECK_SEED)
    diff = asw.s3._compare_exact(fp, hp, prefix="seed150")
    return {
        "healthcheck_file": asw.HEALTHCHECK_REL,
        "healthcheck_sha256": _sha(HEALTHCHECK),
        "formal_file": asw.RESULTS_REL,
        "formal_sha256": _sha(RESULTS),
        "seed": int(asw.HEALTHCHECK_SEED),
        "arms_compared": list(ARM_ORDER),
        "cells_compared": list(CELL_ORDER),
        "timings_excluded": list(TIMING_KEYS),
        "n_numeric_fields": int(diff["n_numeric_fields"]),
        "max_abs_diff": float(diff["max_abs_diff"]),
        "all_exact": bool(diff["all_exact"]),
        "issues": diff["issues"],
        "note": "technical parity only; not a scientific criterion",
    }


def main():
    with open(RESULTS, "r", encoding="utf-8") as f:
        res = json.load(f)
    with open(HEALTHCHECK, "r", encoding="utf-8") as f:
        hc = json.load(f)
    validate_healthcheck_document(hc)
    validate_results(res)
    write_csvs(res)
    make_figure(res)
    parity = compute_healthcheck_parity(hc, res)
    with open(PARITY_JSON, "w", encoding="utf-8") as f:
        json.dump(parity, f, indent=1, allow_nan=False)
        f.write("\n")
    print("stage6 summaries written")
    print("healthcheck parity:", json.dumps({
        k: parity[k] for k in ("seed", "max_abs_diff", "all_exact",
                               "n_numeric_fields")}))
    dec = res["decision"]
    print("verdict:", dec["verdict"])
    print("primary:", dec["primary_option_id"],
          "best_weight=", dec["best_weight"],
          "best_arm=", dec["best_arm"],
          "best_mean=", dec["best_mean_pellets_per_episode"],
          "baseline_mean=", dec["baseline_mean_pellets_per_episode"],
          "best-baseline=", dec["best_minus_baseline_mean"])
    print("primary arm means:", dec["primary_arm_means_pellets_per_episode"])
    print("secondary:", dec["secondary_option_id"],
          "arm means=", dec["secondary_arm_means_pellets_per_episode"],
          "descriptive best weight=",
          dec["secondary_best_weight_descriptive"],
          "descriptive best mean=",
          dec["secondary_best_mean_descriptive"])
    if not parity["all_exact"]:
        raise SystemExit("healthcheck parity failed: max_abs_diff != 0")


if __name__ == "__main__":
    main()
