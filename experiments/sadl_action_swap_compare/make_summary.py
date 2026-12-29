"""Build Stage-4 summary CSVs, figure and healthcheck parity.

Reads the completed formal ``results.json`` (seeds 142-144; two world-model
arms ``residual`` vs ``residual_action_swap`` x two readouts
``value_only_h256`` and ``reward_plus_value_h64`` = 6 models, 12 planning
runs) and the separate seed-142 technical ``healthcheck.json``; validates
structure/integrity/pre-registered decision; writes:

  * summary_table.csv               (4 cells: mean +/- sample std over seeds)
  * action_swap_contrasts.csv       (2 readouts: B-A mean and per-seed diffs)
  * per_seed_metrics.csv            (12 planning runs)
  * model_diagnostics.csv           (6 world models: arm/seed diagnostics)
  * action_swap_planning_summary.png
  * healthcheck_parity.json         (healthcheck vs formal seed 142,
                                     timings excluded, expected diff 0.0)

Run (pure numpy + matplotlib):
    /c/ProgramData/miniforge3/python \
        experiments/sadl_action_swap_compare/make_summary.py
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

import sadl_action_swap_compare as asw  # noqa: E402

RESULTS = os.path.join(HERE, "results.json")
HEALTHCHECK = os.path.join(HERE, "healthcheck.json")
SUMMARY_CSV = os.path.join(HERE, "summary_table.csv")
CONTRAST_CSV = os.path.join(HERE, "action_swap_contrasts.csv")
PER_SEED_CSV = os.path.join(HERE, "per_seed_metrics.csv")
MODEL_CSV = os.path.join(HERE, "model_diagnostics.csv")
FIGURE = os.path.join(HERE, "action_swap_planning_summary.png")
PARITY_JSON = os.path.join(HERE, "healthcheck_parity.json")

ARM_ORDER = list(asw.ARM_ORDER)
SCORER_ORDER = list(asw.SCORER_ORDER)
CELL_ORDER = list(asw.CELL_ORDER)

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
    if int(status.get("planned_runs", -1)) != 12:
        errors.append("planned_runs != 12")
    if int(status.get("completed_runs", -1)) != 12:
        errors.append("completed_runs != 12")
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
    if inter.get("single_variable") != "pred_action_swap":
        errors.append("intervention single_variable mismatch")
    if inter.get("action_swap_weight") != 0.5 or \
            inter.get("action_swap_tau") != 1.0:
        errors.append("intervention weight/tau mismatch")
    if inter.get("sadl_enabled") is not False:
        errors.append("intervention sadl_enabled mismatch")
    if inter.get("arm_train_kwargs_differ_only_in") != ["pred_action_swap"]:
        errors.append("intervention train kwargs diff declaration mismatch")
    # Confirm empirically the two arm train_kwargs differ only in that key.
    ka = asw.ARM_SPECS["residual"]["train_kwargs"]
    kb = asw.ARM_SPECS["residual_action_swap"]["train_kwargs"]
    diff_keys = sorted(k for k in set(ka) | set(kb)
                       if ka.get(k) != kb.get(k))
    if diff_keys != ["pred_action_swap"]:
        errors.append(f"arm train kwargs differ in {diff_keys}")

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
            os.path.join(EXAMPLES, "sadl_action_swap_compare.py")):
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
                asw.VERDICT_IMPROVES, asw.VERDICT_NO_IMPROVEMENT):
            errors.append(f"unexpected verdict {dec.get('verdict')!r}")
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

    # 1. summary_table.csv (4 cells, metrics + diagnostics mean/std)
    sfields = [
        "cell_id", "arm", "option_id", "scorer", "value_head_hidden",
        "readout_role", "seeds_n"]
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
            "option_id": oid,
            "scorer": spec["scorer"],
            "value_head_hidden": int(spec["value_head_hidden"]),
            "readout_role": ("primary" if oid == asw.PRIMARY_OPTION
                             else "secondary"),
            "seeds_n": len(asw._runs_for_cell(res, cell)),
        }
        for key, label in diag_metrics:
            if key in (asw.METRIC_PLAN, asw.METRIC_DIST):
                st = (res["cell_results"][cell]["summary"][key])
            else:
                st = by[oid]["diagnostics"][key]["residual"] \
                    if arm == "residual" else \
                    by[oid]["diagnostics"][key]["residual_action_swap"]
            mean, std = _stat_pair(st)
            row[f"{label}_mean"] = mean
            row[f"{label}_std"] = std
        ps = res["cell_results"][cell]["summary"]["plan_seconds"]
        mean, std = _stat_pair(ps)
        row["plan_seconds ↔_mean"] = mean
        row["plan_seconds ↔_std"] = std
        srows.append(row)
    _write_csv(SUMMARY_CSV, sfields, srows)

    # 2. action_swap_contrasts.csv (2 readouts)
    cfields = [
        "option_id", "scorer", "value_head_hidden", "readout_role",
        "primary_gate", "n_seeds",
        "residual_mean_pellets_per_episode ↑",
        "action_swap_mean_pellets_per_episode ↑",
        "action_swap_minus_residual_pellets_per_episode ↑",
        "diff_seed142 ↑", "diff_seed143 ↑", "diff_seed144 ↑",
        "diff_by_seed_std ↔",
        "residual_mean_distance_px ↓",
        "action_swap_mean_distance_px ↓",
        "action_swap_minus_residual_distance_px ↓",
        "action_swap_minus_residual_pred_norm_mse ↓",
        "action_swap_minus_residual_swap_gap ↑",
        "action_swap_minus_residual_action_explained ↑",
        "action_swap_minus_residual_value_imag1 ↑",
        "residual_mean_plan_seconds ↔",
        "action_swap_mean_plan_seconds ↔",
        "descriptive_verdict",
        "pre_registered_primary_verdict",
    ]
    crows = []
    for oid in SCORER_ORDER:
        b = by[oid]
        d = b["action_swap_minus_residual"]
        diff_by_seed = d["pellets_per_episode_difference_by_seed"]
        std = d["pellets_per_episode_difference_by_seed_stats"]["std"]
        if oid == asw.PRIMARY_OPTION:
            desc = dec["verdict"]
        else:
            desc = dec["secondary_descriptive"]
        row = {
            "option_id": oid,
            "scorer": b["scorer"],
            "value_head_hidden": int(b["value_head_hidden"]),
            "readout_role": b["readout_role"],
            "primary_gate": oid == asw.PRIMARY_OPTION,
            "n_seeds": len(asw._runs_for_cell(
                res, asw._cell_id("residual", oid))),
            "residual_mean_pellets_per_episode ↑": _fmt(
                b["residual"]["pellets_per_episode"]["mean"]),
            "action_swap_mean_pellets_per_episode ↑": _fmt(
                b["residual_action_swap"]["pellets_per_episode"]["mean"]),
            "action_swap_minus_residual_pellets_per_episode ↑": _fmt(
                d["pellets_per_episode_difference"]),
            "diff_seed142 ↑": _fmt(diff_by_seed.get("142")),
            "diff_seed143 ↑": _fmt(diff_by_seed.get("143")),
            "diff_seed144 ↑": _fmt(diff_by_seed.get("144")),
            "diff_by_seed_std ↔": _fmt(std),
            "residual_mean_distance_px ↓": _fmt(
                b["residual"]["mean_distance_px"]["mean"]),
            "action_swap_mean_distance_px ↓": _fmt(
                b["residual_action_swap"]["mean_distance_px"]["mean"]),
            "action_swap_minus_residual_distance_px ↓": _fmt(
                d["mean_distance_px_difference"]),
            "action_swap_minus_residual_pred_norm_mse ↓": _fmt(
                b["diagnostics"][asw.METRIC_PRED][
                    "action_swap_minus_residual_mean"]),
            "action_swap_minus_residual_swap_gap ↑": _fmt(
                b["diagnostics"][asw.METRIC_SWAP_GAP][
                    "action_swap_minus_residual_mean"]),
            "action_swap_minus_residual_action_explained ↑": _fmt(
                b["diagnostics"][asw.METRIC_ACTION_EXPLAINED][
                    "action_swap_minus_residual_mean"]),
            "action_swap_minus_residual_value_imag1 ↑": _fmt(
                b["diagnostics"][asw.METRIC_VALUE_IMAG][
                    "action_swap_minus_residual_mean"]),
            "residual_mean_plan_seconds ↔": _fmt(
                b["residual"]["plan_seconds"]["mean"]),
            "action_swap_mean_plan_seconds ↔": _fmt(
                b["residual_action_swap"]["plan_seconds"]["mean"]),
            "descriptive_verdict": desc,
            "pre_registered_primary_verdict": (
                dec["verdict"] if oid == asw.PRIMARY_OPTION else ""),
        }
        crows.append(row)
    _write_csv(CONTRAST_CSV, cfields, crows)

    # 3. per_seed_metrics.csv (12 runs)
    pfields = [
        "seed", "cell_id", "arm", "option_id", "scorer",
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

    # 4. model_diagnostics.csv (6 models)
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
                "reward_head_corr ↑": _fmt(pc[asw.METRIC_REWARD_CORR]),
                "reward_head_auc ↑": _fmt(pc[asw.METRIC_REWARD_AUC]),
                "reward_head_r2 ↑": _fmt(pc[asw.METRIC_REWARD_R2]),
                "reward_head_mse ↓": _fmt(pc[asw.METRIC_REWARD_MSE]),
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


def make_figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    analysis = res["analysis"]
    by = analysis["by_scorer"]
    dec = res["decision"]
    colors = {"residual": "#4C78A8", "residual_action_swap": "#F58518"}
    labels = {"residual": "A: residual (deployable)",
              "residual_action_swap":
                  "B: residual+pred_action_swap (deployable)"}
    x = np.arange(len(SCORER_ORDER))
    width = 0.34

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0))

    def grouped_bar(ax, key, ylabel, title, fmt, is_metric=False):
        for j, arm in enumerate(ARM_ORDER):
            means, stds = [], []
            for oid in SCORER_ORDER:
                b = by[oid]
                if is_metric and key == asw.METRIC_PLAN:
                    st = b[arm]["pellets_per_episode"]
                elif is_metric and key == asw.METRIC_DIST:
                    st = b[arm]["mean_distance_px"]
                else:
                    st = b["diagnostics"][key][arm]
                means.append(st["mean"])
                stds.append(st["std"])
                vals = st["values"]
                ax.scatter(
                    np.full(len(vals), x[SCORER_ORDER.index(oid)]
                           + (j - 0.5) * width),
                    vals, s=24, color="black", zorder=3)
            ax.bar(x + (j - 0.5) * width, means, width, yerr=stds,
                   capsize=4, label=labels[arm], color=colors[arm],
                   alpha=0.85)
            for xi, m in zip(x + (j - 0.5) * width, means):
                if fmt == "int":
                    ax.text(xi, m + max(0.05, 0.02 * max(means)),
                            f"{m:.4f}", ha="center", va="bottom",
                            fontsize=8)
                else:
                    ax.text(xi, m + max(0.01, 0.015 * max(means)),
                            f"{m:.4f}", ha="center", va="bottom",
                            fontsize=8)
        ax.set_xticks(x)
        xt = []
        for oid in SCORER_ORDER:
            d = by[oid]["action_swap_minus_residual"][
                "pellets_per_episode_difference"]
            role = "PRIMARY" if oid == asw.PRIMARY_OPTION else "secondary"
            xt.append(
                f"{oid}\n(h={asw.OPTION_SPECS[oid]['value_head_hidden']}, "
                f"{role})\nΔ(B-A pellets)={d:+.4f}")
        ax.set_xticklabels(xt, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")

    grouped_bar(
        axes[0, 0], asw.METRIC_PLAN,
        "pellets / episode ↑ (higher is better)",
        "Planning pellets / episode ↑\nmean ± sample std over seeds 142-144",
        "float", is_metric=True)
    grouped_bar(
        axes[0, 1], asw.METRIC_DIST,
        "mean distance px ↓ (lower is better)",
        "Auxiliary: mean agent-pellet distance ↓\n"
        "mean ± sample std over seeds 142-144",
        "float", is_metric=True)
    grouped_bar(
        axes[1, 0], asw.METRIC_SWAP_GAP,
        "predictor action-swap MSE gap ↑\n(diagnostic only)",
        "Diagnostic: held-out action-swap gap ↑\n"
        "mean ± sample std over seeds 142-144",
        "float", is_metric=False)
    grouped_bar(
        axes[1, 1], asw.METRIC_ACTION_EXPLAINED,
        "action-explained latent variance fraction ↑\n"
        "(diagnostic only)",
        "Diagnostic: action-explained latent variance ↑\n"
        "mean ± sample std over seeds 142-144",
        "float", is_metric=False)

    fig.suptitle(
        "Stage-4 minimal predictor action-swap intervention "
        "(seeds 142-144) — both arms learned/deployable, no oracle\n"
        f"PRIMARY ({asw.PRIMARY_OPTION}, pellets ↑): "
        f"B-A = {dec['action_swap_minus_residual_mean']:+.4f}  |  "
        f"verdict: {dec['verdict']}  |  "
        f"secondary ({asw.SECONDARY_OPTION}, descriptive): "
        f"B-A = {dec['secondary_action_swap_minus_residual_mean']:+.4f} "
        f"({dec['secondary_descriptive']})",
        fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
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
    diff = asw.s3._compare_exact(fp, hp, prefix="seed142")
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
    print("stage4 summaries written")
    print("healthcheck parity:", json.dumps({
        k: parity[k] for k in ("seed", "max_abs_diff", "all_exact",
                               "n_numeric_fields")}))
    dec = res["decision"]
    print("verdict:", dec["verdict"])
    print("primary:", dec["primary_option_id"],
          "A=", dec["residual_mean_pellets_per_episode"],
          "B=", dec["action_swap_mean_pellets_per_episode"],
          "B-A=", dec["action_swap_minus_residual_mean"])
    print("secondary:", dec["secondary_option_id"],
          "A=", dec["secondary_residual_mean_pellets_per_episode"],
          "B=", dec["secondary_action_swap_mean_pellets_per_episode"],
          "B-A=", dec["secondary_action_swap_minus_residual_mean"],
          "descriptive=", dec["secondary_descriptive"])
    if not parity["all_exact"]:
        raise SystemExit("healthcheck parity failed: max_abs_diff != 0")


if __name__ == "__main__":
    main()
