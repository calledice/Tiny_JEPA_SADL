"""Build Stage-3 summary CSVs, figure and healthcheck parity.

Reads the completed formal ``results.json`` (seeds 139-141, fixed Stage-2
selected ``original`` residual world model reconstructed with exact Stage-2
config/seed and value-by-value parity, two selected scoring options
``value_only_h256`` and ``reward_plus_value_h64`` x two dynamics arms
``learned`` and diagnostic-only ``oracle_dynamics`` = 12 planning runs), the
separate seed-139 technical ``healthcheck.json``, validates structure,
integrity and pre-registered decision, and writes:

  * summary_table.csv                (4 cells, mean +/- sample std over seeds)
  * oracle_dynamics_contrasts.csv    (2 options: learned vs oracle means and
                                      oracle_minus_learned differences)
  * per_seed_metrics.csv             (12 planning runs)
  * model_diagnostics.csv            (3 seeds: reconstruction parity, oracle
                                      adapter self-check, diagnostics)
  * predictor_oracle_summary.png     (primary pellets ↑ + distance ↓ +
                                      action agreement ↔; oracle marked
                                      DIAGNOSTIC ONLY / NOT deployable)
  * healthcheck_parity.json          (healthcheck vs formal seed 139,
                                      timings excluded, expected diff 0.0)

Run (pure numpy + matplotlib):
    /c/ProgramData/miniforge3/python \
        experiments/sadl_predictor_oracle_decomp/make_summary.py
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

import sadl_predictor_oracle_decomp as s3  # noqa: E402

RESULTS = os.path.join(HERE, "results.json")
HEALTHCHECK = os.path.join(HERE, "healthcheck.json")
SUMMARY_CSV = os.path.join(HERE, "summary_table.csv")
CONTRAST_CSV = os.path.join(HERE, "oracle_dynamics_contrasts.csv")
PER_SEED_CSV = os.path.join(HERE, "per_seed_metrics.csv")
MODEL_CSV = os.path.join(HERE, "model_diagnostics.csv")
FIGURE = os.path.join(HERE, "predictor_oracle_summary.png")
PARITY_JSON = os.path.join(HERE, "healthcheck_parity.json")

OPTION_ORDER = list(s3.SELECTED_OPTIONS)
DYNAMICS_ORDER = list(s3.DYNAMICS_ORDER)
CELL_ORDER = list(s3.CELL_ORDER)

SUMMARY_METRICS = [
    (s3.METRIC_PLAN, "planning_pellets_per_episode ↑", "metrics"),
    (s3.METRIC_DIST, "planning_mean_distance_px ↓", "metrics"),
    (s3.METRIC_VALUE_REAL, "value_real_corr ↑", "diagnostics"),
    (s3.METRIC_VALUE_IMAG, "value_imag1_corr ↑", "diagnostics"),
    (s3.METRIC_REWARD_CORR, "reward_head_corr ↑", "diagnostics"),
    (s3.METRIC_REWARD_AUC, "reward_head_auc ↑", "diagnostics"),
    (s3.METRIC_REWARD_R2, "reward_head_r2 ↑", "diagnostics"),
    (s3.METRIC_REWARD_MSE, "reward_head_mse ↓", "diagnostics"),
]

TIMING_KEYS = (
    "train_seconds",
    "total_seed_seconds",
    "value_head_train_seconds",
    "plan_seconds",
    "wall_seconds",
    "runs_wall_seconds",
)


def _sha(path):
    return s3._sha(path)


def _model_by_seed(res):
    return {int(m["seed"]): m for m in (res.get("models") or [])
            if m.get("status") == "completed" and "seed" in m}


def validate_healthcheck_document(hc):
    errors = []
    if hc.get("mode") != "healthcheck":
        errors.append("healthcheck mode mismatch")
    stored = hc.get("healthcheck") or {}
    recomputed = s3.validate_healthcheck(hc, s3.FIXED_CONFIG)
    if recomputed.get("passed") is not True:
        errors.append(
            "healthcheck validator failed: "
            + ", ".join(k for k, v in recomputed.get("checks", {}).items()
                        if not v))
    if stored.get("passed") is not True:
        errors.append("stored healthcheck.passed is not true")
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
    if not (status.get("wall_seconds") is not None
            and float(status["wall_seconds"]) <= float(
                s3.FIXED_CONFIG["max_seconds"])):
        errors.append("wall_seconds exceeds cap or missing")
    if [int(s) for s in res.get("seeds", [])] != s3.SEEDS:
        errors.append("seeds mismatch")
    if list((res.get("cell_results") or {}).keys()) != CELL_ORDER:
        errors.append("cell order mismatch")
    if list(res.get("dynamics_order") or []) != DYNAMICS_ORDER:
        errors.append("dynamics_order mismatch")
    if list(res.get("selected_options") or []) != OPTION_ORDER:
        errors.append("selected_options mismatch")
    if res.get("world_model_fixed_spec") != s3.WORLD_MODEL_SPEC:
        errors.append("world_model_fixed_spec mismatch")
    if res.get("fixed_config") != s3.FIXED_CONFIG:
        errors.append("fixed_config mismatch")

    stage2 = res.get("stage2_selection") or {}
    if stage2.get("source_sha256") != s3.STAGE2_RESULTS_SHA256:
        errors.append("stage2 source sha mismatch")
    if stage2.get("not_reselected") is not True:
        errors.append("stage2 selection not_reselected missing")
    if list(stage2.get("selected_options") or []) != OPTION_ORDER:
        errors.append("stage2 selected_options mismatch")
    if stage2.get("selected_world_model_config_id") != "original":
        errors.append("stage2 selected world model mismatch")
    try:
        _s2, s2_info = s3._load_verified_stage2()
        if s2_info.get("source_sha256") != s3.STAGE2_RESULTS_SHA256:
            errors.append("frozen Stage-2 selection verification mismatch")
    except Exception as e:  # noqa: BLE001
        errors.append(f"frozen Stage-2 selection verification failed: {e!r}")

    models = res.get("models") or []
    if [int(m.get("seed", -1)) for m in models] != s3.SEEDS:
        errors.append("model seed alignment mismatch")
    for model in models:
        if not s3._model_record_ok(
                model, s3.FIXED_CONFIG, int(model.get("seed", -1))):
            errors.append(f"model record invalid seed={model.get('seed')}")
    if not s3._models_aligned(res):
        errors.append("models not aligned")

    for cell in CELL_ORDER:
        runs = s3._runs_for_cell(res, cell)
        if [int(r.get("seed", -1)) for r in runs] != s3.SEEDS:
            errors.append(f"{cell}: seed alignment mismatch")
        if not s3._cell_aligned(res, cell):
            errors.append(f"{cell}: cell not aligned")
        for run in runs:
            if not s3._run_record_ok(
                    run, cell, s3.FIXED_CONFIG, int(run.get("seed", -1))):
                errors.append(
                    f"{cell}: invalid run seed={run.get('seed')}")
        cell_summary = ((res.get("cell_results") or {}).get(cell) or {}).get(
            "summary") or {}
        if s3.METRIC_PLAN not in cell_summary \
                or s3.METRIC_DIST not in cell_summary:
            errors.append(f"{cell}: missing summary metrics")

    if res.get("protocol_sha256") != _sha(
            os.path.join(ROOT, s3.PROTOCOL_REL)):
        errors.append("protocol sha256 mismatch")
    if res.get("script_sha256") != _sha(
            os.path.join(EXAMPLES, "sadl_predictor_oracle_decomp.py")):
        errors.append("script sha256 mismatch")
    if not s3._integrity_ok(res.get("integrity_before", {}) or {}):
        errors.append("integrity_before not ok")
    if not s3._integrity_ok(res.get("integrity_after", {}) or {}):
        errors.append("integrity_after not ok")
    dec = res.get("decision", {}) or {}
    if dec.get("complete") is not True:
        errors.append("decision not complete")
    if not isinstance(res.get("analysis"), dict):
        errors.append("analysis missing")
    else:
        recomputed = s3.decide(res, res.get("analysis"))
        diff = s3._compare_exact(recomputed, dec, prefix="decision")
        if not diff["all_exact"]:
            errors.append(
                "decision != recomputed pre-registered decision: "
                f"{diff['issues'][:3]}")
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


def _stat_mean_std(stats):
    if stats is None:
        return "", ""
    return f"{float(stats['mean']):.10g}", f"{float(stats['std']):.10g}"


def _runs_by_seed(res, cell):
    return {int(r["seed"]): r for r in s3._runs_for_cell(res, cell)}


def write_csvs(res):
    analysis = res["analysis"]
    by_cell = analysis["by_cell"]
    by_option = analysis["by_option"]
    decision = res["decision"]
    model_map = _model_by_seed(res)

    # ---- summary_table.csv: 4 cells (2 options x 2 dynamics) ----------
    fields = [
        "cell_id", "option_id", "scorer", "value_head_hidden", "dynamics",
        "deployable", "diagnostic_only", "uses_simulator_true_dynamics",
        "seeds_n",
    ]
    for _, label, _src in SUMMARY_METRICS:
        fields += [f"{label}_mean", f"{label}_std"]
    fields += [
        "stepwise_action_agreement_vs_learned ↔_mean (oracle only)",
        "stepwise_action_agreement_vs_learned ↔_std (oracle only)",
        "plan_seconds ↔_mean",
    ]
    rows = []
    for cell in CELL_ORDER:
        oid, dyn = cell.split("::")
        spec = s3.OPTION_SPECS[oid]
        entry = by_cell[cell]
        row = {
            "cell_id": cell,
            "option_id": oid,
            "scorer": spec["scorer"],
            "value_head_hidden": _fmt(spec["value_head_hidden"]),
            "dynamics": dyn,
            "deployable": _fmt(bool(dyn == "learned")),
            "diagnostic_only": _fmt(bool(dyn == "oracle_dynamics")),
            "uses_simulator_true_dynamics": _fmt(
                bool(dyn == "oracle_dynamics")),
            "seeds_n": int(entry["metrics"][s3.METRIC_PLAN]["n"]),
        }
        for key, label, src in SUMMARY_METRICS:
            stats = entry[src].get(key)
            mean, std = _stat_mean_std(stats)
            row[f"{label}_mean"] = mean
            row[f"{label}_std"] = std
        agr_stats = entry.get("action_agreement")
        amean, astd = _stat_mean_std(agr_stats)
        row["stepwise_action_agreement_vs_learned ↔_mean (oracle only)"] = amean
        row["stepwise_action_agreement_vs_learned ↔_std (oracle only)"] = astd
        plan_stats = (entry.get("cost_summary") or {}).get("plan_seconds") or {}
        row["plan_seconds ↔_mean"] = _fmt(plan_stats.get("mean"))
        rows.append(row)
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # ---- oracle_dynamics_contrasts.csv: 2 options = 2 primary contrasts
    cfields = [
        "option_id", "option_order_index", "scorer", "value_head_hidden",
        "value_head_param_count", "n_seeds",
        "learned_pellets_per_episode ↑_mean",
        "oracle_dynamics_pellets_per_episode ↑_mean",
        "oracle_minus_learned_pellets_per_episode ↑_mean "
        "(positive=oracle better)",
        "oracle_minus_learned_pellets_per_episode ↔_std",
        "oracle_minus_learned_pellets_seed139 ↑",
        "oracle_minus_learned_pellets_seed140 ↑",
        "oracle_minus_learned_pellets_seed141 ↑",
        "learned_mean_distance_px ↓_mean",
        "oracle_dynamics_mean_distance_px ↓_mean",
        "oracle_minus_learned_mean_distance_px ↓_mean "
        "(negative=oracle closer)",
        "oracle_action_agreement_vs_learned ↔_mean",
        "direction_verdict", "oracle_dynamics_deployable",
        "oracle_dynamics_diagnostic_only",
        "verdict", "predictor_error_contribution_verdict",
    ]
    crows = []
    for oid in OPTION_ORDER:
        spec = s3.OPTION_SPECS[oid]
        lc = by_cell[f"{oid}::learned"]
        oc = by_cell[f"{oid}::oracle_dynamics"]
        ent = by_option[oid]["oracle_minus_learned"]
        lruns = _runs_by_seed(res, f"{oid}::learned")
        oruns = _runs_by_seed(res, f"{oid}::oracle_dynamics")
        diffs = {
            seed: float(oruns[seed]["metrics"][s3.METRIC_PLAN]
                        - lruns[seed]["metrics"][s3.METRIC_PLAN])
            for seed in s3.SEEDS}
        crows.append({
            "option_id": oid,
            "option_order_index": int(spec["option_order_index"]),
            "scorer": spec["scorer"],
            "value_head_hidden": _fmt(spec["value_head_hidden"]),
            "value_head_param_count": _fmt(spec["value_head_param_count"]),
            "n_seeds": int(lc["metrics"][s3.METRIC_PLAN]["n"]),
            "learned_pellets_per_episode ↑_mean": _fmt(
                lc["metrics"][s3.METRIC_PLAN]["mean"]),
            "oracle_dynamics_pellets_per_episode ↑_mean": _fmt(
                oc["metrics"][s3.METRIC_PLAN]["mean"]),
            "oracle_minus_learned_pellets_per_episode ↑_mean "
            "(positive=oracle better)": _fmt(
                ent["pellets_per_episode_difference_oracle_minus_learned"]),
            "oracle_minus_learned_pellets_per_episode ↔_std": _fmt(
                ent["pellets_difference_stats"]["std"]),
            "oracle_minus_learned_pellets_seed139 ↑": _fmt(diffs[139]),
            "oracle_minus_learned_pellets_seed140 ↑": _fmt(diffs[140]),
            "oracle_minus_learned_pellets_seed141 ↑": _fmt(diffs[141]),
            "learned_mean_distance_px ↓_mean": _fmt(
                lc["metrics"][s3.METRIC_DIST]["mean"]),
            "oracle_dynamics_mean_distance_px ↓_mean": _fmt(
                oc["metrics"][s3.METRIC_DIST]["mean"]),
            "oracle_minus_learned_mean_distance_px ↓_mean "
            "(negative=oracle closer)": _fmt(
                ent["mean_distance_px_difference_oracle_minus_learned"]),
            "oracle_action_agreement_vs_learned ↔_mean": _fmt(
                ent["stepwise_action_agreement_mean"]),
            "direction_verdict": ent["direction_verdict"],
            "oracle_dynamics_deployable": "false",
            "oracle_dynamics_diagnostic_only": "true",
            "verdict": decision["verdict"],
            "predictor_error_contribution_verdict": decision[
                "predictor_error_contribution_verdict"],
        })
    with open(CONTRAST_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cfields)
        w.writeheader()
        w.writerows(crows)

    # ---- per_seed_metrics.csv: 12 runs -------------------------------
    pfields = [
        "seed", "cell_id", "option_id", "scorer", "value_head_hidden",
        "dynamics", "deployable", "diagnostic_only",
        "uses_simulator_true_dynamics",
        "planning_pellets_per_episode ↑",
        "planning_mean_distance_px ↓",
        "value_real_corr ↑", "value_imag1_corr ↑",
        "reward_head_corr ↑", "reward_head_auc ↑",
        "reward_head_r2 ↑", "reward_head_mse ↓",
        "stepwise_action_agreement_vs_learned ↔",
        "oracle_transitions_world_steps ↔",
        "oracle_transitions_forward_calls ↔",
        "preregistered_primary_metric", "plan_seconds ↔",
        "value_head_reused_from ↔", "world_model_param_digest ↔",
        "value_head_param_digest ↔",
    ]
    prows = []
    for cell in CELL_ORDER:
        oid, dyn = cell.split("::")
        spec = s3.OPTION_SPECS[oid]
        for run in s3._runs_for_cell(res, cell):
            d = run["diagnostics"]
            agr = run.get("stepwise_action_agreement_vs_learned")
            stats = run.get("oracle_transition_stats")
            prows.append({
                "seed": int(run["seed"]),
                "cell_id": cell,
                "option_id": oid,
                "scorer": spec["scorer"],
                "value_head_hidden": _fmt(spec["value_head_hidden"]),
                "dynamics": dyn,
                "deployable": _fmt(bool(run["deployable"])),
                "diagnostic_only": _fmt(bool(run["diagnostic_only"])),
                "uses_simulator_true_dynamics": _fmt(
                    bool(run["uses_simulator_true_dynamics"])),
                "planning_pellets_per_episode ↑": _fmt(
                    run["metrics"][s3.METRIC_PLAN]),
                "planning_mean_distance_px ↓": _fmt(
                    run["metrics"][s3.METRIC_DIST]),
                "value_real_corr ↑": _fmt(d.get(s3.METRIC_VALUE_REAL)),
                "value_imag1_corr ↑": _fmt(d.get(s3.METRIC_VALUE_IMAG)),
                "reward_head_corr ↑": _fmt(d[s3.METRIC_REWARD_CORR]),
                "reward_head_auc ↑": _fmt(d[s3.METRIC_REWARD_AUC]),
                "reward_head_r2 ↑": _fmt(d[s3.METRIC_REWARD_R2]),
                "reward_head_mse ↓": _fmt(d[s3.METRIC_REWARD_MSE]),
                "stepwise_action_agreement_vs_learned ↔": (
                    "" if agr is None else _fmt(agr["mean"])),
                "oracle_transitions_world_steps ↔": (
                    "" if stats is None else _fmt(stats["world_steps"])),
                "oracle_transitions_forward_calls ↔": (
                    "" if stats is None else _fmt(stats["forward_calls"])),
                "preregistered_primary_metric": _fmt(
                    s3.METRIC_PLAN == "planning_pellets_per_episode"),
                "plan_seconds ↔": _fmt(run["plan_seconds"]),
                "value_head_reused_from ↔": run["value_head_reused_from"],
                "world_model_param_digest ↔": run[
                    "world_model_param_digest"],
                "value_head_param_digest ↔": run["value_head_param_digest"],
            })
    with open(PER_SEED_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=pfields)
        w.writeheader()
        w.writerows(prows)

    # ---- model_diagnostics.csv: 3 seeds ------------------------------
    mfields = [
        "seed", "status", "steps",
        "world_model_param_count ↔", "reward_head_param_count ↔",
        "train_seconds ↔", "train_loss_last ↔", "train_pred_last ↔",
        "train_sig_last ↔", "train_roll_last ↔",
        "pred_mse_1step ↓", "copy_latent_mse_1step ↓", "pred_norm_mse ↓",
        "action_explained_latent_variance_fraction ↑",
        "predictor_action_to_state_variance_ratio ↑",
        "z_effective_rank ↔", "h_effective_rank ↔",
        "pred_z_effective_rank ↔", "pred_h_effective_rank ↔",
        "value_h256_initial_mse ↓", "value_h256_final_mse ↓",
        "value_h256_value_real_corr ↑", "value_h256_value_imag1_corr ↑",
        "value_h64_initial_mse ↓", "value_h64_final_mse ↓",
        "value_h64_value_real_corr ↑", "value_h64_value_imag1_corr ↑",
        "reward_head_corr ↑", "reward_head_auc ↑",
        "reward_head_r2 ↑", "reward_head_mse ↓",
        "strict_view_permission_check_passed ↔",
        "oracle_view_interface_check_passed ↔",
        "oracle_adapter_selfcheck_passed ↔",
        "oracle_adapter_selfcheck_max_abs_diff ↓",
        "oracle_adapter_selfcheck_source_world_unchanged ↔",
        "stage2_model_digest_exact ↔",
        "stage2_value_head_digests_exact ↔",
        "stage2_model_core_exact ↔",
        "stage2_all_learned_plans_exact ↔",
        "stage2_reconstruction_all_exact ↔",
        "model_digest_before_planning ↔",
        "model_digest_after_planning ↔",
        "value_head_h64_digest ↔", "value_head_h256_digest ↔",
    ]
    mrows = []
    for seed in s3.SEEDS:
        m = model_map[seed]
        wm = m["world_model_diagnostics"]
        rep = m["representation_diagnostics"]
        pc = m["reward_head_precheck"]
        vh256 = m["value_heads"]["256"]
        vh64 = m["value_heads"]["64"]
        th = m["train_history_summary"]
        parity = m["stage2_reconstruction_parity"]
        osc = m["oracle_adapter_selfcheck"]
        ov = m["oracle_view_interface_check"]
        sv = m["strict_view_permission_check"]

        def _last(hist, key):
            return ((hist.get(key) or {}).get("last"))

        mrows.append({
            "seed": seed,
            "status": m["status"],
            "steps": int(m["steps"]),
            "world_model_param_count ↔": int(m["param_count"]),
            "reward_head_param_count ↔": int(m["reward_head_param_count"]),
            "train_seconds ↔": _fmt(m["train_seconds"]),
            "train_loss_last ↔": _fmt(_last(th, "loss")),
            "train_pred_last ↔": _fmt(_last(th, "pred")),
            "train_sig_last ↔": _fmt(_last(th, "sig")),
            "train_roll_last ↔": _fmt(_last(th, "roll")),
            "pred_mse_1step ↓": _fmt(wm["pred_mse_1step"]),
            "copy_latent_mse_1step ↓": _fmt(wm["copy_latent_mse_1step"]),
            "pred_norm_mse ↓": _fmt(wm["pred_norm_mse"]),
            "action_explained_latent_variance_fraction ↑": _fmt(
                wm["action_explained_latent_variance_fraction"]),
            "predictor_action_to_state_variance_ratio ↑": _fmt(
                wm["predictor_action_to_state_variance_ratio"]),
            "z_effective_rank ↔": _fmt(rep["z_effective_rank"]),
            "h_effective_rank ↔": _fmt(rep["h_effective_rank"]),
            "pred_z_effective_rank ↔": _fmt(rep["pred_z_effective_rank"]),
            "pred_h_effective_rank ↔": _fmt(rep["pred_h_effective_rank"]),
            "value_h256_initial_mse ↓": _fmt(
                vh256["train_info"]["initial_mse"]),
            "value_h256_final_mse ↓": _fmt(
                vh256["train_info"]["final_mse"]),
            "value_h256_value_real_corr ↑": _fmt(
                vh256["diagnostics"]["value_real_corr"]),
            "value_h256_value_imag1_corr ↑": _fmt(
                vh256["diagnostics"]["value_imag1_corr"]),
            "value_h64_initial_mse ↓": _fmt(
                vh64["train_info"]["initial_mse"]),
            "value_h64_final_mse ↓": _fmt(
                vh64["train_info"]["final_mse"]),
            "value_h64_value_real_corr ↑": _fmt(
                vh64["diagnostics"]["value_real_corr"]),
            "value_h64_value_imag1_corr ↑": _fmt(
                vh64["diagnostics"]["value_imag1_corr"]),
            "reward_head_corr ↑": _fmt(pc["corr"]),
            "reward_head_auc ↑": _fmt(pc["auc"]),
            "reward_head_r2 ↑": _fmt(pc["r2"]),
            "reward_head_mse ↓": _fmt(pc["mse"]),
            "strict_view_permission_check_passed ↔": _fmt(
                bool(sv["passed"])),
            "oracle_view_interface_check_passed ↔": _fmt(
                bool(ov["passed"])),
            "oracle_adapter_selfcheck_passed ↔": _fmt(bool(osc["passed"])),
            "oracle_adapter_selfcheck_max_abs_diff ↓": _fmt(
                osc["max_abs_diff_vs_true_step_encode"]),
            "oracle_adapter_selfcheck_source_world_unchanged ↔": _fmt(
                bool(osc["source_world_unchanged"])),
            "stage2_model_digest_exact ↔": _fmt(
                bool(parity["model_digest_exact"])),
            "stage2_value_head_digests_exact ↔": _fmt(
                bool(parity["value_head_digests_exact"])),
            "stage2_model_core_exact ↔": _fmt(
                bool(parity["model_core_exact"])),
            "stage2_all_learned_plans_exact ↔": _fmt(
                bool(parity["all_learned_plans_exact"])),
            "stage2_reconstruction_all_exact ↔": _fmt(
                bool(parity["all_exact"])),
            "model_digest_before_planning ↔": m[
                "model_param_digest_before_planning"],
            "model_digest_after_planning ↔": m[
                "model_param_digest_after_planning"],
            "value_head_h64_digest ↔": vh64[
                "param_digest_before_planning"],
            "value_head_h256_digest ↔": vh256[
                "param_digest_before_planning"],
        })
    with open(MODEL_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=mfields)
        w.writeheader()
        w.writerows(mrows)


def make_figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    analysis = res["analysis"]
    by_cell = analysis["by_cell"]
    decision = res["decision"]
    colors = {"learned": "#4C78A8", "oracle_dynamics": "#F58518"}
    labels = {"learned": "learned (deployable)",
              "oracle_dynamics": "oracle_dynamics (DIAGNOSTIC ONLY)"}
    x = np.arange(len(OPTION_ORDER))
    width = 0.34

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel 1: PRIMARY pellets/episode ↑ mean ± std + per-seed points
    ax = axes[0]
    for j, dyn in enumerate(DYNAMICS_ORDER):
        means, stds = [], []
        for oid in OPTION_ORDER:
            st = by_cell[f"{oid}::{dyn}"]["metrics"][s3.METRIC_PLAN]
            means.append(st["mean"])
            stds.append(st["std"])
            vals = st["values"]
            ax.scatter(np.full(len(vals), x[OPTION_ORDER.index(oid)]
                               + (j - 0.5) * width),
                       vals, s=22, color="black", zorder=3)
        ax.bar(x + (j - 0.5) * width, means, width, yerr=stds,
               capsize=4, label=labels[dyn], color=colors[dyn],
               alpha=0.85)
        for xi, m in zip(x + (j - 0.5) * width, means):
            ax.text(xi, m + 0.015, f"{m:.3f}", ha="center", va="bottom",
                    fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{oid}\n(h={s3.OPTION_SPECS[oid]['value_head_hidden']})"
         for oid in OPTION_ORDER], fontsize=8)
    ax.set_ylabel("pellets / episode ↑ (higher is better)")
    ax.set_title("PRIMARY: planning pellets / episode ↑\n"
                 "mean ± sample std over seeds 139-141", fontsize=10)
    ax.set_ylim(0, max(0.5, max(
        by_cell[f"{oid}::oracle_dynamics"]["metrics"][s3.METRIC_PLAN]["mean"]
        for oid in OPTION_ORDER) * 1.35))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7, loc="upper left")
    for i, oid in enumerate(OPTION_ORDER):
        d = decision["oracle_minus_learned_by_option"][oid]
        ax.text(i, ax.get_ylim()[1] * 0.92, f"Δ={d:+.3f}",
                ha="center", va="top", fontsize=8, fontweight="bold")

    # Panel 2: auxiliary distance ↓
    ax = axes[1]
    for j, dyn in enumerate(DYNAMICS_ORDER):
        means, stds = [], []
        for oid in OPTION_ORDER:
            st = by_cell[f"{oid}::{dyn}"]["metrics"][s3.METRIC_DIST]
            means.append(st["mean"])
            stds.append(st["std"])
        ax.bar(x + (j - 0.5) * width, means, width, yerr=stds, capsize=4,
               label=labels[dyn], color=colors[dyn], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{oid}\n(h={s3.OPTION_SPECS[oid]['value_head_hidden']})"
         for oid in OPTION_ORDER], fontsize=8)
    ax.set_ylabel("mean distance px ↓ (auxiliary only)")
    ax.set_title("Auxiliary: mean agent-pellet distance ↓\n"
                 "mean ± sample std over seeds 139-141", fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: auxiliary oracle-vs-learned stepwise action agreement ↔
    ax = axes[2]
    agreements = [
        by_cell[f"{oid}::oracle_dynamics"]["action_agreement"]["mean"]
        for oid in OPTION_ORDER]
    errs = [
        by_cell[f"{oid}::oracle_dynamics"]["action_agreement"]["std"]
        for oid in OPTION_ORDER]
    ax.bar(x, agreements, 0.5, yerr=errs, capsize=4,
           color="#54A24B", alpha=0.85)
    for xi, a in zip(x, agreements):
        ax.text(xi, a + 0.015, f"{a:.3f}", ha="center", va="bottom",
                fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{oid}\n(h={s3.OPTION_SPECS[oid]['value_head_hidden']})"
         for oid in OPTION_ORDER], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("stepwise action agreement ↔ (auxiliary)")
    ax.set_title("Diagnostic: oracle vs learned\naction agreement ↔",
                 fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Stage-3 predictor-oracle planning decomposition (seeds 139-141) — "
        "only learned is deployable; oracle_dynamics uses simulator true "
        "next latents and is DIAGNOSTIC ONLY / NOT deployable\n"
        f"verdict: {decision['verdict']}  |  "
        f"{decision['predictor_error_contribution_verdict']}",
        fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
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
    models = [m for m in (res.get("models") or []) if int(m.get("seed", -1))
              == int(seed)]
    if len(models) != 1:
        raise ValueError(f"expected one model record for seed {seed}")
    runs = {}
    for cell in CELL_ORDER:
        cell_runs = [r for r in s3._runs_for_cell(res, cell)
                     if int(r.get("seed", -1)) == int(seed)]
        if len(cell_runs) != 1:
            raise ValueError(
                f"expected one run for seed {seed} cell {cell}")
        runs[cell] = cell_runs[0]
    return {
        "seed": int(seed),
        "model": _strip_timings(models[0]),
        "cell_runs": _strip_timings(runs),
    }


def compute_healthcheck_parity(hc, res):
    hp = _seed_payload(hc, s3.HEALTHCHECK_SEED)
    fp = _seed_payload(res, s3.HEALTHCHECK_SEED)
    diff = s3._compare_exact(fp, hp, prefix="seed139")
    return {
        "healthcheck_file": s3.HEALTHCHECK_REL,
        "healthcheck_sha256": _sha(HEALTHCHECK),
        "formal_file": s3.RESULTS_REL,
        "formal_sha256": _sha(RESULTS),
        "seed": int(s3.HEALTHCHECK_SEED),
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
    print("stage3 summaries written")
    print("healthcheck parity:", json.dumps({
        k: parity[k] for k in ("seed", "max_abs_diff", "all_exact",
                               "n_numeric_fields")}))
    dec = res["decision"]
    print("verdict:", dec["verdict"])
    print("predictor_error_contribution_verdict:",
          dec["predictor_error_contribution_verdict"])
    for oid in OPTION_ORDER:
        print(oid, "oracle_minus_learned:",
              dec["oracle_minus_learned_by_option"][oid])
    if not parity["all_exact"]:
        raise SystemExit("healthcheck parity failed: max_abs_diff != 0")


if __name__ == "__main__":
    main()
