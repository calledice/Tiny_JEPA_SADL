"""Build Stage-2 summary CSVs, figure and healthcheck parity.

Reads the completed formal ``results.json`` (seeds 139-141, fixed Stage-1
best world model ``original`` residual, 7 planning options x 3 seeds = 21
planning runs; 1 world model + 3 value heads per seed with explicit reuse),
validates structural/integrity invariants, and writes:
  * summary_table.csv              (7 options; mean +/- sample std over seeds)
  * per_seed_metrics.csv           (21 planning runs)
  * value_head_diagnostics.csv     (9 rows = 3 seeds x 3 hidden)
  * reward_head_diagnostics.csv    (3 rows = 3 seeds)
  * model_diagnostics.csv          (3 rows = 3 seeds; world-model diagnostics)
  * valuehead_planning_summary.png (primary + capacity path + value/reward
                                    head diagnostics; primary clearly marked)
  * healthcheck_parity.json        (seed-139 healthcheck vs formal seed 139)

Run (pure numpy + matplotlib):
    /c/ProgramData/miniforge3/python \
        experiments/sadl_valuehead_planning_compare/make_summary.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sadl_valuehead_planning_compare as vp  # noqa: E402

RESULTS = os.path.join(HERE, "results.json")
HEALTHCHECK = os.path.join(HERE, "healthcheck.json")
SUMMARY_CSV = os.path.join(HERE, "summary_table.csv")
PER_SEED_CSV = os.path.join(HERE, "per_seed_metrics.csv")
VALUE_HEAD_CSV = os.path.join(HERE, "value_head_diagnostics.csv")
REWARD_HEAD_CSV = os.path.join(HERE, "reward_head_diagnostics.csv")
MODEL_CSV = os.path.join(HERE, "model_diagnostics.csv")
FIGURE = os.path.join(HERE, "valuehead_planning_summary.png")
PARITY_JSON = os.path.join(HERE, "healthcheck_parity.json")

OPTION_ORDER = list(vp.OPTION_ORDER)

SUMMARY_METRICS = [
    (vp.METRIC_PLAN, "planning_pellets_per_episode ↑"),
    (vp.METRIC_DIST, "planning_mean_distance_px ↓"),
    (vp.METRIC_VALUE_REAL, "value_real_corr ↑"),
    (vp.METRIC_VALUE_IMAG, "value_imag1_corr ↑"),
    (vp.METRIC_REWARD_CORR, "reward_head_corr ↑ (model-level)"),
    (vp.METRIC_REWARD_AUC, "reward_head_auc ↑ (model-level)"),
    (vp.METRIC_REWARD_R2, "reward_head_r2 ↑ (model-level)"),
    (vp.METRIC_PRED, "pred_norm_mse ↓ (model-level)"),
]


def _sha(path):
    return vp._sha(path)


def _model_by_seed(res):
    return {int(m["seed"]): m for m in (res.get("models") or [])
            if m.get("status") == "completed" and "seed" in m}


def validate_results(res):
    """Raise SystemExit on any structural/integrity problem."""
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
    if int(status.get("planned_runs", -1)) != 21:
        errors.append("planned_runs != 21")
    if int(status.get("completed_runs", -1)) != 21:
        errors.append("completed_runs != 21")
    if not (status.get("wall_seconds") is not None
            and float(status["wall_seconds"]) <= float(
                vp.FIXED_CONFIG["max_seconds"])):
        errors.append("wall_seconds exceeds cap or missing")
    if [int(s) for s in res.get("seeds", [])] != vp.SEEDS:
        errors.append("seeds mismatch")
    if list((res.get("option_results") or {}).keys()) != OPTION_ORDER:
        errors.append("option order mismatch")

    stage1 = res.get("stage1_selection") or {}
    if stage1.get("source_sha256") != vp.STAGE1_RESULTS_SHA256:
        errors.append("stage1 source sha mismatch")
    if stage1.get("source_stage1_selected_config_id") != "original":
        errors.append("stage1 selected config mismatch")
    wm_spec = res.get("world_model_fixed_spec") or {}
    if wm_spec != vp.WORLD_MODEL_SPEC:
        errors.append("world_model_fixed_spec mismatch")

    models = res.get("models") or []
    if [int(m.get("seed", -1)) for m in models] != vp.SEEDS:
        errors.append("model seed alignment mismatch")
    for model in models:
        if not vp._model_record_ok(
                model, vp.FIXED_CONFIG, int(model.get("seed", -1))):
            errors.append(f"model record invalid seed={model.get('seed')}")
    if not vp._models_aligned(res):
        errors.append("models not aligned")

    for oid in OPTION_ORDER:
        runs = vp._runs_for_option(res, oid)
        if [int(r.get("seed", -1)) for r in runs] != vp.SEEDS:
            errors.append(f"{oid}: seed alignment mismatch")
        if not vp._aligned(res, oid):
            errors.append(f"{oid}: option not aligned")
        for run in runs:
            if not vp._run_record_ok(
                    run, oid, vp.FIXED_CONFIG, int(run.get("seed", -1))):
                errors.append(f"{oid}: invalid run seed={run.get('seed')}")
            if int(run.get("seed", -1)) not in vp.SEEDS:
                errors.append(f"{oid}: unexpected seed")
        cell_summary = (((res.get("option_results") or {}).get(oid) or {})
                        .get("summary") or {})
        if vp.METRIC_PLAN not in cell_summary \
                or vp.METRIC_DIST not in cell_summary:
            errors.append(f"{oid}: missing summary metrics")

    if res.get("protocol_sha256") != _sha(
            os.path.join(ROOT, vp.PROTOCOL_REL)):
        errors.append("protocol sha256 mismatch")
    if res.get("script_sha256") != _sha(
            os.path.join(EXAMPLES, "sadl_valuehead_planning_compare.py")):
        errors.append("script sha256 mismatch")
    if not vp._integrity_ok(res.get("integrity_before", {}) or {}):
        errors.append("integrity_before not ok")
    if not vp._integrity_ok(res.get("integrity_after", {}) or {}):
        errors.append("integrity_after not ok")
    dec = res.get("decision", {}) or {}
    if dec.get("complete") is not True:
        errors.append("decision not complete")
    if not isinstance(res.get("analysis"), dict):
        errors.append("analysis missing")
    else:
        recomputed = vp.decide(res, res.get("analysis"))
        if recomputed != dec:
            errors.append("decision != recomputed pre-registered decision")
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


def write_csvs(res):
    analysis = res.get("analysis") or vp.compute_analysis(res)
    by = analysis["by_option"]
    ml = analysis["model_level"]
    model_map = _model_by_seed(res)

    # ---- summary_table.csv: 7 options (3 seeds each) -------------------
    summary_fields = [
        "option_id", "option_order_index", "scorer", "value_head_hidden",
        "value_head_param_count", "reward_value_weight", "use_value_head",
        "use_reward_head", "seeds_n",
    ]
    for _, label in SUMMARY_METRICS:
        summary_fields += [f"{label}_mean", f"{label}_std"]
    summary_fields += [
        "plan_seconds_mean", "value_head_train_seconds_mean",
        "world_model_train_seconds_mean",
    ]
    pred_model_stats = (ml.get("world_model_metrics") or {}).get(
        vp.METRIC_PRED)
    wm_train_stats = ml.get("world_model_train_seconds")
    rows = []
    for oid in OPTION_ORDER:
        spec = vp.OPTION_SPECS[oid]
        entry = by[oid]
        row = {
            "option_id": oid,
            "option_order_index": int(spec["option_order_index"]),
            "scorer": spec["scorer"],
            "value_head_hidden": _fmt(spec["value_head_hidden"]),
            "value_head_param_count": _fmt(
                spec["value_head_param_count"]),
            "reward_value_weight": _fmt(spec["reward_value_weight"]),
            "use_value_head": _fmt(bool(spec["use_value_head"])),
            "use_reward_head": _fmt(bool(spec["use_reward_head"])),
            "seeds_n": int(entry["metrics"][vp.METRIC_PLAN]["n"]),
        }
        for key, label in SUMMARY_METRICS:
            if key in (vp.METRIC_PLAN, vp.METRIC_DIST):
                stats = entry["metrics"][key]
            elif key in (vp.METRIC_VALUE_REAL, vp.METRIC_VALUE_IMAG):
                stats = entry["diagnostics"][key]
            elif key == vp.METRIC_PRED:
                stats = pred_model_stats
            else:
                stats = entry["diagnostics"][key]
            mean, std = _stat_mean_std(stats)
            row[f"{label}_mean"] = mean
            row[f"{label}_std"] = std
        plan_stats = ((entry.get("cost_summary") or {}).get(
            "plan_seconds") or {})
        vh_stats = ((entry.get("cost_summary") or {}).get(
            "value_head_train_seconds") or {})
        row["plan_seconds_mean"] = _fmt(
            plan_stats.get("mean") if plan_stats else None)
        row["value_head_train_seconds_mean"] = _fmt(
            vh_stats.get("mean") if vh_stats else None)
        row["world_model_train_seconds_mean"] = _fmt(
            wm_train_stats.get("mean") if wm_train_stats else None)
        rows.append(row)
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader()
        w.writerows(rows)

    # ---- per_seed_metrics.csv: 21 planning runs ------------------------
    per_fields = [
        "option_id", "option_order_index", "scorer", "value_head_hidden",
        "value_head_param_count", "reward_value_weight", "use_value_head",
        "use_reward_head", "seed", "world_model_selected_config_id",
        "world_model_param_count",
        "planning_pellets_per_episode ↑",
        "planning_mean_distance_px ↓",
        "value_real_corr ↑", "value_imag1_corr ↑",
        "reward_head_corr ↑", "reward_head_auc ↑",
        "reward_head_r2 ↑", "reward_head_mse ↓",
        "pred_norm_mse ↓", "plan_seconds",
        "value_head_train_seconds", "world_model_train_seconds",
        "total_seed_seconds",
    ]
    per_rows = []
    for oid in OPTION_ORDER:
        spec = vp.OPTION_SPECS[oid]
        for run in vp._runs_for_option(res, oid):
            seed = int(run["seed"])
            model = model_map[seed]
            d = run["diagnostics"]
            row = {
                "option_id": oid,
                "option_order_index": int(spec["option_order_index"]),
                "scorer": spec["scorer"],
                "value_head_hidden": _fmt(spec["value_head_hidden"]),
                "value_head_param_count": _fmt(
                    spec["value_head_param_count"]),
                "reward_value_weight": _fmt(spec["reward_value_weight"]),
                "use_value_head": _fmt(bool(spec["use_value_head"])),
                "use_reward_head": _fmt(bool(spec["use_reward_head"])),
                "seed": seed,
                "world_model_selected_config_id": run["world_model"][
                    "selected_config_id"],
                "world_model_param_count": int(
                    run["world_model"]["param_count"]),
                "planning_pellets_per_episode ↑": _fmt(
                    run["metrics"][vp.METRIC_PLAN]),
                "planning_mean_distance_px ↓": _fmt(
                    run["metrics"][vp.METRIC_DIST]),
                "value_real_corr ↑": _fmt(d.get(vp.METRIC_VALUE_REAL)),
                "value_imag1_corr ↑": _fmt(d.get(vp.METRIC_VALUE_IMAG)),
                "reward_head_corr ↑": _fmt(d[vp.METRIC_REWARD_CORR]),
                "reward_head_auc ↑": _fmt(d[vp.METRIC_REWARD_AUC]),
                "reward_head_r2 ↑": _fmt(d[vp.METRIC_REWARD_R2]),
                "reward_head_mse ↓": _fmt(d[vp.METRIC_REWARD_MSE]),
                "pred_norm_mse ↓": _fmt(
                    model["world_model_diagnostics"]["pred_norm_mse"]),
                "plan_seconds": _fmt(run["plan_seconds"]),
                "value_head_train_seconds": _fmt(
                    run.get("value_head_train_seconds")),
                "world_model_train_seconds": _fmt(
                    model["train_seconds"]),
                "total_seed_seconds": _fmt(model["total_seed_seconds"]),
            }
            per_rows.append(row)
    with open(PER_SEED_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=per_fields)
        w.writeheader()
        w.writerows(per_rows)

    # ---- value_head_diagnostics.csv: 3 seeds x 3 hidden = 9 rows ------
    vh_fields = [
        "seed", "hidden", "value_head_param_count ↔", "train_count ↔",
        "train_seconds ↔", "n_real_latents ↔", "n_imagined_latents ↔",
        "initial_mse ↓", "final_mse ↓", "value_real_corr ↑",
        "value_imag1_corr ↑", "used_by_options",
    ]
    vh_rows = []
    for seed in vp.SEEDS:
        model = model_map[seed]
        for h in vp.VALUE_HIDDENS:
            rec = model["value_heads"][str(h)]
            info = rec["train_info"]
            diag = rec["diagnostics"]
            vh_rows.append({
                "seed": seed,
                "hidden": h,
                "value_head_param_count ↔": int(rec["param_count"]),
                "train_count ↔": int(rec["train_count"]),
                "train_seconds ↔": _fmt(rec["train_seconds"]),
                "n_real_latents ↔": int(info["n_real_latents"]),
                "n_imagined_latents ↔": int(info["n_imagined_latents"]),
                "initial_mse ↓": _fmt(info["initial_mse"]),
                "final_mse ↓": _fmt(info["final_mse"]),
                "value_real_corr ↑": _fmt(
                    diag[vp.METRIC_VALUE_REAL]),
                "value_imag1_corr ↑": _fmt(
                    diag[vp.METRIC_VALUE_IMAG]),
                "used_by_options": ";".join(rec["used_by_options"]),
            })
    with open(VALUE_HEAD_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=vh_fields)
        w.writeheader()
        w.writerows(vh_rows)

    # ---- reward_head_diagnostics.csv: 3 seeds --------------------------
    rw_fields = [
        "seed", "n ↔", "n_eat ↔", "n_non_eat ↔",
        "reward_head_corr ↑", "reward_head_auc ↑", "reward_head_r2 ↑",
        "reward_head_mse ↓", "target_mean ↔", "pred_mean ↔",
        "mean_pred_eat ↔", "mean_pred_non_eat ↔", "finite",
    ]
    rw_rows = []
    for seed in vp.SEEDS:
        pc = model_map[seed]["reward_head_precheck"]
        rw_rows.append({
            "seed": seed,
            "n ↔": int(pc["n"]),
            "n_eat ↔": int(pc["n_eat"]),
            "n_non_eat ↔": int(pc["n_non_eat"]),
            "reward_head_corr ↑": _fmt(pc["corr"]),
            "reward_head_auc ↑": _fmt(pc["auc"]),
            "reward_head_r2 ↑": _fmt(pc["r2"]),
            "reward_head_mse ↓": _fmt(pc["mse"]),
            "target_mean ↔": _fmt(pc.get("target_mean")),
            "pred_mean ↔": _fmt(pc.get("pred_mean")),
            "mean_pred_eat ↔": _fmt(pc.get("mean_pred_eat")),
            "mean_pred_non_eat ↔": _fmt(pc.get("mean_pred_non_eat")),
            "finite": _fmt(bool(pc["finite"])),
        })
    with open(REWARD_HEAD_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rw_fields)
        w.writeheader()
        w.writerows(rw_rows)

    # ---- model_diagnostics.csv: 3 seeds --------------------------------
    model_fields = [
        "seed", "world_model_selected_config_id", "train_episodes",
        "train_transitions", "capacity", "arm", "param_count ↔",
        "world_model_train_seconds ↔", "pred_norm_mse ↓",
        "pred_mse_1step ↓", "copy_latent_mse_1step ↓",
        "action_explained_latent_variance_fraction ↑",
        "predictor_action_to_state_variance_ratio ↑",
        "z_effective_rank ↔", "h_effective_rank ↔",
        "pred_z_effective_rank ↔", "pred_h_effective_rank ↔",
    ]
    model_rows = []
    for seed in vp.SEEDS:
        model = model_map[seed]
        d = model["world_model_diagnostics"]
        rep = model["representation_diagnostics"]
        wm = model["world_model"]
        model_rows.append({
            "seed": seed,
            "world_model_selected_config_id": wm["selected_config_id"],
            "train_episodes": int(wm["train_episodes"]),
            "train_transitions": int(wm["train_transitions"]),
            "capacity": wm["capacity"],
            "arm": wm["arm"],
            "param_count ↔": int(model["param_count"]),
            "world_model_train_seconds ↔": _fmt(model["train_seconds"]),
            "pred_norm_mse ↓": _fmt(d["pred_norm_mse"]),
            "pred_mse_1step ↓": _fmt(d["pred_mse_1step"]),
            "copy_latent_mse_1step ↓": _fmt(d["copy_latent_mse_1step"]),
            "action_explained_latent_variance_fraction ↑": _fmt(
                d["action_explained_latent_variance_fraction"]),
            "predictor_action_to_state_variance_ratio ↑": _fmt(
                d["predictor_action_to_state_variance_ratio"]),
            "z_effective_rank ↔": _fmt(rep["z_effective_rank"]),
            "h_effective_rank ↔": _fmt(rep["h_effective_rank"]),
            "pred_z_effective_rank ↔": _fmt(
                rep["pred_z_effective_rank"]),
            "pred_h_effective_rank ↔": _fmt(
                rep["pred_h_effective_rank"]),
        })
    with open(MODEL_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=model_fields)
        w.writeheader()
        w.writerows(model_rows)


# ---------------------------------------------------------------------------
# Healthcheck parity
# ---------------------------------------------------------------------------

def _payload_diff(a, b, prefix=""):
    """Compare JSON payloads; ignore nothing; report max numeric diff."""
    diffs = {}
    issues = []

    def rec(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            if set(x.keys()) != set(y.keys()):
                issues.append(f"{path}:keys")
            for key in sorted(set(x.keys()) & set(y.keys())):
                rec(x[key], y[key], f"{path}.{key}" if path else str(key))
            return
        if isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                issues.append(f"{path}:len")
            for i, (u, v) in enumerate(zip(x, y)):
                rec(u, v, f"{path}[{i}]")
            return
        is_num_x = isinstance(x, (int, float)) and not isinstance(x, bool)
        is_num_y = isinstance(y, (int, float)) and not isinstance(y, bool)
        if is_num_x and is_num_y:
            xf, yf = float(x), float(y)
            if not (math.isfinite(xf) and math.isfinite(yf)):
                issues.append(f"{path}:nonfinite")
                return
            diffs[path] = abs(xf - yf)
            return
        if x != y:
            issues.append(f"{path}:value")

    rec(a, b, prefix)
    max_diff = max(diffs.values()) if diffs else 0.0
    exact = bool(not issues and all(v == 0.0 for v in diffs.values()))
    return {
        "n_numeric_fields": len(diffs),
        "max_abs_diff": float(max_diff),
        "all_exact": exact,
        "issues": issues[:20],
    }


def _option_parity_payload(run):
    return {
        "option_id": run.get("option_id"),
        "option_order_index": run.get("option_order_index"),
        "scorer": run.get("scorer"),
        "value_head_hidden": run.get("value_head_hidden"),
        "value_head_param_count": run.get("value_head_param_count"),
        "use_value_head": run.get("use_value_head"),
        "use_reward_head": run.get("use_reward_head"),
        "reward_value_weight": run.get("reward_value_weight"),
        "strict_view_allow_reward": run.get("strict_view_allow_reward"),
        "seed": run.get("seed"),
        "status": run.get("status"),
        "world_model": run.get("world_model"),
        "world_model_param_digest": run.get("world_model_param_digest"),
        "value_head_reused_from": run.get("value_head_reused_from"),
        "value_head_train_count": run.get("value_head_train_count"),
        "value_head_param_digest": run.get("value_head_param_digest"),
        "metrics": run.get("metrics"),
        "diagnostics": run.get("diagnostics"),
        "per_episode_pellets": run.get("per_episode_pellets"),
        "mean_distance_per_episode": run.get("mean_distance_per_episode"),
        "action_histogram": run.get("action_histogram"),
    }


def _model_parity_payload(model):
    vhs = model.get("value_heads") or {}
    return {
        "seed": model.get("seed"),
        "status": model.get("status"),
        "steps": model.get("steps"),
        "world_model": model.get("world_model"),
        "train_episodes": model.get("train_episodes"),
        "train_transitions": model.get("train_transitions"),
        "param_count": model.get("param_count"),
        "reward_head_param_count": model.get("reward_head_param_count"),
        "world_model_diagnostics": model.get("world_model_diagnostics"),
        "representation_diagnostics": model.get(
            "representation_diagnostics"),
        "reward_head_precheck": model.get("reward_head_precheck"),
        "strict_view_permission_check": model.get(
            "strict_view_permission_check"),
        "model_param_digest_before_planning": model.get(
            "model_param_digest_before_planning"),
        "model_param_digest_after_planning": model.get(
            "model_param_digest_after_planning"),
        "model_params_unchanged_after_planning": model.get(
            "model_params_unchanged_after_planning"),
        "value_heads": {
            h: {
                "hidden": (vhs.get(h) or {}).get("hidden"),
                "param_count": (vhs.get(h) or {}).get("param_count"),
                "train_count": (vhs.get(h) or {}).get("train_count"),
                "train_info": (vhs.get(h) or {}).get("train_info"),
                "diagnostics": (vhs.get(h) or {}).get("diagnostics"),
                "used_by_options": (vhs.get(h) or {}).get(
                    "used_by_options"),
                "param_digest_before_planning": (
                    vhs.get(h) or {}).get("param_digest_before_planning"),
                "param_digest_after_planning": (
                    vhs.get(h) or {}).get("param_digest_after_planning"),
                "params_unchanged_after_planning": (
                    vhs.get(h) or {}).get(
                        "params_unchanged_after_planning"),
            } for h in [str(x) for x in vp.VALUE_HIDDENS]
        },
        "reuse_audit": model.get("reuse_audit"),
    }


def compute_healthcheck_parity(formal_res, hc_res):
    """Compare seed-139 healthcheck with formal seed 139 exactly."""
    formal_models = {int(m["seed"]): m for m in (formal_res.get("models") or [])
                     if m.get("status") == "completed"}
    hc_models = {int(m["seed"]): m for m in (hc_res.get("models") or [])
                 if m.get("status") == "completed"}
    fm = formal_models.get(vp.HEALTHCHECK_SEED)
    hm = hc_models.get(vp.HEALTHCHECK_SEED)
    if fm is None or hm is None:
        model_coord = {
            "seed": vp.HEALTHCHECK_SEED, "present": False,
            "n_numeric_fields": 0, "max_abs_diff": None,
            "all_exact": False, "issues": ["missing model record"],
        }
    else:
        diff = _payload_diff(
            _model_parity_payload(fm), _model_parity_payload(hm),
            prefix="model")
        model_coord = {"seed": vp.HEALTHCHECK_SEED, "present": True, **diff}

    option_coords = []
    overall = 0.0 if model_coord["max_abs_diff"] is None \
        else float(model_coord["max_abs_diff"])
    all_exact = bool(model_coord["all_exact"])
    total_fields = int(model_coord["n_numeric_fields"])
    for oid in vp.OPTION_ORDER:
        frs = [r for r in vp._runs_for_option(formal_res, oid)
               if int(r.get("seed", -1)) == vp.HEALTHCHECK_SEED]
        hrs = [r for r in vp._runs_for_option(hc_res, oid)
               if int(r.get("seed", -1)) == vp.HEALTHCHECK_SEED]
        if len(frs) != 1 or len(hrs) != 1:
            option_coords.append({
                "option_id": oid, "seed": vp.HEALTHCHECK_SEED,
                "present": False, "n_numeric_fields": 0,
                "max_abs_diff": None, "all_exact": False,
                "issues": ["missing formal or healthcheck run"],
            })
            all_exact = False
            continue
        diff = _payload_diff(
            _option_parity_payload(frs[0]),
            _option_parity_payload(hrs[0]), prefix=oid)
        overall = max(overall, float(diff["max_abs_diff"]))
        all_exact = bool(all_exact and diff["all_exact"])
        total_fields += int(diff["n_numeric_fields"])
        option_coords.append({
            "option_id": oid, "seed": vp.HEALTHCHECK_SEED,
            "present": True, **diff,
        })
    return {
        "technical_only": True,
        "coordinate_seed": vp.HEALTHCHECK_SEED,
        "option_ids": list(vp.OPTION_ORDER),
        "model_coordinate": model_coord,
        "option_coordinates": option_coords,
        "total_numeric_fields": int(total_fields),
        "overall_max_abs_diff": float(overall),
        "all_exact": bool(all_exact),
    }


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def make_figure(res, out_path=FIGURE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by = res["analysis"]["by_option"]
    dec = res["decision"]
    models = res["models"]

    option_colors = {
        "value_only_h64": "#4C72B0",
        "value_only_h128": "#6A93C8",
        "value_only_h256": "#8FB3DE",
        "reward_only": "#55A868",
        "reward_plus_value_h64": "#DD8452",
        "reward_plus_value_h128": "#E39A6E",
        "reward_plus_value_h256": "#C44E52",
    }
    option_labels = {
        "value_only_h64": "value\nh64",
        "value_only_h128": "value\nh128",
        "value_only_h256": "value\nh256",
        "reward_only": "reward\nonly",
        "reward_plus_value_h64": "rew+val\nh64",
        "reward_plus_value_h128": "rew+val\nh128",
        "reward_plus_value_h256": "rew+val\nh256",
    }
    xpos = np.asarray([0.0, 1.0, 2.0, 3.35, 4.75, 5.75, 6.75])
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8))
    ax_plan, ax_cap, ax_vhead, ax_reward = axes.ravel()

    # ---- A: primary planning metric across 7 options -------------------
    means_a, stds_a = [], []
    max_val = 0.0
    for i, oid in enumerate(OPTION_ORDER):
        stats = by[oid]["metrics"][vp.METRIC_PLAN]
        vals = np.asarray(stats["values"], dtype=np.float64)
        m, s = float(stats["mean"]), float(stats["std"])
        means_a.append(m)
        stds_a.append(s)
        max_val = max(max_val, float(vals.max()), m + s)
        ax_plan.bar(xpos[i], m, width=0.74, color=option_colors[oid],
                    alpha=0.86, edgecolor="#222222", linewidth=0.8,
                    zorder=2)
        jitter = rng.uniform(-0.13, 0.13, size=vals.size)
        ax_plan.scatter(xpos[i] + jitter, vals, s=34, color="#111111",
                        zorder=4, alpha=0.9)
        ax_plan.errorbar(xpos[i], m, yerr=s, fmt="none", ecolor="#222222",
                         elinewidth=1.2, capsize=4, zorder=3)
        label_y = max(m + s, float(vals.max())) + 0.025 * max(
            max_val, 1e-9)
        ax_plan.text(xpos[i], label_y,
                     f"{m:.3f}", ha="center", va="bottom", fontsize=8.4,
                     fontweight="bold")
    ax_plan.set_xticks(xpos)
    ax_plan.set_xticklabels([option_labels[o] for o in OPTION_ORDER],
                            fontsize=8.2)
    ax_plan.set_ylabel("planning_pellets_per_episode ↑", fontsize=9.5)
    ax_plan.set_title(
        "A. Primary: planning_pellets_per_episode ↑ "
        "(mean ± sd, seeds 139–141; 21 planning runs)",
        fontsize=10.4, pad=8)
    ax_plan.grid(axis="y", alpha=0.25, zorder=0)
    top = max(max_val * 1.62, 0.9)
    ax_plan.set_ylim(0.0, top)
    ax_plan.set_xlim(-0.7, 7.45)
    ax_plan.margins(x=0.02)
    ax_plan.text(
        0.5, 0.975,
        f"verdict = {dec['bottleneck_verdict']}\n"
        f"capacity = {dec['value_head_capacity_verdict']} | "
        f"scoring = {dec['scoring_verdict']}\n"
        f"best scoring option = {dec['best_scoring_option_id']}",
        transform=ax_plan.transAxes, ha="center", va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F7F7F7",
                  edgecolor="#BBBBBB"), zorder=6)

    # ---- B: value-head capacity path -----------------------------------
    h_x = np.asarray([0.0, 1.0, 2.0])
    series = [
        ("value_only", vp.VALUE_ONLY_OPTIONS, "#4C72B0", "o", -0.06),
        ("reward_plus_value (β=1.0)",
         vp.REWARD_PLUS_VALUE_OPTIONS, "#DD8452", "s", 0.06),
    ]
    max_b = 0.0
    for label, opts, color, marker, offset in series:
        ms, ss = [], []
        for oid in opts:
            stats = by[oid]["metrics"][vp.METRIC_PLAN]
            vals = np.asarray(stats["values"], dtype=np.float64)
            m, s = float(stats["mean"]), float(stats["std"])
            ms.append(m)
            ss.append(s)
            max_b = max(max_b, float(vals.max()), m + s)
            ax_cap.scatter(np.full(vals.size, h_x[len(ms) - 1] + offset)
                           + rng.uniform(-0.035, 0.035, size=vals.size),
                           vals, s=30, color=color, alpha=0.65, zorder=4,
                           edgecolor="none")
        ax_cap.errorbar(h_x + offset, ms, yerr=ss, marker=marker,
                        markersize=7.5, linewidth=2.0, capsize=5,
                        color=color, label=label, zorder=3)
        series_vals = [np.asarray(
            by[oid]["metrics"][vp.METRIC_PLAN]["values"], dtype=np.float64)
            for oid in opts]
        for x, m, s, vals in zip(h_x + offset, ms, ss, series_vals):
            label_y = max(m + s, float(vals.max())) + 0.022 * max(
                max_b, 0.5)
            ax_cap.text(x, label_y,
                        f"{m:.3f}", ha="center", va="bottom", fontsize=7.8,
                        color=color, fontweight="bold")
    ax_cap.set_xticks(h_x)
    ax_cap.set_xticklabels(
        [f"hidden={h}\n({vp.EXPECTED_VALUE_HEAD_PARAMS[h]:,} params)"
         for h in vp.VALUE_HIDDENS], fontsize=8.4)
    ax_cap.set_ylabel("planning_pellets_per_episode ↑", fontsize=9.5)
    ax_cap.set_title(
        "B. Value-head capacity path: pellets/episode ↑ by hidden "
        "(mean ± sd)", fontsize=10.4, pad=8)
    ax_cap.set_xlim(-0.45, 2.45)
    ax_cap.set_ylim(0.0, max(max_b * 1.34, 0.9))
    ax_cap.grid(axis="y", alpha=0.25, zorder=0)
    ax_cap.legend(fontsize=8.0, loc="upper left", frameon=True)

    # ---- C: value-head readout diagnostic ------------------------------
    real_corr = {h: [] for h in vp.VALUE_HIDDENS}
    imag_corr = {h: [] for h in vp.VALUE_HIDDENS}
    for model in models:
        for h in vp.VALUE_HIDDENS:
            diag = model["value_heads"][str(h)]["diagnostics"]
            real_corr[h].append(float(diag[vp.METRIC_VALUE_REAL]))
            imag_corr[h].append(float(diag[vp.METRIC_VALUE_IMAG]))
    width_c = 0.34
    for j, (name, store, color) in enumerate((
            ("value_real_corr ↑", real_corr, "#4C72B0"),
            ("value_imag1_corr ↑", imag_corr, "#DD8452"))):
        offs = h_x + (j - 0.5) * width_c
        for i, h in enumerate(vp.VALUE_HIDDENS):
            vals = np.asarray(store[h], dtype=np.float64)
            m = float(vals.mean())
            s = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            ax_vhead.bar(offs[i], m, width=width_c * 0.9, color=color,
                         alpha=0.86, edgecolor="#222222", linewidth=0.7,
                         label=name if i == 0 else None, zorder=2)
            ax_vhead.scatter(offs[i] + rng.uniform(-0.045, 0.045,
                                                   size=vals.size),
                             vals, s=26, color="#111111", alpha=0.85,
                             zorder=4)
            ax_vhead.errorbar(offs[i], m, yerr=s, fmt="none",
                              ecolor="#222222", elinewidth=1.1,
                              capsize=3.5, zorder=3)
            ax_vhead.text(offs[i], m + s + 0.025, f"{m:.3f}",
                          ha="center", va="bottom", fontsize=7.2)
    ax_vhead.set_xticks(h_x)
    ax_vhead.set_xticklabels(
        [f"hidden={h}" for h in vp.VALUE_HIDDENS], fontsize=8.6)
    ax_vhead.set_ylabel("held-out correlation ↑", fontsize=9.5)
    ax_vhead.set_title(
        "C. Diagnostic only: value-head readout corr ↑ by hidden "
        "(mean ± sd, n=3 seeds)", fontsize=10.4, pad=8)
    ax_vhead.set_ylim(0.0, 1.22)
    ax_vhead.grid(axis="y", alpha=0.25, zorder=0)
    ax_vhead.legend(fontsize=8.0, loc="upper left", frameon=True)

    # ---- D: reward-head pre-action held-out diagnostic -----------------
    rw_metrics = [
        (vp.METRIC_REWARD_CORR, "reward_head_corr ↑", "#55A868"),
        (vp.METRIC_REWARD_AUC, "reward_head_auc ↑", "#8172B3"),
        (vp.METRIC_REWARD_R2, "reward_head_r2 ↑", "#C44E52"),
    ]
    seed_x = np.asarray([0.0, 1.0, 2.0])
    width_d = 0.24
    all_rw = []
    for j, (key, label, color) in enumerate(rw_metrics):
        offs = seed_x + (j - 1) * width_d
        vals = [float(m["reward_head_precheck"][
            {vp.METRIC_REWARD_CORR: "corr",
             vp.METRIC_REWARD_AUC: "auc",
             vp.METRIC_REWARD_R2: "r2"}[key]]) for m in models]
        all_rw.extend(vals)
        ax_reward.bar(offs, vals, width=width_d * 0.9, color=color,
                      alpha=0.86, edgecolor="#222222", linewidth=0.7,
                      label=label, zorder=2)
        for x, v in zip(offs, vals):
            va = "bottom" if v >= 0 else "top"
            dy = 0.025 if v >= 0 else -0.025
            ax_reward.text(x, v + dy, f"{v:.3f}", ha="center", va=va,
                           fontsize=7.3)
    ax_reward.axhline(0.0, color="#333333", linewidth=1.0, zorder=1)
    ax_reward.set_xticks(seed_x)
    ax_reward.set_xticklabels([f"seed {s}" for s in vp.SEEDS],
                              fontsize=8.6)
    ax_reward.set_ylabel("held-out reward metric ↑", fontsize=9.5)
    ax_reward.set_title(
        "D. Diagnostic only: reward-head held-out pre-action metrics ↑ "
        "(1024 transitions, seed 777)", fontsize=10.4, pad=8)
    lo = min(0.0, min(all_rw)) * 1.30 - 0.06
    hi = max(1.15, max(all_rw) * 1.28)
    ax_reward.set_ylim(lo, hi)
    ax_reward.grid(axis="y", alpha=0.25, zorder=0)
    ax_reward.legend(fontsize=7.8, loc="upper left", frameon=True)

    fig.suptitle(
        "Stage 2 (seeds 139–141): fixed Stage-1 best world model = "
        "original residual\n"
        "64 episodes, default 219,461 params, 600 steps; 1 model + 3 value "
        "heads per seed, 7 planning options\n"
        "Sole primary criterion: planning_pellets_per_episode ↑ (24×64 "
        "strict CEM, plan_seed=9000, horizon=4, gamma=1.0; no 0.75 floor, "
        "no p-value gate; diagnostics never gate)",
        fontsize=10.4, y=0.985)
    fig.text(
        0.5, 0.012,
        f"value_only larger−h64 = "
        f"{dec['value_head_capacity_effect_value_only']:+.4f} | "
        f"rew+val larger−h64 = "
        f"{dec['value_head_capacity_effect_reward_plus_value']:+.4f} | "
        f"reward_only − best value_only = "
        f"{dec['reward_only_minus_best_value_only']:+.4f} | "
        f"best rew+val − best value_only = "
        f"{dec['best_reward_plus_value_minus_best_value_only']:+.4f}\n"
        f"verdict = {dec['bottleneck_verdict']} | "
        f"capacity = {dec['value_head_capacity_verdict']} | "
        f"scoring = {dec['scoring_verdict']}",
        ha="center", va="bottom", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F7F7F7",
                  edgecolor="#BBBBBB"))
    fig.tight_layout(rect=(0, 0.085, 1, 0.91), h_pad=2.7, w_pad=2.2)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    with open(RESULTS, "r", encoding="utf-8") as f:
        res = json.load(f)
    validate_results(res)
    write_csvs(res)
    make_figure(res)
    parity = None
    if os.path.exists(HEALTHCHECK):
        with open(HEALTHCHECK, "r", encoding="utf-8") as f:
            hc = json.load(f)
        parity = compute_healthcheck_parity(res, hc)
        parity["healthcheck_passed"] = bool(
            (hc.get("healthcheck") or {}).get("passed"))
        parity["healthcheck_json_sha256"] = _sha(HEALTHCHECK)
        with open(PARITY_JSON, "w", encoding="utf-8") as f:
            json.dump(parity, f, indent=1, allow_nan=False)
        print(f"wrote {PARITY_JSON}")
        print("healthcheck parity:", json.dumps(parity))
    print(f"wrote {SUMMARY_CSV}")
    print(f"wrote {PER_SEED_CSV}")
    print(f"wrote {VALUE_HEAD_CSV}")
    print(f"wrote {REWARD_HEAD_CSV}")
    print(f"wrote {MODEL_CSV}")
    print(f"wrote {FIGURE}")
    print("decision:", json.dumps(res["decision"], indent=1))


if __name__ == "__main__":
    main()
