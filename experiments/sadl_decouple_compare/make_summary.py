"""Build 2x2 summary CSVs, figure and healthcheck parity for stage 1.

Reads the completed formal ``results.json`` (seeds 136-138, residual only,
2x2 data/capacity decoupling), validates structural/integrity invariants,
and writes:
  * summary_table.csv             (4 configs, mean +/- sample std over seeds)
  * per_seed_metrics.csv          (12 runs, one row per seed x config)
  * decouple_planning_summary.png (2x2: primary interaction plot + diagnostics
    + runtime; primary metric clearly marked, diagnostics marked diagnostic
    only)
  * healthcheck_parity.json       (seed-136 healthcheck vs formal coordinates)

Run (pure numpy + matplotlib):
    /c/ProgramData/miniforge3/python \
        experiments/sadl_decouple_compare/make_summary.py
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

import sadl_decouple_compare as sd  # noqa: E402

RESULTS = os.path.join(HERE, "results.json")
HEALTHCHECK = os.path.join(HERE, "healthcheck.json")
SUMMARY_CSV = os.path.join(HERE, "summary_table.csv")
PER_SEED_CSV = os.path.join(HERE, "per_seed_metrics.csv")
FIGURE = os.path.join(HERE, "decouple_planning_summary.png")
PARITY_JSON = os.path.join(HERE, "healthcheck_parity.json")

CONFIG_ORDER = list(sd.CONFIG_ORDER)

# (metric key, displayed name with direction symbol)
SUMMARY_METRICS = [
    ("latent_value_cem_pellets_per_episode",
     "latent_value_cem_pellets_per_episode ↑"),
    ("latent_value_cem_mean_distance_px",
     "latent_value_cem_mean_distance_px ↓"),
    ("pred_norm_mse", "pred_norm_mse ↓"),
    ("pred_mse_1step", "pred_mse_1step ↓"),
    ("copy_latent_mse_1step", "copy_latent_mse_1step ↓"),
    ("action_explained_latent_variance_fraction",
     "action_explained_latent_variance_fraction ↑"),
    ("predictor_action_to_state_variance_ratio",
     "predictor_action_to_state_variance_ratio ↑"),
    ("value_real_corr", "value_real_corr ↑"),
    ("value_imag1_corr", "value_imag1_corr ↑"),
    ("z_effective_rank", "z_effective_rank ↔"),
    ("h_effective_rank", "h_effective_rank ↔"),
    ("pred_z_effective_rank", "pred_z_effective_rank ↔"),
    ("pred_h_effective_rank", "pred_h_effective_rank ↔"),
]


def _sha(path):
    return sd._sha(path)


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
    if int(status.get("planned_runs", -1)) != 12:
        errors.append("planned_runs != 12")
    if int(status.get("completed_runs", -1)) != 12:
        errors.append("completed_runs != 12")
    if [int(s) for s in res.get("seeds", [])] != sd.SEEDS:
        errors.append("seeds mismatch")
    if list(res.get("config_results", {}).keys()) != CONFIG_ORDER:
        errors.append("config order mismatch")
    for cid in CONFIG_ORDER:
        runs = sd._runs_for_config(res, cid)
        if [int(r.get("seed", -1)) for r in runs] != sd.SEEDS:
            errors.append(f"{cid}: seed alignment mismatch")
        for run in runs:
            spec = sd.CONFIG_SPECS[cid]
            if int(run.get("param_count", -1)) != int(
                    sd.EXPECTED_PARAM_COUNTS[spec["capacity"]]):
                errors.append(f"{cid}: param_count mismatch")
            if int(run.get("train_episodes", -1)) != int(
                    spec["train_episodes"]):
                errors.append(f"{cid}: train_episodes mismatch")
            if int(run.get("value_head_hidden", -1)) != (
                    sd.EXPECTED_VALUE_HEAD_HIDDEN):
                errors.append(f"{cid}: value_head_hidden mismatch")
            if not sd._all_metrics_finite(run.get("metrics", {})):
                errors.append(f"{cid}: non-finite metric")
    if res.get("protocol_sha256") != _sha(os.path.join(ROOT, sd.PROTOCOL_REL)):
        errors.append("protocol sha256 mismatch")
    if res.get("script_sha256") != _sha(
            os.path.join(EXAMPLES, "sadl_decouple_compare.py")):
        errors.append("script sha256 mismatch")
    if not sd._integrity_ok(res.get("integrity_before", {}) or {}):
        errors.append("integrity_before not ok")
    if not sd._integrity_ok(res.get("integrity_after", {}) or {}):
        errors.append("integrity_after not ok")
    dec = res.get("decision", {}) or {}
    if dec.get("complete") is not True:
        errors.append("decision not complete")
    best = res.get("best_world_model") or {}
    if best.get("status") != "SELECTED":
        errors.append("best_world_model not selected")
    if best != dec.get("best_world_model_selection"):
        errors.append("best_world_model != decision selection")
    if errors:
        raise SystemExit("results validation failed: " + "; ".join(errors))


def _summary_value(summ, key, field="mean"):
    return float(summ[key][field])


def write_csvs(res, summary_csv=SUMMARY_CSV, per_seed_csv=PER_SEED_CSV):
    summary_fields = [
        "config_id", "data_tier", "train_episodes", "train_transitions",
        "capacity", "arm", "param_count", "seeds_n",
    ]
    for _, label in SUMMARY_METRICS:
        summary_fields += [f"{label}_mean", f"{label}_std"]
    summary_fields += [
        "train_seconds_mean", "value_head_seconds_mean",
        "diagnostics_seconds_mean", "plan_seconds_mean", "total_seconds_mean",
    ]
    rows = []
    for cid in CONFIG_ORDER:
        spec = sd.CONFIG_SPECS[cid]
        cell = res["config_results"][cid]
        runs = sd._runs_for_config(res, cid)
        summ = cell["summary"]
        row = {
            "config_id": cid,
            "data_tier": spec["data_tier"],
            "train_episodes": spec["train_episodes"],
            "train_transitions": int(runs[0]["train_transitions"]),
            "capacity": spec["capacity"],
            "arm": spec["arm"],
            "param_count": int(runs[0]["param_count"]),
            "seeds_n": len(runs),
        }
        for key, label in SUMMARY_METRICS:
            row[f"{label}_mean"] = f"{_summary_value(summ, key, 'mean'):.10g}"
            row[f"{label}_std"] = f"{_summary_value(summ, key, 'std'):.10g}"
        for sec in ("train_seconds", "value_head_seconds",
                    "diagnostics_seconds", "plan_seconds", "total_seconds"):
            row[f"{sec}_mean"] = f"{float(np.mean([r[sec] for r in runs])):.6f}"
        rows.append(row)
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader()
        w.writerows(rows)

    per_fields = [
        "config_id", "seed", "data_tier", "train_episodes", "capacity", "arm",
        "param_count", "value_head_hidden", "value_head_param_count",
    ]
    per_metrics = [
        "latent_value_cem_pellets_per_episode ↑",
        "latent_value_cem_mean_distance_px ↓",
        "pred_norm_mse ↓",
        "pred_mse_1step ↓",
        "copy_latent_mse_1step ↓",
        "action_explained_latent_variance_fraction ↑",
        "predictor_action_to_state_variance_ratio ↑",
        "value_real_corr ↑",
        "value_imag1_corr ↑",
        "z_effective_rank ↔",
        "h_effective_rank ↔",
        "pred_z_effective_rank ↔",
        "pred_h_effective_rank ↔",
    ]
    key_by_label = {label: key for key, label in SUMMARY_METRICS}
    per_fields += per_metrics
    per_fields += [
        "train_seconds", "value_head_seconds", "diagnostics_seconds",
        "plan_seconds", "total_seconds",
    ]
    per_rows = []
    for cid in CONFIG_ORDER:
        spec = sd.CONFIG_SPECS[cid]
        for run in sd._runs_for_config(res, cid):
            row = {
                "config_id": cid,
                "seed": int(run["seed"]),
                "data_tier": spec["data_tier"],
                "train_episodes": spec["train_episodes"],
                "capacity": spec["capacity"],
                "arm": spec["arm"],
                "param_count": int(run["param_count"]),
                "value_head_hidden": int(run["value_head_hidden"]),
                "value_head_param_count": int(run["value_head_param_count"]),
            }
            for label in per_metrics:
                row[label] = f"{float(run['metrics'][key_by_label[label]]):.10g}"
            for sec in ("train_seconds", "value_head_seconds",
                        "diagnostics_seconds", "plan_seconds",
                        "total_seconds"):
                row[sec] = f"{float(run[sec]):.6f}"
            per_rows.append(row)
    with open(per_seed_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=per_fields)
        w.writeheader()
        w.writerows(per_rows)


def _numeric_leaves(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_numeric_leaves(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(_numeric_leaves(v, f"{prefix}[{i}]"))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if math.isfinite(float(obj)):
            out[prefix] = float(obj)
    return out


def compute_healthcheck_parity(formal_res, hc_res):
    """Compare seed-136 healthcheck runs with formal same coordinates."""
    coords = []
    overall = 0.0
    all_exact = True
    for cid in sd.HEALTHCHECK_CONFIGS:
        formal_runs = [r for r in sd._runs_for_config(formal_res, cid)
                       if int(r.get("seed", -1)) == sd.HEALTHCHECK_SEED]
        hc_runs = [r for r in sd._runs_for_config(hc_res, cid)
                   if int(r.get("seed", -1)) == sd.HEALTHCHECK_SEED]
        if len(formal_runs) != 1 or len(hc_runs) != 1:
            coords.append({
                "config_id": cid, "seed": sd.HEALTHCHECK_SEED,
                "present": False, "max_abs_diff": None, "all_exact": False,
            })
            all_exact = False
            continue
        fr, hr = formal_runs[0], hc_runs[0]
        f_metrics = _numeric_leaves(fr.get("metrics", {}), "metrics")
        h_metrics = _numeric_leaves(hr.get("metrics", {}), "metrics")
        plan_fields = {
            "per_episode_pellets": (fr.get("per_episode_pellets", []),
                                    hr.get("per_episode_pellets", [])),
            "mean_distance_per_episode": (
                fr.get("mean_distance_per_episode", []),
                hr.get("mean_distance_per_episode", [])),
            "action_histogram": (fr.get("action_histogram", {}),
                                 hr.get("action_histogram", {})),
        }
        diffs = {}
        keys = sorted(set(f_metrics) | set(h_metrics))
        for k in keys:
            a = f_metrics.get(k)
            b = h_metrics.get(k)
            if a is None or b is None:
                diffs[k] = None
            else:
                diffs[k] = abs(a - b)
        for name, (a, b) in plan_fields.items():
            la = _numeric_leaves(a, name)
            lb = _numeric_leaves(b, name)
            for k in sorted(set(la) | set(lb)):
                x, y = la.get(k), lb.get(k)
                diffs[k] = None if (x is None or y is None) else abs(x - y)
        bad = {k: v for k, v in diffs.items() if v is None or v > 0.0}
        max_diff = 0.0 if not diffs else max(
            (v for v in diffs.values() if v is not None), default=0.0)
        exact = bool(not bad and all(v == 0.0 for v in diffs.values()))
        overall = max(overall, max_diff)
        all_exact = bool(all_exact and exact)
        coords.append({
            "config_id": cid,
            "seed": sd.HEALTHCHECK_SEED,
            "present": True,
            "n_numeric_fields": len(diffs),
            "max_abs_diff": float(max_diff),
            "all_exact": exact,
            "differing_fields": sorted(bad)[:20],
        })
    return {
        "technical_only": True,
        "coordinate_seed": sd.HEALTHCHECK_SEED,
        "configs": list(sd.HEALTHCHECK_CONFIGS),
        "coordinates": coords,
        "overall_max_abs_diff": float(overall),
        "all_exact": all_exact,
    }


def make_figure(res, out_path=FIGURE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "original": "#4C72B0",
        "data_only": "#55A868",
        "capacity_only": "#DD8452",
        "both": "#C44E52",
    }
    cap_colors = {"default": "#4C72B0", "expanded": "#C44E52"}
    short = {
        "original": "original\n64 ep, default",
        "data_only": "data_only\n256 ep, default",
        "capacity_only": "capacity_only\n64 ep, expanded",
        "both": "both\n256 ep, expanded",
    }
    xcells = {
        "original": 0.0,
        "data_only": 1.0,
        "capacity_only": 2.1,
        "both": 3.1,
    }
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.4))
    ax_plan, ax_pred, ax_diag, ax_time = axes.ravel()

    # A: interaction plot 2x2 (primary)
    cap_cells = {
        "default": ((64, "original"), (256, "data_only")),
        "expanded": ((64, "capacity_only"), (256, "both")),
    }
    for cap, marker, offset in (("default", "o", -0.04),
                                ("expanded", "s", 0.04)):
        xs, means, stds = [], [], []
        for n_ep, cid in cap_cells[cap]:
            runs = sd._runs_for_config(res, cid)
            vals = np.asarray(
                [r["metrics"][sd.METRIC_PLAN] for r in runs],
                dtype=np.float64)
            m = float(vals.mean())
            s = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            xs.append(n_ep + offset)
            means.append(m)
            stds.append(s)
            jitter = rng.uniform(-9.0, 9.0, size=vals.size)
            ax_plan.scatter(np.asarray([n_ep + offset]) + jitter, vals,
                            s=30, color=cap_colors[cap], alpha=0.55,
                            zorder=4, edgecolor="none")
            ax_plan.text(n_ep + offset, m, f"{m:.3f}", ha="center",
                         va="bottom", fontsize=8.8, fontweight="bold",
                         color=cap_colors[cap])
        ax_plan.errorbar(xs, means, yerr=stds, marker=marker, markersize=8,
                         linewidth=2.0, capsize=5, color=cap_colors[cap],
                         label=f"capacity={cap}", zorder=3)
    ax_plan.set_xticks([64, 256])
    ax_plan.set_xticklabels(["64 episodes (2048 transitions)",
                             "256 episodes (8192 transitions, 4×)"],
                            fontsize=8.8)
    ax_plan.set_xlim(30, 292)
    ax_plan.set_ylabel(sd.METRIC_PLAN + " ↑", fontsize=9.5)
    ax_plan.set_title("A. Primary (2×2 interaction): pellets/episode ↑ "
                      "(mean ± sd, seeds 136–138)", fontsize=10.5, pad=8)
    ax_plan.grid(axis="y", alpha=0.25, zorder=0)
    ymax = max(
        max(r["metrics"][sd.METRIC_PLAN]
            for cid in CONFIG_ORDER
            for r in sd._runs_for_config(res, cid)),
        0.01)
    ax_plan.set_ylim(0.0, ymax * 1.30)
    ax_plan.legend(fontsize=8.2, loc="upper left", frameon=True)
    dec = res["decision"]
    best = dec["best_world_model_selection"]
    ax_plan.text(
        0.5, 0.96,
        f"Data main effect = {dec['data_main_effect']:+.3f} | "
        f"Capacity main effect = {dec['capacity_main_effect']:+.3f} | "
        f"data_only−capacity_only = "
        f"{dec['data_only_vs_capacity_only']:+.3f}\n"
        f"verdict = {dec['factor_verdict']}\n"
        f"selected best = {best['selected_config_id']} "
        f"({best['selection_reason']})",
        transform=ax_plan.transAxes, ha="center", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F7F7F7",
                  edgecolor="#BBBBBB"))

    # B/C/D: bar panels for 4 cells
    xpos = [xcells[c] for c in CONFIG_ORDER]

    def _bars(ax, metric_key, title, ylabel, baseline=None):
        means, stds = [], []
        for i, cid in enumerate(CONFIG_ORDER):
            runs = sd._runs_for_config(res, cid)
            vals = np.asarray([r["metrics"][metric_key] for r in runs],
                              dtype=np.float64)
            m = float(vals.mean())
            s = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            means.append(m)
            stds.append(s)
            ax.bar(xpos[i], m, width=0.68, color=colors[cid], alpha=0.82,
                   edgecolor="#222222", linewidth=0.8, zorder=2)
            jitter = rng.uniform(-0.09, 0.09, size=vals.size)
            ax.scatter(xpos[i] + jitter, vals, s=26, color="#111111",
                       zorder=4, alpha=0.9)
            ax.errorbar(xpos[i], m, yerr=s, fmt="none", ecolor="#222222",
                        elinewidth=1.2, capsize=4, zorder=3)
            ax.text(xpos[i], m + s + (0.03 * max(means) if max(means) else 0.03),
                    f"{m:.3f}", ha="center", va="bottom", fontsize=8.5)
        if baseline is not None:
            ax.axhline(baseline, color="#777777", linestyle="--",
                       linewidth=1.2, zorder=1)
            ax.text(xpos[-1] + 0.42, baseline, "copy baseline = 1.0",
                    ha="right", va="bottom", fontsize=8, color="#555555")
        ax.set_xticks(xpos)
        ax.set_xticklabels([short[c] for c in CONFIG_ORDER], fontsize=7.8)
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.grid(axis="y", alpha=0.25, zorder=0)
        lo = min(0.0, min(m - s for m, s in zip(means, stds)))
        hi = max(m + s for m, s in zip(means, stds))
        span = max(hi - lo, 1e-6)
        ax.set_ylim(lo - 0.10 * span, hi + 0.23 * span)
        ax.margins(x=0.10)

    _bars(ax_pred, sd.METRIC_PRED,
          "B. Diagnostic only: pred_norm_mse ↓ (copy baseline = 1.0)",
          "pred_norm_mse ↓", baseline=1.0)

    # C: grouped diagnostic bars (action variance fraction + value correlations)
    diag_metrics = [
        ("action_explained_latent_variance_fraction",
         "action_explained_latent_variance_fraction ↑", "#4C72B0"),
        ("value_real_corr", "value_real_corr ↑", "#55A868"),
        ("value_imag1_corr", "value_imag1_corr ↑", "#DD8452"),
    ]
    width = 0.24
    for j, (metric_key, label, color) in enumerate(diag_metrics):
        vals = []
        for cid in CONFIG_ORDER:
            runs = sd._runs_for_config(res, cid)
            vals.append(float(np.mean(
                [r["metrics"][metric_key] for r in runs])))
        offsets = [x + (j - 1) * width for x in xpos]
        ax_diag.bar(offsets, vals, width=width * 0.9, color=color,
                    alpha=0.82, edgecolor="#222222", linewidth=0.6,
                    label=label, zorder=2)
        for x, v in zip(offsets, vals):
            ax_diag.text(x, v + 0.02, f"{v:.2f}", ha="center", va="bottom",
                         fontsize=6.6)
    ax_diag.set_xticks(xpos)
    ax_diag.set_xticklabels([short[c] for c in CONFIG_ORDER], fontsize=7.8)
    ax_diag.set_title("C. Diagnostic only: representation/value correlations ↑",
                      fontsize=10.5, pad=8)
    ax_diag.set_ylabel("fraction / correlation ↑", fontsize=9.5)
    ax_diag.set_ylim(0.0, 1.28)
    ax_diag.grid(axis="y", alpha=0.25, zorder=0)
    ax_diag.legend(fontsize=7.4, loc="upper left", frameon=True)

    # D: mean seconds per run, stacked by stage
    stages = [
        ("train_seconds", "#4C72B0", "train"),
        ("value_head_seconds", "#DD8452", "value head"),
        ("diagnostics_seconds", "#55A868", "diagnostics"),
        ("plan_seconds", "#8172B3", "planning"),
    ]
    bottom = np.zeros(len(CONFIG_ORDER))
    for key, color, label in stages:
        vals = np.array([
            float(np.mean([r[key] for r in sd._runs_for_config(res, cid)]))
            for cid in CONFIG_ORDER])
        ax_time.bar(xpos, vals, width=0.68, bottom=bottom, color=color,
                    alpha=0.85, edgecolor="#222222", linewidth=0.7,
                    label=label, zorder=2)
        bottom += vals
    totals = np.array([
        float(np.mean([r["total_seconds"]
                       for r in sd._runs_for_config(res, cid)]))
        for cid in CONFIG_ORDER])
    for i, cid in enumerate(CONFIG_ORDER):
        params = int(sd._runs_for_config(res, cid)[0]["param_count"])
        ax_time.text(xpos[i], totals[i] + 0.02 * totals.max(),
                     f"{totals[i]:.1f}s\n{params/1000:.0f}k params",
                     ha="center", va="bottom", fontsize=8)
    ax_time.set_xticks(xpos)
    ax_time.set_xticklabels([short[c] for c in CONFIG_ORDER], fontsize=7.8)
    ax_time.set_title("D. Mean wall time per run (seconds) and param count",
                      fontsize=10.5, pad=8)
    ax_time.set_ylabel("seconds per run (↔ reference)", fontsize=9.5)
    ax_time.grid(axis="y", alpha=0.25, zorder=0)
    ax_time.set_ylim(0, totals.max() * 1.30)
    ax_time.legend(fontsize=8, loc="upper left", frameon=True)
    ax_time.margins(x=0.10)

    fig.suptitle(
        "Stage 1 (seeds 136–138, residual only): 2×2 decoupling of data 4× "
        "and capacity ~2× (600 steps; value head hidden=64; 24×64 strict "
        "planning)",
        fontsize=12.0, y=0.975)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95), h_pad=2.8, w_pad=2.2)
    fig.subplots_adjust(bottom=0.10)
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
            json.dump(parity, f, indent=1)
        print(f"wrote {PARITY_JSON}")
        print("healthcheck parity:", json.dumps(parity))
    print(f"wrote {SUMMARY_CSV}")
    print(f"wrote {PER_SEED_CSV}")
    print(f"wrote {FIGURE}")
    print("decision:", json.dumps(res["decision"], indent=1))


if __name__ == "__main__":
    main()
