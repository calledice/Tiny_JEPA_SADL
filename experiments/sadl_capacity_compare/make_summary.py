"""Build summary CSVs and figure for the seeds 133-135 capacity comparison.

Reads the completed formal ``results.json``, validates its structural and
integrity invariants, and writes:
  * summary_table.csv      (4 configs, mean +/- sample std over seeds)
  * per_seed_metrics.csv   (12 runs, one row per seed x config)
  * capacity_planning_summary.png (2x2: planning primary + diagnostics +
    runtime; primary metric clearly marked, diagnostics marked diagnostic only)

Run (pure numpy + matplotlib):
    /c/ProgramData/miniforge3/python experiments/sadl_capacity_compare/make_summary.py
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

import sadl_capacity_compare as sc  # noqa: E402

RESULTS = os.path.join(HERE, "results.json")
SUMMARY_CSV = os.path.join(HERE, "summary_table.csv")
PER_SEED_CSV = os.path.join(HERE, "per_seed_metrics.csv")
FIGURE = os.path.join(HERE, "capacity_planning_summary.png")

CONFIG_ORDER = list(sc.CONFIG_ORDER)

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
    return sc._sha(path)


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
    if [int(s) for s in res.get("seeds", [])] != sc.SEEDS:
        errors.append("seeds mismatch")
    if list(res.get("config_results", {}).keys()) != CONFIG_ORDER:
        errors.append("config order mismatch")
    for cid in CONFIG_ORDER:
        runs = sc._runs_for_config(res, cid)
        if [int(r.get("seed", -1)) for r in runs] != sc.SEEDS:
            errors.append(f"{cid}: seed alignment mismatch")
        for run in runs:
            spec = sc.CONFIG_SPECS[cid]
            if int(run.get("param_count", -1)) != int(
                    sc.EXPECTED_PARAM_COUNTS[spec["capacity"]]):
                errors.append(f"{cid}: param_count mismatch")
            if int(run.get("train_episodes", -1)) != int(
                    spec["train_episodes"]):
                errors.append(f"{cid}: train_episodes mismatch")
            if not sc._all_metrics_finite(run.get("metrics", {})):
                errors.append(f"{cid}: non-finite metric")
    if res.get("protocol_sha256") != _sha(os.path.join(ROOT, sc.PROTOCOL_REL)):
        errors.append("protocol sha256 mismatch")
    if res.get("script_sha256") != _sha(
            os.path.join(EXAMPLES, "sadl_capacity_compare.py")):
        errors.append("script sha256 mismatch")
    if not sc._integrity_ok(res.get("integrity_before", {}) or {}):
        errors.append("integrity_before not ok")
    if not sc._integrity_ok(res.get("integrity_after", {}) or {}):
        errors.append("integrity_after not ok")
    dec = res.get("decision", {}) or {}
    if dec.get("complete") is not True:
        errors.append("decision not complete")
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
        spec = sc.CONFIG_SPECS[cid]
        cell = res["config_results"][cid]
        runs = sc._runs_for_config(res, cid)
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
        spec = sc.CONFIG_SPECS[cid]
        for run in sc._runs_for_config(res, cid):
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


def make_figure(res, out_path=FIGURE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xpos = [0.0, 1.0, 2.5, 3.5]
    colors = {
        "original_residual": "#4C72B0",
        "original_sadl_residual": "#DD8452",
        "expanded_residual": "#55A868",
        "expanded_sadl_residual": "#C44E52",
    }
    short = {
        "original_residual": "orig\nresidual",
        "original_sadl_residual": "orig\nsadl_res",
        "expanded_residual": "expanded\nresidual",
        "expanded_sadl_residual": "expanded\nsadl_res",
    }
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))
    ax_plan, ax_pred, ax_act, ax_time = axes.ravel()

    def _bars(ax, metric, title, ylabel, baseline=None, baseline_label=None):
        means, stds = [], []
        for i, cid in enumerate(CONFIG_ORDER):
            runs = sc._runs_for_config(res, cid)
            vals = np.asarray([r["metrics"][metric] for r in runs],
                              dtype=np.float64)
            m = float(vals.mean())
            s = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            means.append(m)
            stds.append(s)
            ax.bar(xpos[i], m, width=0.68, color=colors[cid], alpha=0.82,
                   edgecolor="#222222", linewidth=0.8, zorder=2,
                   label=short[cid].replace("\n", " "))
            jitter = rng.uniform(-0.09, 0.09, size=vals.size)
            ax.scatter(xpos[i] + jitter, vals, s=26, color="#111111",
                       zorder=4, alpha=0.9)
            ax.errorbar(xpos[i], m, yerr=s, fmt="none", ecolor="#222222",
                        elinewidth=1.2, capsize=4, zorder=3)
            ax.text(xpos[i], m + s + (0.03 * max(means) if max(means) else 0.03),
                    f"{m:.3f}", ha="center", va="bottom", fontsize=8.5)
        if baseline is not None:
            ax.axhline(baseline, color="#777777", linestyle="--", linewidth=1.2,
                       zorder=1)
            if baseline_label:
                ax.text(xpos[-1] + 0.42, baseline, baseline_label,
                        ha="right", va="bottom", fontsize=8, color="#555555")
        ax.set_xticks(xpos)
        ax.set_xticklabels([short[c] for c in CONFIG_ORDER], fontsize=8.5)
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.grid(axis="y", alpha=0.25, zorder=0)
        lo = min(0.0, min(m - s for m, s in zip(means, stds)))
        hi = max(m + s for m, s in zip(means, stds))
        span = max(hi - lo, 1e-6)
        ax.set_ylim(lo - 0.10 * span, hi + 0.23 * span)
        ax.margins(x=0.10)

    _bars(ax_plan, sc.METRIC_PLAN,
          "A. Primary: pellets/episode ↑ (mean ± sd, 3 seeds)",
          "latent_value_cem_pellets_per_episode ↑")
    dec = res["decision"]
    exp = dec["expansion_minus_original_pellets_by_arm"]
    sadl = dec["sadl_minus_residual_pellets_by_config"]
    ax_plan.text(
        0.5, -0.26,
        f"Primary Δ means: expansion−original = {exp['residual']:+.3f} "
        f"(residual), {exp['sadl_residual']:+.3f} (sadl_res) | "
        f"sadl_res−residual = {sadl['original']:+.3f} (orig), "
        f"{sadl['expanded']:+.3f} (expanded)",
        transform=ax_plan.transAxes, ha="center", va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F7F7F7",
                  edgecolor="#BBBBBB"))

    _bars(ax_pred, sc.METRIC_PRED,
          "B. Diagnostic only: pred_norm_mse ↓ (copy baseline = 1.0)",
          "pred_norm_mse ↓ (<1 beats copy)", baseline=1.0,
          baseline_label="copy baseline = 1.0")
    _bars(ax_act, "action_explained_latent_variance_fraction",
          "C. Diagnostic only: action-explained latent variance fraction ↑",
          "action_explained_latent_variance_fraction ↑")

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
            float(np.mean([r[key] for r in sc._runs_for_config(res, cid)]))
            for cid in CONFIG_ORDER])
        ax_time.bar(xpos, vals, width=0.68, bottom=bottom, color=color,
                    alpha=0.85, edgecolor="#222222", linewidth=0.7,
                    label=label, zorder=2)
        bottom += vals
    totals = np.array([
        float(np.mean([r["total_seconds"]
                       for r in sc._runs_for_config(res, cid)]))
        for cid in CONFIG_ORDER])
    for i, cid in enumerate(CONFIG_ORDER):
        params = int(sc._runs_for_config(res, cid)[0]["param_count"])
        ax_time.text(xpos[i], totals[i] + 0.02 * totals.max(),
                     f"{totals[i]:.1f}s\n{params/1000:.0f}k params",
                     ha="center", va="bottom", fontsize=8)
    ax_time.set_xticks(xpos)
    ax_time.set_xticklabels([short[c] for c in CONFIG_ORDER], fontsize=8.5)
    ax_time.set_title("D. Mean wall time per run (seconds) and param count",
                      fontsize=11, pad=8)
    ax_time.set_ylabel("seconds per run (↔ reference)", fontsize=9.5)
    ax_time.grid(axis="y", alpha=0.25, zorder=0)
    ax_time.set_ylim(0, totals.max() * 1.30)
    ax_time.legend(fontsize=8, loc="upper left", frameon=True)
    ax_time.margins(x=0.10)

    for ax in (ax_plan, ax_pred, ax_act):
        ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    fig.suptitle(
        "Seeds 133–135: data 64→256 episodes + capacity 219k→452k "
        "(600 steps; value head hidden=64; 24×64 strict planning)",
        fontsize=12.5, y=0.965)
    fig.tight_layout(rect=(0, 0.02, 1, 0.945), h_pad=2.6, w_pad=2.2)
    fig.subplots_adjust(bottom=0.14)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    with open(RESULTS, "r", encoding="utf-8") as f:
        res = json.load(f)
    validate_results(res)
    write_csvs(res)
    make_figure(res)
    print(f"wrote {SUMMARY_CSV}")
    print(f"wrote {PER_SEED_CSV}")
    print(f"wrote {FIGURE}")
    print("decision:", json.dumps(res["decision"], indent=1))


if __name__ == "__main__":
    main()
