#!/usr/bin/env python3
"""Build summary tables and the budget comparison figure (read-only on JSON).

Reads experiments/sadl_budget_compare/results.json (complete 18-run formal
batch only) and writes into this directory (or --out-dir):

  * summary_table.csv -- per training-budget x arm means/std with ↑/↓ labels
  * per_seed_metrics.csv -- per-seed raw values
  * budget_planning_summary.png -- two-panel figure:
      (A) primary: pellets/episode ↑ vs training steps (mean +/- std, seeds)
      (B) diagnostic only: pred_norm_mse ↓ vs training steps with the
          copy baseline = 1.0 reference line

Run:
  /c/ProgramData/miniforge3/python \
      experiments/sadl_budget_compare/make_summary.py
"""

from __future__ import annotations

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

ARM_STYLE = {
    "residual": {"color": "#E69F00", "marker": "o",
                 "label": "residual"},
    "sadl_residual": {"color": "#009E73", "marker": "s",
                      "label": "sadl_residual"},
}
ARM_OFFSET = {"residual": -0.06, "sadl_residual": 0.06}
SEED_JITTER = [-0.035, 0.0, 0.035]
METRIC_PLAN = "latent_value_cem_pellets_per_episode"
METRIC_PRED = "pred_norm_mse"


def _load_complete_results(path):
    import json

    with open(path, "r", encoding="utf-8") as f:
        result = json.load(f)
    status = result.get("run_status", {}) or {}
    if result.get("mode") != "formal":
        raise SystemExit("results file is not a formal run")
    if not (status.get("complete")
            and status.get("completed_runs") == 18
            and status.get("planned_runs") == 18
            and status.get("aborted_reason") is None
            and status.get("exceeded") is False):
        raise SystemExit(
            "refusing to summarize an incomplete/aborted formal run: "
            f"run_status={status}")
    before = result.get("integrity_before", {}) or {}
    after = result.get("integrity_after", {}) or {}
    for label, snap in (("before", before), ("after", after)):
        prior = snap.get("prior_screening_historical_hashes") or {}
        if not (snap.get("frozen_key_files_all_unchanged")
                and prior.get("all_unchanged")):
            raise SystemExit(
                f"frozen-file integrity check failed ({label}); refusing")
    if (result.get("training_budget_analysis") or {}).get(
            "all_budgets_complete") is not True:
        raise SystemExit("analysis incomplete; refusing to summarize")
    return result


def _analysis_stats(result, steps, arm):
    entry = result["training_budget_analysis"]["by_budget"][str(steps)]
    return entry["arm_means"][arm]


def _copy_diag(result, steps, arm):
    entry = result["training_budget_analysis"]["by_budget"][str(steps)]
    return entry["copy_baseline_diagnostics"][arm]


def write_csvs(result, out_dir):
    budgets = result["training_budgets_steps"]
    arms = list(ARM_STYLE)
    seeds = result["seeds"]
    summary_rows = []
    per_seed_rows = []
    metric_cols = [
        (METRIC_PLAN, "pellets_per_episode", "up"),
        ("latent_value_cem_mean_distance_px", "mean_distance_px", "down"),
        (METRIC_PRED, "pred_norm_mse", "down"),
        ("pred_mse_1step", "pred_mse_1step", "down"),
        ("copy_latent_mse_1step", "copy_latent_mse_1step", "down"),
        ("action_explained_latent_variance_fraction", "action_explained_"
         "latent_variance_fraction", "up"),
        ("predictor_action_to_state_variance_ratio", "predictor_action_to_"
         "state_variance_ratio", "up"),
        ("value_real_corr", "value_real_corr", "up"),
        ("value_imag1_corr", "value_imag1_corr", "up"),
    ]
    for steps in budgets:
        for arm in arms:
            cell = result["budget_results"][str(steps)]["arms"][arm]
            summary = cell["summary"]
            runs = cell["runs"]
            diag = _copy_diag(result, steps, arm)
            row = {
                "training_steps": steps,
                "arm": arm,
                "n_seeds": len(runs),
            }
            for key, short, direction in metric_cols:
                row[f"{short}_mean_{direction}"] = (
                    f"{summary[key]['mean']:.6f}")
                row[f"{short}_std_{direction}"] = (
                    f"{summary[key]['std']:.6f}")
            row["n_runs_pred_norm_mse_lt_1"] = (
                diag["n_runs_pred_norm_mse_lt_1"])
            row["pellets_per_episode_seeds_up"] = "|".join(
                f"{r['metrics'][METRIC_PLAN]:.6f}"
                for r in sorted(runs, key=lambda r: int(r["seed"])))
            summary_rows.append(row)

            for seed in seeds:
                run = next(r for r in runs if int(r["seed"]) == int(seed))
                m = run["metrics"]
                per_seed_rows.append({
                    "training_steps": steps,
                    "arm": arm,
                    "seed": seed,
                    "pellets_per_episode_up": f"{m[METRIC_PLAN]:.6f}",
                    "mean_distance_px_down": (
                        f"{m['latent_value_cem_mean_distance_px']:.6f}"),
                    "pred_norm_mse_down": f"{m[METRIC_PRED]:.6f}",
                    "pred_mse_1step_down": (
                        f"{m['pred_mse_1step']:.6f}"),
                    "copy_latent_mse_1step_down": (
                        f"{m['copy_latent_mse_1step']:.6f}"),
                    "pred_norm_lt_1": int(
                        m[METRIC_PRED] < 1.0 - 1e-12),
                    "action_explained_latent_variance_fraction_up": (
                        f"{m['action_explained_latent_variance_fraction']:.6f}"),
                    "predictor_action_to_state_variance_ratio_up": (
                        f"{m['predictor_action_to_state_variance_ratio']:.6f}"),
                    "value_real_corr_up": f"{m['value_real_corr']:.6f}",
                    "value_imag1_corr_up": f"{m['value_imag1_corr']:.6f}",
                    "train_seconds_ref": f"{run['train_seconds']:.3f}",
                    "total_seconds_ref": f"{run['total_seconds']:.3f}",
                })

    summary_path = os.path.join(out_dir, "summary_table.csv")
    with open(summary_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    per_seed_path = os.path.join(out_dir, "per_seed_metrics.csv")
    with open(per_seed_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_seed_rows[0]))
        writer.writeheader()
        writer.writerows(per_seed_rows)
    return summary_path, per_seed_path


def _plot_metric_panel(ax, result, metric, ylabel, title, higher_is_better,
                       reference_line=None, annotate_means=True):
    budgets = result["training_budgets_steps"]
    xs = np.arange(len(budgets), dtype=float)
    for arm in ARM_STYLE:
        style = ARM_STYLE[arm]
        means, stds, all_vals = [], [], []
        for steps in budgets:
            stats = _analysis_stats(result, steps, arm)[metric]
            means.append(stats["mean"])
            stds.append(stats["std"])
            all_vals.append(stats["values"])
        means = np.asarray(means, dtype=float)
        stds = np.asarray(stds, dtype=float)
        x = xs + ARM_OFFSET[arm]
        ax.errorbar(
            x, means, yerr=stds, color=style["color"],
            marker=style["marker"], markersize=8, linewidth=2.0,
            capsize=4, elinewidth=1.4, label=style["label"], zorder=3)
        for j in range(len(xs)):
            vals = np.asarray(all_vals[j], dtype=float)
            jit = np.asarray(SEED_JITTER[:len(vals)])
            ax.scatter(
                x[j] + jit, vals, s=22, color=style["color"],
                alpha=0.45, edgecolors="none", zorder=2)
        if annotate_means:
            is_sadl = arm == "sadl_residual"
            for j in range(len(xs)):
                ax.annotate(
                    f"{means[j]:.3f}",
                    (x[j], means[j]),
                    textcoords="offset points",
                    xytext=(8 if is_sadl else -8, 10 if is_sadl else -10),
                    ha="left" if is_sadl else "right",
                    va="bottom" if is_sadl else "top",
                    fontsize=8.4, color=style["color"],
                    bbox={"boxstyle": "round,pad=0.15",
                          "facecolor": "white", "edgecolor": "none",
                          "alpha": 0.8})
    if reference_line is not None:
        ax.axhline(
            reference_line["y"], color=reference_line["color"],
            linestyle="--", linewidth=1.3, zorder=1,
            label=reference_line["label"])
    ax.set_xticks(xs)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_xlim(-0.45, 2.55)
    ax.set_xlabel("training steps (planning episodes stay 64 steps)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="best", frameon=True)


def make_figure(result, out_path):
    budgets = result["training_budgets_steps"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4))
    ax_a, ax_b = axes

    _plot_metric_panel(
        ax_a, result, METRIC_PLAN,
        ylabel="pellets / episode ↑ (higher is better)",
        title="(A) Primary metric: latent_value_cem_pellets_per_episode ↑\n"
              "mean ± std over seeds 130–132; dots = individual seeds",
        higher_is_better=True)
    ymax = max(0.5, max(
        _analysis_stats(result, steps, arm)[METRIC_PLAN]["mean"]
        + _analysis_stats(result, steps, arm)[METRIC_PLAN]["std"]
        for steps in budgets for arm in ARM_STYLE) * 1.45)
    ax_a.set_ylim(bottom=0.0, top=ymax)
    diffs = []
    for steps in budgets:
        comp = result["training_budget_analysis"]["by_budget"][str(steps)][
            "primary_planning_comparison"]
        diffs.append(comp["second_minus_first_mean"])
    diff_text = (
        "mean Δ pellets/episode ↑ (sadl_residual − residual)\n"
        + "  |  ".join(f"{steps} steps: {d:+.3f}"
                       for steps, d in zip(budgets, diffs)))
    ax_a.text(
        0.5, -0.25, diff_text, transform=ax_a.transAxes, ha="center",
        va="top", fontsize=8.4,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white",
              "edgecolor": "#BBBBBB", "alpha": 0.9})

    _plot_metric_panel(
        ax_b, result, METRIC_PRED,
        ylabel="pred_norm_mse ↓ (lower is better; diagnostic only)",
        title="(B) Diagnostic only (not a gate): pred_norm_mse ↓\n"
              "pred_mse_1step / copy_latent_mse_1step",
        higher_is_better=False,
        reference_line={
            "y": 1.0, "color": "#666666",
            "label": "copy baseline = 1.0 (below: predictor beats copy)"})
    vals_lo = []
    vals_hi = []
    for steps in budgets:
        for arm in ARM_STYLE:
            stats = _analysis_stats(result, steps, arm)[METRIC_PRED]
            vals_lo.append(stats["mean"] - stats["std"])
            vals_hi.append(stats["mean"] + stats["std"])
    lo = min(min(vals_lo), 1.0)
    hi = max(max(vals_hi), 1.0)
    pad = max(0.02, (hi - lo) * 0.18)
    ax_b.set_ylim(lo - pad, hi + pad)

    fig.suptitle(
        "Training-budget comparison · fresh seeds 130–132 · arms residual vs "
        "sadl_residual · fixed v2 config\n"
        "strict latent-value CEM planning: 24 episodes × 64 steps, "
        "plan_seed=9000 · 2 arms × 3 seeds × 3 budgets = 18 runs",
        fontsize=11.2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default=os.path.join(
        HERE, "results.json"))
    parser.add_argument("--out-dir", default=HERE)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    out_paths = [
        os.path.join(args.out_dir, "summary_table.csv"),
        os.path.join(args.out_dir, "per_seed_metrics.csv"),
        os.path.join(args.out_dir, "budget_planning_summary.png"),
    ]
    existing = [p for p in out_paths if os.path.exists(p)]
    if existing and not args.overwrite:
        raise SystemExit(
            "refusing to overwrite existing outputs without --overwrite: "
            + ", ".join(existing))

    result = _load_complete_results(args.results)
    os.makedirs(args.out_dir, exist_ok=True)
    summary_path, per_seed_path = write_csvs(result, args.out_dir)
    figure_path = os.path.join(
        args.out_dir, "budget_planning_summary.png")
    make_figure(result, figure_path)
    # The results JSON remains untouched by construction.
    print(f"wrote {summary_path}")
    print(f"wrote {per_seed_path}")
    print(f"wrote {figure_path}")
    print("decision:", result["decision"]["verdict"])
    for steps in result["training_budgets_steps"]:
        comp = result["training_budget_analysis"]["by_budget"][str(steps)][
            "primary_planning_comparison"]
        print(
            f"steps={steps}: residual={comp['first_arm_mean']:.4f} "
            f"sadl_residual={comp['second_arm_mean']:.4f} "
            f"delta={comp['second_minus_first_mean']:+.6f}")


if __name__ == "__main__":
    main()
