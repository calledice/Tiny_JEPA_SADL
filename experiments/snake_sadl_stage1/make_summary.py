"""Recompute Snake Stage 1 contrasts with corrected treatment/reference order.

Post-registration analysis fix: the frozen ``examples/snake_sadl_compare.py``
``compute_contrasts`` called ``paired_gate(treatment, reference, ...)`` while
``paired_gate`` expects ``(reference, treatment, ...)``.  That inverted the
sign of ``mean_difference_improvement`` and the improved/worsened counts of
every contrast block in ``results.json``.  Raw per-run metrics, summaries and
the verdict (which only used ``pred_norm_mse.stable_improvement`` and stayed
positive improvements >= 8 requirement unsatisfied either way) are unchanged.

This script:
  * reads ``results.json`` (never retrains),
  * recomputes all contrasts with the correct argument order,
  * preserves the original block under ``contrasts_original_swapped_args``,
  * writes the corrected block back as ``results.json['contrasts']`` plus a
    ``post_registration_changes`` note, and checks the verdict is unchanged,
  * writes ``contrasts_corrected.json``, ``summary_table.csv`` and
    ``per_seed_metrics.csv``.

Run:
    python experiments/snake_sadl_stage1/make_summary.py
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

ARM_ORDER = ["baseline", "sigreg", "sigreg_sadl"]

CONTRAST_METRICS = {
    "pred_norm_mse": False,
    "pred_mse_1step": False,
    "copy_latent_mse_1step": False,
    "planning_apples_per_episode": True,
    "planning_success_rate": True,
    "planning_death_rate": False,
    "h_effective_rank": True,
    "z_effective_rank": True,
    "z_centered_energy_fraction": True,
    "q": True,
    "k_exc": True,
    "k_tr": True,
}

SUMMARY_METRICS = [
    "pred_norm_mse", "pred_mse_1step", "copy_latent_mse_1step",
    "pellet_err_px", "agent_err_px", "reward_mse", "reward_corr",
    "h_effective_rank", "z_effective_rank",
    "h_top_eigen_share", "z_top_eigen_share",
    "h_centered_energy_fraction", "z_centered_energy_fraction",
    "q_reg", "q_exc", "q", "k_exc", "k_tr", "k",
    "bridge_active", "sadl_gap", "sadl_loss",
    "train_bridge_active_fraction", "train_sadl_gap_max",
    "train_q_final", "train_k_final",
    "action_explained_latent_variance_fraction",
    "predictor_action_to_state_variance_ratio",
    "value_real_corr", "value_imag1_corr", "value_final_mse",
    "planning_apples_per_episode", "planning_success_rate",
    "planning_death_rate", "planning_mean_steps",
    "random_apples_per_episode", "random_success_rate",
    "random_death_rate", "greedy_apples_per_episode",
    "greedy_success_rate",
]

PER_SEED_METRICS = [
    "pred_norm_mse", "pred_mse_1step", "copy_latent_mse_1step",
    "h_effective_rank", "z_effective_rank", "q", "k_exc", "k_tr", "k",
    "bridge_active", "sadl_gap",
    "train_bridge_active_fraction", "train_sadl_gap_max",
    "planning_apples_per_episode", "planning_success_rate",
    "planning_death_rate",
]


def exact_sign_flip_pvalue(diffs):
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    if n == 0:
        return 1.0
    obs = math.fsum(d.tolist()) / n
    count = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        flipped_mean = math.fsum(
            s * x for s, x in zip(signs, d.tolist())) / n
        if flipped_mean >= obs - 1e-12:
            count += 1
        total += 1
    return float(count / total)


def paired_gate(ref_vals, treat_vals, higher_is_better, min_improved=8):
    """Positive difference always means ``treat`` improves over ``ref``."""
    r = np.asarray(ref_vals, dtype=np.float64)
    t = np.asarray(treat_vals, dtype=np.float64)
    if r.shape != t.shape:
        raise ValueError("paired arrays must have the same shape")
    diffs = (t - r) if higher_is_better else (r - t)
    improved = int(np.sum(diffs > 1e-12))
    worsened = int(np.sum(diffs < -1e-12))
    tied = int(len(diffs) - improved - worsened)
    mean_diff = float(np.mean(diffs)) if len(diffs) else float("nan")
    std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    pvalue = exact_sign_flip_pvalue(diffs)
    return {
        "higher_is_better": bool(higher_is_better),
        "per_seed_diffs_positive_is_improvement": diffs.tolist(),
        "improved_seeds": improved,
        "worsened_seeds": worsened,
        "tied_seeds": tied,
        "mean_difference_improvement": mean_diff,
        "std_difference": std_diff,
        "exact_one_sided_sign_flip_p": pvalue,
        "criterion": {
            "min_strictly_improved_seeds": int(min_improved),
            "require_positive_mean_difference": True,
            "require_p_below": 0.05,
        },
        "stable_improvement": bool(
            improved >= int(min_improved) and mean_diff > 0.0
            and pvalue < 0.05),
    }


def compute_contrasts(seeds, arms_runs):
    out = {}
    for treat, ref in (("sigreg_sadl", "sigreg"),
                       ("sigreg_sadl", "baseline"),
                       ("sigreg", "baseline")):
        rt = {int(r["seed"]): r for r in arms_runs[treat]}
        rr = {int(r["seed"]): r for r in arms_runs[ref]}
        if any(s not in rt or s not in rr for s in seeds):
            out[f"{treat}_vs_{ref}"] = {"compared": False}
            continue
        entry = {"compared": True, "treatment": treat, "reference": ref}
        for key, higher in CONTRAST_METRICS.items():
            vt = [rt[s]["metrics"][key] for s in seeds]
            vr = [rr[s]["metrics"][key] for s in seeds]
            gate = paired_gate(vr, vt, higher_is_better=higher)
            gate["reference_mean"] = float(np.mean(vr))
            gate["treatment_mean"] = float(np.mean(vt))
            entry[key] = gate
        out[f"{treat}_vs_{ref}"] = entry
    return out


def decide_verdict(result, contrasts):
    seeds = result["seeds"]
    runs = {a: result["arms"][a]["runs"] for a in ARM_ORDER}
    if len(seeds) != 10 or any(
            [int(r["seed"]) for r in runs[a]] != seeds for a in ARM_ORDER):
        return "INCOMPLETE"
    gate = contrasts.get("sigreg_sadl_vs_sigreg", {})
    if not gate.get("compared"):
        return "INCOMPLETE"
    sadl_runs = runs["sigreg_sadl"]
    bridge_train = float(np.mean([
        r["metrics"]["train_bridge_active_fraction"] for r in sadl_runs]))
    bridge_eval = int(sum(
        r["metrics"]["bridge_active"] > 0.5 for r in sadl_runs))
    if not (bridge_train > 0.0 or bridge_eval > 0):
        return "SNAKE_SADL_BRIDGE_INACTIVE"
    if gate["pred_norm_mse"]["stable_improvement"]:
        return "SNAKE_SADL_PRED_NORM_IMPROVES"
    return "SNAKE_SADL_NO_STABLE_PRED_NORM_IMPROVEMENT"


def main():
    results_path = os.path.join(HERE, "results.json")
    with open(results_path, "r", encoding="utf-8") as f:
        result = json.load(f)
    seeds = [int(s) for s in result["seeds"]]
    runs = {a: result["arms"][a]["runs"] for a in ARM_ORDER}
    corrected = compute_contrasts(seeds, runs)
    verdict_corrected = decide_verdict(result, corrected)
    assert verdict_corrected == result["verdict"], (
        verdict_corrected, result["verdict"])

    if "contrasts_original_swapped_args" not in result:
        result["contrasts_original_swapped_args"] = result["contrasts"]
    result["contrasts"] = corrected
    notes = result.setdefault("post_registration_changes", [])
    note = {
        "change": "contrasts recomputed with corrected "
                  "paired_gate(reference, treatment) argument order",
        "script": "experiments/snake_sadl_stage1/make_summary.py",
        "raw_runs_modified": False,
        "verdict_before": result["verdict"],
        "verdict_after": verdict_corrected,
        "reason": "original compute_contrasts swapped treatment/reference, "
                  "inverting improvement signs and improved/worsened counts; "
                  "verdict uses stable_improvement on pred_norm_mse "
                  "(min 8 improved seeds) and is unchanged",
    }
    if note not in notes:
        notes.append(note)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)

    with open(os.path.join(HERE, "contrasts_corrected.json"), "w",
              encoding="utf-8") as f:
        json.dump({
            "seeds": seeds,
            "contrasts": corrected,
            "verdict": verdict_corrected,
            "post_registration_changes": notes,
            "original_swapped_args": result["contrasts_original_swapped_args"],
        }, f, indent=1)

    with open(os.path.join(HERE, "summary_table.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric"] + [
            f"{a}_mean" for a in ARM_ORDER] + [
            f"{a}_std" for a in ARM_ORDER])
        for key in SUMMARY_METRICS:
            row = [key]
            for a in ARM_ORDER:
                row.append(result["summary"][a].get(key, {}).get("mean", ""))
            for a in ARM_ORDER:
                row.append(result["summary"][a].get(key, {}).get("std", ""))
            w.writerow(row)

    with open(os.path.join(HERE, "per_seed_metrics.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "arm"] + PER_SEED_METRICS)
        for seed in seeds:
            for arm in ARM_ORDER:
                run = [r for r in runs[arm] if int(r["seed"]) == seed][0]
                w.writerow([seed, arm] + [
                    run["metrics"][k] for k in PER_SEED_METRICS])

    for pair, c in corrected.items():
        if not c.get("compared"):
            print(pair, "NOT COMPARED")
            continue
        g = c["pred_norm_mse"]
        h = c["planning_apples_per_episode"]
        print(f"{pair}: pred_norm_mse improved={g['improved_seeds']}/"
              f"{g['worsened_seeds']}/{g['tied_seeds']} "
              f"mean_diff={g['mean_difference_improvement']:+.5f} "
              f"p={g['exact_one_sided_sign_flip_p']:.4f} "
              f"stable={g['stable_improvement']} | "
              f"planning_apples improved={h['improved_seeds']}/"
              f"{h['worsened_seeds']}/{h['tied_seeds']} "
              f"mean_diff={h['mean_difference_improvement']:+.4f} "
              f"p={h['exact_one_sided_sign_flip_p']:.4f} "
              f"stable={h['stable_improvement']}")
    print("verdict:", verdict_corrected)


if __name__ == "__main__":
    main()
