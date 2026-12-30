"""Build Stage 2 tables from results.json and verify the stored verdict.

Reads ``experiments/snake_sadl_stage2/results.json``, recomputes contrasts
and verdict with the frozen script, asserts they match, and writes
``summary_table.csv``, ``per_seed_metrics.csv``, ``bridge_dose_table.csv``
and ``contrasts.csv``.  Prints a console summary (tee to make_summary.log).
"""

from __future__ import annotations

import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import snake_sadl_compare as s1  # noqa: E402
import snake_sadl_stage2 as s2  # noqa: E402

HERE = os.path.join(ROOT, "experiments", "snake_sadl_stage2")

DIRECTIONS = {
    "pred_norm_mse": "↓", "pred_mse_1step": "↓",
    "copy_latent_mse_1step": "↓", "pellet_err_px": "↓",
    "agent_err_px": "↓", "reward_mse": "↓",
    "h_effective_rank": "↑", "z_effective_rank": "↑",
    "h_top_eigen_share": "↓", "z_top_eigen_share": "↓",
    "h_centered_energy_fraction": "↑",
    "z_centered_energy_fraction": "↑",
    "q_reg": "↑", "q_exc": "↑", "q": "↑", "k_exc": "↑", "k_tr": "↑",
    "k": "↑", "reward_corr": "↑",
    "action_explained_latent_variance_fraction": "↑",
    "predictor_action_to_state_variance_ratio": "↑",
    "value_real_corr": "↑", "value_imag1_corr": "↑",
    "planning_apples_per_episode": "↑", "planning_success_rate": "↑",
    "planning_death_rate": "↓",
    "bridge_active": "中性", "sadl_gap": "中性", "sadl_loss": "中性",
    "train_bridge_active_fraction": "中性", "train_sadl_gap_max": "中性",
    "train_q_final": "中性", "train_k_final": "中性",
}
for _t in s1.PROBE_TARGETS:
    DIRECTIONS[f"probe_h_{_t}_r2"] = "↑"
    DIRECTIONS[f"probe_z_{_t}_r2"] = "↑"


def main():
    path = os.path.join(HERE, "results.json")
    with open(path, "r", encoding="utf-8") as f:
        r = json.load(f)
    arms = list(r["arms"].keys())
    seeds = r["seeds"]

    # Recompute contrasts/verdict with the frozen script and assert identity
    # (guards against the Stage 1 argument-order bug).
    rec_contrasts = s2.compute_contrasts(r)
    diff, where = s1._max_abs_diff(rec_contrasts, r["contrasts"], "contrasts")
    assert diff == 0.0, f"recomputed contrasts differ: {where} ({diff})"
    rec_verdict = s2.decide_verdict(r, rec_contrasts)
    assert rec_verdict == r["verdict"], (rec_verdict, r["verdict"])
    print(f"verdict verified: {r['verdict']}")
    print(f"healthcheck parity exact: "
          f"{r['healthcheck_parity']['exact_match']} "
          f"(max_abs_diff={r['healthcheck_parity']['max_abs_diff']})")

    # 1) summary_table.csv
    metrics = [k for k in sorted(r["summary"][arms[0]])
               if k in r["summary"][arms[0]]]
    with open(os.path.join(HERE, "summary_table.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["metric", "direction"]
        for a in arms:
            header += [f"{a}_mean", f"{a}_std"]
        w.writerow(header)
        for k in metrics:
            row = [k, DIRECTIONS.get(k, "")]
            for a in arms:
                s = r["summary"][a].get(k)
                row += [f"{s['mean']:.6f}", f"{s['std']:.6f}"] if s \
                    else ["", ""]
            w.writerow(row)

    # 2) per_seed_metrics.csv
    per_keys = [
        "pred_norm_mse", "pred_mse_1step", "copy_latent_mse_1step",
        "h_effective_rank", "z_effective_rank", "k_exc", "q", "k_tr",
        "sadl_gap", "bridge_active", "train_bridge_active_fraction",
        "train_sadl_gap_max", "probe_h_head_row_r2",
        "probe_h_direction_r2", "probe_h_nearest_apple_row_r2",
        "value_real_corr", "planning_apples_per_episode",
        "planning_success_rate",
    ]
    with open(os.path.join(HERE, "per_seed_metrics.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "arm"] + per_keys)
        for seed in seeds:
            for a in arms:
                run = [x for x in r["arms"][a]["runs"]
                       if int(x["seed"]) == seed][0]
                w.writerow([seed, a] + [
                    f"{run['metrics'][k]:.6f}" for k in per_keys])

    # 3) bridge_dose_table.csv
    dose_keys = [
        "n_seeds", "n_seeds_train_bridge_active",
        "mean_train_bridge_active_fraction",
        "std_train_bridge_active_fraction",
        "n_seeds_eval_bridge_active", "mean_eval_bridge_active",
        "mean_train_sadl_gap_max", "mean_eval_q", "mean_eval_k_exc",
        "mean_eval_q_minus_k", "n_seeds_eval_q_gt_k",
    ]
    with open(os.path.join(HERE, "bridge_dose_table.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm"] + dose_keys)
        for a in arms:
            b = r["bridge_summary"][a]
            w.writerow([a] + [f"{b[k]:.6f}" if isinstance(b[k], float)
                              else b[k] for k in dose_keys])

    # 4) contrasts.csv (all pairs × metrics)
    with open(os.path.join(HERE, "contrasts.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["treatment", "reference", "metric", "higher_is_better",
                    "reference_mean", "treatment_mean", "improved_seeds",
                    "worsened_seeds", "tied_seeds",
                    "mean_difference_improvement", "p_one_sided",
                    "stable_improvement"])
        for pair_key, block in r["contrasts"].items():
            if not block.get("compared"):
                continue
            treat, ref = block["treatment"], block["reference"]
            for k in s2.CONTRAST_METRICS:
                g = block.get(k)
                if not g:
                    continue
                # means from stored runs for exactness
                rt = [x["metrics"][k] for x in r["arms"][treat]["runs"]]
                rr = [x["metrics"][k] for x in r["arms"][ref]["runs"]]
                w.writerow([
                    treat, ref, k, g["higher_is_better"],
                    f"{sum(rr)/len(rr):.6f}", f"{sum(rt)/len(rt):.6f}",
                    g["improved_seeds"], g["worsened_seeds"],
                    g["tied_seeds"],
                    f"{g['mean_difference_improvement']:.6f}",
                    f"{g['exact_one_sided_sign_flip_p']:.6f}",
                    g["stable_improvement"]])

    # ---- console summary ----
    def line(label, key):
        parts = []
        for a in arms:
            s = r["summary"][a].get(key)
            if s:
                parts.append(f"{a}={s['mean']:.4f}±{s['std']:.4f}")
        print(f"{label:42s} {DIRECTIONS.get(key, ''):2s} " + " | ".join(parts))

    print("\n== arm means (mean±std over 10 seeds) ==")
    for key in [
        "pred_norm_mse", "pred_mse_1step", "copy_latent_mse_1step",
        "h_effective_rank", "z_effective_rank", "h_top_eigen_share",
        "z_top_eigen_share", "h_centered_energy_fraction",
        "z_centered_energy_fraction", "q", "q_reg", "q_exc", "k_exc",
        "k_tr", "k", "bridge_active", "train_bridge_active_fraction",
        "train_sadl_gap_max", "action_explained_latent_variance_fraction",
        "predictor_action_to_state_variance_ratio", "probe_h_head_row_r2",
        "probe_z_head_row_r2", "probe_h_direction_r2",
        "probe_z_direction_r2", "probe_h_nearest_apple_row_r2",
        "probe_z_nearest_apple_row_r2", "value_real_corr",
        "value_imag1_corr", "planning_apples_per_episode",
        "planning_success_rate", "planning_death_rate",
    ]:
        line(key, key)

    print("\n== bridge dose summary ==")
    for a in arms:
        b = r["bridge_summary"][a]
        print(f"{a:24s} train_active_seeds={b['n_seeds_train_bridge_active']}/10 "
              f"train_frac={b['mean_train_bridge_active_fraction']:.4f}"
              f"±{b['std_train_bridge_active_fraction']:.4f} "
              f"gap_max={b['mean_train_sadl_gap_max']:.4f} "
              f"eval_active={b['n_seeds_eval_bridge_active']}/10 "
              f"eval_q={b['mean_eval_q']:.4f} eval_k={b['mean_eval_k_exc']:.4f} "
              f"q-k={b['mean_eval_q_minus_k']:+.4f}")

    print("\n== paired contrasts (improvement direction per metric) ==")
    show = ["pred_norm_mse", "pred_mse_1step", "copy_latent_mse_1step",
            "h_effective_rank", "z_effective_rank", "k_exc", "q",
            "sadl_gap", "action_explained_latent_variance_fraction",
            "probe_h_head_row_r2", "probe_h_direction_r2",
            "probe_h_nearest_apple_row_r2", "value_real_corr",
            "planning_apples_per_episode"]
    for pair_key, block in r["contrasts"].items():
        if not block.get("compared"):
            continue
        print(f"\n-- {pair_key} (treatment={block['treatment']} vs "
              f"reference={block['reference']}) --")
        for k in show:
            g = block.get(k)
            if not g:
                continue
            print(f"  {k:44s} {DIRECTIONS.get(k, ''):2s} "
                  f"improved={g['improved_seeds']:2d} "
                  f"worsened={g['worsened_seeds']:2d} "
                  f"tied={g['tied_seeds']:2d} "
                  f"mean_diff={g['mean_difference_improvement']:+.6f} "
                  f"p={g['exact_one_sided_sign_flip_p']:.4f} "
                  f"stable={g['stable_improvement']}")

    print("\nwrote summary_table.csv, per_seed_metrics.csv, "
          "bridge_dose_table.csv, contrasts.csv")


if __name__ == "__main__":
    main()
