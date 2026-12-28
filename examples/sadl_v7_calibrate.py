"""Calibrate the v7 G_swap absolute threshold on v6 held-out data only.

This script never touches v7 seeds (115-117).  It deterministically retrains
the three v6 screening arms on the v6 seeds (112-114) with the exact v6
training data/settings, checks that each training loss reproduces the v6
``screening.json`` value (so the retrained models are the v6 models), and
then measures the action-swap counterfactual MSE gap on the v6 held-out
episodes with the pre-declared fixed transition draw (1024 samples, seed 777).

The absolute threshold is computed by the pre-declared rule:

    GAP_ABS = ceil(max(0.02, mean_B + 3 * sample_std_B) * 100) / 100

where B is the v6 action-conditioned arm
(``rollout_action_aux_encoder_transition_stop_gt_z_t``), ``sample_std_B`` is
the ddof=1 standard deviation over seeds 112-114, and 0.02 is a fixed
absolute effect-size floor in MSE-per-latent-element units.  The v6 A/C gaps
are recorded for transparency only and do not enter the rule.

Run:
    python examples/sadl_v7_calibrate.py
Output:
    experiments/sadl_trial_v7/gap_calibration_v6.json
"""
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sadl_v2_compare as v2  # noqa: E402
import sadl_v6_screen as v6  # noqa: E402
import sadl_v7_screen as v7  # noqa: E402
from tiny_jepa._orby import collect_episodes  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

OUT_REL = "experiments/sadl_trial_v7/gap_calibration_v6.json"
V6_SCREENING_REL = "experiments/sadl_trial_v6/screening.json"
FLOOR = 0.02
K_SD = 3.0

ARM_LABELS = {
    "A_v6_rollout": "rollout",
    "B_v6_action_aux_encoder_transition_stop_gt_z_t":
        "rollout_action_aux_encoder_transition_stop_gt_z_t",
    "C_v6_action_aux_encoder_transition_stop_gt_z_t_sadl_residual":
        "rollout_action_aux_encoder_transition_stop_gt_z_t_sadl_residual",
}


def main():
    out_path = os.path.join(ROOT, OUT_REL)
    if os.path.exists(out_path):
        raise SystemExit(f"refusing to overwrite existing {OUT_REL}")
    with open(os.path.join(ROOT, V6_SCREENING_REL), encoding="utf-8") as f:
        v6_result = json.load(f)

    train_data = collect_episodes(64, 32, seed=12345)
    heldout = collect_episodes(16, 32, seed=54321)

    result = {
        "experiment": "v7 G_swap absolute threshold calibration on v6 held-out "
                      "data only (v6 seeds 112-114; v7 seeds 115-117 never "
                      "touched)",
        "generated_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "script": "examples/sadl_v7_calibrate.py",
        "script_sha256": v2._sha256(os.path.abspath(__file__)),
        "v6_screening_file": V6_SCREENING_REL,
        "v6_screening_sha256": v2._sha256(
            os.path.join(ROOT, V6_SCREENING_REL)),
        "metric_definition": {
            "name": "predictor_action_swap_mse_gap",
            "data": "v6 held-out collect_episodes(16, 32, seed=54321)",
            "transition_draw": "numpy default_rng(777): 1024 episode/step "
                               "indices; frames[:, t+1] is the next frame",
            "encoder": "online encoder for z_t and z_next",
            "predictor": "residual predictor forward(z_t, one_hot(a)) for "
                         "all 5 candidate actions",
            "per_sample_error": "err[b, a] = mean_d (pred(z_t[b], a)_d - "
                                "z_next[b]_d)^2",
            "gap": "mean_b [ mean_{a' != a_true} err[b, a'] - "
                   "err[b, a_true] ]",
            "units": "MSE per latent element, same as pred_mse_1step",
            "normalized_gap": "gap / copy_latent_mse_1step",
            "pred_samples": 1024,
            "pred_seed": 777,
        },
        "threshold_rule": {
            "formula": "GAP_ABS = ceil(max(0.02, mean_B + 3 * sample_std_B) "
                       "* 100) / 100",
            "floor": FLOOR,
            "k_sd": K_SD,
            "sd": "sample standard deviation (ddof=1) across seeds 112-114",
            "B_arm": ARM_LABELS["B_v6_action_aux_encoder_transition_stop_gt_z_t"],
            "note": "A and C gaps are recorded for transparency only; the "
                    "rule uses B only",
        },
        "config": {
            "arms": {k: v6.SCREEN_ARMS[v] for k, v in ARM_LABELS.items()},
            "seeds": list(v6.SEEDS),
            "steps": 600,
            "batch": 128,
            "sigreg_m": 128,
            "train_data": {"episodes": 64, "ep_len": 32, "seed": 12345},
            "heldout_data": {"episodes": 16, "ep_len": 32, "seed": 54321},
        },
        "arms": {},
    }

    t_start = time.time()
    for label, v6_arm in ARM_LABELS.items():
        kwargs = v6.SCREEN_ARMS[v6_arm]
        runs = []
        for seed in v6.SEEDS:
            t0 = time.time()
            hist = []
            model = train_on_data(
                train_data["frames"], train_data["actions"],
                train_data["shaped"],
                pellet_xy=train_data["pellet"],
                agent_xy=train_data["agentxy"],
                steps=600, batch=128, seed=seed,
                log_every=0, sigreg_m=128, history=hist, **kwargs)
            t_train = time.time() - t0
            train_loss_last = float(hist[-1]["loss"])
            v6_runs = v6_result["arms"][v6_arm]["runs"]
            v6_loss_last = float([
                r for r in v6_runs if int(r["seed"]) == seed][0]
                ["train_history_summary"]["loss"]["last"])
            loss_diff = abs(train_loss_last - v6_loss_last)
            gap = v7._action_swap_gap(
                model, heldout, pred_samples=1024, pred_seed=777)
            run = {
                "seed": int(seed),
                "v6_train_loss_last": v6_loss_last,
                "retrained_train_loss_last": train_loss_last,
                "train_loss_abs_diff": loss_diff,
                "reproduced_v6_model": bool(loss_diff <= 1e-9),
                "train_seconds": t_train,
                "gap": gap,
            }
            runs.append(run)
            print(
                f"[{label}] seed {seed}: train={t_train:.1f}s "
                f"loss_diff={loss_diff:.2e} "
                f"gap={gap['predictor_action_swap_mse_gap']:.6f} "
                f"norm_gap="
                f"{gap['predictor_action_swap_mse_gap_normalized']:.6f} "
                f"reproduced={run['reproduced_v6_model']}", flush=True)
        gaps = np.array(
            [r["gap"]["predictor_action_swap_mse_gap"] for r in runs],
            dtype=np.float64)
        norms = np.array(
            [r["gap"]["predictor_action_swap_mse_gap_normalized"]
             for r in runs], dtype=np.float64)
        result["arms"][label] = {
            "v6_arm": v6_arm,
            "runs": runs,
            "summary": {
                "gap_mean": float(gaps.mean()),
                "gap_sample_std_ddof1": (
                    float(gaps.std(ddof=1)) if len(gaps) > 1 else 0.0),
                "gap_min": float(gaps.min()),
                "gap_max": float(gaps.max()),
                "normalized_gap_mean": float(norms.mean()),
                "normalized_gap_sample_std_ddof1": (
                    float(norms.std(ddof=1)) if len(norms) > 1 else 0.0),
                "all_reproduced": bool(
                    all(r["reproduced_v6_model"] for r in runs)),
            },
        }

    b_summary = result["arms"][
        "B_v6_action_aux_encoder_transition_stop_gt_z_t"]["summary"]
    raw = max(FLOOR, b_summary["gap_mean"]
              + K_SD * b_summary["gap_sample_std_ddof1"])
    gap_abs = math.ceil(raw * 100.0 - 1e-12) / 100.0
    result["derived_threshold"] = {
        "mean_B": b_summary["gap_mean"],
        "sample_std_B": b_summary["gap_sample_std_ddof1"],
        "mean_plus_3sd": float(
            b_summary["gap_mean"] + K_SD * b_summary["gap_sample_std_ddof1"]),
        "raw_threshold_before_rounding": float(raw),
        "GAP_ABS": gap_abs,
    }
    result["elapsed_seconds"] = time.time() - t_start

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print("\n=== calibration summary ===", flush=True)
    for label, ad in result["arms"].items():
        s = ad["summary"]
        print(f"{label}: gap mean={s['gap_mean']:.6f} "
              f"std={s['gap_sample_std_ddof1']:.6f} "
              f"min={s['gap_min']:.6f} max={s['gap_max']:.6f} "
              f"norm_mean={s['normalized_gap_mean']:.6f} "
              f"reproduced={s['all_reproduced']}", flush=True)
    print(f"GAP_ABS = {gap_abs:.2f} "
          f"(mean_B={b_summary['gap_mean']:.6f}, "
          f"sd_B={b_summary['gap_sample_std_ddof1']:.6f}, "
          f"mean+3sd={result['derived_threshold']['mean_plus_3sd']:.6f})",
          flush=True)
    print(f"wrote {OUT_REL} in {result['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
