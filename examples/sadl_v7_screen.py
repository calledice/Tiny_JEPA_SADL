"""Pre-declared v7 screening: rollout vs rollout+pred_action_swap vs
rollout+pred_action_swap+SADL@residual.

Screening only (NOT the formal pre-registered test), on held-out seeds
115,116,117.  The protocol and go/no-go criteria (including the calibrated
absolute threshold GAP_ABS for the action-swap counterfactual MSE gap) were
written before any screening run in
experiments/sadl_trial_v7/screening_protocol.md; this script implements
those criteria verbatim and records the protocol sha256.

Arms (fixed order):
  * rollout: pred_residual=True, rollout_steps=4
  * rollout_action_swap:
      pred_residual=True, rollout_steps=4, pred_action_swap=True,
      action_swap_weight=0.1, action_swap_tau=1.0
  * rollout_action_swap_sadl_residual:
      as above plus pred_sigreg_weight=0.03, pred_sadl_weight=0.01,
      pred_sadl_site="residual"

Run (pure numpy)::

    /c/ProgramData/miniforge3/python examples/sadl_v7_screen.py \
        --out experiments/sadl_trial_v7/screening.json \
        2>&1 | tee experiments/sadl_trial_v7/screening.log
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import latent_planning_eval as lpe  # noqa: E402
import sadl_v2_compare as v2  # noqa: E402
from tiny_jepa._orby import collect_episodes  # noqa: E402
from tiny_jepa.model import one_hot  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

SCREEN_ARMS = {
    "rollout": {"pred_residual": True, "rollout_steps": 4},
    "rollout_action_swap": {
        "pred_residual": True,
        "rollout_steps": 4,
        "pred_action_swap": True,
        "action_swap_weight": 0.1,
        "action_swap_tau": 1.0,
    },
    "rollout_action_swap_sadl_residual": {
        "pred_residual": True,
        "rollout_steps": 4,
        "pred_action_swap": True,
        "action_swap_weight": 0.1,
        "action_swap_tau": 1.0,
        "pred_sigreg_weight": 0.03,
        "pred_sadl_weight": 0.01,
        "pred_sadl_site": "residual",
    },
}

SEEDS = [115, 116, 117]
PROTOCOL_REL = "experiments/sadl_trial_v7/screening_protocol.md"

HISTORICAL_HASHES = {
    "experiments/sadl_compare/results.json":
        "342d6273d925f158e62d4b6cc4dfa786f00629c16bb27559535fcc043c34096d",
    "experiments/latent_planning/results.json":
        "915c4b7d7abb5998fc7351bc8462f2067a4f7bafd21535b71409ac1eb74774e1",
    "experiments/sadl_trial/results.json":
        "fc167d39781b9311afc690874389dad7093b39179948588f9dbdb581eb8e0750",
    "experiments/sadl_trial_v2/results.json":
        "b0b1a20e28eb9baf2311cd2fa32538cfb966fb7d88d90bd9e80f305364cbcb05",
    "experiments/sadl_trial_v3/screening.json":
        "f3f28a6acf0325081cda0b6845b126e9fe8b08aa4d33d011e1a216930f905d79",
    "experiments/sadl_trial_v3/screening_protocol.md":
        "047a057f101ce496d18f3e6e4b8ab72adf2b4f2d031519241515c423c835ed0d",
    "experiments/sadl_trial_v3/screening.log":
        "dd28e111bcaa68c50512c3b9557cd7147863936581cb3a24a9a63a3204928fbf",
    "experiments/sadl_trial_v3/report.md":
        "c3d15273d813d327c19907acc76dd074b964e7d6836a541e6797a38d6a90fe02",
    "experiments/sadl_trial_v4/screening.json":
        "c82666b603da06d6e38b23092f8c91a3f0f45fc6458dff363396464ca84a619e",
    "experiments/sadl_trial_v4/screening_protocol.md":
        "255b77127a9d95ef98fd9f19906a7c23daf1d12a3f038c22921a0c58b383a768",
    "experiments/sadl_trial_v4/screening.log":
        "8a69ab80a89e8e4f330acfad0dadabe46c51d2917c330c6ffcdcde2ecf021859",
    "experiments/sadl_trial_v4/report.md":
        "483133754a15e22d6d31c9c7da8b89bc784766b65cfe514f70608eb9a5158437",
    "examples/sadl_v4_screen.py":
        "ef5a7189491b3ddfd619abff2eae494f675963dbfb3ad6aa0133b33b0dd55b20",
    "experiments/sadl_trial_v5/screening.json":
        "84ee3d7e04bc6bc02534d4d1629bda442190dc3f6129ad566c956197bd2f27f4",
    "experiments/sadl_trial_v5/screening_protocol.md":
        "ae1acf9da9c7c72063a69609dca5e6ea4f73ef514225bad6276061419569a7e6",
    "experiments/sadl_trial_v5/screening.log":
        "56636d9480ec8fdbadc2008b986c727d71e7c447d955bb4f67042e8b66ac0120",
    "experiments/sadl_trial_v5/report.md":
        "094a1a74634e01f2ac9097bfb8542cb4d1f075f309cacd8ad8f57df6a67df8b8",
    "examples/sadl_v5_screen.py":
        "941fc77cb1dc293b881b998af23efbb7baac8a10822d2dbc29cb2b63d1bc3387",
    "experiments/sadl_trial_v6/screening.json":
        "4cf8c4a60d930146289fc065264bafee8dc9171d6ca5161fdf4a768ff19bd551",
    "experiments/sadl_trial_v6/screening_protocol.md":
        "37015c71d0660a7dec27cab1e9ac0e7293bef92bd36d5dbebec5f70b4382b5ca",
    "experiments/sadl_trial_v6/screening.log":
        "6d3fccf57301ca8db3c265e8fda1cc25999825c2423d0a7c2b17d45bf6aee7be",
    "experiments/sadl_trial_v6/report.md":
        "49d3db9336cc46cf9e979eb456d2c655dd372b189c6fd80571759650716f23af",
    "examples/sadl_v6_screen.py":
        "2684b7d27b38ab511e270ee44e19e9c9665cb5f0aca469f4798c2863ce2f484f",
}

# Pre-declared numeric thresholds (screening_protocol.md section 4).
TOL_PRED = 0.02
TOL_PLAN = 0.05
ROUTE_PRED_DELTA = 0.02
ROUTE_PLAN_DELTA = 0.10
PLAN_FLOOR = 0.75
ACTION_FRAC_DELTA = 0.01
ACTION_FRAC_MEAN = 0.01
STRICT_EPS = 1e-12
# Calibrated on the v6 held-out data only (v6 seeds 112-114, never v7 seeds);
# see experiments/sadl_trial_v7/gap_calibration_v6.json and protocol section 3.
GAP_ABS = 0.02  # calibrated on v6 held-out only; see gap_calibration_v6.json


def _improvement(new_vals, ref_vals, higher_is_better):
    """Per-seed improvement of ``new`` over ``ref`` (positive = better)."""
    a = np.asarray(new_vals, dtype=np.float64)
    b = np.asarray(ref_vals, dtype=np.float64)
    return (a - b) if higher_is_better else (b - a)


def _action_swap_gap(model, heldout, pred_samples=1024, pred_seed=777):
    """Held-out action-swap counterfactual MSE gap of the predictor.

    Uses the same fixed held-out transition draw as
    ``latent_geometry_diagnostics`` (held-out episodes/actions, fresh
    ``default_rng(pred_seed)`` drawing ``pred_samples`` episode/step
    indices) and the online encoder for both z_t and z_next.  For each
    transition b and candidate action a::

        err[b, a] = mean_d (pred(z_t[b], a)_d - z_next[b]_d)^2
        gap = mean_b [ mean_{a' != a_true} err[b, a'] - err[b, a_true] ]

    Positive means the true action's predicted next latent is closer to the
    encoded next frame than mismatched actions.  Units are MSE per latent
    element, the same as ``pred_mse_1step``.  Returns a dict with the raw
    gap, the normalized gap (gap / copy_latent_mse_1step), and the true/other
    MSE components.
    """
    nA = model.n_actions
    rng = np.random.default_rng(pred_seed)
    n_ep, ep_len = heldout["actions"].shape
    ep_idx = rng.integers(n_ep, size=pred_samples)
    t_idx = rng.integers(ep_len, size=pred_samples)
    ft = heldout["frames"][ep_idx, t_idx]
    fn = heldout["frames"][ep_idx, t_idx + 1]
    fa = heldout["actions"][ep_idx, t_idx]
    zt = model.encode_batch(ft)
    z_next = model.encode_batch(fn)
    pred_net = model.nets["pred"]
    P = np.stack([
        pred_net.forward(np.concatenate(
            [zt, one_hot(np.full(pred_samples, ai, dtype=int), nA)], axis=1))
        for ai in range(nA)], axis=1).astype(np.float64)   # (B, nA, D)
    zn = z_next.astype(np.float64)
    diff = P - zn[:, None, :]
    err = np.mean(diff * diff, axis=2)                     # (B, nA)
    rows = np.arange(pred_samples)
    e_true = err[rows, fa]
    e_other = (err.sum(axis=1) - e_true) / (nA - 1)
    gap = float(np.mean(e_other - e_true))
    copy_mse = float(np.mean((zt.astype(np.float64) - zn) ** 2))
    return {
        "predictor_action_swap_mse_gap": gap,
        "predictor_action_swap_mse_gap_normalized": float(
            gap / (copy_mse + 1e-12)),
        "predictor_action_swap_true_mse": float(np.mean(e_true)),
        "predictor_action_swap_other_mse": float(np.mean(e_other)),
        "copy_latent_mse_1step_check": copy_mse,
        "pred_samples": int(pred_samples),
        "pred_seed": int(pred_seed),
    }


def _vals_map(arm_data, metric):
    return {int(r["seed"]): float(r["metrics"][metric])
            for r in arm_data["runs"]
            if r.get("status") == "completed"}


def _diag_map(arm_data, key):
    return {int(r["seed"]): float(r["action_swap_gap"][key])
            for r in arm_data["runs"]
            if r.get("status") == "completed"}


def _decide(result, seeds):
    """Apply the pre-declared go/no-go criteria verbatim."""
    arms = result["arms"]
    expected = list(seeds)
    complete = bool(result["budget"]["complete"])
    aligned = complete
    for arm in SCREEN_ARMS:
        runs = arms.get(arm, {}).get("runs", [])
        if ([int(r.get("seed", -1)) for r in runs] != expected
                or any(r.get("status") != "completed" or "metrics" not in r
                       or "action_swap_gap" not in r for r in runs)):
            aligned = False
    hashes_ok = all(
        h.get("unchanged", False)
        for h in result["integrity"]["historical_hashes"].values())
    g0 = bool(complete and aligned and hashes_ok
              and result["budget"]["completed_runs"]
              == result["budget"]["planned_runs"])

    if not aligned:
        return {
            "verdict": "NO_GO",
            "status": "incomplete",
            "G0_completion_and_integrity": g0,
            "G_swap_action_conditioned_prediction": False,
            "G1_sadl_incremental": False,
            "G2_pipeline_and_control_guards": False,
            "basis": "screening incomplete: not all 9 runs completed or "
                     "metrics are missing; no go decision from partial data",
        }

    def series(arm, metric):
        mp = _vals_map(arms[arm], metric)
        return [mp[s] for s in expected]

    def gap_series(arm, key="predictor_action_swap_mse_gap"):
        mp = _diag_map(arms[arm], key)
        return [mp[s] for s in expected]

    A = "rollout"
    B = "rollout_action_swap"
    C = "rollout_action_swap_sadl_residual"
    pred_A, pred_B, pred_C = (series(a, "pred_norm_mse")
                              for a in (A, B, C))
    plan_A, plan_B, plan_C = (
        series(a, "latent_value_cem_pellets_per_episode")
        for a in (A, B, C))
    frac_A, frac_B = (
        series(a, "action_explained_latent_variance_fraction")
        for a in (A, B))
    gap_A, gap_B = (gap_series(a) for a in (A, B))

    imp_action = _improvement(frac_B, frac_A, higher_is_better=True)
    imp_gap = _improvement(gap_B, gap_A, higher_is_better=True)
    imp_pred = _improvement(pred_C, pred_B, higher_is_better=False)
    imp_plan = _improvement(plan_C, plan_B, higher_is_better=True)
    imp_pred_A = _improvement(pred_C, pred_A, higher_is_better=False)
    imp_plan_A = _improvement(plan_C, plan_A, higher_is_better=True)
    imp_pred_B = _improvement(pred_B, pred_A, higher_is_better=False)
    imp_plan_B = _improvement(plan_B, plan_A, higher_is_better=True)

    def _mean(x):
        return float(np.mean(x))

    delta_action = _mean(imp_action)
    delta_gap = _mean(imp_gap)
    delta_pred = _mean(imp_pred)
    delta_plan = _mean(imp_plan)
    delta_pred_A = _mean(imp_pred_A)
    delta_plan_A = _mean(imp_plan_A)
    delta_pred_B = _mean(imp_pred_B)
    delta_plan_B = _mean(imp_plan_B)
    cand_plan_mean = _mean(plan_C)
    frac_A_mean = _mean(frac_A)
    frac_B_mean = _mean(frac_B)
    gap_A_mean = _mean(gap_A)
    gap_B_mean = _mean(gap_B)

    # G_swap: action-conditioned prediction actually moves in B.
    # (a) 3/3 seeds have a strictly positive counterfactual MSE gap and the
    #     B-arm 3-seed mean reaches the pre-calibrated absolute threshold;
    # (b) the encoder action-explainable variance fraction rises 3/3 seeds,
    #     with mean delta and B mean at least the v6 thresholds (0.01).
    g_swap = bool(
        all(g > STRICT_EPS for g in gap_B)
        and gap_B_mean >= GAP_ABS - 1e-12
        and all(x > STRICT_EPS for x in imp_action)
        and delta_action >= ACTION_FRAC_DELTA - 1e-12
        and frac_B_mean >= ACTION_FRAC_MEAN - 1e-12)

    route_p = bool(
        all(x > STRICT_EPS for x in imp_pred)
        and delta_pred >= ROUTE_PRED_DELTA - 1e-12
        and delta_plan >= -TOL_PLAN - 1e-12)
    route_q = bool(
        all(x > STRICT_EPS for x in imp_plan)
        and delta_plan >= ROUTE_PLAN_DELTA - 1e-12
        and cand_plan_mean >= PLAN_FLOOR - 1e-12
        and delta_pred >= -TOL_PRED - 1e-12)
    g1 = bool(route_p or route_q)

    c_vs_a_noninf = bool(
        delta_pred_A >= -TOL_PRED - 1e-12
        and delta_plan_A >= -TOL_PLAN - 1e-12
        and (delta_pred_A > STRICT_EPS or delta_plan_A > STRICT_EPS))
    b_vs_a_noninf = bool(
        delta_pred_B >= -TOL_PRED - 1e-12
        and delta_plan_B >= -TOL_PLAN - 1e-12)
    g2 = bool(c_vs_a_noninf and b_vs_a_noninf)

    go = bool(g0 and g_swap and g1 and g2)
    if go:
        basis = ("all pre-declared screening go criteria met: complete 9/9 "
                 "runs, action-conditioned prediction raised (G_swap), "
                 "Gate B precursor route passed and pipeline/control guards "
                 "non-inferior; proceed to separate formal preregistration "
                 "on seeds 0-9")
    else:
        failed = []
        if not g0:
            failed.append("G0 completion/integrity")
        if not g_swap:
            failed.append("G_swap action-conditioned prediction")
        if not g1:
            failed.append("G1 SADL incremental (Gate B precursor)")
        if not g2:
            failed.append("G2 pipeline/control guard")
        basis = ("pre-declared go criteria not met: " + ", ".join(failed)
                 + "; do not run formal seeds")
    return {
        "verdict": "GO" if go else "NO_GO",
        "status": "complete",
        "G0_completion_and_integrity": g0,
        "G_swap_action_conditioned_prediction": g_swap,
        "G_swap_parts": {
            "gap_B_3of3_positive": bool(all(g > STRICT_EPS for g in gap_B)),
            "gap_B_mean_ge_abs": bool(gap_B_mean >= GAP_ABS - 1e-12),
            "action_frac_3of3_positive": bool(
                all(x > STRICT_EPS for x in imp_action)),
            "action_frac_delta_ge_min": bool(
                delta_action >= ACTION_FRAC_DELTA - 1e-12),
            "action_frac_B_mean_ge_min": bool(
                frac_B_mean >= ACTION_FRAC_MEAN - 1e-12),
        },
        "G1_sadl_incremental": g1,
        "G1_route_P_prediction": route_p,
        "G1_route_Q_planning": route_q,
        "G2_pipeline_and_control_guards": g2,
        "G2_candidate_vs_rollout_non_inferior": c_vs_a_noninf,
        "G2_action_swap_control_vs_rollout_non_inferior": b_vs_a_noninf,
        "paired_3_seed": {
            "seeds": expected,
            "gap_A_seedwise": gap_A,
            "gap_B_seedwise": gap_B,
            "imp_gap_B_vs_A_seedwise": imp_gap.tolist(),
            "mean_gap_A": gap_A_mean,
            "mean_gap_B": gap_B_mean,
            "mean_gap_improvement_B_vs_A": delta_gap,
            "imp_action_B_vs_A_seedwise": imp_action.tolist(),
            "imp_pred_C_vs_B_seedwise": imp_pred.tolist(),
            "imp_plan_C_vs_B_seedwise": imp_plan.tolist(),
            "imp_pred_C_vs_A_seedwise": imp_pred_A.tolist(),
            "imp_plan_C_vs_A_seedwise": imp_plan_A.tolist(),
            "imp_pred_B_vs_A_seedwise": imp_pred_B.tolist(),
            "imp_plan_B_vs_A_seedwise": imp_plan_B.tolist(),
            "mean_action_frac_B_vs_A": delta_action,
            "mean_action_frac_B": frac_B_mean,
            "mean_action_frac_A": frac_A_mean,
            "mean_pred_C_vs_B": delta_pred,
            "mean_plan_C_vs_B": delta_plan,
            "mean_pred_C_vs_A": delta_pred_A,
            "mean_plan_C_vs_A": delta_plan_A,
            "mean_pred_B_vs_A": delta_pred_B,
            "mean_plan_B_vs_A": delta_plan_B,
            "candidate_mean_pellets_per_episode": cand_plan_mean,
            "validity_floor": PLAN_FLOOR,
        },
        "thresholds": {
            "tol_pred": TOL_PRED,
            "tol_plan": TOL_PLAN,
            "route_pred_delta_min": ROUTE_PRED_DELTA,
            "route_plan_delta_min": ROUTE_PLAN_DELTA,
            "planning_validity_floor": PLAN_FLOOR,
            "action_frac_delta_min": ACTION_FRAC_DELTA,
            "action_frac_mean_min": ACTION_FRAC_MEAN,
            "gap_abs_min": GAP_ABS,
            "strict_eps": STRICT_EPS,
        },
        "basis": basis,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out", default="experiments/sadl_trial_v7/screening.json")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seeds", default="115,116,117")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--train-episodes", type=int, default=64)
    parser.add_argument("--train-ep-len", type=int, default=32)
    parser.add_argument("--train-seed", type=int, default=12345)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--eval-ep-len", type=int, default=32)
    parser.add_argument("--eval-seed", type=int, default=54321)
    parser.add_argument("--plan-episodes", type=int, default=24)
    parser.add_argument("--plan-ep-len", type=int, default=64)
    parser.add_argument("--plan-seed", type=int, default=9000)
    parser.add_argument("--pred-samples", type=int, default=1024)
    parser.add_argument("--pred-seed", type=int, default=777)
    parser.add_argument("--sigreg-m", type=int, default=128)
    parser.add_argument("--value-sigma", type=float, default=8.0)
    parser.add_argument("--value-imagined", type=int, default=4000)
    parser.add_argument("--value-steps", type=int, default=1500)
    parser.add_argument("--value-hidden", type=int, default=64)
    parser.add_argument("--value-lr", type=float, default=1e-3)
    parser.add_argument("--max-seconds", type=float, default=900.0)
    args = parser.parse_args(argv)

    if os.path.exists(args.out) and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite existing {args.out} without --overwrite")

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if seeds != SEEDS:
        raise ValueError(
            "pre-declared screening requires seeds 115,116,117 in order")

    protocol_path = os.path.join(ROOT, PROTOCOL_REL)
    if not os.path.exists(protocol_path):
        raise SystemExit(f"missing pre-declared protocol {PROTOCOL_REL}")
    if GAP_ABS is None:
        raise SystemExit("GAP_ABS has not been calibrated/declared")

    historical = {}
    for rel, expected in HISTORICAL_HASHES.items():
        path = os.path.join(ROOT, rel)
        if os.path.exists(path):
            actual = v2._sha256(path)
            historical[rel] = {
                "expected": expected,
                "actual": actual,
                "unchanged": actual == expected,
            }
        else:
            historical[rel] = {
                "expected": expected, "actual": None, "unchanged": False,
            }

    print(f"collecting training data: {args.train_episodes} x "
          f"{args.train_ep_len} (seed {args.train_seed})", flush=True)
    train_data = collect_episodes(
        args.train_episodes, args.train_ep_len, seed=args.train_seed)
    heldout = collect_episodes(
        args.eval_episodes, args.eval_ep_len, seed=args.eval_seed)

    result = {
        "experiment": "pre-declared v7 screening (NOT formal): rollout vs "
                      "rollout_action_swap vs "
                      "rollout_action_swap_sadl_residual",
        "screening_protocol_file": PROTOCOL_REL,
        "screening_protocol_sha256": v2._sha256(protocol_path),
        "script_sha256": v2._sha256(os.path.abspath(__file__)),
        "note": "development screening on held-out seeds 115-117; not the "
                "pre-registered formal test and not a formal result",
        "config": {
            "arms": {a: SCREEN_ARMS[a] for a in SCREEN_ARMS},
            "seeds": seeds,
            "steps": args.steps,
            "batch": args.batch,
            "lr": 3e-4,
            "optimizer": "Adam (train.py default)",
            "sigreg_m": args.sigreg_m,
            "rollout_steps_by_arm": {
                a: int(SCREEN_ARMS[a].get("rollout_steps", 0))
                for a in SCREEN_ARMS},
            "action_swap_by_arm": {
                a: bool(SCREEN_ARMS[a].get("pred_action_swap", False))
                for a in SCREEN_ARMS},
            "action_swap_weight_by_arm": {
                a: float(SCREEN_ARMS[a].get("action_swap_weight", 0.0))
                for a in SCREEN_ARMS},
            "action_swap_tau_by_arm": {
                a: float(SCREEN_ARMS[a].get("action_swap_tau", 0.0))
                for a in SCREEN_ARMS},
            "action_swap_objective": {
                "site": "residual predictor output for all 5 candidate "
                        "actions from the same online latent z_t",
                "positive": "true next EMA encoder latent (stop-grad)",
                "negatives": "the other 4 candidate-action predictions",
                "loss": "5-class InfoNCE, logits_a = -||pred(z_t,a)-z*_next||^2 "
                        "/ tau, mean over the sampled batch",
                "applied_at": "single-step sampled transition (ft, fa, fn), "
                              "once per training step",
                "not_applied_at": "rollout branch",
                "gradient_sides": ["predictor (all layers, all 5 candidate "
                                   "forwards)", "online encoder z_t on ft"],
                "stop_grad_sides": ["EMA target encoder output z*_next"],
                "ema_target_encoder_role": "JEPA MSE target and action-swap "
                                           "positive; never differentiated",
                "new_model_params": 0,
                "checkpoint_keys_added": 0,
            },
            "train_data": {
                "episodes": args.train_episodes,
                "ep_len": args.train_ep_len,
                "seed": args.train_seed,
                "transitions": int(train_data["actions"].size),
            },
            "heldout_data": {
                "episodes": args.eval_episodes,
                "ep_len": args.eval_ep_len,
                "seed": args.eval_seed,
            },
            "planning": {
                "episodes": args.plan_episodes,
                "ep_len": args.plan_ep_len,
                "plan_seed": args.plan_seed,
                "planner": "latent_value_cem",
                "horizon": 4,
                "n_samples": 64,
                "n_elite": 16,
                "n_iters": 3,
                "candidate_rollouts_per_decision": 64 * 3,
                "action_budget": args.plan_episodes * args.plan_ep_len,
                "strict_view": "encode + nets['pred'] only",
                "uses_forbidden_shortcuts": False,
            },
            "value_head": {
                "sigma": args.value_sigma,
                "imagined_latents": args.value_imagined,
                "max_rollout": 5,
                "fit_steps": args.value_steps,
                "hidden": args.value_hidden,
                "lr": args.value_lr,
                "seed": 0,
            },
            "pred_samples": args.pred_samples,
            "pred_seed": args.pred_seed,
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "git_commit": v2._git_commit(),
        },
        "integrity": {"historical_hashes": historical},
        "budget": {
            "max_seconds": args.max_seconds,
            "exceeded": False,
            "completed_runs": 0,
            "planned_runs": len(SCREEN_ARMS) * len(seeds),
            "completion_rate": 0.0,
            "failure_counts": {
                "none": 0,
                "training_error": 0,
                "evaluation_error": 0,
                "budget_exceeded": 0,
            },
        },
        "arms": {},
    }

    t_start = time.time()
    for arm in SCREEN_ARMS:
        kwargs = SCREEN_ARMS[arm]
        print(f"=== arm {arm}: {kwargs} ===", flush=True)
        runs = []
        for seed in seeds:
            if time.time() - t_start > args.max_seconds:
                result["budget"]["exceeded"] = True
                result["budget"]["failure_counts"]["budget_exceeded"] += 1
                print(f"  [{arm}] seed {seed}: skipped (budget exceeded)",
                      flush=True)
                runs.append({
                    "seed": seed, "status": "error",
                    "failure_class": "budget_exceeded",
                    "error": "wall-clock budget exceeded",
                })
                continue
            t0 = time.time()
            hist = []
            try:
                model = train_on_data(
                    train_data["frames"], train_data["actions"],
                    train_data["shaped"],
                    pellet_xy=train_data["pellet"],
                    agent_xy=train_data["agentxy"],
                    steps=args.steps, batch=args.batch, seed=seed,
                    log_every=0, sigreg_m=args.sigreg_m, history=hist,
                    **kwargs)
            except Exception as e:  # noqa: BLE001 - record failure class
                t_train = time.time() - t0
                result["budget"]["failure_counts"]["training_error"] += 1
                print(f"  [{arm}] seed {seed}: training_error {e!r} "
                      f"({t_train:.1f}s)", flush=True)
                runs.append({
                    "seed": seed, "status": "error",
                    "failure_class": "training_error",
                    "error": repr(e), "train_seconds": t_train,
                })
                continue
            t_train = time.time() - t0
            params = v2._param_count(model)
            t1 = time.time()
            try:
                value_head, v_info = lpe.build_latent_value(
                    model, train_data, sigma=args.value_sigma,
                    n_imagined=args.value_imagined, steps=args.value_steps,
                    batch=args.batch, lr=args.value_lr, seed=0,
                    hidden=args.value_hidden)
                t_value = time.time() - t1
                t2 = time.time()
                diag = lpe.latent_geometry_diagnostics(
                    model, train_data, heldout, value_head,
                    pred_samples=args.pred_samples, pred_seed=args.pred_seed,
                    sigma=args.value_sigma)
                rep = v2._representation_diagnostics(
                    model, heldout, args.pred_samples, args.pred_seed)
                swap_gap = _action_swap_gap(
                    model, heldout, pred_samples=args.pred_samples,
                    pred_seed=args.pred_seed)
                t_diag = time.time() - t2
                t3 = time.time()
                plan = v2._evaluate_planning(
                    model, value_head, args.plan_episodes,
                    args.plan_ep_len, args.plan_seed)
                t_plan = time.time() - t3
            except Exception as e:  # noqa: BLE001 - record failure class
                result["budget"]["failure_counts"]["evaluation_error"] += 1
                print(f"  [{arm}] seed {seed}: evaluation_error {e!r}",
                      flush=True)
                runs.append({
                    "seed": seed, "status": "error",
                    "failure_class": "evaluation_error",
                    "error": repr(e), "train_seconds": t_train,
                })
                continue

            pred_mse = float(diag["pred_mse_1step"])
            copy_mse = float(diag["copy_latent_mse_1step"])
            metrics = {
                "pred_mse_1step": pred_mse,
                "copy_latent_mse_1step": copy_mse,
                "pred_norm_mse": pred_mse / copy_mse,
                "latent_value_cem_pellets_per_episode": float(
                    plan["pellets_per_episode"]),
                "latent_value_cem_mean_distance_px": float(
                    plan["mean_distance_px"]),
                "action_explained_latent_variance_fraction": float(
                    diag["action_explained_latent_variance_fraction"]),
                "predictor_action_to_state_variance_ratio": float(
                    diag["predictor_action_to_state_variance_ratio"]),
                "value_real_corr": float(diag["value_real_corr"]),
                "value_imag1_corr": float(diag["value_imag1_corr"]),
                "predictor_action_swap_mse_gap": float(
                    swap_gap["predictor_action_swap_mse_gap"]),
                "predictor_action_swap_mse_gap_normalized": float(
                    swap_gap["predictor_action_swap_mse_gap_normalized"]),
            }
            metrics.update(rep)

            a_acc = hist[-1].get("action_swap_acc") if hist else None
            a_loss = hist[-1].get("action_swap") if hist else None
            extra = (f" swap_acc={a_acc:.3f} swap_loss={a_loss:.4f}"
                     if a_acc is not None else "")
            print(
                f"  [{arm}] seed {seed}: train={t_train:.1f}s "
                f"value={t_value:.1f}s diag={t_diag:.1f}s "
                f"plan={t_plan:.1f}s "
                f"pred_norm={metrics['pred_norm_mse']:.4f} "
                f"pellets="
                f"{metrics['latent_value_cem_pellets_per_episode']:.3f} "
                f"swap_gap={metrics['predictor_action_swap_mse_gap']:.5f} "
                f"actfrac="
                f"{metrics['action_explained_latent_variance_fraction']:.4f} "
                f"actvar="
                f"{metrics['predictor_action_to_state_variance_ratio']:.4f} "
                f"v_imag={metrics['value_imag1_corr']:.3f} "
                f"pred_erank={rep['pred_z_effective_rank']:.2f}"
                + extra,
                flush=True)
            runs.append({
                "seed": seed,
                "status": "completed",
                "failure_class": "none",
                "param_count": params,
                "train_seconds": t_train,
                "value_head_seconds": t_value,
                "diagnostics_seconds": t_diag,
                "plan_seconds": t_plan,
                "total_seconds": t_train + t_value + t_diag + t_plan,
                "value_head_train": v_info,
                "diagnostics": diag,
                "action_swap_gap": swap_gap,
                "representation_diagnostics": rep,
                "metrics": metrics,
                "per_episode_pellets": plan["per_episode_pellets"],
                "mean_distance_per_episode":
                    plan["mean_distance_per_episode"],
                "action_histogram": plan["action_histogram"],
                "train_history_summary": v2._summarize_history(hist),
            })
            result["budget"]["completed_runs"] += 1
            result["budget"]["failure_counts"]["none"] += 1
        result["arms"][arm] = {
            "config": {"train_kwargs": kwargs},
            "runs": runs,
            "summary": v2._summary_numeric(runs),
            "cost_summary": v2._cost_summary(runs),
        }

    planned = result["budget"]["planned_runs"]
    completed = result["budget"]["completed_runs"]
    result["budget"]["completion_rate"] = (
        float(completed / planned) if planned else 0.0)
    result["budget"]["complete"] = bool(
        completed == planned and not result["budget"]["exceeded"])
    result["budget"]["wall_seconds"] = time.time() - t_start
    result["decision"] = _decide(result, seeds)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {args.out}", flush=True)

    print("\n=== screening summary (mean +/- std over seeds 115-117) ===",
          flush=True)
    for arm in SCREEN_ARMS:
        summ = result["arms"][arm]["summary"]
        print(f"[{arm}]", flush=True)
        for key in ("pred_mse_1step", "copy_latent_mse_1step",
                    "pred_norm_mse",
                    "latent_value_cem_pellets_per_episode",
                    "predictor_action_swap_mse_gap",
                    "predictor_action_swap_mse_gap_normalized",
                    "action_explained_latent_variance_fraction",
                    "predictor_action_to_state_variance_ratio",
                    "value_real_corr", "value_imag1_corr",
                    "z_effective_rank", "pred_z_effective_rank",
                    "pred_h_effective_rank",
                    "residual_delta_effective_rank"):
            if key in summ:
                m = summ[key]
                print(f"  {key:44s} {m['mean']:.4f} +/- {m['std']:.4f}",
                      flush=True)
    print("budget:", json.dumps(result["budget"]), flush=True)
    print("integrity:", json.dumps(result["integrity"]), flush=True)
    print("decision:", json.dumps(result["decision"], indent=1), flush=True)


if __name__ == "__main__":
    main()
