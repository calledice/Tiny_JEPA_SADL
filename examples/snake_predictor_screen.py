"""Exploratory screen: which predictor/training settings make Snake JEPA
actually beat copy on held-out valid transitions?

Not pre-registered (exploration only; disclosed in the Stage 2 protocol).
Reuses the frozen Stage 1 diagnostics from ``snake_sadl_compare.py`` so
numbers are directly comparable to ``experiments/snake_sadl_stage1``.

Run::

    python examples/snake_predictor_screen.py --out \
        experiments/snake_sadl_explore/screen_seed201.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import snake_sadl_compare as s1  # noqa: E402
from tiny_jepa import SADLRegularizer  # noqa: E402
from tiny_jepa.sigreg import SIGReg  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

BASE = dict(s1.TRAIN_CONFIG)
BASE["sigreg_weight"] = 0.03

SCREEN_CONFIGS = {
    "default_600": {},
    "default_2000": {"steps": 2000},
    "default_4000": {"steps": 4000},
    "expanded_600": {"capacity": "expanded"},
    "residual_600": {"pred_residual": True},
    "action_aux_600": {"action_aux": True, "action_aux_weight": 0.1},
    "action_aux_trans_600": {
        "action_aux": True, "action_aux_weight": 0.1,
        "action_aux_site": "encoder_transition"},
    "expanded_residual_600": {
        "capacity": "expanded", "pred_residual": True},
    "residual_action_aux_600": {
        "pred_residual": True, "action_aux": True,
        "action_aux_weight": 0.1},
    "expanded_residual_action_aux_600": {
        "capacity": "expanded", "pred_residual": True,
        "action_aux": True, "action_aux_weight": 0.1},
    "online_target_600": {"pred_target": "online_stop_grad"},
    "action_bias_residual_600": {
        "pred_residual": True, "action_bias": True},
    "latent64_600": {"latent_dim": 64},
    "latent64_expanded_residual_action_aux_600": {
        "latent_dim": 64, "capacity": "expanded", "pred_residual": True,
        "action_aux": True, "action_aux_weight": 0.1},
    "rollout2_600": {"rollout_steps": 2},
    "expanded_residual_action_aux_2000": {
        "steps": 2000, "capacity": "expanded", "pred_residual": True,
        "action_aux": True, "action_aux_weight": 0.1},
}


def run_config(name, overrides, seed=201, with_planning=True):
    cfg = dict(BASE)
    cfg.update(overrides)
    train_data, heldout = s1.build_datasets()
    t0 = time.time()
    model = train_on_data(
        train_data["frames"], train_data["actions"], train_data["shaped"],
        pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
        valid=train_data["valid"], seed=seed, history=[],
        log_every=0, **cfg)
    t_train = time.time() - t0
    t1 = time.time()
    eval_reg = SADLRegularizer(SIGReg(model.latent_dim, m=128, seed=0))
    enc, _ = s1.encoder_diagnostics(model, heldout, eval_reg)
    value_head, value_info = s1.build_snake_latent_value(model, train_data)
    pred = s1.prediction_diagnostics(model, train_data, heldout, value_head)
    probes = s1.linear_probes(model, train_data, heldout)
    t_eval = time.time() - t1
    metrics = {}
    metrics.update(enc)
    metrics.update(pred)
    metrics.update(probes)
    metrics["value_final_mse"] = float(value_info["final_mse"])
    t2 = time.time()
    if with_planning:
        planners, _ = s1.evaluate_all_planners_snake(model, value_head)
        metrics["planning_apples_per_episode"] = planners[
            "latent_value_cem"]["apples_per_episode"]
        metrics["planning_success_rate"] = planners[
            "latent_value_cem"]["success_rate"]
        metrics["planning_death_rate"] = planners[
            "latent_value_cem"]["death_rate"]
        metrics["random_apples_per_episode"] = planners["random"][
            "apples_per_episode"]
    t_plan = time.time() - t2
    flat = {
        "pred_norm_mse": pred["pred_norm_mse"],
        "pred_mse_1step": pred["pred_mse_1step"],
        "copy_latent_mse_1step": pred["copy_latent_mse_1step"],
        "action_explained_latent_variance_fraction": pred[
            "action_explained_latent_variance_fraction"],
        "predictor_action_to_state_variance_ratio": pred[
            "predictor_action_to_state_variance_ratio"],
        "probe_h_direction_r2": probes["probe_h_direction_r2"],
        "probe_z_direction_r2": probes["probe_z_direction_r2"],
        "probe_h_head_row_r2": probes["probe_h_head_row_r2"],
        "probe_h_nearest_apple_row_r2": probes[
            "probe_h_nearest_apple_row_r2"],
        "value_real_corr": pred["value_real_corr"],
        "h_effective_rank": enc["h_effective_rank"],
        "z_effective_rank": enc["z_effective_rank"],
        "q": enc["q"],
        "k_exc": enc["k_exc"],
    }
    if with_planning:
        flat["planning_apples_per_episode"] = metrics[
            "planning_apples_per_episode"]
        flat["planning_success_rate"] = metrics["planning_success_rate"]
    return {
        "name": name,
        "overrides": overrides,
        "train_kwargs": cfg,
        "seed": seed,
        "seconds": {"train": t_train, "eval": t_eval, "plan": t_plan},
        "metrics": metrics,
        "flat": flat,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--configs", default=None,
                        help="comma-separated subset of SCREEN_CONFIGS")
    parser.add_argument("--seed", type=int, default=201)
    parser.add_argument("--no-planning", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    if os.path.exists(out) and not args.overwrite:
        raise SystemExit(f"refusing to overwrite {out} without --overwrite")
    names = (list(SCREEN_CONFIGS) if not args.configs
             else [c.strip() for c in args.configs.split(",") if c.strip()])
    results = []
    for name in names:
        r = run_config(name, SCREEN_CONFIGS[name], seed=args.seed,
                       with_planning=not args.no_planning)
        results.append(r)
        f = r["flat"]
        print(f"[screen] {name} seed={args.seed} "
              f"pred_norm={f['pred_norm_mse']:.4f} "
              f"pred={f['pred_mse_1step']:.4f} copy={f['copy_latent_mse_1step']:.4f} "
              f"act_var={f['action_explained_latent_variance_fraction']:.4f} "
              f"dir_r2={f['probe_h_direction_r2']:.3f} "
              f"val_corr={f['value_real_corr']:.3f} "
              f"plan={f.get('planning_apples_per_episode', float('nan')):.3f} "
              f"({r['seconds']['train']:.1f}+{r['seconds']['eval']:.1f}"
              f"+{r['seconds']['plan']:.1f}s)", flush=True)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump({"seed": args.seed, "results": results}, fh, indent=1)


if __name__ == "__main__":
    main()
