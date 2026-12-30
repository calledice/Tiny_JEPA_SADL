"""Exploratory screen of SADL dose / SIGReg strength / budget on Snake.

Not pre-registered (exploration only).  Uses the same diagnostics and
fixed datasets as ``snake_sadl_compare.py`` (Stage 1).  Reports bridge
activation over training, representation/capacity diagnostics, prediction
and probes (planning optional).

Run::

    python examples/snake_sadl_arm_screen.py --out \
        experiments/snake_sadl_explore/arm_screen_seed201.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import snake_sadl_compare as s1  # noqa: E402
from tiny_jepa import SADLRegularizer  # noqa: E402
from tiny_jepa.sigreg import SIGReg  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

SADL = {
    "sadl_weight": 0.01,
    "sadl_ridge": 1e-3,
    "sadl_snr": 9.0,
    "sadl_demand_alpha": 0.5,
    "sadl_eps": 1e-6,
}

# name -> overrides on top of Stage 1 TRAIN_CONFIG
ARMS = {
    "baseline_600": {},
    "sigreg0.03_600": {"sigreg_weight": 0.03},
    "sigreg0.03_sadl0.01_600": {"sigreg_weight": 0.03, **SADL},
    "sigreg0.03_sadl0.003_600": {
        "sigreg_weight": 0.03, **{**SADL, "sadl_weight": 0.003}},
    "sigreg0.03_sadl0.03_600": {
        "sigreg_weight": 0.03, **{**SADL, "sadl_weight": 0.03}},
    "sigreg0.03_sadl0.1_600": {
        "sigreg_weight": 0.03, **{**SADL, "sadl_weight": 0.1}},
    "sigreg0.1_600": {"sigreg_weight": 0.1},
    "sigreg0.1_sadl0.01_600": {"sigreg_weight": 0.1, **SADL},
    "sigreg0.1_sadl0.1_600": {
        "sigreg_weight": 0.1, **{**SADL, "sadl_weight": 0.1}},
    "sigreg0.3_600": {"sigreg_weight": 0.3},
    "sigreg0.3_sadl0.01_600": {"sigreg_weight": 0.3, **SADL},
    "sigreg0_sadl0.01_600": {**SADL},
    "sigreg0_sadl0.1_600": {**SADL, "sadl_weight": 0.1},
    "sigreg0.03_2000": {"sigreg_weight": 0.03, "steps": 2000},
    "sigreg0.03_sadl0.01_2000": {
        "sigreg_weight": 0.03, "steps": 2000, **SADL},
    "sigreg0.03_sadl0.1_2000": {
        "sigreg_weight": 0.03, "steps": 2000, **{**SADL, "sadl_weight": 0.1}},
}


def run_arm(name, overrides, seed=201, with_planning=False,
            data_overrides=None):
    cfg = dict(s1.TRAIN_CONFIG)
    cfg.update(overrides)
    saved = dict(s1.DATA_CONFIG)
    if data_overrides:
        s1.DATA_CONFIG.update(data_overrides)
    try:
        train_data, heldout = s1.build_datasets()
    finally:
        s1.DATA_CONFIG.clear()
        s1.DATA_CONFIG.update(saved)
    hist = []
    t0 = time.time()
    model = train_on_data(
        train_data["frames"], train_data["actions"], train_data["shaped"],
        pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
        valid=train_data["valid"], seed=seed, history=hist,
        log_every=0, **cfg)
    t_train = time.time() - t0
    t1 = time.time()
    eval_reg = SADLRegularizer(SIGReg(model.latent_dim, m=128, seed=0))
    enc, _ = s1.encoder_diagnostics(model, heldout, eval_reg)
    value_head, value_info = s1.build_snake_latent_value(model, train_data)
    pred = s1.prediction_diagnostics(model, train_data, heldout, value_head)
    probes = s1.linear_probes(model, train_data, heldout)
    t_eval = time.time() - t1
    hsum = s1.history_summary(hist)
    metrics = {}
    metrics.update(enc)
    metrics.update(pred)
    metrics.update(probes)
    metrics["value_real_corr"] = pred["value_real_corr"]
    metrics["value_imag1_corr"] = pred["value_imag1_corr"]
    metrics["train_bridge_active_fraction"] = hsum[
        "bridge_active_fraction"]
    metrics["train_sadl_gap_max"] = hsum.get("max_sadl_gap", 0.0)
    metrics["train_q_final"] = hsum.get("final_q", 0.0)
    metrics["train_k_final"] = hsum.get("final_k", 0.0)
    metrics["train_k_exc_final"] = hsum.get("final_k_exc", 0.0)
    metrics["train_uses_excitation_given_active"] = hsum[
        "uses_excitation_given_active"]
    t_plan = 0.0
    if with_planning:
        t2 = time.time()
        planners, _ = s1.evaluate_all_planners_snake(model, value_head)
        metrics["planning_apples_per_episode"] = planners[
            "latent_value_cem"]["apples_per_episode"]
        metrics["planning_success_rate"] = planners[
            "latent_value_cem"]["success_rate"]
        metrics["planning_death_rate"] = planners[
            "latent_value_cem"]["death_rate"]
        t_plan = time.time() - t2
    flat_keys = [
        "pred_norm_mse", "pred_mse_1step", "copy_latent_mse_1step",
        "action_explained_latent_variance_fraction",
        "h_effective_rank", "z_effective_rank", "q", "k_exc", "q_reg",
        "q_exc", "bridge_active", "sadl_gap", "sadl_loss",
        "train_bridge_active_fraction", "train_sadl_gap_max",
        "train_q_final", "train_k_final",
        "probe_h_direction_r2", "probe_h_head_row_r2",
        "probe_h_nearest_apple_row_r2", "value_real_corr",
        "value_imag1_corr",
    ]
    if with_planning:
        flat_keys += ["planning_apples_per_episode", "planning_success_rate",
                      "planning_death_rate"]
    flat = {k: float(metrics.get(k, float("nan"))) for k in flat_keys}
    return {
        "name": name,
        "overrides": overrides,
        "data_overrides": data_overrides,
        "seed": seed,
        "seconds": {"train": t_train, "eval": t_eval, "plan": t_plan},
        "history_summary": hsum,
        "metrics": metrics,
        "flat": flat,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--arms", default=None)
    parser.add_argument("--seed", type=int, default=201)
    parser.add_argument("--planning", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    if os.path.exists(out) and not args.overwrite:
        raise SystemExit(f"refusing to overwrite {out} without --overwrite")
    names = (list(ARMS) if not args.arms
             else [a.strip() for a in args.arms.split(",") if a.strip()])
    results = []
    for name in names:
        r = run_arm(name, ARMS[name], seed=args.seed,
                    with_planning=args.planning)
        results.append(r)
        f = r["flat"]
        print(f"[arms] {name} seed={args.seed} "
              f"pred_norm={f['pred_norm_mse']:.4f} "
              f"h_rank={f['h_effective_rank']:.2f} z_rank={f['z_effective_rank']:.2f} "
              f"q={f['q']:.4f} k={f['k_exc']:.4f} "
              f"bridge_tr={f['train_bridge_active_fraction']:.3f} "
              f"gap_max={f['train_sadl_gap_max']:.4f} "
              f"dir_r2={f['probe_h_direction_r2']:.3f} "
              f"act_var={f['action_explained_latent_variance_fraction']:.4f} "
              f"val_corr={f['value_real_corr']:.3f} "
              f"({r['seconds']['train']:.1f}+{r['seconds']['eval']:.1f}s)",
              flush=True)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump({"seed": args.seed, "results": results}, fh, indent=1)


if __name__ == "__main__":
    main()
