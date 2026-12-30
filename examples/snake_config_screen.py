"""Exploratory multi-configuration Snake screen of SADL downstream effect.

Not pre-registered (exploration only).  For each configuration (predictor /
budget / capacity / data or environment variant) runs a bridge-open control
(SIGReg 0.1) and the same configuration plus SADL (0.01).  Reuses the frozen
Stage 1 diagnostics from ``snake_sadl_compare.py``.

Run::

    python examples/snake_config_screen.py --out \
        experiments/snake_sadl_explore/config_screen_seed201.json --seeds 201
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
from tiny_jepa._snake import SnakeWorld, greedy_action  # noqa: E402
from tiny_jepa.planning_latent import plan_latent_cem  # noqa: E402
from tiny_jepa.sigreg import SIGReg  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

SADL = {
    "sadl_weight": 0.01,
    "sadl_ridge": 1e-3,
    "sadl_snr": 9.0,
    "sadl_demand_alpha": 0.5,
    "sadl_eps": 1e-6,
}

# name -> {"train": overrides on TRAIN_CONFIG (+ sigreg_weight=0.1 base),
#          "data": overrides on DATA_CONFIG}
CONFIGS = {
    "default_600": {},
    "default_2000": {"train": {"steps": 2000}},
    "residual_600": {"train": {"pred_residual": True}},
    "residual_2000": {"train": {"pred_residual": True, "steps": 2000}},
    "action_aux_600": {"train": {"action_aux": True}},
    "action_aux_trans_600": {
        "train": {"action_aux": True,
                  "action_aux_site": "encoder_transition"}},
    "expanded_residual_action_aux_600": {
        "train": {"capacity": "expanded", "pred_residual": True,
                  "action_aux": True}},
    "expanded_residual_action_aux_2000": {
        "train": {"capacity": "expanded", "pred_residual": True,
                  "action_aux": True, "steps": 2000}},
    "action_bias_residual_600": {
        "train": {"pred_residual": True, "action_bias": True}},
    "rollout2_600": {"train": {"rollout_steps": 2}},
    "online_target_600": {"train": {"pred_target": "online_stop_grad"}},
    "latent64_600": {"train": {"latent_dim": 64}},
    "env_grid4": {"data": {"grid": 4}},
    "env_grid16": {"data": {"grid": 16}},
    "env_apples3": {"data": {"n_apples": 3}},
    "env_apples8": {"data": {"n_apples": 8}},
    "env_greedy0p5": {"data": {"greedy_prob": 0.5}},
    "data_episodes256": {"data": {"train_episodes": 256}},
}


def _merged_data(data_overrides):
    cfg = dict(s1.DATA_CONFIG)
    if data_overrides:
        cfg.update(data_overrides)
    return cfg


def evaluate_planners(model, value_head, data_cfg, plan_cfg=None):
    """Same planners as s1.evaluate_all_planners_snake, but explicitly on
    ``data_cfg``'s grid / n_apples (the frozen s1 helper binds default
    arguments at definition time, so it only accepts grid=8/n_apples=5)."""
    cfg = dict(s1.PLAN_CONFIG if plan_cfg is None else plan_cfg)
    ep, ep_len, pseed = cfg["n_episodes"], cfg["ep_len"], cfg["plan_seed"]
    grid, n_apples = data_cfg["grid"], data_cfg["n_apples"]
    view = s1.lpe._PlanningModelView(model, allow_reward=False)

    def make_cem(ep_i):
        def fn(frame, step):
            return plan_latent_cem(
                view, frame, value_head=value_head,
                horizon=cfg["horizon"], n_samples=cfg["n_samples"],
                n_elite=cfg["n_elite"], n_iters=cfg["n_iters"],
                value_score_mode="sum", gamma=cfg["gamma"],
                seed=s1._decision_seed(pseed, ep_i, step))
        return fn

    def make_random(ep_i):
        rng = np.random.default_rng(int(pseed) * 100000 + ep_i)
        return lambda frame, step: int(rng.integers(s1.N_ACTIONS))

    planners = {
        "latent_value_cem": s1.evaluate_policy_snake(
            make_cem, ep, ep_len, pseed, grid=grid, n_apples=n_apples),
        "random": s1.evaluate_policy_snake(
            make_random, ep, ep_len, pseed, grid=grid, n_apples=n_apples),
    }
    apples, steps, success, died = [], [], [], []
    for i in range(ep):
        world = SnakeWorld(seed=pseed + i, grid=grid, n_apples=n_apples)
        while not world.done and world.steps < ep_len:
            world.step(greedy_action(world))
        apples.append(int(world.apples_eaten))
        steps.append(int(world.steps))
        success.append(int(world.done_reason == "all_apples"))
        died.append(int(world.done_reason in ("wall", "self")))
    planners["greedy_reference"] = {
        "apples_per_episode": float(np.mean(apples)),
        "success_rate": float(np.mean(success)),
        "death_rate": float(np.mean(died)),
        "mean_steps": float(np.mean(steps)),
        "per_episode_apples": apples,
        "privileged": True,
    }
    return planners


def run_one(name, arm, seed, with_planning=True):
    spec = CONFIGS[name]
    train_ov = dict(spec.get("train", {}))
    data_ov = dict(spec.get("data", {}))
    data_cfg = _merged_data(data_ov)
    tr_cfg = dict(s1.TRAIN_CONFIG)
    tr_cfg["sigreg_weight"] = 0.1
    tr_cfg.update(train_ov)
    if arm == "control":
        pass
    elif arm == "sadl":
        tr_cfg.update(SADL)
    elif arm == "sadl_strong":
        tr_cfg.update(SADL)
        tr_cfg["sadl_weight"] = 0.1
    else:
        raise ValueError(arm)
    saved = dict(s1.DATA_CONFIG)
    s1.DATA_CONFIG.clear()
    s1.DATA_CONFIG.update(data_cfg)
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
        valid=train_data["valid"], seed=seed, history=hist, log_every=0,
        **tr_cfg)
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
    metrics["value_final_mse"] = float(value_info["final_mse"])
    metrics["train_bridge_active_fraction"] = hsum[
        "bridge_active_fraction"]
    metrics["train_sadl_gap_max"] = hsum.get("max_sadl_gap", 0.0)
    metrics["train_q_final"] = hsum.get("final_q", 0.0)
    metrics["train_k_exc_final"] = hsum.get("final_k_exc", 0.0)
    t_plan = 0.0
    if with_planning:
        t2 = time.time()
        planners = evaluate_planners(model, value_head, data_cfg)
        metrics["planning_apples_per_episode"] = planners[
            "latent_value_cem"]["apples_per_episode"]
        metrics["planning_success_rate"] = planners[
            "latent_value_cem"]["success_rate"]
        metrics["planning_death_rate"] = planners[
            "latent_value_cem"]["death_rate"]
        metrics["random_apples_per_episode"] = planners[
            "random"]["apples_per_episode"]
        metrics["greedy_apples_per_episode"] = planners[
            "greedy_reference"]["apples_per_episode"]
        t_plan = time.time() - t2
    flat_keys = [
        "pred_norm_mse", "pred_mse_1step", "copy_latent_mse_1step",
        "action_explained_latent_variance_fraction",
        "h_effective_rank", "z_effective_rank", "q", "k_exc",
        "train_bridge_active_fraction", "train_sadl_gap_max",
        "probe_h_direction_r2", "probe_h_head_row_r2",
        "probe_h_nearest_apple_col_r2", "value_real_corr",
        "value_imag1_corr", "planning_apples_per_episode",
        "planning_success_rate", "planning_death_rate",
        "random_apples_per_episode", "greedy_apples_per_episode",
    ]
    flat = {k: (float(metrics[k]) if k in metrics else float("nan"))
            for k in flat_keys}
    return {
        "config": name, "arm": arm, "seed": int(seed),
        "train_overrides": train_ov, "data_overrides": data_ov,
        "resolved_train_kwargs": tr_cfg,
        "seconds": {"train": t_train, "eval": t_eval, "plan": t_plan},
        "metrics": metrics, "flat": flat,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--configs", default=None,
                        help="comma-separated config names (default all)")
    parser.add_argument("--arms", default="control,sadl")
    parser.add_argument("--seeds", default="201")
    parser.add_argument("--no-planning", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    if os.path.exists(out) and not args.overwrite:
        raise SystemExit(f"refusing to overwrite {out} without --overwrite")
    names = (list(CONFIGS) if not args.configs
             else [x.strip() for x in args.configs.split(",") if x.strip()])
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    results = []
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for seed in seeds:
        for name in names:
            for arm in arms:
                r = run_one(name, arm, seed, with_planning=not args.no_planning)
                results.append(r)
                f = r["flat"]
                print(f"[cfg] {name:36s} {arm:6s} seed={seed} "
                      f"pn={f['pred_norm_mse']:.4f} pm={f['pred_mse_1step']:.4f} "
                      f"h={f['h_effective_rank']:.2f} "
                      f"br={f['train_bridge_active_fraction']:.2f} "
                      f"plan={f['planning_apples_per_episode']:.3f} "
                      f"rand={f['random_apples_per_episode']:.3f} "
                      f"val={f['value_real_corr']:.3f} "
                      f"({r['seconds']['train']:.1f}+{r['seconds']['eval']:.1f}"
                      f"+{r['seconds']['plan']:.1f}s)", flush=True)
                with open(out, "w", encoding="utf-8") as fh:
                    json.dump({"stage": "snake_config_screen_pilot",
                               "seeds": seeds, "results": results}, fh, indent=1)


if __name__ == "__main__":
    main()
