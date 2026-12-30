"""Pre-registered Snake Stage 3: SADL downstream effect across configurations.

Question: across a broad slate of Snake JEPA configurations (predictor /
budget / capacity / latent / data / environment variants), does adding SADL
(0.01) to a bridge-open SIGReg 0.1 control stably improve the downstream
latent-planning task (``planning_apples_per_episode``)?

Design (see ``experiments/snake_sadl_stage3/protocol.md``):
  * 18 configurations fixed a priori (the complete exploratory pilot slate
    from ``examples/snake_config_screen.py``).
  * Each configuration has two paired arms: ``control`` (configured
    ``train_on_data`` kwargs with ``sigreg_weight=0.1``) and ``sadl``
    (same + SADL 0.01).  Only SADL differs between paired arms.
  * Fresh formal seeds 411-415 (healthcheck on seed 411, also in formal).
  * Primary downstream metric per configuration: paired gate on
    ``planning_apples_per_episode`` (higher is better), seeds 411-415.

The runner only trains/evaluates and writes a fragment JSON.  Summary,
paired gates, verdict and healthcheck parity are computed by
``experiments/snake_sadl_stage3/make_summary.py``.  Run with single-thread
BLAS (``OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1``); on
this host multi-threaded OpenBLAS slows down ~100x after ~400 steps.

Run a fragment::

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python examples/snake_sadl_stage3.py --seeds 411 \
        --out experiments/snake_sadl_stage3/parts/seed411.json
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

STAGE = "snake_sadl_stage3"

# Base training config for both arms; SIGReg 0.1 opens the SADL bridge on
# Snake (Stage 2: 82.3% training bridge-active steps, 10/10 eval seeds).
BASE_TRAIN_CONFIG = dict(s1.TRAIN_CONFIG)
BASE_TRAIN_CONFIG["sigreg_weight"] = 0.1

SADL = {
    "sadl_weight": 0.01,
    "sadl_ridge": 1e-3,
    "sadl_snr": 9.0,
    "sadl_demand_alpha": 0.5,
    "sadl_eps": 1e-6,
}

# Fixed config slate (all 18 exploratory-pilot configurations, no selection
# after pilot results).  "train" overrides BASE_TRAIN_CONFIG; "data"
# overrides DATA_CONFIG for dataset generation and planning episodes.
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
CONFIG_ORDER = list(CONFIGS)
ARMS = ("control", "sadl")

FORMAL_SEEDS = [411, 412, 413, 414, 415]
HEALTHCHECK_SEED = 411
HEALTHCHECK_CONFIGS = [
    "default_600", "default_2000", "env_grid16",
    "expanded_residual_action_aux_600",
]

PRIMARY_METRIC = "planning_apples_per_episode"

# Registered code files hashed in protocol.md and checked by tests.
REGISTERED_FILES = [
    "tiny_jepa/_snake.py",
    "tiny_jepa/train.py",
    "tiny_jepa/envs.py",
    "tiny_jepa/__init__.py",
    "examples/snake_sadl_compare.py",
    "examples/snake_sadl_stage3.py",
    "tests/test_snake.py",
]

# Metric list (direction: True = higher is better).
METRIC_DIRECTIONS = {
    "planning_apples_per_episode": True,
    "planning_success_rate": True,
    "planning_death_rate": False,
    "random_apples_per_episode": True,
    "greedy_apples_per_episode": True,
    "pred_norm_mse": False,
    "pred_mse_1step": False,
    "copy_latent_mse_1step": False,
    "pellet_err_px": False,
    "agent_err_px": False,
    "reward_mse": False,
    "reward_corr": True,
    "action_explained_latent_variance_fraction": True,
    "predictor_action_to_state_variance_ratio": True,
    "value_real_corr": True,
    "value_imag1_corr": True,
    "h_effective_rank": True,
    "z_effective_rank": True,
    "h_top_eigen_share": False,
    "h_centered_energy_fraction": True,
    "z_centered_energy_fraction": True,
    "q": True,
    "k_exc": True,
    "k_tr": True,
    "sadl_gap": False,
    "sadl_loss": False,
    "train_bridge_active_fraction": True,
    "train_sadl_gap_max": True,
    "probe_h_head_row_r2": True,
    "probe_h_head_col_r2": True,
    "probe_h_direction_r2": True,
    "probe_h_length_r2": True,
    "probe_h_nearest_apple_row_r2": True,
    "probe_h_nearest_apple_col_r2": True,
    "probe_h_apples_left_r2": True,
}

HISTORY_SCALAR_KEYS = [
    "loss", "pred", "rew", "dec", "var", "pel", "agt", "sig", "roll",
    "sadl", "sadl_gap", "bridge_active", "q", "k", "k_exc", "k_tr",
    "q_exc", "q_reg", "sadl_uses_excitation",
]


def merged_data_config(data_overrides):
    cfg = dict(s1.DATA_CONFIG)
    if data_overrides:
        cfg.update(data_overrides)
    return cfg


def resolved_train_config(name, arm):
    if name not in CONFIGS:
        raise ValueError(f"unknown config {name!r}")
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    cfg = dict(BASE_TRAIN_CONFIG)
    cfg.update(CONFIGS[name].get("train", {}))
    if arm == "sadl":
        cfg.update(SADL)
    return cfg


def evaluate_planners(model, value_head, data_cfg, plan_cfg=None):
    """Same planners as s1.evaluate_all_planners_snake, explicitly on
    ``data_cfg``'s grid / n_apples.

    The frozen s1 helper binds grid/n_apples default arguments at function
    definition time (DATA_CONFIG at import), so it only evaluates the
    default grid=8/n_apples=5 environment; here environment variants pass
    their own grid and n_apples to both CEM and random planners and to the
    privileged greedy reference.
    """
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
    info = {
        "budget": {
            "horizon": cfg["horizon"], "n_samples": cfg["n_samples"],
            "n_elite": cfg["n_elite"], "n_iters": cfg["n_iters"],
            "episodes": ep, "ep_len": ep_len, "plan_seed": pseed,
            "grid": grid, "n_apples": n_apples,
        },
        "strict_view": "latent_value_cem sees only encode + pred",
    }
    return planners, info


def run_one(seed, name, arm):
    spec = CONFIGS[name]
    data_cfg = merged_data_config(spec.get("data"))
    train_kwargs = resolved_train_config(name, arm)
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
        **train_kwargs)
    train_seconds = time.time() - t0
    t1 = time.time()
    eval_reg = SADLRegularizer(SIGReg(model.latent_dim, m=128, seed=0))
    enc, _ = s1.encoder_diagnostics(model, heldout, eval_reg)
    value_head, value_info = s1.build_snake_latent_value(model, train_data)
    pred = s1.prediction_diagnostics(model, train_data, heldout, value_head)
    probes = s1.linear_probes(model, train_data, heldout)
    eval_seconds = time.time() - t1
    t2 = time.time()
    planners, plan_info = evaluate_planners(model, value_head, data_cfg)
    plan_seconds = time.time() - t2
    hsum = s1.history_summary(hist)
    metrics = {}
    metrics.update(enc)
    metrics.update(pred)
    metrics.update(probes)
    metrics["value_final_mse"] = float(value_info["final_mse"])
    metrics["value_initial_mse"] = float(value_info["initial_mse"])
    metrics["planning_apples_per_episode"] = planners[
        "latent_value_cem"]["apples_per_episode"]
    metrics["planning_success_rate"] = planners[
        "latent_value_cem"]["success_rate"]
    metrics["planning_death_rate"] = planners[
        "latent_value_cem"]["death_rate"]
    metrics["planning_mean_steps"] = planners[
        "latent_value_cem"]["mean_steps"]
    metrics["random_apples_per_episode"] = planners[
        "random"]["apples_per_episode"]
    metrics["random_success_rate"] = planners["random"]["success_rate"]
    metrics["random_death_rate"] = planners["random"]["death_rate"]
    metrics["greedy_apples_per_episode"] = planners[
        "greedy_reference"]["apples_per_episode"]
    metrics["greedy_success_rate"] = planners[
        "greedy_reference"]["success_rate"]
    metrics["train_bridge_active_fraction"] = hsum[
        "bridge_active_fraction"]
    metrics["train_sadl_gap_max"] = hsum.get("max_sadl_gap", 0.0)
    metrics["train_q_final"] = hsum.get("final_q", 0.0)
    metrics["train_k_final"] = hsum.get("final_k", 0.0)
    metrics["train_k_exc_final"] = hsum.get("final_k_exc", 0.0)
    metrics["train_k_tr_final"] = hsum.get("final_k_tr", 0.0)
    metrics["train_uses_excitation_given_active"] = hsum[
        "uses_excitation_given_active"]
    data_stats = s1.dataset_stats(train_data)
    return {
        "seed": int(seed),
        "config": name,
        "arm": arm,
        "train_overrides": dict(spec.get("train", {})),
        "data_overrides": dict(spec.get("data", {})),
        "data_config": data_cfg,
        "train_kwargs": train_kwargs,
        "data_stats": data_stats,
        "train_seconds": float(train_seconds),
        "eval_seconds": float(eval_seconds),
        "plan_seconds": float(plan_seconds),
        "total_seconds": float(train_seconds + eval_seconds + plan_seconds),
        "history_rows": len(hist),
        "history_summary": hsum,
        "encoder_diag": enc,
        "prediction_diag": pred,
        "probes": probes,
        "value_head": value_info,
        "planning": planners,
        "planning_info": plan_info,
        "metrics": metrics,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", default=",".join(str(s) for s in FORMAL_SEEDS))
    parser.add_argument("--configs", default=None,
                        help="comma-separated config names (default all)")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    if os.path.exists(out) and not args.overwrite:
        raise SystemExit(f"refusing to overwrite {out} without --overwrite")
    names = (list(CONFIG_ORDER) if not args.configs
             else [x.strip() for x in args.configs.split(",") if x.strip()])
    for n in names:
        if n not in CONFIGS:
            raise SystemExit(f"unknown config {n!r}")
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"unknown arm {a!r}")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    results = []
    t_start = time.time()
    for seed in seeds:
        for name in names:
            for arm in arms:
                r = run_one(seed, name, arm)
                results.append(r)
                m = r["metrics"]
                print(f"[s3] {name:36s} {arm:7s} seed={seed} "
                      f"pn={m['pred_norm_mse']:.4f} "
                      f"pm={m['pred_mse_1step']:.4f} "
                      f"h={m['h_effective_rank']:.2f} "
                      f"br={m['train_bridge_active_fraction']:.2f} "
                      f"plan={m['planning_apples_per_episode']:.3f} "
                      f"rand={m['random_apples_per_episode']:.3f} "
                      f"val={m['value_real_corr']:.3f} "
                      f"({r['train_seconds']:.1f}+{r['eval_seconds']:.1f}"
                      f"+{r['plan_seconds']:.1f}s)", flush=True)
                with open(out, "w", encoding="utf-8") as fh:
                    json.dump({
                        "stage": STAGE, "seeds": seeds,
                        "configs": names, "arms": arms,
                        "base_train_config": BASE_TRAIN_CONFIG,
                        "sadl": SADL,
                        "elapsed_seconds": time.time() - t_start,
                        "runs": results,
                    }, fh, indent=1)


if __name__ == "__main__":
    main()
