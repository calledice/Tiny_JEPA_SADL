"""Minimal reproducible comparison: baseline vs SIGReg vs SIGReg+SADL.

Trains the three arms on the same fixed OrbyWorld dataset (same seeds), then
evaluates each trained model on a held-out episode set:

* representation health: effective rank, top-eigenvalue share, centered
  energy fraction of H (encoder hidden activation) and Z (encoder output),
  plus SADL demand/supply diagnostics q, k and bridge activity;
* one-step latent prediction MSE on held-out transitions (predictor output
  vs the model's own encoder of the next frame) and head errors in pixels;
* greedy `model.plan` pellet collection over fixed evaluation episodes.

All metrics are deliberately reported with their evidence boundary: these are
small-scale (tiny-jepa default architecture, a few hundred steps, small batch)
single-dataset results, not a claim that SADL improves task performance.

The output JSON is consumed by ``examples/sadl_report.py``.  Run with only
numpy (the core package has no other dependency)::

    python examples/sadl_compare.py --out experiments/sadl_compare/results.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tiny_jepa import OrbyWorld, SADLRegularizer  # noqa: E402
from tiny_jepa._orby import collect_episodes  # noqa: E402
from tiny_jepa.model import one_hot  # noqa: E402
from tiny_jepa.sigreg import SIGReg  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

# Paper Table 7 configuration: lambda_D = 0.03, lambda_S = 0.01, gamma = 9,
# rho = 1e-3, eps = 1e-6, alpha = 0.5 (demand_alpha).
ARMS = {
    "baseline": {},
    "sigreg": {"sigreg_weight": 0.03},
    "sigreg_sadl": {
        "sigreg_weight": 0.03,
        "sadl_weight": 0.01,
        "sadl_ridge": 1e-3,
        "sadl_snr": 9.0,
        "sadl_demand_alpha": 0.5,
        "sadl_eps": 1e-6,
    },
}

# Metric directions used by the report ("up" = larger is better for the
# quantity's intended role, "down" = smaller is better, "context" = neutral).
METRIC_INFO = {
    "h_effective_rank": ("H effective rank", "up"),
    "z_effective_rank": ("Z effective rank", "up"),
    "h_top_eigen_share": ("H top eigen share", "down"),
    "z_top_eigen_share": ("Z top eigen share", "down"),
    "h_centered_energy_fraction": ("H centered energy fraction", "up"),
    "z_centered_energy_fraction": ("Z centered energy fraction", "up"),
    "q_reg": ("q_reg (output demand)", "up"),
    "q_exc": ("q_exc (attainable demand)", "up"),
    "q": ("q (demand)", "up"),
    "k_exc": ("k_exc (excitation supply)", "up"),
    "k_tr": ("k_tr (canonical supply)", "up"),
    "k": ("k (supply)", "up"),
    "bridge_active": ("bridge active at eval", "down"),
    "sadl_gap": ("SADL log-gap", "down"),
    "sadl_loss": ("SADL loss", "down"),
    "pred_mse": ("one-step latent pred MSE", "down"),
    "pellet_err_px": ("pellet head error (px)", "down"),
    "agent_err_px": ("agent head error (px)", "down"),
    "pellets_per_episode": ("pellets eaten / episode", "up"),
    "mean_distance_px": ("mean pellet distance (px)", "down"),
    "latent_std_mean": ("mean latent std (context)", "context"),
}


def _git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def evaluate_model(model, heldout, sadl_eval, pred_samples=1024,
                   pred_seed=777, plan_episodes=24, plan_ep_len=64,
                   plan_seed=9000):
    """Evaluate representation health, prediction errors and greedy planning."""
    frames = heldout["frames"]
    flat = frames.reshape(-1, frames.shape[-2], frames.shape[-1])
    h, z = model.encode_with_hidden_batch(flat)
    sadl_loss, diag = sadl_eval.loss(h, z)

    # Held-out one-step latent prediction error and auxiliary head errors.
    rng = np.random.default_rng(pred_seed)
    n_ep, ep_len = heldout["actions"].shape
    ep_idx = rng.integers(n_ep, size=pred_samples)
    t_idx = rng.integers(ep_len, size=pred_samples)
    ft = frames[ep_idx, t_idx]
    fn = frames[ep_idx, t_idx + 1]
    fa = heldout["actions"][ep_idx, t_idx]
    zt = model.encode_batch(ft)
    pred = model.nets["pred"].forward(
        np.concatenate([zt, one_hot(fa, model.n_actions)], axis=1))
    z_next = model.encode_batch(fn)
    pred_mse = float(np.mean((pred - z_next) ** 2))
    pellet_pred = model.nets["pellet"].forward(zt) * 32.0
    agent_pred = model.nets["agenth"].forward(zt) * 32.0
    pellet_err = float(np.mean(np.linalg.norm(
        pellet_pred - heldout["pellet"][ep_idx, t_idx], axis=1)))
    agent_err = float(np.mean(np.linalg.norm(
        agent_pred - heldout["agentxy"][ep_idx, t_idx], axis=1)))

    # Greedy planner: uses the learned pellet head (pellet_xy=None) and
    # proprioception only, matching TinyJEPA.plan's documented interface.
    pellets, mean_dists = [], []
    for i in range(plan_episodes):
        world = OrbyWorld(seed=plan_seed + i)
        frame = world.render()
        eaten, dist_sum = 0, 0.0
        for _ in range(plan_ep_len):
            action = model.plan(frame, world.agent)
            frame, reward = world.step(action)
            eaten += int(reward > 0.5)
            dist_sum += float(np.linalg.norm(world.agent - world.pellet))
        pellets.append(eaten)
        mean_dists.append(dist_sum / plan_ep_len)

    metrics = {
        "h_effective_rank": diag["h_effective_rank"],
        "z_effective_rank": diag["z_effective_rank"],
        "h_top_eigen_share": diag["h_top_eigen_share"],
        "z_top_eigen_share": diag["z_top_eigen_share"],
        "h_centered_energy_fraction": diag["h_centered_energy_fraction"],
        "z_centered_energy_fraction": diag["z_centered_energy_fraction"],
        "q_reg": diag["q_reg"],
        "q_exc": diag["q_exc"],
        "q": diag["q"],
        "k_exc": diag["k_exc"],
        "k_tr": diag["k_tr"],
        "k": diag["k"],
        "bridge_active": diag["bridge_active"],
        "sadl_gap": diag["sadl_gap"],
        "sadl_loss": float(sadl_loss),
        "active_supply": diag["active_supply"],
        "pred_mse": pred_mse,
        "pellet_err_px": pellet_err,
        "agent_err_px": agent_err,
        "pellets_per_episode": float(np.mean(pellets)),
        "mean_distance_px": float(np.mean(mean_dists)),
        "latent_std_mean": float(np.mean(z.std(axis=0))),
    }
    details = {
        "planning_per_episode": pellets,
        "planning_mean_distance_per_episode": mean_dists,
        "eval_frames": int(flat.shape[0]),
        "pred_samples": int(pred_samples),
        "plan_episodes": int(plan_episodes),
        "plan_ep_len": int(plan_ep_len),
    }
    return metrics, details


def summarize(runs):
    """Mean and sample standard deviation of each metric over seeds."""
    out = {}
    metrics = runs[0]["metrics"].keys()
    for key in metrics:
        values = [r["metrics"][key] for r in runs
                  if isinstance(r["metrics"][key], (int, float))]
        if not values:
            out[key] = {"mean": runs[0]["metrics"][key], "std": None,
                        "n": 0}
            continue
        arr = np.asarray(values, dtype=np.float64)
        out[key] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "n": int(len(arr)),
        }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="experiments/sadl_compare/results.json")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seeds", default="0,1,2,3")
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
    args = parser.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    print(f"collecting training data: {args.train_episodes} episodes x "
          f"{args.train_ep_len} steps (seed {args.train_seed})")
    train_data = collect_episodes(
        args.train_episodes, args.train_ep_len, seed=args.train_seed)
    heldout = collect_episodes(
        args.eval_episodes, args.eval_ep_len, seed=args.eval_seed)
    # Same demand regularizer as training (SIGReg m=128, seed=0) for all arms.
    sadl_eval = SADLRegularizer(SIGReg(32, m=args.sigreg_m, seed=0))

    result = {
        "experiment": "tiny-jepa baseline / SIGReg / SIGReg+SADL comparison",
        "config": {
            "steps": args.steps,
            "batch": args.batch,
            "seeds": seeds,
            "lr": 3e-4,
            "optimizer": "Adam (train.py default)",
            "architecture": "TinyJEPA default (enc 1024-128-64-32)",
            "arms": ARMS,
            "sigreg_m": args.sigreg_m,
            "train_data": {
                "episodes": args.train_episodes,
                "ep_len": args.train_ep_len,
                "seed": args.train_seed,
                "transitions": int(train_data["actions"].size),
                "eat_fraction": float(
                    (train_data["rewards"] > 0.5).mean()),
            },
            "heldout_data": {
                "episodes": args.eval_episodes,
                "ep_len": args.eval_ep_len,
                "seed": args.eval_seed,
            },
            "eval_protocol": {
                "representation_frames": int(
                    heldout["frames"].shape[0] * heldout["frames"].shape[1]),
                "pred_samples": args.pred_samples,
                "pred_seed": args.pred_seed,
                "plan_episodes": args.plan_episodes,
                "plan_ep_len": args.plan_ep_len,
                "plan_seed": args.plan_seed,
            },
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "git_commit": _git_commit(),
        },
        "metric_info": {k: list(v) for k, v in METRIC_INFO.items()},
        "arms": {},
    }

    for arm, kwargs in ARMS.items():
        print(f"=== arm {arm}: {kwargs} ===")
        runs = []
        for seed in seeds:
            history = []
            t0 = time.time()
            model = train_on_data(
                train_data["frames"], train_data["actions"],
                train_data["shaped"],
                pellet_xy=train_data["pellet"],
                agent_xy=train_data["agentxy"],
                steps=args.steps, batch=args.batch, seed=seed,
                log_every=0, history=history,
                sigreg_m=args.sigreg_m, **kwargs)
            train_seconds = time.time() - t0
            metrics, details = evaluate_model(
                model, heldout, sadl_eval,
                pred_samples=args.pred_samples, pred_seed=args.pred_seed,
                plan_episodes=args.plan_episodes,
                plan_ep_len=args.plan_ep_len, plan_seed=args.plan_seed)
            train_activity = {}
            if "bridge_active" in history[0]:
                train_activity = {
                    "bridge_active_fraction": float(np.mean(
                        [h["bridge_active"] for h in history])),
                    "bridge_active_last100": float(np.mean(
                        [h["bridge_active"] for h in history[-100:]])),
                    "excitation_active_fraction": float(np.mean(
                        [h["sadl_uses_excitation"] for h in history])),
                    "sadl_loss_mean": float(np.mean(
                        [h["sadl"] for h in history])),
                    "sadl_loss_last100": float(np.mean(
                        [h["sadl"] for h in history[-100:]])),
                }
            print(f"  seed {seed}: {train_seconds:.1f}s "
                  f"H_er={metrics['h_effective_rank']:.2f} "
                  f"Z_er={metrics['z_effective_rank']:.2f} "
                  f"q={metrics['q']:.3f} k={metrics['k']:.3f} "
                  f"pred_mse={metrics['pred_mse']:.4f} "
                  f"pellets={metrics['pellets_per_episode']:.2f}")
            runs.append({
                "seed": seed,
                "train_seconds": train_seconds,
                "train_activity": train_activity,
                "metrics": metrics,
                "details": details,
                "history": history,
            })
        result["arms"][arm] = {
            "config": {"sigreg_weight": kwargs.get("sigreg_weight", 0.0),
                       "sadl_weight": kwargs.get("sadl_weight", 0.0),
                       "train_kwargs": kwargs},
            "runs": runs,
            "summary": summarize(runs),
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
