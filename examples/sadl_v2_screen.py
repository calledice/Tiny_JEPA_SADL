"""Development screening for the v2 SADL insertion site (held-out seeds).

This is NOT the pre-registered test.  It compares candidate insertion sites
on screening seeds 100,101,102 (disjoint from the formal trial seeds 0..9) so
the formal paired gate is chosen before seeing formal-seed outcomes.

Run (pure numpy)::

    python examples/sadl_v2_screen.py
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

import latent_planning_eval as lpe  # noqa: E402
import sadl_trial_compare as stc  # noqa: E402
from tiny_jepa._orby import collect_episodes  # noqa: E402
from tiny_jepa.sadl import SADLRegularizer  # noqa: E402
from tiny_jepa.sigreg import NormalizedSIGReg  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

SITE_ARMS = {
    "baseline": {},
    "residual_only": {"pred_residual": True},
    "residual_pred_sigreg_residual": {
        "pred_residual": True,
        "pred_sigreg_weight": 0.03,
        "pred_sadl_site": "residual",
    },
    "residual_pred_sadl_latent": {
        "pred_residual": True,
        "pred_sigreg_weight": 0.03,
        "pred_sadl_weight": 0.01,
        "pred_sadl_site": "latent",
    },
    "residual_pred_sadl_residual": {
        "pred_residual": True,
        "pred_sigreg_weight": 0.03,
        "pred_sadl_weight": 0.01,
        "pred_sadl_site": "residual",
    },
    "residual_pred_sadl_residual_enc": {
        "pred_residual": True,
        "sigreg_weight": 0.03,
        "sadl_weight": 0.01,
        "pred_sigreg_weight": 0.03,
        "pred_sadl_weight": 0.01,
        "pred_sadl_site": "residual",
    },
}


def _residual_diag(model, heldout, pred_samples, pred_seed):
    if not getattr(model, "pred_residual", False):
        return {}
    rng = np.random.default_rng(pred_seed)
    n_ep, ep_len = heldout["actions"].shape
    ep_idx = rng.integers(n_ep, size=pred_samples)
    t_idx = rng.integers(ep_len, size=pred_samples)
    zt = model.encode_batch(heldout["frames"][ep_idx, t_idx])
    fa = heldout["actions"][ep_idx, t_idx]
    hp, delta, zp = model.predict_with_residual_batch(zt, fa)
    reg = NormalizedSIGReg(model.latent_dim, m=128, seed=0)
    dloss = reg.loss(delta)
    sadl = SADLRegularizer(reg, ridge=1e-3, snr=9.0, demand_alpha=0.5,
                           eps=1e-6)
    sloss, sdiag = sadl.loss(hp, delta)
    cos = np.sum(delta * zt, axis=1) / (
        np.linalg.norm(delta, axis=1) * np.linalg.norm(zt, axis=1) + 1e-9)
    return {
        "residual_rms": float(np.sqrt(np.mean(delta ** 2))),
        "latent_rms": float(np.sqrt(np.mean(zt ** 2))),
        "residual_latent_cosine": float(np.mean(cos)),
        "residual_norm_sigreg_loss": float(dloss),
        "residual_sadl_loss": float(sloss),
        "residual_bridge_active": float(sdiag["bridge_active"]),
    }


def run_arm(name, kwargs, seeds, train_data, heldout, args):
    runs = []
    for seed in seeds:
        t0 = time.time()
        hist = []
        model = train_on_data(
            train_data["frames"], train_data["actions"], train_data["shaped"],
            pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
            steps=args.steps, batch=args.batch, seed=seed, log_every=0,
            sigreg_m=128, history=hist, **kwargs)
        t_train = time.time() - t0
        value_head, v_info = lpe.build_latent_value(
            model, train_data, sigma=8.0, n_imagined=4000, steps=1500,
            batch=128, lr=1e-3, seed=0, hidden=64)
        diag = lpe.latent_geometry_diagnostics(
            model, train_data, heldout, value_head, pred_samples=1024,
            pred_seed=777, sigma=8.0)
        rep = stc._representation_diagnostics(model, heldout, 1024, 777)
        plan = stc._evaluate_planning(model, value_head, 24, 64, 9000)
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
            "z_effective_rank": float(rep["z_effective_rank"]),
            "pred_z_effective_rank": float(rep["pred_z_effective_rank"]),
            "pred_bridge_active": float(rep["pred_bridge_active"]),
        }
        metrics.update(_residual_diag(model, heldout, 1024, 777))
        print(
            f"  [{name}] seed {seed}: train={t_train:.1f}s "
            f"pred_norm={metrics['pred_norm_mse']:.4f} "
            f"pellets={metrics['latent_value_cem_pellets_per_episode']:.3f} "
            f"actfrac={metrics['action_explained_latent_variance_fraction']:.4f} "
            f"actvar={metrics['predictor_action_to_state_variance_ratio']:.4f} "
            f"v_imag={metrics['value_imag1_corr']:.3f} "
            f"pred_erank={metrics['pred_z_effective_rank']:.2f}",
            flush=True)
        runs.append({"seed": seed, "train_seconds": t_train,
                     "value_head_train": v_info,
                     "metrics": metrics,
                     "per_episode_pellets": plan["per_episode_pellets"]})
    return runs


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="experiments/sadl_trial_v2/screening.json")
    parser.add_argument("--seeds", default="100,101,102")
    parser.add_argument("--arms", default=",".join(SITE_ARMS))
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    train_data = collect_episodes(64, 32, seed=12345)
    heldout = collect_episodes(16, 32, seed=54321)
    result = {"note": "development screening on held-out seeds; not the "
                      "pre-registered test",
              "seeds": seeds, "steps": args.steps, "batch": args.batch,
              "arms": {}}
    for name in arms:
        print(f"=== {name}: {SITE_ARMS[name]} ===", flush=True)
        runs = run_arm(name, SITE_ARMS[name], seeds, train_data, heldout, args)
        result["arms"][name] = {
            "kwargs": SITE_ARMS[name],
            "runs": runs,
            "summary": stc._summary_numeric(runs),
        }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {args.out}")
    for name in arms:
        s = result["arms"][name]["summary"]
        print(f"[{name}] pred_norm={s['pred_norm_mse']['mean']:.4f} "
              f"pellets={s['latent_value_cem_pellets_per_episode']['mean']:.3f} "
              f"actfrac={s['action_explained_latent_variance_fraction']['mean']:.4f} "
              f"actvar={s['predictor_action_to_state_variance_ratio']['mean']:.4f} "
              f"v_imag={s['value_imag1_corr']['mean']:.3f} "
              f"pred_erank={s['pred_z_effective_rank']['mean']:.2f}")


if __name__ == "__main__":
    main()
