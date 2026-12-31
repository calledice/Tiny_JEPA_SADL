"""Retrain one seed-601 arm at the exact full-budget config and export assets.

Saves:
  artifacts/{arm}_seed601.npz          model checkpoint
  artifacts/{arm}_seed601.history.json full per-step training history
  artifacts/{arm}_seed601.eval.json    reproduction check against results.json
  artifacts/{arm}_seed601.clips.json   24 fixed-episode CEM replays

Use the same single-thread BLAS environment as the formal run.
"""
from __future__ import annotations

import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import snake_sadl_compare as s1  # noqa: E402
import snake_cnn_full as full  # noqa: E402
import snake_cnn_sadl_pilot as pilot  # noqa: E402
from tiny_jepa import SADLRegularizer  # noqa: E402
from tiny_jepa._snake import SnakeWorld  # noqa: E402
from tiny_jepa.planning_latent import plan_latent_cem  # noqa: E402
from tiny_jepa.sigreg import SIGReg  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

OUTDIR = os.path.join(ROOT, "experiments", "snake_cnn_full", "artifacts")
BUDGET_OVERRIDES = {
    "steps": 1200,
    "batch": 64,
    "lr": 1e-3,
    "lr_warmup": 120,
    "lr_schedule": "cosine",
}


def snapshot(world, action=None, reward=0.0):
    return {
        "body": [[int(r), int(c)] for r, c in world.body],
        "apples": [[int(r), int(c)] for r, c in world.apples],
        "dir": [int(world.direction[0]), int(world.direction[1])],
        "eaten": int(world.apples_eaten),
        "action": None if action is None else int(action),
        "reward": float(reward),
        "done": bool(world.done),
        "done_reason": world.done_reason,
    }


def record_episode(world, policy, ep_len):
    states = [snapshot(world)]
    actions = []
    frame = world.render()
    for step in range(ep_len):
        if world.done:
            break
        action = int(policy(frame, step))
        frame, reward = world.step(action)
        actions.append(action)
        states.append(snapshot(world, action, reward))
    return {
        "grid": int(world.grid),
        "n_apples": int(world.n_apples),
        "apples_eaten": int(world.apples_eaten),
        "steps": int(world.steps),
        "done_reason": world.done_reason,
        "success": bool(world.done_reason == "all_apples"),
        "death": bool(world.done_reason in ("wall", "self")),
        "actions": actions,
        "states": states,
    }


def build_model_clips(model, value_head, plan_cfg, n_episodes):
    pseed = int(plan_cfg["plan_seed"])
    ep_len = int(plan_cfg["ep_len"])
    view = s1.lpe._PlanningModelView(model, allow_reward=False)
    clips = []
    for ep_i in range(n_episodes):
        world = SnakeWorld(seed=pseed + ep_i, grid=s1.DATA_CONFIG["grid"],
                           n_apples=s1.DATA_CONFIG["n_apples"])

        def policy(frame, step, ep_i=ep_i):
            return plan_latent_cem(
                view, frame, value_head=value_head,
                horizon=plan_cfg["horizon"],
                n_samples=plan_cfg["n_samples"],
                n_elite=plan_cfg["n_elite"],
                n_iters=plan_cfg["n_iters"],
                value_score_mode="sum", gamma=plan_cfg["gamma"],
                seed=s1._decision_seed(pseed, ep_i, step))

        clips.append(record_episode(world, policy, ep_len))
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=full.ARM_ORDER)
    ap.add_argument("--seed", type=int, default=601)
    ap.add_argument("--outdir", default=OUTDIR)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    arm, seed = args.arm, int(args.seed)
    tag = f"{arm}_seed{seed}"

    t0 = time.time()
    train_data, heldout = s1.build_datasets()
    kwargs = dict(full.FULL_TRAIN_CONFIG)
    kwargs.update(BUDGET_OVERRIDES)
    kwargs.update(full.FULL_ARMS[arm])
    # Verify the exact config against the saved full-budget results.
    res_cfg = None
    try:
        _res = json.load(open(os.path.join(ROOT, "experiments", "snake_cnn_full",
                                           "results.json"), encoding="utf-8"))
        res_cfg = _res["train_config"]
        for k in ("steps", "batch", "lr", "lr_warmup", "lr_schedule"):
            if k in res_cfg and k in kwargs:
                assert kwargs[k] == res_cfg[k], (
                    f"config mismatch {k}: {kwargs[k]} != {res_cfg[k]}")
    except FileNotFoundError:
        pass
    hist = []
    model = train_on_data(
        train_data["frames"], train_data["actions"], train_data["shaped"],
        pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
        valid=train_data["valid"], seed=seed, history=hist, log_every=0,
        **kwargs)
    train_seconds = time.time() - t0
    ckpt = os.path.join(args.outdir, f"{tag}.npz")
    model.save(ckpt)
    with open(os.path.join(args.outdir, f"{tag}.history.json"), "w",
              encoding="utf-8") as fh:
        json.dump(full._jsonable(hist), fh, indent=1)
    print(f"[export] {tag} trained in {train_seconds:.1f}s; saved {ckpt}",
          flush=True)

    pilot.enable_chunked_encoding(model)
    eval_reg = SADLRegularizer(SIGReg(model.latent_dim, m=128, seed=0))
    enc, _ = s1.encoder_diagnostics(model, heldout, eval_reg)
    done_diag = pilot.done_head_diagnostics(model, heldout)
    value_head, value_info = s1.build_snake_latent_value(model, train_data)
    pred = s1.prediction_diagnostics(model, train_data, heldout, value_head)
    probes = s1.linear_probes(model, train_data, heldout)
    clips = build_model_clips(model, value_head, s1.PLAN_CONFIG,
                              int(s1.PLAN_CONFIG["n_episodes"]))
    per_ep = [c["apples_eaten"] for c in clips]
    plan_means = {
        "planning_apples_per_episode": float(np.mean(per_ep)),
        "planning_success_rate": float(np.mean([c["success"] for c in clips])),
        "planning_death_rate": float(np.mean([c["death"] for c in clips])),
        "planning_mean_steps": float(np.mean([c["steps"] for c in clips])),
    }
    with open(os.path.join(args.outdir, f"{tag}.clips.json"), "w",
              encoding="utf-8") as fh:
        json.dump(full._jsonable({
            "arm": arm, "seed": seed,
            "plan_config": s1.PLAN_CONFIG,
            "data_config": s1.DATA_CONFIG,
            "clips": clips,
        }), fh, indent=1)

    hist_summary = s1.history_summary(hist)
    metrics = dict(enc)
    metrics.update(done_diag)
    metrics.update(pred)
    metrics.update(probes)
    metrics.update(plan_means)
    metrics["value_final_mse"] = float(value_info["final_mse"])
    metrics["train_bridge_active_fraction"] = hist_summary[
        "bridge_active_fraction"]
    stored = None
    try:
        res = json.load(open(os.path.join(ROOT, "experiments", "snake_cnn_full",
                                          "results.json"), encoding="utf-8"))
        for run in res["arms"][arm]["runs"]:
            if int(run["seed"]) == seed:
                stored = run["metrics"]
                break
    except Exception:
        pass
    check_keys = [
        "pred_norm_mse", "pred_mse_1step", "copy_latent_mse_1step",
        "done_balanced_acc", "h_effective_rank", "z_effective_rank",
        "planning_apples_per_episode", "train_bridge_active_fraction",
        "value_final_mse",
    ]
    reproduction = {}
    if stored is not None:
        for k in check_keys:
            if k in metrics and k in stored:
                reproduction[k] = {
                    "new": float(metrics[k]),
                    "stored": float(stored[k]),
                    "abs_diff": abs(float(metrics[k]) - float(stored[k])),
                }
    with open(os.path.join(args.outdir, f"{tag}.eval.json"), "w",
              encoding="utf-8") as fh:
        json.dump(full._jsonable({
            "arm": arm, "seed": seed,
            "train_seconds": train_seconds,
            "value_info": value_info,
            "per_episode_apples": per_ep,
            "metrics": metrics,
            "reproduction": reproduction,
        }), fh, indent=1)
    print(f"[export] {tag} pred_norm={metrics['pred_norm_mse']:.4f} "
          f"done_bal={metrics['done_balanced_acc']:.4f} "
          f"plan={plan_means['planning_apples_per_episode']:.4f} "
          f"per_ep={per_ep} "
          f"repro_maxdiff="
          f"{max([v['abs_diff'] for v in reproduction.values()] or [0.0]):.3e} "
          f"total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
