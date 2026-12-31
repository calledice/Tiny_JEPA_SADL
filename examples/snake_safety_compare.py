"""Snake explicit collision/death penalty planning comparison.

Motivation: the Stage 3 latent-CEM planner scored imagined futures only with
the learned nearness value V(z) (or its eat-aware reward + value variant).
Snake episodes end on wall/self collision, but the planner had no death term
and the strict view disabled the reward head, so colliding futures looked
just as good as survivable ones.

This runner keeps the Stage 3 ``default_600`` training setup (control =
SIGReg 0.1, sadl = + SADL 0.01) and adds an offline transition-level
collision risk head ``D(z_t, a_t) -> P(collision on this transition)``
(``tiny_jepa.safety.CollisionHead``) trained on encoder latents from the
training episodes (real transitions + imagined rollouts, valid mask only;
labels ``shaped < -0.5``).  At planning time the CEM score becomes

    base_score(seq) - lambda * sum_t gamma**t * S_{t-1} * p_t

with ``p_t = D(z_t, a_t)`` and ``S_{t-1} = prod_{s<t}(1 - p_s)``, the
discounted probability of a first collision within the horizon.

Planners compared on the fixed 24x32 Snake planning episodes (seeds
9000..9023, same as Stage 1/3):
  * value_only                       (Stage 3 baseline)
  * value_safety_<lambda>            (strict view + collision penalty)
  * value_reward                     (reward head allowed, beta=1.0)
  * value_reward_safety_<lambda>     (both)
  * random / greedy_reference

Run with single-thread BLAS from the repo root::

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python examples/snake_safety_compare.py --seeds 411 --arms control \
        --out experiments/snake_safety/pilot.json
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
import snake_sadl_compare as s1  # noqa: E402
import snake_sadl_stage3 as s3  # noqa: E402
from tiny_jepa._snake import N_ACTIONS, SnakeWorld, greedy_action  # noqa: E402
from tiny_jepa.model import one_hot  # noqa: E402
from tiny_jepa.planning_latent import plan_latent_cem  # noqa: E402
from tiny_jepa.safety import CollisionHead  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

STAGE = "snake_safety"
CONFIG_NAME = "default_600"
ARMS = ("control", "sadl")
FORMAL_SEEDS = [411, 412, 413, 414, 415]

SAFETY_CONFIG = {
    "hidden": 64,
    "steps": 1500,
    "batch": 128,
    "lr": 1e-3,
    "seed": 0,
    "pos_frac": 0.5,
    "n_imagined": 4000,
    "max_rollout": 5,
    "imagined_seed": 5,
    "death_threshold": -0.5,
}
LAMBDA_GRID = [0.25, 0.5, 1.0, 2.0, 5.0]
REWARD_VALUE_WEIGHT = 1.0


# --------------------------------------------------------------- collision head
def build_snake_collision_head(model, train_data, cfg=None):
    """Fit CollisionHead on train_data latents (valid transitions only).

    Real latents: encoder outputs of every valid transition start frame with
    its recorded action; label is ``shaped < death_threshold`` (the
    collision/death transition).  Imagined latents: roll the model's own
    predictor k=1..max_rollout steps from valid start states along the
    recorded actions and pair the imagined pre-action latent z_{t+k} with
    the recorded action a_{t+k} and the recorded death label at t+k (only
    windows whose k+1 transitions are all valid are used).
    """
    cfg = dict(SAFETY_CONFIG if cfg is None else cfg)
    thr = float(cfg["death_threshold"])
    vi, vt = s1.valid_transition_indices(train_data)
    z_real = model.encode_batch(
        train_data["frames"][vi, vt]).astype(np.float32)
    a_real = np.asarray(train_data["actions"][vi, vt], dtype=int)
    y_real = (np.asarray(train_data["shaped"][vi, vt]) < thr).astype(
        np.float32)
    z_list, a_list, y_list = [z_real], [a_real], [y_real]
    n_imagined = int(cfg["n_imagined"])
    z_im, a_im, y_im = [], [], []
    if n_imagined > 0:
        rng = np.random.default_rng(int(cfg["imagined_seed"]))
        valid = train_data["valid"]
        T = valid.shape[1]
        pos = np.full(train_data["frames"].shape[:2], -1, dtype=int)
        pos[vi, vt] = np.arange(len(vi))
        pred = model.nets["pred"]
        nA = model.n_actions
        for _ in range(n_imagined):
            j = int(rng.integers(len(vi)))
            ep, t = int(vi[j]), int(vt[j])
            k = int(rng.integers(1, int(cfg["max_rollout"]) + 1))
            if t + k >= T or not valid[ep, t:t + k + 1].all():
                continue
            z = z_real[pos[ep, t]]
            for step in range(k):
                z = pred.forward(np.concatenate(
                    [z, one_hot([train_data["actions"][ep, t + step]], nA)[0]]
                )[None])[0]
            z_im.append(z)
            a_im.append(int(train_data["actions"][ep, t + k]))
            y_im.append(float(train_data["shaped"][ep, t + k] < thr))
    if z_im:
        z_list.append(np.asarray(z_im, dtype=np.float32))
        a_list.append(np.asarray(a_im, dtype=int))
        y_list.append(np.asarray(y_im, dtype=np.float32))
    Z = np.concatenate(z_list, axis=0)
    A = np.concatenate(a_list, axis=0)
    Y = np.concatenate(y_list, axis=0)
    head = CollisionHead(latent_dim=model.latent_dim,
                         n_actions=model.n_actions,
                         hidden=cfg["hidden"], seed=cfg["seed"])
    head.fit(Z, A, Y, steps=cfg["steps"], batch=cfg["batch"], lr=cfg["lr"],
             seed=cfg["seed"], pos_frac=cfg["pos_frac"])
    info = {
        "n_real": int(len(y_real)),
        "n_positive_real": int(y_real.sum()),
        "n_imagined": int(len(y_im)),
        "n_positive_imagined": int(np.sum(y_im)) if y_im else 0,
        "n_total": int(len(Y)),
        "positive_fraction": float(Y.mean()),
        "steps": int(cfg["steps"]),
        "pos_frac": float(cfg["pos_frac"]),
        "initial_loss": (float(head.train_loss[0])
                         if head.train_loss else None),
        "final_loss": (float(head.train_loss[-1])
                       if head.train_loss else None),
    }
    return head, info


def roc_auc(y_true, score):
    """Rank-based AUROC with average ranks for ties (no sklearn)."""
    y = np.asarray(y_true, dtype=bool).ravel()
    s = np.asarray(score, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError("y_true and score shapes differ")
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


def _bce(y, p, eps=1e-7):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _risk_summary(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return {
        "n": int(len(y)),
        "base_rate": float(y.mean()) if len(y) else float("nan"),
        "mean_pred": float(p.mean()) if len(p) else float("nan"),
        "auc": roc_auc(y, p) if len(y) else float("nan"),
        "brier": float(np.mean((p - y) ** 2)) if len(y) else float("nan"),
        "bce": _bce(y, p) if len(y) else float("nan"),
    }


def _imagined_risk_samples(model, data, max_k=3, cfg=None):
    """Imagined pre-action latents paired with recorded actions/death labels.

    For k=1..max_k, valid windows t..t+k+1 (all transitions valid) roll the
    predictor k steps from z_t with recorded actions a_t..a_{t+k-1}; the
    resulting z_{t+k} is paired with a_{t+k} and death label at t+k.
    Returns dict k -> (z, a, y).
    """
    thr = float((SAFETY_CONFIG if cfg is None else cfg)["death_threshold"])
    vi, vt = s1.valid_transition_indices(data)
    z_vis = model.encode_batch(data["frames"][vi, vt]).astype(np.float32)
    pos = np.full(data["frames"].shape[:2], -1, dtype=int)
    pos[vi, vt] = np.arange(len(vi))
    valid = data["valid"]
    N, T = valid.shape
    nA = model.n_actions
    pred = model.nets["pred"]
    out = {k: ([], [], []) for k in range(1, max_k + 1)}
    for ep in range(N):
        for t in range(T):
            if pos[ep, t] < 0:
                continue
            z = z_vis[pos[ep, t]]
            for k in range(1, max_k + 1):
                if t + k + 1 > T or not valid[ep, t:t + k + 1].all():
                    break
                z = pred.forward(np.concatenate(
                    [z, one_hot([data["actions"][ep, t + k - 1]], nA)[0]]
                )[None])[0]
                out[k][0].append(z)
                out[k][1].append(int(data["actions"][ep, t + k]))
                out[k][2].append(float(data["shaped"][ep, t + k] < thr))
    return {k: (np.asarray(v[0], dtype=np.float32),
                np.asarray(v[1], dtype=int),
                np.asarray(v[2], dtype=np.float64))
            for k, v in out.items() if v[0]}


def collision_diagnostics(model, head, heldout):
    """Held-out discrimination of D on real and imagined transitions."""
    vi, vt = s1.valid_transition_indices(heldout)
    z = model.encode_batch(heldout["frames"][vi, vt]).astype(np.float32)
    a = heldout["actions"][vi, vt]
    y = (heldout["shaped"][vi, vt] < SAFETY_CONFIG["death_threshold"]).astype(
        np.float64)
    p = np.asarray(head.predict(z, a), dtype=np.float64)
    out = {"real": _risk_summary(y, p)}
    # wall vs self split on the held-out terminal transitions
    wall = (heldout["death_wall"][vi]
            if "death_wall" in heldout else None)
    if wall is not None:
        out["real_positive_wall_fraction"] = float(
            y[wall].sum() / max(1.0, y.sum()))
    im = _imagined_risk_samples(model, heldout, max_k=3)
    pooled = ([], [], [])
    for k, (zk, ak, yk) in im.items():
        pk = np.asarray(head.predict(zk, ak), dtype=np.float64)
        out[f"imag{k}"] = _risk_summary(yk, pk)
        pooled[0].append(pk)
        pooled[1].append(yk)
        pooled[2].append(np.full(len(yk), k))
    if pooled[0]:
        out["imag_pooled"] = _risk_summary(
            np.concatenate(pooled[1]), np.concatenate(pooled[0]))
    return out


# ------------------------------------------------------------------- planners
def _reference_planners(ep, ep_len, pseed, grid, n_apples):
    def make_random(ep_i):
        rng = np.random.default_rng(int(pseed) * 100000 + ep_i)
        return lambda frame, step: int(rng.integers(N_ACTIONS))

    out = {
        "random": s1.evaluate_policy_snake(
            make_random, ep, ep_len, pseed, grid=grid, n_apples=n_apples)}
    apples, steps, success, died = [], [], [], []
    for i in range(ep):
        world = SnakeWorld(seed=pseed + i, grid=grid, n_apples=n_apples)
        while not world.done and world.steps < ep_len:
            world.step(greedy_action(world))
        apples.append(int(world.apples_eaten))
        steps.append(int(world.steps))
        success.append(int(world.done_reason == "all_apples"))
        died.append(int(world.done_reason in ("wall", "self")))
    out["greedy_reference"] = {
        "apples_per_episode": float(np.mean(apples)),
        "success_rate": float(np.mean(success)),
        "death_rate": float(np.mean(died)),
        "mean_steps": float(np.mean(steps)),
        "per_episode_apples": apples,
        "privileged": True,
    }
    return out


def evaluate_planners(model, value_head, collision_head, plan_cfg=None,
                      lambdas=None):
    cfg = dict(s1.PLAN_CONFIG if plan_cfg is None else plan_cfg)
    lambdas = list(LAMBDA_GRID if lambdas is None else lambdas)
    ep, ep_len, pseed = cfg["n_episodes"], cfg["ep_len"], cfg["plan_seed"]
    grid, n_apples = s1.DATA_CONFIG["grid"], s1.DATA_CONFIG["n_apples"]
    view_strict = lpe._PlanningModelView(model, allow_reward=False)
    view_reward = lpe._PlanningModelView(model, allow_reward=True)

    def make_cem(view, use_reward=False, lam=None):
        def factory(ep_i):
            def fn(frame, step):
                kw = dict(
                    value_head=value_head, value_score_mode="sum",
                    gamma=cfg["gamma"], horizon=cfg["horizon"],
                    n_samples=cfg["n_samples"], n_elite=cfg["n_elite"],
                    n_iters=cfg["n_iters"],
                    seed=s1._decision_seed(pseed, ep_i, step))
                if use_reward:
                    kw.update(use_reward_head=True,
                              reward_value_weight=REWARD_VALUE_WEIGHT,
                              reward_score_mode="sum")
                if lam is not None:
                    kw.update(collision_head=collision_head,
                              collision_penalty=float(lam))
                return plan_latent_cem(view, frame, **kw)
            return fn
        return factory

    def run(factory):
        return s1.evaluate_policy_snake(
            factory, ep, ep_len, pseed, grid=grid, n_apples=n_apples)

    planners = {}
    planners["value_only"] = run(make_cem(view_strict))
    for lam in lambdas:
        planners[f"value_safety_{lam:g}"] = run(
            make_cem(view_strict, lam=lam))
    planners["value_reward"] = run(make_cem(view_reward, use_reward=True))
    for lam in lambdas:
        planners[f"value_reward_safety_{lam:g}"] = run(
            make_cem(view_reward, use_reward=True, lam=lam))
    planners.update(_reference_planners(ep, ep_len, pseed, grid, n_apples))
    info = {
        "budget": {
            "horizon": cfg["horizon"], "n_samples": cfg["n_samples"],
            "n_elite": cfg["n_elite"], "n_iters": cfg["n_iters"],
            "episodes": ep, "ep_len": ep_len, "plan_seed": pseed,
            "grid": grid, "n_apples": n_apples,
            "lambda_grid": [float(x) for x in lambdas],
            "reward_value_weight": REWARD_VALUE_WEIGHT,
        },
        "views": {
            "value_only": "strict encode+pred",
            "value_safety": "strict encode+pred + offline value & collision heads",
            "value_reward": "encode+pred+reward (allow_reward=True)",
            "value_reward_safety":
                "encode+pred+reward + offline value & collision heads",
        },
    }
    return planners, info


# ----------------------------------------------------------------------- runs
def run_one(seed, arm, lambdas=None):
    train_kwargs = s3.resolved_train_config(CONFIG_NAME, arm)
    train_data, heldout = s1.build_datasets()
    hist = []
    t0 = time.time()
    model = train_on_data(
        train_data["frames"], train_data["actions"], train_data["shaped"],
        pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
        valid=train_data["valid"], seed=seed, history=hist, log_every=0,
        **train_kwargs)
    train_seconds = time.time() - t0
    t1 = time.time()
    value_head, value_info = s1.build_snake_latent_value(model, train_data)
    collision_head, coll_info = build_snake_collision_head(model, train_data)
    coll_diag = collision_diagnostics(model, collision_head, heldout)
    t2 = time.time()
    planners, plan_info = evaluate_planners(
        model, value_head, collision_head, lambdas=lambdas)
    plan_seconds = time.time() - t2
    metrics = {}
    metrics["collision_real_base_rate"] = coll_diag["real"]["base_rate"]
    metrics["collision_real_mean_pred"] = coll_diag["real"]["mean_pred"]
    metrics["collision_real_auc"] = coll_diag["real"]["auc"]
    metrics["collision_real_brier"] = coll_diag["real"]["brier"]
    metrics["collision_real_bce"] = coll_diag["real"]["bce"]
    if "imag_pooled" in coll_diag:
        metrics["collision_imag_base_rate"] = \
            coll_diag["imag_pooled"]["base_rate"]
        metrics["collision_imag_mean_pred"] = \
            coll_diag["imag_pooled"]["mean_pred"]
        metrics["collision_imag_auc"] = coll_diag["imag_pooled"]["auc"]
        metrics["collision_imag_brier"] = coll_diag["imag_pooled"]["brier"]
    if "imag1" in coll_diag:
        metrics["collision_imag1_auc"] = coll_diag["imag1"]["auc"]
    for name, res in planners.items():
        metrics[f"planning_{name}_apples_per_episode"] = \
            res["apples_per_episode"]
        metrics[f"planning_{name}_success_rate"] = res["success_rate"]
        metrics[f"planning_{name}_death_rate"] = res["death_rate"]
        metrics[f"planning_{name}_mean_steps"] = res["mean_steps"]
    return {
        "seed": int(seed),
        "arm": arm,
        "config": CONFIG_NAME,
        "train_kwargs": train_kwargs,
        "data_stats": s1.dataset_stats(train_data),
        "train_seconds": float(train_seconds),
        "eval_seconds": float(t2 - t1),
        "plan_seconds": float(plan_seconds),
        "value_head": value_info,
        "collision_head": coll_info,
        "collision_diag": coll_diag,
        "planning": planners,
        "planning_info": plan_info,
        "metrics": metrics,
    }


def summarize_runs(runs):
    keys = sorted({k for r in runs for k in r["metrics"]})
    out = {}
    for key in keys:
        vals = [r["metrics"][key] for r in runs if key in r["metrics"]]
        arr = np.asarray(vals, dtype=np.float64)
        out[key] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "n": int(arr.size),
        }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", default=",".join(
        str(s) for s in FORMAL_SEEDS))
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--lambdas", default=",".join(
        f"{x:g}" for x in LAMBDA_GRID))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    if os.path.exists(out) and not args.overwrite:
        raise SystemExit(f"refusing to overwrite {out} without --overwrite")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"unknown arm {a!r}")
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    results = []
    t_start = time.time()
    for seed in seeds:
        for arm in arms:
            r = run_one(seed, arm, lambdas=lambdas)
            results.append(r)
            m = r["metrics"]
            print(f"[{STAGE}] {arm:7s} seed={seed} "
                  f"auc={m['collision_real_auc']:.3f} "
                  f"imag_auc={m.get('collision_imag_auc', float('nan')):.3f} "
                  f"val={m['planning_value_only_apples_per_episode']:.3f} "
                  f"(death={m['planning_value_only_death_rate']:.2f}) "
                  f"({r['train_seconds']:.1f}+{r['eval_seconds']:.1f}"
                  f"+{r['plan_seconds']:.1f}s)", flush=True)
            with open(out, "w", encoding="utf-8") as fh:
                json.dump({
                    "stage": STAGE, "config": CONFIG_NAME,
                    "seeds": seeds, "arms": arms,
                    "lambda_grid": lambdas,
                    "safety_config": SAFETY_CONFIG,
                    "value_config": s1.VALUE_CONFIG,
                    "plan_config": s1.PLAN_CONFIG,
                    "reward_value_weight": REWARD_VALUE_WEIGHT,
                    "elapsed_seconds": time.time() - t_start,
                    "runs": results,
                }, fh, indent=1)


if __name__ == "__main__":
    main()
