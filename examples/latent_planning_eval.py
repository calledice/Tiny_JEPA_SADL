"""Reproducible evaluation: pure latent-space planner vs legacy greedy.

The legacy ``TinyJEPA.plan`` baseline is privileged: it adds a built-in
action-delta table to proprioception and the learned pellet position.  It is
kept here only as a reference upper baseline.  The new
``tiny_jepa.planning_latent.plan_latent_cem`` planner selects actions using
only the encoded current frame and the model's learned latent predictor:
candidate action sequences are rolled out in latent space and scored with a
learned latent value V(z) (trained offline on latents; see LatentValue),
never with pixel coordinates or perception heads.

Protocol is aligned with ``examples/sadl_compare.py``: same OrbyWorld data
seeds, same 600-step training config, same three arms (baseline / SIGReg /
SIGReg+SADL), same fixed planning episodes (seeds 9000..9023, 64 steps).
Every planner runs under the same candidate budget per decision and the same
action budget (24 x 64).

Run (pure numpy)::

    python examples/latent_planning_eval.py \
        --out experiments/latent_planning/results.json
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

from tiny_jepa import OrbyWorld  # noqa: E402
from tiny_jepa._orby import collect_episodes  # noqa: E402
from tiny_jepa.model import one_hot  # noqa: E402
from tiny_jepa.planning_latent import (  # noqa: E402
    LatentValue,
    plan_latent_cem,
)
from tiny_jepa.train import train_on_data  # noqa: E402

# Same arms as examples/sadl_compare.py (paper Table 7 config).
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

PLANNER_NAMES = [
    "legacy_greedy",
    "random",
    "latent_value_cem",
    "latent_reward_cem",
    "ablation_action_blind",
    "ablation_action_permuted",
    "ablation_untrained_value",
    "ablation_value_input_permuted",
    "ablation_horizon_1",
]

PLANNER_INFO = {
    "legacy_greedy": {
        "uses_forbidden_shortcuts": True,
        "description": "TinyJEPA.plan(frame, agent_xy): hand-coded action "
                       "deltas + proprioception + learned pellet head. "
                       "Reference baseline only, not a latent planner.",
    },
    "random": {
        "uses_forbidden_shortcuts": False,
        "description": "Uniform random action, fixed per-episode RNG seed.",
    },
    "latent_value_cem": {
        "uses_forbidden_shortcuts": False,
        "description": "CEM over candidate action sequences; imagined futures "
                       "roll through the learned predictor and are scored by "
                       "a learned latent value V(z) (sum along horizon).",
    },
    "latent_reward_cem": {
        "uses_forbidden_shortcuts": False,
        "description": "CEM over imagined futures scored by the model's own "
                       "reward head r(z_t,a_t) on pre-action latents z_t "
                       "(z_0=enc(frame); t>=1 previous imagined latent), "
                       "gamma=0.97.",
    },
    "ablation_action_blind": {
        "uses_forbidden_shortcuts": False,
        "description": "Same as latent_value_cem, but predictor action "
                       "channels are zeroed so all candidate futures are "
                       "identical (no action-conditioned latent dynamics).",
    },
    "ablation_action_permuted": {
        "uses_forbidden_shortcuts": False,
        "description": "Same as latent_value_cem, but the predictor's action "
                       "channels are cyclically permuted (wrong action "
                       "semantics); isolates learned action geometry.",
    },
    "ablation_untrained_value": {
        "uses_forbidden_shortcuts": False,
        "description": "Same as latent_value_cem, but V is an untrained "
                       "randomly initialized LatentValue (no supervision).",
    },
    "ablation_value_input_permuted": {
        "uses_forbidden_shortcuts": False,
        "description": "Same as latent_value_cem, but V sees latent "
                       "coordinates permuted (breaks learned latent geometry "
                       "of the value readout).",
    },
    "ablation_horizon_1": {
        "uses_forbidden_shortcuts": False,
        "description": "Same as latent_value_cem with horizon=1 (no multi-"
                       "step imagined future; candidate budget otherwise "
                       "unchanged).",
    },
}


def _git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


class _ActionChannelAdapter:
    """Wraps an MLP whose input is [latent | one_hot(action)]."""

    def __init__(self, base, n_actions, mode="identity", perm=None):
        self.base = base
        self.n_actions = int(n_actions)
        self.mode = mode
        self.perm = None if perm is None else np.asarray(perm, dtype=int)

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        nA = self.n_actions
        z = x[:, :-nA]
        a = x[:, -nA:]
        if self.mode == "blind":
            a = np.zeros_like(a)
        elif self.mode == "permute":
            a = a[:, self.perm]
        return self.base.forward(np.concatenate([z, a], axis=1))


class _PlannerNets:
    def __init__(self, model, pred_adapter, allow_reward):
        self._model = model
        self._pred = pred_adapter
        self._allow_reward = bool(allow_reward)

    def __getitem__(self, key):
        if key == "pred":
            return self._pred
        if key == "reward" and self._allow_reward:
            return self._model.nets["reward"]
        raise PermissionError(
            f"latent planner may not access model head {key!r}")


class _PlanningModelView:
    """Strict view exposing only encode + predictor (and optional reward)."""

    def __init__(self, model, action_mode="identity", perm=None,
                 allow_reward=False):
        self._model = model
        self.n_actions = model.n_actions
        self.latent_dim = model.latent_dim
        self.encode = model.encode
        self.nets = _PlannerNets(
            model,
            _ActionChannelAdapter(model.nets["pred"], model.n_actions,
                                  mode=action_mode, perm=perm),
            allow_reward=allow_reward)

    def __getattr__(self, name):
        raise PermissionError(
            f"latent planner may not access model attribute {name!r}")


class _PermutedValueHead:
    def __init__(self, head, perm):
        self.head = head
        self.perm = np.asarray(perm, dtype=int)

    def predict(self, z):
        z = np.asarray(z, dtype=np.float32)
        return self.head.predict(z[..., self.perm])


def _nearness(pellet_xy, agent_xy, sigma):
    d = np.linalg.norm(pellet_xy - agent_xy, axis=-1)
    return np.exp(-(d ** 2) / (2.0 * sigma * sigma)).astype(np.float32)


def build_latent_value(model, train_data, sigma=8.0, n_imagined=4000,
                       max_rollout=5, steps=1500, batch=128, lr=1e-3,
                       seed=0, hidden=64):
    """Train LatentValue offline on training latents and imagined latents.

    Labels (proximity to pellet) come from the TRAINING data only.  The
    planner later receives only V(z); no coordinates or perception heads are
    used at planning time.
    """
    frames = train_data["frames"]
    actions = train_data["actions"]
    N, T1 = frames.shape[0], frames.shape[1]
    T = T1 - 1
    D = model.latent_dim
    z_real = model.encode_batch(
        frames.reshape(-1, 32, 32)).astype(np.float32)
    y_all = _nearness(train_data["pellet"], train_data["agentxy"], sigma)
    z_list = [z_real]
    y_list = [y_all.reshape(-1)]

    rng = np.random.default_rng(5)
    pred = model.nets["pred"]
    nA = model.n_actions
    z_im, y_im = [], []
    for _ in range(int(n_imagined)):
        ep = int(rng.integers(N))
        t = int(rng.integers(T))
        k = int(rng.integers(1, max_rollout + 1))
        if t + k > T:
            continue
        z = z_real[ep * T1 + t]
        for j in range(k):
            z = pred.forward(np.concatenate(
                [z, one_hot([actions[ep, t + j]], nA)[0]])[None])[0]
        z_im.append(z)
        y_im.append(y_all[ep, t + k])
    if z_im:
        z_list.append(np.asarray(z_im, dtype=np.float32))
        y_list.append(np.asarray(y_im, dtype=np.float32))
    Z = np.concatenate(z_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    v = LatentValue(latent_dim=D, hidden=hidden, seed=seed)
    v.fit(Z, y, steps=steps, batch=batch, lr=lr, seed=seed)
    info = {
        "n_real_latents": int(z_real.shape[0]),
        "n_imagined_latents": int(len(z_im)),
        "sigma": float(sigma),
        "steps": int(steps),
        "initial_mse": float(v.train_loss[0]) if v.train_loss else None,
        "final_mse": float(v.train_loss[-1]) if v.train_loss else None,
    }
    return v, info


def latent_geometry_diagnostics(model, train_data, heldout, value_head,
                                pred_samples=1024, pred_seed=777,
                                sigma=8.0):
    """Latent-only diagnostics: does the latent geometry carry action info?"""
    D = model.latent_dim
    nA = model.n_actions

    # 1) Action-explainable fraction of next-latent residual variance:
    #    z_{t+1} ~ [z_t] vs [z_t, one_hot(a_t)] (ridge/OLS on training data).
    F = train_data["frames"]
    A = train_data["actions"]
    Ntr, T1 = F.shape[0], F.shape[1]
    Ttr = T1 - 1
    Ztr = model.encode_batch(
        F.reshape(-1, 32, 32)).astype(np.float64).reshape(Ntr, T1, D)
    z_t = Ztr[:, :-1].reshape(-1, D)
    z_n = Ztr[:, 1:].reshape(-1, D)
    a = one_hot(A.reshape(-1), nA).astype(np.float64)
    ones = np.ones((z_t.shape[0], 1))
    X0 = np.concatenate([z_t, ones], axis=1)
    X1 = np.concatenate([z_t, a, ones], axis=1)
    r0 = z_n - X0 @ np.linalg.lstsq(X0, z_n, rcond=None)[0]
    r1 = z_n - X1 @ np.linalg.lstsq(X1, z_n, rcond=None)[0]
    action_frac = float(1.0 - np.mean(r1 ** 2) / np.mean(r0 ** 2))

    # 2) Predictor action-to-state variance ratio on held-out frames.
    frames = heldout["frames"]
    flat = frames.reshape(-1, 32, 32)
    rng = np.random.default_rng(pred_seed)
    n_ep, ep_len = heldout["actions"].shape
    ep_idx = rng.integers(n_ep, size=pred_samples)
    t_idx = rng.integers(ep_len, size=pred_samples)
    ft = frames[ep_idx, t_idx]
    fn = frames[ep_idx, t_idx + 1]
    fa = heldout["actions"][ep_idx, t_idx]
    zt = model.encode_batch(ft)
    z_next = model.encode_batch(fn)
    pred_net = model.nets["pred"]
    pred_true = pred_net.forward(
        np.concatenate([zt, one_hot(fa, nA)], axis=1))
    pred_mse = float(np.mean((pred_true - z_next) ** 2))
    copy_mse = float(np.mean((zt - z_next) ** 2))
    # evaluate predictor on all actions for a subset of states (vectorized)
    sub = slice(0, min(256, pred_samples))
    zs = zt[sub]
    K = zs.shape[0]
    P = np.stack([
        pred_net.forward(np.concatenate(
            [zs, one_hot(np.full(K, ai, dtype=int), nA)], axis=1))
        for ai in range(nA)], axis=1)                       # (K, nA, D)
    var_state = float(P.mean(axis=1).var(axis=0).mean())
    var_action = float(((P - P.mean(axis=1, keepdims=True)) ** 2).mean())
    action_var_ratio = float(var_action / (var_state + 1e-12))

    # 3) Value head readout quality on held-out real vs 1-step imagined.
    y_real = _nearness(heldout["pellet"][ep_idx, t_idx],
                       heldout["agentxy"][ep_idx, t_idx], sigma)
    v_real = np.asarray(value_head.predict(zt), dtype=np.float64)
    y_next = _nearness(heldout["pellet"][ep_idx, t_idx + 1],
                       heldout["agentxy"][ep_idx, t_idx + 1], sigma)
    v_imag = np.asarray(value_head.predict(pred_true), dtype=np.float64)
    corr_real = float(np.corrcoef(v_real, y_real)[0, 1]) \
        if np.std(v_real) > 0 and np.std(y_real) > 0 else float("nan")
    corr_imag = float(np.corrcoef(v_imag, y_next)[0, 1]) \
        if np.std(v_imag) > 0 and np.std(y_next) > 0 else float("nan")

    return {
        "action_explained_latent_variance_fraction": action_frac,
        "predictor_action_to_state_variance_ratio": action_var_ratio,
        "pred_mse_1step": pred_mse,
        "copy_latent_mse_1step": copy_mse,
        "value_real_corr": corr_real,
        "value_imag1_corr": corr_imag,
    }


def _decision_seed(plan_seed, episode, step):
    return int((int(plan_seed) * 100003 + int(episode) * 1009
                + int(step)) % (2 ** 31 - 1))


def evaluate_policy(make_action, n_episodes, ep_len, plan_seed):
    """Run a policy that receives ONLY the rendered frame (no env state)."""
    pellets, mean_dists, actions_all = [], [], []
    for i in range(n_episodes):
        world = OrbyWorld(seed=plan_seed + i)
        frame = world.render()
        act_fn = make_action(i)
        eaten, dist_sum = 0, 0.0
        for step in range(ep_len):
            action = int(act_fn(frame, step))
            if not (0 <= action < 5):
                raise ValueError(f"invalid action {action}")
            actions_all.append(action)
            frame, reward = world.step(action)
            eaten += int(reward > 0.5)
            dist_sum += float(np.linalg.norm(world.agent - world.pellet))
        pellets.append(int(eaten))
        mean_dists.append(dist_sum / ep_len)
    hist = np.bincount(np.asarray(actions_all), minlength=5)
    hist = (hist / max(1, hist.sum())).astype(float)
    return {
        "pellets_per_episode": float(np.mean(pellets)),
        "mean_distance_px": float(np.mean(mean_dists)),
        "per_episode_pellets": pellets,
        "mean_distance_per_episode": mean_dists,
        "action_histogram": [float(x) for x in hist],
    }


def evaluate_legacy_greedy(model, n_episodes, ep_len, plan_seed):
    """Legacy shortcut baseline (uses env.agent + ACTION_DELTAS + pellet head)."""
    pellets, mean_dists, actions_all = [], [], []
    for i in range(n_episodes):
        world = OrbyWorld(seed=plan_seed + i)
        frame = world.render()
        eaten, dist_sum = 0, 0.0
        for _ in range(ep_len):
            action = int(model.plan(frame, world.agent))
            actions_all.append(action)
            frame, reward = world.step(action)
            eaten += int(reward > 0.5)
            dist_sum += float(np.linalg.norm(world.agent - world.pellet))
        pellets.append(int(eaten))
        mean_dists.append(dist_sum / ep_len)
    hist = np.bincount(np.asarray(actions_all), minlength=5)
    hist = (hist / max(1, hist.sum())).astype(float)
    return {
        "pellets_per_episode": float(np.mean(pellets)),
        "mean_distance_px": float(np.mean(mean_dists)),
        "per_episode_pellets": pellets,
        "mean_distance_per_episode": mean_dists,
        "action_histogram": [float(x) for x in hist],
    }


def evaluate_all_planners(model, value_head, args):
    nA = model.n_actions
    D = model.latent_dim
    H = args.horizon
    NS = args.n_samples
    NE = args.n_elite
    NI = args.n_iters
    ep, ep_len, pseed = args.plan_episodes, args.plan_ep_len, args.plan_seed

    # Strict views: latent planners can only touch encode + nets["pred"]
    # (and nets["reward"] when allow_reward=True).  Forbidden heads,
    # model.plan, simulator state and perceptors raise PermissionError.
    view = _PlanningModelView(model, allow_reward=False)
    view_blind = _PlanningModelView(model, action_mode="blind",
                                    allow_reward=False)
    action_perm = np.array([1, 2, 3, 4, 0], dtype=int)
    view_perm = _PlanningModelView(model, action_mode="permute",
                                   perm=action_perm, allow_reward=False)
    view_reward = _PlanningModelView(model, allow_reward=True)
    perm_value = np.random.default_rng(123).permutation(D)
    untrained_v = LatentValue(latent_dim=D, hidden=args.value_hidden, seed=0)

    def make_cem(view_, vh, horizon):
        def _make(ep_i):
            def fn(frame, step):
                return plan_latent_cem(
                    view_, frame, value_head=vh, horizon=horizon,
                    n_samples=NS, n_elite=NE, n_iters=NI,
                    value_score_mode="sum", gamma=1.0,
                    seed=_decision_seed(pseed, ep_i, step))
            return fn
        return _make

    planners = {}
    planners["legacy_greedy"] = evaluate_legacy_greedy(
        model, ep, ep_len, pseed)

    def make_random(ep_i):
        rng = np.random.default_rng(int(pseed) * 100000 + ep_i)
        return lambda frame, step: int(rng.integers(nA))
    planners["random"] = evaluate_policy(make_random, ep, ep_len, pseed)

    planners["latent_value_cem"] = evaluate_policy(
        make_cem(view, value_head, H), ep, ep_len, pseed)
    planners["latent_reward_cem"] = evaluate_policy(
        lambda ep_i: (lambda frame, step: plan_latent_cem(
            view_reward, frame, use_reward_head=True, horizon=H,
            n_samples=NS, n_elite=NE, n_iters=NI, gamma=0.97,
            reward_score_mode="sum",
            seed=_decision_seed(pseed, ep_i, step))),
        ep, ep_len, pseed)
    planners["ablation_action_blind"] = evaluate_policy(
        make_cem(view_blind, value_head, H), ep, ep_len, pseed)
    planners["ablation_action_permuted"] = evaluate_policy(
        make_cem(view_perm, value_head, H), ep, ep_len, pseed)
    planners["ablation_untrained_value"] = evaluate_policy(
        make_cem(view, untrained_v, H), ep, ep_len, pseed)
    planners["ablation_value_input_permuted"] = evaluate_policy(
        make_cem(view, _PermutedValueHead(value_head, perm_value), H),
        ep, ep_len, pseed)
    planners["ablation_horizon_1"] = evaluate_policy(
        make_cem(view, value_head, 1), ep, ep_len, pseed)

    return planners, {
        "action_permutation_passed_to_predictor": action_perm.tolist(),
        "value_input_permutation": perm_value.tolist(),
        "budget": {
            "horizon": H, "n_samples": NS, "n_elite": NE, "n_iters": NI,
            "candidate_rollouts_per_decision": int(NS * NI),
            "action_budget": int(ep * ep_len),
            "episodes": ep, "ep_len": ep_len, "plan_seed": pseed,
        },
    }


def _summary(planners, seeds):
    out = {}
    for name in PLANNER_NAMES:
        vals = np.array([r["metrics"][name]["pellets_per_episode"]
                         for r in planners], dtype=np.float64)
        dvals = np.array([r["metrics"][name]["mean_distance_px"]
                          for r in planners], dtype=np.float64)
        out[name] = {
            "pellets_per_episode": {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "n": int(len(vals)),
            },
            "mean_distance_px": {
                "mean": float(dvals.mean()),
                "std": float(dvals.std(ddof=1)) if len(dvals) > 1 else 0.0,
                "n": int(len(dvals)),
            },
        }
    return out


def _paired_contrasts(runs):
    """Per-seed paired contrasts (planner - reference) within an arm."""
    def get(name):
        return np.array([r["metrics"][name]["pellets_per_episode"]
                         for r in runs], dtype=np.float64)
    refs = ["random", "legacy_greedy", "latent_reward_cem",
            "ablation_action_blind", "ablation_action_permuted",
            "ablation_untrained_value", "ablation_value_input_permuted",
            "ablation_horizon_1"]
    out = {}
    main = get("latent_value_cem")
    for ref in refs:
        d = main - get(ref)
        out[f"latent_value_cem_minus_{ref}"] = {
            "mean": float(d.mean()),
            "std": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
            "positive_seeds": int(np.sum(d > 1e-12)),
            "negative_seeds": int(np.sum(d < -1e-12)),
            "tie_seeds": int(np.sum(np.abs(d) <= 1e-12)),
        }
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default="experiments/latent_planning/results.json")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--arms", default="baseline,sigreg,sigreg_sadl")
    p.add_argument("--train-episodes", type=int, default=64)
    p.add_argument("--train-ep-len", type=int, default=32)
    p.add_argument("--train-seed", type=int, default=12345)
    p.add_argument("--eval-episodes", type=int, default=16)
    p.add_argument("--eval-ep-len", type=int, default=32)
    p.add_argument("--eval-seed", type=int, default=54321)
    p.add_argument("--plan-episodes", type=int, default=24)
    p.add_argument("--plan-ep-len", type=int, default=64)
    p.add_argument("--plan-seed", type=int, default=9000)
    p.add_argument("--pred-samples", type=int, default=1024)
    p.add_argument("--pred-seed", type=int, default=777)
    p.add_argument("--sigreg-m", type=int, default=128)
    # Latent planner / value-head budget (fixed across all planners).
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--n-samples", type=int, default=64)
    p.add_argument("--n-elite", type=int, default=16)
    p.add_argument("--n-iters", type=int, default=3)
    p.add_argument("--value-sigma", type=float, default=8.0)
    p.add_argument("--value-imagined", type=int, default=4000)
    p.add_argument("--value-steps", type=int, default=1500)
    p.add_argument("--value-hidden", type=int, default=64)
    p.add_argument("--value-lr", type=float, default=1e-3)
    args = p.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARMS:
            raise ValueError(f"unknown arm {a!r}")

    print(f"collecting training data: {args.train_episodes} x "
          f"{args.train_ep_len} (seed {args.train_seed})", flush=True)
    train_data = collect_episodes(args.train_episodes, args.train_ep_len,
                                  seed=args.train_seed)
    heldout = collect_episodes(args.eval_episodes, args.eval_ep_len,
                               seed=args.eval_seed)

    result = {
        "experiment": "pure latent-space CEM planner vs legacy greedy baseline",
        "config": {
            "steps": args.steps,
            "batch": args.batch,
            "seeds": seeds,
            "arms": {a: ARMS[a] for a in arms},
            "architecture": "TinyJEPA default (enc 1024-128-64-32)",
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
                "seed": args.plan_seed,
                "horizon": args.horizon,
                "n_samples": args.n_samples,
                "n_elite": args.n_elite,
                "n_iters": args.n_iters,
                "candidate_rollouts_per_decision":
                    int(args.n_samples * args.n_iters),
                "action_budget": int(args.plan_episodes * args.plan_ep_len),
            },
            "value_head": {
                "target": "proximity exp(-||pellet-agent||^2/(2*sigma^2)) "
                          "from TRAINING labels only",
                "sigma": args.value_sigma,
                "imagined_latents": args.value_imagined,
                "fit_steps": args.value_steps,
                "hidden": args.value_hidden,
                "lr": args.value_lr,
                "note": "V(z) is evaluated on encoded/imagined latents only; "
                        "no coordinates enter planner action selection.",
            },
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "git_commit": _git_commit(),
        },
        "planner_info": PLANNER_INFO,
        "arms": {},
    }

    for arm in arms:
        kwargs = ARMS[arm]
        print(f"=== arm {arm}: {kwargs} ===", flush=True)
        runs = []
        for seed in seeds:
            t0 = time.time()
            model = train_on_data(
                train_data["frames"], train_data["actions"],
                train_data["shaped"],
                pellet_xy=train_data["pellet"],
                agent_xy=train_data["agentxy"],
                steps=args.steps, batch=args.batch, seed=seed,
                log_every=0, sigreg_m=args.sigreg_m, **kwargs)
            t_train = time.time() - t0
            value_head, v_info = build_latent_value(
                model, train_data, sigma=args.value_sigma,
                n_imagined=args.value_imagined, steps=args.value_steps,
                batch=args.batch, lr=args.value_lr, seed=0,
                hidden=args.value_hidden)
            diag = latent_geometry_diagnostics(
                model, train_data, heldout, value_head,
                pred_samples=args.pred_samples, pred_seed=args.pred_seed,
                sigma=args.value_sigma)
            t1 = time.time()
            planners, plan_detail = evaluate_all_planners(
                model, value_head, args)
            t_plan = time.time() - t1
            metrics = {
                name: {
                    "pellets_per_episode": planners[name][
                        "pellets_per_episode"],
                    "mean_distance_px": planners[name]["mean_distance_px"],
                    "action_histogram": planners[name][
                        "action_histogram"],
                } for name in PLANNER_NAMES
            }
            print(
                f"  seed {seed}: train={t_train:.1f}s plan={t_plan:.1f}s "
                f"greedy={metrics['legacy_greedy']['pellets_per_episode']:.2f} "
                f"rand={metrics['random']['pellets_per_episode']:.2f} "
                f"latentV={metrics['latent_value_cem']['pellets_per_episode']:.2f} "
                f"latentR={metrics['latent_reward_cem']['pellets_per_episode']:.2f} "
                f"actvar={diag['predictor_action_to_state_variance_ratio']:.4f} "
                f"V_r={diag['value_real_corr']:.2f}",
                flush=True)
            runs.append({
                "seed": seed,
                "train_seconds": t_train,
                "plan_seconds": t_plan,
                "value_head_train": v_info,
                "diagnostics": diag,
                "metrics": metrics,
                "per_episode_pellets": {
                    name: planners[name]["per_episode_pellets"]
                    for name in PLANNER_NAMES},
                "mean_distance_per_episode": {
                    name: planners[name]["mean_distance_per_episode"]
                    for name in PLANNER_NAMES},
                "plan_detail": plan_detail,
            })
        result["arms"][arm] = {
            "config": {"train_kwargs": kwargs},
            "runs": runs,
            "summary": _summary(runs, seeds),
            "paired_contrasts": _paired_contrasts(runs),
        }

    # Consistency check against the 10-seed sadl_compare artifacts (read-only).
    sadl_path = os.path.join(ROOT, "experiments", "sadl_compare",
                             "results.json")
    consistency = {"compared": False, "note": "sadl_compare results missing"}
    if os.path.exists(sadl_path):
        try:
            with open(sadl_path, "r", encoding="utf-8") as f:
                sadl = json.load(f)
            diffs, matched = [], 0
            for arm, arm_data in result["arms"].items():
                sadl_arm = sadl.get("arms", {}).get(arm, {})
                by_seed = {r["seed"]: r for r in sadl_arm.get("runs", [])}
                for r in arm_data["runs"]:
                    other = by_seed.get(r["seed"])
                    if other is None:
                        continue
                    ref = other.get("details", {}).get(
                        "planning_per_episode")
                    ours = r["per_episode_pellets"]["legacy_greedy"]
                    if ref is None or len(ref) != len(ours):
                        continue
                    diffs.extend(np.abs(np.asarray(ref, float)
                                        - np.asarray(ours, float)).tolist())
                    matched += 1
            consistency = {
                "compared": matched > 0,
                "matched_arm_seed_runs": int(matched),
                "max_abs_per_episode_diff": float(max(diffs)) if diffs else None,
                "all_equal": bool(all(d == 0 for d in diffs)) if diffs else None,
                "note": "legacy_greedy re-evaluated here must reproduce the "
                        "greedy planning numbers in sadl_compare/results.json",
            }
        except Exception as e:  # pragma: no cover - diagnostic only
            consistency = {"compared": False, "error": repr(e)}
    result["consistency_with_sadl_compare"] = consistency

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {args.out}")

    print("\n=== summary (mean +/- std over seeds) ===")
    for arm in arms:
        print(f"[{arm}]")
        summ = result["arms"][arm]["summary"]
        for name in PLANNER_NAMES:
            m = summ[name]["pellets_per_episode"]
            print(f"  {name:32s} {m['mean']:6.3f} +/- {m['std']:5.3f}")
    print("consistency:", consistency)


if __name__ == "__main__":
    main()
