"""Bottleneck decomposition diagnostic for the v7 latent-planning pipeline.

This is a DIAGNOSTIC replay of the pre-declared v7 screening configurations
on the existing held-out seeds 115-117.  It introduces NO new training
variant and occupies NO new seed.  Replayed models are verified against the
frozen v7 ``screening.json`` (training loss, held-out prediction metrics and
latent-planning pellets); the diagnostic numbers are NOT formal results.

What is measured (protocol: experiments/sadl_bottleneck_diag/protocol.md):

1. Value-head quality on real next latents, 1-step imagined latents and
   multi-step rollout latents (horizon 1/2/4/8): Pearson, Spearman, R^2,
   pairwise ranking accuracy, top-1-of-5 accuracy on random groups of five
   held-out transitions, calibration slope, and diagnostic probes (linear
   ridge, stronger MLP trained on real-only and on the same mixed
   real+imagined data) to separate "value head fit" from "nearness
   information available in the encoder latent".
2. Predictor vs copy-baseline error accumulation at horizons 1/2/4/8 and
   action counterfactual MSE gap at each horizon.
3. CEM upper-bound controls under the SAME planner budget (horizon=4,
   n_samples=64, n_elite=16, n_iters=3, 24 episodes x 64 steps, plan_seed
   9000): learned dynamics + learned value (replicates v7), true dynamics
   + true nearness (simulator oracle, diagnostic only), true dynamics +
   true eat reward (simulator oracle, diagnostic only), true dynamics +
   online encoder + learned value, and 1-step true-nearness / true-reward
   greedy oracles.  Oracle controls explicitly use simulator state and are
   NOT deployable latent planners.
4. Planning failure decomposition on the strict latent planner's decisions:
   true next-step nearness/reward of all 5 actions (via cloned env states),
   value-head ranking on true next latents vs predictor-transformed ranking,
   nearness regret, and horizon-4 suffix true-nearness comparison.

Run (pure numpy)::

    /c/ProgramData/miniforge3/python examples/sadl_bottleneck_diag.py \
        --out experiments/sadl_bottleneck_diag/diagnostics.json \
        2>&1 | tee experiments/sadl_bottleneck_diag/diagnostics.log
"""

from __future__ import annotations

import argparse
import copy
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
import sadl_v7_screen as v7  # noqa: E402
from tiny_jepa._orby import (  # noqa: E402
    AGENT_BRIGHT, AGENT_R, BALL_BRIGHT, BALL_R, CANVAS, EAT_DIST, OrbyWorld,
    PELLET_BRIGHT, PELLET_R, collect_episodes)
from tiny_jepa.model import one_hot  # noqa: E402
from tiny_jepa.planning_latent import LatentValue, plan_latent_cem  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

PROTOCOL_REL = "experiments/sadl_bottleneck_diag/protocol.md"
SEEDS = [115, 116, 117]
ARMS = dict(v7.SCREEN_ARMS)
ARM_LABELS = {
    "rollout": "A_rollout",
    "rollout_action_swap": "B_rollout_action_swap",
    "rollout_action_swap_sadl_residual":
        "C_rollout_action_swap_sadl_residual",
}

# Frozen v7 artifacts + all historical files protected by v7, plus the v7
# artifacts themselves (screening.json must stay bitwise unchanged).
HISTORICAL_HASHES = dict(v7.HISTORICAL_HASHES)
HISTORICAL_HASHES.update({
    "experiments/sadl_trial_v7/screening.json":
        "458e66552cef7c2292d5d2c8b17ed7d5257e5d3d023c0252d1815c358e5c2c9f",
    "experiments/sadl_trial_v7/screening_protocol.md":
        "b985eb8c2e509d07f3395816c1999c6823900cffe8852fe3a1996d94eb983efb",
    "experiments/sadl_trial_v7/screening.log":
        "ed7248847bdde1cfac95b428f0c69fa11104f9df610793589626aa3526b92b15",
    "experiments/sadl_trial_v7/report.md":
        "ebdef8be01adfc7951047bda9c198e874acf8941e368ebb78dd9d19df10d5d37",
    "experiments/sadl_trial_v7/gap_calibration_v6.json":
        "04f2b7372e4ab298bfb2ae8f83400dcdedd552f56188bd4774ebe81218c7beae",
    "examples/sadl_v7_screen.py":
        "70e7881ff159b16fc094fe6ba30a77ab3e6aa75159888e056ff21651c599385b",
    "examples/sadl_v7_calibrate.py":
        "17922985e58c948939c2c8cfb7fa391478823633e8acb2ac66eabfa25fa5425b",
})

# Fixed evaluation/protocol constants (identical to v7; never tuned here).
TRAIN_EPISODES, TRAIN_EP_LEN, TRAIN_SEED = 64, 32, 12345
EVAL_EPISODES, EVAL_EP_LEN, EVAL_SEED = 16, 32, 54321
STEPS, BATCH, LR, SIGREG_M = 600, 128, 3e-4, 128
VALUE_SIGMA, VALUE_IMAGINED, VALUE_STEPS = 8.0, 4000, 1500
VALUE_BATCH, VALUE_LR, VALUE_HIDDEN, VALUE_SEED = 128, 1e-3, 64, 0
PRED_SAMPLES, PRED_SEED = 1024, 777
PLAN_EPISODES, PLAN_EP_LEN, PLAN_SEED = 24, 64, 9000
PLAN_HORIZON, PLAN_SAMPLES, PLAN_ELITE, PLAN_ITERS = 4, 64, 16, 3
PLAN_GAMMA = 1.0

_ACTION_DELTAS = np.array(
    [[0.0, 0.0], [0.0, -2.0], [0.0, 2.0], [-2.0, 0.0], [2.0, 0.0]],
    dtype=np.float64)
_YY, _XX = np.linspace(0, CANVAS - 1, CANVAS), np.linspace(
    0, CANVAS - 1, CANVAS)
_GX, _GY = np.meshgrid(_XX, _YY)
_G2 = _GX ** 2 + _GY ** 2


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _nearness(agent_xy, pellet_xy, sigma=VALUE_SIGMA):
    d = np.linalg.norm(np.asarray(pellet_xy, np.float64)
                       - np.asarray(agent_xy, np.float64), axis=-1)
    return np.exp(-(d ** 2) / (2.0 * sigma * sigma)).astype(np.float32)


def _corr(x, y):
    x = np.asarray(x, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()
    if x.size < 2 or np.std(x) <= 0.0 or np.std(y) <= 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _rankdata(x):
    x = np.asarray(x, np.float64).ravel()
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    sx = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _spearman(x, y):
    return _corr(_rankdata(x), _rankdata(y))


def _r2(y_true, y_pred):
    y_true = np.asarray(y_true, np.float64).ravel()
    y_pred = np.asarray(y_pred, np.float64).ravel()
    var = float(np.var(y_true))
    if var <= 0.0:
        return float("nan")
    return float(1.0 - np.mean((y_pred - y_true) ** 2) / var)


def _mse(y_true, y_pred):
    y_true = np.asarray(y_true, np.float64).ravel()
    y_pred = np.asarray(y_pred, np.float64).ravel()
    return float(np.mean((y_pred - y_true) ** 2))


def _pairwise_rank_acc(v, y, min_gap=0.1):
    """Concordance over all pairs with |y_i - y_j| > min_gap."""
    v = np.asarray(v, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()
    dy = y[:, None] - y[None, :]
    dv = v[:, None] - v[None, :]
    mask = dy > min_gap  # i<j orientation: y_i higher than y_j
    return float(np.mean(dv[mask] > 0.0))


def _top1_of_5_acc(v, y):
    v = np.asarray(v, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()
    n = (v.size // 5) * 5
    if n == 0:
        return float("nan")
    vg = v[:n].reshape(-1, 5)
    yg = y[:n].reshape(-1, 5)
    return float(np.mean(np.argmax(vg, axis=1) == np.argmax(yg, axis=1)))


def _calib_slope_intercept(y_true, v):
    """OLS of y_true on v: slope = cov/var, intercept = mean(y) - slope*mean(v)."""
    y = np.asarray(y_true, np.float64).ravel()
    x = np.asarray(v, np.float64).ravel()
    var = float(np.var(x))
    if var <= 0.0:
        return float("nan"), float("nan")
    slope = float(np.mean((x - x.mean()) * (y - y.mean())) / var)
    intercept = float(y.mean() - slope * x.mean())
    return slope, intercept


# ---------------------------------------------------------------------------
# Fast true-dynamics simulator (diagnostic oracle only, numpy vectorized)
# ---------------------------------------------------------------------------

def _clone_world(world):
    """Exact fast clone of an OrbyWorld including its numpy Generator state."""
    w = object.__new__(OrbyWorld)
    w.agent = world.agent.copy()
    w.balls = world.balls.copy()
    w.bvel = world.bvel.copy()
    w.pellet = world.pellet.copy()
    rng = np.random.Generator(np.random.PCG64())
    rng.bit_generator.state = copy.deepcopy(world.rng.bit_generator.state)
    w.rng = rng
    return w


def _simulate_candidates(agent0, pellet0, action_seqs, respawn_rng):
    """Vectorized OrbyWorld agent/pellet dynamics for K action sequences.

    Matches OrbyWorld.step for agent movement (2 px, clipped to [2.5, 29.5]),
    eating (distance < EAT_DIST after the move) and pellet respawn (uniform
    in [4, 28]^2 with rejection distance > 6.0, max 20 attempts, else the
    20th draw).  Respawn uniforms are drawn from ``respawn_rng`` only for
    candidates that eat on that step (deterministic stream, independent of
    the executed world rng; diagnostic oracle simulator).
    """
    action_seqs = np.asarray(action_seqs, dtype=np.int64)
    K, H = action_seqs.shape
    agent = np.tile(np.asarray(agent0, np.float64), (K, 1))
    pellet = np.tile(np.asarray(pellet0, np.float64), (K, 1))
    agents = np.empty((K, H, 2), np.float64)
    pellets = np.empty((K, H, 2), np.float64)
    rewards = np.zeros((K, H), np.float64)
    for t in range(H):
        agent = np.clip(agent + _ACTION_DELTAS[action_seqs[:, t]],
                        2.5, CANVAS - 2.5)
        d = np.linalg.norm(agent - pellet, axis=1)
        eat = d < EAT_DIST
        rewards[eat, t] = 1.0
        if np.any(eat):
            idx = np.flatnonzero(eat)
            draws = respawn_rng.uniform(
                4.0, CANVAS - 4.0, size=(idx.size, 20, 2))
            dd = np.linalg.norm(draws - agent[idx][:, None, :], axis=2)
            ok = dd > 6.0
            has = ok.any(axis=1)
            first = np.argmax(ok, axis=1)
            pick = np.where(has, first, 19)
            pellet[idx] = draws[np.arange(idx.size), pick]
        agents[:, t] = agent
        pellets[:, t] = pellet
    return agents, pellets, rewards


def _advance_balls(balls, bvel, H):
    """Ball positions after 1..H OrbyWorld steps (action-independent)."""
    balls = np.array(balls, np.float64, copy=True)
    bvel = np.array(bvel, np.float64, copy=True)
    out = []
    for _ in range(int(H)):
        balls = balls + bvel
        for b in range(2):
            for d in (0, 1):
                if (balls[b, d] < BALL_R[b]
                        or balls[b, d] > CANVAS - BALL_R[b]):
                    bvel[b, d] *= -1.0
                    balls[b, d] = min(max(balls[b, d], BALL_R[b]),
                                      CANVAS - BALL_R[b])
        out.append(balls.copy())
    return np.stack(out)  # (H, 2, 2)


def _ball_images(balls_traj):
    """Pre-render the two action-independent ball blobs for steps 1..H.

    balls_traj: (H, 2, 2) -> (H, 32, 32) float32 sum of the two ball blobs.
    """
    H = balls_traj.shape[0]
    imgs = np.zeros((H, CANVAS, CANVAS), dtype=np.float32)
    for t in range(H):
        for b in range(2):
            x, y = balls_traj[t, b]
            d2 = ((_GX - x) ** 2 + (_GY - y) ** 2).astype(np.float32)
            imgs[t] += (BALL_BRIGHT[b]
                        * np.exp(-d2 / (2.0 * BALL_R[b] ** 2))).astype(
                            np.float32)
    return imgs


def _render_batch(agent_xy, pellet_xy, balls_img):
    """Fast vectorized render matching OrbyWorld.render for K states.

    agent_xy, pellet_xy: (K, 2); balls_img: (32, 32) pre-rendered ball blobs
    (same for every candidate at this horizon step).  Uses float32 in-place
    blob evaluation; matches OrbyWorld.render to ~1e-6 absolute.
    """
    agent_xy = np.asarray(agent_xy, np.float32)
    pellet_xy = np.asarray(pellet_xy, np.float32)
    K = agent_xy.shape[0]
    gx = _GX.astype(np.float32)[None]
    gy = _GY.astype(np.float32)[None]
    g2 = (_GX ** 2 + _GY ** 2).astype(np.float32)[None]
    out = np.empty((K, CANVAS, CANVAS), dtype=np.float32)
    tmp = np.empty((K, CANVAS, CANVAS), dtype=np.float32)
    scratch = np.empty((K, CANVAS, CANVAS), dtype=np.float32)

    def blob_into(xy, r, bright, dst, work):
        x = xy[:, 0]
        y = xy[:, 1]
        x2y2 = (x * x + y * y)[:, None, None]
        np.multiply(x[:, None, None], -2.0 * gx, out=dst)
        dst += x2y2
        np.multiply(y[:, None, None], -2.0 * gy, out=work)
        dst += work
        dst += g2
        dst *= np.float32(-1.0 / (2.0 * r * r))
        np.exp(dst, out=dst)
        dst *= np.float32(bright)
        return dst

    blob_into(agent_xy, AGENT_R, AGENT_BRIGHT, out, scratch)
    blob_into(pellet_xy, PELLET_R, PELLET_BRIGHT, tmp, scratch)
    out += tmp
    out += balls_img[None]
    np.clip(out, 0.0, 1.0, out=out)
    return out


def _softmax_rows(logits):
    m = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(m)
    return e / e.sum(axis=-1, keepdims=True)


def _oracle_cem_plan(world, mode, decision_seed, model=None, value_head=None,
                     horizon=PLAN_HORIZON, n_samples=PLAN_SAMPLES,
                     n_elite=PLAN_ELITE, n_iters=PLAN_ITERS,
                     n_actions=5, sigma=VALUE_SIGMA):
    """CEM planner with true-dynamics candidate evaluation (diagnostic only).

    Identical sampling/elite/logits update as ``plan_latent_cem``.  ``mode``:
      * "true_nearness": score = sum_t nearness(agent_t, pellet_t)
      * "true_reward": score = sum_t eaten_reward_t
      * "learned_value": true next frames -> online encoder -> learned V
    """
    rng = np.random.default_rng(decision_seed)
    respawn_rng = np.random.default_rng(
        (int(decision_seed) + 424242) % (2 ** 31 - 1))
    agent0, pellet0 = world.agent.copy(), world.pellet.copy()
    balls_traj = (_advance_balls(world.balls, world.bvel, horizon)
                  if mode == "learned_value" else None)
    balls_imgs = (_ball_images(balls_traj)
                  if mode == "learned_value" else None)
    D = int(model.latent_dim) if mode == "learned_value" else 0

    def score_batch(seqs):
        ag, pe, rw = _simulate_candidates(
            agent0, pellet0, seqs, respawn_rng)
        if mode == "true_nearness":
            return _nearness(ag, pe, sigma).astype(np.float64).sum(axis=1)
        if mode == "true_reward":
            return rw.sum(axis=1)
        if mode == "learned_value":
            K = seqs.shape[0]
            Z = np.empty((K, horizon, D), dtype=np.float32)
            for t in range(horizon):
                f = _render_batch(ag[:, t], pe[:, t], balls_imgs[t])
                Z[:, t] = model.encode_batch(f)
            vals = np.asarray(
                value_head.predict(Z.reshape(-1, D)),
                dtype=np.float64).reshape(K, horizon)
            return vals.sum(axis=1)
        raise ValueError(f"unknown oracle mode {mode!r}")

    logits = np.zeros((horizon, n_actions), dtype=np.float64)
    best_score = -np.inf
    best_seq = None
    for _ in range(int(n_iters)):
        probs = _softmax_rows(logits)
        cum = np.cumsum(probs, axis=1)
        u = rng.random((n_samples, horizon, 1))
        seqs = (u < cum[None]).argmax(axis=2).astype(np.int64)
        scores = score_batch(seqs)
        i = int(np.argmax(scores))
        if scores[i] > best_score:
            best_score = float(scores[i])
            best_seq = seqs[i].copy()
        elite_idx = np.argsort(scores)[-n_elite:]
        counts = np.zeros((horizon, n_actions), dtype=np.float64)
        for idx in elite_idx:
            for t in range(horizon):
                counts[t, seqs[idx, t]] += 1.0
        logits = np.log((counts + 1.0) / (n_elite + n_actions))
    return int(best_seq[0]), {
        "best_score": float(best_score),
        "best_seq": [int(a) for a in best_seq],
    }


def _oracle_1step_nearness_greedy(world, decision_seed, sigma=VALUE_SIGMA):
    seqs = np.arange(5, dtype=np.int64).reshape(5, 1)
    respawn_rng = np.random.default_rng(
        (int(decision_seed) + 424242) % (2 ** 31 - 1))
    ag, pe, _ = _simulate_candidates(
        world.agent, world.pellet, seqs, respawn_rng)
    near = _nearness(ag[:, 0], pe[:, 0], sigma).astype(np.float64)
    return int(np.argmax(near))


def _oracle_1step_reward_greedy(world, decision_seed, sigma=VALUE_SIGMA):
    """1-step oracle: eat if any action eats, else maximize nearness."""
    seqs = np.arange(5, dtype=np.int64).reshape(5, 1)
    respawn_rng = np.random.default_rng(
        (int(decision_seed) + 424242) % (2 ** 31 - 1))
    ag, pe, rw = _simulate_candidates(
        world.agent, world.pellet, seqs, respawn_rng)
    near = _nearness(ag[:, 0], pe[:, 0], sigma).astype(np.float64)
    rew = rw[:, 0]
    if np.any(rew > 0.5):
        cand = np.flatnonzero(rew > 0.5)
        return int(cand[np.argmax(near[cand])])
    return int(np.argmax(near))


def _evaluate_oracle_planner(model, value_head, kind, n_episodes,
                             ep_len, plan_seed):
    """Run an oracle/diagnostic planner over the fixed planning episodes."""
    pellets, mean_dists, actions_all = [], [], []
    for i in range(n_episodes):
        world = OrbyWorld(seed=plan_seed + i)
        frame = world.render()
        eaten, dist_sum = 0, 0.0
        for step in range(ep_len):
            seed = lpe._decision_seed(plan_seed, i, step)
            if kind == "learned_value_cem":
                view = lpe._PlanningModelView(model, allow_reward=False)
                action = plan_latent_cem(
                    view, frame, value_head=value_head,
                    horizon=PLAN_HORIZON, n_samples=PLAN_SAMPLES,
                    n_elite=PLAN_ELITE, n_iters=PLAN_ITERS,
                    value_score_mode="sum", gamma=PLAN_GAMMA, seed=seed)
            elif kind == "true_dyn_true_nearness_cem":
                action, _ = _oracle_cem_plan(
                    world, "true_nearness", seed)
            elif kind == "true_dyn_true_reward_cem":
                action, _ = _oracle_cem_plan(world, "true_reward", seed)
            elif kind == "true_dyn_learned_value_cem":
                action, _ = _oracle_cem_plan(
                    world, "learned_value", seed, model=model,
                    value_head=value_head)
            elif kind == "true_1step_nearness_greedy":
                action = _oracle_1step_nearness_greedy(world, seed)
            elif kind == "true_1step_reward_greedy":
                action = _oracle_1step_reward_greedy(world, seed)
            else:
                raise ValueError(f"unknown planner kind {kind!r}")
            action = int(action)
            actions_all.append(action)
            frame, reward = world.step(action)
            eaten += int(reward > 0.5)
            dist_sum += float(
                np.linalg.norm(world.agent - world.pellet))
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


# ---------------------------------------------------------------------------
# Fixed held-out transition draw (same as v7)
# ---------------------------------------------------------------------------

def _heldout_draw(heldout, pred_samples=PRED_SAMPLES, pred_seed=PRED_SEED):
    rng = np.random.default_rng(pred_seed)
    n_ep, ep_len = heldout["actions"].shape
    ep_idx = rng.integers(n_ep, size=pred_samples)
    t_idx = rng.integers(ep_len, size=pred_samples)
    return ep_idx, t_idx


# ---------------------------------------------------------------------------
# Value-head diagnostics + diagnostic probes
# ---------------------------------------------------------------------------

def _mixed_training_latents(model, train_data, sigma=VALUE_SIGMA,
                            n_imagined=VALUE_IMAGINED, max_rollout=5):
    """Reproduce build_latent_value's training latents/labels exactly."""
    frames = train_data["frames"]
    actions = train_data["actions"]
    N, T1 = frames.shape[0], frames.shape[1]
    T = T1 - 1
    z_real = model.encode_batch(
        frames.reshape(-1, 32, 32)).astype(np.float32)
    y_all = lpe._nearness(train_data["pellet"], train_data["agentxy"], sigma)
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
    Z_mixed = np.concatenate(
        [z_real, np.asarray(z_im, dtype=np.float32)], axis=0)
    y_mixed = np.concatenate(
        [y_all.reshape(-1), np.asarray(y_im, dtype=np.float32)], axis=0)
    return z_real, y_all.reshape(-1), Z_mixed, y_mixed


def _linear_ridge_probe(Z, y, lam=1e-2):
    """Ridge regression z -> y with unregularized bias; returns (w, b)."""
    Z = np.asarray(Z, np.float64)
    y = np.asarray(y, np.float64).ravel()
    D = Z.shape[1]
    X = np.concatenate([Z, np.ones((Z.shape[0], 1))], axis=1)
    reg = lam * np.eye(D + 1)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(X.T @ X + reg, X.T @ y)
    return W[:-1], float(W[-1])


def _probe_predict(Z, w, b):
    return np.asarray(Z, np.float64) @ w + b


def _value_metrics(v, y):
    slope, intercept = _calib_slope_intercept(y, v)
    return {
        "corr": _corr(v, y),
        "spearman": _spearman(v, y),
        "r2": _r2(y, v),
        "mse": _mse(y, v),
        "calib_slope": slope,
        "calib_intercept": intercept,
        "pred_mean": float(np.mean(v)),
        "target_mean": float(np.mean(y)),
    }


def value_diagnostics(model, value_head, train_data, heldout):
    """Value head quality on real / 1-step imagined latents + probes."""
    ep_idx, t_idx = _heldout_draw(heldout)
    frames = heldout["frames"]
    actions = heldout["actions"]
    ft = frames[ep_idx, t_idx]
    fn = frames[ep_idx, t_idx + 1]
    fa = actions[ep_idx, t_idx]
    zt = model.encode_batch(ft)
    z_next = model.encode_batch(fn)
    z_pred = model.nets["pred"].forward(
        np.concatenate([zt, one_hot(fa, model.n_actions)], axis=1))
    y_t = lpe._nearness(
        heldout["pellet"][ep_idx, t_idx],
        heldout["agentxy"][ep_idx, t_idx], VALUE_SIGMA).astype(np.float64)
    y_next = lpe._nearness(
        heldout["pellet"][ep_idx, t_idx + 1],
        heldout["agentxy"][ep_idx, t_idx + 1],
        VALUE_SIGMA).astype(np.float64)
    v_zt = np.asarray(value_head.predict(zt), dtype=np.float64)
    v_znext = np.asarray(value_head.predict(z_next), dtype=np.float64)
    v_zpred = np.asarray(value_head.predict(z_pred), dtype=np.float64)

    out = {}
    for name, v, y in (
            ("value_real_current", v_zt, y_t),
            ("value_real_next", v_znext, y_next),
            ("value_imag1", v_zpred, y_next),
            ("value_copy", v_zt, y_next)):
        m = _value_metrics(v, y)
        out[f"{name}_corr"] = m["corr"]
        out[f"{name}_spearman"] = m["spearman"]
        out[f"{name}_r2"] = m["r2"]
        out[f"{name}_mse"] = m["mse"]
        out[f"{name}_calib_slope"] = m["calib_slope"]
        out[f"{name}_calib_intercept"] = m["calib_intercept"]
        out[f"{name}_pred_mean"] = m["pred_mean"]
        out[f"{name}_target_mean"] = m["target_mean"]
    out["value_real_next_pairwise_acc"] = _pairwise_rank_acc(v_znext, y_next)
    out["value_imag1_pairwise_acc"] = _pairwise_rank_acc(v_zpred, y_next)
    out["value_real_next_top1of5_random_groups_acc"] = _top1_of_5_acc(
        v_znext, y_next)
    out["value_imag1_top1of5_random_groups_acc"] = _top1_of_5_acc(
        v_zpred, y_next)

    # Diagnostic probes (never used by the planner): how much nearness is
    # recoverable from the latent with a linear ridge or a stronger MLP, and
    # does training on imagined latents matter?
    z_real_tr, y_real_tr, Z_mixed, y_mixed = _mixed_training_latents(
        model, train_data, VALUE_SIGMA)
    w, b = _linear_ridge_probe(z_real_tr, y_real_tr)
    probe_preds = {
        "probe_linear": (_probe_predict(z_next, w, b),
                         _probe_predict(z_pred, w, b)),
    }
    strong_real = LatentValue(latent_dim=model.latent_dim, hidden=128,
                              seed=0).fit(
        z_real_tr, y_real_tr, steps=4000, batch=128, lr=1e-3, seed=0)
    probe_preds["probe_mlp_strong_real"] = (
        np.asarray(strong_real.predict(z_next), np.float64),
        np.asarray(strong_real.predict(z_pred), np.float64))
    strong_mixed = LatentValue(latent_dim=model.latent_dim, hidden=128,
                               seed=0).fit(
        Z_mixed, y_mixed, steps=4000, batch=128, lr=1e-3, seed=0)
    probe_preds["probe_mlp_strong_mixed"] = (
        np.asarray(strong_mixed.predict(z_next), np.float64),
        np.asarray(strong_mixed.predict(z_pred), np.float64))
    for name, (pr_real, pr_imag) in probe_preds.items():
        for tag, pred, y in (("real_next", pr_real, y_next),
                             ("imag1", pr_imag, y_next)):
            out[f"{name}_{tag}_corr"] = _corr(pred, y)
            out[f"{name}_{tag}_spearman"] = _spearman(pred, y)
            out[f"{name}_{tag}_r2"] = _r2(y, pred)
    out["probe_strong_real_train_mse_last"] = (
        float(strong_real.train_loss[-1])
        if strong_real.train_loss else float("nan"))
    out["probe_strong_mixed_train_mse_last"] = (
        float(strong_mixed.train_loss[-1])
        if strong_mixed.train_loss else float("nan"))
    out["train_imagined_latent_count"] = int(Z_mixed.shape[0] - z_real_tr.shape[0])
    out["value_head_train_mse_last"] = (
        float(value_head.train_loss[-1])
        if getattr(value_head, "train_loss", None) else None)
    return out


# ---------------------------------------------------------------------------
# Predictor horizon / copy baseline / value-on-rollout diagnostics
# ---------------------------------------------------------------------------

def horizon_diagnostics(model, value_head, heldout):
    """Rollout error vs copy at horizons 1/2/4/8, action gap, value corr."""
    frames = heldout["frames"]          # (E, T+1, 32, 32)
    actions = heldout["actions"]        # (E, T)
    E, T = actions.shape[0], actions.shape[1]
    nA = model.n_actions
    pred = model.nets["pred"]
    out = {}
    for k in (1, 2, 4, 8):
        # all valid transitions (all episodes, t=0..T-k)
        t_idx = np.arange(0, T - k + 1)
        ft = frames[:, t_idx].reshape(-1, 32, 32)
        z_true_future = model.encode_batch(
            frames[:, t_idx + k].reshape(-1, 32, 32)).astype(np.float64)
        z_t = model.encode_batch(ft).astype(np.float64)
        N = z_t.shape[0]
        ep_grid = np.repeat(np.arange(E), t_idx.size)
        t_grid = np.tile(t_idx, E)
        z_roll = z_t.astype(np.float32)
        for j in range(k):
            a_j = actions[ep_grid, t_grid + j]
            z_roll = pred.forward(
                np.concatenate([z_roll, one_hot(a_j, nA)], axis=1))
        z_roll = z_roll.astype(np.float64)
        y_future = lpe._nearness(
            heldout["pellet"][ep_grid, t_grid + k],
            heldout["agentxy"][ep_grid, t_grid + k],
            VALUE_SIGMA).astype(np.float64)
        v_roll = np.asarray(
            value_head.predict(z_roll.astype(np.float32)),
            dtype=np.float64)
        v_true = np.asarray(
            value_head.predict(z_true_future.astype(np.float32)),
            dtype=np.float64)
        v_copy = np.asarray(
            value_head.predict(z_t.astype(np.float32)), dtype=np.float64)
        pred_mse = float(np.mean((z_roll - z_true_future) ** 2))
        copy_mse = float(np.mean((z_t - z_true_future) ** 2))
        delta_true = z_true_future - z_t
        delta_pred = z_roll - z_t
        denom = (np.linalg.norm(delta_pred, axis=1)
                 * np.linalg.norm(delta_true, axis=1) + 1e-12)
        delta_cos = float(np.mean(
            np.sum(delta_pred * delta_true, axis=1) / denom))

        # Counterfactual first-action MSE gap at horizon k: true suffix kept,
        # first action replaced by each of the 4 other actions.
        err_true = np.mean((z_roll - z_true_future) ** 2, axis=1)
        errs_other = []
        for a_alt in range(nA):
            z_alt = z_t.astype(np.float32)
            z_alt = pred.forward(np.concatenate(
                [z_alt, one_hot(np.full(N, a_alt), nA)], axis=1))
            for j in range(1, k):
                a_j = actions[ep_grid, t_grid + j]
                z_alt = pred.forward(np.concatenate(
                    [z_alt, one_hot(a_j, nA)], axis=1))
            e = np.mean(
                (z_alt.astype(np.float64) - z_true_future) ** 2, axis=1)
            mask = actions[ep_grid, t_grid] != a_alt
            errs_other.append((mask, e))
        # mean over the 4 actions != a_true per sample
        other_sum = np.zeros(N, np.float64)
        other_cnt = np.zeros(N, np.float64)
        for mask, e in errs_other:
            other_sum += np.where(mask, e, 0.0)
            other_cnt += mask.astype(np.float64)
        gap = float(np.mean(other_sum / np.maximum(other_cnt, 1.0) - err_true))

        out[f"horizon{k}"] = {
            "n_samples": int(N),
            "pred_mse": pred_mse,
            "copy_mse": copy_mse,
            "pred_norm_mse": float(pred_mse / (copy_mse + 1e-12)),
            "action_swap_gap_h": gap,
            "value_rollout_corr": _corr(v_roll, y_future),
            "value_rollout_spearman": _spearman(v_roll, y_future),
            "value_rollout_r2": _r2(y_future, v_roll),
            "value_real_future_corr": _corr(v_true, y_future),
            "value_real_future_spearman": _spearman(v_true, y_future),
            "value_real_future_r2": _r2(y_future, v_true),
            "value_copy_corr": _corr(v_copy, y_future),
            "value_copy_r2": _r2(y_future, v_copy),
            "delta_rms_true": float(np.sqrt(np.mean(delta_true ** 2))),
            "delta_rms_pred": float(np.sqrt(np.mean(delta_pred ** 2))),
            "delta_cosine": delta_cos,
        }
    return out


# ---------------------------------------------------------------------------
# Planning failure decomposition (strict learned planner decisions)
# ---------------------------------------------------------------------------

def decomposition_metrics(model, value_head, n_episodes=PLAN_EPISODES,
                          ep_len=PLAN_EP_LEN, plan_seed=PLAN_SEED):
    """Per-decision decomposition of the strict latent planner."""
    view = lpe._PlanningModelView(model, allow_reward=False)
    nA = model.n_actions
    D = model.latent_dim
    pred_net = model.nets["pred"]
    keys_ep = []
    pellets, mean_dists, actions_all = [], [], []
    # accumulators
    acc = {
        "chosen_reward": 0.0, "any_reward": 0.0, "chosen_reward_given_any_n":
            0, "chosen_reward_given_any_k": 0.0,
        "near_gain_chosen": 0.0, "near_gain_best": 0.0,
        "near_regret_1step": 0.0, "near_regret_random_expect": 0.0,
        "agree_chosen_star": 0.0, "agree_vtrue_star": 0.0,
        "agree_vpred_vtrue": 0.0, "agree_vpred_star": 0.0,
        "agree_chosen_vpred": 0.0,
        "pred_mse_env": 0.0, "copy_mse_env": 0.0,
        "true_range": 0.0, "vtrue_range": 0.0, "vpred_range": 0.0,
        "first_iter_score_std": 0.0,
        "h4_near_chosen": 0.0, "h4_near_best": 0.0,
        "h4_regret": 0.0, "h4_oracle_agree": 0.0,
        "h4_pred_score": 0.0, "h4_reward_chosen": 0.0,
        "h4_best_first_nearness_sum": 0.0,
    }
    n_dec = 0
    for ep_i in range(n_episodes):
        world = OrbyWorld(seed=plan_seed + ep_i)
        frame = world.render()
        eaten, dist_sum = 0, 0.0
        for step in range(ep_len):
            seed = lpe._decision_seed(plan_seed, ep_i, step)
            action, info = plan_latent_cem(
                view, frame, value_head=value_head,
                horizon=PLAN_HORIZON, n_samples=PLAN_SAMPLES,
                n_elite=PLAN_ELITE, n_iters=PLAN_ITERS,
                value_score_mode="sum", gamma=PLAN_GAMMA,
                seed=seed, return_info=True)
            action = int(action)

            # --- decomposition at the current true state ---
            z_t = model.encode(frame)
            y_t = float(_nearness(world.agent, world.pellet, VALUE_SIGMA))
            y_next = np.empty(nA, np.float64)
            r_next = np.zeros(nA, np.float64)
            next_frames = []
            for a in range(nA):
                w2 = _clone_world(world)
                f2, r2 = w2.step(a)
                next_frames.append(f2)
                r_next[a] = float(r2 > 0.5)
                y_next[a] = float(
                    _nearness(w2.agent, w2.pellet, VALUE_SIGMA))
            Z_next_real = model.encode_batch(np.stack(next_frames))
            X = np.concatenate(
                [np.tile(z_t[None], (nA, 1)),
                 one_hot(np.arange(nA), nA)], axis=1)
            Z_pred = pred_net.forward(X).astype(np.float32)
            v_true = np.asarray(
                value_head.predict(Z_next_real), np.float64)
            v_pred = np.asarray(value_head.predict(Z_pred), np.float64)
            err_lat = np.mean(
                (Z_pred.astype(np.float64)
                 - Z_next_real.astype(np.float64)) ** 2, axis=1)
            copy_lat = np.mean(
                (z_t[None].astype(np.float64)
                 - Z_next_real.astype(np.float64)) ** 2, axis=1)
            a_star = int(np.argmax(y_next))
            a_vtrue = int(np.argmax(v_true))
            a_vpred = int(np.argmax(v_pred))
            chosen = action

            acc["chosen_reward"] += r_next[chosen]
            acc["any_reward"] += float(np.max(r_next) > 0.5)
            if np.max(r_next) > 0.5:
                acc["chosen_reward_given_any_n"] += 1
                acc["chosen_reward_given_any_k"] += r_next[chosen]
            acc["near_gain_chosen"] += y_next[chosen] - y_t
            acc["near_gain_best"] += y_next[a_star] - y_t
            acc["near_regret_1step"] += y_next[a_star] - y_next[chosen]
            acc["near_regret_random_expect"] += (
                y_next[a_star] - float(np.mean(y_next)))
            acc["agree_chosen_star"] += float(chosen == a_star)
            acc["agree_vtrue_star"] += float(a_vtrue == a_star)
            acc["agree_vpred_vtrue"] += float(a_vpred == a_vtrue)
            acc["agree_vpred_star"] += float(a_vpred == a_star)
            acc["agree_chosen_vpred"] += float(chosen == a_vpred)
            acc["pred_mse_env"] += float(np.mean(err_lat))
            acc["copy_mse_env"] += float(np.mean(copy_lat))
            acc["true_range"] += float(y_next.max() - y_next.min())
            acc["vtrue_range"] += float(v_true.max() - v_true.min())
            acc["vpred_range"] += float(v_pred.max() - v_pred.min())
            acc["first_iter_score_std"] += float(
                info.get("first_iter_score_std") or 0.0)

            # Horizon-4 suffix counterfactual: keep planner suffix, swap the
            # first action, evaluate true nearness sum in the true simulator.
            best_seq = info["best_seq"]
            seqs5 = np.array([[a] + list(best_seq[1:]) for a in range(nA)],
                             dtype=np.int64)
            resp_rng = np.random.default_rng(
                (seed + 999983) % (2 ** 31 - 1))
            ag5, pe5, rw5 = _simulate_candidates(
                world.agent, world.pellet, seqs5, resp_rng)
            near5 = _nearness(ag5, pe5, VALUE_SIGMA).astype(
                np.float64).sum(axis=1)
            rew5 = rw5.sum(axis=1)
            acc["h4_near_chosen"] += near5[chosen]
            acc["h4_near_best"] += near5.max()
            acc["h4_regret"] += near5.max() - near5[chosen]
            acc["h4_oracle_agree"] += float(chosen == int(np.argmax(near5)))
            acc["h4_pred_score"] += float(info["best_score"])
            acc["h4_reward_chosen"] += rew5[chosen]
            n_dec += 1

            actions_all.append(chosen)
            frame, reward = world.step(chosen)
            eaten += int(reward > 0.5)
            dist_sum += float(np.linalg.norm(world.agent - world.pellet))
        pellets.append(int(eaten))
        mean_dists.append(dist_sum / ep_len)

    denom = max(n_dec, 1)
    out = {
        "n_decisions": n_dec,
        "pellets_per_episode": float(np.mean(pellets)),
        "mean_distance_px": float(np.mean(mean_dists)),
        "per_episode_pellets": pellets,
        "mean_distance_per_episode": mean_dists,
        "action_histogram": [
            float(x) for x in
            (np.bincount(np.asarray(actions_all), minlength=5)
             / max(1, len(actions_all)))],
        "planner_reward_rate": acc["chosen_reward"] / denom,
        "oracle_any_reward_rate": acc["any_reward"] / denom,
        "chosen_reward_when_any_rate": (
            acc["chosen_reward_given_any_k"]
            / max(acc["chosen_reward_given_any_n"], 1)),
        "nearness_gain_chosen": acc["near_gain_chosen"] / denom,
        "nearness_gain_best_action": acc["near_gain_best"] / denom,
        "nearness_regret_1step": acc["near_regret_1step"] / denom,
        "nearness_regret_random_expectation":
            acc["near_regret_random_expect"] / denom,
        "argmax_agreement_chosen_vs_star":
            acc["agree_chosen_star"] / denom,
        "argmax_agreement_vtrue_vs_star":
            acc["agree_vtrue_star"] / denom,
        "argmax_agreement_vpred_vs_vtrue":
            acc["agree_vpred_vtrue"] / denom,
        "argmax_agreement_vpred_vs_star":
            acc["agree_vpred_star"] / denom,
        "argmax_agreement_chosen_vs_vpred":
            acc["agree_chosen_vpred"] / denom,
        "pred_next_mse_env": acc["pred_mse_env"] / denom,
        "copy_next_mse_env": acc["copy_mse_env"] / denom,
        "pred_next_norm_mse_env": (
            acc["pred_mse_env"] / (acc["copy_mse_env"] + 1e-12)),
        "true_nearness_range_5actions": acc["true_range"] / denom,
        "value_true_range_5actions": acc["vtrue_range"] / denom,
        "value_pred_range_5actions": acc["vpred_range"] / denom,
        "planner_first_iter_score_std":
            acc["first_iter_score_std"] / denom,
        "h4_chosen_true_nearness_sum": acc["h4_near_chosen"] / denom,
        "h4_best_first_action_nearness_sum":
            acc["h4_near_best"] / denom,
        "h4_first_action_regret": acc["h4_regret"] / denom,
        "h4_first_action_oracle_agreement":
            acc["h4_oracle_agree"] / denom,
        "h4_predicted_score_mean": acc["h4_pred_score"] / denom,
        "h4_predicted_minus_true_nearness_sum": (
            (acc["h4_pred_score"] - acc["h4_near_chosen"]) / denom),
        "h4_chosen_true_reward_sum": acc["h4_reward_chosen"] / denom,
    }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _flatten_metrics(value_diag, horizon, controls, decomp):
    """Flat scalar metric dict for summary aggregation."""
    m = {}
    for k, v in value_diag.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            m[f"val_{k}"] = float(v)
    for k in ("horizon1", "horizon2", "horizon4", "horizon8"):
        for kk, vv in horizon[k].items():
            if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                m[f"{k}_{kk}"] = float(vv)
    for k, v in controls.items():
        if k in ("runs", "summaries"):
            continue
        if isinstance(v, dict) and "pellets_per_episode" in v:
            m[f"plan_{k}_pellets"] = float(v["pellets_per_episode"])
            m[f"plan_{k}_distance"] = float(v["mean_distance_px"])
    for k, v in decomp.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            m[f"decomp_{k}"] = float(v)
    return m


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out",
        default="experiments/sadl_bottleneck_diag/diagnostics.json")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seeds", default="115,116,117")
    parser.add_argument("--max-seconds", type=float, default=1800.0)
    parser.add_argument(
        "--oracle-arms", default="rollout,rollout_action_swap,"
                                 "rollout_action_swap_sadl_residual",
        help="arms on which to run true-dynamics oracle CEM controls")
    args = parser.parse_args(argv)

    if os.path.exists(args.out) and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite existing {args.out} without --overwrite")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if seeds != SEEDS:
        raise ValueError("diagnostic replay requires seeds 115,116,117")
    oracle_arms = [a.strip() for a in args.oracle_arms.split(",") if a.strip()]
    for a in oracle_arms:
        if a not in ARMS:
            raise ValueError(f"unknown arm {a!r}")

    protocol_path = os.path.join(ROOT, PROTOCOL_REL)
    if not os.path.exists(protocol_path):
        raise SystemExit(f"missing declared protocol {PROTOCOL_REL}")
    protocol_sha = v2._sha256(protocol_path)

    # Read-only historical integrity check.
    historical = {}
    for rel, expected in HISTORICAL_HASHES.items():
        path = os.path.join(ROOT, rel)
        if os.path.exists(path):
            actual = v2._sha256(path)
            historical[rel] = {
                "expected": expected, "actual": actual,
                "unchanged": actual == expected}
        else:
            historical[rel] = {
                "expected": expected, "actual": None, "unchanged": False}

    # Frozen v7 reference for replay authenticity checks.
    v7_path = os.path.join(ROOT, "experiments", "sadl_trial_v7",
                           "screening.json")
    with open(v7_path, "r", encoding="utf-8") as f:
        v7_result = json.load(f)
    v7_runs = {
        arm: {int(r["seed"]): r for r in v7_result["arms"][arm]["runs"]}
        for arm in ARMS}

    print(f"collecting training data: {TRAIN_EPISODES} x {TRAIN_EP_LEN} "
          f"(seed {TRAIN_SEED})", flush=True)
    train_data = collect_episodes(
        TRAIN_EPISODES, TRAIN_EP_LEN, seed=TRAIN_SEED)
    heldout = collect_episodes(
        EVAL_EPISODES, EVAL_EP_LEN, seed=EVAL_SEED)

    result = {
        "experiment": "v7 bottleneck decomposition diagnostic (replay of "
                      "seeds 115-117; NOT a formal result)",
        "diagnostic_only": True,
        "note": "No new training variant and no new seed. Replays the "
                "pre-declared v7 arms/configs on seeds 115-117, verifies "
                "exact reproduction of frozen v7 results, then measures "
                "value-head, predictor, CEM-oracle and decision-level "
                "bottlenecks. Oracle controls use simulator state and are "
                "NOT deployable latent planners.",
        "protocol_file": PROTOCOL_REL,
        "protocol_sha256": protocol_sha,
        "script_sha256": v2._sha256(os.path.abspath(__file__)),
        "config": {
            "arms": {a: ARMS[a] for a in ARMS},
            "seeds": seeds,
            "steps": STEPS, "batch": BATCH, "lr": LR, "sigreg_m": SIGREG_M,
            "train_data": {"episodes": TRAIN_EPISODES,
                           "ep_len": TRAIN_EP_LEN, "seed": TRAIN_SEED},
            "heldout_data": {"episodes": EVAL_EPISODES,
                             "ep_len": EVAL_EP_LEN, "seed": EVAL_SEED},
            "pred_samples": PRED_SAMPLES, "pred_seed": PRED_SEED,
            "value_head": {
                "sigma": VALUE_SIGMA, "imagined_latents": VALUE_IMAGINED,
                "max_rollout": 5, "fit_steps": VALUE_STEPS,
                "batch": VALUE_BATCH, "lr": VALUE_LR,
                "hidden": VALUE_HIDDEN, "seed": VALUE_SEED},
            "planning": {
                "episodes": PLAN_EPISODES, "ep_len": PLAN_EP_LEN,
                "plan_seed": PLAN_SEED, "planner": "plan_latent_cem",
                "horizon": PLAN_HORIZON, "n_samples": PLAN_SAMPLES,
                "n_elite": PLAN_ELITE, "n_iters": PLAN_ITERS,
                "gamma": PLAN_GAMMA, "value_score_mode": "sum",
                "strict_view": "encode + nets['pred'] only",
                "decision_seed": "latent_planning_eval._decision_seed"},
            "oracle_arms": oracle_arms,
            "oracle_controls": {
                "true_dyn_true_nearness_cem": "CEM with identical budget; "
                    "candidate sequences simulated with OrbyWorld agent/"
                    "pellet dynamics; score = sum_t nearness(agent_t, "
                    "pellet_t; sigma=8). Simulator state shortcut; "
                    "diagnostic upper bound only.",
                "true_dyn_true_reward_cem": "same true-dynamics CEM; "
                    "score = sum_t eaten_reward_t (0/1). Diagnostic only.",
                "true_dyn_learned_value_cem": "same true-dynamics CEM; each "
                    "candidate step rendered with exact OrbyWorld blobs "
                    "(agent/pellet candidates + shared ball trajectory), "
                    "encoded with online encoder, scored by learned V sum.",
                "true_1step_nearness_greedy": "argmax over 5 actions of "
                    "true 1-step nearness. Diagnostic only.",
                "true_1step_reward_greedy": "eat if any action eats, else "
                    "argmax true 1-step nearness. Diagnostic only.",
                "respawn_stream": "oracle simulator draws pellet respawn "
                    "uniforms from a deterministic per-decision numpy "
                    "Generator seeded by (decision_seed + 424242) for CEM "
                    "iterations / (decision_seed + 999983) for the h4 "
                    "suffix counterfactual; uniform [4,28]^2, rejection "
                    "distance > 6.0, max 20 attempts.",
            },
            "decision_decomposition": {
                "true_next_actions": "for each decision, clone the live "
                    "OrbyWorld (including rng state), step each of the 5 "
                    "actions, encode the returned frame with the online "
                    "encoder; y_next/reward recorded from the cloned world",
                "vtrue": "V(z_next_real(a))",
                "vpred": "V(pred(z_t, a))",
                "star": "argmax_a y_next(a) (1-step true nearness best)",
                "h4_suffix_counterfactual": "fix planner best_seq suffix "
                    "actions 1..3; for each first action a in 0..4 "
                    "simulate [a]+suffix in the true simulator and sum true "
                    "nearness; compare with chosen first action",
            },
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "git_commit": v2._git_commit(),
        },
        "integrity": {"historical_hashes": historical},
        "replay_checks": {
            "train_loss_last_abs_diff": [],
            "latent_geometry_abs_diff": [],
            "planning_pellets_abs_diff": [],
            "per_episode_pellets_exact_match": True,
        },
        "budget": {
            "max_seconds": args.max_seconds,
            "exceeded": False,
            "completed_runs": 0,
            "planned_runs": len(ARMS) * len(seeds),
            "failure_counts": {
                "none": 0, "training_error": 0, "evaluation_error": 0,
                "budget_exceeded": 0},
        },
        "arms": {},
    }

    t_start = time.time()
    for arm in ARMS:
        kwargs = ARMS[arm]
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
                    "error": "wall-clock budget exceeded"})
                continue
            t0 = time.time()
            hist = []
            try:
                model = train_on_data(
                    train_data["frames"], train_data["actions"],
                    train_data["shaped"],
                    pellet_xy=train_data["pellet"],
                    agent_xy=train_data["agentxy"],
                    steps=STEPS, batch=BATCH, seed=seed,
                    log_every=0, sigreg_m=SIGREG_M, history=hist,
                    **kwargs)
            except Exception as e:  # noqa: BLE001
                result["budget"]["failure_counts"]["training_error"] += 1
                print(f"  [{arm}] seed {seed}: training_error {e!r}",
                      flush=True)
                runs.append({
                    "seed": seed, "status": "error",
                    "failure_class": "training_error", "error": repr(e)})
                continue
            t_train = time.time() - t0
            t1 = time.time()
            try:
                value_head, v_info = lpe.build_latent_value(
                    model, train_data, sigma=VALUE_SIGMA,
                    n_imagined=VALUE_IMAGINED, steps=VALUE_STEPS,
                    batch=VALUE_BATCH, lr=VALUE_LR, seed=VALUE_SEED,
                    hidden=VALUE_HIDDEN)
                t_value = time.time() - t1
                ta = time.time()
                # Replay authenticity 1: training loss last step.
                v7_run = v7_runs[arm][seed]
                loss_last = float(hist[-1]["loss"])
                loss_ref = float(
                    v7_run["train_history_summary"]["loss"]["last"])
                loss_diff = abs(loss_last - loss_ref)
                # Replay authenticity 2: held-out geometry metrics.
                diag = lpe.latent_geometry_diagnostics(
                    model, train_data, heldout, value_head,
                    pred_samples=PRED_SAMPLES, pred_seed=PRED_SEED,
                    sigma=VALUE_SIGMA)
                geom_keys = (
                    "pred_mse_1step", "copy_latent_mse_1step",
                    "value_real_corr", "value_imag1_corr",
                    "action_explained_latent_variance_fraction",
                    "predictor_action_to_state_variance_ratio")
                geom_diffs = {
                    k: abs(float(diag[k]) - float(v7_run["metrics"][k]))
                    for k in geom_keys}
                t_diag = time.time() - ta
                tb = time.time()
                # Replay authenticity 3: strict latent planning.
                plan_replay = v2._evaluate_planning(
                    model, value_head, PLAN_EPISODES, PLAN_EP_LEN,
                    PLAN_SEED)
                t_plan = time.time() - tb
                plan_diff = abs(
                    float(plan_replay["pellets_per_episode"])
                    - float(v7_run["metrics"][
                        "latent_value_cem_pellets_per_episode"]))
                ep_exact = bool(
                    np.array_equal(
                        np.asarray(plan_replay["per_episode_pellets"]),
                        np.asarray(v7_run["per_episode_pellets"])))
                t_replay = time.time() - t1

                t2 = time.time()
                val_diag = value_diagnostics(
                    model, value_head, train_data, heldout)
                hor = horizon_diagnostics(model, value_head, heldout)
                t_val_hor = time.time() - t2

                t3 = time.time()
                controls = {"learned_value_cem": plan_replay}
                if arm in oracle_arms:
                    for kind in (
                            "true_dyn_true_nearness_cem",
                            "true_dyn_true_reward_cem",
                            "true_dyn_learned_value_cem",
                            "true_1step_nearness_greedy",
                            "true_1step_reward_greedy"):
                        controls[kind] = _evaluate_oracle_planner(
                            model, value_head, kind, PLAN_EPISODES,
                            PLAN_EP_LEN, PLAN_SEED)
                t_controls = time.time() - t3

                t4 = time.time()
                decomp = decomposition_metrics(
                    model, value_head, PLAN_EPISODES, PLAN_EP_LEN,
                    PLAN_SEED)
                t_decomp = time.time() - t4
            except Exception as e:  # noqa: BLE001
                result["budget"]["failure_counts"]["evaluation_error"] += 1
                print(f"  [{arm}] seed {seed}: evaluation_error {e!r}",
                      flush=True)
                runs.append({
                    "seed": seed, "status": "error",
                    "failure_class": "evaluation_error", "error": repr(e),
                    "train_seconds": t_train})
                continue

            metrics = _flatten_metrics(val_diag, hor, controls, decomp)
            metrics["replay_pred_mse_1step"] = float(diag["pred_mse_1step"])
            metrics["replay_copy_latent_mse_1step"] = float(
                diag["copy_latent_mse_1step"])
            metrics["replay_pred_norm_mse"] = float(
                diag["pred_mse_1step"] / diag["copy_latent_mse_1step"])
            metrics["replay_value_real_corr"] = float(
                diag["value_real_corr"])
            metrics["replay_value_imag1_corr"] = float(
                diag["value_imag1_corr"])
            metrics["decomp_planning_pellets_diff"] = abs(
                float(decomp["pellets_per_episode"])
                - float(plan_replay["pellets_per_episode"]))
            metrics["replay_train_loss_last_diff"] = float(loss_diff)

            result["replay_checks"]["train_loss_last_abs_diff"].append(
                {"arm": arm, "seed": seed, "abs_diff": float(loss_diff)})
            result["replay_checks"]["latent_geometry_abs_diff"].append(
                {"arm": arm, "seed": seed, "abs_diff": geom_diffs})
            result["replay_checks"]["planning_pellets_abs_diff"].append(
                {"arm": arm, "seed": seed, "abs_diff": float(plan_diff)})
            if not ep_exact:
                result["replay_checks"][
                    "per_episode_pellets_exact_match"] = False

            print(
                f"  [{arm}] seed {seed}: train={t_train:.1f}s "
                f"replay={t_replay:.1f}s val/hor={t_val_hor:.1f}s "
                f"controls={t_controls:.1f}s decomp={t_decomp:.1f}s "
                f"loss_diff={loss_diff:.2e} "
                f"plan_diff={plan_diff:.4f} ep_exact={ep_exact} "
                f"pellets={plan_replay['pellets_per_episode']:.4f} "
                f"orth_oracle={controls.get('true_dyn_true_nearness_cem', {}).get('pellets_per_episode', float('nan')):.3f} "
                f"tv_oracle={controls.get('true_dyn_learned_value_cem', {}).get('pellets_per_episode', float('nan')):.3f} "
                f"v_real_next={val_diag['value_real_next_corr']:.3f} "
                f"v_imag1={val_diag['value_imag1_corr']:.3f} "
                f"probe_strong_real={val_diag['probe_mlp_strong_real_real_next_corr']:.3f} "
                f"h8_norm={hor['horizon8']['pred_norm_mse']:.3f}",
                flush=True)
            runs.append({
                "seed": seed,
                "status": "completed",
                "failure_class": "none",
                "param_count": v2._param_count(model),
                "train_seconds": t_train,
                "value_head_seconds": t_value,
                "diagnostics_seconds": t_diag,
                "plan_seconds": t_plan,
                "replay_seconds": t_replay,
                "value_horizon_seconds": t_val_hor,
                "controls_seconds": t_controls,
                "decomposition_seconds": t_decomp,
                "total_seconds": (
                    t_train + t_value + t_diag + t_plan + t_val_hor
                    + t_controls + t_decomp),
                "value_head_train": v_info,
                "replay": {
                    "train_loss_last": loss_last,
                    "train_loss_last_ref": loss_ref,
                    "train_loss_last_abs_diff": float(loss_diff),
                    "latent_geometry_abs_diff": geom_diffs,
                    "planning_pellets": float(
                        plan_replay["pellets_per_episode"]),
                    "planning_pellets_ref": float(
                        v7_run["metrics"][
                            "latent_value_cem_pellets_per_episode"]),
                    "planning_pellets_abs_diff": float(plan_diff),
                    "per_episode_pellets_exact_match": ep_exact,
                },
                "value_diagnostics": val_diag,
                "horizon_diagnostics": hor,
                "planning_controls": controls,
                "decision_decomposition": decomp,
                "metrics": metrics,
                "per_episode_pellets": plan_replay["per_episode_pellets"],
                "action_histogram": plan_replay["action_histogram"],
            })
            result["budget"]["completed_runs"] += 1
            result["budget"]["failure_counts"]["none"] += 1
        result["arms"][arm] = {
            "label": ARM_LABELS[arm],
            "config": {"train_kwargs": kwargs},
            "runs": runs,
            "summary": v2._summary_numeric(runs),
            "cost_summary": v2._cost_summary(runs),
        }

    planned = result["budget"]["planned_runs"]
    completed = result["budget"]["completed_runs"]
    result["budget"]["complete"] = bool(
        completed == planned and not result["budget"]["exceeded"])
    result["budget"]["wall_seconds"] = time.time() - t_start
    # Final read-only re-verification of historical hashes after the run.
    result["integrity"]["historical_hashes_unchanged_after_run"] = all(
        v2._sha256(os.path.join(ROOT, rel)) == expected
        for rel, expected in HISTORICAL_HASHES.items()
        if os.path.exists(os.path.join(ROOT, rel)))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {args.out}", flush=True)

    print("\n=== replay checks ===", flush=True)
    print("max train loss diff:",
          max(x["abs_diff"] for x in
              result["replay_checks"]["train_loss_last_abs_diff"]),
          flush=True)
    print("max geometry diff:",
          max(v for x in result["replay_checks"]["latent_geometry_abs_diff"]
              for v in x["abs_diff"].values()), flush=True)
    print("max planning pellets diff:",
          max(x["abs_diff"] for x in
              result["replay_checks"]["planning_pellets_abs_diff"]),
          flush=True)
    print("per-episode exact:",
          result["replay_checks"]["per_episode_pellets_exact_match"],
          flush=True)
    print("historical unchanged after run:",
          result["integrity"][
              "historical_hashes_unchanged_after_run"], flush=True)
    print("budget:", json.dumps(result["budget"]), flush=True)


if __name__ == "__main__":
    main()
