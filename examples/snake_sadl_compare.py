"""Pre-registered Snake Stage 1: baseline vs SIGReg vs SIGReg+SADL.

Main environment: SnakeWorld (fixed apples, 8x8 board, 5 apples, 4 actions,
episode ends when all apples are eaten or on collision, no respawn; see
``tiny_jepa/_snake.py``).  See ``experiments/snake_sadl_stage1/protocol.md``.

Arms (paper Table 7 geometry config, original TinyJEPA predictor):
  * baseline:     train_on_data defaults
  * sigreg:       sigreg_weight=0.03
  * sigreg_sadl:  sigreg_weight=0.03 + sadl_weight=0.01, ridge=1e-3,
                  snr=9.0, demand_alpha=0.5, eps=1e-6

Primary metric (paired gate sigreg_sadl vs sigreg):
  * pred_norm_mse (lower is better) = pred_mse_1step / copy_latent_mse_1step
    on 1024 held-out valid transitions sampled with replacement
    (pred_seed=777) from the fixed held-out Snake episodes.

Secondary / descriptive metrics (never gate the verdict):
  * planning: latent_value_cem apples_per_episode / success_rate /
    death_rate on 24x32 fixed Snake episodes (seeds 9000..9023), with
    random and privileged greedy references;
  * representation: H/Z effective rank, top-eigen share, centered energy
    fraction; SADL demand/supply capacities q_reg, q_exc, q, k_exc, k_tr,
    k and bridge_active / sadl_gap at eval and over training;
  * linear probes (ridge) on H and Z for head row/col, direction, length,
    nearest-apple row/col, apples left;
  * prediction/head errors: pellet/agent head px error, reward head MSE and
    correlation, value-head correlations.

Run (pure numpy)::

    python examples/snake_sadl_compare.py --healthcheck --overwrite \
        --out experiments/snake_sadl_stage1/healthcheck.json
    python examples/snake_sadl_compare.py --overwrite \
        --out experiments/snake_sadl_stage1/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import latent_planning_eval as lpe  # noqa: E402
from tiny_jepa import SADLRegularizer, SnakeWorld  # noqa: E402
from tiny_jepa._snake import (  # noqa: E402
    N_ACTIONS,
    collect_episodes,
    greedy_action,
)
from tiny_jepa.model import one_hot  # noqa: E402
from tiny_jepa.planning_latent import LatentValue, plan_latent_cem  # noqa: E402
from tiny_jepa.sigreg import SIGReg  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

STAGE = "snake_sadl_stage1"

DATA_CONFIG = {
    "grid": 8,
    "n_apples": 5,
    "greedy_prob": 0.8,
    "train_episodes": 128,
    "train_ep_len": 32,
    "train_seed": 12345,
    "eval_episodes": 32,
    "eval_ep_len": 32,
    "eval_seed": 54321,
}

TRAIN_CONFIG = {
    "steps": 600,
    "batch": 128,
    "lr": 3e-4,
    "reward_weight": 2.0,
    "dec_weight": 0.25,
    "variance_weight": 1.0,
    "rollout_steps": 0,
    "pred_residual": False,
    "pred_target": "ema",
    "capacity": "default",
    "n_actions": N_ACTIONS,
}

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
ARM_ORDER = ["baseline", "sigreg", "sigreg_sadl"]

FORMAL_SEEDS = list(range(201, 211))
HEALTHCHECK_SEED = 201

PRED_SAMPLES = 1024
PRED_SEED = 777
PROBE_RIDGE = 1e-2

VALUE_CONFIG = {
    "sigma": 8.0,
    "n_imagined": 4000,
    "max_rollout": 5,
    "steps": 1500,
    "batch": 128,
    "lr": 1e-3,
    "seed": 0,
    "hidden": 64,
}

PLAN_CONFIG = {
    "n_episodes": 24,
    "ep_len": 32,
    "plan_seed": 9000,
    "horizon": 4,
    "n_samples": 64,
    "n_elite": 16,
    "n_iters": 3,
    "gamma": 1.0,
}

# Registered code files are hashed in protocol.md and checked by the
# artifact test.  These paths are also listed in results metadata.
REGISTERED_FILES = [
    "tiny_jepa/_snake.py",
    "tiny_jepa/train.py",
    "tiny_jepa/envs.py",
    "tiny_jepa/__init__.py",
    "examples/snake_sadl_compare.py",
    "tests/test_snake.py",
]

ENCODER_DIAG_KEYS = [
    "h_effective_rank", "z_effective_rank",
    "h_top_eigen_share", "z_top_eigen_share",
    "h_centered_energy_fraction", "z_centered_energy_fraction",
    "q_reg", "q_exc", "q", "k_exc", "k_tr", "k",
    "bridge_active", "sadl_gap",
]

PROBE_TARGETS = [
    "head_row", "head_col", "direction", "length",
    "nearest_apple_row", "nearest_apple_col", "apples_left",
]

HISTORY_SCALAR_KEYS = [
    "loss", "pred", "rew", "dec", "var", "pel", "agt", "sig", "roll",
    "sadl", "sadl_gap", "bridge_active", "q", "k", "k_exc", "k_tr",
    "q_exc", "q_reg", "sadl_uses_excitation",
]

PRIMARY_METRICS = {
    "pred_norm_mse": {
        "direction": "lower_is_better",
        "definition": "pred_mse_1step / copy_latent_mse_1step on 1024 "
                      "held-out valid transitions sampled with replacement "
                      "(pred_seed=777)",
    },
    "planning_apples_per_episode": {
        "direction": "higher_is_better",
        "definition": "apples eaten per episode by plan_latent_cem with a "
                      "LatentValue head (strict encode+pred view); horizon=4 "
                      "samples=64 elite=16 iters=3; 24 episodes max 32 steps, "
                      "worlds seeded 9000..9023; secondary/descriptive only",
    },
}


def _git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_hashes():
    return {rel: _sha256(os.path.join(ROOT, rel))
            for rel in REGISTERED_FILES}


def exact_sign_flip_pvalue(diffs):
    """Exact one-sided paired sign-flip permutation p-value."""
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    if n == 0:
        return 1.0
    obs = math.fsum(d.tolist()) / n
    count = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        flipped_mean = math.fsum(
            s * x for s, x in zip(signs, d.tolist())) / n
        if flipped_mean >= obs - 1e-12:
            count += 1
        total += 1
    return float(count / total)


def paired_gate(baseline_vals, sadl_vals, higher_is_better,
                min_improved=8):
    """Pre-registered stable-improvement gate for one paired metric."""
    b = np.asarray(baseline_vals, dtype=np.float64)
    s = np.asarray(sadl_vals, dtype=np.float64)
    if b.shape != s.shape:
        raise ValueError("paired arrays must have the same shape")
    diffs = (s - b) if higher_is_better else (b - s)
    improved = int(np.sum(diffs > 1e-12))
    worsened = int(np.sum(diffs < -1e-12))
    tied = int(len(diffs) - improved - worsened)
    mean_diff = float(np.mean(diffs)) if len(diffs) else float("nan")
    std_diff = (float(np.std(diffs, ddof=1))
                if len(diffs) > 1 else 0.0)
    pvalue = exact_sign_flip_pvalue(diffs)
    return {
        "higher_is_better": bool(higher_is_better),
        "per_seed_diffs_positive_is_improvement": diffs.tolist(),
        "improved_seeds": improved,
        "worsened_seeds": worsened,
        "tied_seeds": tied,
        "mean_difference_improvement": mean_diff,
        "std_difference": std_diff,
        "exact_one_sided_sign_flip_p": pvalue,
        "criterion": {
            "min_strictly_improved_seeds": int(min_improved),
            "require_positive_mean_difference": True,
            "require_p_below": 0.05,
        },
        "stable_improvement": bool(
            improved >= int(min_improved) and mean_diff > 0.0
            and pvalue < 0.05),
    }


def _nearness(pellet_xy, agent_xy, sigma):
    d = np.linalg.norm(pellet_xy - agent_xy, axis=-1)
    return np.exp(-(d ** 2) / (2.0 * sigma * sigma)).astype(np.float32)


def _safe_corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def build_datasets():
    cfg = DATA_CONFIG
    train_data = collect_episodes(
        cfg["train_episodes"], cfg["train_ep_len"],
        seed=cfg["train_seed"], greedy_prob=cfg["greedy_prob"],
        grid=cfg["grid"], n_apples=cfg["n_apples"])
    heldout = collect_episodes(
        cfg["eval_episodes"], cfg["eval_ep_len"],
        seed=cfg["eval_seed"], greedy_prob=cfg["greedy_prob"],
        grid=cfg["grid"], n_apples=cfg["n_apples"])
    return train_data, heldout


def dataset_stats(data):
    lengths = data["lengths"]
    valid = data["valid"]
    return {
        "episodes": int(data["frames"].shape[0]),
        "ep_len": int(data["actions"].shape[1]),
        "valid_transitions": int(valid.sum()),
        "valid_fraction": float(valid.mean()),
        "padded_transitions": int((~valid).sum()),
        "mean_length": float(lengths.mean()),
        "min_length": int(lengths.min()),
        "max_length": int(lengths.max()),
        "success_rate": float(data["success"].mean()),
        "death_wall_rate": float(data["death_wall"].mean()),
        "death_self_rate": float(data["death_self"].mean()),
        "mean_apples_eaten": float(data["apples_eaten"].mean()),
        "eat_transitions": int((data["shaped"] > 0.5).sum()),
        "death_transitions": int((data["shaped"] < -0.5).sum()),
    }


def visited_state_indices(data):
    """(ep, k) for every visited state k=0..L of each episode (no padding)."""
    N = data["frames"].shape[0]
    lengths = data["lengths"]
    eps, ks = [], []
    for e in range(N):
        L = int(lengths[e])
        eps.extend([e] * (L + 1))
        ks.extend(range(L + 1))
    return np.asarray(eps, dtype=int), np.asarray(ks, dtype=int)


def valid_transition_indices(data):
    return np.where(data["valid"])


def history_summary(hist):
    out = {}
    for key in HISTORY_SCALAR_KEYS:
        vals = [float(h[key]) for h in hist if key in h]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        out[f"final_{key}"] = float(arr[-1])
        out[f"mean_{key}"] = float(arr.mean())
        if key in ("sadl_gap", "bridge_active", "sadl_uses_excitation",
                   "sadl_loss", "sig"):
            out[f"max_{key}"] = float(arr.max())
    active = [float(h.get("bridge_active", 0.0)) for h in hist]
    out["bridge_active_fraction"] = float(np.mean(active))
    active_mask = np.asarray(active) > 0.5
    exc = np.asarray([float(h.get("sadl_uses_excitation", 0.0))
                      for h in hist])
    out["uses_excitation_given_active"] = (
        float(exc[active_mask].mean()) if active_mask.any() else 0.0)
    out["n_history_rows"] = int(len(hist))
    return out


def encoder_diagnostics(model, heldout, eval_reg):
    """SADL / geometry diagnostics of H and Z on visited held-out states."""
    eps, ks = visited_state_indices(heldout)
    flat = heldout["frames"][eps, ks]
    h, z = model.encode_with_hidden_batch(flat)
    loss, diag = eval_reg.loss(h, z)
    out = {key: float(diag[key]) for key in ENCODER_DIAG_KEYS}
    out["sadl_loss"] = float(loss)
    out["enc_uses_excitation"] = float(
        diag.get("active_supply") == "excitation")
    out["h_std_mean"] = float(np.mean(np.std(h, axis=0)))
    out["z_std_mean"] = float(np.mean(np.std(z, axis=0)))
    return out, (h, z)


def _ridge_r2(Xtr, Ytr, Xev, Yev, ridge=PROBE_RIDGE):
    """Ridge regression with unpenalized intercept; mean R^2 over columns."""
    Ytr = np.asarray(Ytr, dtype=np.float64)
    if Ytr.ndim == 1:
        Ytr = Ytr[:, None]
    Yev = np.asarray(Yev, dtype=np.float64)
    if Yev.ndim == 1:
        Yev = Yev[:, None]
    Xtr = np.concatenate([np.asarray(Xtr, dtype=np.float64),
                          np.ones((len(Xtr), 1))], axis=1)
    Xev = np.concatenate([np.asarray(Xev, dtype=np.float64),
                          np.ones((len(Xev), 1))], axis=1)
    D = Xtr.shape[1]
    reg = ridge * np.eye(D)
    reg[-1, -1] = 0.0  # unpenalized intercept
    W = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Ytr)
    pred = Xev @ W
    sse = np.sum((pred - Yev) ** 2, axis=0)
    sst = np.sum((Yev - Yev.mean(axis=0)) ** 2, axis=0)
    r2 = np.where(sst > 0, 1.0 - sse / sst, 0.0)
    return float(np.mean(r2))


def linear_probes(model, train_data, heldout, enc_cache=None):
    """Ridge probes reading state labels from H and Z of visited states."""
    # Train probes on valid transition start states (never padded).
    tr_ep, tr_t = valid_transition_indices(train_data)
    ev_ep, ev_t = valid_transition_indices(heldout)
    flat_train = train_data["frames"][tr_ep, tr_t]
    flat_eval = heldout["frames"][ev_ep, ev_t]
    htr, ztr = model.encode_with_hidden_batch(flat_train)
    hev, zev = model.encode_with_hidden_batch(flat_eval)

    def labels(data, e, t):
        hr = data["head_rc"][e, t, 0].astype(np.float64)
        hc = data["head_rc"][e, t, 1].astype(np.float64)
        dr = data["dir_rc"][e, t, 0]
        dc = data["dir_rc"][e, t, 1]
        didx = np.where(dr == -1, 0, np.where(dr == 1, 1,
                         np.where(dc == -1, 2, 3)))
        dummies = one_hot(didx, N_ACTIONS).astype(np.float64)
        return {
            "head_row": hr, "head_col": hc, "direction": dummies,
            "length": data["length"][e, t].astype(np.float64),
            "nearest_apple_row":
                data["nearest_apple_rc"][e, t, 0].astype(np.float64),
            "nearest_apple_col":
                data["nearest_apple_rc"][e, t, 1].astype(np.float64),
            "apples_left": data["apples_left"][e, t].astype(np.float64),
        }

    ytr = labels(train_data, tr_ep, tr_t)
    yev = labels(heldout, ev_ep, ev_t)
    out = {}
    for name in PROBE_TARGETS:
        out[f"probe_h_{name}_r2"] = _ridge_r2(
            htr, ytr[name], hev, yev[name])
        out[f"probe_z_{name}_r2"] = _ridge_r2(
            ztr, ytr[name], zev, yev[name])
    return out


def build_snake_latent_value(model, train_data, cfg=None):
    """Fit LatentValue V(z) on Snake latents (train data only, valid mask).

    Real latents: every visited training state (k=0..L).  Imagined latents:
    rollouts from valid start transitions whose next k steps are all valid.
    Labels: nearness (sigma) of nearest remaining apple to the head.
    """
    cfg = dict(VALUE_CONFIG if cfg is None else cfg)
    sigma = float(cfg["sigma"])
    vis_e, vis_k = visited_state_indices(train_data)
    pos = np.full(train_data["frames"].shape[:2], -1, dtype=int)
    pos[vis_e, vis_k] = np.arange(len(vis_e))
    frames_vis = train_data["frames"][vis_e, vis_k]
    z_vis = model.encode_batch(frames_vis).astype(np.float32)
    y_vis = _nearness(train_data["pellet"][vis_e, vis_k],
                      train_data["agentxy"][vis_e, vis_k], sigma)
    z_list = [z_vis]
    y_list = [y_vis]

    rng = np.random.default_rng(5)
    valid = train_data["valid"]
    T = valid.shape[1]
    vi, vt = valid_transition_indices(train_data)
    pred = model.nets["pred"]
    nA = model.n_actions
    z_im, y_im = [], []
    for _ in range(int(cfg["n_imagined"])):
        j = int(rng.integers(len(vi)))
        ep, t = int(vi[j]), int(vt[j])
        k = int(rng.integers(1, int(cfg["max_rollout"]) + 1))
        if t + k > T or not valid[ep, t:t + k].all():
            continue
        z = z_vis[pos[ep, t]]
        for step in range(k):
            z = pred.forward(np.concatenate(
                [z, one_hot([train_data["actions"][ep, t + step]], nA)[0]]
            )[None])[0]
        z_im.append(z)
        y_im.append(_nearness(train_data["pellet"][ep, t + k],
                              train_data["agentxy"][ep, t + k], sigma))
    if z_im:
        z_list.append(np.asarray(z_im, dtype=np.float32))
        y_list.append(np.asarray(y_im, dtype=np.float32))
    Z = np.concatenate(z_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    v = LatentValue(latent_dim=model.latent_dim, hidden=cfg["hidden"],
                    seed=cfg["seed"])
    v.fit(Z, y, steps=cfg["steps"], batch=cfg["batch"], lr=cfg["lr"],
          seed=cfg["seed"])
    info = {
        "n_real_latents": int(z_vis.shape[0]),
        "n_imagined_latents": int(len(z_im)),
        "sigma": sigma,
        "steps": int(cfg["steps"]),
        "initial_mse": float(v.train_loss[0]) if v.train_loss else None,
        "final_mse": float(v.train_loss[-1]) if v.train_loss else None,
    }
    return v, info


def prediction_diagnostics(model, train_data, heldout, value_head,
                           sigma=VALUE_CONFIG["sigma"],
                           pred_samples=PRED_SAMPLES, pred_seed=PRED_SEED):
    """Held-out valid-transition prediction, head and action diagnostics."""
    vi, vt = valid_transition_indices(heldout)
    rng = np.random.default_rng(pred_seed)
    pick = rng.integers(len(vi), size=pred_samples)
    ep, t = vi[pick], vt[pick]
    ft = heldout["frames"][ep, t]
    fn = heldout["frames"][ep, t + 1]
    fa = heldout["actions"][ep, t]
    nA = model.n_actions
    zt = model.encode_batch(ft)
    zn = model.encode_batch(fn)
    pred_true = model.nets["pred"].forward(
        np.concatenate([zt, one_hot(fa, nA)], axis=1))
    pred_mse = float(np.mean((pred_true - zn) ** 2))
    copy_mse = float(np.mean((zt - zn) ** 2))
    aux_target_p = heldout["pellet"][ep, t]
    aux_target_g = heldout["agentxy"][ep, t]
    pellet_pred = model.nets["pellet"].forward(zt) * 32.0
    agent_pred = model.nets["agenth"].forward(zt) * 32.0
    pellet_err = float(np.mean(np.linalg.norm(
        pellet_pred - aux_target_p, axis=1)))
    agent_err = float(np.mean(np.linalg.norm(
        agent_pred - aux_target_g, axis=1)))
    rew_score = model.nets["reward"].forward(
        np.concatenate([zt, one_hot(fa, nA)], axis=1))[:, 0]
    rew_target = heldout["shaped"][ep, t]
    reward_mse = float(np.mean((rew_score - rew_target) ** 2))
    reward_corr = _safe_corr(rew_score, rew_target)

    # Action-explainable fraction of next-latent residual variance (OLS on
    # training valid transitions).
    tri, trt = valid_transition_indices(train_data)
    Ztr = model.encode_batch(train_data["frames"][tri, trt]).astype(
        np.float64)
    Ztr_next = model.encode_batch(
        train_data["frames"][tri, trt + 1]).astype(np.float64)
    Atr = one_hot(train_data["actions"][tri, trt], nA).astype(np.float64)
    ones = np.ones((len(tri), 1))
    X0 = np.concatenate([Ztr, ones], axis=1)
    X1 = np.concatenate([Ztr, Atr, ones], axis=1)
    r0 = Ztr_next - X0 @ np.linalg.lstsq(X0, Ztr_next, rcond=None)[0]
    r1 = Ztr_next - X1 @ np.linalg.lstsq(X1, Ztr_next, rcond=None)[0]
    action_frac = float(1.0 - np.mean(r1 ** 2) / np.mean(r0 ** 2))

    # Predictor action-to-state variance ratio on the held-out sample.
    K = min(256, pred_samples)
    zs = zt[:K]
    P = np.stack([
        model.nets["pred"].forward(np.concatenate(
            [zs, one_hot(np.full(K, ai, dtype=int), nA)], axis=1))
        for ai in range(nA)], axis=1)
    var_state = float(P.mean(axis=1).var(axis=0).mean())
    var_action = float(((P - P.mean(axis=1, keepdims=True)) ** 2).mean())
    action_var_ratio = float(var_action / (var_state + 1e-12))

    # Value-head readout on real states and 1-step imagined states.
    y_real = _nearness(heldout["pellet"][ep, t],
                       heldout["agentxy"][ep, t], sigma)
    v_real = np.asarray(value_head.predict(zt), dtype=np.float64)
    y_next = _nearness(heldout["pellet"][ep, t + 1],
                       heldout["agentxy"][ep, t + 1], sigma)
    v_imag = np.asarray(value_head.predict(pred_true), dtype=np.float64)
    out = {
        "action_explained_latent_variance_fraction": action_frac,
        "predictor_action_to_state_variance_ratio": action_var_ratio,
        "pred_mse_1step": pred_mse,
        "copy_latent_mse_1step": copy_mse,
        "pred_norm_mse": float(pred_mse / copy_mse) if copy_mse > 0
        else float("nan"),
        "pellet_err_px": pellet_err,
        "agent_err_px": agent_err,
        "reward_mse": reward_mse,
        "reward_corr": reward_corr,
        "value_real_corr": _safe_corr(v_real, y_real),
        "value_imag1_corr": _safe_corr(v_imag, y_next),
        "pred_sample_valid_transitions": int(len(vi)),
        "pred_samples_drawn": int(pred_samples),
    }
    return out


def _decision_seed(plan_seed, episode, step):
    return int((int(plan_seed) * 100003 + int(episode) * 1009
                + int(step)) % (2 ** 31 - 1))


def evaluate_policy_snake(make_action, n_episodes, ep_len, plan_seed,
                          grid=DATA_CONFIG["grid"],
                          n_apples=DATA_CONFIG["n_apples"]):
    apples, steps, success, died, actions_all = [], [], [], [], []
    for i in range(n_episodes):
        world = SnakeWorld(seed=plan_seed + i, grid=grid,
                           n_apples=n_apples)
        frame = world.render()
        act_fn = make_action(i)
        for step in range(ep_len):
            if world.done:
                break
            action = int(act_fn(frame, step))
            if not 0 <= action < N_ACTIONS:
                raise ValueError(f"invalid action {action}")
            actions_all.append(action)
            frame, _ = world.step(action)
        apples.append(int(world.apples_eaten))
        steps.append(int(world.steps))
        success.append(int(world.done_reason == "all_apples"))
        died.append(int(world.done_reason in ("wall", "self")))
    hist = np.bincount(np.asarray(actions_all, dtype=int),
                       minlength=N_ACTIONS)
    hist = (hist / max(1, hist.sum())).astype(float)
    return {
        "apples_per_episode": float(np.mean(apples)),
        "success_rate": float(np.mean(success)),
        "death_rate": float(np.mean(died)),
        "mean_steps": float(np.mean(steps)),
        "per_episode_apples": apples,
        "per_episode_success": success,
        "action_histogram": [float(x) for x in hist],
    }


def evaluate_all_planners_snake(model, value_head, cfg=None):
    cfg = dict(PLAN_CONFIG if cfg is None else cfg)
    ep, ep_len, pseed = cfg["n_episodes"], cfg["ep_len"], cfg["plan_seed"]
    view = lpe._PlanningModelView(model, allow_reward=False)

    def make_cem(ep_i):
        def fn(frame, step):
            return plan_latent_cem(
                view, frame, value_head=value_head,
                horizon=cfg["horizon"], n_samples=cfg["n_samples"],
                n_elite=cfg["n_elite"], n_iters=cfg["n_iters"],
                value_score_mode="sum", gamma=cfg["gamma"],
                seed=_decision_seed(pseed, ep_i, step))
        return fn

    def make_random(ep_i):
        rng = np.random.default_rng(int(pseed) * 100000 + ep_i)
        return lambda frame, step: int(rng.integers(N_ACTIONS))

    # Greedy reference is evaluated separately because it needs privileged
    # access to the simulator state.
    planners = {
        "latent_value_cem": evaluate_policy_snake(
            make_cem, ep, ep_len, pseed),
        "random": evaluate_policy_snake(make_random, ep, ep_len, pseed),
    }
    apples, steps, success, died = [], [], [], []
    for i in range(ep):
        world = SnakeWorld(seed=pseed + i, grid=DATA_CONFIG["grid"],
                           n_apples=DATA_CONFIG["n_apples"])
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
            "decision_seed_formula":
                "(plan_seed*100003 + episode*1009 + step) % (2**31 - 1)",
        },
        "strict_view": "latent_value_cem sees only encode + pred",
    }
    return planners, info


def run_one(seed, arm):
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    t0 = time.time()
    train_data, heldout = build_datasets()
    hist = []
    kwargs = dict(TRAIN_CONFIG)
    kwargs.update(ARMS[arm])
    model = train_on_data(
        train_data["frames"], train_data["actions"], train_data["shaped"],
        pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
        valid=train_data["valid"], seed=seed, history=hist,
        log_every=0, **kwargs)
    train_seconds = time.time() - t0
    t1 = time.time()
    eval_reg = SADLRegularizer(SIGReg(model.latent_dim, m=128, seed=0))
    enc, (h_vis, z_vis) = encoder_diagnostics(model, heldout, eval_reg)
    value_head, value_info = build_snake_latent_value(model, train_data)
    pred = prediction_diagnostics(model, train_data, heldout, value_head)
    probes = linear_probes(model, train_data, heldout)
    eval_seconds = time.time() - t1
    t2 = time.time()
    planners, plan_info = evaluate_all_planners_snake(model, value_head)
    plan_seconds = time.time() - t2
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
    hsum = history_summary(hist)
    metrics["train_loss_final"] = hsum["final_loss"]
    metrics["train_pred_final"] = hsum["final_pred"]
    metrics["train_sig_final"] = hsum.get("final_sig", 0.0)
    metrics["train_sadl_loss_final"] = hsum.get("final_sadl", 0.0)
    metrics["train_sadl_gap_max"] = hsum.get("max_sadl_gap", 0.0)
    metrics["train_bridge_active_fraction"] = hsum[
        "bridge_active_fraction"]
    metrics["train_q_final"] = hsum.get("final_q", 0.0)
    metrics["train_k_final"] = hsum.get("final_k", 0.0)
    metrics["train_k_exc_final"] = hsum.get("final_k_exc", 0.0)
    metrics["train_k_tr_final"] = hsum.get("final_k_tr", 0.0)
    metrics["train_uses_excitation_given_active"] = hsum[
        "uses_excitation_given_active"]
    return {
        "seed": int(seed),
        "arm": arm,
        "train_kwargs": kwargs,
        "train_seconds": float(train_seconds),
        "eval_seconds": float(eval_seconds),
        "plan_seconds": float(plan_seconds),
        "total_seconds": float(train_seconds + eval_seconds + plan_seconds),
        "history_summary": hsum,
        "encoder_diag": enc,
        "prediction_diag": pred,
        "probes": probes,
        "value_head": value_info,
        "planning": planners,
        "planning_info": plan_info,
        "metrics": metrics,
    }


def summarize_runs(runs):
    keys = sorted({k for r in runs for k, v in r["metrics"].items()
                   if isinstance(v, (int, float))
                   and not isinstance(v, bool)})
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


def _nonfinite_paths(obj, prefix=""):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(_nonfinite_paths(v, f"{prefix}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.extend(_nonfinite_paths(v, f"{prefix}[{i}]"))
    elif isinstance(obj, (float, np.floating)):
        if not np.isfinite(obj):
            out.append(prefix)
    return out


def healthcheck_checks(result, train_data, heldout):
    """Self-checks that must pass before the formal batch."""
    checks = {}
    checks["arms_present"] = sorted(result["arms"].keys()) == sorted(
        ARM_ORDER)
    checks["seeds_present"] = (
        result["seeds"] == [HEALTHCHECK_SEED]
        and all(len(result["arms"][a]["runs"]) == 1
                for a in ARM_ORDER))
    runs = {a: result["arms"][a]["runs"][0] for a in ARM_ORDER}
    checks["all_metrics_finite"] = not _nonfinite_paths(
        {a: {"metrics": r["metrics"], "history": r["history_summary"],
             "planning": r["planning"]} for a, r in runs.items()})
    checks["baseline_no_sadl_history"] = "final_sadl" not in \
        runs["baseline"]["history_summary"]
    checks["sigreg_no_sadl_history"] = "final_sadl" not in \
        runs["sigreg"]["history_summary"]
    sadl_hist = runs["sigreg_sadl"]["history_summary"]
    checks["sadl_arm_has_sadl_history"] = "final_sadl" in sadl_hist \
        and "final_q" in sadl_hist and "final_k" in sadl_hist
    checks["train_valid_mask_used"] = bool(
        (train_data["valid"].shape == train_data["actions"].shape)
        and (~train_data["valid"]).any())
    checks["valid_mask_shape"] = bool(
        train_data["valid"].shape == train_data["actions"].shape)
    checks["heldout_valid_mask_shape"] = bool(
        heldout["valid"].shape == heldout["actions"].shape)
    checks["train_padding_present"] = bool((~train_data["valid"]).any())
    checks["greedy_reference_solves_all"] = all(
        runs[a]["planning"]["greedy_reference"]["success_rate"] == 1.0
        for a in ARM_ORDER)
    checks["random_reference_ran"] = all(
        len(runs[a]["planning"]["random"]["per_episode_apples"])
        == PLAN_CONFIG["n_episodes"] for a in ARM_ORDER)
    checks["greedy_reference_ran"] = all(
        len(runs[a]["planning"]["greedy_reference"]["per_episode_apples"])
        == PLAN_CONFIG["n_episodes"] for a in ARM_ORDER)
    checks["action_histograms_normalized"] = all(
        abs(sum(runs[a]["planning"]["latent_value_cem"][
            "action_histogram"]) - 1.0) < 1e-9 for a in ARM_ORDER)
    checks["n_actions_4"] = all(
        len(runs[a]["planning"]["latent_value_cem"]["action_histogram"])
        == N_ACTIONS for a in ARM_ORDER)
    checks["history_rows"] = all(
        runs[a]["history_summary"]["n_history_rows"]
        == TRAIN_CONFIG["steps"] for a in ARM_ORDER)
    checks["passed"] = all(bool(v) for v in checks.values())
    return checks


def compute_contrasts(result):
    seeds = result["seeds"]
    out = {}
    for a, b in (("sigreg_sadl", "sigreg"), ("sigreg_sadl", "baseline"),
                 ("sigreg", "baseline")):
        ra = {int(r["seed"]): r for r in result["arms"][a]["runs"]}
        rb = {int(r["seed"]): r for r in result["arms"][b]["runs"]}
        if any(s not in ra or s not in rb for s in seeds):
            out[f"{a}_vs_{b}"] = {"compared": False}
            continue
        entry = {"compared": True}
        for key in ("pred_norm_mse", "pred_mse_1step",
                    "copy_latent_mse_1step", "planning_apples_per_episode",
                    "planning_success_rate", "planning_death_rate",
                    "h_effective_rank", "z_effective_rank",
                    "z_centered_energy_fraction", "q", "k_exc", "k_tr"):
            va = [ra[s]["metrics"][key] for s in seeds]
            vb = [rb[s]["metrics"][key] for s in seeds]
            if key in ("pred_norm_mse", "pred_mse_1step",
                       "copy_latent_mse_1step", "planning_death_rate"):
                entry[key] = paired_gate(va, vb, higher_is_better=False)
            else:
                entry[key] = paired_gate(va, vb, higher_is_better=True)
        out[f"{a}_vs_{b}"] = entry
    return out


def decide_verdict(result, contrasts):
    """Pre-registered verdict rules (see protocol.md section 5)."""
    seeds = result["seeds"]
    if len(seeds) != len(FORMAL_SEEDS):
        return "INCOMPLETE"
    for arm in ARM_ORDER:
        if [int(r["seed"]) for r in result["arms"][arm]["runs"]] != seeds:
            return "INCOMPLETE"
    gate = contrasts.get("sigreg_sadl_vs_sigreg", {})
    if not gate.get("compared"):
        return "INCOMPLETE"
    sadl_runs = result["arms"]["sigreg_sadl"]["runs"]
    bridge_train = float(np.mean([
        r["metrics"]["train_bridge_active_fraction"] for r in sadl_runs]))
    bridge_eval = int(sum(
        r["metrics"]["bridge_active"] > 0.5 for r in sadl_runs))
    bridge_active_any = bool(bridge_train > 0.0 or bridge_eval > 0)
    if not bridge_active_any:
        return "SNAKE_SADL_BRIDGE_INACTIVE"
    if gate["pred_norm_mse"]["stable_improvement"]:
        return "SNAKE_SADL_PRED_NORM_IMPROVES"
    return "SNAKE_SADL_NO_STABLE_PRED_NORM_IMPROVEMENT"


def run_experiment(seeds, out_path):
    t0 = time.time()
    train_data, heldout = build_datasets()
    data_stats = {
        "train": dataset_stats(train_data),
        "heldout": dataset_stats(heldout),
    }
    result = {
        "stage": STAGE,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "file_hashes": file_hashes(),
        "data_config": DATA_CONFIG,
        "train_config": TRAIN_CONFIG,
        "arms_config": ARMS,
        "primary_metrics": PRIMARY_METRICS,
        "value_config": VALUE_CONFIG,
        "plan_config": PLAN_CONFIG,
        "pred_samples": PRED_SAMPLES,
        "pred_seed": PRED_SEED,
        "probe_ridge": PROBE_RIDGE,
        "seeds": list(seeds),
        "data_stats": data_stats,
        "arms": {arm: {"runs": []} for arm in ARM_ORDER},
    }
    for seed in seeds:
        for arm in ARM_ORDER:
            ts = time.time()
            run = run_one(seed, arm)
            result["arms"][arm]["runs"].append(run)
            print(f"[{STAGE}] seed={seed} arm={arm} "
                  f"pred_norm={run['metrics']['pred_norm_mse']:.4f} "
                  f"plan_apples={run['metrics']['planning_apples_per_episode']:.3f} "
                  f"bridge_train={run['metrics']['train_bridge_active_fraction']:.3f} "
                  f"bridge_eval={run['metrics']['bridge_active']:.0f} "
                  f"({time.time()-ts:.1f}s)", flush=True)
    result["summary"] = {
        arm: summarize_runs(result["arms"][arm]["runs"])
        for arm in ARM_ORDER}
    result["contrasts"] = compute_contrasts(result)
    result["verdict"] = decide_verdict(result, result["contrasts"])
    result["wall_seconds"] = float(time.time() - t0)
    return result


def _strip_timing(result):
    out = json.loads(json.dumps(result))
    out.pop("wall_seconds", None)
    for arm in out.get("arms", {}).values():
        for run in arm.get("runs", []):
            for key in ("train_seconds", "eval_seconds", "plan_seconds",
                        "total_seconds"):
                run.pop(key, None)
    return out


def _max_abs_diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return float("inf"), f"{path}: keys differ"
        m, where = 0.0, ""
        for k in a:
            d, w = _max_abs_diff(a[k], b[k], f"{path}.{k}")
            if d > m:
                m, where = d, w
        return m, where
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return float("inf"), f"{path}: len differs"
        m, where = 0.0, ""
        for i, (x, y) in enumerate(zip(a, b)):
            d, w = _max_abs_diff(x, y, f"{path}[{i}]")
            if d > m:
                m, where = d, w
        return m, where
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)), path
    return (0.0, "") if a == b else (float("inf"), f"{path}: {a!r} != {b!r}")


def healthcheck_parity(health, formal):
    h = _strip_timing(health)
    f = _strip_timing(formal)
    # Compare only the healthcheck seed's runs and arm-independent blocks.
    seed = HEALTHCHECK_SEED
    f_seed = {
        "data_stats": f["data_stats"],
        "arms": {arm: {"runs": [
            r for r in f["arms"][arm]["runs"] if int(r["seed"]) == seed]}
            for arm in ARM_ORDER},
    }
    h_seed = {"data_stats": h["data_stats"], "arms": h["arms"]}
    diff, where = _max_abs_diff(h_seed, f_seed, "seed200")
    exact = (diff == 0.0)
    return {
        "seed": seed,
        "max_abs_diff": float(diff),
        "first_diff_path": where,
        "exact_match": bool(exact),
        "excluded_fields": ["train_seconds", "eval_seconds",
                            "plan_seconds", "total_seconds",
                            "wall_seconds"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--healthcheck", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seeds", default=None)
    args = parser.parse_args(argv)

    out_path = args.out if os.path.isabs(args.out) else os.path.join(
        ROOT, args.out)
    if os.path.exists(out_path) and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite existing {args.out} without --overwrite")

    if args.healthcheck:
        seeds = [HEALTHCHECK_SEED]
    elif args.seeds:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = list(FORMAL_SEEDS)
    if not args.healthcheck and seeds != list(FORMAL_SEEDS):
        raise SystemExit(
            f"formal batch requires seeds {FORMAL_SEEDS}, got {seeds}")

    if not args.healthcheck:
        hc_path = os.path.join(ROOT, "experiments", STAGE,
                               "healthcheck.json")
        if not os.path.exists(hc_path):
            raise SystemExit(f"healthcheck missing: {hc_path}")
        with open(hc_path, "r", encoding="utf-8") as f:
            health = json.load(f)
        if not health.get("healthcheck", {}).get("passed"):
            raise SystemExit("healthcheck did not pass")
        if health.get("file_hashes") != file_hashes():
            raise SystemExit(
                "code hashes changed since healthcheck; rerun healthcheck")

    result = run_experiment(seeds, out_path)
    if args.healthcheck:
        train_data, heldout = build_datasets()
        checks = healthcheck_checks(result, train_data, heldout)
        result["healthcheck"] = checks
        result["verdict"] = None
        print(f"[{STAGE}] healthcheck checks: {checks}", flush=True)
        if not checks["passed"]:
            raise SystemExit("healthcheck self-checks FAILED")
    else:
        parity = healthcheck_parity(health, result)
        result["healthcheck_parity"] = parity
        print(f"[{STAGE}] healthcheck parity: {parity}", flush=True)
        if not parity["exact_match"]:
            raise SystemExit("healthcheck parity FAILED")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"[{STAGE}] wrote {out_path} verdict={result.get('verdict')} "
          f"wall={result['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
