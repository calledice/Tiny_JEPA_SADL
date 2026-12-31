"""Two-stage training protocol: independent JEPA, then PPO transfer.

The separation is intentional and is the central experimental contract:

1. **JEPA pretraining** uses ``train_on_data`` with the opt-in CNN world
   model.  Its objective contains the action-conditioned latent prediction,
   reward/done auxiliary heads and optional SIGReg/SADL geometry terms.  It
   never imports or differentiates a PPO objective.
2. **PPO transfer** loads a trained checkpoint, copies only the convolutional
   encoder trunk (``H``, not the JEPA projector ``Z``) and trains the policy.
   ``frozen`` skips the encoder optimizer and backward pass; ``finetune``
   updates the encoder at a separate learning rate.  The JEPA predictor and
   target encoder are not part of the policy graph.

The runner writes per-run artifacts incrementally and merges them into one
``results.json``.  Representation, prediction and policy metrics are kept as
separate entries so that SADL effects can be attributed to a stage rather than
to a coupled training loss.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ._snake import collect_episodes
from .cnn import CNNEncoderBackbone
from .model import TinyJEPA, one_hot, to_patches
from .ppo import encoder_from_world_model, train_ppo
from .sadl import SADLRegularizer, effective_rank
from .sigreg import SIGReg
from .train import _done_from_valid, train_on_data

JEPA_ARM_NAMES = ("sadl_off", "sadl_on")
PPO_ENCODER_MODES = ("scratch", "frozen", "finetune")
SCHEMA_VERSION = 1

PROTOCOL = {
    "stages": [
        "independent_jepa_pretraining",
        "independent_ppo_transfer",
    ],
    "ppo_in_world_model_loss": False,
    "encoder_site_for_ppo": "h",
    "projector_in_ppo": False,
    "predictor_in_ppo": False,
    "target_encoder_in_ppo": False,
    "encoder_modes": list(PPO_ENCODER_MODES),
    "jepa_arms": list(JEPA_ARM_NAMES),
}


def default_config():
    """Return a complete, JSON-serialisable staged-experiment config.

    The defaults are a small *pilot* configuration, not a tuned recipe.  Use
    explicit overrides for a powered comparison; the tests and smoke run use
    even smaller values.
    """
    return {
        "seeds": [0, 1],
        "data": {
            "train_episodes": 16,
            "train_ep_len": 32,
            "train_seed": 12345,
            "greedy_prob": 0.8,
            "eval_episodes": 4,
            "eval_ep_len": 32,
            "eval_seed": 54321,
            "grid": 8,
            "n_apples": 5,
        },
        "jepa": {
            "steps": 16,
            "batch": 16,
            "lr": 3e-4,
            "lr_warmup": 0,
            "lr_schedule": "constant",
            "encoder_dim": 128,
            "latent_dim": 128,
            "action_dim": 32,
            "pred_hidden": 256,
            "reward_weight": 2.0,
            "dec_weight": 0.25,
            "variance_weight": 1.0,
            "rollout_steps": 0,
            "sigreg_weight": 0.03,
            "sigreg_m": 128,
            "sigreg_seed": 0,
            "sadl_ridge": 1e-3,
            "sadl_snr": 9.0,
            "sadl_demand_alpha": 0.5,
            "sadl_eps": 1e-6,
            "jepa_loss": "mse",
            "smooth_l1_beta": 1.0,
            "done_weight": 0.5,
            "arms": {
                "sadl_off": {"sadl_weight": 0.0},
                "sadl_on": {"sadl_weight": 0.01},
            },
        },
        "ppo": {
            "steps": 512,
            "n_envs": 8,
            "rollout": 16,
            "epochs": 2,
            "minibatch": 32,
            "lr": 5e-4,
            "encoder_lr": 1e-4,
            "gamma": 0.995,
            "gae_lambda": 0.95,
            "clip": 0.2,
            "vf_coef": 0.5,
            "ent_coef": 0.003,
            "max_grad": 0.5,
            "shaping": 0.2,
            "curriculum": True,
            "adaptive_curriculum": False,
            "curriculum_threshold": 0.8,
            "curriculum_window": 200,
            "curriculum_min_steps": 24576,
            "random_layouts": True,
            "step_penalty": 0.0,
            "win_bonus": 0.0,
            "max_steps": 120,
            "head_hidden": 128,
            "n_actions": 4,
            "grid": 8,
            "n_apples": 5,
            "layout_ids": None,
            "eval_every_updates": 2,
            "eval_episodes": 4,
            "eval_layouts": None,
        },
    }


def _deep_update(base, overrides):
    out = copy.deepcopy(base)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def merge_config(base, overrides=None):
    """Recursively merge ``overrides`` into a copy of ``base``."""
    return _deep_update(base, overrides or {})


def to_jsonable(obj):
    """Convert NumPy values and non-finite floats into strict JSON values."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_jsonable(value), indent=2, ensure_ascii=False,
                   allow_nan=False) + "\n",
        encoding="utf-8")


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None


def _log(log_fn, message):
    if log_fn is not None:
        log_fn(message)


def _git_commit():
    root = Path(__file__).resolve().parents[1]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root,
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def _utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def collect_staged_datasets(cfg):
    """Collect deterministic offline Snake train/held-out trajectory sets."""
    data_cfg = cfg["data"]
    train_data = collect_episodes(
        int(data_cfg["train_episodes"]), int(data_cfg["train_ep_len"]),
        seed=int(data_cfg["train_seed"]),
        greedy_prob=float(data_cfg["greedy_prob"]),
        grid=int(data_cfg["grid"]), n_apples=int(data_cfg["n_apples"]))
    heldout = collect_episodes(
        int(data_cfg["eval_episodes"]), int(data_cfg["eval_ep_len"]),
        seed=int(data_cfg["eval_seed"]),
        greedy_prob=float(data_cfg["greedy_prob"]),
        grid=int(data_cfg["grid"]), n_apples=int(data_cfg["n_apples"]))
    return train_data, heldout


def dataset_stats(data):
    """Compact data summary used for provenance in results.json."""
    valid = np.asarray(data["valid"], dtype=bool)
    lengths = np.asarray(data["lengths"])
    return {
        "episodes": int(data["frames"].shape[0]),
        "ep_len": int(data["actions"].shape[1]),
        "valid_transitions": int(valid.sum()),
        "valid_fraction": float(valid.mean()) if valid.size else 0.0,
        "mean_length": float(lengths.mean()) if lengths.size else 0.0,
        "min_length": int(lengths.min()) if lengths.size else 0,
        "max_length": int(lengths.max()) if lengths.size else 0,
        "success_rate": float(np.asarray(data["success"], dtype=float).mean()),
        "grid": int(data["grid"]),
        "n_apples": int(data["n_apples"]),
        "n_actions": int(data["n_actions"]),
    }


def _valid_indices(data):
    return np.where(np.asarray(data["valid"], dtype=bool))


def _visited_indices(data):
    lengths = np.asarray(data["lengths"], dtype=int)
    episodes, steps = [], []
    for episode, length in enumerate(lengths):
        episodes.extend([episode] * (int(length) + 1))
        steps.extend(range(int(length) + 1))
    return np.asarray(episodes, dtype=int), np.asarray(steps, dtype=int)


def _chunks(n, chunk):
    chunk = int(chunk)
    if chunk <= 0:
        raise ValueError("encode_chunk must be positive")
    for start in range(0, int(n), chunk):
        yield slice(start, min(start + chunk, int(n)))


def _encode_batch_chunked(model, frames, chunk):
    frames = np.asarray(frames, dtype=np.float32)
    parts = [model.encode_batch(frames[s]) for s in _chunks(len(frames), chunk)]
    return np.concatenate(parts, axis=0).astype(np.float32)


def _encode_with_hidden_chunked(model, frames, chunk):
    frames = np.asarray(frames, dtype=np.float32)
    hs, zs = [], []
    for part in _chunks(len(frames), chunk):
        h, z = model.encode_with_hidden_batch(frames[part])
        hs.append(h)
        zs.append(z)
    return (np.concatenate(hs, axis=0).astype(np.float32),
            np.concatenate(zs, axis=0).astype(np.float32))


def _target_z_chunked(target_encoder, frames, chunk):
    frames = np.asarray(frames, dtype=np.float32)
    parts = []
    for part in _chunks(len(frames), chunk):
        parts.append(target_encoder.forward(to_patches(frames[part])))
    return np.concatenate(parts, axis=0).astype(np.float32)


def _safe_corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    value = float(np.corrcoef(a, b)[0, 1])
    return value if math.isfinite(value) else None


def _ridge_r2(Xtr, Ytr, Xev, Yev, ridge=1e-2):
    """Ridge regression with an unpenalised intercept; mean R^2 over targets."""
    Ytr = np.asarray(Ytr, dtype=np.float64)
    Yev = np.asarray(Yev, dtype=np.float64)
    if Ytr.ndim == 1:
        Ytr = Ytr[:, None]
    if Yev.ndim == 1:
        Yev = Yev[:, None]
    Xtr = np.asarray(Xtr, dtype=np.float64)
    Xev = np.asarray(Xev, dtype=np.float64)
    Xtr = np.concatenate([Xtr, np.ones((len(Xtr), 1))], axis=1)
    Xev = np.concatenate([Xev, np.ones((len(Xev), 1))], axis=1)
    reg = float(ridge) * np.eye(Xtr.shape[1])
    reg[-1, -1] = 0.0
    weights = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Ytr)
    pred = Xev @ weights
    sse = np.sum((pred - Yev) ** 2, axis=0)
    sst = np.sum((Yev - Yev.mean(axis=0)) ** 2, axis=0)
    r2 = np.zeros_like(sse)
    varying = sst > 0.0
    r2[varying] = 1.0 - sse[varying] / sst[varying]
    value = float(np.mean(r2))
    return value if math.isfinite(value) else None


def _probe_labels(data, episodes, steps):
    labels = data
    head = np.asarray(labels["head_rc"][episodes, steps], dtype=np.float64)
    dr = labels["dir_rc"][episodes, steps, 0]
    dc = labels["dir_rc"][episodes, steps, 1]
    direction_index = np.where(
        dr == -1, 0, np.where(dr == 1, 1, np.where(dc == -1, 2, 3)))
    direction = one_hot(direction_index, 4).astype(np.float64)
    return {
        "head_row": head[:, 0],
        "head_col": head[:, 1],
        "direction": direction,
        "length": np.asarray(labels["length"][episodes, steps],
                             dtype=np.float64),
        "nearest_apple_row":
            np.asarray(labels["nearest_apple_rc"][episodes, steps, 0],
                       dtype=np.float64),
        "nearest_apple_col":
            np.asarray(labels["nearest_apple_rc"][episodes, steps, 1],
                       dtype=np.float64),
        "apples_left": np.asarray(labels["apples_left"][episodes, steps],
                                  dtype=np.float64),
    }


def _effective_rank_metrics(values, prefix):
    stats = effective_rank(values)
    return {
        f"{prefix}_effective_rank": float(stats["effective_rank"]),
        f"{prefix}_top_eigen_share": float(stats["top_eigen_share"]),
        f"{prefix}_centered_energy_fraction":
            float(stats["centered_energy_fraction"]),
        f"{prefix}_std_mean": float(np.mean(np.std(values, axis=0))),
    }


def _probe_metrics(model, train_data, heldout, encode_chunk):
    train_ep, train_t = _valid_indices(train_data)
    eval_ep, eval_t = _valid_indices(heldout)
    train_frames = train_data["frames"][train_ep, train_t]
    eval_frames = heldout["frames"][eval_ep, eval_t]
    htr, ztr = _encode_with_hidden_chunked(model, train_frames, encode_chunk)
    hev, zev = _encode_with_hidden_chunked(model, eval_frames, encode_chunk)
    ytr = _probe_labels(train_data, train_ep, train_t)
    yev = _probe_labels(heldout, eval_ep, eval_t)
    out = {}
    h_r2, z_r2 = [], []
    for name in ytr:
        h_value = _ridge_r2(htr, ytr[name], hev, yev[name])
        z_value = _ridge_r2(ztr, ytr[name], zev, yev[name])
        out[f"probe_h_{name}_r2"] = h_value
        out[f"probe_z_{name}_r2"] = z_value
        if h_value is not None:
            h_r2.append(h_value)
        if z_value is not None:
            z_r2.append(z_value)
    out["probe_h_mean_r2"] = float(np.mean(h_r2)) if h_r2 else None
    out["probe_z_mean_r2"] = float(np.mean(z_r2)) if z_r2 else None
    return out


def _cosine_mean(a, b):
    denom = (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    value = float(np.mean(np.sum(a * b, axis=1) / denom))
    return value if math.isfinite(value) else None


def evaluate_jepa(model, train_data, heldout, *, target_encoder=None,
                  eval_reg=None, encode_chunk=128, max_pred_samples=512,
                  pred_seed=777):
    """Evaluate representation, prediction, auxiliary heads and EMA geometry.

    All encodings are chunked to avoid holding the full CNN im2col cache for a
    large held-out set.  Prediction MSE is reported against both the online
    encoder and (when supplied) the EMA target encoder, plus a copy-latent
    baseline.  ``pred_mse_ema_1step`` / ``pred_norm_mse_ema`` are the primary
    world-model metrics for the EMA-trained model; the online variants are
    kept for explicit separation of representation drift from prediction.
    """
    if int(max_pred_samples) < 1:
        raise ValueError("max_pred_samples must be positive")
    ep, t = _visited_indices(heldout)
    frames_vis = heldout["frames"][ep, t]
    h_vis, z_vis = _encode_with_hidden_chunked(
        model, frames_vis, encode_chunk)
    metrics = {}
    metrics.update(_effective_rank_metrics(h_vis, "h"))
    metrics.update(_effective_rank_metrics(z_vis, "z"))
    metrics.update(_probe_metrics(model, train_data, heldout, encode_chunk))

    # Held-out one-step prediction.  Sampling is done once and shared by all
    # comparisons so the online/EMA/copy baselines see identical transitions.
    vi, vt = _valid_indices(heldout)
    rng = np.random.default_rng(int(pred_seed))
    sample_size = min(int(max_pred_samples), len(vi))
    pick = rng.integers(len(vi), size=sample_size)
    sample_ep, sample_t = vi[pick], vt[pick]
    ft = heldout["frames"][sample_ep, sample_t]
    fn = heldout["frames"][sample_ep, sample_t + 1]
    fa = heldout["actions"][sample_ep, sample_t]
    zt = _encode_batch_chunked(model, ft, encode_chunk)
    zn = _encode_batch_chunked(model, fn, encode_chunk)
    pred = np.asarray(model.predict_batch(zt, fa), dtype=np.float32)

    def _mse(a, b):
        return float(np.mean((a - b) ** 2))

    online_mse = _mse(pred, zn)
    online_copy = _mse(zt, zn)
    metrics["pred_mse_online_1step"] = online_mse
    metrics["copy_latent_mse_online_1step"] = online_copy
    metrics["pred_norm_mse_online"] = (
        float(online_mse / online_copy) if online_copy > 0.0 else None)
    metrics["pred_cosine_online"] = _cosine_mean(pred, zn)
    if target_encoder is not None:
        ztgt = _target_z_chunked(target_encoder, fn, encode_chunk)
        ema_mse = _mse(pred, ztgt)
        ema_copy = _mse(zt, ztgt)
        metrics["pred_mse_ema_1step"] = ema_mse
        metrics["copy_latent_mse_ema_1step"] = ema_copy
        metrics["pred_norm_mse_ema"] = (
            float(ema_mse / ema_copy) if ema_copy > 0.0 else None)
        metrics["pred_cosine_ema"] = _cosine_mean(pred, ztgt)
        # Online-vs-EMA alignment and EMA target geometry on the same frames.
        target_ft = _target_z_chunked(target_encoder, ft, encode_chunk)
        z_rms = float(np.sqrt(np.mean(zt * zt)))
        t_rms = float(np.sqrt(np.mean(target_ft * target_ft)))
        metrics["online_ema_z_mse"] = _mse(zt, target_ft)
        metrics["online_ema_z_cosine"] = _cosine_mean(zt, target_ft)
        metrics["online_ema_z_rms_ratio"] = (
            float(z_rms / (t_rms + 1e-12)))
        metrics.update(_effective_rank_metrics(target_ft, "ema_z"))
    else:
        for key in ("pred_mse_ema_1step", "copy_latent_mse_ema_1step",
                    "pred_norm_mse_ema", "pred_cosine_ema",
                    "online_ema_z_mse", "online_ema_z_cosine",
                    "online_ema_z_rms_ratio"):
            metrics[key] = None
    # Primary aliases: EMA is the default JEPA target; fall back to online only
    # when no target encoder is available (e.g. a bare loaded checkpoint).
    primary = ("ema" if target_encoder is not None else "online")
    metrics["pred_mse_1step"] = metrics[f"pred_mse_{primary}_1step"]
    metrics["copy_latent_mse_1step"] = metrics[
        f"copy_latent_mse_{primary}_1step"]
    metrics["pred_norm_mse"] = metrics[f"pred_norm_mse_{primary}"]
    metrics["pred_primary_target"] = primary

    n_actions = int(model.n_actions)
    pa = np.concatenate([zt, one_hot(fa, n_actions)], axis=1)
    reward_pred = np.asarray(
        model.nets["reward"].forward(pa), dtype=np.float64).ravel()
    reward_target = np.asarray(
        heldout["shaped"][sample_ep, sample_t], dtype=np.float64)
    metrics["reward_mse"] = float(np.mean((reward_pred - reward_target) ** 2))
    metrics["reward_corr"] = _safe_corr(reward_pred, reward_target)
    if "done" in model.nets:
        logits = np.asarray(
            model.nets["done"].forward(pa), dtype=np.float64).ravel()
        y = np.asarray(
            _done_from_valid(heldout["valid"])[sample_ep, sample_t],
            dtype=np.float64)
        metrics["done_bce"] = float(
            np.mean(np.logaddexp(0.0, logits) - y * logits))
        pred_pos = logits > 0.0
        pos = y > 0.5
        metrics["done_acc"] = float(np.mean(pred_pos == pos))
        metrics["done_positive_rate"] = float(np.mean(pos))
        recall = float(np.mean(pred_pos[pos])) if pos.any() else None
        specificity = float(np.mean(~pred_pos[~pos])) if (~pos).any() else None
        metrics["done_recall"] = recall
        metrics["done_specificity"] = specificity
        metrics["done_balanced_acc"] = (
            float(0.5 * (recall + specificity))
            if recall is not None and specificity is not None else None)
    else:
        for key in ("done_bce", "done_acc", "done_positive_rate",
                    "done_recall", "done_specificity", "done_balanced_acc"):
            metrics[key] = None

    if eval_reg is None:
        eval_reg = SADLRegularizer(
            SIGReg(int(model.latent_dim), m=128, seed=0))
    sadl_loss, diag = eval_reg.loss(h_vis, z_vis)
    metrics["sadl_loss"] = float(sadl_loss)
    for key in ("sadl_gap", "bridge_active", "q_reg", "q_exc", "q",
                "k_exc", "k_tr", "k"):
        metrics[key] = float(diag[key])
    metrics["n_visited_states"] = int(len(ep))
    metrics["pred_samples"] = int(sample_size)
    return metrics


def summarize_history(history):
    """Final/mean training diagnostics, including optional SADL metrics."""
    if not history:
        return {"n_steps": 0}
    keys = sorted({
        key for row in history for key, value in row.items()
        if key != "step" and isinstance(value, (int, float, np.number))
        and not isinstance(value, (bool, np.bool_))
    })
    out = {"n_steps": int(len(history))}
    for key in keys:
        values = [float(row[key]) for row in history if key in row]
        if not values:
            continue
        out[f"final_{key}"] = values[-1]
        out[f"mean_{key}"] = float(np.mean(values))
    active = [float(row.get("bridge_active", 0.0)) for row in history]
    if any(v > 0.0 for v in active) or "bridge_active" in history[0]:
        out["bridge_active_fraction"] = float(np.mean(active))
        mask = np.asarray(active) > 0.5
        exc = np.asarray([
            float(row.get("sadl_uses_excitation", 0.0))
            for row in history])
        out["uses_excitation_given_active"] = (
            float(exc[mask].mean()) if mask.any() else 0.0)
    return out


def _jepa_train_kwargs(cfg, arm):
    if arm not in JEPA_ARM_NAMES:
        raise ValueError(f"unknown JEPA arm {arm!r}")
    jcfg = copy.deepcopy(cfg["jepa"])
    arms = jcfg.pop("arms", {}) or {}
    if arm in arms:
        jcfg.update(arms[arm])
    allowed = set(inspect.signature(train_on_data).parameters)
    unknown = sorted(set(jcfg) - allowed)
    if unknown:
        raise ValueError(
            "unknown jepa config keys: " + ", ".join(unknown))
    return jcfg


def _jepa_run_job(cfg, out_dir_str, seed, arm):
    """Execute one JEPA run in a worker process and save its artifacts."""
    out_dir = Path(out_dir_str)
    train_data, heldout = collect_staged_datasets(cfg)
    arm_kwargs = _jepa_train_kwargs(cfg, arm)
    sadl_enabled = float(arm_kwargs.get("sadl_weight", 0.0)) > 0.0
    history = []
    holder = {}
    t0 = time.time()
    model = train_on_data(
        train_data["frames"], train_data["actions"], train_data["shaped"],
        pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
        valid=train_data["valid"], seed=seed, history=history, log_every=0,
        trainer_out=holder, architecture="cnn",
        n_actions=int(train_data["n_actions"]), **arm_kwargs)
    train_seconds = time.time() - t0
    target_encoder = holder.get("trainer").enc_tgt
    t1 = time.time()
    metrics = evaluate_jepa(
        model, train_data, heldout, target_encoder=target_encoder,
        max_pred_samples=int(cfg.get("eval_pred_samples", 512)))
    eval_seconds = time.time() - t1
    run_dir = out_dir / "jepa" / arm / f"seed_{seed}"
    checkpoint = run_dir / "model.npz"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(checkpoint))
    entry = {
        "arm": arm,
        "seed": int(seed),
        "sadl_enabled": sadl_enabled,
        "checkpoint": checkpoint.relative_to(out_dir).as_posix(),
        "metrics": metrics,
        "history_summary": summarize_history(history),
        "train_kwargs": arm_kwargs,
        "train_seconds": float(train_seconds),
        "eval_seconds": float(eval_seconds),
    }
    _write_json(run_dir / "metrics.json", entry)
    _write_json(run_dir / "history.json", history)
    _write_json(run_dir / "run.json", entry)
    return entry


def _run_jepa_stage(cfg, out_dir, existing, overwrite, log_fn, jobs=1):
    entries = {
        (entry["arm"], int(entry["seed"])): entry for entry in existing}
    pending = []
    for seed in [int(s) for s in cfg["seeds"]]:
        for arm in JEPA_ARM_NAMES:
            key = (arm, seed)
            run_dir = out_dir / "jepa" / arm / f"seed_{seed}"
            checkpoint = run_dir / "model.npz"
            metrics_path = run_dir / "metrics.json"
            entry_path = run_dir / "run.json"
            if (not overwrite and checkpoint.is_file()
                    and metrics_path.is_file() and entry_path.is_file()):
                entry = _read_json(entry_path)
                if entry is not None:
                    entries[key] = entry
                    _log(log_fn, f"[jepa] reuse {arm} seed={seed}")
                    continue
            pending.append((seed, arm))
    for seed, arm in pending:
        kwargs = _jepa_train_kwargs(cfg, arm)
        _log(log_fn, f"[jepa] train {arm} seed={seed} "
                     f"steps={kwargs.get('steps')}")
    if pending:
        if int(jobs) > 1 and len(pending) > 1:
            with ProcessPoolExecutor(
                    max_workers=min(int(jobs), len(pending))) as pool:
                futures = {
                    pool.submit(_jepa_run_job, cfg, str(out_dir), seed, arm):
                        (seed, arm) for seed, arm in pending}
                for future in as_completed(futures):
                    seed, arm = futures[future]
                    entry = future.result()
                    entries[(arm, seed)] = entry
                    metrics = entry["metrics"]
                    _log(log_fn, f"[jepa] done {arm} seed={seed} "
                                 f"pred_norm_ema="
                                 f"{metrics.get('pred_norm_mse_ema')} "
                                 f"h_rank={metrics.get('h_effective_rank')}")
        else:
            for seed, arm in pending:
                entry = _jepa_run_job(cfg, str(out_dir), seed, arm)
                entries[(arm, seed)] = entry
                metrics = entry["metrics"]
                _log(log_fn, f"[jepa] done {arm} seed={seed} "
                             f"pred_norm_ema="
                             f"{metrics.get('pred_norm_mse_ema')} "
                             f"h_rank={metrics.get('h_effective_rank')}")
    return sorted(entries.values(),
                  key=lambda e: (int(e["seed"]), JEPA_ARM_NAMES.index(e["arm"])))


def _ppo_entry(seed, mode, arm, encoder_source, entry, elapsed):
    eval_metrics = entry["final_eval"]
    return {
        "mode": mode,
        "arm": arm,
        "seed": int(seed),
        "encoder_source": encoder_source,
        "encoder_trainable": bool(
            entry["actor_critic"].encoder_trainable),
        "freeze_encoder": bool(mode == "frozen"),
        "final_eval": eval_metrics,
        "history": entry["history"],
        "ppo_config": entry["history"].get("config", {}),
        "n_updates": int(entry["n_updates"]),
        "global_steps": int(entry["global_steps"]),
        "wall_time_sec": float(entry.get("wall_time_sec", elapsed)),
    }


def _ppo_train_kwargs(cfg):
    ppo_cfg = copy.deepcopy(cfg["ppo"])
    allowed = set(inspect.signature(train_ppo).parameters)
    # These are passed explicitly per run.
    for key in ("history", "log_fn", "encoder_lr", "seed", "freeze_encoder"):
        ppo_cfg.pop(key, None)
    unknown = sorted(set(ppo_cfg) - allowed)
    if unknown:
        raise ValueError("unknown ppo config keys: " + ", ".join(unknown))
    return ppo_cfg


def _ppo_run_job(cfg, out_dir_str, jepa_entry, seed, mode, arm):
    """Execute one PPO transfer run in a worker process."""
    out_dir = Path(out_dir_str)
    ppo_cfg = _ppo_train_kwargs(cfg)
    if mode == "scratch":
        run_dir = out_dir / "ppo" / "scratch" / f"seed_{seed}"
    else:
        run_dir = out_dir / "ppo" / mode / arm / f"seed_{seed}"
    result_path = run_dir / "run.json"
    encoder_source = None
    policy_seed = int(seed) + int(cfg.get("ppo_seed_offset", 0))
    if mode == "scratch":
        encoder = CNNEncoderBackbone(
            encoder_dim=int(cfg["jepa"]["encoder_dim"]),
            seed=policy_seed + 100003)
        encoder_lr = None
        freeze = False
    else:
        if jepa_entry is None:
            raise ValueError(
                f"missing JEPA run for arm={arm} seed={seed}; run the "
                "jepa stage first")
        checkpoint = out_dir / jepa_entry["checkpoint"]
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        model = TinyJEPA.load(str(checkpoint))
        encoder = encoder_from_world_model(model)
        encoder_source = jepa_entry["checkpoint"]
        encoder_lr = float(ppo_cfg.get("encoder_lr", 1e-4))
        freeze = bool(mode == "frozen")
    t0 = time.time()
    history = {}
    out = train_ppo(
        encoder, seed=policy_seed, history=history, freeze_encoder=freeze,
        encoder_lr=encoder_lr, log_fn=None, **ppo_cfg)
    elapsed = time.time() - t0
    entry = _ppo_entry(seed, mode, arm, encoder_source, out, elapsed)
    _write_json(result_path, entry)
    return entry


def _run_ppo_stage(cfg, out_dir, jepa_entries, existing, overwrite, log_fn,
                   jobs=1):
    by_key = {
        (entry["arm"], int(entry["seed"])): entry for entry in jepa_entries}
    ppo_cfg = _ppo_train_kwargs(cfg)
    entries = {
        (entry["mode"], entry["arm"], int(entry["seed"])): entry
        for entry in existing}
    tasks = []
    for seed in [int(s) for s in cfg["seeds"]]:
        tasks.append((seed, "scratch", None))
        for arm in JEPA_ARM_NAMES:
            for mode in ("frozen", "finetune"):
                tasks.append((seed, mode, arm))
    pending = []
    for seed, mode, arm in tasks:
        key = (mode, arm, seed)
        if mode == "scratch":
            run_dir = out_dir / "ppo" / "scratch" / f"seed_{seed}"
        else:
            run_dir = out_dir / "ppo" / mode / arm / f"seed_{seed}"
        result_path = run_dir / "run.json"
        if not overwrite and result_path.is_file():
            entry = _read_json(result_path)
            if entry is not None:
                entries[key] = entry
                _log(log_fn, f"[ppo] reuse {mode} arm={arm} seed={seed}")
                continue
        pending.append((seed, mode, arm))
    for seed, mode, arm in pending:
        _log(log_fn, f"[ppo] train {mode} arm={arm} seed={seed} "
                     f"steps={ppo_cfg.get('steps')}")
    if pending:
        if int(jobs) > 1 and len(pending) > 1:
            with ProcessPoolExecutor(
                    max_workers=min(int(jobs), len(pending))) as pool:
                futures = {
                    pool.submit(
                        _ppo_run_job, cfg, str(out_dir),
                        by_key.get((arm, seed)), seed, mode, arm):
                        (seed, mode, arm) for seed, mode, arm in pending}
                for future in as_completed(futures):
                    seed, mode, arm = futures[future]
                    entry = future.result()
                    entries[(mode, arm, seed)] = entry
                    _log(log_fn, f"[ppo] done {mode} arm={arm} "
                                 f"seed={seed} win="
                                 f"{entry['final_eval']['success_rate']:.3f}")
        else:
            for seed, mode, arm in pending:
                entry = _ppo_run_job(
                    cfg, str(out_dir), by_key.get((arm, seed)), seed, mode,
                    arm)
                entries[(mode, arm, seed)] = entry
                _log(log_fn, f"[ppo] done {mode} arm={arm} seed={seed} "
                             f"win={entry['final_eval']['success_rate']:.3f}")
    mode_order = {name: i for i, name in enumerate(PPO_ENCODER_MODES)}
    arm_order = {None: -1, "sadl_off": 0, "sadl_on": 1}
    return sorted(
        entries.values(),
        key=lambda e: (int(e["seed"]), mode_order[e["mode"]],
                       arm_order.get(e["arm"], 99)))


def _normalise_stages(stages):
    if stages == "all":
        return ("jepa", "ppo")
    if isinstance(stages, str):
        stages = (stages,)
    stages = tuple(stages)
    if not stages or any(s not in ("jepa", "ppo") for s in stages):
        raise ValueError("stages must be 'jepa', 'ppo', 'all' or a sequence")
    return stages


def run_staged_experiment(config=None, out_dir="experiments/jepa_ppo_staged",
                          stages=("jepa", "ppo"), overwrite=False,
                          log_fn=print, jobs=1):
    """Run or resume the two-stage protocol and write ``results.json``.

    ``stages=("jepa", "ppo")`` runs the complete protocol.  Passing only
    ``("ppo",)`` resumes policy training from existing JEPA checkpoints;
    passing only ``("jepa",)`` refreshes pretraining/evaluation artifacts.
    ``overwrite`` forces matching runs to execute again, leaving other runs
    in the same output directory intact.
    ``jobs > 1`` runs independent JEPA / PPO jobs in worker processes; artifact
    paths and the resulting schema are identical to the sequential path.
    """
    cfg = merge_config(default_config(), config or {})
    stages = _normalise_stages(stages)
    jobs = int(jobs)
    if jobs < 1:
        raise ValueError("jobs must be >= 1")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    existing = _read_json(results_path) or {}
    train_data, heldout = collect_staged_datasets(cfg)
    results = {
        "schema_version": SCHEMA_VERSION,
        "protocol": copy.deepcopy(PROTOCOL),
        "config": cfg,
        "data_stats": {
            "train": dataset_stats(train_data),
            "heldout": dataset_stats(heldout),
        },
        "jepa": list(existing.get("jepa", [])),
        "policy": list(existing.get("policy", [])),
        "git_commit": _git_commit(),
        "updated_utc": _utc_now(),
    }
    _write_json(out_dir / "config.json", cfg)
    if "jepa" in stages:
        results["jepa"] = _run_jepa_stage(
            cfg, out_dir, results["jepa"], bool(overwrite), log_fn,
            jobs=jobs)
        results["updated_utc"] = _utc_now()
        _write_json(results_path, results)
    if "ppo" in stages:
        if not results["jepa"]:
            raise ValueError(
                "PPO stage requires JEPA entries; run stages=('jepa','ppo')")
        # Ensure every requested JEPA checkpoint is actually present.
        for entry in results["jepa"]:
            checkpoint = out_dir / entry["checkpoint"]
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
        results["policy"] = _run_ppo_stage(
            cfg, out_dir, results["jepa"], results["policy"],
            bool(overwrite), log_fn, jobs=jobs)
        results["updated_utc"] = _utc_now()
        _write_json(results_path, results)
    if "created_utc" not in results:
        results["created_utc"] = results["updated_utc"]
    _write_json(results_path, results)
    return results
