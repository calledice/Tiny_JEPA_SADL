"""Evaluate a trained world model: latent rollouts, collapse metrics, probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models import WorldModel, effective_rank, participation_ratio
from train_world_model import WindowDataset


def ridge_fit(X: np.ndarray, Y: np.ndarray, alpha: float = 1e-2) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    mu = X.mean(0, keepdims=True)
    sd = X.std(0, keepdims=True).clip(min=1e-6)
    Xs = (X - mu) / sd
    X1 = np.concatenate([Xs, np.ones((len(Xs), 1))], axis=1)
    reg = alpha * np.eye(X1.shape[1])
    reg[-1, -1] = 0.0
    W = np.linalg.solve(X1.T @ X1 + reg, X1.T @ Y)
    return W, mu, sd


def ridge_predict(W, mu, sd, X):
    X = (np.asarray(X, dtype=np.float64) - mu) / sd
    X1 = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    return X1 @ W


def r2_score(Y, P):
    Y = np.asarray(Y, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    ss_res = ((Y - P) ** 2).sum(0)
    ss_tot = ((Y - Y.mean(0, keepdims=True)) ** 2).sum(0)
    return float(np.mean(1.0 - ss_res / np.clip(ss_tot, 1e-8, None)))


def probe(features: np.ndarray, targets: np.ndarray, train_mask: np.ndarray, test_mask: np.ndarray, alpha=1e-2):
    W, mu, sd = ridge_fit(features[train_mask], targets[train_mask], alpha)
    pred = ridge_predict(W, mu, sd, features[test_mask])
    return r2_score(targets[test_mask], pred)


@torch.no_grad()
def rollout_metrics(model, dataset, episodes, rng, horizon=10, n_batches=16, batch=32):
    model.eval()
    mses, coss = [], []
    rew_mae, done_acc = [], []
    for _ in range(n_batches):
        obs, actions, rewards, dones, mask = dataset.sample(batch, horizon, episodes, rng)
        h, z = model.encode_sequence(obs)
        pred = model.rollout(z[:, 0], actions)
        mse = ((pred[:, 1:] - z[:, 1:]).square() * mask[..., None]).sum() / (
            mask.sum().clamp_min(1.0) * z.size(-1)
        )
        cos = F.cosine_similarity(pred[:, 1:], z[:, 1:], dim=-1)
        cos = (cos * mask).sum() / mask.sum().clamp_min(1.0)
        r_pred, d_logit = model.heads(pred[:, :-1].reshape(-1, z.size(-1)))
        r_pred = r_pred.reshape(batch, horizon)
        d_logit = d_logit.reshape(batch, horizon)
        rew_mae.append((((r_pred - rewards).abs() * mask).sum() / mask.sum().clamp_min(1.0)).item())
        done_acc.append((((d_logit > 0).float() == dones).float() * mask).sum().div(mask.sum().clamp_min(1.0)).item())
        mses.append(mse.item())
        coss.append(cos.item())
    model.train()
    return {
        "rollout_mse_h10": float(np.mean(mses)),
        "rollout_cosine_h10": float(np.mean(coss)),
        "rollout_reward_mae_h10": float(np.mean(rew_mae)),
        "rollout_done_acc_h10": float(np.mean(done_acc)),
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = WorldModel(
        use_sadl=bool(cfg.get("use_sadl", False)),
        sigreg_weight=float(cfg.get("sigreg_weight", 0.015)),
        sadl_weight=float(cfg.get("sadl_weight", 0.01)),
        num_proj=int(cfg.get("num_proj", 256)),
    )
    model.load_state_dict(ckpt["model"])
    model.eval()

    dataset = WindowDataset(args.data, seed=args.seed)
    data = np.load(args.data)
    obs = torch.from_numpy(data["obs"].astype(np.float32))
    h_list, z_list = [], []
    for i in range(0, len(obs), 2048):
        h = model.encode(obs[i : i + 2048])
        z = model.project(h)
        h_list.append(h)
        z_list.append(z)
    h_all = torch.cat(h_list).numpy()
    z_all = torch.cat(z_list).numpy()

    # Align frames to action timestamps: episode obs are [s0, s1, ..., sL],
    # while actions/rewards/dones are [a0, ..., a_{L-1}].
    offsets = data["episode_obs_offsets"]
    lengths = data["episode_action_counts"]
    frame_idx = np.concatenate(
        [np.arange(offsets[e] + 1, offsets[e] + 1 + lengths[e]) for e in range(len(lengths))]
    )
    h = h_all[frame_idx]
    z = z_all[frame_idx]

    # Frame-level targets from the observation channels.
    body = data["obs"][frame_idx, 0].astype(np.float32)
    head = data["obs"][frame_idx, 1]
    apples = data["obs"][frame_idx, 2]
    head_rc = np.stack(np.nonzero(head)[1:], axis=1).reshape(-1, 2).astype(np.float32) / 9.0
    actions = data["actions"].astype(np.int64)
    action_oh = np.eye(4, dtype=np.float32)[actions]
    # Nearest-apple relative vector at each frame.
    rel = np.zeros((len(body), 2), dtype=np.float32)
    for i in range(len(body)):
        ys, xs = np.nonzero(apples[i])
        hy, hx = np.nonzero(head[i])[:2]
        if len(ys):
            j = np.argmin(np.abs(ys - hy[0]) + np.abs(xs - hx[0]))
            rel[i, 0] = (ys[j] - hy[0]) / 9.0
            rel[i, 1] = (xs[j] - hx[0]) / 9.0
    occupancy = data["obs"][frame_idx, :3].reshape(len(body), -1).astype(np.float32)

    # Split by episode (first/second half) to avoid frame leakage.
    n_ep = len(lengths)
    frame_ep = np.zeros(len(body), dtype=np.int64)
    pos = 0
    for ep in range(n_ep):
        frame_ep[pos : pos + lengths[ep]] = ep
        pos += lengths[ep]
    train_mask = frame_ep < (n_ep // 2)
    test_mask = ~train_mask

    probes = {}
    for name, feat in (("h", h), ("z", z)):
        probes[f"{name}_head_rc_r2"] = probe(feat, head_rc, train_mask, test_mask)
        probes[f"{name}_nearest_apple_vec_r2"] = probe(feat, rel, train_mask, test_mask)
        probes[f"{name}_obs_r2"] = probe(feat, occupancy, train_mask, test_mask)
        W, mu, sd = ridge_fit(feat[train_mask], action_oh[train_mask], 1e-2)
        pred = ridge_predict(W, mu, sd, feat[test_mask])
        probes[f"{name}_action_acc"] = float((pred.argmax(1) == actions[test_mask]).mean())

    rng = np.random.default_rng(args.seed + 77)
    roll = rollout_metrics(model, dataset, dataset.val_eps, rng)
    h_t = torch.from_numpy(h)
    z_t = torch.from_numpy(z)
    result = {
        "checkpoint": str(args.checkpoint),
        "config": cfg,
        "n_frames": int(len(h)),
        "effective_rank_h": float(effective_rank(h_t)),
        "effective_rank_z": float(effective_rank(z_t)),
        "participation_ratio_h": float(participation_ratio(h_t)),
        "participation_ratio_z": float(participation_ratio(z_t)),
        "probes": probes,
        **roll,
        "train_eval": ckpt.get("eval", {}),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()