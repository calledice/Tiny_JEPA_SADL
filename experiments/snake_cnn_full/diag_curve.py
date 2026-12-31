"""Full-budget CNN training diagnostic with held-out learning curve.

Mirrors ``tiny_jepa.train.train_on_data`` (same model construction, sampling and
``_Trainer.step`` calls) and additionally evaluates cheap held-out metrics at a
few checkpoints.  This is a diagnostic helper, not the formal experiment entry
point.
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
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "examples"))

import snake_sadl_compare as s1  # noqa: E402
from tiny_jepa.model import TinyJEPA, to_patches, one_hot  # noqa: E402
from tiny_jepa.train import (  # noqa: E402
    _Trainer, _sample, _done_from_valid,
)
from tiny_jepa.sadl import effective_rank  # noqa: E402


def enable_chunked_encoding(model, chunk=256):
    orig_batch = model.encode_batch
    orig_hidden = model.encode_with_hidden_batch

    def encode_batch(frames):
        frames = np.asarray(frames, dtype=np.float32)
        if frames.shape[0] <= chunk:
            return orig_batch(frames)
        return np.concatenate([
            orig_batch(frames[i:i + chunk])
            for i in range(0, frames.shape[0], chunk)], axis=0)

    def encode_with_hidden_batch(frames):
        frames = np.asarray(frames, dtype=np.float32)
        if frames.shape[0] <= chunk:
            return orig_hidden(frames)
        parts = [orig_hidden(frames[i:i + chunk])
                 for i in range(0, frames.shape[0], chunk)]
        return (np.concatenate([p[0] for p in parts], axis=0),
                np.concatenate([p[1] for p in parts], axis=0))

    model.encode_batch = encode_batch
    model.encode_with_hidden_batch = encode_with_hidden_batch
    return model


def encode_tgt_chunked(enc_tgt, frames, chunk=256):
    frames = np.asarray(frames, dtype=np.float32)
    parts = []
    for i in range(0, frames.shape[0], chunk):
        parts.append(enc_tgt.forward(to_patches(frames[i:i + chunk])))
    return np.concatenate(parts, axis=0)


def eval_snapshot(model, trainer, train_data, heldout, step):
    vi, vt = s1.valid_transition_indices(heldout)
    rng = np.random.default_rng(s1.PRED_SEED)
    pick = rng.integers(len(vi), size=s1.PRED_SAMPLES)
    ep, t = vi[pick], vt[pick]
    ft = heldout["frames"][ep, t]
    fn = heldout["frames"][ep, t + 1]
    fa = heldout["actions"][ep, t]
    nA = model.n_actions
    zt = model.encode_batch(ft)
    zn = model.encode_batch(fn)
    pred = model.nets["pred"].forward(
        np.concatenate([zt, one_hot(fa, nA)], axis=1))
    pred_mse = float(np.mean((pred - zn) ** 2))
    copy_mse = float(np.mean((zt - zn) ** 2))
    # online vs EMA target (chunked)
    zt_tgt = encode_tgt_chunked(trainer.enc_tgt, ft)
    zn_tgt = encode_tgt_chunked(trainer.enc_tgt, fn)
    ema_online_mse_cur = float(np.mean((zt - zt_tgt) ** 2))
    ema_online_mse_next = float(np.mean((zn - zn_tgt) ** 2))
    # done head
    vi_all, vt_all = s1.valid_transition_indices(heldout)
    flat = heldout["frames"][vi_all, vt_all]
    acts = heldout["actions"][vi_all, vt_all]
    z = model.encode_batch(flat)
    pa = np.concatenate([z, one_hot(acts, nA)], axis=1)
    logits = np.asarray(model.nets["done"].forward(pa), dtype=np.float64).ravel()
    y = _done_from_valid(heldout["valid"])[vi_all, vt_all].astype(np.float64)
    bce = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
    p = logits > 0
    pos = y > 0.5
    rec = float(np.mean(p[pos])) if pos.any() else float("nan")
    spec = float(np.mean(~p[~pos])) if (~pos).any() else float("nan")
    # probes (full encode)
    probes = s1.linear_probes(model, train_data, heldout)
    # effective rank on visited heldout states
    ev_e, ev_k = s1.visited_state_indices(heldout)
    h, ze = model.encode_with_hidden_batch(heldout["frames"][ev_e, ev_k])
    hstat = effective_rank(h.astype(np.float64))
    zstat = effective_rank(ze.astype(np.float64))
    out = {
        "step": int(step),
        "pred_mse_1step": pred_mse,
        "copy_latent_mse_1step": copy_mse,
        "pred_norm_mse": pred_mse / copy_mse if copy_mse > 0 else float("nan"),
        "online_ema_mse_cur": ema_online_mse_cur,
        "online_ema_mse_next": ema_online_mse_next,
        "done_bce": bce,
        "done_recall": rec,
        "done_specificity": spec,
        "done_balanced_acc": 0.5 * (rec + spec),
        "h_effective_rank": float(hstat["effective_rank"]),
        "z_effective_rank": float(zstat["effective_rank"]),
    }
    out.update({k: float(v) for k, v in probes.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--schedule", default="constant",
                    choices=["constant", "cosine"])
    ap.add_argument("--seed", type=int, default=501)
    ap.add_argument("--rollout-steps", type=int, default=0)
    ap.add_argument("--rollout-weight", type=float, default=1.0)
    ap.add_argument("--data-episodes", type=int, default=None,
                    help="override train episodes (default frozen 128)")
    ap.add_argument("--checkpoints", default="1,150,300,450,600")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    train_cfg = dict(s1.TRAIN_CONFIG)
    if args.data_episodes is not None:
        s1.DATA_CONFIG = dict(s1.DATA_CONFIG)
        s1.DATA_CONFIG["train_episodes"] = int(args.data_episodes)
    train_data, heldout = s1.build_datasets()

    frames = np.asarray(train_data["frames"], dtype=np.float32)
    actions = np.asarray(train_data["actions"], dtype=int)
    shaped = np.asarray(train_data["shaped"], dtype=np.float32)
    pellet_xy = np.asarray(train_data["pellet"], dtype=np.float32)
    agent_xy = np.asarray(train_data["agentxy"], dtype=np.float32)
    valid = np.asarray(train_data["valid"], dtype=bool)
    d = {
        "frames": frames, "actions": actions, "shaped": shaped,
        "binary": (shaped > 0.5).astype(np.float32),
        "pellet_xy": pellet_xy, "agent_xy": agent_xy,
        "valid": valid, "done": _done_from_valid(valid),
    }
    model = TinyJEPA(
        latent_dim=128, n_actions=s1.N_ACTIONS, seed=args.seed,
        pred_residual=True, capacity="default", architecture="cnn",
        encoder_dim=128, action_dim=32, pred_hidden=256)
    trainer = _Trainer(
        model, lr=args.lr, sigreg_weight=0.0, sigreg_m=128, sigreg_seed=0,
        sadl_weight=0.0, reward_weight=2.0, dec_weight=0.25,
        variance_weight=1.0, rollout_steps=args.rollout_steps,
        rollout_weight=args.rollout_weight, pred_target="ema",
        jepa_loss="mse", smooth_l1_beta=1.0, done_weight=0.5)
    enable_chunked_encoding(model)
    rng = np.random.default_rng(args.seed)
    ckpts = sorted(set(int(x) for x in args.checkpoints.split(",")))
    curve = []
    t0 = time.time()
    history = []
    for step in range(1, args.steps + 1):
        if args.schedule != "constant" or args.warmup > 0:
            s = step - 1
            if args.warmup > 0 and s < args.warmup:
                trainer.opt.lr = args.lr * (s + 1) / args.warmup
            elif args.schedule == "cosine":
                progress = (s - args.warmup) / max(1, args.steps - args.warmup)
                progress = min(1.0, max(0.0, progress))
                trainer.opt.lr = args.lr * (
                    0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress)))
            else:
                trainer.opt.lr = args.lr
        seq = None
        if args.rollout_steps > 0:
            sft, sfa_seq, sfn_seq, sh, px, ax, done_t = s1_sample_seq(
                d, args.batch, args.rollout_steps, rng)
            ft, fa, fn = sft, sfa_seq[:, 0], sfn_seq[:, 0]
            seq = (sfa_seq, sfn_seq)
        else:
            ft, fa, fn, sh, px, ax, done_t = _sample(
                d, args.batch, rng, eat_frac=0.0, return_done=True)
        rft, rfa, _, rsh, _, _, _ = _sample(
            d, args.batch, rng, eat_frac=0.5, return_done=True)
        stats = trainer.step(ft, fa, fn, sh, rft, rfa, rsh, px, ax,
                             aux_weight=1.0, seq=seq, done=done_t)
        history.append({"step": step, **{k: float(v) for k, v in stats.items()}})
        if step in ckpts:
            train_dt = time.time() - t0
            ev = eval_snapshot(model, trainer, train_data, heldout, step)
            ev["train_seconds"] = float(train_dt)
            ev["train_pred_loss_last"] = float(stats["pred"])
            ev["train_loss_last"] = float(stats["loss"])
            curve.append(ev)
            print(f"[diag] step={step} pred_norm={ev['pred_norm_mse']:.4f} "
                  f"pred={ev['pred_mse_1step']:.4f} copy={ev['copy_latent_mse_1step']:.4f} "
                  f"done_bal={ev['done_balanced_acc']:.4f} "
                  f"hrank={ev['h_effective_rank']:.2f} zrank={ev['z_effective_rank']:.2f} "
                  f"ema_mse_cur={ev['online_ema_mse_cur']:.4f} "
                  f"ema_mse_next={ev['online_ema_mse_next']:.4f} ({train_dt:.1f}s)",
                  flush=True)
    out = {
        "config": vars(args),
        "train_config": train_cfg,
        "data_stats": {"train_valid": int(valid.sum()),
                       "heldout_valid": int(heldout["valid"].sum())},
        "curve": curve,
        "history": history,
        "wall_seconds": float(time.time() - t0),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, allow_nan=True)
    print(f"[diag] wrote {args.out} wall={out['wall_seconds']:.1f}s", flush=True)


def s1_sample_seq(d, B, H, rng):
    from tiny_jepa.train import _sample_seq
    return _sample_seq(d, B, H, rng, return_done=True)


if __name__ == "__main__":
    main()
