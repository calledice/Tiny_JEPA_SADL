"""Train the JEPA-style Snake world model with SADL on/off."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models import (
    SADLRegularizer,
    WorldModel,
    effective_rank,
    participation_ratio,
)


class WindowDataset:
    def __init__(self, path: Path, train_fraction: float = 0.9, seed: int = 0):
        data = np.load(path)
        self.obs = data["obs"]
        self.actions = data["actions"]
        self.rewards = data["rewards"]
        self.dones = data["dones"]
        self.offsets = data["episode_obs_offsets"]
        self.lengths = data["episode_action_counts"]
        self.action_offsets = np.concatenate([[0], np.cumsum(self.lengths)])[:-1]
        self.n_episodes = len(self.lengths)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(self.n_episodes)
        n_train = max(1, int(round(self.n_episodes * train_fraction)))
        self.train_eps = np.sort(perm[:n_train])
        self.val_eps = np.sort(perm[n_train:]) if n_train < self.n_episodes else np.sort(perm[:max(1, self.n_episodes // 10)])
        self.rng = np.random.default_rng(seed + 1)

    def sample(self, batch_size: int, horizon: int, episodes: np.ndarray, rng: np.random.Generator):
        eps = rng.choice(episodes, size=batch_size, replace=True)
        obs_w = np.zeros((batch_size, horizon + 1, *self.obs.shape[1:]), dtype=np.float32)
        act_w = np.zeros((batch_size, horizon), dtype=np.int64)
        rew_w = np.zeros((batch_size, horizon), dtype=np.float32)
        done_w = np.zeros((batch_size, horizon), dtype=np.float32)
        mask = np.zeros((batch_size, horizon), dtype=np.float32)
        for i, ep in enumerate(eps):
            L = int(self.lengths[ep])
            start = int(rng.integers(0, max(1, L - horizon + 1))) if L >= horizon else 0
            take = min(horizon, L - start)
            off = int(self.offsets[ep])
            aoff = int(self.action_offsets[ep])
            frames = self.obs[off + start : off + start + take + 1].astype(np.float32)
            obs_w[i, : take + 1] = frames
            if take + 1 < horizon + 1:
                obs_w[i, take + 1 :] = frames[-1]
            if take > 0:
                act_w[i, :take] = self.actions[aoff + start : aoff + start + take]
                rew_w[i, :take] = self.rewards[aoff + start : aoff + start + take]
                done_w[i, :take] = self.dones[aoff + start : aoff + start + take]
                mask[i, :take] = 1.0
        return (
            torch.from_numpy(obs_w),
            torch.from_numpy(act_w),
            torch.from_numpy(rew_w),
            torch.from_numpy(done_w),
            torch.from_numpy(mask),
        )


def make_batches(dataset, n_batches, batch_size, horizon, episodes, seed):
    rng = np.random.default_rng(seed)
    return [
        dataset.sample(batch_size, horizon, episodes, rng) for _ in range(n_batches)
    ]


def forward_loss(model: WorldModel, batch, reward_weight=0.5, done_weight=0.5):
    obs, actions, rewards, dones, mask = batch
    h, z = model.encode_sequence(obs)
    pred = model.predict_next(
        z[:, :-1].reshape(-1, z.size(-1)), actions.reshape(-1)
    ).reshape(z.size(0), z.size(1) - 1, z.size(-1))
    target = z[:, 1:].detach()
    m = mask.unsqueeze(-1)
    pred_loss = ((pred - target).square() * m).sum() / m.sum().clamp_min(1.0) / z.size(-1)

    r_pred, d_logit = model.heads(z[:, :-1].reshape(-1, z.size(-1)))
    r_pred = r_pred.reshape(z.size(0), -1)
    d_logit = d_logit.reshape(z.size(0), -1)
    reward_loss = (((r_pred - rewards).square() * mask).sum() / mask.sum().clamp_min(1.0))
    done_loss = (
        F.binary_cross_entropy_with_logits(d_logit, dones, reduction="none") * mask
    ).sum() / mask.sum().clamp_min(1.0)

    reg = model.regularizer(h, z)
    loss = pred_loss + reward_weight * reward_loss + done_weight * done_loss + reg.loss
    with torch.no_grad():
        cos = F.cosine_similarity(pred, target, dim=-1)
        cos = (cos * mask).sum() / mask.sum().clamp_min(1.0)
        done_acc = (((d_logit > 0).float() == dones).float() * mask).sum() / mask.sum().clamp_min(1.0)
    return loss, {
        "loss": float(loss.detach()),
        "pred_loss": float(pred_loss.detach()),
        "reward_loss": float(reward_loss.detach()),
        "done_loss": float(done_loss.detach()),
        "latent_cosine": float(cos.detach()),
        "done_acc": float(done_acc.detach()),
        "sigreg": float(reg.output_loss.detach()),
        "sadl_bridge": float(reg.bridge_loss.detach()),
        "sadl_active": float(reg.bridge_active.detach()),
        "input_capacity": float(reg.input_capacity.detach()),
        "canonical_capacity": float(reg.canonical_capacity.detach()),
        "mincut_capacity": float(reg.mincut_capacity.detach()),
        "target_health": float(reg.target_health.detach()),
        "output_excitation": float(reg.output_excitation_capacity.detach()),
        "er_h": float(reg.effective_rank_h.detach()),
        "er_z": float(reg.effective_rank_z.detach()),
    }


@torch.no_grad()
def evaluate(model: WorldModel, batches, device):
    model.eval()
    sums: dict[str, float] = {}
    n = 0
    h_all, z_all = [], []
    for batch in batches:
        batch = tuple(x.to(device) for x in batch)
        _, stats = forward_loss(model, batch)
        for k, v in stats.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
        obs = batch[0]
        h, z = model.encode_sequence(obs)
        h_all.append(h.reshape(-1, h.size(-1)))
        z_all.append(z.reshape(-1, z.size(-1)))
    sums = {k: v / n for k, v in sums.items()}
    h_cat = torch.cat(h_all, dim=0)
    z_cat = torch.cat(z_all, dim=0)
    sums["er_h_pooled"] = float(effective_rank(h_cat))
    sums["er_z_pooled"] = float(effective_rank(z_cat))
    sums["pr_h_pooled"] = float(participation_ratio(h_cat))
    sums["pr_z_pooled"] = float(participation_ratio(z_cat))
    model.train()
    return sums


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-windows", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--use-sadl", action="store_true")
    ap.add_argument("--sigreg-weight", type=float, default=0.015)
    ap.add_argument("--sadl-weight", type=float, default=0.01)
    ap.add_argument("--num-proj", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("TORCH_THREADS", "8")))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cpu")

    dataset = WindowDataset(args.data, seed=args.seed)
    val_batches = make_batches(
        dataset, 12, args.batch_windows, args.horizon, dataset.val_eps, args.seed + 999
    )
    val_batches = [tuple(x.to(device) for x in b) for b in val_batches]

    model = WorldModel(
        use_sadl=args.use_sadl,
        sigreg_weight=args.sigreg_weight,
        sadl_weight=args.sadl_weight,
        num_proj=args.num_proj,
    ).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    def lr_at(step: int) -> float:
        if args.warmup > 0 and step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    history = {"train": [], "eval": [], "config": config}
    train_rng = np.random.default_rng(args.seed + 123)
    t0 = time.time()
    best_val = float("inf")
    for step in range(args.steps):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        batch = dataset.sample(
            args.batch_windows, args.horizon, dataset.train_eps, train_rng
        )
        batch = tuple(x.to(device) for x in batch)
        loss, stats = forward_loss(model, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        stats["step"] = step
        stats["lr"] = lr_at(step)
        history["train"].append(stats)
        if step % 25 == 0:
            print(
                f"[wm {args.seed} sadl={args.use_sadl}] step {step}/{args.steps} "
                f"loss {stats['loss']:.4f} pred {stats['pred_loss']:.4f} "
                f"cos {stats['latent_cosine']:.3f} sadl {stats['sadl_bridge']:.3f} "
                f"er_h {stats['er_h']:.1f} er_z {stats['er_z']:.1f}",
                flush=True,
            )
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = evaluate(model, val_batches, device)
            ev["step"] = step + 1
            ev["wall_time"] = time.time() - t0
            history["eval"].append(ev)
            print(
                f"[wm {args.seed} sadl={args.use_sadl}] EVAL step {step+1} "
                f"pred {ev['pred_loss']:.4f} rew {ev['reward_loss']:.4f} "
                f"done {ev['done_acc']:.3f} er_h {ev['er_h_pooled']:.1f} "
                f"er_z {ev['er_z_pooled']:.1f} sadl {ev['sadl_bridge']:.3f}",
                flush=True,
            )
            if ev["loss"] < best_val:
                best_val = ev["loss"]
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": config,
                        "eval": ev,
                        "step": step + 1,
                    },
                    args.out / "best.pt",
                )

    torch.save(
        {
            "model": model.state_dict(),
            "config": config,
            "eval": history["eval"][-1] if history["eval"] else {},
            "step": args.steps,
        },
        args.out / "final.pt",
    )
    with open(args.out / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    final = history["eval"][-1] if history["eval"] else {}
    with open(args.out / "metrics.json", "w") as f:
        json.dump(
            {
                "config": config,
                "final": final,
                "wall_time_sec": time.time() - t0,
            },
            f,
            indent=2,
        )
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()