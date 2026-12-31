"""PPO on Snake, optionally using a frozen world-model encoder."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import Encoder
from snake_env import SnakeEnv, sample_layout


class VecSnake:
    def __init__(
        self,
        n_envs: int,
        layout_ids: list[int],
        max_steps: int = 120,
        seed: int = 0,
        shaping: float = 0.0,
        curriculum: bool = False,
        random_layouts: bool = False,
    ) -> None:
        self.envs = [SnakeEnv(max_steps=max_steps) for _ in range(n_envs)]
        self.layout_ids = list(layout_ids)
        self.shaping = float(shaping)
        self.curriculum = bool(curriculum)
        self.random_layouts = bool(random_layouts)
        self.apple_budget = 4
        self.rng = random.Random(seed)
        for i, env in enumerate(self.envs):
            env.seed(seed + i)
            self._reset_one(env, self.layout_ids[i % len(self.layout_ids)])
        self.n_envs = n_envs

    def _next_layout(self) -> int:
        return self.rng.choice(self.layout_ids)

    def _reset_one(self, env: SnakeEnv, layout_id: int) -> np.ndarray:
        if self.random_layouts:
            obs = env.reset(apples=sample_layout(self.rng))
        else:
            obs = env.reset(layout_id=layout_id)
        if self.curriculum and self.apple_budget < len(env.apples):
            keep = set(self.rng.sample(sorted(env.apples), self.apple_budget))
            env.apples = keep
            obs = env.observation()
        return obs

    def set_progress(self, progress: float) -> None:
        if not self.curriculum:
            return
        # 1 apple -> 2 -> 3 -> 4 over the first 75% of training.
        self.apple_budget = 1 + min(3, int(4.0 * max(0.0, min(1.0, progress / 0.75))))

    def reset(self) -> np.ndarray:
        obs = []
        for env in self.envs:
            obs.append(self._reset_one(env, self._next_layout()))
        return np.stack(obs)

    def step(self, actions: np.ndarray):
        obs, rewards, dones, infos = [], [], [], []
        for env, action in zip(self.envs, actions):
            old_potential = -min(
                abs(env.body[0][0] - r) + abs(env.body[0][1] - c) for r, c in env.apples
            ) if env.apples else 0.0
            o, r, terminated, truncated, info = env.step(int(action))
            done = bool(terminated or truncated)
            if self.shaping and env.apples:
                new_potential = -min(
                    abs(env.body[0][0] - r) + abs(env.body[0][1] - c)
                    for r, c in env.apples
                )
            else:
                new_potential = 0.0
            r = float(r) + self.shaping * (new_potential - old_potential)
            obs.append(o)
            rewards.append(float(r))
            dones.append(done)
            infos.append(
                {
                    "win": bool(info.win),
                    "apples_left": int(info.apples_left),
                    "apples_eaten": int(env.apples_eaten),
                    "steps": int(env.steps),
                }
            )
            if done:
                self._reset_one(env, self._next_layout())
        return (
            np.stack(obs),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
            infos,
        )


class ActorCritic(nn.Module):
    def __init__(self, dim: int = 128, n_actions: int = 4, frozen_encoder: bool = False):
        super().__init__()
        self.encoder = Encoder(in_channels=7, grid=10, dim=dim)
        self.frozen_encoder = bool(frozen_encoder)
        if self.frozen_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()
        self.actor = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, 4),
        )
        self.critic = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in (self.actor, self.critic):
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                    nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        if self.frozen_encoder:
            with torch.no_grad():
                return self.encoder(obs)
        return self.encoder(obs)

    def forward(self, obs: torch.Tensor):
        h = self.features(obs)
        logits = self.actor(h)
        value = self.critic(h).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False):
        x = torch.from_numpy(obs).float()
        logits, value = self.forward(x)
        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            action = torch.distributions.Categorical(logits=logits).sample()
        logp = torch.log_softmax(logits, dim=-1).gather(1, action[:, None]).squeeze(1)
        return action.numpy(), logp.numpy(), value.numpy()


@torch.no_grad()
def evaluate(
    model: ActorCritic,
    layout_ids: list[int],
    n_episodes: int = 60,
    max_steps: int = 120,
    seed: int = 7,
) -> dict:
    model.eval()
    wins, eaten, returns, lengths = [], [], [], []
    for i in range(n_episodes):
        env = SnakeEnv(max_steps=max_steps)
        env.seed(seed * 10000 + i)
        obs = env.reset(layout_id=layout_ids[i % len(layout_ids)])
        ret = 0.0
        while not env.done:
            action, _, _ = model.act(obs[None], deterministic=True)
            obs, r, terminated, truncated, info = env.step(int(action[0]))
            ret += float(r)
        wins.append(float(env.win))
        eaten.append(env.apples_eaten)
        returns.append(ret)
        lengths.append(env.steps)
    model.train()
    return {
        "win_rate": float(np.mean(wins)),
        "apples_eaten": float(np.mean(eaten)),
        "return": float(np.mean(returns)),
        "length": float(np.mean(lengths)),
    }


def train(args) -> None:
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cpu")

    train_layouts = [int(x) for x in args.train_layouts.split(",")]
    eval_layouts = [int(x) for x in args.eval_layouts.split(",")]
    venv = VecSnake(
        args.n_envs,
        train_layouts,
        max_steps=args.max_steps,
        seed=args.seed,
        shaping=args.shaping,
        curriculum=args.curriculum,
        random_layouts=args.random_layouts,
    )
    obs = venv.reset()

    model = ActorCritic(frozen_encoder=False).to(device)
    if args.wm_checkpoint:
        ckpt = torch.load(args.wm_checkpoint, map_location="cpu", weights_only=False)
        enc_state = {
            k[len("encoder.") :]: v
            for k, v in ckpt["model"].items()
            if k.startswith("encoder.")
        }
        model.encoder.load_state_dict(enc_state)
        model.frozen_encoder = bool(args.freeze_encoder)
        if model.frozen_encoder:
            for p in model.encoder.parameters():
                p.requires_grad = False
            model.encoder.eval()
        print(
            f"loaded encoder from {args.wm_checkpoint} "
            f"(freeze={model.frozen_encoder})",
            flush=True,
        )

    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    encoder_params = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    params = head_params + encoder_params
    groups = [{"params": head_params, "lr": args.lr}]
    if encoder_params:
        groups.append({"params": encoder_params, "lr": args.encoder_lr or args.lr})
    opt = torch.optim.Adam(groups, lr=args.lr, eps=1e-5)
    total_steps = args.steps
    rollout = args.rollout
    n_updates = total_steps // (rollout * args.n_envs)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    history = {"train": [], "eval": [], "config": config}
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    global_step = 0
    best_win = -1.0

    for update in range(n_updates):
        venv.set_progress(global_step / max(1, total_steps))
        obs_buf = np.zeros((rollout, args.n_envs, 7, 10, 10), dtype=np.float32)
        act_buf = np.zeros((rollout, args.n_envs), dtype=np.int64)
        logp_buf = np.zeros((rollout, args.n_envs), dtype=np.float32)
        rew_buf = np.zeros((rollout, args.n_envs), dtype=np.float32)
        done_buf = np.zeros((rollout, args.n_envs), dtype=np.float32)
        val_buf = np.zeros((rollout, args.n_envs), dtype=np.float32)
        win_count = 0.0
        episode_count = 0.0

        for t in range(rollout):
            actions, logp, values = model.act(obs)
            nobs, rewards, dones, infos = venv.step(actions)
            obs_buf[t] = obs
            act_buf[t] = actions
            logp_buf[t] = logp
            rew_buf[t] = rewards
            done_buf[t] = dones
            val_buf[t] = values
            for d, info in zip(dones, infos):
                if d:
                    episode_count += 1
                    win_count += float(info["win"])
            obs = nobs
            global_step += args.n_envs

        with torch.no_grad():
            _, last_val = model(torch.from_numpy(obs).float())
            last_val = last_val.numpy()

        adv = np.zeros_like(rew_buf)
        last_gae = np.zeros(args.n_envs, dtype=np.float32)
        for t in reversed(range(rollout)):
            if t == rollout - 1:
                next_val = last_val
            else:
                next_val = val_buf[t + 1]
            nonterminal = 1.0 - done_buf[t]
            delta = rew_buf[t] + args.gamma * next_val * nonterminal - val_buf[t]
            last_gae = delta + args.gamma * args.gae_lambda * nonterminal * last_gae
            adv[t] = last_gae
        ret = adv + val_buf

        b_obs = torch.from_numpy(obs_buf.reshape(-1, 7, 10, 10))
        b_act = torch.from_numpy(act_buf.reshape(-1))
        b_logp = torch.from_numpy(logp_buf.reshape(-1))
        b_adv = torch.from_numpy(adv.reshape(-1))
        b_ret = torch.from_numpy(ret.reshape(-1))
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        n = b_obs.size(0)

        clip_fracs, ent_vals, v_losses, pg_losses = [], [], [], []
        for _ in range(args.epochs):
            idx = torch.randperm(n)
            for start in range(0, n, args.minibatch):
                mb = idx[start : start + args.minibatch]
                logits, values = model(b_obs[mb])
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(b_act[mb])
                ratio = (new_logp - b_logp[mb]).exp()
                surr1 = ratio * b_adv[mb]
                surr2 = ratio.clamp(1 - args.clip, 1 + args.clip) * b_adv[mb]
                pg_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * (values - b_ret[mb]).square().mean()
                entropy = dist.entropy().mean()
                loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * entropy
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, args.max_grad)
                opt.step()
                clip_fracs.append(((ratio - 1).abs() > args.clip).float().mean().item())
                ent_vals.append(entropy.item())
                v_losses.append(v_loss.item())
                pg_losses.append(pg_loss.item())

        train_stats = {
            "update": update,
            "global_step": global_step,
            "pg_loss": float(np.mean(pg_losses)),
            "v_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(ent_vals)),
            "clip_frac": float(np.mean(clip_fracs)),
            "train_win_rate": float(win_count / max(1.0, episode_count)),
            "episodes": int(episode_count),
            "wall_time": time.time() - t0,
        }
        history["train"].append(train_stats)
        print(
            f"[ppo {args.name}] step {global_step} pg {train_stats['pg_loss']:.4f} "
            f"v {train_stats['v_loss']:.3f} ent {train_stats['entropy']:.3f} "
            f"win {train_stats['train_win_rate']:.3f} eps {int(episode_count)}",
            flush=True,
        )

        if (update + 1) % args.eval_every_updates == 0 or update + 1 == n_updates:
            ev = evaluate(model, eval_layouts, n_episodes=args.eval_episodes, max_steps=args.max_steps, seed=args.seed)
            ev["global_step"] = global_step
            ev["wall_time"] = time.time() - t0
            history["eval"].append(ev)
            print(
                f"[ppo {args.name}] EVAL step {global_step} win {ev['win_rate']:.3f} "
                f"apples {ev['apples_eaten']:.2f} len {ev['length']:.1f}",
                flush=True,
            )
            if ev["win_rate"] > best_win:
                best_win = ev["win_rate"]
                torch.save(
                    {"model": model.state_dict(), "config": config, "eval": ev},
                    args.out / "best.pt",
                )

    torch.save(
        {"model": model.state_dict(), "config": config, "eval": history["eval"][-1]},
        args.out / "final.pt",
    )
    with open(args.out / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(args.out / "metrics.json", "w") as f:
        json.dump(
            {
                "config": config,
                "final": history["eval"][-1] if history["eval"] else {},
                "best_win": best_win,
                "wall_time_sec": time.time() - t0,
            },
            f,
            indent=2,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", type=str, default="ppo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--n-envs", type=int, default=32)
    ap.add_argument("--rollout", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--encoder-lr", type=float, default=None)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--max-grad", type=float, default=0.5)
    ap.add_argument("--shaping", type=float, default=0.1)
    ap.add_argument("--curriculum", action="store_true")
    ap.add_argument("--random-layouts", action="store_true")
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--train-layouts", type=str, default="0,1,2,3,4,5,6,7")
    ap.add_argument(
        "--eval-layouts",
        type=str,
        default=",".join(str(i) for i in range(90, 120)),
    )
    ap.add_argument("--eval-every-updates", type=int, default=5)
    ap.add_argument("--eval-episodes", type=int, default=60)
    ap.add_argument("--wm-checkpoint", type=str, default="")
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("TORCH_THREADS", "8")))
    args = ap.parse_args()
    if args.wm_checkpoint and not Path(args.wm_checkpoint).exists():
        raise FileNotFoundError(args.wm_checkpoint)
    train(args)


if __name__ == "__main__":
    main()