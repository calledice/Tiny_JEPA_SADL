"""Post-hoc deterministic and stochastic evaluation of a PPO checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ppo import ActorCritic
from snake_env import SnakeEnv


def rollout(model, layout_ids, n_episodes, seed, deterministic):
    wins, eaten, returns, lengths = [], [], [], []
    for i in range(n_episodes):
        env = SnakeEnv(max_steps=120)
        env.seed(seed * 10000 + i)
        obs = env.reset(layout_id=layout_ids[i % len(layout_ids)])
        ret = 0.0
        while not env.done:
            action, _, _ = model.act(obs[None], deterministic=deterministic)
            obs, r, _, _, _ = env.step(int(action[0]))
            ret += float(r)
        wins.append(float(env.win))
        eaten.append(env.apples_eaten)
        returns.append(ret)
        lengths.append(env.steps)
    return {
        "win_rate": float(np.mean(wins)),
        "apples_eaten": float(np.mean(eaten)),
        "return": float(np.mean(returns)),
        "length": float(np.mean(lengths)),
        "n_episodes": n_episodes,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=240)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()
    torch.set_num_threads(2)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = ActorCritic()
    model.load_state_dict(ck["model"])
    model.eval()
    layouts = list(range(90, 120))
    result = {
        "checkpoint": str(args.checkpoint),
        "deterministic": rollout(model, layouts, args.episodes, args.seed, True),
        "stochastic": rollout(model, layouts, args.episodes, args.seed, False),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()