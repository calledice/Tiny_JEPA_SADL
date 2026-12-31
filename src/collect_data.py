"""Collect offline trajectories for the Snake world model.

The dataset intentionally mixes a shortest-path heuristic with epsilon-random
exploration so the world model sees both competent and failure trajectories.
Apples never respawn; each episode ends when all apples are eaten or on death.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from snake_env import LAYOUTS, SnakeEnv, sample_layout


def collect(
    out_path: Path,
    n_transitions: int,
    seed: int,
    layout_ids: list[int],
    max_steps: int = 120,
    epsilon: float = 0.25,
    random_episode_prob: float = 0.15,
    random_layouts: bool = False,
) -> dict:
    rng = np.random.default_rng(seed)
    env = SnakeEnv(max_steps=max_steps)
    env.seed(seed)

    obs_list: list[np.ndarray] = []
    act_list: list[int] = []
    rew_list: list[float] = []
    done_list: list[bool] = []
    trunc_list: list[bool] = []
    win_list: list[bool] = []
    layout_list: list[int] = []
    ep_offsets: list[int] = [0]  # obs offsets
    ep_actions: list[int] = []  # number of actions per episode
    ep_wins: list[bool] = []
    ep_returns: list[float] = []
    ep_lengths: list[int] = []

    total = 0
    episode_idx = 0
    t0 = time.time()
    while total < n_transitions:
        layout_id = int(rng.choice(layout_ids))
        if random_layouts:
            apples = sample_layout(rng)
            obs = env.reset(apples=apples)
            layout_id = -1
        else:
            obs = env.reset(layout_id=layout_id)
        obs_list.append(obs.astype(np.uint8))
        ep_return = 0.0
        ep_len = 0
        fully_random = rng.random() < random_episode_prob
        while True:
            if fully_random or rng.random() < epsilon:
                valid = env._valid_moves()
                action = int(rng.choice(valid)) if valid else env.heading
            else:
                action = env.bfs_policy()
            next_obs, reward, terminated, truncated, info = env.step(action)
            obs_list.append(next_obs.astype(np.uint8))
            act_list.append(action)
            rew_list.append(float(reward))
            done_list.append(bool(terminated))
            trunc_list.append(bool(truncated))
            win_list.append(bool(info.win))
            layout_list.append(layout_id)
            ep_return += float(reward)
            ep_len += 1
            total += 1
            if terminated or truncated:
                break
        ep_offsets.append(len(obs_list))
        ep_actions.append(ep_len)
        ep_wins.append(bool(info.win))
        ep_returns.append(ep_return)
        ep_lengths.append(ep_len)
        episode_idx += 1
        if episode_idx % 200 == 0:
            print(
                f"[collect] episodes={episode_idx} transitions={total} "
                f"win_rate={np.mean(ep_wins[-200:]):.3f} "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    obs_arr = np.stack(obs_list)  # [N+episodes, C, H, W] uint8
    out = {
        "obs": obs_arr,
        "actions": np.asarray(act_list, dtype=np.int64),
        "rewards": np.asarray(rew_list, dtype=np.float32),
        "dones": np.asarray(done_list, dtype=np.bool_),
        "truncated": np.asarray(trunc_list, dtype=np.bool_),
        "wins": np.asarray(win_list, dtype=np.bool_),
        "layout_ids": np.asarray(layout_list, dtype=np.int64),
        "episode_obs_offsets": np.asarray(ep_offsets, dtype=np.int64),
        "episode_action_counts": np.asarray(ep_actions, dtype=np.int64),
        "episode_wins": np.asarray(ep_wins, dtype=np.bool_),
        "episode_returns": np.asarray(ep_returns, dtype=np.float32),
        "episode_lengths": np.asarray(ep_lengths, dtype=np.int64),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out)

    meta = {
        "seed": seed,
        "n_transitions": int(total),
        "n_episodes": int(episode_idx),
        "layout_ids": layout_ids,
        "epsilon": epsilon,
        "random_episode_prob": random_episode_prob,
        "max_steps": max_steps,
        "win_rate": float(np.mean(ep_wins)),
        "mean_return": float(np.mean(ep_returns)),
        "mean_length": float(np.mean(ep_lengths)),
        "wall_time_sec": time.time() - t0,
    }
    with open(out_path.with_suffix(".json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--transitions", type=int, default=120_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layout-ids", type=str, default="0,1,2,3,4,5,6,7")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--epsilon", type=float, default=0.25)
    ap.add_argument("--random-episode-prob", type=float, default=0.15)
    ap.add_argument("--random-layouts", action="store_true")
    args = ap.parse_args()
    layout_ids = [int(x) for x in args.layout_ids.split(",") if x != ""]
    meta = collect(
        args.out,
        n_transitions=args.transitions,
        seed=args.seed,
        layout_ids=layout_ids,
        max_steps=args.max_steps,
        epsilon=args.epsilon,
        random_episode_prob=args.random_episode_prob,
        random_layouts=args.random_layouts,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()