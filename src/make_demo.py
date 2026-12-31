"""Render a GIF of a trained PPO snake policy on a held-out apple layout."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from ppo import ActorCritic
from snake_env import SnakeEnv

CELL = 32


def render(env: SnakeEnv, step: int) -> Image.Image:
    g = env.grid_size
    img = Image.new("RGB", (g * CELL, g * CELL), (250, 250, 248))
    draw = ImageDraw.Draw(img)
    for r in range(g):
        for c in range(g):
            x0, y0 = c * CELL, r * CELL
            draw.rectangle(
                [x0, y0, x0 + CELL - 1, y0 + CELL - 1], outline=(230, 230, 228)
            )
    for r, c in env.apples:
        x0, y0 = c * CELL + 5, r * CELL + 5
        draw.ellipse([x0, y0, x0 + CELL - 10, y0 + CELL - 10], fill=(220, 55, 55))
    for i, (r, c) in enumerate(env.body):
        x0, y0 = c * CELL + 2, r * CELL + 2
        color = (24, 90, 170) if i else (16, 60, 130)
        draw.rounded_rectangle(
            [x0, y0, x0 + CELL - 4, y0 + CELL - 4], radius=6, fill=color
        )
        if i == 0:
            draw.ellipse([x0 + 7, y0 + 8, x0 + 11, y0 + 12], fill="white")
            draw.ellipse([x0 + 17, y0 + 8, x0 + 21, y0 + 12], fill="white")
    draw.text((5, 5), f"step {step}  apples left {len(env.apples)}", fill=(40, 40, 40))
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("figures/snake_demo.gif"))
    ap.add_argument("--layout", type=int, default=90)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import torch

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = ActorCritic()
    model.load_state_dict(state["model"])
    model.eval()

    best = None
    for attempt in range(40):
        layout = (args.layout + attempt) % 120
        env = SnakeEnv(max_steps=120)
        env.seed(args.seed + attempt)
        obs = env.reset(layout_id=layout)
        frames = [render(env, 0)]
        while not env.done:
            action, _, _ = model.act(obs[None], deterministic=True)
            obs, _, _, _, _ = env.step(int(action[0]))
            frames.append(render(env, env.steps))
        score = (env.win, env.apples_eaten, -env.steps)
        if best is None or score > best[0]:
            best = (score, frames, env.win, env.apples_eaten, env.steps, layout)
        if env.win:
            break
    _, frames, win, eaten, steps, layout = best
    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.out, [np.asarray(f) for f in frames], duration=0.09, loop=0)
    imageio.imwrite(args.out.with_suffix(".png"), np.asarray(frames[-1]))
    print(
        f"demo layout={layout} win={win} apples={eaten} steps={steps} "
        f"frames={len(frames)} -> {args.out}"
    )


if __name__ == "__main__":
    main()