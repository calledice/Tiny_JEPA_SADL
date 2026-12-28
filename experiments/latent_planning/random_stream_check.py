"""Supplementary check: sampling noise of the fixed random baseline.

The main evaluation uses one fixed uniform-random action stream per episode.
This script re-runs the same 24 episodes x 64 steps with 200 independent
random streams to show how much a random policy's mean pellets/episode varies
by chance.  It does not modify results.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from tiny_jepa._orby import OrbyWorld  # noqa: E402


def random_stream_mean(stream, n_ep=24, ep_len=64, plan_seed=9000):
    pellets = []
    for i in range(n_ep):
        rng = np.random.default_rng(
            [int(plan_seed) * 100000 + i, int(stream)])
        world = OrbyWorld(seed=plan_seed + i)
        eaten = 0
        for _ in range(ep_len):
            _, reward = world.step(int(rng.integers(5)))
            eaten += int(reward > 0.5)
        pellets.append(eaten)
    return float(np.mean(pellets))


def main(n_streams=200, out=None):
    vals = np.array([random_stream_mean(s) for s in range(n_streams)])
    res = {
        "n_streams": int(n_streams),
        "episodes_per_stream": 24,
        "ep_len": 64,
        "plan_seed": 9000,
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)),
        "se": float(vals.std(ddof=1) / np.sqrt(len(vals))),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "quantiles_5_50_95": [float(q) for q in np.quantile(vals, [0.05, 0.5, 0.95])],
        "p_stream_ge_0.426": float(np.mean(vals >= 0.426)),
    }
    print(json.dumps(res, indent=2))
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main(out=os.path.join(os.path.dirname(__file__), "random_stream_check.json"))
