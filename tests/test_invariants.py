"""Invariant checks for the environment and the SADL port."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "sadl_reference"))

from models import SADLRegularizer  # noqa: E402
from snake_env import SnakeEnv  # noqa: E402


def test_no_respawn_and_win_condition() -> None:
    env = SnakeEnv(layout_id=0, max_steps=120)
    env.reset()
    n_apples = len(env.apples)
    assert n_apples == 4
    for _ in range(500):
        if env.done:
            break
        before = len(env.apples)
        _, _, terminated, truncated, info = env.step(env.bfs_policy())
        assert len(env.apples) <= before, "apples must never respawn"
        if info.ate_apple:
            assert len(env.apples) == before - 1
        if terminated or truncated:
            break
    assert env.win
    assert len(env.apples) == 0
    assert env.apples_eaten == n_apples


def test_observation_contract() -> None:
    env = SnakeEnv(layout_id=3)
    obs = env.reset()
    assert obs.shape == (7, 10, 10)
    assert obs.dtype == np.float32
    assert obs[1].sum() == 1.0
    assert obs[0].sum() == 3.0
    assert obs[2].sum() == 4.0
    assert obs[3:].sum() == 100.0


def test_sadl_matches_reference() -> None:
    from module import SIGReg as RefSIGReg
    from regularizers import CanonicalCapacityMatching

    torch.set_num_threads(2)
    B, T, D = 8, 9, 64
    torch.manual_seed(1)
    h = 1.0 + 0.02 * torch.randn(B, T, D)
    z = torch.randn(B, T, D)

    torch.manual_seed(123)
    ours = SADLRegularizer(
        use_sadl=True, sigreg_weight=0.015, sadl_weight=0.01, num_proj=256,
        reference_batch=B,
    )(h, z)
    torch.manual_seed(123)
    ref = CanonicalCapacityMatching(
        RefSIGReg(knots=17, num_proj=256),
        output_weight=0.015,
        bridge_weight=0.01,
        ridge=1e-3,
        snr=9.0,
        mode="reference_excitation_free_energy",
        demand_alpha=0.5,
    )(h, z.transpose(0, 1))

    torch.testing.assert_close(ours.loss, ref["loss"], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(ours.output_loss, ref["sigreg_loss"], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        ours.input_capacity, ref["input_capacity"], rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        ours.mincut_capacity, ref["mincut_capacity"], rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        ours.target_health, ref["target_capacity"], rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        ours.bridge_loss, ref["capacity_gap"].square(), rtol=1e-5, atol=1e-6
    )
    assert float(ours.bridge_loss) > 1.0, "test should exercise an active bridge"


if __name__ == "__main__":
    test_no_respawn_and_win_condition()
    test_observation_contract()
    test_sadl_matches_reference()
    print("all invariants passed")