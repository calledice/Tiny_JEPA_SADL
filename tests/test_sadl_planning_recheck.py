"""Tests for the user-requested simplified seeds 127-129 planning recheck.

These tests never train seeds 127-129 models or touch frozen formal
results.  They check the fixed two-arm/two-seed constants, parity with the
frozen v2 trial arm kwargs/config, the mean-only decision rule on synthetic
results (including tie, incomplete, and diagnostic-only branches), and the
read-only historical integrity snapshot.
"""

import copy
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sadl_planning_recheck as rk  # noqa: E402
import sadl_v2_compare as v2  # noqa: E402


def _synthetic(pred_res, pred_sadl, pel_res, pel_sadl,
               seeds=None, complete=True):
    seeds = list(rk.SEEDS if seeds is None else seeds)

    def arm(pred, pel):
        return {"runs": [
            {
                "seed": s,
                "metrics": {
                    "pred_norm_mse": float(pred[i]),
                    "latent_value_cem_pellets_per_episode": float(pel[i]),
                    "latent_value_cem_mean_distance_px": 15.0,
                },
            }
            for i, s in enumerate(seeds)
        ]}

    return {
        "budget": {"complete": bool(complete)},
        "arms": {
            "residual": arm(pred_res, pel_res),
            "sadl_residual": arm(pred_sadl, pel_sadl),
        },
    }


def test_constants_arms_and_config_match_frozen_v2():
    assert rk.SEEDS == [127, 128, 129]
    assert rk.ARMS == ["residual", "sadl_residual"]
    for arm in rk.ARMS:
        assert rk.TRIAL_ARMS[arm] == v2.TRIAL_ARMS[arm]
    assert rk.CONFIG == {
        "steps": 600,
        "batch": 128,
        "lr": 3e-4,
        "sigreg_m": 128,
        "rollout_steps": 0,
        "train_episodes": 64,
        "train_ep_len": 32,
        "train_seed": 12345,
        "eval_episodes": 16,
        "eval_ep_len": 32,
        "eval_seed": 54321,
        "plan_episodes": 24,
        "plan_ep_len": 64,
        "plan_seed": 9000,
        "pred_samples": 1024,
        "pred_seed": 777,
        "value_sigma": 8.0,
        "value_imagined": 4000,
        "value_steps": 1500,
        "value_hidden": 64,
        "value_lr": 1e-3,
        "value_seed": 0,
        "max_seconds": 2400.0,
    }
    assert rk.PROTOCOL_REL == (
        "experiments/sadl_planning_recheck/protocol.md")


def test_protocol_file_exists_and_states_simplified_criterion():
    path = os.path.join(ROOT, rk.PROTOCOL_REL)
    assert os.path.exists(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    for token in ("127", "128", "129", "residual", "sadl_residual",
                  "sadl_residual", "0.75", "SADL"):
        assert token in text


def test_integrity_snapshot_frozen_files_unchanged():
    snap = rk._integrity_snapshot()
    assert snap["frozen_key_files_all_unchanged"] is True
    prior = snap["prior_screening_historical_hashes"]
    assert prior["present"] is True
    assert prior["count"] == 48
    assert prior["all_unchanged"] is True


def test_compare_diagnostics_direction_and_background_only():
    res = _synthetic([1.0, 1.0, 1.0], [0.9, 1.1, 1.0],
                     [0.2, 0.4, 0.6], [0.3, 0.3, 0.3])
    out_p = rk._compare(res["arms"]["residual"]["runs"],
                        res["arms"]["sadl_residual"]["runs"],
                        rk.METRIC_PRED, higher_is_better=False)
    assert out_p["first_arm_mean"] == pytest.approx(1.0)
    assert out_p["second_arm_mean"] == pytest.approx(1.0)
    assert out_p["mean_difference_improvement_direction"] == pytest.approx(
        0.0)
    assert out_p["improved_seeds"] == 1
    assert out_p["worsened_seeds"] == 1
    assert out_p["tied_seeds"] == 1
    assert out_p["background_only"] is True

    out_pl = rk._compare(res["arms"]["residual"]["runs"],
                         res["arms"]["sadl_residual"]["runs"],
                         rk.METRIC_PLAN, higher_is_better=True)
    assert out_pl["mean_difference_improvement_direction"] == pytest.approx(
        -0.10)  # residual mean 0.4, sadl mean 0.3
    assert out_pl["improved_seeds"] == 1
    assert out_pl["worsened_seeds"] == 2
    assert out_pl["background_only"] is True
    assert "stable_improvement" not in out_pl


def test_decide_yes_when_sadl_mean_higher_even_below_floor_and_few_seeds():
    # Sadl mean 0.30 > residual 0.20, only 1/3 seeds improved, both means
    # far below the old 0.75 floor, and prediction is worse for sadl:
    # the simplified criterion still says YES (p/count/floor/pred do not gate).
    res = _synthetic([1.0, 1.0, 1.0], [1.2, 1.2, 1.2],
                     [0.10, 0.50, 0.00], [0.70, 0.10, 0.10])
    dec = rk.decide(res)
    assert dec["verdict"] == "SADL_PLANNING_EFFECTIVE"
    assert dec["sadl_planning_effective"] is True
    assert dec["mean_difference_sadl_minus_residual"] == pytest.approx(0.10)
    assert "validity_floor" not in dec
    assert "exact_one_sided_sign_flip_p" not in dec


def test_decide_no_when_sadl_mean_not_higher_even_if_pred_better():
    res = _synthetic([1.2, 1.2, 1.2], [0.5, 0.5, 0.5],
                     [0.30, 0.30, 0.30], [0.10, 0.20, 0.30])
    dec = rk.decide(res)
    assert dec["verdict"] == "SADL_PLANNING_NOT_EFFECTIVE"
    assert dec["sadl_planning_effective"] is False
    assert dec["mean_difference_sadl_minus_residual"] == pytest.approx(-0.10)


def test_decide_tie_and_tiny_difference_are_no():
    tie = _synthetic([1.0] * 3, [1.0] * 3, [0.25] * 3, [0.25] * 3)
    dec = rk.decide(tie)
    assert dec["verdict"] == "SADL_PLANNING_NOT_EFFECTIVE"
    assert dec["sadl_planning_effective"] is False
    assert dec["mean_difference_sadl_minus_residual"] == pytest.approx(0.0)

    tiny = _synthetic([1.0] * 3, [1.0] * 3, [0.25] * 3, [0.25 + 1e-13] * 3)
    dec_tiny = rk.decide(tiny)
    assert dec_tiny["sadl_planning_effective"] is False


def test_decide_incomplete_branches():
    base = _synthetic([1.0] * 3, [1.0] * 3, [0.2] * 3, [0.4] * 3)
    assert rk.decide(base)["sadl_planning_effective"] is True

    incomplete = copy.deepcopy(base)
    incomplete["budget"]["complete"] = False
    dec = rk.decide(incomplete)
    assert dec["verdict"] == "INCOMPLETE"
    assert dec["sadl_planning_effective"] is None

    missing = copy.deepcopy(base)
    missing["arms"]["sadl_residual"]["runs"].pop()
    assert rk.decide(missing)["verdict"] == "INCOMPLETE"

    wrong_seed = copy.deepcopy(base)
    wrong_seed["arms"]["residual"]["runs"][0]["seed"] = 126
    assert rk.decide(wrong_seed)["verdict"] == "INCOMPLETE"
