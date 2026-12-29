"""Unit tests for the Stage-5 action-swap replication script."""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sadl_action_swap_replicate as asw  # noqa: E402
import sadl_valuehead_planning_compare as vp  # noqa: E402


def _load_make_summary():
    path = os.path.join(
        ROOT, "experiments", "sadl_action_swap_replicate", "make_summary.py")
    spec = importlib.util.spec_from_file_location(
        "action_swap_make_summary", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synth(primary_diff=0.1, secondary_diff=0.0, complete=True,
           exceeded=False, aligned=True, mode="formal"):
    a = 0.30
    b = a + primary_diff
    c = 0.50
    d = c + secondary_diff

    def arm_stats(mean):
        return {
            "pellets_per_episode": {"mean": mean, "std": 0.0, "n": 5,
                                    "values": [mean] * 5},
            "mean_distance_px": {"mean": 1.0, "std": 0.0, "n": 5,
                                 "values": [1.0] * 5},
        }

    by = {
        asw.PRIMARY_OPTION: {
            "residual": arm_stats(a),
            "residual_action_swap": arm_stats(b),
            "action_swap_minus_residual": {
                "pellets_per_episode_difference": primary_diff,
            },
            "diagnostics": {},
        },
        asw.SECONDARY_OPTION: {
            "residual": arm_stats(c),
            "residual_action_swap": arm_stats(d),
            "action_swap_minus_residual": {
                "pellets_per_episode_difference": secondary_diff,
            },
            "diagnostics": {},
        },
    }
    return {
        "mode": mode,
        "run_status": {
            "complete": complete,
            "exceeded": exceeded,
            "planned_runs": 20,
            "completed_runs": 20 if complete else 10,
        },
        "analysis": {"all_cells_aligned": aligned, "by_scorer": by},
    }


def test_seeds_and_arms_pinned():
    assert asw.SEEDS == [145, 146, 147, 148, 149]
    assert asw.HEALTHCHECK_SEED == 145
    assert asw.ARM_ORDER == ["residual", "residual_action_swap"]
    assert asw.VALUE_HIDDENS == [64, 256]
    assert asw.ACTION_SWAP_WEIGHT == 0.5
    assert asw.ACTION_SWAP_TAU == 1.0
    for arm in asw.ARM_ORDER:
        spec = asw.ARM_SPECS[arm]
        assert spec["action_swap_weight"] == 0.5
        assert spec["action_swap_tau"] == 1.0
        assert spec["sadl_enabled"] is False
        assert spec["pred_residual"] is True
        assert spec["capacity"] == "default"
        assert spec["rollout_steps"] == 0


def test_arms_differ_only_in_pred_action_swap():
    ka = asw.ARM_SPECS["residual"]["train_kwargs"]
    kb = asw.ARM_SPECS["residual_action_swap"]["train_kwargs"]
    assert ka["pred_action_swap"] is False
    assert kb["pred_action_swap"] is True
    diff_keys = sorted(k for k in set(ka) | set(kb)
                       if ka.get(k) != kb.get(k))
    assert diff_keys == ["pred_action_swap"]
    for key in ("pred_residual", "capacity", "rollout_steps",
                "action_swap_weight", "action_swap_tau"):
        assert ka[key] == kb[key]
    assert ka["pred_residual"] is True
    assert ka["capacity"] == "default"
    assert ka["rollout_steps"] == 0
    for k in ka:
        assert "sadl" not in k.lower()


def test_fixed_config_matches_stage2_except_two_fields():
    for k, v in vp.FIXED_CONFIG.items():
        if k in ("value_hiddens", "max_seconds"):
            continue
        assert asw.FIXED_CONFIG[k] == v, k
    assert asw.FIXED_CONFIG["value_hiddens"] == [64, 256]
    assert asw.FIXED_CONFIG["max_seconds"] == 1200.0
    assert asw.FIXED_CONFIG["steps"] == 600
    assert asw.FIXED_CONFIG["batch"] == 128
    assert asw.FIXED_CONFIG["lr"] == 3e-4
    assert asw.FIXED_CONFIG["rollout_steps"] == 0
    assert asw.FIXED_CONFIG["plan_seed"] == 9000
    assert asw.FIXED_CONFIG["reward_value_weight"] == 1.0
    assert asw.FIXED_CONFIG["plan_episodes"] == 24
    assert asw.FIXED_CONFIG["plan_ep_len"] == 64


def test_option_specs_and_cells():
    assert asw.SCORER_ORDER == [
        "value_only_h256", "reward_plus_value_h64"]
    assert asw.PRIMARY_OPTION == "reward_plus_value_h64"
    assert asw.SECONDARY_OPTION == "value_only_h256"
    assert asw.CELL_ORDER == [
        "residual::value_only_h256",
        "residual::reward_plus_value_h64",
        "residual_action_swap::value_only_h256",
        "residual_action_swap::reward_plus_value_h64",
    ]
    vo = asw.OPTION_SPECS["value_only_h256"]
    rp = asw.OPTION_SPECS["reward_plus_value_h64"]
    assert vo["scorer"] == "value_only"
    assert vo["value_head_hidden"] == 256
    assert vo["allow_reward"] is False
    assert vo["use_reward_head"] is False
    assert vo["reward_value_weight"] is None
    assert rp["scorer"] == "reward_plus_value"
    assert rp["value_head_hidden"] == 64
    assert rp["allow_reward"] is True
    assert rp["use_reward_head"] is True
    assert rp["reward_value_weight"] == 1.0
    assert asw.OPTION_SPECS["value_only_h256"][
        "value_head_param_count"] == 74497
    assert asw.OPTION_SPECS["reward_plus_value_h64"][
        "value_head_param_count"] == 6337
    assert asw.OPTION_SPECS["value_only_h256"]["option_order_index"] == 0
    assert asw.OPTION_SPECS["reward_plus_value_h64"][
        "option_order_index"] == 1
    assert asw.EXPECTED_WORLD_MODEL_PARAMS == 219461
    assert asw.EXPECTED_REWARD_HEAD_PARAMS == 2497


def test_frozen_hashes_and_integrity():
    assert len(asw.STAGE3_FROZEN_FILES) == 22
    assert len(asw.STAGE4_FROZEN_FILES) == 21
    assert asw.EXPECTED_FROZEN_COUNT == 111
    assert asw.EXPECTED_PRIOR_SCREEN_COUNT == 48
    assert len(asw.FROZEN_HASHES) == 111
    assert len(asw.s3.FROZEN_HASHES) == 68
    snap = asw._integrity_snapshot()
    assert snap["frozen_key_files_count"] == 111
    assert snap["frozen_key_files_all_unchanged"] is True
    assert snap["prior_screening_historical_hashes"]["count"] == 48
    assert snap["prior_screening_historical_hashes"]["all_unchanged"] is True
    assert asw._integrity_ok(snap) is True
    bad = dict(snap)
    bad["frozen_key_files_count"] = 110
    assert asw._integrity_ok(bad) is False


def test_optimistic_primary_verdict_improves():
    r = _synth(primary_diff=0.1, secondary_diff=-0.2)
    dec = asw.decide(r)
    assert dec["verdict"] == asw.VERDICT_REPLICATED
    assert dec["positive"] is True
    assert dec["action_swap_minus_residual_mean"] == pytest.approx(0.1)
    assert dec["secondary_descriptive"] == (
        asw.SECONDARY_DESCRIPTIVE_NOT_BETTER)
    assert dec["complete_rule_used"] is False
    assert dec["p_value_used"] is False
    assert dec["per_seed_gate_used"] is False
    assert dec["oracle_dynamics_used"] is False


def test_primary_negative_secondary_positive_still_no_improvement():
    r = _synth(primary_diff=-0.1, secondary_diff=0.2)
    dec = asw.decide(r)
    assert dec["verdict"] == asw.VERDICT_NOT_REPLICATED
    assert dec["positive"] is False
    assert dec["secondary_descriptive"] == (
        asw.SECONDARY_DESCRIPTIVE_BETTER)


def test_tie_tolerance_boundary():
    r0 = _synth(primary_diff=0.0, secondary_diff=0.0)
    dec0 = asw.decide(r0)
    assert dec0["verdict"] == asw.VERDICT_NOT_REPLICATED
    r_tiny = _synth(primary_diff=5e-13, secondary_diff=0.0)
    assert asw.decide(r_tiny)["verdict"] == asw.VERDICT_NOT_REPLICATED
    r_pos = _synth(primary_diff=2e-12, secondary_diff=0.0)
    assert asw.decide(r_pos)["verdict"] == asw.VERDICT_REPLICATED
    r_neg = _synth(primary_diff=-5e-13, secondary_diff=0.0)
    assert asw.decide(r_neg)["verdict"] == asw.VERDICT_NOT_REPLICATED


def test_incomplete_conditions_return_incomplete():
    assert asw.decide(_synth(complete=False))["verdict"] == \
        asw.VERDICT_INCOMPLETE
    assert asw.decide(_synth(exceeded=True))["verdict"] == \
        asw.VERDICT_INCOMPLETE
    assert asw.decide(_synth(aligned=False))["verdict"] == \
        asw.VERDICT_INCOMPLETE
    assert asw.decide(_synth(mode="healthcheck"))["verdict"] == \
        asw.VERDICT_INCOMPLETE
    bad = _synth()
    bad["analysis"]["by_scorer"][asw.PRIMARY_OPTION][
        "action_swap_minus_residual"]["pellets_per_episode_difference"] = \
        None
    assert asw.decide(bad)["verdict"] == asw.VERDICT_INCOMPLETE
    assert asw.decide({"mode": "formal"})["verdict"] == \
        asw.VERDICT_INCOMPLETE


def test_healthcheck_validator_rejects_empty_document():
    out = asw.validate_healthcheck({})
    assert out["passed"] is False
    assert out["errors"]
    assert out["checks"]["mode_is_healthcheck"] is False
    assert out["checks"]["completed_runs_4"] is False


def test_stats_and_compare_exact():
    st = asw._stats([1.0, 2.0, 3.0])
    assert st["mean"] == pytest.approx(2.0)
    assert st["std"] == pytest.approx(1.0)
    assert st["n"] == 3
    assert asw._stats([]) is None
    a = {"x": 1.0, "y": [0.5, 0.25], "s": "ok", "b": True}
    b = {"x": 1.0, "y": [0.5, 0.25], "s": "ok", "b": True}
    info = asw.s3._compare_exact(a, b)
    assert info["all_exact"] is True
    assert info["max_abs_diff"] == 0.0
    c = dict(b)
    c["x"] = 1.0 + 1e-9
    info2 = asw.s3._compare_exact(a, c)
    assert info2["all_exact"] is False
    assert info2["max_abs_diff"] > 0.0


def test_make_summary_strip_timings_and_cell_parsing():
    ms = _load_make_summary()
    payload = {
        "seed": 145,
        "train_seconds": 1.0,
        "nested": {"plan_seconds": 2.0, "value": 3.0},
        "list": [{"total_seed_seconds": 4.0, "k": 5.0}],
        "wall_seconds": 9.0,
    }
    stripped = ms._strip_timings(payload)
    assert stripped == {
        "seed": 145, "nested": {"value": 3.0}, "list": [{"k": 5.0}]}
    assert asw._parse_cell_id("residual::value_only_h256") == (
        "residual", "value_only_h256")
    for key in ("train_seconds", "plan_seconds", "wall_seconds",
                "data_seconds", "value_head_train_seconds",
                "total_seed_seconds", "runs_wall_seconds"):
        assert key in ms.TIMING_KEYS


def test_arm_world_model_dict_and_payload():
    wm = asw._arm_wm_dict("residual_action_swap")
    assert wm["arm"] == "residual_action_swap"
    assert wm["action_swap_enabled"] is True
    assert wm["param_count"] == 219461
    assert wm["train_kwargs"]["pred_action_swap"] is True
    assert asw._train_kwargs_match_arm(
        wm["train_kwargs"], "residual_action_swap")
    assert not asw._train_kwargs_match_arm(
        wm["train_kwargs"], "residual")
    payload = asw._arm_payload()
    assert set(payload) == set(asw.ARM_ORDER)
    assert payload["residual"]["pred_action_swap"] is False
    assert payload["residual_action_swap"]["pred_action_swap"] is True
    assert payload["residual"]["action_swap_weight"] == 0.5
    assert payload["residual_action_swap"]["action_swap_tau"] == 1.0
