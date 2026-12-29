"""Unit tests for the Stage-6 action-swap weight-sweep script."""

from __future__ import annotations

import importlib.util
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sadl_action_swap_weight_sweep as asw  # noqa: E402
import sadl_valuehead_planning_compare as vp  # noqa: E402


def _load_make_summary():
    path = os.path.join(
        ROOT, "experiments", "sadl_action_swap_weight_sweep",
        "make_summary.py")
    spec = importlib.util.spec_from_file_location(
        "action_swap_weight_make_summary", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _arm_stats(mean, vals=None):
    vals = [float(mean)] * len(asw.SEEDS) if vals is None else vals
    return {
        "mean": float(mean),
        "std": 0.0,
        "n": len(vals),
        "values": [float(v) for v in vals],
    }


def _synth(primary_means=None, secondary_means=None, complete=True,
           exceeded=False, aligned=True, mode="formal"):
    pm = dict(primary_means or {
        "weight_0.0": 0.30, "weight_0.1": 0.31,
        "weight_0.25": 0.35, "weight_0.5": 0.32})
    sm = dict(secondary_means or {
        "weight_0.0": 0.50, "weight_0.1": 0.48,
        "weight_0.25": 0.52, "weight_0.5": 0.45})
    by = {}
    for oid, means in (
            (asw.PRIMARY_OPTION, pm), (asw.SECONDARY_OPTION, sm)):
        base = means[asw.BASELINE_ARM]
        arms = {}
        diffs = {}
        for arm in asw.ARM_ORDER:
            arms[arm] = {
                "pellets_per_episode": _arm_stats(means[arm]),
                "mean_distance_px": _arm_stats(1.0),
            }
            diffs[arm] = {
                "pellets_per_episode_difference": float(
                    means[arm] - base),
                "pellets_per_episode_difference_by_seed": {
                    str(s): float(means[arm] - base)
                    for s in asw.SEEDS},
            }
        by[oid] = {
            "arms": arms,
            "difference_vs_baseline": diffs,
            "diagnostics": {},
        }
    return {
        "mode": mode,
        "run_status": {
            "complete": complete,
            "exceeded": exceeded,
            "planned_runs": 24,
            "completed_runs": 24 if complete else 12,
        },
        "analysis": {"all_cells_aligned": aligned, "by_scorer": by},
    }


def test_seeds_arms_and_weights_pinned():
    assert asw.SEEDS == [150, 151, 152]
    assert asw.HEALTHCHECK_SEED == 150
    assert asw.ARM_WEIGHTS == [0.0, 0.1, 0.25, 0.5]
    assert asw.ARM_ORDER == [
        "weight_0.0", "weight_0.1", "weight_0.25", "weight_0.5"]
    assert asw.BASELINE_ARM == "weight_0.0"
    assert asw.VALUE_HIDDENS == [64, 256]
    assert asw.ACTION_SWAP_TAU == 1.0
    assert asw.ACTION_SWAP_WEIGHTS == {
        "weight_0.0": 0.0, "weight_0.1": 0.1,
        "weight_0.25": 0.25, "weight_0.5": 0.5}
    for arm, weight in zip(asw.ARM_ORDER, asw.ARM_WEIGHTS):
        spec = asw.ARM_SPECS[arm]
        assert spec["action_swap_weight"] == weight
        assert spec["action_swap_tau"] == 1.0
        assert spec["pred_action_swap"] is (weight > 0.0)
        assert spec["sadl_enabled"] is False
        assert spec["pred_residual"] is True
        assert spec["capacity"] == "default"
        assert spec["rollout_steps"] == 0


def test_arms_differ_only_as_required_by_code_constraint():
    base = asw.ARM_SPECS[asw.BASELINE_ARM]["train_kwargs"]
    assert base == {
        "pred_residual": True,
        "capacity": "default",
        "rollout_steps": 0,
        "pred_action_swap": False,
        "action_swap_weight": 0.0,
        "action_swap_tau": 1.0,
    }
    active = [a for a in asw.ARM_ORDER if a != asw.BASELINE_ARM]
    for arm in active:
        kw = asw.ARM_SPECS[arm]["train_kwargs"]
        diff = sorted(k for k in set(kw) | set(base)
                      if kw.get(k) != base.get(k))
        assert diff == ["action_swap_weight", "pred_action_swap"]
        assert kw["pred_action_swap"] is True
        assert kw["action_swap_weight"] == asw.ARM_SPECS[arm][
            "action_swap_weight"]
        for key in ("pred_residual", "capacity", "rollout_steps",
                    "action_swap_tau"):
            assert kw[key] == base[key]
        for k in kw:
            assert "sadl" not in k.lower()
    for i, a in enumerate(active):
        ka = asw.ARM_SPECS[a]["train_kwargs"]
        for b in active[i + 1:]:
            kb = asw.ARM_SPECS[b]["train_kwargs"]
            diff = sorted(k for k in set(ka) | set(kb)
                          if ka.get(k) != kb.get(k))
            assert diff == ["action_swap_weight"]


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


def test_option_specs_and_eight_cells():
    assert asw.SCORER_ORDER == [
        "value_only_h256", "reward_plus_value_h64"]
    assert asw.PRIMARY_OPTION == "reward_plus_value_h64"
    assert asw.SECONDARY_OPTION == "value_only_h256"
    assert asw.CELL_ORDER == [
        f"{arm}::{oid}"
        for arm in asw.ARM_ORDER for oid in asw.SCORER_ORDER]
    assert len(asw.CELL_ORDER) == 8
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
    assert vo["value_head_param_count"] == 74497
    assert rp["value_head_param_count"] == 6337
    assert vo["option_order_index"] == 0
    assert rp["option_order_index"] == 1
    assert asw.EXPECTED_WORLD_MODEL_PARAMS == 219461
    assert asw.EXPECTED_REWARD_HEAD_PARAMS == 2497


def test_frozen_hashes_and_integrity():
    assert len(asw.STAGE3_FROZEN_FILES) == 22
    assert len(asw.STAGE4_FROZEN_FILES) == 21
    assert len(asw.STAGE5_FROZEN_FILES) == 18
    assert asw.EXPECTED_FROZEN_COUNT == 129
    assert asw.EXPECTED_PRIOR_SCREEN_COUNT == 48
    assert len(asw.FROZEN_HASHES) == 129
    assert len(asw.s3.FROZEN_HASHES) == 68
    snap = asw._integrity_snapshot()
    assert snap["frozen_key_files_count"] == 129
    assert snap["frozen_key_files_all_unchanged"] is True
    assert snap["prior_screening_historical_hashes"]["count"] == 48
    assert snap["prior_screening_historical_hashes"]["all_unchanged"] is True
    assert asw._integrity_ok(snap) is True
    bad = dict(snap)
    bad["frozen_key_files_count"] = 128
    assert asw._integrity_ok(bad) is False


def test_best_weight_verdict_selects_highest_mean():
    r = _synth(primary_means={
        "weight_0.0": 0.30, "weight_0.1": 0.31,
        "weight_0.25": 0.35, "weight_0.5": 0.32})
    dec = asw.decide(r)
    assert dec["verdict"] == asw.VERDICT_BEST
    assert dec["best_weight"] == 0.25
    assert dec["best_arm"] == "weight_0.25"
    assert dec["best_mean_pellets_per_episode"] == pytest.approx(0.35)
    assert dec["baseline_mean_pellets_per_episode"] == pytest.approx(0.30)
    assert dec["best_minus_baseline_mean"] == pytest.approx(0.05)
    assert dec["any_weight_beats_baseline"] is True
    assert dec["positive"] is True
    assert dec["beating_weights"] == [0.1, 0.25, 0.5]
    assert dec["primary_arm_means_pellets_per_episode"] == {
        "weight_0.0": 0.30, "weight_0.1": 0.31,
        "weight_0.25": 0.35, "weight_0.5": 0.32}
    assert dec["complete_rule_used"] is False
    assert dec["p_value_used"] is False
    assert dec["per_seed_gate_used"] is False
    assert dec["oracle_dynamics_used"] is False
    assert dec["secondary_best_weight_descriptive"] == 0.25


def test_baseline_highest_gives_no_weight_verdict():
    r = _synth(primary_means={
        "weight_0.0": 0.30, "weight_0.1": 0.25,
        "weight_0.25": 0.29, "weight_0.5": 0.20})
    dec = asw.decide(r)
    assert dec["verdict"] == asw.VERDICT_NO_WEIGHT
    assert dec["best_weight"] == 0.0
    assert dec["best_arm"] == asw.BASELINE_ARM
    assert dec["best_minus_baseline_mean"] == 0.0
    assert dec["baseline_mean_pellets_per_episode"] == pytest.approx(0.30)
    assert dec["any_weight_beats_baseline"] is False
    assert dec["positive"] is False
    assert dec["beating_weights"] == []
    assert dec["max_nonzero_weight_mean_pellets_per_episode"] == \
        pytest.approx(0.29)
    assert dec["max_nonzero_minus_baseline_mean"] == pytest.approx(-0.01)


def test_tie_among_top_nonzero_weights_picks_smallest_weight():
    r = _synth(primary_means={
        "weight_0.0": 0.30, "weight_0.1": 0.40,
        "weight_0.25": 0.40 + 5e-13, "weight_0.5": 0.38})
    dec = asw.decide(r)
    assert dec["verdict"] == asw.VERDICT_BEST
    assert dec["best_weight"] == 0.1
    assert dec["best_arm"] == "weight_0.1"
    r2 = _synth(primary_means={
        "weight_0.0": 0.30, "weight_0.1": 0.40,
        "weight_0.25": 0.40 + 2e-12, "weight_0.5": 0.38})
    dec2 = asw.decide(r2)
    assert dec2["verdict"] == asw.VERDICT_BEST
    assert dec2["best_weight"] == 0.25


def test_tie_tolerance_boundary_vs_baseline():
    r0 = _synth(primary_means={
        "weight_0.0": 0.30, "weight_0.1": 0.30,
        "weight_0.25": 0.30, "weight_0.5": 0.30})
    assert asw.decide(r0)["verdict"] == asw.VERDICT_NO_WEIGHT
    r_tiny = _synth(primary_means={
        "weight_0.0": 0.30, "weight_0.1": 0.30 + 5e-13,
        "weight_0.25": 0.30, "weight_0.5": 0.30})
    dec_tiny = asw.decide(r_tiny)
    assert dec_tiny["verdict"] == asw.VERDICT_NO_WEIGHT
    assert dec_tiny["best_weight"] == 0.0
    r_pos = _synth(primary_means={
        "weight_0.0": 0.30, "weight_0.1": 0.30 + 2e-12,
        "weight_0.25": 0.30, "weight_0.5": 0.30})
    dec_pos = asw.decide(r_pos)
    assert dec_pos["verdict"] == asw.VERDICT_BEST
    assert dec_pos["best_weight"] == 0.1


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
    bad["analysis"]["by_scorer"][asw.PRIMARY_OPTION]["arms"][
        "weight_0.25"]["pellets_per_episode"]["mean"] = None
    assert asw.decide(bad)["verdict"] == asw.VERDICT_INCOMPLETE
    bad2 = _synth()
    bad2["analysis"]["by_scorer"][asw.SECONDARY_OPTION]["arms"][
        "weight_0.5"]["pellets_per_episode"]["mean"] = None
    assert asw.decide(bad2)["verdict"] == asw.VERDICT_INCOMPLETE
    bad3 = _synth()
    bad3["analysis"]["by_scorer"].pop(asw.SECONDARY_OPTION)
    assert asw.decide(bad3)["verdict"] == asw.VERDICT_INCOMPLETE
    assert asw.decide({"mode": "formal"})["verdict"] == \
        asw.VERDICT_INCOMPLETE


def test_healthcheck_validator_rejects_empty_document():
    out = asw.validate_healthcheck({})
    assert out["passed"] is False
    assert out["errors"]
    assert out["checks"]["mode_is_healthcheck"] is False
    assert out["checks"]["completed_runs_8"] is False
    assert out["checks"]["frozen_count_is_129"] is False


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
        "seed": 150,
        "train_seconds": 1.0,
        "nested": {"plan_seconds": 2.0, "value": 3.0},
        "list": [{"total_seed_seconds": 4.0, "k": 5.0}],
        "wall_seconds": 9.0,
    }
    stripped = ms._strip_timings(payload)
    assert stripped == {
        "seed": 150, "nested": {"value": 3.0}, "list": [{"k": 5.0}]}
    assert asw._parse_cell_id("weight_0.25::value_only_h256") == (
        "weight_0.25", "value_only_h256")
    for key in ("train_seconds", "plan_seconds", "wall_seconds",
                "data_seconds", "value_head_train_seconds",
                "total_seed_seconds", "runs_wall_seconds"):
        assert key in ms.TIMING_KEYS


def test_arm_world_model_dict_and_payload():
    wm0 = asw._arm_wm_dict("weight_0.0")
    assert wm0["arm"] == "weight_0.0"
    assert wm0["action_swap_enabled"] is False
    assert wm0["action_swap_weight"] == 0.0
    assert wm0["action_swap_tau"] == 1.0
    assert wm0["param_count"] == 219461
    assert wm0["train_kwargs"]["pred_action_swap"] is False
    assert asw._train_kwargs_match_arm(
        wm0["train_kwargs"], "weight_0.0")
    wm25 = asw._arm_wm_dict("weight_0.25")
    assert wm25["arm"] == "weight_0.25"
    assert wm25["action_swap_enabled"] is True
    assert wm25["action_swap_weight"] == 0.25
    assert wm25["train_kwargs"]["pred_action_swap"] is True
    assert asw._train_kwargs_match_arm(
        wm25["train_kwargs"], "weight_0.25")
    assert not asw._train_kwargs_match_arm(
        wm25["train_kwargs"], "weight_0.5")
    payload = asw._arm_payload()
    assert set(payload) == set(asw.ARM_ORDER)
    assert payload["weight_0.0"]["pred_action_swap"] is False
    assert payload["weight_0.0"]["action_swap_weight"] == 0.0
    assert payload["weight_0.1"]["pred_action_swap"] is True
    assert payload["weight_0.25"]["action_swap_weight"] == 0.25
    assert payload["weight_0.5"]["action_swap_weight"] == 0.5
    assert all(payload[a]["action_swap_tau"] == 1.0
               for a in asw.ARM_ORDER)
