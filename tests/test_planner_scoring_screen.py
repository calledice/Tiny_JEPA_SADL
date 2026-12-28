"""Tests for the pre-declared seeds 118-120 three-arm scoring screening.

These tests cover the scoring-screening helpers/gates, the strict view
permission self-check, the reward-head precheck, and the frozen protocol
thresholds/historical hash guard.  They never train the 3 base models or run
the formal seeds 0-9.
"""

import copy
import json
import os
import sys

import numpy as np
import pytest

from tiny_jepa import TinyJEPA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import planner_scoring_screen as scr  # noqa: E402


def _ok_precheck(corr=0.5, auc=0.8):
    return {
        "n": 1024, "n_eat": 512, "n_non_eat": 512,
        "corr": corr, "auc": auc, "mse": 0.1, "r2": 0.4,
        "mean_pred_eat": 1.0, "mean_pred_non_eat": 0.0,
        "target_mean": 0.5, "pred_mean": 0.5, "finite": True,
    }


def _make_models(corrs=(0.5, 0.5, 0.5), aucs=(0.8, 0.8, 0.8),
                 permission=True, value_ok=True, seeds=None):
    seeds = list(scr.SEEDS if seeds is None else seeds)
    models = []
    for i, seed in enumerate(seeds):
        models.append({
            "seed": seed,
            "status": "completed",
            "failure_class": "none",
            "reward_precheck": _ok_precheck(
                corr=corrs[i] if i < len(corrs) else 0.5,
                auc=aucs[i] if i < len(aucs) else 0.8),
            "strict_view_permission_check": {
                "passed": bool(permission), "checks": {}, "errors": []},
            "value_head_status": "completed" if value_ok else "not_run",
            "nonfinite": False,
        })
    return models


def _hashes_ok(n=2):
    d = {}
    for i in range(n):
        rel = f"fake/frozen_{i}.txt"
        d[rel] = {"expected": "abc", "actual": "abc", "unchanged": True}
    return d


def _make_result(pelletsA=(0.6, 0.6, 0.6), pelletsB=(0.6, 0.6, 0.6),
                 pelletsC=(0.9, 0.9, 0.9), corrs=(0.5, 0.5, 0.5),
                 aucs=(0.8, 0.8, 0.8), permission=True, value_ok=True,
                 hashes_before=None, hashes_after=None,
                 completed_runs=9, planned_runs=9, exceeded=False,
                 arms_present=True):
    seeds = list(scr.SEEDS)
    arms = {}
    for arm, vals in (("value_only", pelletsA),
                      ("reward_only", pelletsB),
                      ("reward_plus_value", pelletsC)):
        runs = []
        n = 3 if arms_present else 0
        for i in range(n):
            if not arms_present or i >= completed_runs - (0 if arm == "value_only" else 0):
                pass
            runs.append({
                "seed": seeds[i],
                "status": "completed",
                "failure_class": "none",
                "metrics": {"pellets_per_episode": float(vals[i]),
                            "mean_distance_px": 4.0},
                "nonfinite": False,
            })
        arms[arm] = {"runs": runs, "summary": {}}
    if completed_runs != planned_runs:
        # Truncate one run to simulate incomplete planning.
        short = arms["value_only"]["runs"][:max(0, len(
            arms["value_only"]["runs"]) - 1)]
        arms["value_only"]["runs"] = short
        if completed_runs >= 9:
            arms["reward_plus_value"]["runs"] = []
    return {
        "protocol_sha256": "p",
        "script_sha256": "s",
        "models": _make_models(corrs, aucs, permission, value_ok),
        "arms": arms,
        "integrity": {
            "historical_hashes_before":
                _hashes_ok() if hashes_before is None else hashes_before,
            "historical_hashes_after":
                _hashes_ok() if hashes_after is None else hashes_after,
            "planning_skipped_reason": None,
        },
        "budget": {
            "max_seconds": 900.0,
            "wall_seconds": 10.0,
            "exceeded": bool(exceeded),
            "models_planned": 3,
            "models_completed": 3,
            "planned_runs": planned_runs,
            "completed_runs": completed_runs,
            "completion_rate": completed_runs / planned_runs,
            "complete": bool(completed_runs == planned_runs and not exceeded),
        },
    }


def test_predeclared_constants_exact():
    assert scr.SEEDS == [118, 119, 120]
    assert scr.SCORING_ARMS == (
        "value_only", "reward_only", "reward_plus_value")
    assert scr.BETA == 1.0
    assert scr.PLAN_HORIZON == 4
    assert scr.PLAN_GAMMA == 1.0
    assert scr.PRE_CORR_MIN == 0.0
    assert scr.PRE_AUC_MIN == 0.5
    assert scr.MAIN_STRICT_SEEDS_MIN == 3
    assert scr.MAIN_MEAN_DIFF_MIN == 0.25
    assert scr.MAIN_PLAN_FLOOR == 0.75
    assert scr.STRICT_EPS == 1e-12
    assert scr.PLAN_EPISODES == 24
    assert scr.PLAN_EP_LEN == 64
    assert scr.PLAN_SEED == 9000
    assert scr.PLAN_SAMPLES == 64
    assert scr.PLAN_ELITE == 16
    assert scr.PLAN_ITERS == 3
    assert scr.TRAIN_EPISODES == 64 and scr.TRAIN_EP_LEN == 32
    assert scr.TRAIN_SEED == 12345
    assert scr.EVAL_EPISODES == 16 and scr.EVAL_EP_LEN == 32
    assert scr.EVAL_SEED == 54321
    assert scr.BASE_TRAIN_KWARGS == {
        "pred_residual": True, "rollout_steps": 4}
    assert scr.STEPS == 600 and scr.BATCH == 128
    assert scr.SIGREG_M == 128
    assert scr.VALUE_SIGMA == 8.0 and scr.VALUE_IMAGINED == 4000
    assert scr.VALUE_MAX_ROLLOUT == 5 and scr.VALUE_STEPS == 1500
    assert scr.VALUE_BATCH == 128 and scr.VALUE_LR == 1e-3
    assert scr.VALUE_HIDDEN == 64 and scr.VALUE_SEED == 0
    assert scr.PRED_SAMPLES == 1024 and scr.PRED_SEED == 777
    assert scr.PROTOCOL_REL == (
        "experiments/planner_scoring_screen/protocol.md")
    assert len(scr.HISTORICAL_HASHES) == 36
    assert scr.FORMAL_FOLLOW_UP_PLAN["seeds"] == list(range(10))
    assert scr.FORMAL_FOLLOW_UP_PLAN["planned_planning_runs"] == 30


def test_historical_hashes_all_present_and_unchanged():
    hashes = scr._hash_historical()
    assert len(hashes) == 36
    assert scr._hashes_all_unchanged(hashes)
    assert hashes["experiments/sadl_bottleneck_diag/report.md"][
        "unchanged"] is True
    assert hashes["experiments/sadl_trial_v7/screening.json"][
        "unchanged"] is True
    # The new screening files are not in the frozen historical set.
    assert scr.PROTOCOL_REL not in scr.HISTORICAL_HASHES
    assert scr.SCRIPT_REL not in scr.HISTORICAL_HASHES


def test_corr_and_auc_helpers():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert scr._corr(x, 2.0 * x + 1.0) == pytest.approx(1.0)
    assert scr._corr(x, -x) == pytest.approx(-1.0)
    assert np.isnan(scr._corr([1.0, 1.0], [0.0, 1.0]))

    # Perfect separation, reversed, ties, and single-class behavior.
    assert scr._auc_binary([0.1, 0.2, 0.9, 1.0], [0, 0, 1, 1]) == \
        pytest.approx(1.0)
    assert scr._auc_binary([0.9, 0.8, 0.1, 0.0], [0, 0, 1, 1]) == \
        pytest.approx(0.0)
    assert scr._auc_binary([0.5, 0.5], [0, 1]) == pytest.approx(0.5)
    # pos scores [0.5, 1.0], neg [0.5, 0.0]: wins=3, ties=1 -> 3.5/4
    assert scr._auc_binary([0.5, 1.0, 0.5, 0.0], [1, 1, 0, 0]) == \
        pytest.approx(3.5 / 4.0)
    assert np.isnan(scr._auc_binary([0.1, 0.2], [1, 1]))


def test_precheck_gate_requires_3of3_corr_gt0_and_auc_gt0_5():
    models = _make_models()
    gate = scr._precheck_gate(models, scr.SEEDS)
    assert gate["passed"] is True
    assert all(gate["parts"].values())

    # One model corr == 0 must fail (strict > 0).
    gate = scr._precheck_gate(
        _make_models(corrs=(0.5, 0.0, 0.3)), scr.SEEDS)
    assert gate["passed"] is False
    assert gate["parts"]["corr_finite_and_gt_0_3of3"] is False

    # One model AUC == 0.5 must fail (strict > 0.5).
    gate = scr._precheck_gate(
        _make_models(aucs=(0.8, 0.5, 0.8)), scr.SEEDS)
    assert gate["passed"] is False
    assert gate["parts"]["auc_finite_and_gt_0_5_3of3"] is False

    # None/NaN corr or AUC fails.
    models = _make_models()
    models[1]["reward_precheck"]["corr"] = None
    gate = scr._precheck_gate(models, scr.SEEDS)
    assert gate["passed"] is False
    models = _make_models()
    models[2]["reward_precheck"]["auc"] = float("nan")
    gate = scr._precheck_gate(models, scr.SEEDS)
    assert gate["passed"] is False

    # Missing model / model error fails.
    models = _make_models(seeds=[118, 119])
    assert scr._precheck_gate(models, scr.SEEDS)["passed"] is False
    models = _make_models()
    models[0]["status"] = "error"
    assert scr._precheck_gate(models, scr.SEEDS)["passed"] is False


def test_strict_view_permission_and_reward_precheck_runtime():
    model = TinyJEPA(seed=0)
    perm = scr._strict_view_permission_check(model)
    assert perm["passed"] is True
    assert all(perm["checks"].values())
    assert perm["checks"]["allows_reward"] is True
    assert perm["checks"]["forbids_reward_when_disabled"] is True
    assert perm["checks"]["forbids_attr_plan"] is True

    rng = np.random.default_rng(3)
    frames = rng.normal(size=(16, 33, 32, 32)).astype(np.float32)
    actions = rng.integers(0, 5, size=(16, 32), dtype=np.int64)
    shaped = np.where(actions == 0, 1.0, 0.2).astype(np.float32)
    heldout = {"frames": frames, "actions": actions, "shaped": shaped}
    pc = scr._reward_head_precheck(
        model, heldout, pred_samples=32, pred_seed=777)
    assert pc["n"] == 32
    assert pc["n_eat"] + pc["n_non_eat"] == 32
    assert pc["finite"] is True
    assert 0.0 <= pc["auc"] <= 1.0
    assert -1.0 <= pc["corr"] <= 1.0


def test_decide_go_when_all_gates_pass():
    result = _make_result()
    dec = scr._decide(result, scr.SEEDS)
    assert dec["verdict"] == "GO"
    assert dec["status"] == "complete"
    assert dec["G0_completion_and_integrity"] is True
    assert dec["G_pre_reward_head_signal"] is True
    assert dec["G_main_scoring_improvement"] is True
    assert dec["failed_gates"] == []
    assert dec["formal_seeds_0_9_run"] is False
    paired = dec["paired_3_seed"]
    assert paired["n_seeds_C_strictly_gt_A"] == 3
    assert paired["mean_paired_diff_C_minus_A"] == pytest.approx(0.3)
    assert paired["mean_C_reward_plus_value"] == pytest.approx(0.9)
    # Boundary exact pass: diff == 0.25 and candidate mean == 0.75.
    result = _make_result(
        pelletsA=(0.5, 0.5, 0.5), pelletsB=(0.75, 0.75, 0.75),
        pelletsC=(0.75, 0.75, 0.75))
    dec = scr._decide(result, scr.SEEDS)
    assert dec["verdict"] == "GO"


@pytest.mark.parametrize("case", [
    "strict_2of3", "mean_diff", "floor", "reward_only_not_worse"])
def test_decide_main_gate_each_failure_criterion(case):
    if case == "strict_2of3":
        # diffs = +0.4, +0.2, -0.1 -> only 2/3 strictly better; mean > 0.25.
        kwargs = dict(pelletsA=(0.5, 0.6, 0.9),
                      pelletsB=(0.5, 0.6, 0.9),
                      pelletsC=(0.9, 0.8, 0.8))
        failed_part = "candidate_strictly_gt_baseline_3of3"
    elif case == "mean_diff":
        # diffs all +0.24, candidate 0.84 >= 0.75, C >= B.
        kwargs = dict(pelletsA=(0.6, 0.6, 0.6),
                      pelletsB=(0.6, 0.6, 0.6),
                      pelletsC=(0.84, 0.84, 0.84))
        failed_part = "mean_paired_diff_ge_0_25"
    elif case == "floor":
        # diffs all +0.3 but candidate mean 0.7 < 0.75.
        kwargs = dict(pelletsA=(0.4, 0.4, 0.4),
                      pelletsB=(0.4, 0.4, 0.4),
                      pelletsC=(0.7, 0.7, 0.7))
        failed_part = "candidate_mean_ge_0_75"
    else:
        # All C > A and C mean 0.8 >= 0.75 but B mean 0.9 > C.
        kwargs = dict(pelletsA=(0.5, 0.5, 0.5),
                      pelletsB=(0.9, 0.9, 0.9),
                      pelletsC=(0.8, 0.8, 0.8))
        failed_part = "candidate_mean_ge_reward_only_mean"
    dec = scr._decide(_make_result(**kwargs), scr.SEEDS)
    assert dec["verdict"] == "NO_GO"
    assert dec["status"] == "main_gate_failed"
    assert dec["G0_completion_and_integrity"] is True
    assert dec["G_pre_reward_head_signal"] is True
    assert dec["G_main_scoring_improvement"] is False
    assert dec["G_main_parts"][failed_part] is False
    assert dec["failed_gates"] == ["G_main"]


def test_decide_precheck_fail_stops_before_planning():
    result = _make_result(corrs=(0.5, 0.0, 0.5))
    # Simulate the script's precheck-fail path: no planning runs / value heads.
    for arm in scr.SCORING_ARMS:
        result["arms"][arm]["runs"] = []
    for m in result["models"]:
        m["value_head_status"] = "not_run"
    result["budget"]["completed_runs"] = 0
    result["integrity"]["planning_skipped_reason"] = "precheck_failed"
    dec = scr._decide(result, scr.SEEDS)
    assert dec["verdict"] == "NO_GO"
    assert dec["status"] == "precheck_failed"
    assert dec["G0_completion_and_integrity"] is False
    assert dec["G_pre_reward_head_signal"] is False
    assert dec["G_main_scoring_improvement"] is False
    assert "G_pre" in dec["failed_gates"]
    assert "planning controls were NOT run" in dec["basis"]
    assert dec["paired_3_seed"]["evaluated"] is False


def test_decide_g0_failures():
    # Permission failure.
    result = _make_result(permission=False)
    for arm in scr.SCORING_ARMS:
        result["arms"][arm]["runs"] = []
    result["budget"]["completed_runs"] = 0
    dec = scr._decide(result, scr.SEEDS)
    assert dec["verdict"] == "NO_GO"
    assert dec["status"] == "permission_failed"
    assert dec["G0_completion_and_integrity"] is False
    assert dec["G0_parts"]["strict_view_permission_check_passed"] is False

    # Historical hash changed after the run.
    after = _hashes_ok()
    after["fake/frozen_0.txt"]["actual"] = "tampered"
    after["fake/frozen_0.txt"]["unchanged"] = False
    result = _make_result(hashes_after=after)
    dec = scr._decide(result, scr.SEEDS)
    assert dec["verdict"] == "NO_GO"
    assert dec["status"] == "integrity_failed"
    assert dec["G0_completion_and_integrity"] is False
    assert dec["G_pre_reward_head_signal"] is True
    assert dec["G_main_scoring_improvement"] is True

    # Historical hash missing before.
    result = _make_result(hashes_before={})
    dec = scr._decide(result, scr.SEEDS)
    assert dec["verdict"] == "NO_GO"
    assert dec["G0_parts"]["historical_hashes_unchanged_before"] is False

    # Incomplete base models.
    result = _make_result()
    result["models"] = result["models"][:2]
    result["budget"]["models_completed"] = 2
    dec = scr._decide(result, scr.SEEDS)
    assert dec["verdict"] == "NO_GO"
    assert dec["status"] == "incomplete_models"

    # Value-head failure.
    result = _make_result(value_ok=False)
    for arm in scr.SCORING_ARMS:
        result["arms"][arm]["runs"] = []
    result["budget"]["completed_runs"] = 0
    dec = scr._decide(result, scr.SEEDS)
    assert dec["verdict"] == "NO_GO"
    assert dec["G0_completion_and_integrity"] is False
    assert dec["G0_parts"]["value_heads_completed_3of3"] is False

    # Incomplete planning (8/9).
    result = _make_result(completed_runs=8)
    dec = scr._decide(result, scr.SEEDS)
    assert dec["verdict"] == "NO_GO"
    assert dec["status"] == "incomplete_planning"
    assert dec["G0_parts"]["planning_completed_9of9"] is False

    # Budget exceeded even if results exist.
    result = _make_result(exceeded=True)
    dec = scr._decide(result, scr.SEEDS)
    assert dec["verdict"] == "NO_GO"
    assert dec["status"] == "budget_exceeded"
    assert dec["G0_parts"]["planning_completed_9of9"] is False

    # Missing protocol/script hashes fails G0.
    result = _make_result()
    result["protocol_sha256"] = None
    dec = scr._decide(result, scr.SEEDS)
    assert dec["verdict"] == "NO_GO"
    assert dec["G0_parts"]["protocol_and_script_sha256_recorded"] is False

    # Non-finite planning flag fails G0 and GO.
    result = _make_result()
    result["arms"]["value_only"]["runs"][0]["nonfinite"] = True
    dec = scr._decide(result, scr.SEEDS)
    assert dec["verdict"] == "NO_GO"
    assert dec["G0_parts"]["no_nonfinite"] is False


def test_plan_metrics_finite():
    ok = {
        "pellets_per_episode": 0.5,
        "mean_distance_px": 4.2,
        "per_episode_pellets": [0, 1],
        "mean_distance_per_episode": [3.0, 4.0],
        "action_histogram": [1, 1, 0, 0, 0],
    }
    assert scr._plan_metrics_finite(ok) is True
    bad = dict(ok, mean_distance_px=float("nan"))
    assert scr._plan_metrics_finite(bad) is False
    bad = dict(ok, per_episode_pellets=[0, float("inf")])
    assert scr._plan_metrics_finite(bad) is False
    bad = dict(ok, action_histogram=[])
    assert scr._plan_metrics_finite(bad) is False


def test_json_clean_no_nan_and_serializable():
    obj = {"a": float("nan"), "b": np.float32(1.5), "c": [np.int64(2)],
           "d": np.array([1.0, 2.0])}
    cleaned = scr._json_clean(obj)
    assert cleaned["a"] is None
    assert cleaned["b"] == pytest.approx(1.5)
    assert cleaned["c"] == [2]
    assert cleaned["d"] == [1.0, 2.0]
    text = json.dumps(cleaned, allow_nan=False)
    assert "NaN" not in text


def test_main_refuses_wrong_seeds_and_existing_output(tmp_path):
    out = tmp_path / "x.json"
    with pytest.raises(ValueError):
        scr.main(["--seeds", "0,1,2", "--out", str(out)])
    out.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        scr.main(["--out", str(out)])
    assert out.read_text(encoding="utf-8") == "{}"
    # Protected historical target is refused before running.
    with pytest.raises(SystemExit):
        scr.main(["--out", os.path.join(
            ROOT, "experiments/sadl_trial_v7/screening.json"),
            "--overwrite"])
