"""Tests for the pre-registered seeds 124-126 action-bias screening.

These tests exercise the screening script's constants/hashes, strict
value-only permission self-check (including action_bias=True), geometry
record helper, action-bias metadata helper, and every pre-declared G0 /
G_pred / G_plan decision branch on synthetic results.  They never run seeds
124-126 models or formal seeds 0-9.
"""

import copy
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import planner_scoring_screen as pss  # noqa: E402
import pred_target_screen as pts  # noqa: E402
import action_bias_screen as abias  # noqa: E402
from tiny_jepa.model import TinyJEPA  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic screening-result builder
# ---------------------------------------------------------------------------

def _model_rec(seed, *, h1_norm=1.0, h4_norm=0.9, h1_gap=0.010,
               h4_gap=0.004, h1_vroll=0.42, h4_vroll=0.15,
               online_z_erank=8.0, online_h_erank=8.0,
               online_ce=0.9, online_rms=1.0,
               ema_z_erank=8.0, ema_ce=0.9,
               status="completed", value_head_status="completed",
               permission_passed=True, nonfinite=False):
    return {
        "arm": None, "seed": seed, "status": status,
        "failure_class": "none" if status == "completed" else "error",
        "nonfinite": bool(nonfinite),
        "value_head_status": value_head_status,
        "value_head_info": {
            "final_mse": 0.02, "initial_mse": 0.1},
        "strict_view_permission_check": {
            "passed": bool(permission_passed), "checks": {}, "errors": []},
        "geometry": {
            "online_h_effective_rank": float(online_h_erank),
            "online_h_top_eigen_share": 0.2,
            "online_h_centered_energy_fraction": 0.9,
            "online_z_effective_rank": float(online_z_erank),
            "online_z_top_eigen_share": 0.2,
            "online_z_centered_energy_fraction": float(online_ce),
            "online_h_rms": 0.5,
            "online_z_rms": float(online_rms),
            "online_z_mean_norm": 1.0,
            "ema_z_effective_rank": float(ema_z_erank),
            "ema_z_top_eigen_share": 0.2,
            "ema_z_centered_energy_fraction": float(ema_ce),
            "ema_z_rms": 1.0,
            "online_ema_z_mse": 0.01,
            "online_ema_z_cosine": 0.99,
            "online_ema_z_rms_ratio": 1.0,
            "pred_z_effective_rank": 7.0,
            "pred_z_top_eigen_share": 0.2,
            "pred_z_centered_energy_fraction": 0.8,
            "pred_z_rms": 0.9,
            "true_next_z_effective_rank": 8.0,
            "true_next_z_top_eigen_share": 0.2,
            "true_next_z_centered_energy_fraction": 0.88,
            "true_next_z_rms": 0.98,
        },
        "latent_geometry": {
            "action_explained_latent_variance_fraction": 0.2,
            "predictor_action_to_state_variance_ratio": 0.3,
            "pred_mse_1step": 0.1,
            "copy_latent_mse_1step": 0.2,
            "value_real_corr": 0.6,
            "value_imag1_corr": 0.5,
        },
        "horizons": {
            "horizon1": {
                "pred_norm_mse": float(h1_norm),
                "action_swap_gap_h": float(h1_gap),
                "value_rollout_corr": float(h1_vroll),
            },
            "horizon4": {
                "pred_norm_mse": float(h4_norm),
                "action_swap_gap_h": float(h4_gap),
                "value_rollout_corr": float(h4_vroll),
            },
        },
        "train_history_summary": {"loss": {"first": 1.0, "last": 0.5}},
    }


def _run_rec(seed, pellets, distance=4.0, *, status="completed",
             nonfinite=False):
    rec = {
        "seed": seed, "status": status,
        "failure_class": "none" if status == "completed" else "error",
        "nonfinite": bool(nonfinite),
        "plan_seconds": 1.0,
    }
    if status == "completed":
        rec["metrics"] = {
            "pellets_per_episode": float(pellets),
            "mean_distance_px": float(distance),
        }
        rec["per_episode_pellets"] = [int(pellets)] * 24
        rec["mean_distance_per_episode"] = [float(distance)] * 24
        rec["action_histogram"] = [0.2, 0.2, 0.2, 0.2, 0.2]
    return rec


def _synthetic_go_result():
    hashes = abias._hash_historical_local()
    assert abias._hashes_all_unchanged(hashes)
    h_after = copy.deepcopy(hashes)
    result = {
        "protocol_sha256": "proto-sha",
        "script_sha256": "script-sha",
        "integrity": {
            "historical_hashes_before": hashes,
            "historical_hashes_after": h_after,
            "planning_skipped_reason": None,
        },
        "budget": {
            "max_seconds": 900.0, "wall_seconds": 10.0, "exceeded": False,
            "models_completed": 6, "value_heads_completed": 6,
            "completed_runs": 6,
        },
        "arms": {},
    }
    for arm in abias.ARMS:
        models = []
        runs = []
        for seed in abias.SEEDS:
            if arm == "no_action_bias":
                rec = _model_rec(
                    seed, h1_norm=1.00, h4_norm=0.90, h1_gap=0.010,
                    h4_gap=0.004, h1_vroll=0.42, h4_vroll=0.15,
                    online_z_erank=8.0, online_h_erank=8.0, online_ce=0.90,
                    online_rms=1.00, ema_z_erank=8.0, ema_ce=0.90)
                pellets = 0.40
            else:
                rec = _model_rec(
                    seed, h1_norm=0.92, h4_norm=0.83, h1_gap=0.030,
                    h4_gap=0.006, h1_vroll=0.50, h4_vroll=0.25,
                    online_z_erank=7.5, online_h_erank=7.5, online_ce=0.85,
                    online_rms=0.95, ema_z_erank=8.0, ema_ce=0.90)
                pellets = 0.80
            rec["arm"] = arm
            models.append(rec)
            runs.append(_run_rec(seed, pellets))
        result["arms"][arm] = {
            "models": models, "runs": runs, "summary": {},
            "pre_summary": {},
        }
    return result


def _set(result, arm, seed, path, value, kind=None):
    if isinstance(path, str):
        path = (path,)
    arm_obj = result["arms"][arm]
    kinds = (kind,) if kind is not None else ("models", "runs")
    for kind_name in kinds:
        for rec in arm_obj[kind_name]:
            if int(rec.get("seed", -1)) != int(seed):
                continue
            if path[0] not in rec:
                continue
            cur = rec
            for part in path[:-1]:
                cur = cur[part]
            cur[path[-1]] = value
            return
    raise KeyError((arm, seed, path))


def _set_all(result, arm, path, value):
    for seed in abias.SEEDS:
        _set(result, arm, seed, path, value)


def _set_arms(result, kind, path, values):
    """values: {arm: value} applied to all seeds."""
    for arm, value in values.items():
        _set_all(result, arm, path, value)


# ---------------------------------------------------------------------------
# Constants / protocol / hashes
# ---------------------------------------------------------------------------

def test_protocol_constants_config_and_arm_identity():
    assert abias.SEEDS == [124, 125, 126]
    assert abias.ARMS == ("no_action_bias", "action_bias")
    assert abias.BASE_TRAIN_KWARGS == {
        "pred_residual": True, "rollout_steps": 4, "pred_target": "ema"}
    assert abias.ARM_TRAIN_KWARGS == {
        "no_action_bias": {"pred_residual": True, "rollout_steps": 4,
                           "pred_target": "ema", "action_bias": False},
        "action_bias": {"pred_residual": True, "rollout_steps": 4,
                        "pred_target": "ema", "action_bias": True},
    }
    # Exactly the same architecture and training/eval budget; only the
    # action-bias flag differs; both keep pred_target="ema"; no SADL,
    # action_swap, action_aux or reward scoring.
    a = dict(abias.ARM_TRAIN_KWARGS["no_action_bias"])
    b = dict(abias.ARM_TRAIN_KWARGS["action_bias"])
    assert a.pop("action_bias") is False
    assert b.pop("action_bias") is True
    assert a == b == abias.BASE_TRAIN_KWARGS
    assert a["pred_target"] == "ema"
    assert abias.PARAM_COUNT_EXPECTED == {
        "no_action_bias": 219461, "action_bias": 219621}
    assert abias.PARAM_COUNT_EXPECTED["action_bias"] - \
        abias.PARAM_COUNT_EXPECTED["no_action_bias"] == 5 * 32
    assert (abias.STEPS, abias.BATCH, abias.LR, abias.SIGREG_M) == (
        600, 128, 3e-4, 128)
    assert (abias.TRAIN_EPISODES, abias.TRAIN_EP_LEN, abias.TRAIN_SEED) == (
        64, 32, 12345)
    assert (abias.EVAL_EPISODES, abias.EVAL_EP_LEN, abias.EVAL_SEED) == (
        16, 32, 54321)
    assert (abias.PRED_SAMPLES, abias.PRED_SEED) == (1024, 777)
    assert (abias.VALUE_SIGMA, abias.VALUE_IMAGINED,
            abias.VALUE_MAX_ROLLOUT) == (8.0, 4000, 5)
    assert (abias.VALUE_STEPS, abias.VALUE_BATCH, abias.VALUE_LR,
            abias.VALUE_HIDDEN, abias.VALUE_SEED) == (1500, 128, 1e-3, 64, 0)
    assert (abias.PLAN_EPISODES, abias.PLAN_EP_LEN, abias.PLAN_SEED) == (
        24, 64, 9000)
    assert (abias.PLAN_HORIZON, abias.PLAN_SAMPLES, abias.PLAN_ELITE,
            abias.PLAN_ITERS, abias.PLAN_GAMMA) == (4, 64, 16, 3, 1.0)
    assert abias.MAX_SECONDS_DEFAULT == 900.0
    # Frozen pre-declared thresholds (identical to previous screening).
    assert abias.PRED_MEAN_IMPROVEMENT_MIN == 0.05
    assert abias.ACTION_GAP_H1_FLOOR == 0.02
    assert abias.VALUE_ROLLOUT_H1_FLOOR == 0.45
    assert abias.VALUE_ROLLOUT_H4_FLOOR == 0.20
    assert abias.ONLINE_Z_ERANK_FLOOR == 1.0
    assert abias.ONLINE_H_ERANK_FLOOR == 1.0
    assert abias.EMA_Z_ERANK_FLOOR == 1.0
    assert abias.CENTERED_ENERGY_FLOOR == 0.25
    assert abias.RETENTION_VS_BASELINE_MIN == 0.75
    assert (abias.PLAN_STRICT_SEEDS_MIN, abias.PLAN_MEAN_DIFF_MIN,
            abias.PLAN_FLOOR, abias.STRICT_EPS) == (3, 0.25, 0.75, 1e-12)
    # Formal 10-seed proposal is conditional and never run here.
    plan = abias.FORMAL_FOLLOW_UP_PLAN
    assert plan["seeds"] == list(range(10))
    assert plan["planned_models"] == 20
    assert plan["planned_planning_runs"] == 20
    assert plan["arms"] == ["no_action_bias", "action_bias"]
    assert "NOT run" in plan["status"]
    assert "10/3" in plan["budget_estimate_rule"]
    assert "action_bias=True" in plan["primary_comparison"]


def test_protocol_file_exists_and_documents_frozen_gates():
    path = os.path.join(ROOT, abias.PROTOCOL_REL)
    assert os.path.exists(path)
    text = open(path, encoding="utf-8").read()
    for token in (
            "seeds 124–126", "action_bias=False", "action_bias=True",
            "no_action_bias", "pred_target=\"ema\"", "E[a]",
            "不运行正式 seeds 0–9", "G_pred", "G_plan", "G0",
            "pred_norm_mse_h1", "pred_norm_mse_h4",
            "action_swap_gap_h1", "action_swap_gap_h4",
            "value_rollout_corr_h1", "value_rollout_corr_h4",
            "≥ 0.05", "≥ 0.02", "≥ 0.45", "≥ 0.20",
            "effective_rank ≥ 1.0", "centered_energy_fraction ≥ 0.25",
            "0.75", "bottleneck", "瓶颈", "p < 0.05", "8/10",
            "219461", "219621", "48 项"):
        assert token in text, token
    assert "唯一" in text or "只做预测器目标对齐" in text
    assert "不混入" in text


def test_historical_hashes_48_and_all_unchanged():
    assert len(abias.HISTORICAL_HASHES) == 48
    assert len(pts.HISTORICAL_HASHES) == 42
    assert len(pss.HISTORICAL_HASHES) == 36
    for rel, expected in pts.HISTORICAL_HASHES.items():
        assert abias.HISTORICAL_HASHES[rel] == expected
    for rel, expected in pss.HISTORICAL_HASHES.items():
        assert abias.HISTORICAL_HASHES[rel] == expected
    added = set(abias.HISTORICAL_HASHES) - set(pts.HISTORICAL_HASHES)
    assert added == {
        "experiments/pred_target_screen/protocol.md",
        "examples/pred_target_screen.py",
        "experiments/pred_target_screen/screening.json",
        "experiments/pred_target_screen/screening.log",
        "experiments/pred_target_screen/report.md",
        "tests/test_pred_target_screen.py",
    }
    hashes = abias._hash_historical_local()
    assert set(hashes) == set(abias.HISTORICAL_HASHES)
    assert abias._hashes_all_unchanged(hashes)
    assert all(h["unchanged"] is True for h in hashes.values())
    # A changed hash must fail the integrity helper.
    bad = copy.deepcopy(hashes)
    first = next(iter(bad))
    bad[first]["actual"] = "0" * 64
    bad[first]["unchanged"] = False
    assert not abias._hashes_all_unchanged(bad)


# ---------------------------------------------------------------------------
# Strict view / geometry helper
# ---------------------------------------------------------------------------

def test_strict_view_permission_check_passes_on_real_models():
    for action_bias in (False, True):
        model = TinyJEPA(latent_dim=32, n_actions=5, seed=0,
                         pred_residual=True, action_bias=action_bias)
        chk = abias._strict_view_permission_check(model)
        assert chk["passed"] is True, (action_bias, chk)
        assert chk["errors"] == []
        for key in ("allows_encode", "allows_pred",
                    "forbids_head_reward", "forbids_head_pellet",
                    "forbids_head_agenth", "forbids_attr_plan",
                    "forbids_attr_encode_batch"):
            assert chk["checks"][key] is True, (action_bias, key)


def test_geometry_record_reports_online_ema_and_predictor_rank():
    rng = np.random.default_rng(0)
    heldout = {
        "frames": rng.random((2, 4, 32, 32), dtype=np.float32),
        "actions": rng.integers(0, 5, size=(2, 3)),
    }
    for action_bias in (False, True):
        model = TinyJEPA(latent_dim=32, n_actions=5, seed=1,
                         pred_residual=True, action_bias=action_bias)
        geom = abias._geometry_record(
            model, model.nets["enc"], heldout,
            pred_samples=8, pred_seed=777)
        required = (
            "online_h_effective_rank", "online_h_top_eigen_share",
            "online_h_centered_energy_fraction", "online_h_rms",
            "online_z_effective_rank", "online_z_top_eigen_share",
            "online_z_centered_energy_fraction", "online_z_rms",
            "online_z_mean_norm",
            "ema_z_effective_rank", "ema_z_top_eigen_share",
            "ema_z_centered_energy_fraction", "ema_z_rms",
            "online_ema_z_mse", "online_ema_z_cosine",
            "online_ema_z_rms_ratio",
            "pred_z_effective_rank", "pred_z_top_eigen_share",
            "pred_z_centered_energy_fraction", "pred_z_rms",
            "true_next_z_effective_rank",
            "true_next_z_top_eigen_share",
            "true_next_z_centered_energy_fraction", "true_next_z_rms",
        )
        for key in required:
            assert key in geom, (action_bias, key)
            assert np.isfinite(geom[key]), (action_bias, key)
        # Same encoder as target => online-EMA mismatch is zero.
        assert geom["online_ema_z_mse"] == pytest.approx(
            0.0, abs=1e-12)
        assert geom["online_ema_z_cosine"] == pytest.approx(
            1.0, abs=1e-6)


def test_action_bias_info_and_param_counts():
    plain = TinyJEPA(latent_dim=32, n_actions=5, seed=0,
                     pred_residual=True, action_bias=False)
    biased = TinyJEPA(latent_dim=32, n_actions=5, seed=0,
                      pred_residual=True, action_bias=True)
    plain_info = abias._action_bias_info(plain)
    assert plain_info["enabled"] is False
    assert plain_info["checkpoint_key_present"] is False
    assert plain_info["shape"] is None
    biased_info = abias._action_bias_info(biased)
    assert biased_info["enabled"] is True
    assert biased_info["checkpoint_key_present"] is True
    assert biased_info["shape"] == [5, 32]
    assert biased_info["total_l2"] == pytest.approx(0.0)
    assert biased_info["nonzero_rows"] == 0
    # Write the table directly and re-read metadata.
    biased.nets["pred"].action_bias[:] = 0.5
    biased_info = abias._action_bias_info(biased)
    assert len(biased_info["row_l2_norms"]) == 5
    assert all(v == pytest.approx(0.5 * np.sqrt(32))
               for v in biased_info["row_l2_norms"])
    assert biased_info["nonzero_rows"] == 5
    assert biased_info["total_l2"] == pytest.approx(
        np.sqrt(5 * 32) * 0.5)
    # Checkpoint parameter counts: +5*latent_dim for B.
    import sadl_v2_compare as v2
    assert v2._param_count(plain) == abias.PARAM_COUNT_EXPECTED[
        "no_action_bias"]
    assert v2._param_count(biased) == abias.PARAM_COUNT_EXPECTED[
        "action_bias"]


def test_plan_metrics_finite_and_json_clean():
    good = {
        "pellets_per_episode": 0.5, "mean_distance_px": 4.0,
        "per_episode_pellets": [0, 1, 0], "mean_distance_per_episode":
            [4.0, 3.0, 5.0], "action_histogram": [0.2] * 5,
    }
    assert abias._plan_metrics_finite(good)
    for k, bad_v in (("pellets_per_episode", float("nan")),
                     ("mean_distance_px", None),
                     ("per_episode_pellets", []),
                     ("action_histogram", [0.2, float("inf")])):
        bad = copy.deepcopy(good)
        bad[k] = bad_v
        assert not abias._plan_metrics_finite(bad), k
    cleaned = abias._json_clean({
        "a": np.float32(1.5), "b": float("nan"),
        "c": np.array([1.0, np.inf]), "d": np.bool_(True)})
    assert cleaned == {"a": 1.5, "b": None, "c": [1.0, None], "d": True}
    json.dumps(cleaned, allow_nan=False)


# ---------------------------------------------------------------------------
# Predictor gate
# ---------------------------------------------------------------------------

def test_predictor_gate_and_decide_go_on_synthetic_baseline():
    result = _synthetic_go_result()
    gate = abias._predictor_gate(result, abias.SEEDS)
    assert gate["passed"] is True
    assert len(gate["parts"]) == 20
    assert all(gate["parts"].values()), gate["parts"]
    dec = abias._decide(result, abias.SEEDS)
    assert dec["verdict"] == "GO"
    assert dec["status"] == "complete"
    assert dec["screening_only"] is True
    assert dec["formal_seeds_0_9_run"] is False
    assert dec["G0_completion_and_integrity"] is True
    assert dec["G_pred_predictor_and_geometry"] is True
    assert dec["G_plan_planning_improvement"] is True
    assert dec["G_plan_evaluated"] is True
    assert dec["failed_gates"] == []
    assert all(dec["G0_parts"].values()), dec["G0_parts"]
    assert all(dec["G_pred_parts"].values()), dec["G_pred_parts"]
    assert all(dec["G_plan_parts"].values()), dec["G_plan_parts"]
    paired = dec["paired_3_seed"]
    assert paired["evaluated"] is True
    assert paired["pellets_A_no_action_bias"] == [0.4, 0.4, 0.4]
    assert paired["pellets_B_action_bias"] == [0.8, 0.8, 0.8]
    assert paired["mean_paired_diff_B_minus_A"] == pytest.approx(0.4)
    assert "formal seeds 0-9 were NOT run" in dec["basis"]
    assert dec["formal_follow_up_plan"]["seeds"] == list(range(10))
    # Thresholds embedded in the decision are the frozen constants.
    th = dec["thresholds"]
    assert th["pred_mean_improvement_min"] == 0.05
    assert th["action_gap_h1_floor"] == 0.02
    assert th["plan_mean_paired_diff_min"] == 0.25
    assert th["plan_candidate_mean_min"] == 0.75


PREDICTOR_FAILURE_CASES = [
    # (name, mutation)
    ("h1_pred_strict_2of3",
     lambda r: _set(r, "action_bias", 124, (
         "horizons", "horizon1", "pred_norm_mse"), 1.00)),
    ("h1_pred_mean_improvement_0_03",
     lambda r: _set_arms(r, "models", (
         "horizons", "horizon1", "pred_norm_mse"),
         {"no_action_bias": 1.00, "action_bias": 0.97})),
    ("h4_pred_strict_2of3",
     lambda r: _set(r, "action_bias", 125, (
         "horizons", "horizon4", "pred_norm_mse"), 0.90)),
    ("h4_pred_mean_improvement_0_03",
     lambda r: _set_arms(r, "models", (
         "horizons", "horizon4", "pred_norm_mse"),
         {"no_action_bias": 0.90, "action_bias": 0.87})),
    ("h1_gap_strict_2of3",
     lambda r: _set(r, "action_bias", 126, (
         "horizons", "horizon1", "action_swap_gap_h"), 0.010)),
    ("h1_gap_floor_0_015",
     lambda r: _set_arms(r, "models", (
         "horizons", "horizon1", "action_swap_gap_h"),
         {"no_action_bias": 0.010, "action_bias": 0.015})),
    ("h4_gap_strict_2of3",
     lambda r: _set(r, "action_bias", 124, (
         "horizons", "horizon4", "action_swap_gap_h"), 0.004)),
    ("h1_vroll_strict_2of3",
     lambda r: _set(r, "action_bias", 124, (
         "horizons", "horizon1", "value_rollout_corr"), 0.42)),
    ("h1_vroll_floor_0_44",
     lambda r: _set_arms(r, "models", (
         "horizons", "horizon1", "value_rollout_corr"),
         {"no_action_bias": 0.40, "action_bias": 0.44})),
    ("h4_vroll_strict_2of3",
     lambda r: _set(r, "action_bias", 125, (
         "horizons", "horizon4", "value_rollout_corr"), 0.15)),
    ("h4_vroll_floor_0_19",
     lambda r: _set_arms(r, "models", (
         "horizons", "horizon4", "value_rollout_corr"),
         {"no_action_bias": 0.10, "action_bias": 0.19})),
    ("online_z_erank_floor",
     lambda r: _set(r, "action_bias", 124, (
         "geometry", "online_z_effective_rank"), 0.5)),
    ("online_h_erank_floor",
     lambda r: _set(r, "no_action_bias", 125, (
         "geometry", "online_h_effective_rank"), 0.5)),
    ("ema_z_erank_floor",
     lambda r: _set(r, "no_action_bias", 126, (
         "geometry", "ema_z_effective_rank"), 0.5)),
    ("online_ce_floor",
     lambda r: _set(r, "action_bias", 125, (
         "geometry", "online_z_centered_energy_fraction"), 0.20)),
    ("ema_ce_floor",
     lambda r: _set(r, "action_bias", 126, (
         "geometry", "ema_z_centered_energy_fraction"), 0.20)),
    ("online_z_erank_retention",
     lambda r: _set(r, "action_bias", 124, (
         "geometry", "online_z_effective_rank"), 5.0)),
    ("online_ce_retention",
     lambda r: _set(r, "action_bias", 125, (
         "geometry", "online_z_centered_energy_fraction"), 0.60)),
    ("online_rms_retention",
     lambda r: _set(r, "action_bias", 126, (
         "geometry", "online_z_rms"), 0.70)),
    ("missing_metric_none",
     lambda r: _set(r, "action_bias", 124, (
         "horizons", "horizon1", "pred_norm_mse"), None)),
    ("nonfinite_metric_nan",
     lambda r: _set(r, "no_action_bias", 124, (
         "horizons", "horizon4", "value_rollout_corr"), float("nan"))),
    ("missing_geometry_field",
     lambda r: _set(r, "no_action_bias", 125, (
         "geometry", "online_z_effective_rank"), None)),
]


@pytest.mark.parametrize(
    "name,mutate", PREDICTOR_FAILURE_CASES,
    ids=[c[0] for c in PREDICTOR_FAILURE_CASES])
def test_predictor_gate_failure_is_no_go_and_skips_planning(name, mutate):
    result = _synthetic_go_result()
    mutate(result)
    gate = abias._predictor_gate(result, abias.SEEDS)
    assert gate["passed"] is False, name
    dec = abias._decide(result, abias.SEEDS)
    assert dec["verdict"] == "NO_GO", name
    assert dec["status"] == "predictor_gate_failed", name
    assert dec["status_basis_kind"] == "predictor_gate_failed"
    assert dec["G0_completion_and_integrity"] is True
    assert dec["G_pred_predictor_and_geometry"] is False
    assert dec["G_plan_evaluated"] is False
    assert dec["G_plan_planning_improvement"] is False
    assert dec["paired_3_seed"]["evaluated"] is False
    assert "G_pred" in dec["failed_gates"]
    assert "G_plan" not in dec["failed_gates"]
    assert dec["formal_seeds_0_9_run"] is False
    assert "planning controls were NOT run" in dec["basis"]
    assert "do not expand to formal seeds" in dec["basis"]
    # Even if stale planning runs were present, G_plan must not be computed.
    assert "pellets_A_no_action_bias" in dec["paired_3_seed"]
    assert dec["paired_3_seed"]["pellets_A_no_action_bias"] == []


def test_predictor_gate_strict_count_and_retention_boundaries():
    # Exactly at the strict epsilon is NOT strictly better.
    result = _synthetic_go_result()
    _set(result, "action_bias", 124, (
        "horizons", "horizon1", "pred_norm_mse"), 1.00)
    assert abias._predictor_gate(result, abias.SEEDS)["parts"][
        "pred_h1_norm_mse_strictly_down_3of3"] is False
    # Retention exactly at 0.75 passes (within tolerance); just below fails.
    result = _synthetic_go_result()
    _set(result, "action_bias", 124, (
        "geometry", "online_z_effective_rank"), 6.0)  # 6/8 = 0.75
    gate = abias._predictor_gate(result, abias.SEEDS)
    assert gate["parts"][
        "online_z_erank_retention_vs_baseline_ge_0_75_3of3"] is True
    _set(result, "action_bias", 124, (
        "geometry", "online_z_effective_rank"), 5.999)
    gate = abias._predictor_gate(result, abias.SEEDS)
    assert gate["parts"][
        "online_z_erank_retention_vs_baseline_ge_0_75_3of3"] is False
    # Geometry floor exactly at the boundary passes; below fails.
    result = _synthetic_go_result()
    _set_all(result, "action_bias", (
        "geometry", "online_z_effective_rank"), 1.0)
    assert abias._predictor_gate(result, abias.SEEDS)["parts"][
        "online_z_erank_floor_ge_1_0_both_arms_3of3"] is True
    _set(result, "action_bias", 124, (
        "geometry", "online_z_effective_rank"), 0.999)
    assert abias._predictor_gate(result, abias.SEEDS)["parts"][
        "online_z_erank_floor_ge_1_0_both_arms_3of3"] is False


# ---------------------------------------------------------------------------
# Planning gate and G0 branches
# ---------------------------------------------------------------------------

def test_planning_gate_failure_reports_bottleneck_shift():
    result = _synthetic_go_result()
    # Predictor gate still passes; planning improves strictly 3/3 but the
    # mean diff (0.10) and candidate mean (0.50) miss the frozen floors.
    for arm, pellets in (("no_action_bias", 0.40), ("action_bias", 0.50)):
        for seed in abias.SEEDS:
            _set(result, arm, seed, "metrics", {
                "pellets_per_episode": pellets,
                "mean_distance_px": 4.0,
            })
    dec = abias._decide(result, abias.SEEDS)
    assert dec["verdict"] == "NO_GO"
    assert dec["status"] == "planning_gate_failed"
    assert dec["status_basis_kind"] == "bottleneck_shifted_to_planning"
    assert dec["G0_completion_and_integrity"] is True
    assert dec["G_pred_predictor_and_geometry"] is True
    assert all(dec["G_pred_parts"].values())
    assert dec["G_plan_evaluated"] is True
    assert dec["G_plan_planning_improvement"] is False
    assert dec["failed_gates"] == ["G_plan"]
    assert dec["G_plan_parts"] == {
        "planning_completed_6of6": True,
        "candidate_strictly_gt_baseline_3of3": True,
        "mean_paired_diff_ge_0_25": False,
        "candidate_mean_ge_0_75": False,
    }
    assert "bottleneck has shifted" in dec["basis"]
    assert "planning" in dec["basis"]
    assert dec["paired_3_seed"]["evaluated"] is True
    assert dec["paired_3_seed"]["n_seeds_B_strictly_gt_A"] == 3
    assert dec["paired_3_seed"]["mean_paired_diff_B_minus_A"] == pytest.approx(
        0.10)


def test_planning_gate_strict_seed_criterion_can_fail_alone():
    result = _synthetic_go_result()
    # A mean=0.40, B mean=0.7667 (mean diff 0.3667, floor passed) but one
    # seed B equals A => only 2/3 strict.
    for seed, pellets in ((124, 0.95), (125, 0.40), (126, 0.95)):
        _set(result, "action_bias", seed, "metrics", {
            "pellets_per_episode": pellets, "mean_distance_px": 4.0})
    dec = abias._decide(result, abias.SEEDS)
    assert dec["status"] == "planning_gate_failed"
    assert dec["G_plan_parts"]["candidate_strictly_gt_baseline_3of3"] is False
    assert dec["G_plan_parts"]["mean_paired_diff_ge_0_25"] is True
    assert dec["G_plan_parts"]["candidate_mean_ge_0_75"] is True


def test_g0_failure_branches_are_no_go():
    base = _synthetic_go_result()

    # Incomplete models (one record missing).
    r = copy.deepcopy(base)
    r["arms"]["action_bias"]["models"].pop()
    dec = abias._decide(r, abias.SEEDS)
    assert dec["verdict"] == "NO_GO"
    assert dec["status"] == "incomplete_models"
    assert dec["G0_completion_and_integrity"] is False
    assert dec["G_pred_predictor_and_geometry"] is False

    # Incomplete value head.
    r = copy.deepcopy(base)
    _set(r, "no_action_bias", 124, "value_head_status", "error")
    dec = abias._decide(r, abias.SEEDS)
    assert dec["status"] == "incomplete_value_heads"
    assert dec["G0_parts"]["value_heads_completed_6of6"] is False
    assert dec["verdict"] == "NO_GO"

    # Budget exceeded.
    r = copy.deepcopy(base)
    r["budget"]["exceeded"] = True
    dec = abias._decide(r, abias.SEEDS)
    assert dec["status"] == "budget_exceeded"
    assert dec["G0_parts"]["budget_not_exceeded"] is False
    assert dec["verdict"] == "NO_GO"

    # Permission self-check failure.
    r = copy.deepcopy(base)
    _set(r, "action_bias", 125, "strict_view_permission_check",
         {"passed": False, "checks": {}, "errors": []})
    dec = abias._decide(r, abias.SEEDS)
    assert dec["status"] == "permission_failed"
    assert dec["G0_parts"]["strict_view_permission_check_passed"] is False
    assert dec["verdict"] == "NO_GO"

    # Historical sha changed after run.
    r = copy.deepcopy(base)
    first = next(iter(r["integrity"]["historical_hashes_after"]))
    r["integrity"]["historical_hashes_after"][first]["actual"] = "f" * 64
    r["integrity"]["historical_hashes_after"][first]["unchanged"] = False
    dec = abias._decide(r, abias.SEEDS)
    assert dec["status"] == "integrity_failed"
    assert dec["G0_parts"]["historical_hashes_unchanged_after"] is False
    assert dec["verdict"] == "NO_GO"

    # Missing protocol/script hash.
    r = copy.deepcopy(base)
    r["protocol_sha256"] = ""
    dec = abias._decide(r, abias.SEEDS)
    assert dec["status"] == "missing_protocol_script_hash"
    assert dec["verdict"] == "NO_GO"

    # Explicit nonfinite flag on a model.
    r = copy.deepcopy(base)
    _set(r, "no_action_bias", 126, "nonfinite", True)
    dec = abias._decide(r, abias.SEEDS)
    assert dec["status"] == "nonfinite"
    assert dec["G0_parts"]["no_nonfinite_values"] is False
    assert dec["verdict"] == "NO_GO"

    # G_pred passes but one planning run is missing.
    r = copy.deepcopy(base)
    r["arms"]["no_action_bias"]["runs"].pop()
    r["budget"]["completed_runs"] = 5
    dec = abias._decide(r, abias.SEEDS)
    assert dec["status"] == "incomplete_planning"
    assert dec["G_pred_predictor_and_geometry"] is True
    assert dec["G0_parts"][
        "planning_completed_6of6_when_triggered"] is False
    assert dec["G_plan_evaluated"] is False
    assert "G0" in dec["failed_gates"]
    assert "G_plan" in dec["failed_gates"]
    assert dec["verdict"] == "NO_GO"

    # G_pred passes but planning was skipped unexpectedly.
    r = copy.deepcopy(base)
    r["integrity"]["planning_skipped_reason"] = "predictor_gate_failed"
    dec = abias._decide(r, abias.SEEDS)
    assert dec["status"] == "planning_skipped_predictor_gate_failed"
    assert dec["G_pred_predictor_and_geometry"] is True
    assert dec["G_plan_evaluated"] is False
    assert dec["verdict"] == "NO_GO"

    # G_pred passes but a planning run errored.
    r = copy.deepcopy(base)
    _set(r, "action_bias", 126, "status", "error", kind="runs")
    r["budget"]["completed_runs"] = 5
    dec = abias._decide(r, abias.SEEDS)
    assert dec["status"] in ("incomplete_planning", "planning_error")
    assert dec["G0_completion_and_integrity"] is False
    assert dec["G_plan_evaluated"] is False
    assert dec["verdict"] == "NO_GO"


def test_decide_ignores_stale_planning_when_predictor_gate_fails():
    result = _synthetic_go_result()
    _set(result, "action_bias", 124, (
        "horizons", "horizon1", "pred_norm_mse"), 1.5)
    dec = abias._decide(result, abias.SEEDS)
    assert dec["status"] == "predictor_gate_failed"
    assert dec["G_plan_evaluated"] is False
    assert dec["G_plan_planning_improvement"] is False
    assert dec["paired_3_seed"]["evaluated"] is False
    assert dec["paired_3_seed"]["pellets_A_no_action_bias"] == []


# ---------------------------------------------------------------------------
# Main guards
# ---------------------------------------------------------------------------

def test_main_refuses_wrong_seeds_existing_output_and_protected_file(
        tmp_path):
    out = os.path.join(str(tmp_path), "screening.json")
    with pytest.raises(ValueError, match="124,125,126"):
        abias.main(["--out", out, "--seeds", "118,119,120"])
    with pytest.raises(ValueError, match="124,125,126"):
        abias.main(["--out", out, "--seeds", "124,125"])
    with pytest.raises(ValueError, match="max-seconds"):
        abias.main(["--out", out, "--max-seconds", "0"])
    with open(out, "w", encoding="utf-8") as f:
        f.write("{}")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        abias.main(["--out", out])
    # Protected historical file must be refused even with --overwrite.
    protected = os.path.join(
        ROOT, "experiments", "planner_scoring_screen", "screening.json")
    with pytest.raises(SystemExit, match="protected historical file"):
        abias.main(["--out", protected, "--overwrite"])
