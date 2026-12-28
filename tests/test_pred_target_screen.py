"""Tests for the pre-registered seeds 121-123 predictor-target screening.

These tests exercise the screening script's constants/hashes, strict
value-only permission self-check, geometry record helper, and every
pre-declared G0 / G_pred / G_plan decision branch on synthetic results.
They never run seeds 121-123 models or formal seeds 0-9.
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
    hashes = pts._hash_historical_local()
    assert pts._hashes_all_unchanged(hashes)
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
    for arm in pts.ARMS:
        models = []
        runs = []
        for seed in pts.SEEDS:
            if arm == "ema":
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
    for seed in pts.SEEDS:
        _set(result, arm, seed, path, value)


def _set_arms(result, kind, path, values):
    """values: {arm: value} applied to all seeds."""
    for arm, value in values.items():
        _set_all(result, arm, path, value)


# ---------------------------------------------------------------------------
# Constants / protocol / hashes
# ---------------------------------------------------------------------------

def test_protocol_constants_config_and_arm_identity():
    assert pts.SEEDS == [121, 122, 123]
    assert pts.ARMS == ("ema", "online_stop_grad")
    assert pts.BASE_TRAIN_KWARGS == {
        "pred_residual": True, "rollout_steps": 4}
    assert pts.ARM_TRAIN_KWARGS == {
        "ema": {"pred_residual": True, "rollout_steps": 4,
                "pred_target": "ema"},
        "online_stop_grad": {"pred_residual": True, "rollout_steps": 4,
                             "pred_target": "online_stop_grad"},
    }
    # Exactly the same architecture and training/eval budget; only
    # pred_target differs; no SADL/action_swap/action_aux/reward scoring.
    a = dict(pts.ARM_TRAIN_KWARGS["ema"])
    b = dict(pts.ARM_TRAIN_KWARGS["online_stop_grad"])
    assert a.pop("pred_target") == "ema"
    assert b.pop("pred_target") == "online_stop_grad"
    assert a == b == pts.BASE_TRAIN_KWARGS
    assert (pts.STEPS, pts.BATCH, pts.LR, pts.SIGREG_M) == (
        600, 128, 3e-4, 128)
    assert (pts.TRAIN_EPISODES, pts.TRAIN_EP_LEN, pts.TRAIN_SEED) == (
        64, 32, 12345)
    assert (pts.EVAL_EPISODES, pts.EVAL_EP_LEN, pts.EVAL_SEED) == (
        16, 32, 54321)
    assert (pts.PRED_SAMPLES, pts.PRED_SEED) == (1024, 777)
    assert (pts.VALUE_SIGMA, pts.VALUE_IMAGINED,
            pts.VALUE_MAX_ROLLOUT) == (8.0, 4000, 5)
    assert (pts.VALUE_STEPS, pts.VALUE_BATCH, pts.VALUE_LR,
            pts.VALUE_HIDDEN, pts.VALUE_SEED) == (1500, 128, 1e-3, 64, 0)
    assert (pts.PLAN_EPISODES, pts.PLAN_EP_LEN, pts.PLAN_SEED) == (
        24, 64, 9000)
    assert (pts.PLAN_HORIZON, pts.PLAN_SAMPLES, pts.PLAN_ELITE,
            pts.PLAN_ITERS, pts.PLAN_GAMMA) == (4, 64, 16, 3, 1.0)
    assert pts.MAX_SECONDS_DEFAULT == 900.0
    # Frozen pre-declared thresholds.
    assert pts.PRED_MEAN_IMPROVEMENT_MIN == 0.05
    assert pts.ACTION_GAP_H1_FLOOR == 0.02
    assert pts.VALUE_ROLLOUT_H1_FLOOR == 0.45
    assert pts.VALUE_ROLLOUT_H4_FLOOR == 0.20
    assert pts.ONLINE_Z_ERANK_FLOOR == 1.0
    assert pts.ONLINE_H_ERANK_FLOOR == 1.0
    assert pts.EMA_Z_ERANK_FLOOR == 1.0
    assert pts.CENTERED_ENERGY_FLOOR == 0.25
    assert pts.RETENTION_VS_EMA_MIN == 0.75
    assert (pts.PLAN_STRICT_SEEDS_MIN, pts.PLAN_MEAN_DIFF_MIN,
            pts.PLAN_FLOOR, pts.STRICT_EPS) == (3, 0.25, 0.75, 1e-12)
    # Formal 10-seed proposal is conditional and never run here.
    plan = pts.FORMAL_FOLLOW_UP_PLAN
    assert plan["seeds"] == list(range(10))
    assert plan["planned_models"] == 20
    assert plan["planned_planning_runs"] == 20
    assert "NOT run" in plan["status"]
    assert "10/3" in plan["budget_estimate_rule"]


def test_protocol_file_exists_and_documents_frozen_gates():
    path = os.path.join(ROOT, pts.PROTOCOL_REL)
    assert os.path.exists(path)
    text = open(path, encoding="utf-8").read()
    for token in (
            "seeds 121–123", "online_stop_grad", "pred_target=\"ema\"",
            "不运行正式 seeds 0–9", "G_pred", "G_plan", "G0",
            "pred_norm_mse_h1", "pred_norm_mse_h4",
            "action_swap_gap_h1", "action_swap_gap_h4",
            "value_rollout_corr_h1", "value_rollout_corr_h4",
            "≥ 0.05", "≥ 0.02", "≥ 0.45", "≥ 0.20",
            "effective_rank ≥ 1.0", "centered_energy_fraction ≥ 0.25",
            "0.75", "bottleneck", "瓶颈", "p < 0.05", "8/10"):
        assert token in text, token
    assert "唯一" in text or "只做预测器目标对齐" in text


def test_historical_hashes_42_and_all_unchanged():
    assert len(pts.HISTORICAL_HASHES) == 42
    assert len(pss.HISTORICAL_HASHES) == 36
    for rel, expected in pss.HISTORICAL_HASHES.items():
        assert pts.HISTORICAL_HASHES[rel] == expected
    added = set(pts.HISTORICAL_HASHES) - set(pss.HISTORICAL_HASHES)
    assert added == {
        "experiments/planner_scoring_screen/protocol.md",
        "examples/planner_scoring_screen.py",
        "experiments/planner_scoring_screen/screening.json",
        "experiments/planner_scoring_screen/screening.log",
        "experiments/planner_scoring_screen/report.md",
        "tests/test_planner_scoring_screen.py",
    }
    hashes = pts._hash_historical_local()
    assert set(hashes) == set(pts.HISTORICAL_HASHES)
    assert pts._hashes_all_unchanged(hashes)
    assert all(h["unchanged"] is True for h in hashes.values())
    # A changed hash must fail the integrity helper.
    bad = copy.deepcopy(hashes)
    first = next(iter(bad))
    bad[first]["actual"] = "0" * 64
    bad[first]["unchanged"] = False
    assert not pts._hashes_all_unchanged(bad)


# ---------------------------------------------------------------------------
# Strict view / geometry helper
# ---------------------------------------------------------------------------

def test_strict_view_permission_check_passes_on_real_model():
    model = TinyJEPA(latent_dim=32, n_actions=5, seed=0,
                     pred_residual=True)
    chk = pts._strict_view_permission_check(model)
    assert chk["passed"] is True, chk
    assert chk["errors"] == []
    for key in ("allows_encode", "allows_pred",
                "forbids_head_reward", "forbids_head_pellet",
                "forbids_head_agenth", "forbids_attr_plan",
                "forbids_attr_encode_batch"):
        assert chk["checks"][key] is True, key


def test_geometry_record_reports_online_ema_and_predictor_rank():
    model = TinyJEPA(latent_dim=32, n_actions=5, seed=1,
                     pred_residual=True)
    rng = np.random.default_rng(0)
    heldout = {
        "frames": rng.random((2, 4, 32, 32), dtype=np.float32),
        "actions": rng.integers(0, 5, size=(2, 3)),
    }
    geom = pts._geometry_record(
        model, model.nets["enc"], heldout, pred_samples=8, pred_seed=777)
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
        "true_next_z_effective_rank", "true_next_z_top_eigen_share",
        "true_next_z_centered_energy_fraction", "true_next_z_rms",
    )
    for key in required:
        assert key in geom, key
        assert np.isfinite(geom[key]), key
    # Same encoder as target => online-EMA mismatch is zero.
    assert geom["online_ema_z_mse"] == pytest.approx(0.0, abs=1e-12)
    assert geom["online_ema_z_cosine"] == pytest.approx(1.0, abs=1e-6)


def test_plan_metrics_finite_and_json_clean():
    good = {
        "pellets_per_episode": 0.5, "mean_distance_px": 4.0,
        "per_episode_pellets": [0, 1, 0], "mean_distance_per_episode":
            [4.0, 3.0, 5.0], "action_histogram": [0.2] * 5,
    }
    assert pts._plan_metrics_finite(good)
    for k, bad_v in (("pellets_per_episode", float("nan")),
                     ("mean_distance_px", None),
                     ("per_episode_pellets", []),
                     ("action_histogram", [0.2, float("inf")])):
        bad = copy.deepcopy(good)
        bad[k] = bad_v
        assert not pts._plan_metrics_finite(bad), k
    cleaned = pts._json_clean({
        "a": np.float32(1.5), "b": float("nan"),
        "c": np.array([1.0, np.inf]), "d": np.bool_(True)})
    assert cleaned == {"a": 1.5, "b": None, "c": [1.0, None], "d": True}
    json.dumps(cleaned, allow_nan=False)


# ---------------------------------------------------------------------------
# Predictor gate
# ---------------------------------------------------------------------------

def test_predictor_gate_and_decide_go_on_synthetic_baseline():
    result = _synthetic_go_result()
    gate = pts._predictor_gate(result, pts.SEEDS)
    assert gate["passed"] is True
    assert len(gate["parts"]) == 20
    assert all(gate["parts"].values()), gate["parts"]
    dec = pts._decide(result, pts.SEEDS)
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
    assert paired["pellets_A_ema"] == [0.4, 0.4, 0.4]
    assert paired["pellets_B_online_stop_grad"] == [0.8, 0.8, 0.8]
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
     lambda r: _set(r, "online_stop_grad", 121, (
         "horizons", "horizon1", "pred_norm_mse"), 1.00)),
    ("h1_pred_mean_improvement_0_03",
     lambda r: _set_arms(r, "models", (
         "horizons", "horizon1", "pred_norm_mse"),
         {"ema": 1.00, "online_stop_grad": 0.97})),
    ("h4_pred_strict_2of3",
     lambda r: _set(r, "online_stop_grad", 122, (
         "horizons", "horizon4", "pred_norm_mse"), 0.90)),
    ("h4_pred_mean_improvement_0_03",
     lambda r: _set_arms(r, "models", (
         "horizons", "horizon4", "pred_norm_mse"),
         {"ema": 0.90, "online_stop_grad": 0.87})),
    ("h1_gap_strict_2of3",
     lambda r: _set(r, "online_stop_grad", 123, (
         "horizons", "horizon1", "action_swap_gap_h"), 0.010)),
    ("h1_gap_floor_0_015",
     lambda r: _set_arms(r, "models", (
         "horizons", "horizon1", "action_swap_gap_h"),
         {"ema": 0.010, "online_stop_grad": 0.015})),
    ("h4_gap_strict_2of3",
     lambda r: _set(r, "online_stop_grad", 121, (
         "horizons", "horizon4", "action_swap_gap_h"), 0.004)),
    ("h1_vroll_strict_2of3",
     lambda r: _set(r, "online_stop_grad", 121, (
         "horizons", "horizon1", "value_rollout_corr"), 0.42)),
    ("h1_vroll_floor_0_44",
     lambda r: _set_arms(r, "models", (
         "horizons", "horizon1", "value_rollout_corr"),
         {"ema": 0.40, "online_stop_grad": 0.44})),
    ("h4_vroll_strict_2of3",
     lambda r: _set(r, "online_stop_grad", 122, (
         "horizons", "horizon4", "value_rollout_corr"), 0.15)),
    ("h4_vroll_floor_0_19",
     lambda r: _set_arms(r, "models", (
         "horizons", "horizon4", "value_rollout_corr"),
         {"ema": 0.10, "online_stop_grad": 0.19})),
    ("online_z_erank_floor",
     lambda r: _set(r, "online_stop_grad", 121, (
         "geometry", "online_z_effective_rank"), 0.5)),
    ("online_h_erank_floor",
     lambda r: _set(r, "ema", 122, (
         "geometry", "online_h_effective_rank"), 0.5)),
    ("ema_z_erank_floor",
     lambda r: _set(r, "ema", 123, (
         "geometry", "ema_z_effective_rank"), 0.5)),
    ("online_ce_floor",
     lambda r: _set(r, "online_stop_grad", 122, (
         "geometry", "online_z_centered_energy_fraction"), 0.20)),
    ("ema_ce_floor",
     lambda r: _set(r, "online_stop_grad", 123, (
         "geometry", "ema_z_centered_energy_fraction"), 0.20)),
    ("online_z_erank_retention",
     lambda r: _set(r, "online_stop_grad", 121, (
         "geometry", "online_z_effective_rank"), 5.0)),
    ("online_ce_retention",
     lambda r: _set(r, "online_stop_grad", 122, (
         "geometry", "online_z_centered_energy_fraction"), 0.60)),
    ("online_rms_retention",
     lambda r: _set(r, "online_stop_grad", 123, (
         "geometry", "online_z_rms"), 0.70)),
    ("missing_metric_none",
     lambda r: _set(r, "online_stop_grad", 121, (
         "horizons", "horizon1", "pred_norm_mse"), None)),
    ("nonfinite_metric_nan",
     lambda r: _set(r, "ema", 121, (
         "horizons", "horizon4", "value_rollout_corr"), float("nan"))),
    ("missing_geometry_field",
     lambda r: _set(r, "ema", 122, (
         "geometry", "online_z_effective_rank"), None)),
]


@pytest.mark.parametrize(
    "name,mutate", PREDICTOR_FAILURE_CASES,
    ids=[c[0] for c in PREDICTOR_FAILURE_CASES])
def test_predictor_gate_failure_is_no_go_and_skips_planning(name, mutate):
    result = _synthetic_go_result()
    mutate(result)
    gate = pts._predictor_gate(result, pts.SEEDS)
    assert gate["passed"] is False, name
    dec = pts._decide(result, pts.SEEDS)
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
    assert "pellets_A_ema" in dec["paired_3_seed"]
    assert dec["paired_3_seed"]["pellets_A_ema"] == []


def test_predictor_gate_strict_count_and_retention_boundaries():
    # Exactly at the strict epsilon is NOT strictly better.
    result = _synthetic_go_result()
    _set(result, "online_stop_grad", 121, (
        "horizons", "horizon1", "pred_norm_mse"), 1.00)
    assert pts._predictor_gate(result, pts.SEEDS)["parts"][
        "pred_h1_norm_mse_strictly_down_3of3"] is False
    # Retention exactly at 0.75 passes (within tolerance); just below fails.
    result = _synthetic_go_result()
    _set(result, "online_stop_grad", 121, (
        "geometry", "online_z_effective_rank"), 6.0)  # 6/8 = 0.75
    gate = pts._predictor_gate(result, pts.SEEDS)
    assert gate["parts"][
        "online_z_erank_retention_vs_ema_ge_0_75_3of3"] is True
    _set(result, "online_stop_grad", 121, (
        "geometry", "online_z_effective_rank"), 5.999)
    gate = pts._predictor_gate(result, pts.SEEDS)
    assert gate["parts"][
        "online_z_erank_retention_vs_ema_ge_0_75_3of3"] is False
    # Geometry floor exactly at the boundary passes; below fails.
    result = _synthetic_go_result()
    _set_all(result, "online_stop_grad", (
        "geometry", "online_z_effective_rank"), 1.0)
    assert pts._predictor_gate(result, pts.SEEDS)["parts"][
        "online_z_erank_floor_ge_1_0_both_arms_3of3"] is True
    _set(result, "online_stop_grad", 121, (
        "geometry", "online_z_effective_rank"), 0.999)
    assert pts._predictor_gate(result, pts.SEEDS)["parts"][
        "online_z_erank_floor_ge_1_0_both_arms_3of3"] is False


# ---------------------------------------------------------------------------
# Planning gate and G0 branches
# ---------------------------------------------------------------------------

def test_planning_gate_failure_reports_bottleneck_shift():
    result = _synthetic_go_result()
    # Predictor gate still passes; planning improves strictly 3/3 but the
    # mean diff (0.10) and candidate mean (0.50) miss the frozen floors.
    for arm, pellets in (("ema", 0.40), ("online_stop_grad", 0.50)):
        for seed in pts.SEEDS:
            _set(result, arm, seed, "metrics", {
                "pellets_per_episode": pellets,
                "mean_distance_px": 4.0,
            })
    dec = pts._decide(result, pts.SEEDS)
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
    for seed, pellets in ((121, 0.95), (122, 0.40), (123, 0.95)):
        _set(result, "online_stop_grad", seed, "metrics", {
            "pellets_per_episode": pellets, "mean_distance_px": 4.0})
    dec = pts._decide(result, pts.SEEDS)
    assert dec["status"] == "planning_gate_failed"
    assert dec["G_plan_parts"]["candidate_strictly_gt_baseline_3of3"] is False
    assert dec["G_plan_parts"]["mean_paired_diff_ge_0_25"] is True
    assert dec["G_plan_parts"]["candidate_mean_ge_0_75"] is True


def test_g0_failure_branches_are_no_go():
    base = _synthetic_go_result()

    # Incomplete models (one record missing).
    r = copy.deepcopy(base)
    r["arms"]["online_stop_grad"]["models"].pop()
    dec = pts._decide(r, pts.SEEDS)
    assert dec["verdict"] == "NO_GO"
    assert dec["status"] == "incomplete_models"
    assert dec["G0_completion_and_integrity"] is False
    assert dec["G_pred_predictor_and_geometry"] is False

    # Incomplete value head.
    r = copy.deepcopy(base)
    _set(r, "ema", 121, "value_head_status", "error")
    dec = pts._decide(r, pts.SEEDS)
    assert dec["status"] == "incomplete_value_heads"
    assert dec["G0_parts"]["value_heads_completed_6of6"] is False
    assert dec["verdict"] == "NO_GO"

    # Budget exceeded.
    r = copy.deepcopy(base)
    r["budget"]["exceeded"] = True
    dec = pts._decide(r, pts.SEEDS)
    assert dec["status"] == "budget_exceeded"
    assert dec["G0_parts"]["budget_not_exceeded"] is False
    assert dec["verdict"] == "NO_GO"

    # Permission self-check failure.
    r = copy.deepcopy(base)
    _set(r, "online_stop_grad", 122, "strict_view_permission_check",
         {"passed": False, "checks": {}, "errors": []})
    dec = pts._decide(r, pts.SEEDS)
    assert dec["status"] == "permission_failed"
    assert dec["G0_parts"]["strict_view_permission_check_passed"] is False
    assert dec["verdict"] == "NO_GO"

    # Historical sha changed after run.
    r = copy.deepcopy(base)
    first = next(iter(r["integrity"]["historical_hashes_after"]))
    r["integrity"]["historical_hashes_after"][first]["actual"] = "f" * 64
    r["integrity"]["historical_hashes_after"][first]["unchanged"] = False
    dec = pts._decide(r, pts.SEEDS)
    assert dec["status"] == "integrity_failed"
    assert dec["G0_parts"]["historical_hashes_unchanged_after"] is False
    assert dec["verdict"] == "NO_GO"

    # Missing protocol/script hash.
    r = copy.deepcopy(base)
    r["protocol_sha256"] = ""
    dec = pts._decide(r, pts.SEEDS)
    assert dec["status"] == "missing_protocol_script_hash"
    assert dec["verdict"] == "NO_GO"

    # Explicit nonfinite flag on a model.
    r = copy.deepcopy(base)
    _set(r, "ema", 123, "nonfinite", True)
    dec = pts._decide(r, pts.SEEDS)
    assert dec["status"] == "nonfinite"
    assert dec["G0_parts"]["no_nonfinite_values"] is False
    assert dec["verdict"] == "NO_GO"

    # G_pred passes but one planning run is missing.
    r = copy.deepcopy(base)
    r["arms"]["ema"]["runs"].pop()
    r["budget"]["completed_runs"] = 5
    dec = pts._decide(r, pts.SEEDS)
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
    dec = pts._decide(r, pts.SEEDS)
    assert dec["status"] == "planning_skipped_predictor_gate_failed"
    assert dec["G_pred_predictor_and_geometry"] is True
    assert dec["G_plan_evaluated"] is False
    assert dec["verdict"] == "NO_GO"

    # G_pred passes but a planning run errored.
    r = copy.deepcopy(base)
    _set(r, "online_stop_grad", 123, "status", "error", kind="runs")
    r["budget"]["completed_runs"] = 5
    dec = pts._decide(r, pts.SEEDS)
    assert dec["status"] in ("incomplete_planning", "planning_error")
    assert dec["G0_completion_and_integrity"] is False
    assert dec["G_plan_evaluated"] is False
    assert dec["verdict"] == "NO_GO"


def test_decide_ignores_stale_planning_when_predictor_gate_fails():
    result = _synthetic_go_result()
    _set(result, "online_stop_grad", 121, (
        "horizons", "horizon1", "pred_norm_mse"), 1.5)
    dec = pts._decide(result, pts.SEEDS)
    assert dec["status"] == "predictor_gate_failed"
    assert dec["G_plan_evaluated"] is False
    assert dec["G_plan_planning_improvement"] is False
    assert dec["paired_3_seed"]["evaluated"] is False
    assert dec["paired_3_seed"]["pellets_A_ema"] == []


# ---------------------------------------------------------------------------
# Main guards
# ---------------------------------------------------------------------------

def test_main_refuses_wrong_seeds_existing_output_and_protected_file(
        tmp_path):
    out = os.path.join(str(tmp_path), "screening.json")
    with pytest.raises(ValueError, match="121,122,123"):
        pts.main(["--out", out, "--seeds", "118,119,120"])
    with pytest.raises(ValueError, match="121,122,123"):
        pts.main(["--out", out, "--seeds", "121,122"])
    with pytest.raises(ValueError, match="max-seconds"):
        pts.main(["--out", out, "--max-seconds", "0"])
    with open(out, "w", encoding="utf-8") as f:
        f.write("{}")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        pts.main(["--out", out])
    # Protected historical file must be refused even with --overwrite.
    protected = os.path.join(
        ROOT, "experiments", "planner_scoring_screen", "screening.json")
    with pytest.raises(SystemExit, match="protected historical file"):
        pts.main(["--out", protected, "--overwrite"])
