"""Pre-declared seeds 124-126 action-bias residual screening (False vs True).

Screening only (NOT the formal pre-registered test).  The protocol
(experiments/action_bias_screen/protocol.md) and all go/no-go criteria were
written and committed before this script was run.  This script implements
them verbatim and records the protocol/script sha256.

Two separately trained arms with the same architecture and training budget,
paired by fresh seed 124, 125, 126:

  * A ``no_action_bias`` (baseline): ``pred_residual=True, rollout_steps=4,
    pred_target="ema"`` and ``action_bias=False`` (existing residual
    predictor, bitwise unchanged).
  * B ``action_bias`` (candidate): the same configuration plus
    ``action_bias=True``: an explicit zero-initialized additive action-bias
    table E (shape 5 x latent_dim) gives
    ``delta(z, a) = MLP(z, a) + E[a]`` and ``z_next = z + delta``.

Everything else is frozen: 600 steps, batch 128, lr 3e-4, sigreg_m=128,
strict ``value_only`` planning, the same value head and 24-episode x
64-step planning protocol/budget.  No SADL, action_swap, action_aux, reward
scoring or other variant is introduced.

Gates (verbatim from the protocol):

  G0: 6/6 models and 6/6 value heads complete, no error/NaN/timeout;
      historical sha256 unchanged before/after (48 frozen files); strict
      value-only view permission check passes; protocol/script sha256
      recorded; budget ok.
  G_pred: on held-out data (1024-transition draw pred_seed=777 and all
      valid transitions for horizons), B vs A paired by seed must satisfy:
      h1 and h4 ``pred_norm_mse`` strictly lower on 3/3 seeds with mean
      reduction >= 0.05 each; h1 ``action_swap_gap_h`` strictly higher on
      3/3 seeds and B mean >= 0.02; h4 ``action_swap_gap_h`` strictly
      higher on 3/3 seeds; h1/h4 ``value_rollout_corr`` strictly higher on
      3/3 seeds with B means >= 0.45 / 0.20; non-collapse geometry floors
      (online/EMA Z/H effective rank >= 1.0, centered energy >= 0.25) and
      B-vs-A online Z effective-rank/centered-energy/RMS retention >= 0.75
      on 3/3 seeds.  If G_pred fails, planning is NOT run.
  G_plan: 6/6 planning runs complete; paired ``pellets_per_episode`` B > A
      on 3/3 seeds; mean paired diff ``mean(B - A) >= 0.25``; B mean
      ``>= 0.75``.

GO iff G0 and G_pred and G_plan all pass; otherwise NO_GO.  No formal seeds
0-9 are ever run by this script, and no threshold/hyper-parameter tuning is
done after results.

Run (pure numpy)::

    /c/ProgramData/miniforge3/python examples/action_bias_screen.py \
        --out experiments/action_bias_screen/screening.json \
        2>&1 | tee experiments/action_bias_screen/screening.log
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import latent_planning_eval as lpe  # noqa: E402
import planner_scoring_screen as pss  # noqa: E402
import pred_target_screen as pts  # noqa: E402
import sadl_bottleneck_diag as diag  # noqa: E402
import sadl_v2_compare as v2  # noqa: E402
from tiny_jepa._orby import collect_episodes  # noqa: E402
from tiny_jepa.model import one_hot  # noqa: E402
from tiny_jepa.planning_latent import plan_latent_cem  # noqa: E402
from tiny_jepa.sadl import effective_rank  # noqa: E402
from tiny_jepa.train import (  # noqa: E402
    latent_geometry_diagnostics, train_on_data)

PROTOCOL_REL = "experiments/action_bias_screen/protocol.md"
SCRIPT_REL = "examples/action_bias_screen.py"
SEEDS = [124, 125, 126]
ARMS = ("no_action_bias", "action_bias")
ARM_LABELS = {
    "no_action_bias": "A_no_action_bias",
    "action_bias": "B_action_bias",
}

# Fixed base model / data / evaluation constants (identical to the frozen
# diagnostic/v7 rollout configuration; never tuned here).  Both arms use the
# original EMA stop-grad target; the only structural difference is the
# explicit zero-initialized additive action-bias table E in B.
BASE_TRAIN_KWARGS = {
    "pred_residual": True, "rollout_steps": 4, "pred_target": "ema"}
ARM_TRAIN_KWARGS = {
    "no_action_bias": dict(BASE_TRAIN_KWARGS, action_bias=False),
    "action_bias": dict(BASE_TRAIN_KWARGS, action_bias=True),
}
TRAIN_EPISODES, TRAIN_EP_LEN, TRAIN_SEED = 64, 32, 12345
EVAL_EPISODES, EVAL_EP_LEN, EVAL_SEED = 16, 32, 54321
STEPS, BATCH, LR, SIGREG_M = 600, 128, 3e-4, 128
VALUE_SIGMA, VALUE_IMAGINED, VALUE_MAX_ROLLOUT = 8.0, 4000, 5
VALUE_STEPS, VALUE_BATCH, VALUE_LR = 1500, 128, 1e-3
VALUE_HIDDEN, VALUE_SEED = 64, 0
PRED_SAMPLES, PRED_SEED = 1024, 777
PLAN_EPISODES, PLAN_EP_LEN, PLAN_SEED = 24, 64, 9000
PLAN_HORIZON, PLAN_SAMPLES, PLAN_ELITE, PLAN_ITERS = 4, 64, 16, 3
PLAN_GAMMA = 1.0
MAX_SECONDS_DEFAULT = 900.0

# Expected parameter counts for the fixed architecture (latent_dim=32,
# n_actions=5): A = 219461, B = A + 5*32 = 219621.  Recorded per model as a
# parameter-cost fact; not a tunable gate.
PARAM_COUNT_EXPECTED = {
    "no_action_bias": 219461,
    "action_bias": 219621,
}

# Pre-registered gate thresholds (protocol section 4; identical to the
# previous predictor-target screening and never tuned after results).
PRED_MEAN_IMPROVEMENT_MIN = 0.05
ACTION_GAP_H1_FLOOR = 0.02
VALUE_ROLLOUT_H1_FLOOR = 0.45
VALUE_ROLLOUT_H4_FLOOR = 0.20
ONLINE_Z_ERANK_FLOOR = 1.0
ONLINE_H_ERANK_FLOOR = 1.0
EMA_Z_ERANK_FLOOR = 1.0
CENTERED_ENERGY_FLOOR = 0.25
RETENTION_VS_BASELINE_MIN = 0.75
PLAN_STRICT_SEEDS_MIN = 3
PLAN_MEAN_DIFF_MIN = 0.25
PLAN_FLOOR = 0.75
STRICT_EPS = 1e-12

# Read-only frozen historical files: the 42 protected files carried by the
# previous predictor-target screening plus its six pre-registration/result
# files (48 entries total).  Never modified by this screening.
HISTORICAL_HASHES = dict(pts.HISTORICAL_HASHES)
HISTORICAL_HASHES.update({
    "experiments/pred_target_screen/protocol.md":
        "e03332c38ac4bc375ea0fe61816133910c4db39e2e8a889c273f18c54838ac6c",
    "examples/pred_target_screen.py":
        "4cc41405c6102e2ffa5febc864f72525fc12d9243ba68e163184ea279c870fcb",
    "experiments/pred_target_screen/screening.json":
        "baeb73342387ab1fde4bec284ab4f258f09c0de25b6cc2081412bba2b1870b86",
    "experiments/pred_target_screen/screening.log":
        "a3fffc11af182493dbe73b16d799889151e448ebfb2bb4f1df3fa0f47726b27b",
    "experiments/pred_target_screen/report.md":
        "d03bedb760ef775aea8ea470846fa81b29bf7dc264a570066828f1833df3b195",
    "tests/test_pred_target_screen.py":
        "caca4b3f23b0881313c21b9853890e19c16ae41c749a2ce8fad3a3da453c9a38",
})

FORMAL_FOLLOW_UP_PLAN = {
    "status": "conditional pre-registration proposal only; NOT run in this "
              "screening; requires @小秘 verification and a separate frozen "
              "protocol/script before any execution",
    "seeds": list(range(10)),
    "arms": list(ARMS),
    "arm_configs": {arm: ARM_TRAIN_KWARGS[arm] for arm in ARMS},
    "planned_models": 20,
    "planned_planning_runs": 20,
    "primary_comparison": "B action_bias=True vs A action_bias=False, paired "
                          "on the same seed with separately trained models; "
                          "both arms use pred_residual=True, rollout_steps=4, "
                          "pred_target='ema'",
    "formal_criteria": {
        "predictor_precondition": "the same G_pred h1/h4 prediction, action "
                                  "gap, value-on-rollout correlation and "
                                  "non-collapse geometry criteria must hold "
                                  "on the formal seeds before planning",
        "planning_strictly_better_seeds_min": 8,
        "of_seeds": 10,
        "paired_sign_flip_p": "< 0.05 (exact one-sided)",
        "mean_paired_difference": "> 0",
        "candidate_mean_pellets_per_episode_min": 0.75,
    },
    "budget_estimate_rule": "measure screening total wall time (both arms x "
                            "3 seeds + value heads + diagnostics + planning), "
                            "extrapolate by 10/3 for 10 seeds, multiply by a "
                            "2x safety factor, round up to a 300-second "
                            "multiple with a 900-second floor; freeze the "
                            "concrete max_seconds in the formal protocol "
                            "before running seeds 0-9",
}


# ---------------------------------------------------------------------------
# Serialization / hashing helpers (delegated to frozen read-only modules)
# ---------------------------------------------------------------------------

def _safe_float(x):
    return pss._safe_float(x)


def _is_finite_num(x):
    return pss._is_finite_num(x)


def _contains_nonfinite(obj):
    return pss._contains_nonfinite(obj)


def _json_clean(obj):
    return pss._json_clean(obj)


def _hash_historical_local():
    out = {}
    for rel, expected in HISTORICAL_HASHES.items():
        path = os.path.join(ROOT, rel)
        if os.path.exists(path):
            actual = v2._sha256(path)
            out[rel] = {
                "expected": expected,
                "actual": actual,
                "unchanged": actual == expected,
            }
        else:
            out[rel] = {
                "expected": expected,
                "actual": None,
                "unchanged": False,
            }
    return out


def _hashes_all_unchanged(hashes):
    return bool(
        hashes and all(
            h.get("unchanged") is True
            and h.get("actual") is not None
            and h.get("actual") == h.get("expected")
            for h in hashes.values()))


# ---------------------------------------------------------------------------
# Strict value-only permission, diagnostics, and planning
# ---------------------------------------------------------------------------

def _raises_permission_error(fn):
    try:
        fn()
    except PermissionError:
        return True
    except Exception:
        return False
    return False


def _strict_view_permission_check(model):
    """Runtime G0 self-check of the strict value-only planning view."""
    checks = {}
    errors = []
    try:
        frame = np.zeros((32, 32), dtype=np.float32)
        width = int(model.latent_dim) + int(model.n_actions)
        x = np.zeros((2, width), dtype=np.float32)
        view = lpe._PlanningModelView(model, allow_reward=False)
        checks["allows_encode"] = bool(
            np.array_equal(view.encode(frame), model.encode(frame)))
        checks["allows_pred"] = bool(
            view.nets["pred"].forward(x).shape
            == (2, int(model.latent_dim)))
        forbidden_heads = ("reward", "pellet", "agenth", "dec", "enc")
        for head in forbidden_heads:
            checks[f"forbids_head_{head}"] = _raises_permission_error(
                lambda head=head: view.nets[head])
        forbidden_attrs = (
            "plan", "perceive_pellet", "perceive_agent",
            "encode_batch", "encode_with_hidden_batch",
            "agent", "pellet", "world", "simulator",
        )
        for attr in forbidden_attrs:
            checks[f"forbids_attr_{attr}"] = _raises_permission_error(
                lambda attr=attr: getattr(view, attr))
    except Exception as e:  # noqa: BLE001 - record failed permission check
        errors.append(repr(e))
    passed = bool(checks and all(checks.values()) and not errors)
    return {"passed": passed, "checks": checks, "errors": errors}


def _geometry_record(model, ema_encoder, heldout,
                     pred_samples=PRED_SAMPLES, pred_seed=PRED_SEED):
    """Online/EMA encoder geometry plus predictor output effective rank."""
    frames = heldout["frames"].reshape(-1, 32, 32)
    geom = latent_geometry_diagnostics(
        model, frames, target_encoder=ema_encoder)
    rng = np.random.default_rng(pred_seed)
    n_ep, ep_len = heldout["actions"].shape
    ep_idx = rng.integers(n_ep, size=pred_samples)
    t_idx = rng.integers(ep_len, size=pred_samples)
    ft = heldout["frames"][ep_idx, t_idx]
    fn = heldout["frames"][ep_idx, t_idx + 1]
    fa = heldout["actions"][ep_idx, t_idx]
    z_t = model.encode_batch(ft).astype(np.float32)
    z_next = model.encode_batch(fn).astype(np.float64)
    z_pred = model.nets["pred"].forward(
        np.concatenate([z_t, one_hot(fa, model.n_actions)], axis=1)
    ).astype(np.float64)
    out = dict(geom)
    for name, arr in (("pred_z", z_pred), ("true_next_z", z_next)):
        stats = effective_rank(arr)
        out[f"{name}_effective_rank"] = float(stats["effective_rank"])
        out[f"{name}_top_eigen_share"] = float(stats["top_eigen_share"])
        out[f"{name}_centered_energy_fraction"] = float(
            stats["centered_energy_fraction"])
        out[f"{name}_rms"] = float(np.sqrt(np.mean(arr * arr)))
    return out


def _plan_metrics_finite(plan):
    keys = ("pellets_per_episode", "mean_distance_px")
    if any(not _is_finite_num(plan.get(k)) for k in keys):
        return False
    for k in ("per_episode_pellets", "mean_distance_per_episode",
              "action_histogram"):
        arr = np.asarray(plan.get(k, []), dtype=np.float64)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            return False
    return True


def _evaluate_value_only(model, value_head, plan_episodes=PLAN_EPISODES,
                         plan_ep_len=PLAN_EP_LEN, plan_seed=PLAN_SEED):
    """Evaluate the frozen strict value-only planner on one base model."""
    view = lpe._PlanningModelView(model, allow_reward=False)

    def make_action(ep_i):
        def fn(frame, step):
            return plan_latent_cem(
                view, frame, value_head=value_head,
                horizon=PLAN_HORIZON, n_samples=PLAN_SAMPLES,
                n_elite=PLAN_ELITE, n_iters=PLAN_ITERS,
                gamma=PLAN_GAMMA, value_score_mode="sum",
                seed=lpe._decision_seed(plan_seed, ep_i, step))
        return fn

    return lpe.evaluate_policy(
        make_action, plan_episodes, plan_ep_len, plan_seed)


def _action_bias_info(model):
    """Record the action-bias table E state (diagnostic, not a gate)."""
    enabled = bool(getattr(model, "action_bias", False))
    params = model.nets["pred"].parameters()
    checkpoint_key_present = "action_bias" in params
    if not enabled:
        return {
            "enabled": False,
            "checkpoint_key_present": bool(checkpoint_key_present),
            "shape": None,
            "row_l2_norms": [],
            "max_abs": 0.0,
            "total_l2": 0.0,
            "nonzero_rows": 0,
        }
    table = np.asarray(model.nets["pred"].action_bias, dtype=np.float64)
    row_norms = np.sqrt(np.sum(table * table, axis=1))
    return {
        "enabled": True,
        "checkpoint_key_present": bool(checkpoint_key_present),
        "shape": [int(table.shape[0]), int(table.shape[1])],
        "row_l2_norms": [float(x) for x in row_norms],
        "max_abs": float(np.max(np.abs(table))) if table.size else 0.0,
        "total_l2": float(np.sqrt(np.sum(table * table))),
        "nonzero_rows": int(np.sum(row_norms > 0.0)),
    }


# ---------------------------------------------------------------------------
# Pre-declared decision logic
# ---------------------------------------------------------------------------

def _arm_models(result, arm, seeds):
    arm_obj = (result.get("arms", {}) or {}).get(arm, {}) or {}
    models = list(arm_obj.get("models", []) or [])
    aligned = (
        len(models) == len(seeds)
        and [int(m.get("seed", -1)) for m in models] == seeds)
    by_seed = {int(m.get("seed", -1)): m for m in models if "seed" in m}
    return aligned, by_seed, models


def _predictor_gate(result, seeds):
    """G_pred: paired predictor/representation preconditions B vs A."""
    seeds = [int(s) for s in seeds]
    text_arms = list(ARMS)
    aligned = {}
    by_arm_seed = {}
    models = {}
    for arm in text_arms:
        a, by_seed, ms = _arm_models(result, arm, seeds)
        aligned[arm] = a
        by_arm_seed[arm] = by_seed
        models[arm] = ms
    all_aligned = all(aligned.values())
    required_present = bool(
        all_aligned
        and all(
            m.get("status") == "completed"
            and m.get("value_head_status") == "completed"
            for arm in text_arms for m in models[arm]))

    def vals(key_path):
        out = {arm: [] for arm in text_arms}
        for arm in text_arms:
            for seed in seeds:
                rec = by_arm_seed[arm].get(seed) or {}
                cur = rec
                ok = True
                for part in key_path:
                    if not isinstance(cur, dict) or part not in cur:
                        ok = False
                        break
                    cur = cur[part]
                if not ok or not _is_finite_num(cur):
                    out[arm].append(None)
                else:
                    out[arm].append(float(cur))
        return out

    def paired_field(key_path):
        return {arm: vals(key_path)[arm] for arm in text_arms}

    h1_pred = vals(("horizons", "horizon1", "pred_norm_mse"))
    h4_pred = vals(("horizons", "horizon4", "pred_norm_mse"))
    h1_gap = vals(("horizons", "horizon1", "action_swap_gap_h"))
    h4_gap = vals(("horizons", "horizon4", "action_swap_gap_h"))
    h1_vroll = vals(("horizons", "horizon1", "value_rollout_corr"))
    h4_vroll = vals(("horizons", "horizon4", "value_rollout_corr"))
    online_erank = vals(("geometry", "online_z_effective_rank"))
    online_h_erank = vals(("geometry", "online_h_effective_rank"))
    online_ce = vals(("geometry", "online_z_centered_energy_fraction"))
    online_rms = vals(("geometry", "online_z_rms"))
    ema_erank = vals(("geometry", "ema_z_effective_rank"))
    ema_ce = vals(("geometry", "ema_z_centered_energy_fraction"))
    all_metric_lists = (
        h1_pred, h4_pred, h1_gap, h4_gap, h1_vroll, h4_vroll,
        online_erank, online_h_erank, online_ce, online_rms,
        ema_erank, ema_ce)
    finite_all = bool(
        required_present
        and all(x is not None for d in all_metric_lists
                for arm in text_arms for x in d[arm]))

    A, B = "no_action_bias", "action_bias"

    def _all_present(d):
        return all(d[arm][i] is not None for arm in text_arms
                   for i in range(len(seeds)))

    def _strict_count(d, larger_is_better):
        if not _all_present(d):
            return 0
        n = 0
        for i in range(len(seeds)):
            a, b = d[A][i], d[B][i]
            if larger_is_better:
                if b > a + STRICT_EPS:
                    n += 1
            elif b < a - STRICT_EPS:
                n += 1
        return n

    def _mean_arm(d, arm):
        if not _all_present(d):
            return float("nan")
        return float(np.mean(d[arm]))

    def _mean_improvement(d):
        if not _all_present(d):
            return float("nan")
        return float(np.mean([d[A][i] - d[B][i]
                              for i in range(len(seeds))]))

    def _floor_both_arms(d, floor):
        return bool(
            _all_present(d)
            and all(d[arm][i] >= floor - STRICT_EPS
                    for arm in text_arms for i in range(len(seeds))))

    def _retention(d, min_ratio):
        if not _all_present(d):
            return False
        return bool(all(
            d[B][i] >= min_ratio * d[A][i] - STRICT_EPS
            for i in range(len(seeds))))

    parts = {
        "aligned_models_and_required_metrics_finite_6of6": bool(
            all_aligned and finite_all),
        "pred_h1_norm_mse_strictly_down_3of3": bool(
            _strict_count(h1_pred, False) == 3),
        "pred_h1_mean_reduction_ge_0_05": bool(
            _all_present(h1_pred)
            and _mean_improvement(h1_pred)
            >= PRED_MEAN_IMPROVEMENT_MIN - STRICT_EPS),
        "pred_h4_norm_mse_strictly_down_3of3": bool(
            _strict_count(h4_pred, False) == 3),
        "pred_h4_mean_reduction_ge_0_05": bool(
            _all_present(h4_pred)
            and _mean_improvement(h4_pred)
            >= PRED_MEAN_IMPROVEMENT_MIN - STRICT_EPS),
        "action_gap_h1_strictly_up_3of3": bool(
            _strict_count(h1_gap, True) == 3),
        "action_gap_h1_mean_floor_ge_0_02": bool(
            _all_present(h1_gap)
            and _mean_arm(h1_gap, B) >= ACTION_GAP_H1_FLOOR - STRICT_EPS),
        "action_gap_h4_strictly_up_3of3": bool(
            _strict_count(h4_gap, True) == 3),
        "value_rollout_h1_corr_strictly_up_3of3": bool(
            _strict_count(h1_vroll, True) == 3),
        "value_rollout_h1_mean_floor_ge_0_45": bool(
            _all_present(h1_vroll)
            and _mean_arm(h1_vroll, B)
            >= VALUE_ROLLOUT_H1_FLOOR - STRICT_EPS),
        "value_rollout_h4_corr_strictly_up_3of3": bool(
            _strict_count(h4_vroll, True) == 3),
        "value_rollout_h4_mean_floor_ge_0_20": bool(
            _all_present(h4_vroll)
            and _mean_arm(h4_vroll, B)
            >= VALUE_ROLLOUT_H4_FLOOR - STRICT_EPS),
        "online_z_erank_floor_ge_1_0_both_arms_3of3": bool(
            _floor_both_arms(online_erank, ONLINE_Z_ERANK_FLOOR)),
        "online_h_erank_floor_ge_1_0_both_arms_3of3": bool(
            _floor_both_arms(online_h_erank, ONLINE_H_ERANK_FLOOR)),
        "ema_z_erank_floor_ge_1_0_both_arms_3of3": bool(
            _floor_both_arms(ema_erank, EMA_Z_ERANK_FLOOR)),
        "online_z_centered_energy_floor_ge_0_25_both_arms_3of3": bool(
            _floor_both_arms(online_ce, CENTERED_ENERGY_FLOOR)),
        "ema_z_centered_energy_floor_ge_0_25_both_arms_3of3": bool(
            _floor_both_arms(ema_ce, CENTERED_ENERGY_FLOOR)),
        "online_z_erank_retention_vs_baseline_ge_0_75_3of3": bool(
            _retention(online_erank, RETENTION_VS_BASELINE_MIN)),
        "online_z_centered_energy_retention_vs_baseline_ge_0_75_3of3": bool(
            _retention(online_ce, RETENTION_VS_BASELINE_MIN)),
        "online_z_rms_retention_vs_baseline_ge_0_75_3of3": bool(
            _retention(online_rms, RETENTION_VS_BASELINE_MIN)),
    }
    passed = bool(all(parts.values()))
    paired = {
        "seeds": seeds,
        "A_arm": A,
        "B_arm": B,
        "pred_norm_mse_h1_A": h1_pred[A],
        "pred_norm_mse_h1_B": h1_pred[B],
        "pred_norm_mse_h4_A": h4_pred[A],
        "pred_norm_mse_h4_B": h4_pred[B],
        "pred_norm_mse_h1_mean_reduction": _mean_improvement(h1_pred),
        "pred_norm_mse_h4_mean_reduction": _mean_improvement(h4_pred),
        "action_swap_gap_h1_A": h1_gap[A],
        "action_swap_gap_h1_B": h1_gap[B],
        "action_swap_gap_h4_A": h4_gap[A],
        "action_swap_gap_h4_B": h4_gap[B],
        "value_rollout_corr_h1_A": h1_vroll[A],
        "value_rollout_corr_h1_B": h1_vroll[B],
        "value_rollout_corr_h4_A": h4_vroll[A],
        "value_rollout_corr_h4_B": h4_vroll[B],
        "online_z_erank_A": online_erank[A],
        "online_z_erank_B": online_erank[B],
        "online_z_centered_energy_A": online_ce[A],
        "online_z_centered_energy_B": online_ce[B],
        "online_z_rms_A": online_rms[A],
        "online_z_rms_B": online_rms[B],
        "online_h_erank_A": online_h_erank[A],
        "online_h_erank_B": online_h_erank[B],
        "ema_z_erank_A": ema_erank[A],
        "ema_z_erank_B": ema_erank[B],
        "ema_z_centered_energy_A": ema_ce[A],
        "ema_z_centered_energy_B": ema_ce[B],
        "n_seeds_pred_h1_strictly_down": _strict_count(h1_pred, False),
        "n_seeds_pred_h4_strictly_down": _strict_count(h4_pred, False),
        "n_seeds_action_gap_h1_strictly_up": _strict_count(h1_gap, True),
        "n_seeds_action_gap_h4_strictly_up": _strict_count(h4_gap, True),
        "n_seeds_value_rollout_h1_strictly_up": _strict_count(
            h1_vroll, True),
        "n_seeds_value_rollout_h4_strictly_up": _strict_count(
            h4_vroll, True),
    }
    return {
        "passed": passed,
        "parts": parts,
        "paired_3_seed": paired,
        "thresholds": {
            "pred_mean_improvement_min": PRED_MEAN_IMPROVEMENT_MIN,
            "action_gap_h1_floor": ACTION_GAP_H1_FLOOR,
            "value_rollout_h1_floor": VALUE_ROLLOUT_H1_FLOOR,
            "value_rollout_h4_floor": VALUE_ROLLOUT_H4_FLOOR,
            "online_z_erank_floor": ONLINE_Z_ERANK_FLOOR,
            "online_h_erank_floor": ONLINE_H_ERANK_FLOOR,
            "ema_z_erank_floor": EMA_Z_ERANK_FLOOR,
            "centered_energy_floor": CENTERED_ENERGY_FLOOR,
            "retention_vs_baseline_min": RETENTION_VS_BASELINE_MIN,
            "strict_eps": STRICT_EPS,
        },
    }


def _decide(result, seeds):
    """Apply the pre-declared G0 / G_pred / G_plan criteria verbatim."""
    seeds = [int(s) for s in seeds]
    arms_obj = result.get("arms", {}) or {}
    budget = result.get("budget", {}) or {}
    integrity = result.get("integrity", {}) or {}

    g0_parts = {}
    model_records = []
    aligned_all = True
    model_errors = False
    model_nonfinite = False
    value_heads_ok = True
    permissions = []
    for arm in ARMS:
        aligned, by_seed, models = _arm_models(result, arm, seeds)
        aligned_all = bool(aligned_all and aligned)
        model_records.extend(models)
        for r in models:
            if r.get("status") != "completed":
                model_errors = True
            if r.get("nonfinite", False):
                model_nonfinite = True
            if r.get("value_head_status") != "completed":
                value_heads_ok = False
            permissions.append(
                r.get("strict_view_permission_check") or {})
    models_completed = sum(
        1 for r in model_records if r.get("status") == "completed")
    value_heads_completed = sum(
        1 for r in model_records
        if r.get("status") == "completed"
        and r.get("value_head_status") == "completed")
    models_complete_6 = bool(
        aligned_all and len(model_records) == 2 * len(seeds)
        and models_completed == 2 * len(seeds) and len(seeds) == 3)
    permissions_ok = bool(
        models_complete_6 and len(permissions) == 2 * len(seeds)
        and all(p.get("passed") is True for p in permissions))
    hashes_before = integrity.get("historical_hashes_before") or {}
    hashes_after = integrity.get("historical_hashes_after") or {}
    hashes_before_ok = _hashes_all_unchanged(hashes_before)
    hashes_after_ok = _hashes_all_unchanged(hashes_after)
    protocol_script_recorded = bool(
        result.get("protocol_sha256") and result.get("script_sha256"))

    pre_gate = _predictor_gate(result, seeds)
    g_pred = bool(pre_gate["passed"])

    phase1_ok = bool(
        models_complete_6 and value_heads_ok and permissions_ok
        and hashes_before_ok and hashes_after_ok
        and protocol_script_recorded
        and not budget.get("exceeded", False)
        and not model_errors and not model_nonfinite)

    # Scan planning runs (only expected after phase-1 and G_pred pass).
    planning_aligned = True
    planning_errors = False
    planning_nonfinite = False
    completed_planning = 0
    runs_by_arm_seed = {}
    for arm in ARMS:
        arm_obj = arms_obj.get(arm, {}) or {}
        runs = list(arm_obj.get("runs", []) or [])
        if [int(r.get("seed", -1)) for r in runs] != seeds:
            planning_aligned = False
        mp = {}
        for r in runs:
            if r.get("seed") is not None:
                mp[int(r["seed"])] = r
            if r.get("status") == "completed" and "metrics" in r:
                completed_planning += 1
                if r.get("nonfinite", False):
                    planning_nonfinite = True
            else:
                planning_errors = True
        runs_by_arm_seed[arm] = mp
    planned_runs = len(ARMS) * len(seeds)
    planning_complete_6 = bool(
        planning_aligned and completed_planning == planned_runs
        and planned_runs == 6
        and not budget.get("exceeded", False)
        and budget.get("completed_runs",
                       completed_planning) == planned_runs)
    skipped_reason = integrity.get("planning_skipped_reason")
    planning_triggered = bool(phase1_ok and g_pred)

    g0_parts = {
        "models_completed_6of6": bool(
            models_complete_6
            and budget.get("models_completed", models_completed) == 6),
        "value_heads_completed_6of6": bool(
            value_heads_ok
            and budget.get("value_heads_completed",
                           value_heads_completed) == 6),
        "no_model_errors": bool(models_complete_6 and not model_errors),
        "no_nonfinite_values": bool(
            models_complete_6 and not model_nonfinite
            and not planning_nonfinite),
        "historical_hashes_unchanged_before": hashes_before_ok,
        "historical_hashes_unchanged_after": hashes_after_ok,
        "strict_view_permission_check_passed": permissions_ok,
        "protocol_and_script_sha256_recorded": protocol_script_recorded,
        "budget_not_exceeded": bool(not budget.get("exceeded", False)),
        "planning_completed_6of6_when_triggered": bool(
            (not planning_triggered)
            or (skipped_reason is None and planning_complete_6
                and not planning_errors and not planning_nonfinite)),
    }
    g0 = bool(all(g0_parts.values()))

    planning_evaluated = bool(
        planning_triggered and skipped_reason is None
        and planning_complete_6 and not planning_errors
        and not planning_nonfinite)

    paired = {
        "seeds": seeds,
        "evaluated": False,
        "pellets_A_no_action_bias": [],
        "pellets_B_action_bias": [],
        "diffs_B_minus_A": [],
    }
    g_plan_parts = {
        "planning_completed_6of6": False,
        "candidate_strictly_gt_baseline_3of3": False,
        "mean_paired_diff_ge_0_25": False,
        "candidate_mean_ge_0_75": False,
    }
    g_plan = False
    plan_error = None
    if planning_evaluated:
        try:
            pA = [
                float(runs_by_arm_seed["no_action_bias"][s]["metrics"]
                      ["pellets_per_episode"]) for s in seeds]
            pB = [
                float(runs_by_arm_seed["action_bias"][s]["metrics"]
                      ["pellets_per_episode"]) for s in seeds]
            diffs = [b - a for b, a in zip(pB, pA)]
            n_strict = int(sum(1 for d in diffs if d > STRICT_EPS))
            mean_A = float(np.mean(pA))
            mean_B = float(np.mean(pB))
            mean_diff = float(np.mean(diffs))
            g_plan_parts = {
                "planning_completed_6of6": True,
                "candidate_strictly_gt_baseline_3of3": bool(
                    n_strict == PLAN_STRICT_SEEDS_MIN),
                "mean_paired_diff_ge_0_25": bool(
                    mean_diff >= PLAN_MEAN_DIFF_MIN - STRICT_EPS),
                "candidate_mean_ge_0_75": bool(
                    mean_B >= PLAN_FLOOR - STRICT_EPS),
            }
            paired.update({
                "evaluated": True,
                "pellets_A_no_action_bias": pA,
                "pellets_B_action_bias": pB,
                "diffs_B_minus_A": diffs,
                "n_seeds_B_strictly_gt_A": n_strict,
                "mean_A_no_action_bias": mean_A,
                "mean_B_action_bias": mean_B,
                "mean_paired_diff_B_minus_A": mean_diff,
            })
            g_plan = bool(all(g_plan_parts.values()))
        except Exception as e:  # noqa: BLE001 - incomplete/malformed results
            plan_error = repr(e)
            g_plan = False
    if plan_error is not None:
        paired["error"] = plan_error
    paired["evaluated"] = bool(planning_evaluated and not plan_error)
    paired["predictor_gate"] = {
        "passed": bool(pre_gate["passed"]),
        "parts": pre_gate["parts"],
    }

    no_nonfinite = bool(
        models_complete_6 and not model_nonfinite
        and not planning_nonfinite)
    no_errors = bool(
        models_complete_6 and not model_errors and not planning_errors
        and permissions_ok and value_heads_ok)

    # Status and basis.
    if not models_complete_6:
        status = "incomplete_models"
    elif budget.get("exceeded", False):
        status = "budget_exceeded"
    elif not permissions_ok:
        status = "permission_failed"
    elif not (hashes_before_ok and hashes_after_ok):
        status = "integrity_failed"
    elif not protocol_script_recorded:
        status = "missing_protocol_script_hash"
    elif not value_heads_ok:
        status = "incomplete_value_heads"
    elif model_nonfinite or planning_nonfinite:
        status = "nonfinite"
    elif model_errors:
        status = "model_error"
    elif not pre_gate["passed"]:
        status = "predictor_gate_failed"
    elif skipped_reason is not None:
        status = "planning_skipped_" + str(skipped_reason)
    elif not planning_complete_6:
        status = "incomplete_planning"
    elif planning_errors:
        status = "planning_error"
    elif not g_plan:
        status = "planning_gate_failed"
    else:
        status = "complete"
    go = bool(g0 and g_pred and g_plan and planning_evaluated
              and no_errors and no_nonfinite)
    failed_gates = []
    if not g0:
        failed_gates.append("G0")
    if not g_pred:
        failed_gates.append("G_pred")
    if (planning_triggered or planning_evaluated) and not g_plan:
        failed_gates.append("G_plan")
    if go:
        basis = (
            "all pre-declared gates passed (G0, G_pred, G_plan): screening "
            "GO; stop at screening GO and provide a separate formal 10-seed "
            "pre-registration proposal for @小秘 verification; formal seeds "
            "0-9 were NOT run")
    elif status == "predictor_gate_failed":
        basis = (
            "G_pred failed: action_bias=True did not satisfy the "
            "pre-declared h1/h4 prediction, action-conditioned gap, "
            "value-on-rollout correlation and non-collapse geometry "
            "criteria vs no_action_bias baseline; planning controls were NOT run per protocol; "
            "NO_GO; do not tune and do not expand to formal seeds")
    elif status == "planning_gate_failed":
        basis = (
            "G_plan failed: action_bias=True passed G_pred but did not "
            "satisfy the pre-declared paired pellets improvement/floor "
            "criteria against no_action_bias baseline; the bottleneck has shifted from the "
            "predictor precondition to planning; NO_GO; do not tune and do "
            "not expand to formal seeds")
    elif status == "budget_exceeded":
        basis = (
            "G0 failed: wall-clock budget exceeded; NO_GO; do not select a "
            "subset of completed runs")
    elif status == "permission_failed":
        basis = (
            "G0 failed: strict value-only view permission self-check did not "
            "pass; NO_GO")
    elif status == "integrity_failed":
        basis = (
            "G0 failed: historical sha256 integrity check changed; NO_GO")
    elif status == "incomplete_models":
        basis = "G0 incomplete: not all 6 base models completed; NO_GO"
    elif status == "incomplete_value_heads":
        basis = (
            "G0 incomplete: not all 6 value heads completed; NO_GO")
    elif status == "missing_protocol_script_hash":
        basis = (
            "G0 failed: protocol/script sha256 was not recorded; NO_GO")
    elif status == "nonfinite":
        basis = (
            "G0 failed: non-finite model or planning diagnostics/metrics; "
            "NO_GO")
    elif status == "incomplete_planning":
        basis = (
            "G0 incomplete/failed: planning runs did not all complete "
            "cleanly; NO_GO")
    else:
        basis = "NO_GO: one or more pre-declared gates failed"
    if status == "planning_gate_failed":
        status_basis_kind = "bottleneck_shifted_to_planning"
    else:
        status_basis_kind = status

    return {
        "verdict": "GO" if go else "NO_GO",
        "status": status,
        "status_basis_kind": status_basis_kind,
        "screening_only": True,
        "formal_seeds_0_9_run": False,
        "failed_gates": failed_gates,
        "G0_completion_and_integrity": g0,
        "G_pred_predictor_and_geometry": g_pred,
        "G_plan_planning_improvement": g_plan,
        "G_plan_evaluated": bool(planning_evaluated),
        "G0_parts": g0_parts,
        "G_pred_parts": pre_gate["parts"],
        "G_plan_parts": g_plan_parts,
        "paired_3_seed": paired,
        "predictor_paired_3_seed": pre_gate["paired_3_seed"],
        "thresholds": {
            "pred_mean_improvement_min": PRED_MEAN_IMPROVEMENT_MIN,
            "action_gap_h1_floor": ACTION_GAP_H1_FLOOR,
            "value_rollout_h1_floor": VALUE_ROLLOUT_H1_FLOOR,
            "value_rollout_h4_floor": VALUE_ROLLOUT_H4_FLOOR,
            "online_z_erank_floor": ONLINE_Z_ERANK_FLOOR,
            "online_h_erank_floor": ONLINE_H_ERANK_FLOOR,
            "ema_z_erank_floor": EMA_Z_ERANK_FLOOR,
            "centered_energy_floor": CENTERED_ENERGY_FLOOR,
            "retention_vs_baseline_min": RETENTION_VS_BASELINE_MIN,
            "plan_strictly_better_seeds_min": PLAN_STRICT_SEEDS_MIN,
            "plan_mean_paired_diff_min": PLAN_MEAN_DIFF_MIN,
            "plan_candidate_mean_min": PLAN_FLOOR,
            "horizon": PLAN_HORIZON,
            "gamma": PLAN_GAMMA,
            "strict_eps": STRICT_EPS,
        },
        "basis": basis,
        "formal_follow_up_plan": FORMAL_FOLLOW_UP_PLAN,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out",
        default="experiments/action_bias_screen/screening.json")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seeds", default="124,125,126")
    parser.add_argument(
        "--max-seconds", type=float, default=MAX_SECONDS_DEFAULT)
    args = parser.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if seeds != SEEDS:
        raise ValueError(
            "pre-declared action-bias residual screening requires seeds "
            "124,125,126 in order")
    if not (np.isfinite(args.max_seconds) and args.max_seconds > 0):
        raise ValueError("max-seconds must be finite and > 0")
    if os.path.exists(args.out) and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite existing {args.out} without --overwrite")
    out_abs = os.path.abspath(args.out)
    hist_abs = {
        os.path.abspath(os.path.join(ROOT, rel))
        for rel in HISTORICAL_HASHES
    }
    if out_abs in hist_abs:
        raise SystemExit(
            f"refusing to write to protected historical file {args.out}")

    protocol_path = os.path.join(ROOT, PROTOCOL_REL)
    if not os.path.exists(protocol_path):
        raise SystemExit(f"missing pre-declared protocol {PROTOCOL_REL}")
    protocol_sha = v2._sha256(protocol_path)
    script_sha = v2._sha256(os.path.abspath(__file__))

    historical_before = _hash_historical_local()
    if not _hashes_all_unchanged(historical_before):
        bad = [rel for rel, h in historical_before.items()
               if not h.get("unchanged")]
        raise SystemExit(
            "historical sha256 mismatch before run; refusing to run: "
            + ", ".join(bad))

    planned_models = len(ARMS) * len(seeds)
    planned_runs = len(ARMS) * len(seeds)
    result = {
        "experiment": "Pre-declared seeds 124-126 action-bias residual "
                      "screening: no_action_bias vs action_bias (screening only, "
                      "NOT formal)",
        "screening_only": True,
        "formal_results": False,
        "note": "Screening only on fresh seeds 124-126; no formal seeds 0-9 "
                "are run; no SADL/action_swap/action_aux/reward scoring is "
                "added; the only structural difference is the zero-initialized "
                "additive action-bias table E in B (action_bias=True); all "
                "thresholds and hyper-parameters are fixed and not tuned.  "
                "Historical frozen files (48) are read-only and hashed "
                "before/after.",
        "protocol_file": PROTOCOL_REL,
        "protocol_sha256": protocol_sha,
        "script_file": SCRIPT_REL,
        "script_sha256": script_sha,
        "config": {
            "seeds": seeds,
            "arms": list(ARMS),
            "arm_labels": ARM_LABELS,
            "arm_train_kwargs": ARM_TRAIN_KWARGS,
            "parameter_layout": "delta(z,a) = MLP(z,a) + E[a]; z_next = "
                                "z + delta; E shape (n_actions, latent_dim), "
                                "zero-initialized additive table, "
                                "checkpoint key pred.action_bias only when "
                                "action_bias=True",
            "expected_param_counts": PARAM_COUNT_EXPECTED,
            "geometry_retention_reference": "B vs A (action_bias=False, "
                                            "pred_target=ema) baseline; "
                                            "ema_z_* fields still refer to "
                                            "the EMA target encoder shared by "
                                            "both arms",
            "not_mixed_with": ["SADL", "action_swap", "action_aux",
                               "reward_scoring"],
            "steps": STEPS,
            "batch": BATCH,
            "lr": LR,
            "optimizer": "Adam (train.py default)",
            "sigreg_m": SIGREG_M,
            "train_data": {
                "episodes": TRAIN_EPISODES,
                "ep_len": TRAIN_EP_LEN,
                "seed": TRAIN_SEED,
            },
            "heldout_data": {
                "episodes": EVAL_EPISODES,
                "ep_len": EVAL_EP_LEN,
                "seed": EVAL_SEED,
            },
            "predictor_diagnostics": {
                "horizons": [1, 2, 4, 8],
                "pred_samples": PRED_SAMPLES,
                "pred_seed": PRED_SEED,
                "pred_norm_mse": "pred_mse / (copy_mse + 1e-12)",
                "action_swap_gap_h": "mean counterfactual first-action MSE "
                                     "gap at horizon h (higher = more "
                                     "action-conditioned)",
                "value_rollout_corr": "Pearson corr between value_head(z_roll)"
                                      " and nearness of true future state",
                "geometry": "tiny_jepa.train.latent_geometry_diagnostics: "
                            "online H/Z and EMA target Z effective rank, "
                            "top-eigen share, centered-energy fraction, RMS; "
                            "plus predictor/true-next latent effective rank",
            },
            "value_head": {
                "sigma": VALUE_SIGMA,
                "imagined_latents": VALUE_IMAGINED,
                "max_rollout": VALUE_MAX_ROLLOUT,
                "fit_steps": VALUE_STEPS,
                "batch": VALUE_BATCH,
                "lr": VALUE_LR,
                "hidden": VALUE_HIDDEN,
                "seed": VALUE_SEED,
            },
            "planning": {
                "episodes": PLAN_EPISODES,
                "ep_len": PLAN_EP_LEN,
                "plan_seed": PLAN_SEED,
                "decision_seed": "latent_planning_eval._decision_seed("
                                 "9000, ep, step)",
                "planner": "plan_latent_cem",
                "scoring": "strict value_only (allow_reward=False): "
                           "sum_{t=1..H} V(z_t)",
                "horizon": PLAN_HORIZON,
                "n_samples": PLAN_SAMPLES,
                "n_elite": PLAN_ELITE,
                "n_iters": PLAN_ITERS,
                "gamma": PLAN_GAMMA,
                "value_score_mode": "sum",
                "candidate_rollouts_per_decision": PLAN_SAMPLES * PLAN_ITERS,
                "action_budget": PLAN_EPISODES * PLAN_EP_LEN,
                "uses_forbidden_shortcuts": False,
            },
            "budget": {
                "max_seconds": float(args.max_seconds),
                "planned_models": planned_models,
                "planned_value_heads": planned_models,
                "planned_planning_runs": planned_runs,
            },
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "git_commit": v2._git_commit(),
        },
        "integrity": {
            "historical_hashes_before": historical_before,
            "historical_hashes_after": {},
            "historical_hashes_all_unchanged_before": True,
            "historical_hashes_all_unchanged_after": False,
            "historical_count": len(HISTORICAL_HASHES),
            "planning_skipped_reason": None,
        },
        "budget": {
            "max_seconds": float(args.max_seconds),
            "wall_seconds": 0.0,
            "exceeded": False,
            "models_planned": planned_models,
            "models_completed": 0,
            "value_heads_planned": planned_models,
            "value_heads_completed": 0,
            "planned_runs": planned_runs,
            "completed_runs": 0,
            "completion_rate": 0.0,
            "complete": False,
            "model_failure_counts": {
                "none": 0, "training_error": 0, "budget_exceeded": 0},
            "value_head_failure_counts": {
                "none": 0, "value_head_error": 0, "budget_exceeded": 0,
                "skipped_model_failed": 0},
            "planning_failure_counts": {
                "none": 0, "evaluation_error": 0, "budget_exceeded": 0,
                "skipped_gate_failed": 0, "skipped_model_failed": 0},
        },
        "arms": {
            arm: {
                "label": ARM_LABELS[arm],
                "definition": (
                    "Residual predictor baseline: action_bias=False (existing path, pred_target=ema)"
                    if arm == "no_action_bias" else
                    "Explicit additive action-bias residual predictor: action_bias=True (E[a], pred_target=ema)"),
                "train_kwargs": ARM_TRAIN_KWARGS[arm],
                "models": [],
                "runs": [],
                "summary": {},
                "pre_summary": {},
            }
            for arm in ARMS
        },
        "formal_follow_up_plan_if_go": FORMAL_FOLLOW_UP_PLAN,
        "decision": None,
    }

    t_start = time.time()
    print(f"collecting training data: {TRAIN_EPISODES} x {TRAIN_EP_LEN} "
          f"(seed {TRAIN_SEED})", flush=True)
    train_data = collect_episodes(
        TRAIN_EPISODES, TRAIN_EP_LEN, seed=TRAIN_SEED)
    heldout = collect_episodes(
        EVAL_EPISODES, EVAL_EP_LEN, seed=EVAL_SEED)
    print(f"collecting held-out data: {EVAL_EPISODES} x {EVAL_EP_LEN} "
          f"(seed {EVAL_SEED}); data_seconds={time.time() - t_start:.2f}",
          flush=True)

    model_objs = {}
    value_heads = {}
    model_records = {}

    # Phase 1: train both arms (6 models), build value heads, compute all
    # predictor/geometry diagnostics.
    for arm in ARMS:
        for seed in seeds:
            if time.time() - t_start > args.max_seconds:
                result["budget"]["exceeded"] = True
                result["budget"]["model_failure_counts"][
                    "budget_exceeded"] += 1
                rec = {
                    "arm": arm, "seed": seed, "status": "error",
                    "failure_class": "budget_exceeded",
                    "error": "wall-clock budget exceeded before training",
                    "nonfinite": True,
                    "value_head_status": "not_run_training_failed",
                }
                result["arms"][arm]["models"].append(rec)
                model_records[(arm, seed)] = rec
                print(f"=== [{arm}] seed {seed}: budget exceeded before "
                      f"training ===", flush=True)
                continue

            print(f"=== training [{arm}] seed {seed}: "
                  f"{ARM_TRAIN_KWARGS[arm]} ===", flush=True)
            t0 = time.time()
            hist = []
            trainer_out = {}
            try:
                model = train_on_data(
                    train_data["frames"], train_data["actions"],
                    train_data["shaped"],
                    pellet_xy=train_data["pellet"],
                    agent_xy=train_data["agentxy"],
                    steps=STEPS, batch=BATCH, seed=seed,
                    log_every=0, sigreg_m=SIGREG_M, history=hist,
                    trainer_out=trainer_out,
                    **ARM_TRAIN_KWARGS[arm])
            except Exception as e:  # noqa: BLE001 - record failure class
                t_train = time.time() - t0
                result["budget"]["model_failure_counts"][
                    "training_error"] += 1
                rec = {
                    "arm": arm, "seed": seed, "status": "error",
                    "failure_class": "training_error",
                    "error": repr(e), "train_seconds": float(t_train),
                    "nonfinite": True,
                    "value_head_status": "not_run_training_failed",
                }
                result["arms"][arm]["models"].append(rec)
                model_records[(arm, seed)] = rec
                print(f"  [{arm}] seed {seed}: training_error {e!r} "
                      f"({t_train:.1f}s)", flush=True)
                continue
            t_train = time.time() - t0
            params = v2._param_count(model)
            model_objs[(arm, seed)] = model
            trainer = trainer_out.get("trainer")
            if trainer is None:
                rec = {
                    "arm": arm, "seed": seed, "status": "error",
                    "failure_class": "missing_trainer",
                    "error": "trainer_out did not receive trainer",
                    "nonfinite": True,
                    "value_head_status": "not_run_training_failed",
                }
                result["arms"][arm]["models"].append(rec)
                model_records[(arm, seed)] = rec
                print(f"  [{arm}] seed {seed}: missing trainer", flush=True)
                continue
            rec = {
                "arm": arm, "seed": seed, "status": "completed",
                "failure_class": "none",
                "param_count": int(params),
                "param_count_expected": int(PARAM_COUNT_EXPECTED[arm]),
                "action_bias_info": None,
                "train_seconds": float(t_train),
                "diagnostics_seconds": None,
                "value_head_seconds": None,
                "value_head_status": "not_run",
                "value_head_info": None,
                "strict_view_permission_check": None,
                "geometry": None,
                "latent_geometry": None,
                "horizons": None,
                "train_history_summary": None,
                "nonfinite": False,
            }
            result["arms"][arm]["models"].append(rec)
            model_records[(arm, seed)] = rec
            result["budget"]["models_completed"] += 1

            t_diag = time.time()
            try:
                permission = _strict_view_permission_check(model)
                geom = _geometry_record(
                    model, trainer.enc_tgt, heldout,
                    pred_samples=PRED_SAMPLES, pred_seed=PRED_SEED)
                hist_summary = v2._summarize_history(hist)
                abi = _action_bias_info(model)
                diag_nonfinite = bool(
                    _contains_nonfinite(geom)
                    or _contains_nonfinite(hist_summary)
                    or _contains_nonfinite(abi))
            except Exception as e:  # noqa: BLE001
                rec["status"] = "error"
                rec["failure_class"] = "diagnostics_error"
                rec["error"] = repr(e)
                rec["nonfinite"] = True
                rec["value_head_status"] = "not_run_diagnostics_failed"
                result["budget"]["models_completed"] -= 1
                result["budget"]["model_failure_counts"][
                    "training_error"] += 1
                print(f"  [{arm}] seed {seed}: diagnostics_error {e!r}",
                      flush=True)
                continue
            rec["strict_view_permission_check"] = permission
            rec["geometry"] = geom
            rec["train_history_summary"] = hist_summary
            rec["action_bias_info"] = abi
            rec["diagnostics_seconds"] = float(time.time() - t_diag)

            # Value head (needed for value-on-rollout G_pred and planning).
            if time.time() - t_start > args.max_seconds:
                result["budget"]["exceeded"] = True
                result["budget"]["value_head_failure_counts"][
                    "budget_exceeded"] += 1
                rec["value_head_status"] = "budget_exceeded"
                rec["nonfinite"] = True
                print(f"  [{arm}] seed {seed}: budget exceeded before value "
                      f"head", flush=True)
                continue
            t_v = time.time()
            try:
                vh, v_info = lpe.build_latent_value(
                    model, train_data, sigma=VALUE_SIGMA,
                    n_imagined=VALUE_IMAGINED,
                    max_rollout=VALUE_MAX_ROLLOUT, steps=VALUE_STEPS,
                    batch=VALUE_BATCH, lr=VALUE_LR, seed=VALUE_SEED,
                    hidden=VALUE_HIDDEN)
                t_v = time.time() - t_v
                value_heads[(arm, seed)] = vh
                rec["value_head_status"] = "completed"
                rec["value_head_seconds"] = float(t_v)
                rec["value_head_info"] = v_info
                result["budget"]["value_heads_completed"] += 1
                result["budget"]["value_head_failure_counts"]["none"] += 1
            except Exception as e:  # noqa: BLE001
                t_v = time.time() - t_v
                rec["value_head_status"] = "error"
                rec["value_head_seconds"] = float(t_v)
                rec["value_head_error"] = repr(e)
                rec["nonfinite"] = True
                result["budget"]["value_head_failure_counts"][
                    "value_head_error"] += 1
                print(f"  [{arm}] seed {seed}: value_head error {e!r} "
                      f"({t_v:.1f}s)", flush=True)
                continue

            # Value-dependent diagnostics: horizons and 1-step probes.
            t_c = time.time()
            try:
                horizons = diag.horizon_diagnostics(model, vh, heldout)
                lge = lpe.latent_geometry_diagnostics(
                    model, train_data, heldout, vh,
                    pred_samples=PRED_SAMPLES, pred_seed=PRED_SEED,
                    sigma=VALUE_SIGMA)
                rec["horizons"] = horizons
                rec["latent_geometry"] = lge
                rec["precheck_seconds"] = float(time.time() - t_c)
                rec["nonfinite"] = bool(
                    diag_nonfinite
                    or _contains_nonfinite(horizons)
                    or _contains_nonfinite(lge)
                    or _contains_nonfinite(v_info))
            except Exception as e:  # noqa: BLE001
                rec["status"] = "error"
                rec["failure_class"] = "precheck_error"
                rec["error"] = repr(e)
                rec["nonfinite"] = True
                rec["value_head_status"] = "not_run_precheck_failed"
                result["budget"]["value_heads_completed"] -= 1
                result["budget"]["value_head_failure_counts"]["none"] -= 1
                result["budget"]["value_head_failure_counts"][
                    "value_head_error"] += 1
                print(f"  [{arm}] seed {seed}: precheck_error {e!r}",
                      flush=True)
                continue

            h1 = horizons["horizon1"]
            h4 = horizons["horizon4"]
            print(
                f"  [{arm}] seed {seed}: train={t_train:.1f}s "
                f"params={params} "
                f"bias_l2={abi['total_l2']:.4f} "
                f"vh={rec['value_head_seconds']:.2f}s "
                f"perm={permission['passed']} "
                f"h1_norm={h1['pred_norm_mse']:.4f} "
                f"h4_norm={h4['pred_norm_mse']:.4f} "
                f"gap1={h1['action_swap_gap_h']:.4f} "
                f"gap4={h4['action_swap_gap_h']:.4f} "
                f"vroll1={h1['value_rollout_corr']:.4f} "
                f"vroll4={h4['value_rollout_corr']:.4f} "
                f"z_erank={geom['online_z_effective_rank']:.3f} "
                f"finite={not rec['nonfinite']}",
                flush=True)

    # Phase 2: planning only if G0 model/value-head/permission checks and
    # G_pred all pass (pre-declared gate order).
    pre_gate = _predictor_gate(result, seeds)
    models_ok_all = all(
        len(result["arms"][arm]["models"]) == len(seeds)
        and all(r.get("status") == "completed"
                for r in result["arms"][arm]["models"])
        for arm in ARMS)
    value_heads_ok_all = all(
        len(result["arms"][arm]["models"]) == len(seeds)
        and all(r.get("value_head_status") == "completed"
                for r in result["arms"][arm]["models"])
        for arm in ARMS)
    permissions_ok_all = all(
        (r.get("strict_view_permission_check") or {}).get("passed") is True
        for arm in ARMS for r in result["arms"][arm]["models"]) \
        if models_ok_all else False
    nonfinite_any = any(
        bool(r.get("nonfinite", False))
        for arm in ARMS for r in result["arms"][arm]["models"])

    planning_skip_reason = None
    if not models_ok_all:
        planning_skip_reason = "incomplete_models"
    elif not value_heads_ok_all:
        planning_skip_reason = "incomplete_value_heads"
    elif not permissions_ok_all:
        planning_skip_reason = "permission_check_failed"
    elif result["budget"]["exceeded"]:
        planning_skip_reason = "budget_exceeded_before_planning"
    elif nonfinite_any:
        planning_skip_reason = "nonfinite_model_diagnostics"
    elif not pre_gate["passed"]:
        planning_skip_reason = "predictor_gate_failed"

    if planning_skip_reason is not None:
        result["integrity"]["planning_skipped_reason"] = planning_skip_reason
        result["budget"]["planning_failure_counts"][
            "skipped_gate_failed"] += planned_runs
        print(f"skipping planning: {planning_skip_reason} "
              f"(G_pred parts={pre_gate['parts']})", flush=True)
    else:
        for arm in ARMS:
            print(f"=== arm {arm}: {ARM_LABELS[arm]} (strict value_only) ===",
                  flush=True)
            runs = result["arms"][arm]["runs"]
            for seed in seeds:
                if time.time() - t_start > args.max_seconds:
                    result["budget"]["exceeded"] = True
                    result["budget"]["planning_failure_counts"][
                        "budget_exceeded"] += 1
                    runs.append({
                        "seed": seed, "status": "error",
                        "failure_class": "budget_exceeded",
                        "error": "wall-clock budget exceeded",
                        "nonfinite": True,
                    })
                    print(f"  [{arm}] seed {seed}: skipped (budget exceeded)",
                          flush=True)
                    continue
                t0 = time.time()
                try:
                    plan = _evaluate_value_only(
                        model_objs[(arm, seed)], value_heads[(arm, seed)])
                    if not _plan_metrics_finite(plan):
                        raise FloatingPointError(
                            "non-finite planning metrics")
                except Exception as e:  # noqa: BLE001
                    t_plan = time.time() - t0
                    result["budget"]["planning_failure_counts"][
                        "evaluation_error"] += 1
                    runs.append({
                        "seed": seed, "status": "error",
                        "failure_class": "evaluation_error",
                        "error": repr(e),
                        "plan_seconds": float(t_plan),
                        "nonfinite": True,
                    })
                    print(f"  [{arm}] seed {seed}: evaluation_error {e!r} "
                          f"({t_plan:.1f}s)", flush=True)
                    continue
                t_plan = time.time() - t0
                metrics = {
                    "pellets_per_episode":
                        float(plan["pellets_per_episode"]),
                    "mean_distance_px": float(plan["mean_distance_px"]),
                }
                run = {
                    "seed": seed,
                    "status": "completed",
                    "failure_class": "none",
                    "plan_seconds": float(t_plan),
                    "metrics": metrics,
                    "per_episode_pellets": plan["per_episode_pellets"],
                    "mean_distance_per_episode":
                        plan["mean_distance_per_episode"],
                    "action_histogram": plan["action_histogram"],
                    "nonfinite": False,
                }
                runs.append(run)
                result["budget"]["completed_runs"] += 1
                result["budget"]["planning_failure_counts"]["none"] += 1
                print(
                    f"  [{arm}] seed {seed}: plan={t_plan:.1f}s "
                    f"pellets={metrics['pellets_per_episode']:.4f} "
                    f"mean_dist={metrics['mean_distance_px']:.4f}",
                    flush=True)
        for arm in ARMS:
            result["arms"][arm]["summary"] = v2._summary_numeric(
                result["arms"][arm]["runs"])

    # Lightweight per-arm numeric pre-diagnostic summaries (mean/std over
    # seeds) for the report/JSON.
    for arm in ARMS:
        ms = [r for r in result["arms"][arm]["models"]
              if r.get("status") == "completed"
              and isinstance(r.get("horizons"), dict)
              and isinstance(r.get("geometry"), dict)]
        pre = {}
        for key, getter in (
                ("h1_pred_norm_mse",
                 lambda r: r["horizons"]["horizon1"]["pred_norm_mse"]),
                ("h4_pred_norm_mse",
                 lambda r: r["horizons"]["horizon4"]["pred_norm_mse"]),
                ("h1_action_swap_gap",
                 lambda r: r["horizons"]["horizon1"]["action_swap_gap_h"]),
                ("h4_action_swap_gap",
                 lambda r: r["horizons"]["horizon4"]["action_swap_gap_h"]),
                ("h1_value_rollout_corr",
                 lambda r: r["horizons"]["horizon1"]["value_rollout_corr"]),
                ("h4_value_rollout_corr",
                 lambda r: r["horizons"]["horizon4"]["value_rollout_corr"]),
                ("online_z_effective_rank",
                 lambda r: r["geometry"]["online_z_effective_rank"]),
                ("online_h_effective_rank",
                 lambda r: r["geometry"]["online_h_effective_rank"]),
                ("online_z_centered_energy_fraction",
                 lambda r: r["geometry"][
                     "online_z_centered_energy_fraction"]),
                ("online_z_top_eigen_share",
                 lambda r: r["geometry"]["online_z_top_eigen_share"]),
                ("online_z_rms",
                 lambda r: r["geometry"]["online_z_rms"]),
                ("ema_z_effective_rank",
                 lambda r: r["geometry"]["ema_z_effective_rank"]),
                ("ema_z_centered_energy_fraction",
                 lambda r: r["geometry"][
                     "ema_z_centered_energy_fraction"]),
                ("pred_z_effective_rank",
                 lambda r: r["geometry"]["pred_z_effective_rank"]),
                ("value_imag1_corr",
                 lambda r: r["latent_geometry"]["value_imag1_corr"]),
                ("value_real_corr",
                 lambda r: r["latent_geometry"]["value_real_corr"]),
                ("action_explained_latent_variance_fraction",
                 lambda r: r["latent_geometry"][
                     "action_explained_latent_variance_fraction"]),
                ("predictor_action_to_state_variance_ratio",
                 lambda r: r["latent_geometry"][
                     "predictor_action_to_state_variance_ratio"])):
            vals = []
            for r in ms:
                try:
                    v = float(getter(r))
                except Exception:  # noqa: BLE001
                    v = float("nan")
                if np.isfinite(v):
                    vals.append(v)
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                pre[key] = {
                    "mean": float(arr.mean()),
                    "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                    "n": int(arr.size),
                }
        result["arms"][arm]["pre_summary"] = pre

    # Read-only historical integrity check after all runs.
    historical_after = _hash_historical_local()
    after_ok = _hashes_all_unchanged(historical_after)
    result["integrity"]["historical_hashes_after"] = historical_after
    result["integrity"]["historical_hashes_all_unchanged_after"] = bool(
        after_ok)
    result["integrity"]["historical_hashes_all_unchanged_before"] = True

    completed_runs = int(result["budget"]["completed_runs"])
    result["budget"]["wall_seconds"] = float(time.time() - t_start)
    result["budget"]["completion_rate"] = (
        float(completed_runs / planned_runs) if planned_runs else 0.0)
    result["budget"]["complete"] = bool(
        result["budget"]["models_completed"] == planned_models
        and result["budget"]["value_heads_completed"] == planned_models
        and completed_runs == planned_runs
        and not result["budget"]["exceeded"])

    result["decision"] = _decide(result, seeds)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(_json_clean(result), f, indent=1, allow_nan=False)
    print(f"wrote {args.out}", flush=True)

    print("\n=== action-bias residual screening summary (mean +/- std over "
          "seeds 124-126) ===", flush=True)
    for arm in ARMS:
        pre = result["arms"][arm]["pre_summary"]
        if not pre:
            print(f"[{arm}] (no completed model diagnostics)", flush=True)
            continue
        def _m(k):
            return pre.get(k, {"mean": float("nan"),
                               "std": float("nan")})
        print(
            f"[{arm}] h1_norm={_m('h1_pred_norm_mse')['mean']:.4f} "
            f"h4_norm={_m('h4_pred_norm_mse')['mean']:.4f} "
            f"gap1={_m('h1_action_swap_gap')['mean']:.4f} "
            f"gap4={_m('h4_action_swap_gap')['mean']:.4f} "
            f"vroll1={_m('h1_value_rollout_corr')['mean']:.4f} "
            f"vroll4={_m('h4_value_rollout_corr')['mean']:.4f} "
            f"z_erank={_m('online_z_effective_rank')['mean']:.3f} "
            f"ema_z_erank={_m('ema_z_effective_rank')['mean']:.3f}",
            flush=True)
    for arm in ARMS:
        summ = result["arms"][arm]["summary"]
        if not summ:
            print(f"[{arm}] (no completed planning runs)", flush=True)
            continue
        p = summ.get("pellets_per_episode", {})
        d = summ.get("mean_distance_px", {})
        print(f"[{arm}] pellets_per_episode= "
              f"{p.get('mean', float('nan')):.4f} +/- "
              f"{p.get('std', float('nan')):.4f}  "
              f"mean_distance_px= {d.get('mean', float('nan')):.4f} +/- "
              f"{d.get('std', float('nan')):.4f}", flush=True)
    print("historical hashes all unchanged after run:",
          result["integrity"]["historical_hashes_all_unchanged_after"],
          flush=True)
    print("budget:", json.dumps(result["budget"]), flush=True)
    dec = result["decision"]
    print("decision:", json.dumps({
        "verdict": dec["verdict"],
        "status": dec["status"],
        "G0_completion_and_integrity":
            dec["G0_completion_and_integrity"],
        "G_pred_predictor_and_geometry":
            dec["G_pred_predictor_and_geometry"],
        "G_plan_planning_improvement":
            dec["G_plan_planning_improvement"],
        "G_plan_evaluated": dec["G_plan_evaluated"],
        "failed_gates": dec["failed_gates"],
        "G0_parts": dec["G0_parts"],
        "G_pred_parts": dec["G_pred_parts"],
        "G_plan_parts": dec["G_plan_parts"],
        "paired_3_seed": dec["paired_3_seed"],
        "basis": dec["basis"],
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
