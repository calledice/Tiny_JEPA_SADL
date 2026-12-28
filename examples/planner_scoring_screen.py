"""Pre-declared seeds 118-120 three-arm strict-CEM scoring screening.

Screening only (NOT the formal pre-registered test).  The protocol
(experiments/planner_scoring_screen/protocol.md) and all go/no-go criteria
were written and committed before this script was run.  This script
implements them verbatim and records the protocol/script sha256.

Three paired scoring arms on the same base models (v7 rollout config:
``pred_residual=True, rollout_steps=4``; no action_swap/SADL), fresh
training seeds 118, 119, 120:

  * ``value_only`` (A): ``sum_{t=1..H} V(z_t)`` (existing strict V-only CEM)
  * ``reward_only`` (B): ``sum_{t=0..H-1} R(z_t, a_t)`` with corrected
    pre-action indexing (``z_0 = enc(frame)``; ``z_{t+1}=pred(z_t, a_t)``)
  * ``reward_plus_value`` (C): ``sum_{t=0..H-1} R(z_t, a_t)
    + 1.0 * sum_{t=1..H} V(z_t)`` (fixed beta=1.0, gamma=1.0; no sweep)

Every arm runs through the strict planning view, which exposes only
``encode``, ``nets["pred"]`` and ``nets["reward"]``; forbidden heads,
``model.plan``, simulator state and perceptors raise ``PermissionError``.

Gates (verbatim from the protocol):

  G0: 3/3 base models + 9/9 planning runs complete, no error/NaN/timeout;
      historical sha256 unchanged before/after; strict-view permission
      self-check passes; protocol/script sha256 recorded.
  G_pre: on the held-out 1024 real transitions (pred_seed=777), for each of
      the 3 trained models, pre-action ``[enc(frame_t), one_hot(a_t)]`` vs
      true ``shaped`` reward: Pearson ``corr > 0`` and rank-based eat/non-eat
      ``AUC > 0.5``.  If G_pre fails, planning controls are NOT run.
  G_main (C vs A, paired same model/seed, primary ``pellets/episode``):
      3/3 seeds ``pellets(C) > pellets(A)``;
      mean paired diff ``mean[pellets(C) - pellets(A)] >= 0.25``;
      candidate mean ``mean[pellets(C)] >= 0.75``;
      ``mean[pellets(C)] >= mean[pellets(B)]``.

GO iff G0 and G_pre and G_main all pass; otherwise NO_GO.  No formal seeds
0-9 are ever run by this script.  No beta/horizon/threshold tuning is done.

Run (pure numpy)::

    /c/ProgramData/miniforge3/python examples/planner_scoring_screen.py \
        --out experiments/planner_scoring_screen/screening.json \
        2>&1 | tee experiments/planner_scoring_screen/screening.log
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
import sadl_v2_compare as v2  # noqa: E402
import sadl_v7_screen as v7  # noqa: E402
from tiny_jepa._orby import collect_episodes  # noqa: E402
from tiny_jepa.model import one_hot  # noqa: E402
from tiny_jepa.planning_latent import plan_latent_cem  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

PROTOCOL_REL = "experiments/planner_scoring_screen/protocol.md"
SCRIPT_REL = "examples/planner_scoring_screen.py"
SEEDS = [118, 119, 120]
SCORING_ARMS = ("value_only", "reward_only", "reward_plus_value")
ARM_LABELS = {
    "value_only": "A_value_only",
    "reward_only": "B_reward_only",
    "reward_plus_value": "C_reward_plus_value",
}

# Fixed base model / data / evaluation constants (identical to v7 rollout and
# the diagnostic report §4.2; never tuned here).
BASE_TRAIN_KWARGS = {"pred_residual": True, "rollout_steps": 4}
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
BETA = 1.0
MAX_SECONDS_DEFAULT = 900.0

# Pre-registered gate thresholds (protocol §4; never tuned after results).
PRE_CORR_MIN = 0.0
PRE_AUC_MIN = 0.5
MAIN_STRICT_SEEDS_MIN = 3
MAIN_MEAN_DIFF_MIN = 0.25
MAIN_PLAN_FLOOR = 0.75
STRICT_EPS = 1e-12

# Read-only frozen historical files: v7's 23 protected files, the 7 frozen
# v7 artifacts/scripts, and the 6 immutable diagnostic artifacts/scripts
# (36 entries total).  Never modified by this screening.
HISTORICAL_HASHES = dict(v7.HISTORICAL_HASHES)
HISTORICAL_HASHES.update({
    "experiments/sadl_trial_v7/screening.json":
        "458e66552cef7c2292d5d2c8b17ed7d5257e5d3d023c0252d1815c358e5c2c9f",
    "experiments/sadl_trial_v7/screening_protocol.md":
        "b985eb8c2e509d07f3395816c1999c6823900cffe8852fe3a1996d94eb983efb",
    "experiments/sadl_trial_v7/screening.log":
        "ed7248847bdde1cfac95b428f0c69fa11104f9df610793589626aa3526b92b15",
    "experiments/sadl_trial_v7/report.md":
        "ebdef8be01adfc7951047bda9c198e874acf8941e368ebb78dd9d19df10d5d37",
    "experiments/sadl_trial_v7/gap_calibration_v6.json":
        "04f2b7372e4ab298bfb2ae8f83400dcdedd552f56188bd4774ebe81218c7beae",
    "examples/sadl_v7_screen.py":
        "70e7881ff159b16fc094fe6ba30a77ab3e6aa75159888e056ff21651c599385b",
    "examples/sadl_v7_calibrate.py":
        "17922985e58c948939c2c8cfb7fa391478823633e8acb2ac66eabfa25fa5425b",
    "experiments/sadl_bottleneck_diag/protocol.md":
        "0dd7e78b507b8c3bbfa6cf185615f0c03e09fdd0bbe42ab211b7235183218d1d",
    "examples/sadl_bottleneck_diag.py":
        "10075261d6f9b69f6aed12b01d35f211749c4ceca398a2095bc25425690b91a5",
    "experiments/sadl_bottleneck_diag/diagnostics.json":
        "fe22332f1a896970ec1f06d98c82ed7b38bfcb2be4cb03bb1cfa149b3f8a8a6e",
    "experiments/sadl_bottleneck_diag/diagnostics.log":
        "a351d18edfddaf7ff816a24b4aa2208aeda05b7579ae84481315fb78a5ab1b14",
    "experiments/sadl_bottleneck_diag/report.md":
        "5608bace4699a520d438475828971440bc7e24c438a684aefdb909c286383f4d",
    "tests/test_sadl_bottleneck_diag.py":
        "7f397475ac7f10054b9bb9b066064dcecc3d8dc3e7508b3d0bb48b43a9bdc4a3",
})

FORMAL_FOLLOW_UP_PLAN = {
    "status": "conditional pre-registration proposal only; NOT run in this "
              "screening; requires @小秘 verification and a separate frozen "
              "protocol/script before any execution",
    "seeds": list(range(10)),
    "base_model_config": BASE_TRAIN_KWARGS,
    "arms": list(SCORING_ARMS),
    "planned_models": 10,
    "planned_planning_runs": 30,
    "primary_comparison": "C reward_plus_value vs A value_only, paired on "
                          "the same base model/seed",
    "secondary_control": "B reward_only (paired control; report mean and "
                         "per-seed pellets)",
    "formal_criteria": {
        "strictly_better_seeds_min": 8,
        "of_seeds": 10,
        "paired_sign_flip_p": "< 0.05 (exact one-sided)",
        "mean_paired_difference": "> 0",
        "candidate_mean_pellets_per_episode_min": 0.75,
    },
    "budget_estimate_rule": "measure screening per-seed wall time, multiply "
                            "by 10, multiply by 2 safety factor, round up "
                            "to a 300-second multiple, floor 900 seconds; "
                            "freeze concrete max_seconds in the formal "
                            "protocol before running seeds 0-9",
}


# ---------------------------------------------------------------------------
# Small numeric / serialization helpers
# ---------------------------------------------------------------------------

def _safe_float(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _is_finite_num(x):
    return (isinstance(x, (int, float, np.integer, np.floating))
            and not isinstance(x, (bool, np.bool_))
            and bool(np.isfinite(float(x))))


def _contains_nonfinite(obj):
    if isinstance(obj, dict):
        return any(_contains_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_nonfinite(v) for v in obj)
    if isinstance(obj, (float, np.floating)):
        return not bool(np.isfinite(float(obj)))
    if isinstance(obj, np.ndarray):
        return not bool(np.all(np.isfinite(obj)))
    return False


def _json_clean(obj):
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _safe_float(obj)
    return obj


def _corr(x, y):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 2:
        return float("nan")
    if np.std(x) <= 0.0 or np.std(y) <= 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _auc_binary(scores, labels):
    """Rank-based ROC AUC for binary labels (ties count 0.5)."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).ravel() > 0.5
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same length")
    pos = scores[labels]
    neg = scores[~labels]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    wins = float(np.count_nonzero(diff > 0.0))
    ties = float(np.count_nonzero(diff == 0.0))
    return (wins + 0.5 * ties) / float(pos.size * neg.size)


def _hash_historical():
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
# Permission, reward-head precheck, and paired planning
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
    """Runtime G0 self-check of the strict planning view."""
    checks = {}
    errors = []
    try:
        frame = np.zeros((32, 32), dtype=np.float32)
        width = int(model.latent_dim) + int(model.n_actions)
        x = np.zeros((2, width), dtype=np.float32)
        view = lpe._PlanningModelView(model, allow_reward=True)
        checks["allows_encode"] = bool(
            np.array_equal(view.encode(frame), model.encode(frame)))
        checks["allows_pred"] = bool(
            view.nets["pred"].forward(x).shape == (2, int(model.latent_dim)))
        checks["allows_reward"] = bool(
            view.nets["reward"].forward(x).shape == (2, 1))

        forbidden_heads = ("pellet", "agenth", "dec", "enc")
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

        view_no_reward = lpe._PlanningModelView(model, allow_reward=False)
        checks["allows_pred_when_reward_disabled"] = bool(
            view_no_reward.nets["pred"].forward(x).shape
            == (2, int(model.latent_dim)))
        checks["forbids_reward_when_disabled"] = _raises_permission_error(
            lambda: view_no_reward.nets["reward"])
    except Exception as e:  # noqa: BLE001 - record failed permission check
        errors.append(repr(e))
    passed = bool(checks and all(checks.values()) and not errors)
    return {"passed": passed, "checks": checks, "errors": errors}


def _reward_head_precheck(model, heldout, pred_samples=PRED_SAMPLES,
                          pred_seed=PRED_SEED):
    """Held-out G_pre signal check for the model's reward head.

    Same fixed transition draw as the diagnostic/v7 ``pred_seed=777``:
    ``default_rng(777)`` draws ``pred_samples`` episode indices then
    ``pred_samples`` step indices; input is pre-action
    ``[enc(frame_t), one_hot(a_t)]``; target is true ``shaped`` reward.
    """
    rng = np.random.default_rng(pred_seed)
    n_ep, ep_len = heldout["actions"].shape
    ep_idx = rng.integers(n_ep, size=pred_samples)
    t_idx = rng.integers(ep_len, size=pred_samples)
    frames = heldout["frames"][ep_idx, t_idx]
    actions = heldout["actions"][ep_idx, t_idx]
    targets = np.asarray(
        heldout["shaped"][ep_idx, t_idx], dtype=np.float64).ravel()
    z = model.encode_batch(frames)
    x = np.concatenate([
        np.asarray(z, dtype=np.float32),
        one_hot(actions, int(model.n_actions)).astype(np.float32),
    ], axis=1)
    r_hat = np.asarray(
        model.nets["reward"].forward(x), dtype=np.float64).ravel()
    finite_pred = bool(r_hat.size == pred_samples and
                       np.all(np.isfinite(r_hat)))
    corr = _corr(r_hat, targets)
    auc = _auc_binary(r_hat, targets > 0.5)
    mse = float(np.mean((r_hat - targets) ** 2)) \
        if r_hat.shape == targets.shape and r_hat.size else float("nan")
    var = float(np.var(targets)) if targets.size else float("nan")
    r2 = float(1.0 - mse / var) if var > 0.0 else float("nan")
    eat = targets > 0.5
    out = {
        "n": int(pred_samples),
        "n_eat": int(eat.sum()),
        "n_non_eat": int((~eat).sum()),
        "corr": _safe_float(corr),
        "auc": _safe_float(auc),
        "mse": _safe_float(mse),
        "r2": _safe_float(r2),
        "mean_pred_eat": _safe_float(r_hat[eat].mean())
        if eat.any() else None,
        "mean_pred_non_eat": _safe_float(r_hat[~eat].mean())
        if (~eat).any() else None,
        "target_mean": _safe_float(targets.mean()) if targets.size else None,
        "pred_mean": _safe_float(r_hat.mean()) if r_hat.size else None,
        "finite": bool(
            finite_pred and _is_finite_num(corr) and _is_finite_num(auc)
            and _is_finite_num(mse) and _is_finite_num(r2)),
    }
    return out


def _precheck_gate(models, seeds):
    """G_pre: all 3 models must show finite corr > 0 and AUC > 0.5."""
    seeds = [int(s) for s in seeds]
    models = list(models or [])
    by_seed = {int(m.get("seed", -1)): m for m in models if "seed" in m}
    aligned = (
        [int(m.get("seed", -1)) for m in models] == seeds
        and len(models) == len(seeds))
    corr_vals, auc_vals, present = [], [], []
    for seed in seeds:
        m = by_seed.get(seed) or {}
        pc = m.get("reward_precheck") if isinstance(m, dict) else None
        ok = bool(m.get("status") == "completed" and isinstance(pc, dict))
        present.append(ok)
        corr_vals.append(pc.get("corr") if isinstance(pc, dict) else None)
        auc_vals.append(pc.get("auc") if isinstance(pc, dict) else None)
    parts = {
        "models_aligned_and_precheck_present_3of3": bool(
            aligned and all(present)),
        "corr_finite_and_gt_0_3of3": bool(
            all(_is_finite_num(c) and float(c) > PRE_CORR_MIN
                for c in corr_vals)),
        "auc_finite_and_gt_0_5_3of3": bool(
            all(_is_finite_num(a) and float(a) > PRE_AUC_MIN
                for a in auc_vals)),
    }
    return {
        "passed": bool(all(parts.values())),
        "parts": parts,
        "seeds": seeds,
        "corr": [None if c is None else _safe_float(c) for c in corr_vals],
        "auc": [None if a is None else _safe_float(a) for a in auc_vals],
        "thresholds": {
            "corr_gt": PRE_CORR_MIN,
            "auc_gt": PRE_AUC_MIN,
        },
    }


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


def _evaluate_arm(model, value_head, arm, plan_episodes=PLAN_EPISODES,
                  plan_ep_len=PLAN_EP_LEN, plan_seed=PLAN_SEED):
    """Evaluate one pre-declared scoring arm on one paired base model."""
    if arm not in SCORING_ARMS:
        raise ValueError(f"unknown scoring arm {arm!r}")
    # Strict view: encode + nets['pred'] + nets['reward'] only.  The
    # value_only arm does not call the reward head.
    view = lpe._PlanningModelView(model, allow_reward=True)

    def make_action(ep_i):
        def fn(frame, step):
            common = dict(
                horizon=PLAN_HORIZON, n_samples=PLAN_SAMPLES,
                n_elite=PLAN_ELITE, n_iters=PLAN_ITERS,
                gamma=PLAN_GAMMA,
                seed=lpe._decision_seed(plan_seed, ep_i, step))
            if arm == "value_only":
                return plan_latent_cem(
                    view, frame, value_head=value_head,
                    value_score_mode="sum", **common)
            if arm == "reward_only":
                return plan_latent_cem(
                    view, frame, use_reward_head=True,
                    reward_score_mode="sum", **common)
            return plan_latent_cem(
                view, frame, value_head=value_head, use_reward_head=True,
                reward_value_weight=BETA, value_score_mode="sum",
                reward_score_mode="sum", **common)
        return fn

    return lpe.evaluate_policy(
        make_action, plan_episodes, plan_ep_len, plan_seed)


# ---------------------------------------------------------------------------
# Pre-declared decision logic
# ---------------------------------------------------------------------------

def _decide(result, seeds):
    """Apply the pre-declared G0 / G_pre / G_main criteria verbatim."""
    seeds = [int(s) for s in seeds]
    models = list(result.get("models", []) or [])
    budget = result.get("budget", {}) or {}
    arms_obj = result.get("arms", {}) or {}
    integrity = result.get("integrity", {}) or {}

    models_aligned = [int(m.get("seed", -1)) for m in models] == seeds
    models_completed = sum(
        1 for m in models if m.get("status") == "completed")
    models_complete_3 = bool(
        models_aligned and len(models) == len(seeds)
        and models_completed == len(seeds) and len(seeds) == 3)
    pre_gate = _precheck_gate(models, seeds)
    g_pre = bool(pre_gate["passed"])

    permissions = [
        (m.get("strict_view_permission_check") or {}) for m in models]
    permissions_ok = bool(
        models_complete_3 and len(permissions) == 3
        and all(p.get("passed") is True for p in permissions))
    value_heads_ok = bool(
        models_complete_3
        and all(m.get("value_head_status") == "completed" for m in models))

    hashes_before = integrity.get("historical_hashes_before") or {}
    hashes_after = integrity.get("historical_hashes_after") or {}
    hashes_before_ok = _hashes_all_unchanged(hashes_before)
    hashes_after_ok = _hashes_all_unchanged(hashes_after)
    protocol_script_recorded = bool(
        result.get("protocol_sha256") and result.get("script_sha256"))

    model_nonfinite = any(
        bool(m.get("nonfinite", False)) for m in models)
    model_errors = any(
        m.get("status") != "completed" for m in models)

    arm_runs = {}
    planning_aligned = True
    planning_errors = False
    planning_nonfinite = False
    completed_planning = 0
    runs_by_arm_seed = {}
    for arm in SCORING_ARMS:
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
    arm_runs = runs_by_arm_seed
    planned_runs = len(SCORING_ARMS) * len(seeds)
    planning_complete_9 = bool(
        planning_aligned and completed_planning == planned_runs
        and planned_runs == 9 and not budget.get("exceeded", False)
        and budget.get("completed_runs") == planned_runs)
    planning_ok = bool(planning_complete_9 and value_heads_ok)
    no_errors = bool(
        models_complete_3 and not model_errors
        and permissions_ok and value_heads_ok and not planning_errors)
    no_nonfinite = bool(
        models_complete_3 and not model_nonfinite
        and not planning_nonfinite)

    # G0 parts
    g0_parts = {
        "models_completed_3of3": bool(
            models_complete_3
            and budget.get("models_completed", models_completed) == 3),
        "planning_completed_9of9": bool(
            planning_ok and budget.get("completed_runs") == 9),
        "value_heads_completed_3of3": bool(value_heads_ok),
        "no_errors": no_errors,
        "no_nonfinite": no_nonfinite,
        "historical_hashes_unchanged_before": hashes_before_ok,
        "historical_hashes_unchanged_after": hashes_after_ok,
        "strict_view_permission_check_passed": permissions_ok,
        "protocol_and_script_sha256_recorded": protocol_script_recorded,
    }
    g0 = bool(all(g0_parts.values()))

    # G_pre parts
    g_pre_parts = dict(pre_gate["parts"])

    # G_main parts (computed only when all 9 planning runs are complete)
    paired = {
        "seeds": seeds,
        "pellets_A_value_only": [],
        "pellets_B_reward_only": [],
        "pellets_C_reward_plus_value": [],
        "diffs_C_minus_A": [],
    }
    g_main_parts = {
        "candidate_strictly_gt_baseline_3of3": False,
        "mean_paired_diff_ge_0_25": False,
        "candidate_mean_ge_0_75": False,
        "candidate_mean_ge_reward_only_mean": False,
    }
    g_main = False
    g_main_evaluated = False
    main_error = None
    if planning_complete_9:
        try:
            vals = {}
            for arm in SCORING_ARMS:
                vals[arm] = [
                    float(runs_by_arm_seed[arm][s]["metrics"]
                          ["pellets_per_episode"])
                    for s in seeds]
            pA, pB, pC = (vals["value_only"], vals["reward_only"],
                          vals["reward_plus_value"])
            diffs = [c - a for c, a in zip(pC, pA)]
            n_strict = int(sum(1 for d in diffs if d > STRICT_EPS))
            mean_A = float(np.mean(pA))
            mean_B = float(np.mean(pB))
            mean_C = float(np.mean(pC))
            mean_diff = float(np.mean(diffs))
            g_main_parts = {
                "candidate_strictly_gt_baseline_3of3": bool(
                    n_strict == MAIN_STRICT_SEEDS_MIN),
                "mean_paired_diff_ge_0_25": bool(
                    mean_diff >= MAIN_MEAN_DIFF_MIN - STRICT_EPS),
                "candidate_mean_ge_0_75": bool(
                    mean_C >= MAIN_PLAN_FLOOR - STRICT_EPS),
                "candidate_mean_ge_reward_only_mean": bool(
                    mean_C >= mean_B - STRICT_EPS),
            }
            paired.update({
                "pellets_A_value_only": pA,
                "pellets_B_reward_only": pB,
                "pellets_C_reward_plus_value": pC,
                "diffs_C_minus_A": diffs,
                "n_seeds_C_strictly_gt_A": n_strict,
                "mean_A_value_only": mean_A,
                "mean_B_reward_only": mean_B,
                "mean_C_reward_plus_value": mean_C,
                "mean_paired_diff_C_minus_A": mean_diff,
            })
            g_main_evaluated = True
            g_main = bool(all(g_main_parts.values()))
        except Exception as e:  # noqa: BLE001 - incomplete/malformed results
            main_error = repr(e)
            g_main = False
    paired["evaluated"] = bool(g_main_evaluated)
    if main_error is not None:
        paired["error"] = main_error
    paired["reward_precheck"] = {
        "corr": pre_gate["corr"],
        "auc": pre_gate["auc"],
        "passed": bool(g_pre),
    }

    # Status and basis.
    if not models_complete_3:
        status = "incomplete_models"
    elif not permissions_ok:
        status = "permission_failed"
    elif not (hashes_before_ok and hashes_after_ok):
        status = "integrity_failed"
    elif not g_pre:
        status = "precheck_failed"
    elif budget.get("exceeded", False):
        status = "budget_exceeded"
    elif not g0:
        status = "incomplete_planning"
    elif not g_main:
        status = "main_gate_failed"
    else:
        status = "complete"
    go = bool(g0 and g_pre and g_main)
    failed_gates = []
    if not g0:
        failed_gates.append("G0")
    if not g_pre:
        failed_gates.append("G_pre")
    if not g_main:
        failed_gates.append("G_main")
    if go:
        basis = (
            "all pre-declared gates passed (G0, G_pre, G_main): screening "
            "GO; stop at screening GO and provide a separate formal 10-seed "
            "pre-registration proposal for @小秘 verification; formal seeds "
            "0-9 were NOT run")
    elif status == "precheck_failed":
        basis = (
            "G_pre failed: reward-head held-out precheck did not pass "
            "corr > 0 and AUC > 0.5 on 3/3 models; planning controls were "
            "NOT run per protocol; NO_GO; do not expand to formal seeds or "
            "tune beta/horizon/thresholds")
    elif status == "permission_failed":
        basis = (
            "G0 failed: strict-view permission self-check did not pass; "
            "planning controls were NOT run; NO_GO")
    elif status == "integrity_failed":
        basis = (
            "G0 failed: historical sha256 integrity check changed; NO_GO")
    elif status == "incomplete_models":
        basis = (
            "G0 incomplete: not all 3 base models completed; NO_GO")
    elif status == "budget_exceeded":
        basis = (
            "G0 failed: wall-clock budget exceeded; NO_GO; do not select a "
            "subset of completed runs")
    elif status == "incomplete_planning":
        basis = (
            "G0 incomplete/failed: 9/9 planning runs or value heads did not "
            "all complete cleanly; NO_GO")
    elif status == "main_gate_failed":
        basis = (
            "G_main failed: candidate reward_plus_value did not satisfy the "
            "pre-declared paired improvement/floor/non-inferiority criteria "
            "against value_only and reward_only; NO_GO; do not tune and do "
            "not expand to formal seeds")
    else:
        basis = "NO_GO: one or more pre-declared gates failed"

    return {
        "verdict": "GO" if go else "NO_GO",
        "status": status,
        "screening_only": True,
        "formal_seeds_0_9_run": False,
        "failed_gates": failed_gates,
        "G0_completion_and_integrity": g0,
        "G_pre_reward_head_signal": g_pre,
        "G_main_scoring_improvement": g_main,
        "G0_parts": g0_parts,
        "G_pre_parts": g_pre_parts,
        "G_main_parts": g_main_parts,
        "paired_3_seed": paired,
        "thresholds": {
            "pre_corr_gt": PRE_CORR_MIN,
            "pre_auc_gt": PRE_AUC_MIN,
            "main_strictly_better_seeds_min": MAIN_STRICT_SEEDS_MIN,
            "main_mean_paired_diff_min": MAIN_MEAN_DIFF_MIN,
            "main_candidate_mean_min": MAIN_PLAN_FLOOR,
            "main_candidate_mean_vs_reward_only": ">=",
            "beta": BETA,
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
        default="experiments/planner_scoring_screen/screening.json")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seeds", default="118,119,120")
    parser.add_argument(
        "--max-seconds", type=float, default=MAX_SECONDS_DEFAULT)
    args = parser.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if seeds != SEEDS:
        raise ValueError(
            "pre-declared scoring screening requires seeds 118,119,120 "
            "in order")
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

    historical_before = _hash_historical()
    if not _hashes_all_unchanged(historical_before):
        bad = [rel for rel, h in historical_before.items()
               if not h.get("unchanged")]
        raise SystemExit(
            "historical sha256 mismatch before run; refusing to run: "
            + ", ".join(bad))

    result = {
        "experiment": "Pre-declared seeds 118-120 three-arm strict-CEM "
                      "scoring screening (screening only, NOT formal)",
        "screening_only": True,
        "formal_results": False,
        "note": "Screening only on fresh seeds 118-120; no formal seeds 0-9 "
                "are run; no SADL arm/weight/site is added; beta/horizon/"
                "thresholds are fixed and not swept.  Historical frozen "
                "files are read-only and hashed before/after.",
        "protocol_file": PROTOCOL_REL,
        "protocol_sha256": protocol_sha,
        "script_file": SCRIPT_REL,
        "script_sha256": script_sha,
        "config": {
            "seeds": seeds,
            "arm_labels": ARM_LABELS,
            "scoring_arms": {
                "value_only": {
                    "label": "A",
                    "score": "sum_{t=1..H} V(z_t)",
                    "value_score_mode": "sum",
                    "uses_reward_head": False,
                },
                "reward_only": {
                    "label": "B",
                    "score": "sum_{t=0..H-1} R(z_t, a_t) (pre-action)",
                    "reward_score_mode": "sum",
                    "uses_reward_head": True,
                    "beta": 0.0,
                },
                "reward_plus_value": {
                    "label": "C",
                    "score": "sum_{t=0..H-1} R(z_t, a_t) + beta * "
                             "sum_{t=1..H} V(z_t)",
                    "reward_value_weight": BETA,
                    "gamma": PLAN_GAMMA,
                    "value_score_mode": "sum",
                    "reward_score_mode": "sum",
                    "uses_reward_head": True,
                },
            },
            "strict_view": "lpe._PlanningModelView(allow_reward=True) for "
                           "all arms; only encode, nets['pred'], "
                           "nets['reward'] are reachable; forbidden heads, "
                           "plan, simulator state/perceptors raise "
                           "PermissionError",
            "base_model_train_kwargs": BASE_TRAIN_KWARGS,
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
            "reward_head_precheck": {
                "pred_samples": PRED_SAMPLES,
                "pred_seed": PRED_SEED,
                "draw": "default_rng(777): episode integers(n_ep, size=1024)"
                        " then step integers(ep_len, size=1024)",
                "input": "pre-action [enc(frame_t), one_hot(a_t)]",
                "target": "true shaped reward from held-out episodes",
                "corr": "Pearson correlation with shaped reward",
                "auc": "rank-based ROC AUC for shaped > 0.5 (eats vs "
                       "non-eats; ties count 0.5)",
                "gate": "for each of the 3 models: corr > 0 and AUC > 0.5",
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
                "horizon": PLAN_HORIZON,
                "n_samples": PLAN_SAMPLES,
                "n_elite": PLAN_ELITE,
                "n_iters": PLAN_ITERS,
                "gamma": PLAN_GAMMA,
                "value_score_mode": "sum",
                "reward_score_mode": "sum",
                "candidate_rollouts_per_decision": PLAN_SAMPLES * PLAN_ITERS,
                "action_budget": PLAN_EPISODES * PLAN_EP_LEN,
                "uses_forbidden_shortcuts": False,
            },
            "budget": {
                "max_seconds": float(args.max_seconds),
                "planned_models": len(seeds),
                "planned_planning_runs": len(SCORING_ARMS) * len(seeds),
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
            "models_planned": len(seeds),
            "models_completed": 0,
            "planned_runs": len(SCORING_ARMS) * len(seeds),
            "completed_runs": 0,
            "completion_rate": 0.0,
            "complete": False,
            "model_failure_counts": {
                "none": 0, "training_error": 0, "budget_exceeded": 0},
            "planning_failure_counts": {
                "none": 0, "evaluation_error": 0, "budget_exceeded": 0,
                "skipped_gate_failed": 0, "skipped_precheck_failed": 0},
        },
        "models": [],
        "arms": {
            arm: {
                "label": ARM_LABELS[arm],
                "definition": {
                    "value_only": "value_head sum V(z_1..z_H)",
                    "reward_only": "reward head sum_{t=0..H-1} R(z_t,a_t) "
                                   "with pre-action z_t",
                    "reward_plus_value": "reward sum + 1.0 * value sum "
                                         "(pre-action z_t; beta=1.0; "
                                         "gamma=1.0)",
                }[arm],
                "runs": [],
                "summary": {},
            }
            for arm in SCORING_ARMS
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
    model_records = {}
    # Phase 1: train the 3 base models, permission self-check, G_pre precheck.
    for seed in seeds:
        if time.time() - t_start > args.max_seconds:
            result["budget"]["exceeded"] = True
            result["budget"]["model_failure_counts"]["budget_exceeded"] += 1
            rec = {
                "seed": seed,
                "status": "error",
                "failure_class": "budget_exceeded",
                "error": "wall-clock budget exceeded before training",
                "nonfinite": True,
            }
            result["models"].append(rec)
            model_records[seed] = rec
            print(f"=== model seed {seed}: budget exceeded before training "
                  f"===", flush=True)
            continue

        print(f"=== training base model seed {seed}: "
              f"{BASE_TRAIN_KWARGS} ===", flush=True)
        t0 = time.time()
        hist = []
        try:
            model = train_on_data(
                train_data["frames"], train_data["actions"],
                train_data["shaped"],
                pellet_xy=train_data["pellet"],
                agent_xy=train_data["agentxy"],
                steps=STEPS, batch=BATCH, seed=seed,
                log_every=0, sigreg_m=SIGREG_M, history=hist,
                **BASE_TRAIN_KWARGS)
        except Exception as e:  # noqa: BLE001 - record failure class
            t_train = time.time() - t0
            result["budget"]["model_failure_counts"]["training_error"] += 1
            rec = {
                "seed": seed,
                "status": "error",
                "failure_class": "training_error",
                "error": repr(e),
                "train_seconds": t_train,
                "nonfinite": True,
                "value_head_status": "not_run_training_failed",
            }
            result["models"].append(rec)
            model_records[seed] = rec
            print(f"  model seed {seed}: training_error {e!r} "
                  f"({t_train:.1f}s)", flush=True)
            continue
        t_train = time.time() - t0
        params = v2._param_count(model)
        model_objs[seed] = model

        t_p = time.time()
        permission = _strict_view_permission_check(model)
        t_permission = time.time() - t_p

        t_c = time.time()
        precheck = _reward_head_precheck(model, heldout)
        t_precheck = time.time() - t_c

        hist_summary = v2._summarize_history(hist)
        history_nonfinite = _contains_nonfinite(hist_summary)
        nonfinite = bool((not precheck.get("finite", False))
                         or history_nonfinite)
        rec = {
            "seed": seed,
            "status": "completed",
            "failure_class": "none",
            "param_count": int(params),
            "train_seconds": float(t_train),
            "permission_check_seconds": float(t_permission),
            "precheck_seconds": float(t_precheck),
            "value_head_seconds": None,
            "value_head_status": "not_run",
            "value_head_info": None,
            "reward_precheck": precheck,
            "strict_view_permission_check": permission,
            "train_history_summary": hist_summary,
            "nonfinite": nonfinite,
        }
        result["models"].append(rec)
        model_records[seed] = rec
        result["budget"]["models_completed"] += 1
        result["budget"]["model_failure_counts"]["none"] += 1
        print(
            f"  model seed {seed}: train={t_train:.1f}s "
            f"perm={permission['passed']} "
            f"precheck corr={precheck['corr']} auc={precheck['auc']} "
            f"finite={precheck['finite']}",
            flush=True)

    pre_gate = _precheck_gate(result["models"], seeds)
    permissions_ok = bool(
        len(result["models"]) == len(seeds)
        and all(m.get("status") == "completed"
                and (m.get("strict_view_permission_check") or {}).get(
                    "passed") is True for m in result["models"]))
    models_ok = bool(
        [int(m.get("seed", -1)) for m in result["models"]] == seeds
        and all(m.get("status") == "completed" for m in result["models"]))

    # Value heads are built only when model training, permission self-check
    # and G_pre all pass; if G_pre fails no planning controls are run.
    value_heads = {}
    value_heads_ok = False
    if models_ok and permissions_ok and pre_gate["passed"]:
        value_heads_ok = True
        for seed in seeds:
            if time.time() - t_start > args.max_seconds:
                result["budget"]["exceeded"] = True
                rec = model_records[seed]
                rec["value_head_status"] = "budget_exceeded"
                rec["nonfinite"] = True
                value_heads_ok = False
                print(f"  model seed {seed}: budget exceeded before value "
                      f"head", flush=True)
                break
            model = model_objs[seed]
            rec = model_records[seed]
            t0 = time.time()
            try:
                value_head, v_info = lpe.build_latent_value(
                    model, train_data, sigma=VALUE_SIGMA,
                    n_imagined=VALUE_IMAGINED,
                    max_rollout=VALUE_MAX_ROLLOUT,
                    steps=VALUE_STEPS, batch=VALUE_BATCH, lr=VALUE_LR,
                    seed=VALUE_SEED, hidden=VALUE_HIDDEN)
            except Exception as e:  # noqa: BLE001
                t_v = time.time() - t0
                rec["value_head_status"] = "error"
                rec["value_head_seconds"] = float(t_v)
                rec["value_head_error"] = repr(e)
                rec["nonfinite"] = True
                value_heads_ok = False
                print(f"  model seed {seed}: value_head error {e!r} "
                      f"({t_v:.1f}s)", flush=True)
                break
            t_v = time.time() - t0
            value_heads[seed] = value_head
            rec["value_head_seconds"] = float(t_v)
            rec["value_head_status"] = "completed"
            rec["value_head_info"] = v_info
            print(f"  model seed {seed}: value_head={t_v:.1f}s "
                  f"n_real={v_info.get('n_real_latents')} "
                  f"n_imagined={v_info.get('n_imagined_latents')} "
                  f"final_mse={v_info.get('final_mse')}", flush=True)
    elif not models_ok:
        reason = "incomplete_models"
        result["integrity"]["planning_skipped_reason"] = reason
        result["budget"]["planning_failure_counts"]["skipped_gate_failed"] += \
            len(SCORING_ARMS) * len(seeds)
        print(f"skipping value heads/planning: {reason}", flush=True)
    elif not permissions_ok:
        reason = "permission_check_failed"
        result["integrity"]["planning_skipped_reason"] = reason
        result["budget"]["planning_failure_counts"]["skipped_gate_failed"] += \
            len(SCORING_ARMS) * len(seeds)
        print(f"skipping value heads/planning: {reason}", flush=True)
    else:
        reason = "precheck_failed"
        result["integrity"]["planning_skipped_reason"] = reason
        result["budget"]["planning_failure_counts"][
            "skipped_precheck_failed"] += len(SCORING_ARMS) * len(seeds)
        print(f"skipping value heads/planning: G_pre failed "
              f"(parts={pre_gate['parts']})", flush=True)

    # Phase 2: three paired scoring arms on the same model per seed.
    if models_ok and permissions_ok and pre_gate["passed"] and value_heads_ok:
        for arm in SCORING_ARMS:
            print(f"=== arm {arm}: {ARM_LABELS[arm]} ===", flush=True)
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
                    plan = _evaluate_arm(
                        model_objs[seed], value_heads[seed], arm)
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
        for arm in SCORING_ARMS:
            result["arms"][arm]["summary"] = v2._summary_numeric(
                result["arms"][arm]["runs"])
    elif value_heads_ok is False and models_ok and permissions_ok \
            and pre_gate["passed"]:
        # Value-head failure/error or budget stop after G_pre passed.
        if result["budget"]["exceeded"]:
            reason = "budget_exceeded_before_planning"
        else:
            reason = "value_head_failed"
        result["integrity"]["planning_skipped_reason"] = reason
        result["budget"]["planning_failure_counts"]["skipped_gate_failed"] += \
            len(SCORING_ARMS) * len(seeds)
        print(f"skipping planning: {reason}", flush=True)

    # Read-only historical integrity check after all runs.
    historical_after = _hash_historical()
    after_ok = _hashes_all_unchanged(historical_after)
    result["integrity"]["historical_hashes_after"] = historical_after
    result["integrity"]["historical_hashes_all_unchanged_after"] = bool(
        after_ok)
    result["integrity"]["historical_hashes_all_unchanged_before"] = True

    planned_runs = len(SCORING_ARMS) * len(seeds)
    completed_runs = int(result["budget"]["completed_runs"])
    result["budget"]["wall_seconds"] = float(time.time() - t_start)
    result["budget"]["completion_rate"] = (
        float(completed_runs / planned_runs) if planned_runs else 0.0)
    result["budget"]["complete"] = bool(
        result["budget"]["models_completed"] == len(seeds)
        and completed_runs == planned_runs
        and not result["budget"]["exceeded"])

    result["decision"] = _decide(result, seeds)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(_json_clean(result), f, indent=1, allow_nan=False)
    print(f"wrote {args.out}", flush=True)

    print("\n=== reward-head precheck (held-out 1024 transitions, "
          "pre-action input) ===", flush=True)
    for m in result["models"]:
        pc = m.get("reward_precheck") or {}
        print(f"seed {m.get('seed')}: corr={pc.get('corr')} "
              f"auc={pc.get('auc')} mse={pc.get('mse')} "
              f"r2={pc.get('r2')} n_eat={pc.get('n_eat')} "
              f"permission={((m.get('strict_view_permission_check') or {})
                             .get('passed'))}", flush=True)

    print("\n=== screening summary (mean +/- std over seeds 118-120) ===",
          flush=True)
    for arm in SCORING_ARMS:
        summ = result["arms"][arm]["summary"]
        if not summ:
            print(f"[{arm}] (no completed runs)", flush=True)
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
        "G_pre_reward_head_signal": dec["G_pre_reward_head_signal"],
        "G_main_scoring_improvement": dec["G_main_scoring_improvement"],
        "failed_gates": dec["failed_gates"],
        "G0_parts": dec["G0_parts"],
        "G_pre_parts": dec["G_pre_parts"],
        "G_main_parts": dec["G_main_parts"],
        "paired_3_seed": dec["paired_3_seed"],
        "basis": dec["basis"],
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
