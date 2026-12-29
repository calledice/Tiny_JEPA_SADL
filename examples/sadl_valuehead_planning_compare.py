"""Stage 2: fixed Stage-1 best world model; value-head capacity and planning scoring.

Pre-registered bounded comparison on fresh seeds 139-141, residual arm only
(no SADL).  See experiments/sadl_valuehead_planning_compare/protocol.md.

Stage 1 (experiments/sadl_decouple_compare/results.json, seeds 136-138)
selected the best world model by its pre-registered mean rule:
``original`` = 64 train episodes (2048 transitions), ``capacity="default"``
(219,461 params), ``arm="residual"`` (``pred_residual=True``), 600 steps.
That configuration is frozen here and is NOT re-selected.

Fresh seeds 139, 140, 141.  For each seed:
  * train ONE world model (``train_on_data`` once; selected Stage-1 config);
  * train THREE value heads (``hidden = 64, 128, 256``; each head trained
    once via ``build_latent_value``, same fixed sigma/imagined/steps/lr/seed);
  * run 7 planning options through the strict planning view:
      value_only_h64, value_only_h128, value_only_h256        (3 runs)
      reward_only                                              (1 run)
      reward_plus_value_h64, _h128, _h256 (beta=1.0)           (3 runs)
    ``value_only_h*`` and ``reward_plus_value_h*`` reuse the SAME value
    head trained once for that hidden; all 7 options share the SAME world
    model parameters.  Total: 7 options x 3 seeds = 21 planning runs.

Fixed planning protocol (same as Stage 1 / planner scoring screen):
24 episodes x 64 steps, plan_seed=9000, horizon=4, n_samples=64,
n_elite=16, n_iters=3, gamma=1.0, value_score_mode="sum",
reward_score_mode="sum", beta=1.0 for reward_plus_value, pre-action reward
indexing R(z_t, a_t), strict ``_PlanningModelView`` (value-only:
allow_reward=False; reward-based arms: allow_reward=True; forbidden heads,
model.plan, simulator state and perceptors raise PermissionError).

Sole primary criterion: mean ``planning_pellets_per_episode ↑`` over seeds.
No 0.75 floor, no p-value threshold, no per-seed-count threshold.
Diagnostics only: ``planning_mean_distance_px ↓``, ``value_real_corr ↑``,
``value_imag1_corr ↑``, reward-head held-out pre-action ``corr ↑``,
``auc ↑``, ``r2 ↑``, ``mse ↓``, world-model prediction/representation
diagnostics, parameter counts and timings.

Pre-registered descriptive verdicts (details in protocol.md):
  * value-head capacity: value_only / reward_plus_value, compare
    max(mean h128, mean h256) - mean h64; positive iff > 1e-12.
  * scoring: reward_only and best reward_plus_value vs best value_only;
    non-value scoring beats value-only iff either difference > 1e-12.
  * fixed option order for ties:
    value_only_h64, value_only_h128, value_only_h256, reward_only,
    reward_plus_value_h64, reward_plus_value_h128, reward_plus_value_h256.

Wall-clock cap: 1800 s for the formal batch including data collection.
Health check (--healthcheck): seed 139, all 7 options, written separately
to healthcheck.json.  The formal batch reruns all 21 runs including seed
139; seed-139 determinism is compared field-by-field into
healthcheck_parity.json (expected max diff 0.0).

Run (pure NumPy, PYTHONIOENCODING=utf-8):

    /c/ProgramData/miniforge3/python examples/sadl_valuehead_planning_compare.py \
        --healthcheck \
        --out experiments/sadl_valuehead_planning_compare/healthcheck.json \
        2>&1 | tee experiments/sadl_valuehead_planning_compare/healthcheck.log

    /c/ProgramData/miniforge3/python examples/sadl_valuehead_planning_compare.py \
        --out experiments/sadl_valuehead_planning_compare/results.json \
        2>&1 | tee experiments/sadl_valuehead_planning_compare/run.log
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
import sadl_decouple_compare as sd  # noqa: E402
import sadl_planning_recheck as rk  # noqa: E402
import sadl_v2_compare as v2  # noqa: E402
from tiny_jepa._orby import collect_episodes  # noqa: E402
from tiny_jepa.model import one_hot  # noqa: E402
from tiny_jepa.planning_latent import plan_latent_cem  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

EXP_DIR_REL = "experiments/sadl_valuehead_planning_compare"
PROTOCOL_REL = EXP_DIR_REL + "/protocol.md"
RESULTS_REL = EXP_DIR_REL + "/results.json"
HEALTHCHECK_REL = EXP_DIR_REL + "/healthcheck.json"
STAGE1_RESULTS_REL = "experiments/sadl_decouple_compare/results.json"
STAGE1_RESULTS_SHA256 = (
    "a19745fb6596483792468600d4e574943067749a0cfc9e3e751c599dd723acc0")
STAGE1_PROTOCOL_REL = "experiments/sadl_decouple_compare/protocol.md"
STAGE1_PROTOCOL_SHA256 = (
    "ef155dcce7626e899a4825e33b29e490baa0ad58823b0e61458ec8f7fd3191d0")
SELECTED_CONFIG_ID = "original"

SEEDS = [139, 140, 141]
HEALTHCHECK_SEED = 139
VALUE_HIDDENS = [64, 128, 256]

OPTION_ORDER = [
    "value_only_h64",
    "value_only_h128",
    "value_only_h256",
    "reward_only",
    "reward_plus_value_h64",
    "reward_plus_value_h128",
    "reward_plus_value_h256",
]
VALUE_ONLY_OPTIONS = [
    "value_only_h64", "value_only_h128", "value_only_h256"]
REWARD_ONLY_OPTION = "reward_only"
REWARD_PLUS_VALUE_OPTIONS = [
    "reward_plus_value_h64",
    "reward_plus_value_h128",
    "reward_plus_value_h256",
]
HEALTHCHECK_OPTIONS = list(OPTION_ORDER)

EXPECTED_WORLD_MODEL_PARAMS = 219461
EXPECTED_VALUE_HEAD_PARAMS = {64: 6337, 128: 20865, 256: 74497}
EXPECTED_REWARD_HEAD_PARAMS = 2497

WORLD_MODEL_SPEC = {
    "selected_config_id": SELECTED_CONFIG_ID,
    "train_episodes": 64,
    "train_transitions": 2048,
    "capacity": "default",
    "arm": "residual",
    "param_count": EXPECTED_WORLD_MODEL_PARAMS,
    "train_kwargs": {"pred_residual": True, "capacity": "default"},
    "source_stage1_results_file": STAGE1_RESULTS_REL,
    "source_stage1_results_sha256": STAGE1_RESULTS_SHA256,
    "source_stage1_selection_reason": "unique_highest_mean_pellets_per_episode",
}

STAGE1_EXPECTED_SELECTED_CONFIG = {
    "config_id": "original",
    "train_episodes": 64,
    "train_transitions": 2048,
    "capacity": "default",
    "param_count": 219461,
    "arm": "residual",
    "train_kwargs": {"pred_residual": True, "capacity": "default"},
}

OPTION_SPECS = {
    "value_only_h64": {
        "option_id": "value_only_h64",
        "option_order_index": 0,
        "scorer": "value_only",
        "value_head_hidden": 64,
        "value_head_param_count": 6337,
        "use_value_head": True,
        "use_reward_head": False,
        "reward_value_weight": None,
        "allow_reward": False,
        "score_definition": "sum_{t=1..H} gamma^(t-1) V_h64(z_t)",
    },
    "value_only_h128": {
        "option_id": "value_only_h128",
        "option_order_index": 1,
        "scorer": "value_only",
        "value_head_hidden": 128,
        "value_head_param_count": 20865,
        "use_value_head": True,
        "use_reward_head": False,
        "reward_value_weight": None,
        "allow_reward": False,
        "score_definition": "sum_{t=1..H} gamma^(t-1) V_h128(z_t)",
    },
    "value_only_h256": {
        "option_id": "value_only_h256",
        "option_order_index": 2,
        "scorer": "value_only",
        "value_head_hidden": 256,
        "value_head_param_count": 74497,
        "use_value_head": True,
        "use_reward_head": False,
        "reward_value_weight": None,
        "allow_reward": False,
        "score_definition": "sum_{t=1..H} gamma^(t-1) V_h256(z_t)",
    },
    "reward_only": {
        "option_id": "reward_only",
        "option_order_index": 3,
        "scorer": "reward_only",
        "value_head_hidden": None,
        "value_head_param_count": None,
        "use_value_head": False,
        "use_reward_head": True,
        "reward_value_weight": None,
        "allow_reward": True,
        "score_definition": "sum_{t=0..H-1} gamma^t R(z_t, a_t) (pre-action)",
    },
    "reward_plus_value_h64": {
        "option_id": "reward_plus_value_h64",
        "option_order_index": 4,
        "scorer": "reward_plus_value",
        "value_head_hidden": 64,
        "value_head_param_count": 6337,
        "use_value_head": True,
        "use_reward_head": True,
        "reward_value_weight": 1.0,
        "allow_reward": True,
        "score_definition": "sum_t gamma^t R(z_t, a_t) + 1.0 * "
                            "sum_{t=1..H} gamma^(t-1) V_h64(z_t)",
    },
    "reward_plus_value_h128": {
        "option_id": "reward_plus_value_h128",
        "option_order_index": 5,
        "scorer": "reward_plus_value",
        "value_head_hidden": 128,
        "value_head_param_count": 20865,
        "use_value_head": True,
        "use_reward_head": True,
        "reward_value_weight": 1.0,
        "allow_reward": True,
        "score_definition": "sum_t gamma^t R(z_t, a_t) + 1.0 * "
                            "sum_{t=1..H} gamma^(t-1) V_h128(z_t)",
    },
    "reward_plus_value_h256": {
        "option_id": "reward_plus_value_h256",
        "option_order_index": 6,
        "scorer": "reward_plus_value",
        "value_head_hidden": 256,
        "value_head_param_count": 74497,
        "use_value_head": True,
        "use_reward_head": True,
        "reward_value_weight": 1.0,
        "allow_reward": True,
        "score_definition": "sum_t gamma^t R(z_t, a_t) + 1.0 * "
                            "sum_{t=1..H} gamma^(t-1) V_h256(z_t)",
    },
}

FIXED_CONFIG = {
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
    "pred_samples": 1024,
    "pred_seed": 777,
    "value_sigma": 8.0,
    "value_imagined": 4000,
    "value_max_rollout": 5,
    "value_steps": 1500,
    "value_batch": 128,
    "value_lr": 1e-3,
    "value_seed": 0,
    "value_hiddens": [64, 128, 256],
    "plan_episodes": 24,
    "plan_ep_len": 64,
    "plan_seed": 9000,
    "plan_horizon": 4,
    "plan_n_samples": 64,
    "plan_n_elite": 16,
    "plan_n_iters": 3,
    "plan_gamma": 1.0,
    "reward_value_weight": 1.0,
    "value_score_mode": "sum",
    "reward_score_mode": "sum",
    "max_seconds": 1800.0,
}

METRIC_PLAN = "planning_pellets_per_episode"
METRIC_DIST = "planning_mean_distance_px"
METRIC_VALUE_REAL = "value_real_corr"
METRIC_VALUE_IMAG = "value_imag1_corr"
METRIC_REWARD_CORR = "reward_head_corr"
METRIC_REWARD_AUC = "reward_head_auc"
METRIC_REWARD_R2 = "reward_head_r2"
METRIC_REWARD_MSE = "reward_head_mse"
METRIC_PRED = "pred_norm_mse"
METRIC_PRED_RAW = "pred_mse_1step"
METRIC_COPY_RAW = "copy_latent_mse_1step"
TIE_TOL = 1e-12

MODEL_NET_ORDER = ("enc", "pred", "reward", "dec", "pellet", "agenth")

# Read-only frozen artifacts: all 31 files pinned by Stage 1 (historical
# recheck/budget/capacity files, capacity implementation, model.py, train.py),
# all 16 committed Stage-1 artifacts/scripts/tests, plus the planning
# implementation files this stage depends on (49 entries total).
FROZEN_HASHES = dict(sd.FROZEN_HASHES)
FROZEN_HASHES.update({
    "experiments/sadl_decouple_compare/protocol.md":
        "ef155dcce7626e899a4825e33b29e490baa0ad58823b0e61458ec8f7fd3191d0",
    "experiments/sadl_decouple_compare/results.json":
        "a19745fb6596483792468600d4e574943067749a0cfc9e3e751c599dd723acc0",
    "experiments/sadl_decouple_compare/healthcheck.json":
        "9a8d36f8a803bfc55b3d8c9989bb826b2de5e1a5926cdaeef6d192757819ede2",
    "experiments/sadl_decouple_compare/healthcheck_parity.json":
        "e17daa5eb8e0409d7c774ba05c7925865e3ff110ec3872ab7b28462849d344ce",
    "experiments/sadl_decouple_compare/report.md":
        "a7ef4d5823a988dafcd31d0f2ba27cb33683e0c0915b54826c9b19519713acae",
    "experiments/sadl_decouple_compare/summary_table.csv":
        "70ce64614ab6a0dbdfeb7567a478508bf7155a00341c421a616856abb0409dbb",
    "experiments/sadl_decouple_compare/per_seed_metrics.csv":
        "df73e6ca664165f712e6b3acd5bd0c07e4e4f07ab28d886688449297a7c4fc92",
    "experiments/sadl_decouple_compare/decouple_planning_summary.png":
        "77cdfb422f69d4a1fef5a77e56e70e31b89453ffb8e004afa2fba22b962e37a5",
    "experiments/sadl_decouple_compare/make_summary.py":
        "70238dc7140fae494baea040fa99c7ed63da0c3fe777f6aee8e1a077cfdc1de3",
    "experiments/sadl_decouple_compare/run.log":
        "83b8b767e1d3fb5c5789118527fd3506a2a0412354ca8878d417cac365ef07df",
    "experiments/sadl_decouple_compare/healthcheck.log":
        "bdc977649343ad28ed08557bd4d7387e4bf90f4328e030cc84c5de1a4fde5364",
    "experiments/sadl_decouple_compare/make_summary.log":
        "a18b49e22d54636318d023f8c2492e7d128a39b0b64a3b912781366d93e7b841",
    "experiments/sadl_decouple_compare/test_run.log":
        "533eb64e98dd1f2b9b9d6e52792e251fd446214879a1dfda69dbb05f2c1e7b5b",
    "examples/sadl_decouple_compare.py":
        "4cb6b545e91478c846c1538bd01b6fdc73ecab37b02c1461a54795fc1a27e353",
    "tests/test_sadl_decouple_compare.py":
        "3eeb444dd26c6703da1beb2619546bef946013f0ab1e5a63b2c3819bec722c73",
    "tests/test_sadl_decouple_compare_artifacts.py":
        "18d61654f19b2c18530742e17c83844b45b168a06dd4b9a19348619792643fee",
    "tiny_jepa/planning_latent.py":
        "76fb43fb8316dfa337d00c7500d1c2f18456d855e3e86d069c7cf3c620f838e7",
    "examples/latent_planning_eval.py":
        "5e2f98fc523881289180c5042f122b78592df8c05094a75fc9257ce267068bbd",
})
_sha = rk._sha

SELECTION_RULE = (
    "Within each compared option group, select the option with the highest "
    "mean planning_pellets_per_episode ↑ over seeds. Ties within 1e-12 are "
    "broken by fixed option order: value_only_h64, value_only_h128, "
    "value_only_h256, reward_only, reward_plus_value_h64, "
    "reward_plus_value_h128, reward_plus_value_h256. No diagnostic metric "
    "is used for selection."
)


# ---------------------------------------------------------------------------
# Numeric / serialization helpers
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


def _param_digest(nets):
    h = hashlib.sha256()
    for net in nets:
        for p, _ in net.params_and_grads():
            h.update(np.ascontiguousarray(p, dtype=np.float32).tobytes())
    return h.hexdigest()


def _model_param_digest(model):
    return _param_digest([model.nets[name] for name in MODEL_NET_ORDER])


def _net_param_count(net):
    return sum(int(p.size) for p, _ in net.params_and_grads())


# ---------------------------------------------------------------------------
# Frozen integrity snapshot
# ---------------------------------------------------------------------------

def _integrity_snapshot():
    """Read-only sha256 snapshot of frozen artifacts + prior screening."""
    frozen = {}
    for rel, expected in FROZEN_HASHES.items():
        path = os.path.join(ROOT, rel)
        actual = _sha(path) if os.path.exists(path) else None
        frozen[rel] = {
            "expected": expected,
            "actual": actual,
            "unchanged": bool(actual == expected),
        }
    prior = {"present": False, "count": 0, "all_unchanged": False,
             "files": {}}
    prior_path = os.path.join(ROOT, rk.PRIOR_SCREEN_REL)
    if os.path.exists(prior_path):
        try:
            with open(prior_path, "r", encoding="utf-8") as f:
                screen = json.load(f)
            hist = (screen.get("integrity", {}) or {}).get(
                "historical_hashes_before", {}) or {}
            changed = 0
            for rel, rec in sorted(hist.items()):
                expected = rec.get("expected") if isinstance(rec, dict) else None
                if expected is None:
                    continue
                path = os.path.join(ROOT, rel)
                actual = _sha(path) if os.path.exists(path) else None
                ok = bool(actual == expected)
                changed += int(not ok)
                prior["files"][rel] = {
                    "expected": expected, "actual": actual, "unchanged": ok}
            prior["present"] = True
            prior["count"] = len(prior["files"])
            prior["all_unchanged"] = bool(
                prior["files"] and changed == 0)
        except Exception as e:  # pragma: no cover - diagnostic only
            prior["error"] = repr(e)
    return {
        "frozen_key_files": frozen,
        "frozen_key_files_all_unchanged": bool(
            frozen and all(r["unchanged"] for r in frozen.values())),
        "prior_screening_historical_hashes": prior,
    }


def _integrity_ok(snap):
    if not isinstance(snap, dict):
        return False
    frozen = bool(snap.get("frozen_key_files_all_unchanged"))
    prior = snap.get("prior_screening_historical_hashes") or {}
    return bool(
        frozen and prior.get("all_unchanged")
        and int(prior.get("count", 0)) == 48)


# ---------------------------------------------------------------------------
# Stage 1 selection verification (frozen best world model)
# ---------------------------------------------------------------------------

def validate_stage1_selection(stage1, stage1_sha):
    """Verify Stage-1 results are the frozen SHA and uniquely selected original."""
    if stage1_sha != STAGE1_RESULTS_SHA256:
        raise ValueError(
            f"Stage-1 results sha256 {stage1_sha!r} != frozen "
            f"{STAGE1_RESULTS_SHA256!r}")
    if not isinstance(stage1, dict) or stage1.get("mode") != "formal":
        raise ValueError("Stage-1 results are not formal mode")
    if not (stage1.get("run_status") or {}).get("complete"):
        raise ValueError("Stage-1 formal run is not complete")
    best = stage1.get("best_world_model") or {}
    if best.get("status") != "SELECTED":
        raise ValueError("Stage-1 best_world_model is not SELECTED")
    if best.get("selected_config_id") != SELECTED_CONFIG_ID:
        raise ValueError(
            f"Stage-1 selected {best.get('selected_config_id')!r}; this "
            f"Stage-2 protocol is frozen for only {SELECTED_CONFIG_ID!r}")
    sel = best.get("selected_config") or {}
    for key, expected in STAGE1_EXPECTED_SELECTED_CONFIG.items():
        if sel.get(key) != expected:
            raise ValueError(
                f"Stage-1 selected_config[{key!r}] = {sel.get(key)!r} != "
                f"frozen {expected!r}")
    dec_best = ((stage1.get("decision") or {}).get(
        "best_world_model_selection") or {})
    if dec_best.get("selected_config_id") != SELECTED_CONFIG_ID:
        raise ValueError("Stage-1 decision selection does not match original")
    selection_reason = (best.get("selection") or {}).get(
        "selection_reason")
    if selection_reason != "unique_highest_mean_pellets_per_episode":
        raise ValueError(
            f"unexpected Stage-1 selection_reason {selection_reason!r}")
    return {
        "source_file": STAGE1_RESULTS_REL,
        "source_sha256": stage1_sha,
        "source_stage1_selected_config_id": SELECTED_CONFIG_ID,
        "selection_reason": selection_reason,
        "frozen_selected_config": dict(STAGE1_EXPECTED_SELECTED_CONFIG),
        "source_selected_metrics": dict(best.get("selected_metrics") or {}),
    }


def _load_verified_stage1():
    path = os.path.join(ROOT, STAGE1_RESULTS_REL)
    if not os.path.exists(path):
        raise ValueError(f"missing Stage-1 results {STAGE1_RESULTS_REL}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return validate_stage1_selection(data, _sha(path))


# ---------------------------------------------------------------------------
# Strict view, reward precheck, planning option evaluation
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
    """Runtime self-check of the strict planning view (both reward modes)."""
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

        for head in ("pellet", "agenth", "dec", "enc"):
            checks[f"forbids_head_{head}"] = _raises_permission_error(
                lambda head=head: view.nets[head])
        for attr in ("plan", "perceive_pellet", "perceive_agent",
                     "encode_batch", "encode_with_hidden_batch",
                     "agent", "pellet", "world", "simulator"):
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


def _reward_head_precheck(model, heldout, pred_samples=1024,
                          pred_seed=777):
    """Held-out pre-action reward-head signal check (diagnostic).

    Same fixed transition draw as Stage 1 / historical diagnostic:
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
    finite_pred = bool(r_hat.size == pred_samples
                       and np.all(np.isfinite(r_hat)))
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


def _plan_metrics_finite(plan, plan_episodes):
    keys = ("pellets_per_episode", "mean_distance_px")
    if any(not _is_finite_num(plan.get(k)) for k in keys):
        return False
    pellets = plan.get("per_episode_pellets")
    if not isinstance(pellets, list) or len(pellets) != int(plan_episodes):
        return False
    if not all(isinstance(v, int) and not isinstance(v, bool)
               and 0 <= v <= 64 for v in pellets):
        return False
    dists = plan.get("mean_distance_per_episode")
    if not isinstance(dists, list) or len(dists) != int(plan_episodes):
        return False
    if not all(_is_finite_num(v) for v in dists):
        return False
    hist = plan.get("action_histogram")
    if not isinstance(hist, list) or len(hist) != 5:
        return False
    if not all(_is_finite_num(v) and float(v) >= 0.0 for v in hist):
        return False
    return True


def _evaluate_option(model, value_head, option_id, cfg=None):
    """Evaluate one pre-declared scoring option on one paired world model."""
    cfg = FIXED_CONFIG if cfg is None else cfg
    if option_id not in OPTION_SPECS:
        raise ValueError(f"unknown option {option_id!r}")
    spec = OPTION_SPECS[option_id]
    scorer = spec["scorer"]
    view = lpe._PlanningModelView(
        model, allow_reward=bool(spec["allow_reward"]))

    def make_action(ep_i):
        def fn(frame, step):
            common = dict(
                horizon=cfg["plan_horizon"], n_samples=cfg["plan_n_samples"],
                n_elite=cfg["plan_n_elite"], n_iters=cfg["plan_n_iters"],
                gamma=cfg["plan_gamma"],
                seed=lpe._decision_seed(cfg["plan_seed"], ep_i, step))
            if scorer == "value_only":
                return plan_latent_cem(
                    view, frame, value_head=value_head,
                    value_score_mode=cfg["value_score_mode"], **common)
            if scorer == "reward_only":
                return plan_latent_cem(
                    view, frame, use_reward_head=True,
                    reward_score_mode=cfg["reward_score_mode"], **common)
            if scorer == "reward_plus_value":
                return plan_latent_cem(
                    view, frame, value_head=value_head, use_reward_head=True,
                    reward_value_weight=cfg["reward_value_weight"],
                    value_score_mode=cfg["value_score_mode"],
                    reward_score_mode=cfg["reward_score_mode"], **common)
            raise ValueError(f"unknown scorer {scorer!r}")
        return fn

    return lpe.evaluate_policy(
        make_action, cfg["plan_episodes"], cfg["plan_ep_len"],
        cfg["plan_seed"])


# ---------------------------------------------------------------------------
# One seed: 1 world model + 3 value heads + 7 planning options
# ---------------------------------------------------------------------------

def _run_seed(cfg, train_data, heldout, seed):
    """Train one world model, three value heads, evaluate all 7 options."""
    t_seed0 = time.time()
    hist = []
    t0 = time.time()
    model = train_on_data(
        train_data["frames"], train_data["actions"], train_data["shaped"],
        pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
        steps=cfg["steps"], batch=cfg["batch"], seed=seed,
        log_every=0, sigreg_m=cfg["sigreg_m"], history=hist,
        lr=cfg["lr"], **WORLD_MODEL_SPEC["train_kwargs"])
    t_train = time.time() - t0
    params = v2._param_count(model)
    if int(params) != int(EXPECTED_WORLD_MODEL_PARAMS):
        raise RuntimeError(
            f"world model param_count {params} != "
            f"{EXPECTED_WORLD_MODEL_PARAMS}")
    reward_params = _net_param_count(model.nets["reward"])
    if int(reward_params) != int(EXPECTED_REWARD_HEAD_PARAMS):
        raise RuntimeError(
            f"reward head param_count {reward_params} != "
            f"{EXPECTED_REWARD_HEAD_PARAMS}")
    model_digest_before = _model_param_digest(model)
    perm = _strict_view_permission_check(model)
    if not perm.get("passed"):
        raise RuntimeError(f"strict view permission check failed: {perm}")
    reward_pc = _reward_head_precheck(
        model, heldout, pred_samples=cfg["pred_samples"],
        pred_seed=cfg["pred_seed"])
    if not reward_pc.get("finite"):
        raise RuntimeError(f"non-finite reward precheck: {reward_pc}")

    # Each hidden's value head is trained EXACTLY once here.
    heads = {}
    diag_by_h = {}
    value_heads = {}
    for h in cfg["value_hiddens"]:
        t1 = time.time()
        vh, v_info = lpe.build_latent_value(
            model, train_data, sigma=cfg["value_sigma"],
            n_imagined=cfg["value_imagined"],
            max_rollout=cfg["value_max_rollout"],
            steps=cfg["value_steps"], batch=cfg["value_batch"],
            lr=cfg["value_lr"], seed=cfg["value_seed"], hidden=int(h))
        t_val = time.time() - t1
        pc = _net_param_count(vh.net)
        if int(pc) != int(EXPECTED_VALUE_HEAD_PARAMS[int(h)]):
            raise RuntimeError(
                f"value head h={h} param_count {pc} != "
                f"{EXPECTED_VALUE_HEAD_PARAMS[int(h)]}")
        digest = _param_digest([vh.net])
        diag = lpe.latent_geometry_diagnostics(
            model, train_data, heldout, vh,
            pred_samples=cfg["pred_samples"], pred_seed=cfg["pred_seed"],
            sigma=cfg["value_sigma"])
        for key in ("value_real_corr", "value_imag1_corr"):
            if not _is_finite_num(diag.get(key)):
                raise RuntimeError(
                    f"non-finite value head diagnostic h={h} {key}: "
                    f"{diag.get(key)!r}")
        if not (isinstance(v_info, dict)
                and _is_finite_num(v_info.get("initial_mse"))
                and _is_finite_num(v_info.get("final_mse"))):
            raise RuntimeError(f"invalid value train info h={h}: {v_info!r}")
        heads[int(h)] = vh
        diag_by_h[int(h)] = diag
        value_heads[str(h)] = {
            "hidden": int(h),
            "param_count": int(pc),
            "train_count": 1,
            "train_seconds": float(t_val),
            "train_info": {
                "n_real_latents": int(v_info["n_real_latents"]),
                "n_imagined_latents": int(v_info["n_imagined_latents"]),
                "sigma": float(v_info["sigma"]),
                "steps": int(v_info["steps"]),
                "initial_mse": float(v_info["initial_mse"]),
                "final_mse": float(v_info["final_mse"]),
            },
            "diagnostics": {
                "value_real_corr": float(diag["value_real_corr"]),
                "value_imag1_corr": float(diag["value_imag1_corr"]),
            },
            "used_by_options": [
                f"value_only_h{int(h)}", f"reward_plus_value_h{int(h)}"],
            "param_digest_before_planning": digest,
            "param_digest_after_planning": None,
            "params_unchanged_after_planning": None,
        }

    common_keys = (
        "action_explained_latent_variance_fraction",
        "predictor_action_to_state_variance_ratio",
        "pred_mse_1step",
        "copy_latent_mse_1step",
    )
    base_diag = diag_by_h[cfg["value_hiddens"][0]]
    for h in cfg["value_hiddens"][1:]:
        for key in common_keys:
            if float(diag_by_h[int(h)][key]) != float(base_diag[key]):
                raise RuntimeError(
                    f"world-model diagnostic {key} differs across value "
                    f"head calls (h={h})")
    for key in common_keys:
        if not _is_finite_num(base_diag.get(key)):
            raise RuntimeError(f"non-finite world-model diagnostic {key}")
    pred_mse = float(base_diag["pred_mse_1step"])
    copy_mse = float(base_diag["copy_latent_mse_1step"])
    if copy_mse == 0.0:
        raise RuntimeError("copy_latent_mse_1step is zero")
    pred_norm = float(pred_mse / copy_mse)
    world_model_diag = {
        "action_explained_latent_variance_fraction": float(
            base_diag["action_explained_latent_variance_fraction"]),
        "predictor_action_to_state_variance_ratio": float(
            base_diag["predictor_action_to_state_variance_ratio"]),
        "pred_mse_1step": pred_mse,
        "copy_latent_mse_1step": copy_mse,
        "pred_norm_mse": pred_norm,
    }
    rep = v2._representation_diagnostics(
        model, heldout, cfg["pred_samples"], cfg["pred_seed"])
    for key in ("z_effective_rank", "h_effective_rank",
                "pred_z_effective_rank", "pred_h_effective_rank"):
        if not _is_finite_num(rep.get(key)):
            raise RuntimeError(
                f"non-finite representation diagnostic {key}: "
                f"{rep.get(key)!r}")
    if not _is_finite_num(gamma := cfg["plan_gamma"]):
        raise RuntimeError(f"non-finite gamma {gamma!r}")

    runs = []
    for option_id in OPTION_ORDER:
        spec = OPTION_SPECS[option_id]
        h = spec["value_head_hidden"]
        vh = heads[int(h)] if spec["use_value_head"] else None
        t2 = time.time()
        plan = _evaluate_option(model, vh, option_id, cfg)
        t_plan = time.time() - t2
        if not _plan_metrics_finite(plan, cfg["plan_episodes"]):
            raise RuntimeError(
                f"invalid planning output option={option_id}: {plan!r}")
        if spec["use_value_head"]:
            d_h = diag_by_h[int(h)]
            v_real = float(d_h["value_real_corr"])
            v_imag = float(d_h["value_imag1_corr"])
            reused_from = f"value_heads.{int(h)}"
            vh_param_digest = value_heads[str(h)][
                "param_digest_before_planning"]
            vh_train_seconds = float(value_heads[str(h)]["train_seconds"])
        else:
            v_real = None
            v_imag = None
            reused_from = None
            vh_param_digest = None
            vh_train_seconds = None
        diagnostics = {
            METRIC_VALUE_REAL: v_real,
            METRIC_VALUE_IMAG: v_imag,
            METRIC_REWARD_CORR: float(reward_pc["corr"]),
            METRIC_REWARD_AUC: float(reward_pc["auc"]),
            METRIC_REWARD_R2: float(reward_pc["r2"]),
            METRIC_REWARD_MSE: float(reward_pc["mse"]),
        }
        run = {
            "option_id": option_id,
            "option_order_index": int(spec["option_order_index"]),
            "scorer": spec["scorer"],
            "value_head_hidden": spec["value_head_hidden"],
            "value_head_param_count": spec["value_head_param_count"],
            "use_value_head": bool(spec["use_value_head"]),
            "use_reward_head": bool(spec["use_reward_head"]),
            "reward_value_weight": spec["reward_value_weight"],
            "strict_view_allow_reward": bool(spec["allow_reward"]),
            "seed": int(seed),
            "status": "completed",
            "world_model": {
                "selected_config_id": SELECTED_CONFIG_ID,
                "train_episodes": 64,
                "train_transitions": 2048,
                "capacity": "default",
                "arm": "residual",
                "param_count": int(params),
                "train_kwargs": dict(WORLD_MODEL_SPEC["train_kwargs"]),
            },
            "world_model_param_digest": model_digest_before,
            "value_head_reused_from": reused_from,
            "value_head_train_count": 1 if spec["use_value_head"] else None,
            "value_head_param_digest": vh_param_digest,
            "value_head_train_seconds": vh_train_seconds,
            "metrics": {
                METRIC_PLAN: float(plan["pellets_per_episode"]),
                METRIC_DIST: float(plan["mean_distance_px"]),
            },
            "diagnostics": diagnostics,
            "per_episode_pellets": [
                int(v) for v in plan["per_episode_pellets"]],
            "mean_distance_per_episode": [
                float(v) for v in plan["mean_distance_per_episode"]],
            "action_histogram": [
                float(v) for v in plan["action_histogram"]],
            "plan_seconds": float(t_plan),
        }
        runs.append(run)

    model_digest_after = _model_param_digest(model)
    if model_digest_after != model_digest_before:
        raise RuntimeError("world model parameters changed during planning")
    all_vh_unchanged = True
    for h in cfg["value_hiddens"]:
        digest_after = _param_digest([heads[int(h)].net])
        unchanged = bool(
            digest_after
            == value_heads[str(h)]["param_digest_before_planning"])
        value_heads[str(h)]["param_digest_after_planning"] = digest_after
        value_heads[str(h)]["params_unchanged_after_planning"] = unchanged
        all_vh_unchanged = bool(all_vh_unchanged and unchanged)
        if not unchanged:
            raise RuntimeError(
                f"value head h={h} parameters changed during planning")

    shared = {
        str(h): [f"value_only_h{int(h)}",
                 f"reward_plus_value_h{int(h)}"]
        for h in cfg["value_hiddens"]
    }
    model_record = {
        "seed": int(seed),
        "status": "completed",
        "steps": int(cfg["steps"]),
        "world_model": {
            "selected_config_id": SELECTED_CONFIG_ID,
            "train_episodes": 64,
            "train_transitions": 2048,
            "capacity": "default",
            "arm": "residual",
            "param_count": int(params),
            "train_kwargs": dict(WORLD_MODEL_SPEC["train_kwargs"]),
        },
        "train_episodes": 64,
        "train_transitions": 2048,
        "param_count": int(params),
        "reward_head_param_count": int(reward_params),
        "train_seconds": float(t_train),
        "train_history_summary": v2._summarize_history(hist),
        "world_model_diagnostics": world_model_diag,
        "representation_diagnostics": rep,
        "reward_head_precheck": reward_pc,
        "value_heads": value_heads,
        "strict_view_permission_check": perm,
        "model_param_digest_before_planning": model_digest_before,
        "model_param_digest_after_planning": model_digest_after,
        "model_params_unchanged_after_planning": True,
        "reuse_audit": {
            "world_models_trained": 1,
            "value_heads_trained": len(cfg["value_hiddens"]),
            "planning_runs": len(runs),
            "value_heads_trained_by_hidden": {
                str(h): int(value_heads[str(h)]["train_count"])
                for h in cfg["value_hiddens"]},
            "shared_head_options_by_hidden": shared,
            "value_only_and_reward_plus_value_share_head": {
                str(h): True for h in cfg["value_hiddens"]},
            "world_model_params_unchanged_after_planning": True,
            "all_value_head_params_unchanged_after_planning": bool(
                all_vh_unchanged),
            "planning_options_evaluated": [r["option_id"] for r in runs],
        },
        "total_seed_seconds": float(time.time() - t_seed0),
    }
    return model_record, runs


# ---------------------------------------------------------------------------
# Analysis, option selection, pre-registered verdicts
# ---------------------------------------------------------------------------

def _active_scope(mode):
    if mode == "healthcheck":
        return list(HEALTHCHECK_OPTIONS), [HEALTHCHECK_SEED]
    return list(OPTION_ORDER), list(SEEDS)


def _expected_seeds(result):
    return ([HEALTHCHECK_SEED] if result.get("mode") == "healthcheck"
            else list(SEEDS))


def _runs_for_option(result, option_id):
    runs = (((result.get("option_results") or {}).get(option_id) or {})
            .get("runs", []))
    return runs if isinstance(runs, list) else []


def _models_for_result(result):
    models = result.get("models") or []
    return models if isinstance(models, list) else []


def _models_aligned(result):
    models = _models_for_result(result)
    expected = _expected_seeds(result)
    return bool(
        [int(m.get("seed", -1)) for m in models] == expected
        and len(models) == len(expected)
        and all(m.get("status") == "completed" for m in models))


def _options_fields_match(run, option_id):
    spec = OPTION_SPECS[option_id]
    return bool(
        run.get("option_id") == option_id
        and run.get("scorer") == spec["scorer"]
        and run.get("value_head_hidden") == spec["value_head_hidden"]
        and run.get("value_head_param_count")
        == spec["value_head_param_count"]
        and run.get("use_value_head") == spec["use_value_head"]
        and run.get("use_reward_head") == spec["use_reward_head"]
        and run.get("reward_value_weight") == spec["reward_value_weight"]
        and run.get("strict_view_allow_reward") == spec["allow_reward"])


def _reward_diag_finite(diag):
    for key in (METRIC_REWARD_CORR, METRIC_REWARD_AUC, METRIC_REWARD_R2,
                METRIC_REWARD_MSE):
        if not _is_finite_num(diag.get(key)):
            return False
    return True


def _diagnostics_valid(run, option_id):
    spec = OPTION_SPECS[option_id]
    diag = run.get("diagnostics")
    if not isinstance(diag, dict) or not _reward_diag_finite(diag):
        return False
    for key in (METRIC_VALUE_REAL, METRIC_VALUE_IMAG):
        if spec["use_value_head"]:
            if not _is_finite_num(diag.get(key)):
                return False
        else:
            if diag.get(key) is not None:
                return False
    return True


def _all_metrics_finite(metrics):
    if not isinstance(metrics, dict):
        return False
    for key, val in metrics.items():
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)) and not math.isfinite(float(val)):
            return False
    for key in (METRIC_PLAN, METRIC_DIST):
        if key not in metrics or not _is_finite_num(metrics[key]):
            return False
    return True


def _aligned(result, option_id):
    runs = _runs_for_option(result, option_id)
    expected = _expected_seeds(result)
    if not runs or [int(r.get("seed", -1)) for r in runs] != expected:
        return False
    for run in runs:
        if run.get("status", "completed") != "completed":
            return False
        if not _options_fields_match(run, option_id):
            return False
        if not _all_metrics_finite(run.get("metrics")):
            return False
        if not _diagnostics_valid(run, option_id):
            return False
        wm = run.get("world_model") or {}
        if int(wm.get("param_count", -1)) != EXPECTED_WORLD_MODEL_PARAMS:
            return False
        if wm.get("selected_config_id") != SELECTED_CONFIG_ID:
            return False
        if wm.get("train_episodes") != 64 or wm.get("capacity") != "default" \
                or wm.get("arm") != "residual":
            return False
    return True


def _stats(values):
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    if arr.size == 0:
        return None
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
        "values": [float(v) for v in arr],
    }


def _metric_stats(runs, metric):
    return _stats([r["metrics"][metric] for r in runs])


def _diag_stats(runs, key):
    vals = [r["diagnostics"].get(key) for r in runs]
    if any(v is None for v in vals):
        return None
    return _stats(vals)


def _model_world_metrics(record):
    d = record["world_model_diagnostics"]
    rep = record["representation_diagnostics"]
    return {
        METRIC_PRED: float(d["pred_norm_mse"]),
        METRIC_PRED_RAW: float(d["pred_mse_1step"]),
        METRIC_COPY_RAW: float(d["copy_latent_mse_1step"]),
        "action_explained_latent_variance_fraction": float(
            d["action_explained_latent_variance_fraction"]),
        "predictor_action_to_state_variance_ratio": float(
            d["predictor_action_to_state_variance_ratio"]),
        "z_effective_rank": float(rep["z_effective_rank"]),
        "h_effective_rank": float(rep["h_effective_rank"]),
        "pred_z_effective_rank": float(rep["pred_z_effective_rank"]),
        "pred_h_effective_rank": float(rep["pred_h_effective_rank"]),
    }


def _model_reward_metrics(record):
    pc = record["reward_head_precheck"]
    return {
        METRIC_REWARD_CORR: float(pc["corr"]),
        METRIC_REWARD_AUC: float(pc["auc"]),
        METRIC_REWARD_R2: float(pc["r2"]),
        METRIC_REWARD_MSE: float(pc["mse"]),
    }


def compute_analysis(result):
    """Compute per-option means and model-level diagnostics (pure function)."""
    mode = result.get("mode", "formal")
    active_options, _ = _active_scope(mode)
    out = {
        "mode": mode,
        "primary_metric": {
            "key": METRIC_PLAN,
            "direction": "higher_is_better",
            "symbol": "↑",
            "sole_primary_criterion": True,
            "criterion": "compare option means; no 0.75 floor, no p-value, "
                         "no per-seed-count threshold",
        },
        "diagnostic_metrics": {
            METRIC_DIST: {"direction": "lower_is_better", "symbol": "↓"},
            METRIC_VALUE_REAL: {"direction": "higher_is_better",
                                "symbol": "↑"},
            METRIC_VALUE_IMAG: {"direction": "higher_is_better",
                                "symbol": "↑"},
            METRIC_REWARD_CORR: {"direction": "higher_is_better",
                                 "symbol": "↑"},
            METRIC_REWARD_AUC: {"direction": "higher_is_better",
                                "symbol": "↑"},
            METRIC_REWARD_R2: {"direction": "higher_is_better",
                               "symbol": "↑"},
            METRIC_PRED: {"direction": "lower_is_better", "symbol": "↓"},
        },
        "by_option": {},
        "model_level": {
            "aligned": False,
            "world_model_metrics": {},
            "reward_head_metrics": {},
            "value_head_diagnostics": {},
            "world_model_param_count": None,
            "world_model_train_seconds": None,
        },
        "all_options_complete": False,
    }
    for oid in active_options:
        runs = _runs_for_option(result, oid)
        aligned = bool(_aligned(result, oid))
        spec = OPTION_SPECS[oid]
        entry = {
            "option_id": oid,
            "spec": dict(spec),
            "aligned": aligned,
            "metrics": {},
            "diagnostics": {},
            "value_head_param_count": spec["value_head_param_count"],
            "cost_summary": {},
        }
        if aligned:
            entry["metrics"][METRIC_PLAN] = _metric_stats(runs, METRIC_PLAN)
            entry["metrics"][METRIC_DIST] = _metric_stats(runs, METRIC_DIST)
            for key in (METRIC_VALUE_REAL, METRIC_VALUE_IMAG):
                entry["diagnostics"][key] = _diag_stats(runs, key)
            for key in (METRIC_REWARD_CORR, METRIC_REWARD_AUC,
                        METRIC_REWARD_R2, METRIC_REWARD_MSE):
                entry["diagnostics"][key] = _diag_stats(runs, key)
            entry["cost_summary"] = {
                "plan_seconds": _stats([r["plan_seconds"] for r in runs]),
            }
            if spec["use_value_head"]:
                entry["cost_summary"]["value_head_train_seconds"] = _stats(
                    [r["value_head_train_seconds"] for r in runs])
            else:
                entry["cost_summary"]["value_head_train_seconds"] = None
        out["by_option"][oid] = entry

    models = _models_for_result(result)
    model_aligned = bool(_models_aligned(result))
    out["model_level"]["aligned"] = model_aligned
    if model_aligned:
        wm_values = {}
        rw_values = {}
        for rec in models:
            wm = _model_world_metrics(rec)
            rw = _model_reward_metrics(rec)
            for key, val in wm.items():
                wm_values.setdefault(key, []).append(val)
            for key, val in rw.items():
                rw_values.setdefault(key, []).append(val)
        out["model_level"]["world_model_metrics"] = {
            key: _stats(vals) for key, vals in wm_values.items()}
        out["model_level"]["reward_head_metrics"] = {
            key: _stats(vals) for key, vals in rw_values.items()}
        vh_diag = {}
        for h in VALUE_HIDDENS:
            hs = str(h)
            records = [((rec.get("value_heads") or {}).get(hs) or {})
                       for rec in models]
            vh_diag[hs] = {
                METRIC_VALUE_REAL: _stats([
                    float(r["diagnostics"]["value_real_corr"])
                    for r in records]),
                METRIC_VALUE_IMAG: _stats([
                    float(r["diagnostics"]["value_imag1_corr"])
                    for r in records]),
                "final_mse": _stats([
                    float(r["train_info"]["final_mse"])
                    for r in records]),
                "train_seconds": _stats([
                    float(r["train_seconds"]) for r in records]),
                "param_count": int(records[0]["param_count"]),
                "train_count_per_seed": [int(r["train_count"])
                                         for r in records],
            }
        out["model_level"]["value_head_diagnostics"] = vh_diag
        out["model_level"]["world_model_param_count"] = int(
            models[0]["param_count"])
        out["model_level"]["world_model_train_seconds"] = _stats(
            [m["train_seconds"] for m in models])

    out["all_options_complete"] = bool(
        mode == "formal" and model_aligned
        and all(_aligned(result, oid) for oid in OPTION_ORDER))
    return out


def select_best_option(mean_pellets, order=OPTION_ORDER, tie_tol=TIE_TOL,
                       group=None):
    """Pure pre-registered mean selection with fixed-order tie break."""
    for oid in order:
        if oid not in mean_pellets:
            raise KeyError(f"missing mean_pellets for {oid}")
    vals = {oid: float(mean_pellets[oid]) for oid in order}
    max_plan = max(vals.values())
    candidates = [
        oid for oid in order
        if abs(vals[oid] - max_plan) <= tie_tol]
    selected = candidates[0]
    reason = ("unique_highest_mean_pellets_per_episode"
              if len(candidates) == 1
              else "tie_broken_by_fixed_option_order")
    out = {
        "selected_option_id": selected,
        "selection_reason": reason,
        "selection_rule": SELECTION_RULE,
        "tie_tolerance": float(tie_tol),
        "fixed_option_order": list(order),
        "candidates": candidates,
        "inputs": {
            "mean_pellets_per_episode": {
                oid: float(vals[oid]) for oid in order},
        },
    }
    if group is not None:
        out["group"] = group
    return out


def decide(result, analysis=None):
    """Pre-registered descriptive value-head-capacity and scoring verdicts."""
    if analysis is None:
        analysis = result.get("analysis")
    if analysis is None:
        analysis = compute_analysis(result)
    run_status = result.get("run_status", {}) or {}
    complete = bool(
        result.get("mode", "formal") == "formal"
        and run_status.get("complete")
        and analysis.get("all_options_complete"))
    if not complete:
        return {
            "verdict": "INCOMPLETE",
            "bottleneck_verdict": "INCOMPLETE",
            "complete": False,
            "value_head_capacity_verdict": "INCOMPLETE",
            "scoring_verdict": "INCOMPLETE",
            "best_value_only_option": None,
            "best_reward_plus_value_option": None,
            "best_overall_option": None,
            "best_scoring_option_id": None,
            "mean_pellets_by_option": None,
            "value_head_capacity_effect_value_only": None,
            "value_head_capacity_effect_reward_plus_value": None,
            "reward_only_minus_best_value_only": None,
            "best_reward_plus_value_minus_best_value_only": None,
            "criterion": "incomplete runs; no statement is made from "
                         "partial results",
            "tie_tolerance": TIE_TOL,
        }

    by = analysis["by_option"]
    means = {
        oid: float(by[oid]["metrics"][METRIC_PLAN]["mean"])
        for oid in OPTION_ORDER}
    best_vo = select_best_option(
        means, order=VALUE_ONLY_OPTIONS, tie_tol=TIE_TOL,
        group="value_only")
    best_rpv = select_best_option(
        means, order=REWARD_PLUS_VALUE_OPTIONS, tie_tol=TIE_TOL,
        group="reward_plus_value")
    best_overall = select_best_option(
        means, order=OPTION_ORDER, tie_tol=TIE_TOL, group="all_options")

    vo_h128_minus = float(means["value_only_h128"] - means["value_only_h64"])
    vo_h256_minus = float(means["value_only_h256"] - means["value_only_h64"])
    vo_effect = float(max(means["value_only_h128"],
                          means["value_only_h256"])
                      - means["value_only_h64"])
    rpv_h128_minus = float(means["reward_plus_value_h128"]
                           - means["reward_plus_value_h64"])
    rpv_h256_minus = float(means["reward_plus_value_h256"]
                           - means["reward_plus_value_h64"])
    rpv_effect = float(max(means["reward_plus_value_h128"],
                           means["reward_plus_value_h256"])
                       - means["reward_plus_value_h64"])
    vo_cap_pos = bool(vo_effect > TIE_TOL)
    rpv_cap_pos = bool(rpv_effect > TIE_TOL)
    if vo_cap_pos and rpv_cap_pos:
        cap_verdict = "VALUE_HEAD_CAPACITY_IMPROVES_BOTH_SCORERS"
    elif vo_cap_pos or rpv_cap_pos:
        cap_verdict = "VALUE_HEAD_CAPACITY_IMPROVES_ONE_SCORER"
    else:
        cap_verdict = "NO_VALUE_HEAD_CAPACITY_IMPROVEMENT"

    best_vo_mean = float(means[best_vo["selected_option_id"]])
    best_rpv_mean = float(means[best_rpv["selected_option_id"]])
    reward_minus = float(means[REWARD_ONLY_OPTION] - best_vo_mean)
    rpv_minus = float(best_rpv_mean - best_vo_mean)
    non_value_beats = bool(
        reward_minus > TIE_TOL or rpv_minus > TIE_TOL)
    scoring_verdict = (
        "NON_VALUE_SCORING_BEATS_BEST_VALUE_ONLY"
        if non_value_beats else "BEST_SCORER_IS_VALUE_ONLY_OR_TIED")

    cap_lever = bool(vo_cap_pos or rpv_cap_pos)
    if cap_lever and non_value_beats:
        bottleneck_verdict = (
            "BOTH_VALUE_HEAD_CAPACITY_AND_SCORING_IMPROVE_PLANNING")
    elif cap_lever:
        bottleneck_verdict = "VALUE_HEAD_CAPACITY_IMPROVES_PLANNING_ONLY"
    elif non_value_beats:
        bottleneck_verdict = "SCORING_IMPROVES_PLANNING_ONLY"
    else:
        bottleneck_verdict = (
            "NEITHER_VALUE_HEAD_CAPACITY_NOR_SCORING_IMPROVES_PLANNING")

    return {
        "verdict": bottleneck_verdict,
        "bottleneck_verdict": bottleneck_verdict,
        "complete": True,
        "value_head_capacity_verdict": cap_verdict,
        "scoring_verdict": scoring_verdict,
        "value_only_h128_minus_h64": vo_h128_minus,
        "value_only_h256_minus_h64": vo_h256_minus,
        "value_head_capacity_effect_value_only": vo_effect,
        "value_head_capacity_effect_value_only_positive": vo_cap_pos,
        "reward_plus_value_h128_minus_h64": rpv_h128_minus,
        "reward_plus_value_h256_minus_h64": rpv_h256_minus,
        "value_head_capacity_effect_reward_plus_value": rpv_effect,
        "value_head_capacity_effect_reward_plus_value_positive": (
            rpv_cap_pos),
        "best_value_only_option": best_vo,
        "best_reward_plus_value_option": best_rpv,
        "best_overall_option": best_overall,
        "best_scoring_option_id": best_overall["selected_option_id"],
        "best_value_only_mean": best_vo_mean,
        "best_reward_plus_value_mean": best_rpv_mean,
        "reward_only_minus_best_value_only": reward_minus,
        "best_reward_plus_value_minus_best_value_only": rpv_minus,
        "non_value_scoring_beats_best_value_only": non_value_beats,
        "mean_pellets_by_option": means,
        "value_head_capacity_rule": (
            "For scorer in {value_only, reward_plus_value}: capacity_effect = "
            "max(mean(h128), mean(h256)) - mean(h64) on "
            "planning_pellets_per_episode ↑ with tolerance 1e-12; positive "
            "iff > 1e-12. Both positive -> "
            "VALUE_HEAD_CAPACITY_IMPROVES_BOTH_SCORERS; exactly one -> "
            "VALUE_HEAD_CAPACITY_IMPROVES_ONE_SCORER; neither -> "
            "NO_VALUE_HEAD_CAPACITY_IMPROVEMENT."),
        "scoring_rule": (
            "best_value_only_mean = max over value_only h64/h128/h256. "
            "reward_only_minus_best_value_only and "
            "best_reward_plus_value_minus_best_value_only are computed on "
            "mean planning_pellets_per_episode ↑ with tolerance 1e-12. If "
            "either > 1e-12 -> NON_VALUE_SCORING_BEATS_BEST_VALUE_ONLY; "
            "otherwise BEST_SCORER_IS_VALUE_ONLY_OR_TIED."),
        "criterion": (
            "descriptive only: option-mean planning_pellets_per_episode ↑; "
            "no 0.75 floor, no p-value, no per-seed-count threshold; "
            "distance, value/reward diagnostics and all other metrics are "
            "diagnostic only"),
        "tie_tolerance": TIE_TOL,
    }


# ---------------------------------------------------------------------------
# Record validation and healthcheck validation
# ---------------------------------------------------------------------------

def _value_head_record_ok(vh, h, cfg):
    if not isinstance(vh, dict):
        return False
    ok = (
        vh.get("hidden") == int(h)
        and int(vh.get("param_count", -1))
        == int(EXPECTED_VALUE_HEAD_PARAMS[int(h)])
        and int(vh.get("train_count", -1)) == 1
        and _is_finite_num(vh.get("train_seconds"))
        and float(vh.get("train_seconds")) >= 0.0
        and isinstance(vh.get("train_info"), dict)
        and _is_finite_num(vh["train_info"].get("initial_mse"))
        and _is_finite_num(vh["train_info"].get("final_mse"))
        and int(vh["train_info"].get("n_real_latents", -1)) > 0
        and int(vh["train_info"].get("n_imagined_latents", -1)) >= 0
        and int(vh["train_info"].get("steps", -1)) == int(cfg["value_steps"])
        and isinstance(vh.get("diagnostics"), dict)
        and _is_finite_num(vh["diagnostics"].get(METRIC_VALUE_REAL))
        and _is_finite_num(vh["diagnostics"].get(METRIC_VALUE_IMAG))
        and vh.get("used_by_options") == [
            f"value_only_h{int(h)}", f"reward_plus_value_h{int(h)}"]
        and isinstance(vh.get("param_digest_before_planning"), str)
        and len(vh["param_digest_before_planning"]) == 64
        and vh.get("param_digest_after_planning")
        == vh.get("param_digest_before_planning")
        and vh.get("params_unchanged_after_planning") is True
    )
    return bool(ok)


def _reuse_audit_ok(record):
    audit = record.get("reuse_audit")
    if not isinstance(audit, dict):
        return False
    expected_shared = {
        str(h): [f"value_only_h{int(h)}",
                 f"reward_plus_value_h{int(h)}"]
        for h in VALUE_HIDDENS
    }
    return bool(
        audit.get("world_models_trained") == 1
        and audit.get("value_heads_trained") == len(VALUE_HIDDENS)
        and audit.get("planning_runs") == len(OPTION_ORDER)
        and audit.get("value_heads_trained_by_hidden") == {
            str(h): 1 for h in VALUE_HIDDENS}
        and audit.get("shared_head_options_by_hidden") == expected_shared
        and audit.get("value_only_and_reward_plus_value_share_head")
        == {str(h): True for h in VALUE_HIDDENS}
        and audit.get("world_model_params_unchanged_after_planning") is True
        and audit.get("all_value_head_params_unchanged_after_planning")
        is True
        and audit.get("planning_options_evaluated") == list(OPTION_ORDER)
    )


def _model_record_ok(record, cfg, seed):
    if not isinstance(record, dict) or record.get("status") != "completed":
        return False
    wm = record.get("world_model") or {}
    if int(record.get("seed", -1)) != int(seed):
        return False
    if record.get("steps") != int(cfg["steps"]):
        return False
    if wm.get("selected_config_id") != SELECTED_CONFIG_ID:
        return False
    if wm.get("train_episodes") != 64 \
            or wm.get("train_transitions") != 2048 \
            or wm.get("capacity") != "default" \
            or wm.get("arm") != "residual" \
            or wm.get("train_kwargs") != WORLD_MODEL_SPEC["train_kwargs"]:
        return False
    if int(record.get("param_count", -1)) != EXPECTED_WORLD_MODEL_PARAMS:
        return False
    if int(wm.get("param_count", -1)) != EXPECTED_WORLD_MODEL_PARAMS:
        return False
    if int(record.get("reward_head_param_count", -1)) != \
            EXPECTED_REWARD_HEAD_PARAMS:
        return False
    if record.get("train_episodes") != 64 \
            or record.get("train_transitions") != 2048:
        return False
    if not _is_finite_num(record.get("train_seconds")) \
            or float(record["train_seconds"]) < 0.0:
        return False
    wmd = record.get("world_model_diagnostics")
    if not isinstance(wmd, dict):
        return False
    for key in ("action_explained_latent_variance_fraction",
                "predictor_action_to_state_variance_ratio",
                "pred_mse_1step", "copy_latent_mse_1step",
                "pred_norm_mse"):
        if not _is_finite_num(wmd.get(key)):
            return False
    rep = record.get("representation_diagnostics")
    if not isinstance(rep, dict):
        return False
    for key in ("z_effective_rank", "h_effective_rank",
                "pred_z_effective_rank", "pred_h_effective_rank"):
        if not _is_finite_num(rep.get(key)):
            return False
    pc = record.get("reward_head_precheck")
    if not isinstance(pc, dict) or pc.get("finite") is not True:
        return False
    if pc.get("n") != int(cfg["pred_samples"]):
        return False
    for key in ("corr", "auc", "mse", "r2"):
        if not _is_finite_num(pc.get(key)):
            return False
    if int(pc.get("n_eat", -1)) + int(pc.get("n_non_eat", -1)) \
            != int(pc.get("n", -1)):
        return False
    perm = record.get("strict_view_permission_check")
    if not isinstance(perm, dict) or perm.get("passed") is not True:
        return False
    checks = perm.get("checks") or {}
    if not checks or not all(bool(v) for v in checks.values()):
        return False
    vhs = record.get("value_heads")
    expected_keys = {str(h) for h in VALUE_HIDDENS}
    if not isinstance(vhs, dict) or set(vhs.keys()) != expected_keys:
        return False
    for h in VALUE_HIDDENS:
        if not _value_head_record_ok(vhs[str(h)], h, cfg):
            return False
    before = record.get("model_param_digest_before_planning")
    after = record.get("model_param_digest_after_planning")
    if not (isinstance(before, str) and len(before) == 64
            and before == after
            and record.get("model_params_unchanged_after_planning") is True):
        return False
    if not _reuse_audit_ok(record):
        return False
    if not _is_finite_num(record.get("total_seed_seconds")) \
            or float(record["total_seed_seconds"]) < 0.0:
        return False
    return True


def _run_record_ok(run, option_id, cfg, seed):
    spec = OPTION_SPECS[option_id]
    if not isinstance(run, dict) or run.get("status") != "completed":
        return False
    if int(run.get("seed", -1)) != int(seed):
        return False
    if not _options_fields_match(run, option_id):
        return False
    wm = run.get("world_model") or {}
    if wm.get("selected_config_id") != SELECTED_CONFIG_ID \
            or wm.get("train_episodes") != 64 \
            or wm.get("train_transitions") != 2048 \
            or wm.get("capacity") != "default" \
            or wm.get("arm") != "residual" \
            or int(wm.get("param_count", -1)) != EXPECTED_WORLD_MODEL_PARAMS \
            or wm.get("train_kwargs") != WORLD_MODEL_SPEC["train_kwargs"]:
        return False
    m = run.get("metrics")
    if not _all_metrics_finite(m):
        return False
    if not _diagnostics_valid(run, option_id):
        return False
    digest = run.get("world_model_param_digest")
    if not (isinstance(digest, str) and len(digest) == 64):
        return False
    pellets = run.get("per_episode_pellets")
    eps_ok = (
        isinstance(pellets, list)
        and len(pellets) == int(cfg["plan_episodes"])
        and all(isinstance(x, int) and not isinstance(x, bool)
                and 0 <= x <= 64 for x in pellets))
    if not eps_ok:
        return False
    if abs(float(np.mean(pellets)) - float(m[METRIC_PLAN])) > 1e-12:
        return False
    dists = run.get("mean_distance_per_episode")
    if not (isinstance(dists, list)
            and len(dists) == int(cfg["plan_episodes"])
            and all(_is_finite_num(x) for x in dists)):
        return False
    if abs(float(np.mean(dists)) - float(m[METRIC_DIST])) > 1e-9:
        return False
    hist = run.get("action_histogram")
    if not (isinstance(hist, list) and len(hist) == 5
            and all(_is_finite_num(x) and float(x) >= 0.0 for x in hist)
            and abs(float(sum(hist)) - 1.0) <= 1e-9):
        return False
    if not _is_finite_num(run.get("plan_seconds")) \
            or float(run["plan_seconds"]) < 0.0:
        return False
    if spec["use_value_head"]:
        h = int(spec["value_head_hidden"])
        if run.get("value_head_reused_from") != f"value_heads.{h}":
            return False
        if int(run.get("value_head_train_count", -1)) != 1:
            return False
        vh_digest = run.get("value_head_param_digest")
        if not (isinstance(vh_digest, str) and len(vh_digest) == 64):
            return False
        if not _is_finite_num(run.get("value_head_train_seconds")) \
                or float(run["value_head_train_seconds"]) < 0.0:
            return False
    else:
        for key in ("value_head_reused_from", "value_head_train_count",
                    "value_head_param_digest", "value_head_train_seconds"):
            if run.get(key) is not None:
                return False
    return True


def validate_healthcheck(result, cfg=None):
    """Technical-only health-check validation (never a scientific gate)."""
    cfg = FIXED_CONFIG if cfg is None else cfg
    active_options, active_seeds = _active_scope("healthcheck")
    run_status = result.get("run_status", {}) or {}
    before = result.get("integrity_before", {}) or {}
    after = result.get("integrity_after", {}) or {}
    expected_count = len(active_options) * len(active_seeds)
    models = _models_for_result(result)
    model_ok = bool(
        len(models) == len(active_seeds)
        and all(_model_record_ok(m, cfg, seed)
                for m, seed in zip(models, active_seeds)))
    found = []
    record_ok = []
    for oid in active_options:
        runs = _runs_for_option(result, oid)
        for run in runs:
            found.append((oid, run.get("seed")))
            record_ok.append(_run_record_ok(
                run, oid, cfg, HEALTHCHECK_SEED))
    aligned = bool(
        len(found) == expected_count
        and all(seed == HEALTHCHECK_SEED for _, seed in found)
        and model_ok
        and all(_aligned(result, oid) for oid in active_options)
        and _models_aligned(result))
    checks = {
        "mode_is_healthcheck": bool(result.get("mode") == "healthcheck"),
        "run_status_complete": bool(run_status.get("complete")),
        "no_aborted_reason": bool(
            run_status.get("aborted_reason") is None),
        "not_exceeded": bool(not run_status.get("exceeded")),
        "wall_within_cap": bool(
            run_status.get("wall_seconds") is not None
            and float(run_status["wall_seconds"])
            <= float(cfg["max_seconds"])),
        "expected_runs_present": bool(aligned),
        "completed_runs_match": bool(
            int(run_status.get("completed_runs", -1)) == expected_count
            and int(run_status.get("planned_runs", -1)) == expected_count),
        "all_records_valid": bool(
            len(record_ok) == expected_count and all(record_ok)
            and model_ok),
        "reuse_audit_ok": bool(model_ok and _reuse_audit_ok(models[0])),
        "reward_precheck_finite": bool(
            model_ok
            and (models[0].get("reward_head_precheck") or {}).get(
                "finite") is True),
        "strict_view_permission_ok": bool(
            model_ok
            and (models[0].get("strict_view_permission_check") or {}).get(
                "passed") is True),
        "integrity_before_ok": _integrity_ok(before),
        "integrity_after_ok": _integrity_ok(after),
    }
    return {
        "passed": bool(all(checks.values())),
        "technical_only": True,
        "expected_runs": [
            {"seed": seed, "option_id": oid, "steps": cfg["steps"]}
            for oid in active_options for seed in active_seeds],
        "checks": checks,
        "note": "health-check runs are separate from the formal 21 planning "
                "runs; a failed health check stops expansion and no formal "
                "batch is run from partial checks",
    }


# ---------------------------------------------------------------------------
# Result construction and CLI
# ---------------------------------------------------------------------------

def _option_descriptor(option_id):
    spec = OPTION_SPECS[option_id]
    return {
        "option_id": option_id,
        "option_order_index": int(spec["option_order_index"]),
        "scorer": spec["scorer"],
        "value_head_hidden": spec["value_head_hidden"],
        "value_head_param_count": spec["value_head_param_count"],
        "use_value_head": bool(spec["use_value_head"]),
        "use_reward_head": bool(spec["use_reward_head"]),
        "reward_value_weight": spec["reward_value_weight"],
        "allow_reward": bool(spec["allow_reward"]),
        "score_definition": spec["score_definition"],
    }


def _new_result(mode, cfg, protocol_sha, script_sha, stage1_info,
                train_data, heldout):
    active_options, seeds = _active_scope(mode)
    planned = len(active_options) * len(seeds)
    if mode == "healthcheck":
        experiment = (
            "user-requested minimal Stage-2 health check: seed 139 on the "
            "frozen Stage-1 best world model (original residual) with all "
            "7 value-head/scoring planning options")
        note = (
            "Technical health check only; separate from the formal 21-run "
            "value-head/scoring comparison (fresh seeds 139-141; fixed "
            "Stage-1 original residual world model; 1 world-model training "
            "+ 3 value-head trainings + 7 planning options per seed). It "
            "verifies world model, value heads (64/128/256), reward head, "
            "reuse audit, strict view and planning pipeline without "
            "technical failure/timeout before expanding.")
    else:
        experiment = (
            "user-requested Stage-2 value-head capacity and planning-score "
            "comparison on the fixed Stage-1 best world model (original "
            "residual, 64 episodes, default 219,461 params) on fresh seeds "
            "139-141: 3 hidden sizes x 3 seeds value_only + reward_only + "
            "3 hidden sizes x 3 seeds reward_plus_value (beta=1.0) = 21 "
            "planning runs")
        note = (
            "Post-hoc, user-specified bounded Stage-2 check; NOT the frozen "
            "v2 pre-registered verdict. Fixed Stage-1 world model config "
            "(original = 64 episodes, capacity=default, 219,461 params, "
            "pred_residual=True, no SADL), 600 steps, batch 128, lr 3e-4, "
            "rollout_steps=0, sigreg_m=128. Per seed: one world model "
            "trained once; each value-head hidden (64/128/256) trained "
            "once and shared by value_only + reward_plus_value (beta=1.0); "
            "reward_only uses the model's pre-action reward head and is "
            "run once. Primary descriptive metric is mean "
            "planning_pellets_per_episode ↑; no 0.75 floor, no p-value or "
            "per-seed gate; diagnostics never gate.")
    option_results = {
        oid: {
            "option_id": oid,
            "option": _option_descriptor(oid),
            "runs": [],
            "summary": {},
            "cost_summary": {},
        } for oid in active_options
    }
    return {
        "mode": mode,
        "experiment": experiment,
        "note": note,
        "protocol_file": PROTOCOL_REL,
        "protocol_sha256": protocol_sha,
        "script_file": "examples/sadl_valuehead_planning_compare.py",
        "script_sha256": script_sha,
        "stage1_selection": stage1_info,
        "world_model_fixed_spec": dict(WORLD_MODEL_SPEC),
        "seeds": list(seeds),
        "fixed_config": dict(cfg),
        "option_order": list(active_options),
        "options": {
            oid: _option_descriptor(oid) for oid in active_options},
        "config": {
            "world_model": {
                "fixed_selected_config_id": SELECTED_CONFIG_ID,
                "train_episodes": 64,
                "train_ep_len": cfg["train_ep_len"],
                "train_seed": cfg["train_seed"],
                "train_transitions": int(train_data["actions"].size),
                "capacity": "default",
                "param_count": EXPECTED_WORLD_MODEL_PARAMS,
                "reward_head_param_count": EXPECTED_REWARD_HEAD_PARAMS,
                "arm": "residual",
                "train_kwargs": dict(WORLD_MODEL_SPEC["train_kwargs"]),
                "architecture": (
                    "TinyJEPA default enc 1024-128-64-32, pred 37-64-32, "
                    "reward 37-64-1, dec 32-64-1024, pellet/agenth 32-32-2"),
                "steps": cfg["steps"],
                "batch": cfg["batch"],
                "lr": cfg["lr"],
                "optimizer": "Adam (train.py default)",
                "sigreg_m": cfg["sigreg_m"],
                "rollout_steps": cfg["rollout_steps"],
                "train_on_data_called_once_per_seed": True,
                "not_reselected_in_stage2": True,
            },
            "heldout_data": {
                "episodes": cfg["eval_episodes"],
                "ep_len": cfg["eval_ep_len"],
                "seed": cfg["eval_seed"],
                "transitions": int(heldout["actions"].size),
            },
            "value_head": {
                "target": "proximity exp(-||pellet-agent||^2/(2*sigma^2)) "
                          "from TRAINING labels only",
                "sigma": cfg["value_sigma"],
                "imagined_latents": cfg["value_imagined"],
                "max_rollout": cfg["value_max_rollout"],
                "fit_steps": cfg["value_steps"],
                "batch": cfg["value_batch"],
                "lr": cfg["value_lr"],
                "seed": cfg["value_seed"],
                "hiddens": list(cfg["value_hiddens"]),
                "param_counts": {
                    str(h): int(EXPECTED_VALUE_HEAD_PARAMS[int(h)])
                    for h in cfg["value_hiddens"]},
                "trained_once_per_hidden_per_seed": True,
                "shared_between_scorers": [
                    "value_only", "reward_plus_value"],
            },
            "planning": {
                "episodes": cfg["plan_episodes"],
                "ep_len": cfg["plan_ep_len"],
                "plan_seed": cfg["plan_seed"],
                "seed_formula": (
                    "(plan_seed*100003 + ep*1009 + step) % (2**31-1)"),
                "planner": "latent_cem (strict _PlanningModelView)",
                "horizon": cfg["plan_horizon"],
                "n_samples": cfg["plan_n_samples"],
                "n_elite": cfg["plan_n_elite"],
                "n_iters": cfg["plan_n_iters"],
                "gamma": cfg["plan_gamma"],
                "value_score_mode": cfg["value_score_mode"],
                "reward_score_mode": cfg["reward_score_mode"],
                "reward_value_weight_beta": cfg["reward_value_weight"],
                "beta_swept": False,
                "horizon_swept": False,
                "reward_input_indexing": (
                    "pre-action [z_t, one_hot(a_t)]: z_0=enc(frame), "
                    "z_{t+1}=pred(z_t,a_t); R(z_t,a_t) for t=0..H-1"),
                "strict_view": {
                    "value_only": "encode + nets['pred'] only "
                                  "(allow_reward=False)",
                    "reward_only": "encode + nets['pred'] + nets['reward'] "
                                   "(allow_reward=True)",
                    "reward_plus_value": "encode + nets['pred'] + "
                                         "nets['reward'] (allow_reward=True)",
                },
                "candidate_rollouts_per_decision": (
                    cfg["plan_n_samples"] * cfg["plan_n_iters"]),
                "action_budget_per_option": (
                    cfg["plan_episodes"] * cfg["plan_ep_len"]),
                "uses_forbidden_shortcuts": False,
            },
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "git_commit": v2._git_commit(),
        },
        "run_status": {
            "max_seconds": cfg["max_seconds"],
            "exceeded": False,
            "completed_runs": 0,
            "planned_runs": planned,
            "complete": False,
            "wall_seconds": None,
            "runs_wall_seconds": None,
            "aborted_reason": None,
        },
        "integrity_before": _integrity_snapshot(),
        "models": [],
        "option_results": option_results,
        "analysis": None,
        "decision": None,
        "integrity_after": None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--healthcheck", action="store_true",
                        help="run the separate 7-option technical health "
                             "check at seed 139")
    parser.add_argument("--out", default=None,
                        help="output JSON path (default: results.json for "
                             "formal, healthcheck.json for --healthcheck)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    mode = "healthcheck" if args.healthcheck else "formal"
    out_path = args.out
    if out_path is None:
        out_path = os.path.join(
            ROOT, HEALTHCHECK_REL if mode == "healthcheck" else RESULTS_REL)
    if os.path.exists(out_path) and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite existing {out_path} without --overwrite")

    protocol_path = os.path.join(ROOT, PROTOCOL_REL)
    if not os.path.exists(protocol_path):
        raise SystemExit(f"missing pre-registered protocol {PROTOCOL_REL}")
    protocol_sha = _sha(protocol_path)
    script_sha = _sha(os.path.abspath(__file__))

    try:
        stage1_info = _load_verified_stage1()
    except Exception as e:
        raise SystemExit(
            f"frozen Stage-1 selection verification failed: {e}")

    integrity_before = _integrity_snapshot()
    if not _integrity_ok(integrity_before):
        raise SystemExit(
            "frozen historical sha256 mismatch before run; refusing to run")

    cfg = FIXED_CONFIG
    print(f"Stage-1 frozen selection verified: {SELECTED_CONFIG_ID} "
          f"(64 ep, default 219,461 params, residual; "
          f"source sha256 {STAGE1_RESULTS_SHA256})", flush=True)
    t_start = time.time()
    print(f"collecting training data: {cfg['train_episodes']} x "
          f"{cfg['train_ep_len']} (seed {cfg['train_seed']})", flush=True)
    train_data = collect_episodes(
        cfg["train_episodes"], cfg["train_ep_len"], seed=cfg["train_seed"])
    print(f"collecting heldout data: {cfg['eval_episodes']} x "
          f"{cfg['eval_ep_len']} (seed {cfg['eval_seed']})", flush=True)
    heldout = collect_episodes(
        cfg["eval_episodes"], cfg["eval_ep_len"], seed=cfg["eval_seed"])

    result = _new_result(
        mode, cfg, protocol_sha, script_sha, stage1_info, train_data,
        heldout)
    active_options, seeds = _active_scope(mode)

    t_run_start = time.time()
    aborted_reason = None
    exceeded = False
    for seed in seeds:
        elapsed = time.time() - t_run_start
        if elapsed > cfg["max_seconds"]:
            exceeded = True
            aborted_reason = (
                "wall_seconds_exceeded_before_run: "
                f"{elapsed:.3f}s > {cfg['max_seconds']}s")
            print("  " + aborted_reason + "; stopping", flush=True)
            break
        try:
            model_record, runs = _run_seed(cfg, train_data, heldout, seed)
        except Exception as e:  # stop the whole batch immediately
            aborted_reason = f"run_error at seed={seed}: {e!r}"
            print("  " + aborted_reason + "; stopping", flush=True)
            result["models"].append(
                {"seed": int(seed), "status": "error", "error": repr(e)})
            break

        result["models"].append(model_record)
        for run in runs:
            oid = run["option_id"]
            result["option_results"][oid]["runs"].append(run)
        result["run_status"]["completed_runs"] += len(runs)

        vhs = model_record["value_heads"]
        pc = model_record["reward_head_precheck"]
        print(
            f"=== seed {seed}: train={model_record['train_seconds']:.2f}s "
            f"params={model_record['param_count']} "
            f"vheads(64/128/256)="
            f"{vhs['64']['train_seconds']:.2f}/"
            f"{vhs['128']['train_seconds']:.2f}/"
            f"{vhs['256']['train_seconds']:.2f}s "
            f"reward_corr={pc['corr']:.3f} reward_auc={pc['auc']:.3f} "
            f"reward_r2={pc['r2']:.3f} "
            f"pred_norm="
            f"{model_record['world_model_diagnostics']['pred_norm_mse']:.4f} "
            f"===", flush=True)
        for run in runs:
            m = run["metrics"]
            d = run["diagnostics"]
            vr = "n/a" if d[METRIC_VALUE_REAL] is None \
                else f"{d[METRIC_VALUE_REAL]:.3f}"
            vi = "n/a" if d[METRIC_VALUE_IMAG] is None \
                else f"{d[METRIC_VALUE_IMAG]:.3f}"
            print(
                f"  {run['option_id']:24s} "
                f"pellets={m[METRIC_PLAN]:.3f} "
                f"dist={m[METRIC_DIST]:.2f} "
                f"v_real={vr} v_imag={vi} "
                f"plan={run['plan_seconds']:.2f}s", flush=True)

        elapsed = time.time() - t_run_start
        if elapsed > cfg["max_seconds"]:
            exceeded = True
            aborted_reason = (
                "wall_seconds_exceeded_after_run: "
                f"{elapsed:.3f}s > {cfg['max_seconds']}s")
            print("  " + aborted_reason + "; stopping", flush=True)
            break

    for oid in active_options:
        cell = result["option_results"][oid]
        runs = cell["runs"]
        cell["summary"] = v2._summary_numeric(runs)
        cell["cost_summary"] = v2._cost_summary(runs)

    expected_ok = bool(
        _models_aligned(result)
        and all(_aligned(result, oid) for oid in active_options))
    status = result["run_status"]
    complete = bool(
        aborted_reason is None and not exceeded
        and status["completed_runs"] == status["planned_runs"]
        and expected_ok)
    status["complete"] = complete
    status["exceeded"] = bool(exceeded)
    status["aborted_reason"] = aborted_reason
    status["wall_seconds"] = float(time.time() - t_start)
    status["runs_wall_seconds"] = float(time.time() - t_run_start)
    status["note_if_incomplete"] = (
        None if complete else
        "incomplete batch; no retry/fill/selection is performed")

    analysis = compute_analysis(result)
    result["analysis"] = analysis
    if mode == "healthcheck":
        result["decision"] = None
        result["integrity_after"] = _integrity_snapshot()
        result["healthcheck"] = validate_healthcheck(result, cfg)
    else:
        result["decision"] = decide(result, analysis)
        result["integrity_after"] = _integrity_snapshot()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, allow_nan=False)
    print(f"wrote {out_path}")

    if mode == "healthcheck":
        hc = result["healthcheck"]
        print("\n=== health check (technical only) ===")
        print("passed:", hc["passed"])
        for key, val in hc["checks"].items():
            print(f"  {key}: {val}")
        print("status:", json.dumps(status))
        after = result["integrity_after"]
        print("integrity after:",
              after["frozen_key_files_all_unchanged"],
              after["prior_screening_historical_hashes"].get(
                  "all_unchanged"),
              after["prior_screening_historical_hashes"].get("count"))
        if not hc["passed"]:
            raise SystemExit(2)
        return

    print("\n=== summary by option (mean +/- std over seeds 139-141) ===")
    for oid in OPTION_ORDER:
        cell = result["option_results"][oid]
        entry = analysis["by_option"][oid]
        if not entry["aligned"]:
            print(f"[{oid}] (incomplete)")
            continue
        m = entry["metrics"]
        d = entry["diagnostics"]
        vr = d[METRIC_VALUE_REAL]
        vi = d[METRIC_VALUE_IMAG]
        vr_text = ("n/a" if vr is None
                   else f"{vr['mean']:.4f} +/- {vr['std']:.4f}")
        vi_text = ("n/a" if vi is None
                   else f"{vi['mean']:.4f} +/- {vi['std']:.4f}")
        print(f"[{oid}] hidden={OPTION_SPECS[oid]['value_head_hidden']}")
        print(f"    {METRIC_PLAN:36s} "
              f"{m[METRIC_PLAN]['mean']:.4f} +/- "
              f"{m[METRIC_PLAN]['std']:.4f}")
        print(f"    {METRIC_DIST:36s} "
              f"{m[METRIC_DIST]['mean']:.4f} +/- "
              f"{m[METRIC_DIST]['std']:.4f}")
        print(f"    {METRIC_VALUE_REAL:36s} {vr_text}")
        print(f"    {METRIC_VALUE_IMAG:36s} {vi_text}")
    ml = analysis["model_level"]
    if ml["aligned"]:
        print("\nmodel-level diagnostics (mean over seeds):")
        for key, stats in ml["world_model_metrics"].items():
            print(f"    {key:44s} {stats['mean']:.4f} +/- "
                  f"{stats['std']:.4f}")
        for key, stats in ml["reward_head_metrics"].items():
            print(f"    {key:44s} {stats['mean']:.4f} +/- "
                  f"{stats['std']:.4f}")
    print("\ndecision:", json.dumps(result["decision"]))
    print("status:", json.dumps(status))
    after = result["integrity_after"]
    print("integrity after:",
          after["frozen_key_files_all_unchanged"],
          after["prior_screening_historical_hashes"].get("all_unchanged"),
          after["prior_screening_historical_hashes"].get("count"))


if __name__ == "__main__":
    main()
