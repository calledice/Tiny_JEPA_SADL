"""Stage 3: predictor-oracle planning decomposition on frozen Stage-2 models.

Pre-registered bounded diagnostic on fresh seeds 139-141.  It fixes the
Stage-1-selected world model (``original`` residual: 64 episodes / 2048
transitions, default 219,461 params) and the two best Stage-2 planning options
(``value_only_h256`` and ``reward_plus_value_h64``; beta=1.0; same fixed CEM).
Stage 2 did not persist model checkpoints, so each seed's world model and the
two needed value heads are reconstructed with the EXACT Stage-2 configuration
and seed, and every reconstructed model/head/learned-plan field is compared
value-by-value with the frozen Stage-2 results; any mismatch aborts before
any oracle run.  This is reconstruction, NOT a new model variant.

For each option x seed, evaluate two dynamics arms (2 options x 2 dynamics x
3 seeds = 12 planning runs):
  * learned: existing Stage-2 predictor transitions (deployable);
  * oracle_dynamics: diagnostic only, NOT deployable.  The exact same
    ``plan_latent_cem`` code path, decision seeds, candidate-action space and
    budget, value head, reward head, and value/reward scoring are used; the
    ONLY replacement is that each predictor latent transition is produced by
    cloning the current decision-time OrbyWorld snapshot for every CEM
    candidate, stepping the candidate action through real ``OrbyWorld.step``,
    rendering the true next frame, and re-encoding it with the online encoder
    to obtain the true next latent.  Candidate worlds reset to the current
    decision snapshot at each CEM iteration and persist across horizon steps
    within an iteration.

Sole primary criterion: mean ``planning_pellets_per_episode ↑`` over seeds;
report the oracle_minus_learned mean difference.  No 0.75 floor, no p-value,
no per-seed-count threshold.  ``planning_mean_distance_px ↓``,
value/reward diagnostics, stepwise oracle-vs-learned action agreement and
oracle transition counts are auxiliary diagnostics only.

Pre-registered descriptive verdicts (TIE_TOL = 1e-12):
  * per option: diff = mean(oracle pellets) - mean(learned pellets);
    positive iff diff > 1e-12;
  * both options positive -> ORACLE_DYNAMICS_IMPROVES_BOTH_SCORERS;
  * exactly one positive -> ORACLE_DYNAMICS_IMPROVES_ONE_SCORER;
  * neither positive -> ORACLE_DYNAMICS_IMPROVES_NEITHER_SCORER.
Predictor-error contribution code follows the same mapping:
  both  -> PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_BOTH_SCORERS
  one   -> PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_ONE_SCORER
  none  -> PREDICTOR_DYNAMICS_ERROR_NOT_LIMITING_PLANNING_UNDER_SELECTED_SCORERS

Wall-clock cap: 1200 s for the formal batch including data collection.
Health check (--healthcheck): seed 139, both options x both dynamics = 4
planning runs, written separately to healthcheck.json.  The formal batch
reruns all 12 runs including seed 139; healthcheck_parity.json compares the
seed-139 records field-by-field (expected max diff 0.0; timings excluded).

Run (pure NumPy, PYTHONIOENCODING=utf-8):

    /c/ProgramData/miniforge3/python examples/sadl_predictor_oracle_decomp.py \\
        --healthcheck \\
        --out experiments/sadl_predictor_oracle_decomp/healthcheck.json \\
        2>&1 | tee experiments/sadl_predictor_oracle_decomp/healthcheck.log

    /c/ProgramData/miniforge3/python examples/sadl_predictor_oracle_decomp.py \\
        --out experiments/sadl_predictor_oracle_decomp/results.json \\
        2>&1 | tee experiments/sadl_predictor_oracle_decomp/run.log
"""

from __future__ import annotations

import argparse
import copy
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
import sadl_planning_recheck as rk  # noqa: E402
import sadl_v2_compare as v2  # noqa: E402
import sadl_valuehead_planning_compare as vp  # noqa: E402
from tiny_jepa._orby import OrbyWorld, collect_episodes  # noqa: E402
from tiny_jepa.model import one_hot  # noqa: E402
from tiny_jepa.planning_latent import plan_latent_cem  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

EXP_DIR_REL = "experiments/sadl_predictor_oracle_decomp"
PROTOCOL_REL = EXP_DIR_REL + "/protocol.md"
RESULTS_REL = EXP_DIR_REL + "/results.json"
HEALTHCHECK_REL = EXP_DIR_REL + "/healthcheck.json"

STAGE2_EXP_DIR_REL = "experiments/sadl_valuehead_planning_compare"
STAGE2_RESULTS_REL = STAGE2_EXP_DIR_REL + "/results.json"
STAGE2_RESULTS_SHA256 = (
    "583e64585500e047972ffce8ed8fcec05856fba580833ced64013cc5d9dc8c96")
STAGE2_PROTOCOL_REL = STAGE2_EXP_DIR_REL + "/protocol.md"
STAGE2_PROTOCOL_SHA256 = (
    "088d3cc598581a0bef76a207f1084652f5255df2284f53a5311ea481b50e3b71")
STAGE2_SCRIPT_REL = "examples/sadl_valuehead_planning_compare.py"
STAGE2_SCRIPT_SHA256 = (
    "617e5522605962ed30dcb9b792e175e241f6d4dfdad8f067d77795e0436cb587")

SEEDS = [139, 140, 141]
HEALTHCHECK_SEED = 139
SELECTED_OPTIONS = ["value_only_h256", "reward_plus_value_h64"]
DYNAMICS_ORDER = ["learned", "oracle_dynamics"]
VALUE_HIDDENS = [64, 256]
CELL_ORDER = [
    f"{oid}::{dyn}" for oid in SELECTED_OPTIONS for dyn in DYNAMICS_ORDER]

EXPECTED_WORLD_MODEL_PARAMS = vp.EXPECTED_WORLD_MODEL_PARAMS
EXPECTED_VALUE_HEAD_PARAMS = {
    64: vp.EXPECTED_VALUE_HEAD_PARAMS[64],
    256: vp.EXPECTED_VALUE_HEAD_PARAMS[256],
}
EXPECTED_REWARD_HEAD_PARAMS = vp.EXPECTED_REWARD_HEAD_PARAMS
WORLD_MODEL_SPEC = dict(vp.WORLD_MODEL_SPEC)

# Exact Stage-2 config, except the two value heads needed here are 64 and 256
# (Stage-2 trained 64/128/256 and selected h256/h64), and the wall cap is
# 1200 s for this 12-run stage.
FIXED_CONFIG = dict(vp.FIXED_CONFIG)
FIXED_CONFIG["value_hiddens"] = list(VALUE_HIDDENS)
FIXED_CONFIG["max_seconds"] = 1200.0
FIXED_CONFIG["dynamics_order"] = list(DYNAMICS_ORDER)
FIXED_CONFIG["selected_options"] = list(SELECTED_OPTIONS)

# Frozen Stage-2 selections and exact model/head digests (verified against
# the frozen Stage-2 results.json before any reconstruction/oracle work).
EXPECTED_STAGE2_BEST_VALUE_ONLY = "value_only_h256"
EXPECTED_STAGE2_BEST_REWARD_PLUS_VALUE = "reward_plus_value_h64"
EXPECTED_STAGE2_BEST_OVERALL = "reward_plus_value_h64"
EXPECTED_STAGE2_MEANS = {
    "value_only_h256": 0.3333333333333333,
    "reward_plus_value_h64": 0.34722222222222215,
}
EXPECTED_STAGE2_MODEL_DIGESTS = {
    139: "788f8fa6d30efb3e5072ec16d7bd74fc39b97b75d42688e138a22147381049e3",
    140: "78224b0d5d6eaa7d36d8545fa3c0aec9d640f08d5a2ff616b3841e9ec11516f4",
    141: "4cc3ac1630a21fc94b261dc17c9a175ac22235e9fa5e477a38cb971cb24128e4",
}
EXPECTED_STAGE2_VALUE_HEAD_DIGESTS = {
    139: {
        "64": "31ced7af618d4e0763be3c694c0c3d5ba39943a891fbffe0e7cb83b3d1fcfa3f",
        "256": "7b245cc97590e537052aeb8f88f590f0b3cc11efa8a714c1ed934964d606f24d",
    },
    140: {
        "64": "a91bfdc8fd6b535bbded41c1263ffa0e485424cb6aeb594fae6e71b031a8f9ac",
        "256": "20e02d069941aede0f8f40391f0fbda31a9e9c495262f65a53c220eab3e79fbe",
    },
    141: {
        "64": "181dc6e1922373c7fc40af08083d1b89cb4f09e3a574a438b3d74ecbdc535c4b",
        "256": "76d049090ed87e250473107d38303ae3cced1272b07d573cb97291ff7cca0b38",
    },
}

TIE_TOL = 1e-12
OPTION_SPECS = {oid: dict(vp.OPTION_SPECS[oid]) for oid in SELECTED_OPTIONS}

METRIC_PLAN = vp.METRIC_PLAN
METRIC_DIST = vp.METRIC_DIST
METRIC_VALUE_REAL = vp.METRIC_VALUE_REAL
METRIC_VALUE_IMAG = vp.METRIC_VALUE_IMAG
METRIC_REWARD_CORR = vp.METRIC_REWARD_CORR
METRIC_REWARD_AUC = vp.METRIC_REWARD_AUC
METRIC_REWARD_R2 = vp.METRIC_REWARD_R2
METRIC_REWARD_MSE = vp.METRIC_REWARD_MSE
METRIC_PRED = vp.METRIC_PRED
METRIC_PRED_RAW = vp.METRIC_PRED_RAW
METRIC_COPY_RAW = vp.METRIC_COPY_RAW
METRIC_AGREEMENT = "stepwise_action_agreement_vs_learned"

MODEL_NET_ORDER = vp.MODEL_NET_ORDER

# All 49 files pinned by Stage 2 PLUS all 19 committed Stage-2 artifacts,
# scripts and tests (68 entries total).  The 48 historical hashes must also
# remain unchanged.  Local __pycache__ files are not part of version control.
STAGE2_FROZEN_FILES = {
    "examples/sadl_valuehead_planning_compare.py":
        "617e5522605962ed30dcb9b792e175e241f6d4dfdad8f067d77795e0436cb587",
    "tests/test_sadl_valuehead_planning_compare.py":
        "52ddeb2cf174360c1a0701cfacc8090c86aa802c0a684a2f4b80fcdeb20622f5",
    "tests/test_sadl_valuehead_planning_compare_artifacts.py":
        "164c9bc4ecf2d18c36b048502b7e0c6b64c03c36944a4c3e0ecf2b18633a5fe6",
    "experiments/sadl_valuehead_planning_compare/protocol.md":
        "088d3cc598581a0bef76a207f1084652f5255df2284f53a5311ea481b50e3b71",
    "experiments/sadl_valuehead_planning_compare/results.json":
        "583e64585500e047972ffce8ed8fcec05856fba580833ced64013cc5d9dc8c96",
    "experiments/sadl_valuehead_planning_compare/healthcheck.json":
        "98a06890a5eb612b4af2ce2ef9bc6555f29a5af9c8cc379d9c6e65747a3e6381",
    "experiments/sadl_valuehead_planning_compare/healthcheck_parity.json":
        "5097cd94e1ce9dffa99074641b25af62ea9aee0f6b60fcbc1144d0842567e20f",
    "experiments/sadl_valuehead_planning_compare/report.md":
        "3b22438b809895eabb11c869376e35292cd12ba6e30b4113bce73212b0c36fcc",
    "experiments/sadl_valuehead_planning_compare/make_summary.py":
        "2f5a114d2719e74fb7a1eee9d6dab5fc6af0cc31857bce8922458a9d9ddecafa",
    "experiments/sadl_valuehead_planning_compare/summary_table.csv":
        "0abab2804be41d46ae9b2996d9630f8fce2d71ceb3f95ee84ba01da1a405b759",
    "experiments/sadl_valuehead_planning_compare/per_seed_metrics.csv":
        "130644b443196c136c1ba69b9c645efd8e80cc28210b95232e8ea0a6a9cfec8b",
    "experiments/sadl_valuehead_planning_compare/value_head_diagnostics.csv":
        "e8332271eeb38a189f43b7ecc9ad8c827337f0bc9a06f08bb379cd95c8cd85b0",
    "experiments/sadl_valuehead_planning_compare/reward_head_diagnostics.csv":
        "f4f9048d81c1489581239bf9cbf39901a47fca6fb84a551aa0274d7f85833d31",
    "experiments/sadl_valuehead_planning_compare/model_diagnostics.csv":
        "e5f142dbae070773cd739fea32fe156284ed0837b86410d12b98db36273ad51f",
    "experiments/sadl_valuehead_planning_compare/valuehead_planning_summary.png":
        "9fd50daf393f08107ae686af1b49d5d8bbbe3a2f1bab1f51b96043e58b209e1c",
    "experiments/sadl_valuehead_planning_compare/run.log":
        "ff0138fbdda4dd6bb8bbf59dac2d0761ccf9224eba72bb25207190bd5c28fe99",
    "experiments/sadl_valuehead_planning_compare/healthcheck.log":
        "eb5ebfb198b5363dbb2993169e582ac4c5dfb82589024b8bab9c7af0879b6c54",
    "experiments/sadl_valuehead_planning_compare/make_summary.log":
        "0d5d125fc8a712b1df5129be90c9ae79cad91b9999707261e35499c190dc4028",
    "experiments/sadl_valuehead_planning_compare/test_run.log":
        "c3c4bc7854c7c6c481f7db9a6fe5831a651de5763b0ec74e4ec0f740ce3cbe5c",
}
FROZEN_HASHES = dict(vp.FROZEN_HASHES)
FROZEN_HASHES.update(STAGE2_FROZEN_FILES)
EXPECTED_FROZEN_COUNT = 68
EXPECTED_PRIOR_SCREEN_COUNT = 48

_sha = rk._sha


# ---------------------------------------------------------------------------
# Numeric / serialization helpers
# ---------------------------------------------------------------------------

def _safe_float(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def _is_finite_num(x):
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(float(x)))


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


def _compare_exact(a, b, prefix=""):
    """Recursive exact JSON-payload comparison with numeric diff tracking."""
    issues = []
    diffs = []
    n_numeric = [0]

    def rec(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            if set(x.keys()) != set(y.keys()):
                only_x = sorted(set(x.keys()) - set(y.keys()))
                only_y = sorted(set(y.keys()) - set(x.keys()))
                issues.append(
                    f"{path}:keys only_a={only_x} only_b={only_y}")
            for key in sorted(set(x.keys()) & set(y.keys())):
                rec(x[key], y[key], f"{path}.{key}" if path else str(key))
            return
        if isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                issues.append(f"{path}:len {len(x)}!={len(y)}")
            for i, (u, v) in enumerate(zip(x, y)):
                rec(u, v, f"{path}[{i}]")
            return
        is_bool_x = isinstance(x, bool)
        is_bool_y = isinstance(y, bool)
        if is_bool_x or is_bool_y:
            if x is not y:
                issues.append(f"{path}:bool {x!r}!={y!r}")
            return
        is_num_x = isinstance(x, (int, float))
        is_num_y = isinstance(y, (int, float))
        if is_num_x and is_num_y:
            xf, yf = float(x), float(y)
            if not (math.isfinite(xf) and math.isfinite(yf)):
                issues.append(f"{path}:nonfinite")
                return
            n_numeric[0] += 1
            d = abs(xf - yf)
            diffs.append(d)
            if xf != yf:
                issues.append(f"{path}:{xf!r}!={yf!r}")
            return
        if type(x) is not type(y) or x != y:
            issues.append(f"{path}:value {x!r}!={y!r}")

    rec(a, b, prefix)
    max_diff = max(diffs) if diffs else 0.0
    return {
        "n_numeric_fields": int(n_numeric[0]),
        "max_abs_diff": float(max_diff),
        "all_exact": bool(not issues and all(d == 0.0 for d in diffs)),
        "issues": issues[:20],
    }


def _wm_dict():
    return {
        "selected_config_id": "original",
        "train_episodes": 64,
        "train_transitions": 2048,
        "capacity": "default",
        "arm": "residual",
        "param_count": EXPECTED_WORLD_MODEL_PARAMS,
        "train_kwargs": dict(WORLD_MODEL_SPEC["train_kwargs"]),
    }


# ---------------------------------------------------------------------------
# Frozen integrity snapshot
# ---------------------------------------------------------------------------

def _integrity_snapshot():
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
            prior["all_unchanged"] = bool(prior["files"] and changed == 0)
        except Exception as e:  # pragma: no cover - diagnostic only
            prior["error"] = repr(e)
    return {
        "frozen_key_files": frozen,
        "frozen_key_files_count": len(frozen),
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
        frozen
        and int(snap.get("frozen_key_files_count", 0)) == EXPECTED_FROZEN_COUNT
        and prior.get("all_unchanged")
        and int(prior.get("count", 0)) == EXPECTED_PRIOR_SCREEN_COUNT)


# ---------------------------------------------------------------------------
# Frozen Stage-2 selection verification
# ---------------------------------------------------------------------------

def validate_stage2_selection(stage2, stage2_sha):
    """Verify Stage-2 frozen SHA, selected original model and selected options."""
    if stage2_sha != STAGE2_RESULTS_SHA256:
        raise ValueError(
            f"Stage-2 results sha256 {stage2_sha!r} != frozen "
            f"{STAGE2_RESULTS_SHA256!r}")
    if not isinstance(stage2, dict) or stage2.get("mode") != "formal":
        raise ValueError("Stage-2 results are not formal mode")
    rs = stage2.get("run_status") or {}
    if not rs.get("complete"):
        raise ValueError("Stage-2 formal run is not complete")
    if int(rs.get("planned_runs", -1)) != 21 \
            or int(rs.get("completed_runs", -1)) != 21:
        raise ValueError("Stage-2 expected 21/21 planning runs")
    if rs.get("aborted_reason") is not None or rs.get("exceeded"):
        raise ValueError("Stage-2 run had aborted_reason or exceeded cap")
    if [int(s) for s in stage2.get("seeds", [])] != [139, 140, 141]:
        raise ValueError("Stage-2 seeds are not [139,140,141]")
    if stage2.get("world_model_fixed_spec") != vp.WORLD_MODEL_SPEC:
        raise ValueError("Stage-2 world_model_fixed_spec mismatch")
    if stage2.get("fixed_config") != vp.FIXED_CONFIG:
        raise ValueError("Stage-2 fixed_config mismatch")
    decision = stage2.get("decision") or {}
    if decision.get("complete") is not True:
        raise ValueError("Stage-2 decision is not complete")
    best_vo = (decision.get("best_value_only_option") or {}).get(
        "selected_option_id")
    best_rpv = (decision.get("best_reward_plus_value_option") or {}).get(
        "selected_option_id")
    best_all = (decision.get("best_overall_option") or {}).get(
        "selected_option_id")
    if best_vo != EXPECTED_STAGE2_BEST_VALUE_ONLY:
        raise ValueError(
            f"Stage-2 best value_only option {best_vo!r} != frozen "
            f"{EXPECTED_STAGE2_BEST_VALUE_ONLY!r}")
    if best_rpv != EXPECTED_STAGE2_BEST_REWARD_PLUS_VALUE:
        raise ValueError(
            f"Stage-2 best reward_plus_value option {best_rpv!r} != frozen "
            f"{EXPECTED_STAGE2_BEST_REWARD_PLUS_VALUE!r}")
    if best_all != EXPECTED_STAGE2_BEST_OVERALL:
        raise ValueError(
            f"Stage-2 best overall option {best_all!r} != frozen "
            f"{EXPECTED_STAGE2_BEST_OVERALL!r}")
    means = decision.get("mean_pellets_by_option") or {}
    for oid, expected in EXPECTED_STAGE2_MEANS.items():
        if oid not in means or not _is_finite_num(means.get(oid)):
            raise ValueError(f"Stage-2 missing mean for {oid}")
        if abs(float(means[oid]) - float(expected)) > TIE_TOL:
            raise ValueError(
                f"Stage-2 mean {oid}={means[oid]!r} != frozen {expected!r}")

    opt_results = stage2.get("option_results") or {}
    for oid in SELECTED_OPTIONS:
        runs = ((opt_results.get(oid) or {}).get("runs") or [])
        if [int(r.get("seed", -1)) for r in runs] != [139, 140, 141]:
            raise ValueError(f"Stage-2 runs missing/misaligned for {oid}")

    models = {int(m.get("seed", -1)): m
              for m in (stage2.get("models") or [])
              if m.get("status") == "completed"}
    if sorted(models.keys()) != [139, 140, 141]:
        raise ValueError("Stage-2 model records missing/misaligned")
    for seed in (139, 140, 141):
        m = models[seed]
        digest = m.get("model_param_digest_before_planning")
        if digest != EXPECTED_STAGE2_MODEL_DIGESTS[seed]:
            raise ValueError(
                f"Stage-2 seed {seed} model digest {digest!r} != frozen "
                f"{EXPECTED_STAGE2_MODEL_DIGESTS[seed]!r}")
        vhs = m.get("value_heads") or {}
        for h in ("64", "256"):
            vd = ((vhs.get(h) or {}).get("param_digest_before_planning"))
            if vd != EXPECTED_STAGE2_VALUE_HEAD_DIGESTS[seed][h]:
                raise ValueError(
                    f"Stage-2 seed {seed} h{h} value head digest {vd!r} "
                    f"!= frozen "
                    f"{EXPECTED_STAGE2_VALUE_HEAD_DIGESTS[seed][h]!r}")

    return {
        "source_file": STAGE2_RESULTS_REL,
        "source_sha256": stage2_sha,
        "stage2_protocol_file": STAGE2_PROTOCOL_REL,
        "stage2_protocol_sha256": STAGE2_PROTOCOL_SHA256,
        "stage2_script_file": STAGE2_SCRIPT_REL,
        "stage2_script_sha256": STAGE2_SCRIPT_SHA256,
        "selected_world_model_config_id": "original",
        "selected_world_model_param_count": EXPECTED_WORLD_MODEL_PARAMS,
        "selected_world_model_train_episodes": 64,
        "selected_world_model_train_transitions": 2048,
        "selected_world_model_capacity": "default",
        "selected_world_model_arm": "residual",
        "selected_options": list(SELECTED_OPTIONS),
        "best_value_only_option": best_vo,
        "best_reward_plus_value_option": best_rpv,
        "best_overall_option": best_all,
        "stage2_means_frozen": {
            oid: float(means[oid]) for oid in SELECTED_OPTIONS},
        "stage2_value_head_hiddens_used": list(VALUE_HIDDENS),
        "not_reselected": True,
        "stage2_models_persisted_in_results_json": False,
        "reconstruction_mode": (
            "exact_stage2_config_and_seed_reconstruction_with_value_by_value_"
            "parity_check; not a new model variant"),
        "expected_stage2_model_digests": {
            str(k): v for k, v in EXPECTED_STAGE2_MODEL_DIGESTS.items()},
        "expected_stage2_value_head_digests": {
            str(k): dict(v) for k, v in
            EXPECTED_STAGE2_VALUE_HEAD_DIGESTS.items()},
    }


def _load_verified_stage2():
    path = os.path.join(ROOT, STAGE2_RESULTS_REL)
    if not os.path.exists(path):
        raise ValueError(f"missing Stage-2 results {STAGE2_RESULTS_REL}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data, validate_stage2_selection(data, _sha(path))


# ---------------------------------------------------------------------------
# Oracle dynamics adapter and planner-facing view
# ---------------------------------------------------------------------------

def _capture_world_snapshot(world):
    return (
        world.agent.copy(),
        world.balls.copy(),
        world.bvel.copy(),
        world.pellet.copy(),
        copy.deepcopy(world.rng.bit_generator.state),
    )


def _rng_state_equal(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
                and a.dtype == b.dtype and a.shape == b.shape
                and bool(np.array_equal(a, b)))
    if isinstance(a, dict) and isinstance(b, dict):
        return (set(a.keys()) == set(b.keys())
                and all(_rng_state_equal(a[k], b[k]) for k in a.keys()))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return (len(a) == len(b)
                and all(_rng_state_equal(x, y) for x, y in zip(a, b)))
    return bool(a == b)


def _world_matches_snapshot(world, snap):
    agent, balls, bvel, pellet, rng_state = snap
    return bool(
        np.array_equal(world.agent, agent)
        and np.array_equal(world.balls, balls)
        and np.array_equal(world.bvel, bvel)
        and np.array_equal(world.pellet, pellet)
        and _rng_state_equal(world.rng.bit_generator.state, rng_state))


def _clone_world_from_snapshot(snapshot):
    """Clone an OrbyWorld from a copied snapshot (no shared mutable state)."""
    agent, balls, bvel, pellet, rng_state = snapshot
    w = object.__new__(OrbyWorld)
    w.agent = agent.copy()
    w.balls = balls.copy()
    w.bvel = bvel.copy()
    w.pellet = pellet.copy()
    rng = np.random.Generator(np.random.PCG64())
    rng.bit_generator.state = copy.deepcopy(rng_state)
    w.rng = rng
    return w


class _OraclePredictorAdapter:
    """Diagnostic predictor adapter: true simulator one-step transitions.

    Public planner interface is ``forward(x)`` exactly like the learned
    predictor network.  Internally, x[:, :D] is ignored and x[:, D:] gives the
    candidate action (one-hot, argmax); each CEM iteration resets K candidate
    worlds from the decision-time snapshot and each candidate world advances
    through the real simulator over the horizon, with the true rendered next
    frame re-encoded by the online encoder to produce the true next latent.
    """

    def __init__(self, model, world, horizon):
        self._encode_batch = model.encode_batch
        self._action_offset = int(model.latent_dim)
        self._n_actions = int(model.n_actions)
        self._horizon = int(horizon)
        if self._horizon < 1:
            raise ValueError("horizon must be >= 1")
        self._snapshot = _capture_world_snapshot(world)
        self._t = 0
        self._sims = None
        self.forward_calls = 0
        self.world_steps = 0
        self.frames_encoded = 0
        self.encoding_calls = 0
        self.decision_resets = 0

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError("oracle predictor input must be 2-D")
        if x.shape[1] < self._action_offset + self._n_actions:
            raise ValueError("oracle predictor input width too small")
        K = int(x.shape[0])
        if K < 1:
            raise ValueError("oracle predictor input batch is empty")
        if self._t == 0:
            self._sims = [
                _clone_world_from_snapshot(self._snapshot) for _ in range(K)]
            self.decision_resets += 1
        actions = np.argmax(
            x[:, self._action_offset:self._action_offset + self._n_actions],
            axis=1).astype(np.int64)
        frames = np.empty((K, 32, 32), dtype=np.float32)
        for k in range(K):
            frame, _reward = self._sims[k].step(int(actions[k]))
            frames[k] = frame
        self.forward_calls += 1
        self.world_steps += K
        self.frames_encoded += K
        self.encoding_calls += 1
        out = self._encode_batch(frames).astype(np.float32)
        self._t = (self._t + 1) % self._horizon
        return out


class _OraclePlannerNets:
    __slots__ = ("_pred", "_reward", "_allow_reward")

    def __init__(self, pred_adapter, reward_net, allow_reward):
        self._pred = pred_adapter
        self._reward = reward_net
        self._allow_reward = bool(allow_reward)

    def __getitem__(self, key):
        if key == "pred":
            return self._pred
        if key == "reward" and self._allow_reward:
            return self._reward
        raise PermissionError(
            f"latent planner may not access model head {key!r}")


class _OraclePlanningView:
    """Planner-facing view for the diagnostic oracle-dynamics arm.

    It exposes only ``encode``, the predictor-transition adapter, and the
    optional reward head, mirroring the deployable strict view's interface.
    The adapter itself internally uses cloned simulator state + online
    encoder; this arm is diagnostic only and NOT deployable.
    """

    __slots__ = ("n_actions", "latent_dim", "encode", "nets")

    def __init__(self, model, world, allow_reward, horizon):
        self.n_actions = int(model.n_actions)
        self.latent_dim = int(model.latent_dim)
        self.encode = model.encode
        adapter = _OraclePredictorAdapter(model, world, horizon)
        reward_net = model.nets["reward"] if allow_reward else None
        self.nets = _OraclePlannerNets(adapter, reward_net, allow_reward)

    def __getattr__(self, name):
        raise PermissionError(
            f"latent planner may not access model attribute {name!r}")


def _raises_permission_error(fn):
    try:
        fn()
    except PermissionError:
        return True
    except Exception:
        return False
    return False


def _access_blocked(fn):
    try:
        fn()
    except (PermissionError, AttributeError):
        return True
    except Exception:
        return False
    return False


def _oracle_view_interface_check(model, horizon=4, seed=9000):
    """Interface self-check for the oracle planner-facing view."""
    checks = {}
    errors = []
    try:
        world = OrbyWorld(seed=int(seed))
        snap_before = _capture_world_snapshot(world)
        frame = world.render()
        width = int(model.latent_dim) + int(model.n_actions)
        x = np.zeros((2, width), dtype=np.float32)
        x[0, int(model.latent_dim) + 1] = 1.0
        x[1, int(model.latent_dim) + 2] = 1.0
        view = _OraclePlanningView(
            model, world, allow_reward=True, horizon=horizon)
        checks["allows_encode"] = bool(
            np.array_equal(view.encode(frame), model.encode(frame)))
        checks["allows_pred"] = bool(
            view.nets["pred"].forward(x).shape
            == (2, int(model.latent_dim)))
        checks["allows_reward"] = bool(
            view.nets["reward"].forward(x).shape == (2, 1))
        for head in ("pellet", "agenth", "dec", "enc"):
            checks[f"forbids_head_{head}"] = _raises_permission_error(
                lambda head=head: view.nets[head])
        for attr in ("plan", "perceive_pellet", "perceive_agent",
                     "encode_batch", "encode_with_hidden_batch", "agent",
                     "pellet", "world", "simulator", "_model",
                     "oracle_world", "oracle_adapter"):
            checks[f"forbids_attr_{attr}"] = _raises_permission_error(
                lambda attr=attr: getattr(view, attr))
        view_no_reward = _OraclePlanningView(
            model, world, allow_reward=False, horizon=horizon)
        checks["allows_pred_when_reward_disabled"] = bool(
            view_no_reward.nets["pred"].forward(x).shape
            == (2, int(model.latent_dim)))
        checks["forbids_reward_when_disabled"] = _raises_permission_error(
            lambda: view_no_reward.nets["reward"])
        checks["forbids_head_access_via_planner_view"] = (
            _access_blocked(lambda: view.__dict__["_model"])
        )
        checks["live_world_unchanged_by_adapter_forward"] = bool(
            _world_matches_snapshot(world, snap_before))
    except Exception as e:  # noqa: BLE001
        errors.append(repr(e))
    passed = bool(checks and all(checks.values()) and not errors)
    return {"passed": passed, "checks": checks, "errors": errors}


def _oracle_adapter_selfcheck(model, horizon=4, seed=139):
    """Verify adapter outputs equal true step + online encode, bit-for-bit."""
    errors = []
    actions = [1, 0, 2, 3][:int(horizon)]
    if len(actions) < int(horizon):
        actions = [actions[i % len(actions)] for i in range(int(horizon))]
    max_diff = None
    forward_calls = 0
    world_steps = 0
    frames_encoded = 0
    source_unchanged = False
    matching = False
    try:
        world = OrbyWorld(seed=int(seed))
        snap = _capture_world_snapshot(world)
        adapter = _OraclePredictorAdapter(model, world, horizon=horizon)
        D = int(model.latent_dim)
        nA = int(model.n_actions)
        ref_world = _clone_world_from_snapshot(snap)
        diffs = []
        for a in actions:
            x = np.zeros((1, D + nA), dtype=np.float32)
            x[0, D + int(a)] = 1.0
            out = adapter.forward(x)
            ref_frame, _ = ref_world.step(int(a))
            ref_lat = model.encode_batch(ref_frame[None]).astype(np.float32)
            if out.shape != (1, D):
                errors.append(f"shape {out.shape} != (1,{D})")
                break
            diffs.append(float(np.max(np.abs(
                out.astype(np.float64) - ref_lat.astype(np.float64)))))
        max_diff = float(max(diffs)) if diffs else None
        forward_calls = int(adapter.forward_calls)
        world_steps = int(adapter.world_steps)
        frames_encoded = int(adapter.frames_encoded)
        source_unchanged = bool(_world_matches_snapshot(world, snap))
        matching = bool(
            diffs and max_diff == 0.0 and len(diffs) == int(horizon)
            and forward_calls == int(horizon)
            and world_steps == int(horizon)
            and frames_encoded == int(horizon))
    except Exception as e:  # noqa: BLE001
        errors.append(repr(e))
    passed = bool(matching and source_unchanged and not errors)
    return {
        "passed": passed,
        "seed": int(seed),
        "horizon": int(horizon),
        "actions": [int(a) for a in actions],
        "max_abs_diff_vs_true_step_encode": max_diff,
        "forward_calls": forward_calls,
        "world_steps": world_steps,
        "frames_encoded": frames_encoded,
        "source_world_unchanged": bool(source_unchanged),
        "matches_true_next_latents_bit_for_bit": bool(matching),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Planning evaluation (keeps Stage-2 evaluator semantics, records actions)
# ---------------------------------------------------------------------------

def _plan_with_view(view, frame, scorer, value_head, cfg, seed):
    common = dict(
        horizon=cfg["plan_horizon"], n_samples=cfg["plan_n_samples"],
        n_elite=cfg["plan_n_elite"], n_iters=cfg["plan_n_iters"],
        gamma=cfg["plan_gamma"], seed=int(seed))
    if scorer == "value_only":
        return int(plan_latent_cem(
            view, frame, value_head=value_head,
            value_score_mode=cfg["value_score_mode"], **common))
    if scorer == "reward_only":
        return int(plan_latent_cem(
            view, frame, use_reward_head=True,
            reward_score_mode=cfg["reward_score_mode"], **common))
    if scorer == "reward_plus_value":
        return int(plan_latent_cem(
            view, frame, value_head=value_head, use_reward_head=True,
            reward_value_weight=cfg["reward_value_weight"],
            value_score_mode=cfg["value_score_mode"],
            reward_score_mode=cfg["reward_score_mode"], **common))
    raise ValueError(f"unknown scorer {scorer!r}")


def _evaluate_option_actions(model, value_head, option_id, cfg, dynamics):
    """Run one option x dynamics arm with the exact Stage-2 episode loop.

    Returns the metrics/diagnostics payload plus recorded per-episode actions
    and oracle transition statistics.  The learned arm uses the unchanged
    Stage-2 strict view and plan_latent_cem; the oracle arm uses the
    diagnostic oracle view but the identical plan_latent_cem and scoring.
    """
    spec = OPTION_SPECS[option_id]
    scorer = spec["scorer"]
    allow_reward = bool(spec["allow_reward"])
    ep_n = int(cfg["plan_episodes"])
    ep_len = int(cfg["plan_ep_len"])
    plan_seed = int(cfg["plan_seed"])
    learned_view = None
    if dynamics == "learned":
        learned_view = lpe._PlanningModelView(
            model, allow_reward=allow_reward)
    elif dynamics != "oracle_dynamics":
        raise ValueError(f"unknown dynamics {dynamics!r}")

    pellets, mean_dists, actions_all = [], [], []
    actions_per_episode = []
    oracle_totals = {
        "decisions": 0,
        "forward_calls": 0,
        "world_steps": 0,
        "frames_encoded": 0,
        "encoding_calls": 0,
        "decision_resets": 0,
        "live_world_unchanged_during_plan": True,
    }
    expected_fc_per_decision = int(cfg["plan_n_iters"]) * int(cfg["plan_horizon"])
    expected_ws_per_decision = expected_fc_per_decision * int(
        cfg["plan_n_samples"])

    for i in range(ep_n):
        world = OrbyWorld(seed=plan_seed + i)
        frame = world.render()
        eaten, dist_sum = 0, 0.0
        ep_actions = []
        for step in range(ep_len):
            seed = lpe._decision_seed(plan_seed, i, step)
            if dynamics == "learned":
                action = _plan_with_view(
                    learned_view, frame, scorer, value_head, cfg, seed)
            else:
                snap = _capture_world_snapshot(world)
                view = _OraclePlanningView(
                    model, world, allow_reward=allow_reward,
                    horizon=cfg["plan_horizon"])
                adapter = view.nets["pred"]
                fc0 = adapter.forward_calls
                ws0 = adapter.world_steps
                fe0 = adapter.frames_encoded
                resets0 = adapter.decision_resets
                action = _plan_with_view(
                    view, frame, scorer, value_head, cfg, seed)
                delta_fc = adapter.forward_calls - fc0
                delta_ws = adapter.world_steps - ws0
                delta_fe = adapter.frames_encoded - fe0
                delta_resets = adapter.decision_resets - resets0
                if (delta_fc != expected_fc_per_decision
                        or delta_ws != expected_ws_per_decision
                        or delta_fe != expected_ws_per_decision
                        or delta_resets != int(cfg["plan_n_iters"])):
                    raise RuntimeError(
                        "oracle transition count mismatch: "
                        f"fc={delta_fc}/{expected_fc_per_decision} "
                        f"ws={delta_ws}/{expected_ws_per_decision} "
                        f"fe={delta_fe}/{expected_ws_per_decision} "
                        f"resets={delta_resets}/{cfg['plan_n_iters']}")
                if not _world_matches_snapshot(world, snap):
                    oracle_totals["live_world_unchanged_during_plan"] = False
                    raise RuntimeError(
                        "oracle adapter mutated live OrbyWorld during plan")
                oracle_totals["decisions"] += 1
                oracle_totals["forward_calls"] += delta_fc
                oracle_totals["world_steps"] += delta_ws
                oracle_totals["frames_encoded"] += delta_fe
                oracle_totals["encoding_calls"] += delta_fc
                oracle_totals["decision_resets"] += delta_resets
            action = int(action)
            if not (0 <= action < 5):
                raise ValueError(f"invalid action {action}")
            ep_actions.append(action)
            actions_all.append(action)
            frame, reward = world.step(action)
            eaten += int(reward > 0.5)
            dist_sum += float(np.linalg.norm(world.agent - world.pellet))
        pellets.append(int(eaten))
        mean_dists.append(dist_sum / ep_len)
        actions_per_episode.append(ep_actions)

    hist = np.bincount(np.asarray(actions_all), minlength=5)
    hist = (hist / max(1, hist.sum())).astype(float)
    out = {
        "pellets_per_episode": float(np.mean(pellets)),
        "mean_distance_px": float(np.mean(mean_dists)),
        "per_episode_pellets": pellets,
        "mean_distance_per_episode": mean_dists,
        "action_histogram": [float(x) for x in hist],
        "actions_per_episode": actions_per_episode,
        "oracle_transition_stats": None,
    }
    if dynamics == "oracle_dynamics":
        decisions = ep_n * ep_len
        expected_fc = decisions * expected_fc_per_decision
        expected_ws = decisions * expected_ws_per_decision
        matches = bool(
            oracle_totals["decisions"] == decisions
            and oracle_totals["forward_calls"] == expected_fc
            and oracle_totals["world_steps"] == expected_ws
            and oracle_totals["frames_encoded"] == expected_ws
            and oracle_totals["encoding_calls"] == expected_fc
            and oracle_totals["decision_resets"] == decisions
            * int(cfg["plan_n_iters"])
            and oracle_totals["live_world_unchanged_during_plan"] is True)
        if not matches:
            raise RuntimeError(
                f"oracle run transition stats mismatch: {oracle_totals}")
        out["oracle_transition_stats"] = {
            "decisions": int(oracle_totals["decisions"]),
            "forward_calls": int(oracle_totals["forward_calls"]),
            "world_steps": int(oracle_totals["world_steps"]),
            "frames_encoded": int(oracle_totals["frames_encoded"]),
            "encoding_calls": int(oracle_totals["encoding_calls"]),
            "decision_resets": int(oracle_totals["decision_resets"]),
            "expected_decisions": int(decisions),
            "expected_forward_calls": int(expected_fc),
            "expected_world_steps": int(expected_ws),
            "expected_frames_encoded": int(expected_ws),
            "expected_encoding_calls": int(expected_fc),
            "expected_decision_resets": int(
                decisions * int(cfg["plan_n_iters"])),
            "matches_expected": True,
            "live_world_unchanged_during_plan": True,
            "source_world_snapshot_cloned_per_candidate": True,
            "world_snapshot_reset_each_cem_iteration": True,
            "candidate_world_persists_across_horizon_within_iteration": True,
            "true_next_frame_reencoded_by_online_encoder": True,
        }
    return out


def _action_agreement(oracle_actions, learned_actions):
    per_ep = []
    exact = 0
    total = 0
    if len(oracle_actions) != len(learned_actions):
        raise ValueError("episode count mismatch in action agreement")
    for o, l in zip(oracle_actions, learned_actions):
        if len(o) != len(l):
            raise ValueError("episode length mismatch in action agreement")
        eq = [int(a == b) for a, b in zip(o, l)]
        per_ep.append(float(sum(eq)) / max(1, len(eq)))
        exact += int(sum(eq))
        total += int(len(eq))
    return {
        "mean": float(np.mean(per_ep)) if per_ep else 0.0,
        "per_episode": per_ep,
        "exact_matches": int(exact),
        "total_steps": int(total),
    }


# ---------------------------------------------------------------------------
# Stage-2 parity helpers
# ---------------------------------------------------------------------------

def _stage2_model_parity_payload(record, include_after=False):
    vhs = record.get("value_heads") or {}
    out = {
        "seed": record.get("seed"),
        "status": record.get("status"),
        "steps": record.get("steps"),
        "world_model": record.get("world_model"),
        "train_episodes": record.get("train_episodes"),
        "train_transitions": record.get("train_transitions"),
        "param_count": record.get("param_count"),
        "reward_head_param_count": record.get("reward_head_param_count"),
        "train_history_summary": record.get("train_history_summary"),
        "world_model_diagnostics": record.get("world_model_diagnostics"),
        "representation_diagnostics": record.get("representation_diagnostics"),
        "reward_head_precheck": record.get("reward_head_precheck"),
        "strict_view_permission_check": record.get(
            "strict_view_permission_check"),
        "model_param_digest_before_planning": record.get(
            "model_param_digest_before_planning"),
        "value_heads": {},
    }
    for h in ("64", "256"):
        v = vhs.get(h) or {}
        out["value_heads"][h] = {
            "hidden": v.get("hidden"),
            "param_count": v.get("param_count"),
            "train_count": v.get("train_count"),
            "train_info": v.get("train_info"),
            "diagnostics": v.get("diagnostics"),
            "param_digest_before_planning": v.get(
                "param_digest_before_planning"),
        }
    if include_after:
        out["model_param_digest_after_planning"] = record.get(
            "model_param_digest_after_planning")
        out["model_params_unchanged_after_planning"] = record.get(
            "model_params_unchanged_after_planning")
        for h in ("64", "256"):
            v = vhs.get(h) or {}
            out["value_heads"][h]["param_digest_after_planning"] = v.get(
                "param_digest_after_planning")
            out["value_heads"][h]["params_unchanged_after_planning"] = v.get(
                "params_unchanged_after_planning")
    return out


_STAGE2_RUN_KEYS = (
    "option_id", "option_order_index", "scorer", "value_head_hidden",
    "value_head_param_count", "use_value_head", "use_reward_head",
    "reward_value_weight", "strict_view_allow_reward", "seed", "status",
    "world_model", "world_model_param_digest", "value_head_reused_from",
    "value_head_train_count", "value_head_param_digest", "metrics",
    "diagnostics", "per_episode_pellets", "mean_distance_per_episode",
    "action_histogram",
)


def _stage2_run_parity_payload(run):
    return {k: run.get(k) for k in _STAGE2_RUN_KEYS}


def _stage2_model_parity(model_record, stage2_model):
    model_digest = model_record.get("model_param_digest_before_planning")
    expected_model_digest = stage2_model.get(
        "model_param_digest_before_planning")
    expected_digest = EXPECTED_STAGE2_MODEL_DIGESTS.get(
        int(model_record.get("seed", -1)))
    vh_digests = {}
    vh_digest_ok = True
    for h in ("64", "256"):
        ours = ((model_record.get("value_heads") or {}).get(h) or {}).get(
            "param_digest_before_planning")
        exp_rec = ((stage2_model.get("value_heads") or {}).get(h) or {}).get(
            "param_digest_before_planning")
        exp_const = (EXPECTED_STAGE2_VALUE_HEAD_DIGESTS.get(
            int(model_record.get("seed", -1)), {}) or {}).get(h)
        ok = bool(ours == exp_rec and ours == exp_const and ours is not None)
        vh_digests[h] = {
            "reconstructed": ours,
            "stage2_record": exp_rec,
            "frozen_expected": exp_const,
            "exact": ok,
        }
        vh_digest_ok = bool(vh_digest_ok and ok)
    payload_diff = _compare_exact(
        _stage2_model_parity_payload(model_record, include_after=False),
        _stage2_model_parity_payload(stage2_model, include_after=False),
        prefix="model_core")
    model_digest_ok = bool(
        model_digest == expected_model_digest
        and model_digest == expected_digest)
    return {
        "seed": int(model_record.get("seed", -1)),
        "source_stage2_results_sha256": STAGE2_RESULTS_SHA256,
        "model_digest_reconstructed": model_digest,
        "model_digest_stage2_record": expected_model_digest,
        "model_digest_frozen_expected": expected_digest,
        "model_digest_exact": model_digest_ok,
        "value_head_digests": vh_digests,
        "value_head_digests_exact": bool(vh_digest_ok),
        "model_core_payload_diff": payload_diff,
        "model_core_exact": bool(payload_diff["all_exact"]),
        "all_exact_before_planning": bool(
            model_digest_ok and vh_digest_ok and payload_diff["all_exact"]),
        "learned_plan_parity": {},
        "all_learned_plans_exact": False,
        "all_exact": False,
    }


# ---------------------------------------------------------------------------
# One seed: reconstruct model + 2 value heads + 2 options x 2 dynamics
# ---------------------------------------------------------------------------

def _run_seed(cfg, train_data, heldout, seed, stage2_data):
    t_seed0 = time.time()
    seed = int(seed)
    stage2_models = {int(m.get("seed", -1)): m
                     for m in (stage2_data.get("models") or [])
                     if m.get("status") == "completed"}
    stage2_runs = {}
    for oid in SELECTED_OPTIONS:
        for r in ((stage2_data.get("option_results") or {}).get(oid) or {}).get(
                "runs", []):
            if int(r.get("seed", -1)) == seed:
                stage2_runs[oid] = r
    if seed not in stage2_models or set(stage2_runs) != set(SELECTED_OPTIONS):
        raise RuntimeError(f"missing frozen Stage-2 records for seed {seed}")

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
    if model_digest_before != EXPECTED_STAGE2_MODEL_DIGESTS[seed]:
        raise RuntimeError(
            f"reconstructed seed {seed} model digest {model_digest_before} "
            f"!= frozen Stage-2 {EXPECTED_STAGE2_MODEL_DIGESTS[seed]}")
    perm = vp._strict_view_permission_check(model)
    if not perm.get("passed"):
        raise RuntimeError(f"strict view permission check failed: {perm}")
    reward_pc = vp._reward_head_precheck(
        model, heldout, pred_samples=cfg["pred_samples"],
        pred_seed=cfg["pred_seed"])
    if not reward_pc.get("finite"):
        raise RuntimeError(f"non-finite reward precheck: {reward_pc}")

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
        expected_digest = EXPECTED_STAGE2_VALUE_HEAD_DIGESTS[seed][str(h)]
        if digest != expected_digest:
            raise RuntimeError(
                f"reconstructed seed {seed} h{h} value head digest {digest} "
                f"!= frozen Stage-2 {expected_digest}")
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
        option_for_h = (
            "value_only_h256" if int(h) == 256 else "reward_plus_value_h64")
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
            "used_by_options": [option_for_h],
            "used_by_cells": [
                f"{option_for_h}::learned",
                f"{option_for_h}::oracle_dynamics",
            ],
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
    base_diag = diag_by_h[64]
    for h in cfg["value_hiddens"][1:]:
        for key in common_keys:
            if float(diag_by_h[int(h)][key]) != float(base_diag[key]):
                raise RuntimeError(
                    f"world-model diagnostic {key} differs across value head "
                    f"calls (h={h})")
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
    if not _is_finite_num(cfg["plan_gamma"]):
        raise RuntimeError(f"non-finite gamma {cfg['plan_gamma']!r}")

    oracle_view_check = _oracle_view_interface_check(
        model, horizon=cfg["plan_horizon"], seed=cfg["plan_seed"])
    if not oracle_view_check.get("passed"):
        raise RuntimeError(
            f"oracle view interface check failed: {oracle_view_check}")
    oracle_selfcheck = _oracle_adapter_selfcheck(
        model, horizon=cfg["plan_horizon"], seed=HEALTHCHECK_SEED)
    if not oracle_selfcheck.get("passed"):
        raise RuntimeError(
            f"oracle adapter selfcheck failed: {oracle_selfcheck}")

    model_record = {
        "seed": seed,
        "status": "completed",
        "steps": int(cfg["steps"]),
        "world_model": _wm_dict(),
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
        "oracle_view_interface_check": oracle_view_check,
        "oracle_adapter_selfcheck": oracle_selfcheck,
        "model_param_digest_before_planning": model_digest_before,
        "model_param_digest_after_planning": None,
        "model_params_unchanged_after_planning": None,
        "stage2_reconstruction_parity": None,
        "reuse_audit": None,
        "total_seed_seconds": None,
    }
    parity = _stage2_model_parity(model_record, stage2_models[seed])
    if not parity["all_exact_before_planning"]:
        raise RuntimeError(
            f"reconstructed seed {seed} failed Stage-2 parity before "
            f"planning: {parity}")
    model_record["stage2_reconstruction_parity"] = parity

    runs = []
    for oid in SELECTED_OPTIONS:
        spec = OPTION_SPECS[oid]
        h = int(spec["value_head_hidden"])
        vh = heads[h]
        d_h = diag_by_h[h]
        v_real = float(d_h["value_real_corr"])
        v_imag = float(d_h["value_imag1_corr"])
        diagnostics = {
            METRIC_VALUE_REAL: v_real,
            METRIC_VALUE_IMAG: v_imag,
            METRIC_REWARD_CORR: float(reward_pc["corr"]),
            METRIC_REWARD_AUC: float(reward_pc["auc"]),
            METRIC_REWARD_R2: float(reward_pc["r2"]),
            METRIC_REWARD_MSE: float(reward_pc["mse"]),
        }

        learned_plan = None
        learned_run = None
        for dynamics in DYNAMICS_ORDER:
            t2 = time.time()
            plan = _evaluate_option_actions(
                model, vh, oid, cfg, dynamics)
            t_plan = time.time() - t2
            if not vp._plan_metrics_finite(plan, cfg["plan_episodes"]):
                raise RuntimeError(
                    f"invalid planning output option={oid} dynamics="
                    f"{dynamics}: {plan!r}")
            # validate action recording dimensions
            aps = plan["actions_per_episode"]
            if len(aps) != int(cfg["plan_episodes"]) or any(
                    len(a) != int(cfg["plan_ep_len"]) for a in aps):
                raise RuntimeError("invalid actions_per_episode shape")
            if any(any((not isinstance(a, int)) or not (0 <= a < 5)
                       for a in ep) for ep in aps):
                raise RuntimeError("invalid action value in actions_per_episode")
            agreement = None
            if dynamics == "oracle_dynamics":
                agreement = _action_agreement(
                    aps, learned_run["actions_per_episode"])
                if not (0.0 <= agreement["mean"] <= 1.0
                        and agreement["total_steps"]
                        == int(cfg["plan_episodes"]) * int(cfg["plan_ep_len"])):
                    raise RuntimeError(f"invalid action agreement {agreement}")
            cell_id = f"{oid}::{dynamics}"
            run = {
                "cell_id": cell_id,
                "option_id": oid,
                "option_order_index": int(spec["option_order_index"]),
                "selected_option_index": int(SELECTED_OPTIONS.index(oid)),
                "scorer": spec["scorer"],
                "value_head_hidden": spec["value_head_hidden"],
                "value_head_param_count": spec["value_head_param_count"],
                "use_value_head": bool(spec["use_value_head"]),
                "use_reward_head": bool(spec["use_reward_head"]),
                "reward_value_weight": spec["reward_value_weight"],
                "strict_view_allow_reward": bool(spec["allow_reward"]),
                "dynamics": dynamics,
                "dynamics_order_index": int(DYNAMICS_ORDER.index(dynamics)),
                "deployable": bool(dynamics == "learned"),
                "diagnostic_only": bool(dynamics == "oracle_dynamics"),
                "uses_simulator_true_dynamics": bool(
                    dynamics == "oracle_dynamics"),
                "seed": seed,
                "status": "completed",
                "world_model": _wm_dict(),
                "world_model_param_digest": model_digest_before,
                "value_head_reused_from": f"value_heads.{h}",
                "value_head_train_count": 1,
                "value_head_param_digest": value_heads[str(h)][
                    "param_digest_before_planning"],
                "value_head_train_seconds": float(
                    value_heads[str(h)]["train_seconds"]),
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
                "actions_per_episode": [
                    [int(a) for a in ep] for ep in aps],
                "stepwise_action_agreement_vs_learned": agreement,
                "oracle_transition_stats": plan["oracle_transition_stats"],
                "plan_seconds": float(t_plan),
            }
            if dynamics == "learned":
                stage2_run = stage2_runs[oid]
                run_diff = _compare_exact(
                    _stage2_run_parity_payload(run),
                    _stage2_run_parity_payload(stage2_run),
                    prefix=f"learned_plan.{oid}")
                parity["learned_plan_parity"][oid] = {
                    "run_payload_diff": run_diff,
                    "all_exact": bool(run_diff["all_exact"]),
                }
                if not run_diff["all_exact"]:
                    raise RuntimeError(
                        f"learned run seed={seed} option={oid} does not match "
                        f"frozen Stage-2 results: {run_diff}")
                learned_run = run
                learned_plan = plan
            runs.append(run)
        if learned_run is None or learned_plan is None:
            raise RuntimeError("internal error: learned run missing")

    parity["all_learned_plans_exact"] = bool(
        len(parity["learned_plan_parity"]) == len(SELECTED_OPTIONS)
        and all(v["all_exact"] for v in parity["learned_plan_parity"].values()))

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
    model_record["model_param_digest_after_planning"] = model_digest_after
    model_record["model_params_unchanged_after_planning"] = True

    parity_after = _compare_exact(
        _stage2_model_parity_payload(model_record, include_after=True),
        _stage2_model_parity_payload(stage2_models[seed], include_after=True),
        prefix="model_core_with_after")
    parity["model_core_with_after_diff"] = parity_after
    parity["all_learned_plans_exact"] = bool(
        parity["all_learned_plans_exact"] and parity_after["all_exact"])
    parity["all_exact"] = bool(
        parity["all_exact_before_planning"]
        and parity["all_learned_plans_exact"]
        and parity_after["all_exact"])
    if not parity["all_exact"]:
        raise RuntimeError(
            f"reconstructed seed {seed} failed full Stage-2 parity: {parity}")
    model_record["stage2_reconstruction_parity"] = parity

    shared = {str(h): [
        "value_only_h256::learned" if int(h) == 256
        else "reward_plus_value_h64::learned",
        "value_only_h256::oracle_dynamics" if int(h) == 256
        else "reward_plus_value_h64::oracle_dynamics",
    ] for h in cfg["value_hiddens"]}
    model_record["reuse_audit"] = {
        "world_models_reconstructed": 1,
        "world_model_train_calls": 1,
        "value_heads_reconstructed": len(cfg["value_hiddens"]),
        "value_heads_reconstructed_hidden": list(cfg["value_hiddens"]),
        "value_heads_train_calls_by_hidden": {
            str(h): int(value_heads[str(h)]["train_count"])
            for h in cfg["value_hiddens"]},
        "planning_runs": len(runs),
        "cell_ids_evaluated": [r["cell_id"] for r in runs],
        "dynamics_order": list(DYNAMICS_ORDER),
        "selected_options": list(SELECTED_OPTIONS),
        "learned_and_oracle_share_same_world_model": True,
        "learned_and_oracle_share_same_value_head_by_option": {
            oid: True for oid in SELECTED_OPTIONS},
        "oracle_dynamics_reuses_same_candidate_budget_and_scoring": True,
        "oracle_dynamics_training_runs": 0,
        "oracle_dynamics_uses_simulator_true_transitions": True,
        "oracle_dynamics_deployable": False,
        "oracle_dynamics_diagnostic_only": True,
        "learned_deployable": True,
        "world_model_params_unchanged_after_planning": True,
        "all_value_head_params_unchanged_after_planning": bool(
            all_vh_unchanged),
        "no_new_model_variant_trained": True,
        "stage2_reconstruction_not_new_variant": True,
        "cells_share_same_head_by_hidden": shared,
        "shared_head_between_learned_and_oracle_for_each_option": {
            oid: True for oid in SELECTED_OPTIONS},
    }
    model_record["total_seed_seconds"] = float(time.time() - t_seed0)
    return model_record, runs


# ---------------------------------------------------------------------------
# Analysis and pre-registered decision
# ---------------------------------------------------------------------------

def _active_scope(mode):
    seeds = [HEALTHCHECK_SEED] if mode == "healthcheck" else list(SEEDS)
    return list(SELECTED_OPTIONS), list(DYNAMICS_ORDER), seeds


def _runs_for_cell(result, cell_id):
    return list(((result.get("cell_results") or {}).get(cell_id) or {}).get(
        "runs") or [])


def _models_for_result(result):
    return list(result.get("models") or [])


def _models_aligned(result):
    models = _models_for_result(result)
    _, _, seeds = _active_scope(result.get("mode", "formal"))
    return bool(
        [int(m.get("seed", -1)) for m in models] == seeds
        and all(m.get("status") == "completed"
                and _model_record_ok(m, FIXED_CONFIG, int(m.get("seed", -1)))
                for m in models)
        and all(
            bool(((m.get("stage2_reconstruction_parity") or {}).get(
                "all_exact"))) for m in models))


def _cell_aligned(result, cell_id):
    oid, dyn = cell_id.split("::")
    _, _, seeds = _active_scope(result.get("mode", "formal"))
    runs = _runs_for_cell(result, cell_id)
    if [int(r.get("seed", -1)) for r in runs] != seeds:
        return False
    for r in runs:
        if (r.get("cell_id") != cell_id or r.get("option_id") != oid
                or r.get("dynamics") != dyn
                or r.get("status") != "completed"):
            return False
        if any(not _is_finite_num(r.get("metrics", {}).get(k))
               for k in (METRIC_PLAN, METRIC_DIST)):
            return False
        if dyn == "oracle_dynamics":
            agr = r.get("stepwise_action_agreement_vs_learned")
            if not isinstance(agr, dict) or not _is_finite_num(agr.get("mean")):
                return False
            if not isinstance(r.get("oracle_transition_stats"), dict):
                return False
        else:
            if r.get("stepwise_action_agreement_vs_learned") is not None:
                return False
            if r.get("oracle_transition_stats") is not None:
                return False
    return True


def compute_analysis(result):
    """Per-cell and per-option oracle-minus-learned summaries (pure)."""
    mode = result.get("mode", "formal")
    options, dynamics, seeds = _active_scope(mode)
    out = {
        "mode": mode,
        "primary_metric": {
            "key": METRIC_PLAN,
            "direction": "higher_is_better",
            "symbol": "↑",
            "sole_primary_criterion": True,
            "criterion": "compare oracle vs learned means per fixed scoring "
                         "option on planning_pellets_per_episode ↑; no 0.75 "
                         "floor, no p-value, no per-seed-count threshold",
        },
        "secondary_metrics": {
            METRIC_DIST: {"direction": "lower_is_better", "symbol": "↓",
                          "role": "auxiliary diagnostic only"},
            METRIC_VALUE_REAL: {"direction": "higher_is_better",
                                "symbol": "↑",
                                "role": "diagnostic only"},
            METRIC_VALUE_IMAG: {"direction": "higher_is_better",
                                "symbol": "↑",
                                "role": "diagnostic only"},
            METRIC_REWARD_CORR: {"direction": "higher_is_better",
                                 "symbol": "↑",
                                 "role": "diagnostic only"},
            METRIC_REWARD_AUC: {"direction": "higher_is_better",
                                "symbol": "↑",
                                "role": "diagnostic only"},
            METRIC_REWARD_R2: {"direction": "higher_is_better",
                               "symbol": "↑",
                               "role": "diagnostic only"},
            METRIC_AGREEMENT: {"direction": "neutral", "symbol": "↔",
                               "role": "auxiliary diagnostic only: oracle "
                                       "vs learned stepwise action agreement"},
            "oracle_minus_learned_pellets_per_episode": {
                "direction": "oracle_minus_learned; positive means oracle "
                             "dynamics higher",
                "symbol": "↑ (positive=oracle better)",
                "role": "sole primary contrast"},
        },
        "deployability": {
            "learned": {"deployable": True, "diagnostic_only": False,
                        "uses_simulator_true_dynamics": False},
            "oracle_dynamics": {
                "deployable": False, "diagnostic_only": True,
                "uses_simulator_true_dynamics": True,
                "warning": "oracle_dynamics is a diagnostic upper bound "
                           "only; never mix its scores into deployable "
                           "planning results"},
        },
        "by_cell": {},
        "by_option": {},
        "oracle_dynamics_contrasts": {},
        "all_cells_aligned": False,
        "all_cells_complete": False,
    }
    for oid in options:
        for dyn in dynamics:
            cell_id = f"{oid}::{dyn}"
            runs = _runs_for_cell(result, cell_id)
            aligned = bool(_cell_aligned(result, cell_id))
            entry = {
                "cell_id": cell_id,
                "option_id": oid,
                "dynamics": dyn,
                "deployable": bool(dyn == "learned"),
                "diagnostic_only": bool(dyn == "oracle_dynamics"),
                "uses_simulator_true_dynamics": bool(
                    dyn == "oracle_dynamics"),
                "spec": dict(OPTION_SPECS[oid]),
                "aligned": aligned,
                "metrics": {},
                "diagnostics": {},
                "action_agreement": None,
                "oracle_transition_stats": None,
                "cost_summary": {},
            }
            if aligned:
                entry["metrics"][METRIC_PLAN] = _metric_stats(
                    runs, METRIC_PLAN)
                entry["metrics"][METRIC_DIST] = _metric_stats(
                    runs, METRIC_DIST)
                for key in (METRIC_VALUE_REAL, METRIC_VALUE_IMAG,
                            METRIC_REWARD_CORR, METRIC_REWARD_AUC,
                            METRIC_REWARD_R2, METRIC_REWARD_MSE):
                    entry["diagnostics"][key] = _diag_stats(runs, key)
                if dyn == "oracle_dynamics":
                    entry["action_agreement"] = _stats([
                        r["stepwise_action_agreement_vs_learned"]["mean"]
                        for r in runs])
                    stats_list = [r["oracle_transition_stats"] for r in runs]
                    entry["oracle_transition_stats"] = {
                        "decisions_per_run": [int(s["decisions"])
                                              for s in stats_list],
                        "forward_calls_per_run": [
                            int(s["forward_calls"]) for s in stats_list],
                        "world_steps_per_run": [
                            int(s["world_steps"]) for s in stats_list],
                        "frames_encoded_per_run": [
                            int(s["frames_encoded"]) for s in stats_list],
                        "matches_expected_all": bool(
                            all(s.get("matches_expected") is True
                                for s in stats_list)),
                    }
                entry["cost_summary"] = {
                    "plan_seconds": _stats([
                        r["plan_seconds"] for r in runs]),
                }
            out["by_cell"][cell_id] = entry

    for oid in options:
        lc = out["by_cell"][f"{oid}::learned"]
        oc = out["by_cell"][f"{oid}::oracle_dynamics"]
        paired = bool(lc["aligned"] and oc["aligned"]
                      and [int(r["seed"]) for r in _runs_for_cell(
                          result, f"{oid}::learned")]
                      == [int(r["seed"]) for r in _runs_for_cell(
                          result, f"{oid}::oracle_dynamics")])
        entry = {
            "option_id": oid,
            "spec": dict(OPTION_SPECS[oid]),
            "paired": paired,
            "learned": lc,
            "oracle_dynamics": oc,
            "oracle_minus_learned": {},
        }
        if paired:
            lruns = _runs_for_cell(result, f"{oid}::learned")
            oruns = _runs_for_cell(result, f"{oid}::oracle_dynamics")
            lmean = float(lc["metrics"][METRIC_PLAN]["mean"])
            omean = float(oc["metrics"][METRIC_PLAN]["mean"])
            diff = float(omean - lmean)
            per_seed_diff = [
                float(orun["metrics"][METRIC_PLAN]
                      - lrun["metrics"][METRIC_PLAN])
                for lrun, orun in zip(lruns, oruns)]
            ldist = float(lc["metrics"][METRIC_DIST]["mean"])
            odist = float(oc["metrics"][METRIC_DIST]["mean"])
            per_seed_dist_diff = [
                float(orun["metrics"][METRIC_DIST]
                      - lrun["metrics"][METRIC_DIST])
                for lrun, orun in zip(lruns, oruns)]
            if diff > TIE_TOL:
                direction_verdict = "ORACLE_DYNAMICS_BETTER_THAN_LEARNED"
            elif diff < -TIE_TOL:
                direction_verdict = "ORACLE_DYNAMICS_WORSE_THAN_LEARNED"
            else:
                direction_verdict = "ORACLE_DYNAMICS_TIED_WITH_LEARNED"
            entry["oracle_minus_learned"] = {
                "pellets_per_episode_difference_oracle_minus_learned": diff,
                "pellets_difference_positive": bool(diff > TIE_TOL),
                "pellets_difference_stats": _stats(per_seed_diff),
                "mean_distance_px_difference_oracle_minus_learned": float(
                    odist - ldist),
                "distance_difference_stats": _stats(per_seed_dist_diff),
                "direction_verdict": direction_verdict,
                "learned_mean_pellets_per_episode": lmean,
                "oracle_dynamics_mean_pellets_per_episode": omean,
                "stepwise_action_agreement_mean": float(
                    oc["action_agreement"]["mean"]),
            }
            out["oracle_dynamics_contrasts"][oid] = dict(
                entry["oracle_minus_learned"])
        out["by_option"][oid] = entry

    out["all_cells_aligned"] = bool(all(
        out["by_cell"][cell]["aligned"]
        for oid in options for dyn in dynamics
        for cell in [f"{oid}::{dyn}"]))
    rs = result.get("run_status") or {}
    out["all_cells_complete"] = bool(
        mode == "formal" and rs.get("complete")
        and out["all_cells_aligned"])
    return out


def _verdict_from_diffs(diffs):
    pos = {oid: bool(float(diffs[oid]) > TIE_TOL)
           for oid in SELECTED_OPTIONS}
    n_pos = int(sum(pos.values()))
    if n_pos == len(SELECTED_OPTIONS):
        return (
            "ORACLE_DYNAMICS_IMPROVES_BOTH_SCORERS",
            "PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_BOTH_SCORERS",
            pos)
    if n_pos > 0:
        return (
            "ORACLE_DYNAMICS_IMPROVES_ONE_SCORER",
            "PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_ONE_SCORER",
            pos)
    return (
        "ORACLE_DYNAMICS_IMPROVES_NEITHER_SCORER",
        "PREDICTOR_DYNAMICS_ERROR_NOT_LIMITING_PLANNING_UNDER_SELECTED_SCORERS",
        pos)


def decide(result, analysis=None):
    """Pre-registered descriptive oracle-dynamics decomposition verdict."""
    if analysis is None:
        analysis = result.get("analysis")
    if analysis is None:
        analysis = compute_analysis(result)
    run_status = result.get("run_status", {}) or {}
    complete = bool(
        result.get("mode", "formal") == "formal"
        and run_status.get("complete")
        and analysis.get("all_cells_complete"))
    if not complete:
        return {
            "verdict": "INCOMPLETE",
            "oracle_dynamics_verdict": "INCOMPLETE",
            "predictor_error_contribution_verdict": "INCOMPLETE",
            "complete": False,
            "oracle_minus_learned_by_option": None,
            "oracle_minus_learned_positive_by_option": None,
            "oracle_means_by_option": None,
            "learned_means_by_option": None,
            "mean_pellets_by_cell": None,
            "predictor_error_contribution": None,
            "criterion": "incomplete runs; no statement is made from "
                         "partial results",
            "tie_tolerance": TIE_TOL,
        }
    by = analysis["by_option"]
    diffs = {}
    learned_means = {}
    oracle_means = {}
    for oid in SELECTED_OPTIONS:
        ent = by[oid]["oracle_minus_learned"]
        diffs[oid] = float(
            ent["pellets_per_episode_difference_oracle_minus_learned"])
        learned_means[oid] = float(
            ent["learned_mean_pellets_per_episode"])
        oracle_means[oid] = float(
            ent["oracle_dynamics_mean_pellets_per_episode"])
    verdict, contrib, pos = _verdict_from_diffs(diffs)
    cell_means = {
        cell: float(analysis["by_cell"][cell]["metrics"][METRIC_PLAN]["mean"])
        for cell in CELL_ORDER}
    contrib_text = {
        "PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_BOTH_SCORERS": (
            "Replacing learned predictor transitions with true simulator "
            "next-latent transitions improved mean pellets under BOTH fixed "
            "Stage-2 scoring options; consistent with predictor dynamics "
            "error limiting planning under both scorers in this diagnostic."),
        "PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_ONE_SCORER": (
            "Replacing learned predictor transitions with true simulator "
            "next-latent transitions improved mean pellets under exactly ONE "
            "fixed Stage-2 scoring option; predictor dynamics error "
            "contributes under that scorer only in this diagnostic."),
        "PREDICTOR_DYNAMICS_ERROR_NOT_LIMITING_PLANNING_UNDER_SELECTED_SCORERS":
            ("Replacing learned predictor transitions with true simulator "
             "next-latent transitions did not improve mean pellets under "
             "either fixed Stage-2 scoring option (both diffs <= 1e-12); "
             "this diagnostic does not support predictor dynamics error as "
             "a limiting factor under the selected scorers."),
    }[contrib]
    return {
        "verdict": verdict,
        "oracle_dynamics_verdict": verdict,
        "predictor_error_contribution_verdict": contrib,
        "complete": True,
        "oracle_minus_learned_by_option": diffs,
        "oracle_minus_learned_positive_by_option": pos,
        "oracle_means_by_option": oracle_means,
        "learned_means_by_option": learned_means,
        "mean_pellets_by_cell": cell_means,
        "predictor_error_contribution": {
            "verdict_code": contrib,
            "verdict_text": contrib_text,
            "oracle_minus_learned_by_option": diffs,
            "positive_by_option": pos,
            "interpretation_scope": (
                "diagnostic-only upper bound on fixed Stage-2 world models, "
                "value heads, seeds 139-141 and the two fixed scorers; "
                "oracle_dynamics uses simulator true next latents and is "
                "NOT deployable; positive difference means replacing learned "
                "predictor transitions with true simulator next-latent "
                "transitions improved mean planning pellets under that "
                "scorer"),
        },
        "deployability": {
            "learned": True,
            "oracle_dynamics": False,
            "note": "oracle_dynamics is diagnostic only and must never be "
                    "mixed into deployable planning scores",
        },
        "rule": (
            "Per selected scoring option: diff = mean(oracle_dynamics "
            "planning_pellets_per_episode ↑) - mean(learned "
            "planning_pellets_per_episode ↑); positive iff diff > 1e-12. "
            "Both positive -> ORACLE_DYNAMICS_IMPROVES_BOTH_SCORERS and "
            "PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_BOTH_SCORERS; "
            "exactly one -> ORACLE_DYNAMICS_IMPROVES_ONE_SCORER and "
            "PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_ONE_SCORER; "
            "neither -> ORACLE_DYNAMICS_IMPROVES_NEITHER_SCORER and "
            "PREDICTOR_DYNAMICS_ERROR_NOT_LIMITING_PLANNING_UNDER_SELECTED_"
            "SCORERS."),
        "criterion": (
            "sole primary criterion is mean planning_pellets_per_episode ↑ "
            "and the oracle_minus_learned difference; no 0.75 floor, no "
            "p-value, no per-seed-count threshold; distance, value/reward "
            "diagnostics, stepwise action agreement and transition counts "
            "are auxiliary only and never gate"),
        "tie_tolerance": TIE_TOL,
    }


# ---------------------------------------------------------------------------
# Structural validation and healthcheck validation
# ---------------------------------------------------------------------------

def _hex_digest_ok(s):
    if not isinstance(s, str) or len(s) != 64:
        return False
    return all(c in "0123456789abcdef" for c in s)


def _model_record_ok(record, cfg, seed):
    try:
        if not isinstance(record, dict):
            return False
        if record.get("status") != "completed":
            return False
        if int(record.get("seed", -1)) != int(seed):
            return False
        if int(record.get("steps", -1)) != int(cfg["steps"]):
            return False
        if record.get("world_model") != _wm_dict():
            return False
        if int(record.get("train_episodes", -1)) != 64:
            return False
        if int(record.get("train_transitions", -1)) != 2048:
            return False
        if int(record.get("param_count", -1)) != EXPECTED_WORLD_MODEL_PARAMS:
            return False
        if int(record.get("reward_head_param_count", -1)) != \
                EXPECTED_REWARD_HEAD_PARAMS:
            return False
        if not (_is_finite_num(record.get("train_seconds"))
                and float(record["train_seconds"]) >= 0.0):
            return False
        if not isinstance(record.get("train_history_summary"), dict):
            return False
        wm = record.get("world_model_diagnostics") or {}
        for key in ("action_explained_latent_variance_fraction",
                    "predictor_action_to_state_variance_ratio",
                    "pred_mse_1step", "copy_latent_mse_1step",
                    "pred_norm_mse"):
            if not _is_finite_num(wm.get(key)):
                return False
        if float(wm["copy_latent_mse_1step"]) == 0.0:
            return False
        if abs(float(wm["pred_norm_mse"]) - float(wm["pred_mse_1step"])
               / float(wm["copy_latent_mse_1step"])) > 1e-9:
            return False
        rep = record.get("representation_diagnostics") or {}
        for key in ("z_effective_rank", "h_effective_rank",
                    "pred_z_effective_rank", "pred_h_effective_rank"):
            if not _is_finite_num(rep.get(key)):
                return False
        pc = record.get("reward_head_precheck") or {}
        if pc.get("finite") is not True:
            return False
        for key in ("corr", "auc", "mse", "r2"):
            if not _is_finite_num(pc.get(key)):
                return False
        perm = record.get("strict_view_permission_check") or {}
        if perm.get("passed") is not True:
            return False
        ov = record.get("oracle_view_interface_check") or {}
        if ov.get("passed") is not True:
            return False
        osc = record.get("oracle_adapter_selfcheck") or {}
        if osc.get("passed") is not True:
            return False
        if osc.get("max_abs_diff_vs_true_step_encode") != 0.0:
            return False
        if osc.get("source_world_unchanged") is not True:
            return False
        if not _hex_digest_ok(record.get("model_param_digest_before_planning")):
            return False
        if (record.get("model_param_digest_after_planning")
                != record.get("model_param_digest_before_planning")):
            return False
        if record.get("model_params_unchanged_after_planning") is not True:
            return False
        vhs = record.get("value_heads") or {}
        if sorted(vhs.keys()) != sorted(str(h) for h in VALUE_HIDDENS):
            return False
        for h in VALUE_HIDDENS:
            vh = vhs.get(str(h)) or {}
            if int(vh.get("hidden", -1)) != int(h):
                return False
            if int(vh.get("param_count", -1)) != \
                    int(EXPECTED_VALUE_HEAD_PARAMS[int(h)]):
                return False
            if int(vh.get("train_count", -1)) != 1:
                return False
            if not (_is_finite_num(vh.get("train_seconds"))
                    and float(vh["train_seconds"]) >= 0.0):
                return False
            ti = vh.get("train_info") or {}
            if not (_is_finite_num(ti.get("initial_mse"))
                    and _is_finite_num(ti.get("final_mse"))
                    and int(ti.get("n_real_latents", 0)) > 0
                    and int(ti.get("n_imagined_latents", -1)) >= 0):
                return False
            dg = vh.get("diagnostics") or {}
            if not (_is_finite_num(dg.get("value_real_corr"))
                    and _is_finite_num(dg.get("value_imag1_corr"))):
                return False
            if not _hex_digest_ok(vh.get("param_digest_before_planning")):
                return False
            if (vh.get("param_digest_after_planning")
                    != vh.get("param_digest_before_planning")):
                return False
            if vh.get("params_unchanged_after_planning") is not True:
                return False
            if not set(vh.get("used_by_options") or []) <= set(SELECTED_OPTIONS):
                return False
            if len(vh.get("used_by_cells") or []) != 2:
                return False
        parity = record.get("stage2_reconstruction_parity") or {}
        if parity.get("all_exact") is not True:
            return False
        if parity.get("all_exact_before_planning") is not True:
            return False
        if parity.get("all_learned_plans_exact") is not True:
            return False
        if parity.get("model_digest_exact") is not True:
            return False
        if parity.get("value_head_digests_exact") is not True:
            return False
        if int(parity.get("seed", -1)) != int(seed):
            return False
        if len(parity.get("learned_plan_parity") or {}) != len(SELECTED_OPTIONS):
            return False
        audit = record.get("reuse_audit") or {}
        if int(audit.get("world_models_reconstructed", -1)) != 1:
            return False
        if int(audit.get("world_model_train_calls", -1)) != 1:
            return False
        if int(audit.get("value_heads_reconstructed", -1)) != 2:
            return False
        if list(audit.get("value_heads_reconstructed_hidden") or []) != \
                VALUE_HIDDENS:
            return False
        if int(audit.get("planning_runs", -1)) != 4:
            return False
        if list(audit.get("cell_ids_evaluated") or []) != CELL_ORDER:
            return False
        if audit.get("learned_and_oracle_share_same_world_model") is not True:
            return False
        if audit.get("oracle_dynamics_training_runs") != 0:
            return False
        if audit.get("oracle_dynamics_uses_simulator_true_transitions") is not True:
            return False
        if audit.get("oracle_dynamics_deployable") is not False:
            return False
        if audit.get("oracle_dynamics_diagnostic_only") is not True:
            return False
        if audit.get("learned_deployable") is not True:
            return False
        if audit.get("world_model_params_unchanged_after_planning") is not True:
            return False
        if audit.get("all_value_head_params_unchanged_after_planning") is not True:
            return False
        if audit.get("no_new_model_variant_trained") is not True:
            return False
        if audit.get("stage2_reconstruction_not_new_variant") is not True:
            return False
        for oid in SELECTED_OPTIONS:
            if ((audit.get("learned_and_oracle_share_same_value_head_by_option")
                 or {}).get(oid) is not True):
                return False
        if not _is_finite_num(record.get("total_seed_seconds")):
            return False
        return True
    except Exception:
        return False


def _run_record_ok(run, cell_id, cfg, seed):
    try:
        if not isinstance(run, dict):
            return False
        oid, dyn = cell_id.split("::")
        if oid not in OPTION_SPECS or dyn not in DYNAMICS_ORDER:
            return False
        spec = OPTION_SPECS[oid]
        if run.get("cell_id") != cell_id:
            return False
        if run.get("option_id") != oid or run.get("dynamics") != dyn:
            return False
        if int(run.get("seed", -1)) != int(seed):
            return False
        if run.get("status") != "completed":
            return False
        if run.get("scorer") != spec["scorer"]:
            return False
        if run.get("value_head_hidden") != spec["value_head_hidden"]:
            return False
        if run.get("value_head_param_count") != \
                spec["value_head_param_count"]:
            return False
        if run.get("use_value_head") is not bool(spec["use_value_head"]):
            return False
        if run.get("use_reward_head") is not bool(spec["use_reward_head"]):
            return False
        if run.get("reward_value_weight") != spec["reward_value_weight"]:
            return False
        if run.get("strict_view_allow_reward") is not bool(spec["allow_reward"]):
            return False
        if run.get("deployable") is not bool(dyn == "learned"):
            return False
        if run.get("diagnostic_only") is not bool(dyn == "oracle_dynamics"):
            return False
        if run.get("uses_simulator_true_dynamics") is not bool(
                dyn == "oracle_dynamics"):
            return False
        if run.get("world_model") != _wm_dict():
            return False
        if not _hex_digest_ok(run.get("world_model_param_digest")):
            return False
        if run.get("value_head_reused_from") != \
                f"value_heads.{spec['value_head_hidden']}":
            return False
        if int(run.get("value_head_train_count", -1)) != 1:
            return False
        if not _hex_digest_ok(run.get("value_head_param_digest")):
            return False
        metrics = run.get("metrics") or {}
        for key in (METRIC_PLAN, METRIC_DIST):
            if not _is_finite_num(metrics.get(key)):
                return False
        if not (0.0 <= float(metrics[METRIC_PLAN]) <= 64.0):
            return False
        if float(metrics[METRIC_DIST]) < 0.0:
            return False
        diag = run.get("diagnostics") or {}
        for key in (METRIC_VALUE_REAL, METRIC_VALUE_IMAG,
                    METRIC_REWARD_CORR, METRIC_REWARD_AUC,
                    METRIC_REWARD_R2, METRIC_REWARD_MSE):
            if not _is_finite_num(diag.get(key)):
                return False
        pellets = run.get("per_episode_pellets")
        if not isinstance(pellets, list) or len(pellets) != int(
                cfg["plan_episodes"]):
            return False
        if not all(isinstance(v, int) and not isinstance(v, bool)
                   and 0 <= v <= int(cfg["plan_ep_len"]) for v in pellets):
            return False
        dists = run.get("mean_distance_per_episode")
        if not isinstance(dists, list) or len(dists) != int(
                cfg["plan_episodes"]) or not all(_is_finite_num(v) for v in dists):
            return False
        if abs(float(np.mean(pellets)) - float(metrics[METRIC_PLAN])) > 1e-12:
            return False
        if abs(float(np.mean(dists)) - float(metrics[METRIC_DIST])) > 1e-9:
            return False
        hist = run.get("action_histogram")
        if not isinstance(hist, list) or len(hist) != 5 or not all(
                _is_finite_num(v) and float(v) >= 0.0 for v in hist):
            return False
        if abs(float(sum(hist)) - 1.0) > 1e-9:
            return False
        aps = run.get("actions_per_episode")
        if not isinstance(aps, list) or len(aps) != int(cfg["plan_episodes"]):
            return False
        flat = []
        for ep in aps:
            if not isinstance(ep, list) or len(ep) != int(cfg["plan_ep_len"]):
                return False
            for a in ep:
                if not isinstance(a, int) or isinstance(a, bool) \
                        or not (0 <= a < 5):
                    return False
                flat.append(a)
        h2 = np.bincount(np.asarray(flat, dtype=int), minlength=5)
        h2 = (h2 / max(1, h2.sum())).astype(float)
        if not np.allclose(h2, np.asarray(hist, dtype=float), atol=1e-12,
                           rtol=0.0):
            return False
        if not (_is_finite_num(run.get("plan_seconds"))
                and float(run["plan_seconds"]) >= 0.0):
            return False
        if dyn == "oracle_dynamics":
            agr = run.get("stepwise_action_agreement_vs_learned")
            if not isinstance(agr, dict):
                return False
            per_ep = agr.get("per_episode")
            if not isinstance(per_ep, list) or len(per_ep) != int(
                    cfg["plan_episodes"]):
                return False
            if not all(_is_finite_num(v) and 0.0 <= float(v) <= 1.0
                       for v in per_ep):
                return False
            if not (_is_finite_num(agr.get("mean"))
                    and 0.0 <= float(agr["mean"]) <= 1.0):
                return False
            if abs(float(agr["mean"]) - float(np.mean(per_ep))) > 1e-12:
                return False
            if int(agr.get("total_steps", -1)) != int(
                    cfg["plan_episodes"]) * int(cfg["plan_ep_len"]):
                return False
            if not (0 <= int(agr.get("exact_matches", -1))
                    <= int(agr["total_steps"])):
                return False
            stats = run.get("oracle_transition_stats")
            if not isinstance(stats, dict):
                return False
            decisions = int(cfg["plan_episodes"]) * int(cfg["plan_ep_len"])
            fc = decisions * int(cfg["plan_n_iters"]) * int(
                cfg["plan_horizon"])
            ws = fc * int(cfg["plan_n_samples"])
            for key in ("decisions", "forward_calls", "world_steps",
                        "frames_encoded", "encoding_calls", "decision_resets",
                        "expected_decisions", "expected_forward_calls",
                        "expected_world_steps", "expected_frames_encoded",
                        "expected_encoding_calls", "expected_decision_resets"):
                if not (isinstance(stats.get(key), int)
                        and not isinstance(stats.get(key), bool)):
                    return False
            if stats.get("decisions") != decisions:
                return False
            if stats.get("forward_calls") != fc:
                return False
            if stats.get("world_steps") != ws:
                return False
            if stats.get("frames_encoded") != ws:
                return False
            if stats.get("encoding_calls") != fc:
                return False
            if stats.get("decision_resets") != decisions * int(
                    cfg["plan_n_iters"]):
                return False
            if stats.get("expected_decisions") != decisions:
                return False
            if stats.get("expected_forward_calls") != fc:
                return False
            if stats.get("expected_world_steps") != ws:
                return False
            if stats.get("expected_frames_encoded") != ws:
                return False
            if stats.get("expected_encoding_calls") != fc:
                return False
            if stats.get("expected_decision_resets") != decisions * int(
                    cfg["plan_n_iters"]):
                return False
            for key in ("matches_expected",
                        "live_world_unchanged_during_plan",
                        "source_world_snapshot_cloned_per_candidate",
                        "world_snapshot_reset_each_cem_iteration",
                        "candidate_world_persists_across_horizon_within_iteration",
                        "true_next_frame_reencoded_by_online_encoder"):
                if stats.get(key) is not True:
                    return False
        else:
            if run.get("stepwise_action_agreement_vs_learned") is not None:
                return False
            if run.get("oracle_transition_stats") is not None:
                return False
        return True
    except Exception:
        return False


def _option_descriptor(option_id):
    spec = OPTION_SPECS[option_id]
    return {
        "option_id": option_id,
        "selected_option_index": int(SELECTED_OPTIONS.index(option_id)),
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


def _cell_descriptor(cell_id):
    oid, dyn = cell_id.split("::")
    return {
        "cell_id": cell_id,
        "option_id": oid,
        "dynamics": dyn,
        "deployable": bool(dyn == "learned"),
        "diagnostic_only": bool(dyn == "oracle_dynamics"),
        "uses_simulator_true_dynamics": bool(dyn == "oracle_dynamics"),
        "option": _option_descriptor(oid),
        "dynamics_order_index": int(DYNAMICS_ORDER.index(dyn)),
        "selected_option_index": int(SELECTED_OPTIONS.index(oid)),
    }


def _new_result(mode, cfg, protocol_sha, script_sha, stage2_info,
                stage1_info, train_data, heldout):
    options, dynamics, seeds = _active_scope(mode)
    planned = len(options) * len(dynamics) * len(seeds)
    if mode == "healthcheck":
        experiment = (
            "user-requested minimal Stage-3 health check: seed 139, frozen "
            "Stage-2 selected world model and both selected scoring options "
            "(value_only_h256, reward_plus_value_h64) x learned vs diagnostic "
            "oracle dynamics = 4 planning runs")
        note = (
            "Technical health check only; separate from the formal 12-run "
            "predictor-oracle decomposition (fresh seeds 139-141; fixed "
            "Stage-1 original residual world model reconstructed with exact "
            "Stage-2 config/seed and checked value-by-value against frozen "
            "Stage-2 results; 2 options x 2 dynamics x 3 seeds). Learned "
            "dynamics is deployable; oracle_dynamics is diagnostic only, "
            "uses simulator true next latents re-encoded online, and is NOT "
            "deployable. Primary metric planning_pellets_per_episode ↑; "
            "no 0.75 floor, no p-value or per-seed gate.")
    else:
        experiment = (
            "user-requested Stage-3 predictor-oracle planning decomposition "
            "on frozen Stage-2 selected world model (original residual, 64 "
            "episodes, default 219,461 params) and two best Stage-2 scoring "
            "options (value_only_h256, reward_plus_value_h64) on fresh seeds "
            "139-141: 2 options x 2 dynamics (learned, diagnostic "
            "oracle_dynamics) x 3 seeds = 12 planning runs")
        note = (
            "Post-hoc, user-specified bounded Stage-3 diagnostic; NOT a new "
            "model variant and NOT a deployable oracle planner. Stage 2 did "
            "not persist model checkpoints; world model and value heads "
            "h64/h256 are reconstructed with the exact Stage-2 config/seed "
            "and every model/head/learned-plan field is checked exact "
            "against frozen Stage-2 results; mismatch aborts. Oracle "
            "dynamics keeps same CEM code path, decisions seeds, candidates, "
            "budget, value head, reward head and value/reward scoring, "
            "replacing only each predictor latent transition with the true "
            "simulator one-step next frame re-encoded by the online encoder "
            "(cloned candidate worlds reset per CEM iteration from current "
            "decision snapshot). Oracle dynamics is diagnostic only and "
            "must never be mixed into deployable planning scores. Sole "
            "primary criterion: mean planning_pellets_per_episode ↑ and "
            "oracle_minus_learned difference; no 0.75 floor, no p-value, no "
            "per-seed-count threshold.")
    cell_results = {
        cell: {
            "cell_id": cell,
            "option_id": cell.split("::")[0],
            "dynamics": cell.split("::")[1],
            "deployable": bool(cell.endswith("::learned")),
            "diagnostic_only": bool(cell.endswith("::oracle_dynamics")),
            "uses_simulator_true_dynamics": bool(
                cell.endswith("::oracle_dynamics")),
            "runs": [],
            "summary": {},
            "cost_summary": {},
        } for cell in CELL_ORDER
    }
    return {
        "mode": mode,
        "experiment": experiment,
        "note": note,
        "protocol_file": PROTOCOL_REL,
        "protocol_sha256": protocol_sha,
        "script_file": "examples/sadl_predictor_oracle_decomp.py",
        "script_sha256": script_sha,
        "stage2_selection": stage2_info,
        "stage1_selection": stage1_info,
        "world_model_fixed_spec": dict(WORLD_MODEL_SPEC),
        "selected_options": list(SELECTED_OPTIONS),
        "dynamics_order": list(DYNAMICS_ORDER),
        "option_order": list(SELECTED_OPTIONS),
        "options": {
            oid: _option_descriptor(oid) for oid in SELECTED_OPTIONS},
        "cell_order": list(CELL_ORDER),
        "cells": {cell: _cell_descriptor(cell) for cell in CELL_ORDER},
        "deployability": {
            "learned": {
                "deployable": True, "diagnostic_only": False,
                "uses_simulator_true_dynamics": False,
                "description": "existing Stage-2 learned predictor "
                               "transitions through strict planning view",
            },
            "oracle_dynamics": {
                "deployable": False, "diagnostic_only": True,
                "uses_simulator_true_dynamics": True,
                "description": "diagnostic only: predictor latent transition "
                               "replaced by true simulator one-step next "
                               "frame re-encoded by online encoder; never "
                               "mix into deployable scores",
            },
        },
        "seeds": list(seeds),
        "fixed_config": dict(cfg),
        "config": {
            "world_model": {
                "fixed_selected_config_id": "original",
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
                "reconstructed_from_stage2_exact_config": True,
                "reconstructed_from_stage2_exact_seed": True,
                "not_a_new_model_variant": True,
                "parity_check": (
                    "model/head digests and all Stage-2 model/head/learned "
                    "plan payload fields checked exact before oracle runs; "
                    "any mismatch aborts"),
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
                "used_by": {
                    "256": "value_only_h256",
                    "64": "reward_plus_value_h64",
                },
                "shared_between_learned_and_oracle_for_each_option": True,
                "shared_between_selected_scorers": False,
            },
            "planning": {
                "episodes": cfg["plan_episodes"],
                "ep_len": cfg["plan_ep_len"],
                "plan_seed": cfg["plan_seed"],
                "seed_formula": (
                    "(plan_seed*100003 + ep*1009 + step) % (2**31-1)"),
                "planner": "latent_cem (same code path both dynamics arms)",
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
                    "z_{t+1}=next latent; R(z_t,a_t) for t=0..H-1"),
                "strict_view_learned": {
                    "value_only": "encode + nets['pred'] only "
                                  "(allow_reward=False)",
                    "reward_plus_value": "encode + nets['pred'] + "
                                         "nets['reward'] (allow_reward=True)",
                },
                "oracle_dynamics": {
                    "definition": (
                        "same plan_latent_cem RNG/seed/candidate action "
                        "sampling/CEM update/elite budget/value head/reward "
                        "head/scoring as learned; only each predictor latent "
                        "transition is replaced by true simulator one-step "
                        "transition: clone decision-time OrbyWorld snapshot "
                        "per CEM candidate, world_snapshot reset each CEM "
                        "iteration, same candidate clone persists across "
                        "horizon steps, step candidate action via real "
                        "OrbyWorld.step, render true next frame, re-encode "
                        "with online model.encode_batch"),
                    "deployable": False,
                    "diagnostic_only": True,
                    "uses_simulator_true_dynamics": True,
                    "must_not_be_mixed_into_deployable_scores": True,
                    "oracle_transitions_encoded_by_online_encoder": True,
                    "planner_facing_view": (
                        "oracle view exposes only encode + pred-transition "
                        "adapter + optional reward head; adapter internally "
                        "uses cloned simulator + online encoder; NOT a "
                        "deployable strict no-simulator view"),
                    "per_decision_forward_calls": int(
                        cfg["plan_n_iters"]) * int(cfg["plan_horizon"]),
                    "per_decision_world_steps": int(
                        cfg["plan_n_iters"]) * int(cfg["plan_horizon"])
                    * int(cfg["plan_n_samples"]),
                    "per_run_forward_calls": int(cfg["plan_episodes"])
                    * int(cfg["plan_ep_len"]) * int(cfg["plan_n_iters"])
                    * int(cfg["plan_horizon"]),
                    "per_run_world_steps": int(cfg["plan_episodes"])
                    * int(cfg["plan_ep_len"]) * int(cfg["plan_n_iters"])
                    * int(cfg["plan_horizon"]) * int(cfg["plan_n_samples"]),
                },
                "candidate_rollouts_per_decision": (
                    cfg["plan_n_samples"] * cfg["plan_n_iters"]),
                "action_budget_per_option_cell": (
                    cfg["plan_episodes"] * cfg["plan_ep_len"]),
                "uses_forbidden_shortcuts_in_learned_arm": False,
            },
            "dynamics_arms": {
                "learned": {
                    "deployable": True, "diagnostic_only": False,
                    "uses_simulator_true_dynamics": False},
                "oracle_dynamics": {
                    "deployable": False, "diagnostic_only": True,
                    "uses_simulator_true_dynamics": True},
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
        "cell_results": cell_results,
        "analysis": None,
        "decision": None,
        "integrity_after": None,
    }


def validate_healthcheck(result, cfg=None):
    cfg = FIXED_CONFIG if cfg is None else cfg
    checks = {}
    try:
        checks["mode_is_healthcheck"] = (
            result.get("mode") == "healthcheck")
        checks["seeds_only_139"] = (
            [int(s) for s in result.get("seeds", [])] == [HEALTHCHECK_SEED])
        checks["cell_order_is_4_cells"] = (
            list((result.get("cell_results") or {}).keys()) == CELL_ORDER)
        rs = result.get("run_status") or {}
        checks["run_status_complete"] = rs.get("complete") is True
        checks["no_aborted_reason"] = rs.get("aborted_reason") is None
        checks["not_exceeded"] = not bool(rs.get("exceeded"))
        checks["planned_runs_4"] = int(rs.get("planned_runs", -1)) == 4
        checks["completed_runs_4"] = int(rs.get("completed_runs", -1)) == 4
        checks["wall_within_cap"] = bool(
            _is_finite_num(rs.get("wall_seconds"))
            and float(rs["wall_seconds"]) <= float(cfg["max_seconds"]))
        models = result.get("models") or []
        checks["models_seed_139_only"] = (
            [int(m.get("seed", -1)) for m in models] == [HEALTHCHECK_SEED])
        checks["models_valid"] = bool(
            len(models) == 1
            and _model_record_ok(models[0], cfg, HEALTHCHECK_SEED))
        checks["models_aligned"] = bool(_models_aligned(result))
        checks["all_cells_aligned"] = bool(all(
            _cell_aligned(result, c) for c in CELL_ORDER))
        checks["all_run_records_valid"] = bool(all(
            len(_runs_for_cell(result, c)) == 1
            and _run_record_ok(_runs_for_cell(result, c)[0], c, cfg,
                               HEALTHCHECK_SEED)
            for c in CELL_ORDER))
        if len(models) == 1:
            m = models[0]
            parity = m.get("stage2_reconstruction_parity") or {}
            checks["stage2_reconstruction_all_exact"] = (
                parity.get("all_exact") is True
                and parity.get("all_exact_before_planning") is True
                and parity.get("all_learned_plans_exact") is True)
            checks["strict_view_permission_check_passed"] = bool(
                (m.get("strict_view_permission_check") or {}).get("passed")
                is True)
            checks["oracle_view_interface_check_passed"] = bool(
                (m.get("oracle_view_interface_check") or {}).get("passed")
                is True)
            checks["oracle_adapter_selfcheck_passed"] = bool(
                (m.get("oracle_adapter_selfcheck") or {}).get("passed")
                is True)
            checks["reuse_audit_ok"] = bool(
                (m.get("reuse_audit") or {}).get("no_new_model_variant_trained")
                is True)
        else:
            for key in ("stage2_reconstruction_all_exact",
                        "strict_view_permission_check_passed",
                        "oracle_view_interface_check_passed",
                        "oracle_adapter_selfcheck_passed",
                        "reuse_audit_ok"):
                checks[key] = False
        oracle_runs = []
        learned_runs = []
        for c in CELL_ORDER:
            for r in _runs_for_cell(result, c):
                if c.endswith("::oracle_dynamics"):
                    oracle_runs.append(r)
                else:
                    learned_runs.append(r)
        checks["oracle_flags_diagnostic_only"] = bool(
            len(oracle_runs) == 2 and all(
                r.get("deployable") is False
                and r.get("diagnostic_only") is True
                and r.get("uses_simulator_true_dynamics") is True
                for r in oracle_runs))
        checks["learned_flags_deployable"] = bool(
            len(learned_runs) == 2 and all(
                r.get("deployable") is True
                and r.get("diagnostic_only") is False
                and r.get("uses_simulator_true_dynamics") is False
                for r in learned_runs))
        checks["oracle_transition_stats_match_expected"] = bool(
            len(oracle_runs) == 2 and all(
                (r.get("oracle_transition_stats") or {}).get(
                    "matches_expected") is True
                for r in oracle_runs))
        checks["stepwise_action_agreement_valid"] = bool(
            len(oracle_runs) == 2 and all(
                isinstance(r.get("stepwise_action_agreement_vs_learned"), dict)
                and 0.0 <= float(r["stepwise_action_agreement_vs_learned"][
                    "mean"]) <= 1.0 for r in oracle_runs))
        checks["integrity_before_ok"] = bool(
            _integrity_ok(result.get("integrity_before") or {}))
        checks["integrity_after_ok"] = bool(
            _integrity_ok(result.get("integrity_after") or {}))
        checks["frozen_hash_count_68"] = (
            len(FROZEN_HASHES) == EXPECTED_FROZEN_COUNT)
        checks["decision_is_none_for_healthcheck"] = (
            result.get("decision") is None)
        checks["analysis_present"] = isinstance(
            result.get("analysis"), dict)
        checks["analysis_all_cells_aligned"] = bool(
            (result.get("analysis") or {}).get("all_cells_aligned") is True)
        proto_path = os.path.join(ROOT, PROTOCOL_REL)
        script_path = os.path.join(EXAMPLES, "sadl_predictor_oracle_decomp.py")
        checks["protocol_sha_matches_file"] = bool(
            os.path.exists(proto_path)
            and result.get("protocol_sha256") == _sha(proto_path))
        checks["script_sha_matches_file"] = bool(
            os.path.exists(script_path)
            and result.get("script_sha256") == _sha(script_path))
        checks["stage2_selection_verified"] = bool(
            (result.get("stage2_selection") or {}).get("not_reselected")
            is True
            and (result.get("stage2_selection") or {}).get("source_sha256")
            == STAGE2_RESULTS_SHA256)
    except Exception as e:  # noqa: BLE001
        checks["validator_exception"] = False
        return {"passed": False, "checks": checks,
                "errors": [repr(e)]}
    passed = bool(checks and all(checks.values()))
    return {"passed": passed, "checks": checks, "errors": []}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--healthcheck", action="store_true",
                        help="run the separate 4-run technical health check "
                             "at seed 139 (both options x both dynamics)")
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
        stage2_data, stage2_info = _load_verified_stage2()
        stage1_info = vp._load_verified_stage1()
    except Exception as e:
        raise SystemExit(
            f"frozen Stage-1/Stage-2 selection verification failed: {e}")

    integrity_before = _integrity_snapshot()
    if not _integrity_ok(integrity_before):
        raise SystemExit(
            "frozen historical/Stage-2 sha256 mismatch before run; refusing "
            "to run")

    cfg = FIXED_CONFIG
    print(
        "Stage-1/Stage-2 frozen selection verified: original residual "
        "(64 ep, default 219,461 params); selected options "
        f"{SELECTED_OPTIONS}; Stage-2 results sha256 "
        f"{STAGE2_RESULTS_SHA256}", flush=True)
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
        mode, cfg, protocol_sha, script_sha, stage2_info, stage1_info,
        train_data, heldout)
    options, dynamics, seeds = _active_scope(mode)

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
            model_record, runs = _run_seed(
                cfg, train_data, heldout, seed, stage2_data)
        except Exception as e:  # stop the whole batch immediately
            aborted_reason = f"run_error at seed={seed}: {e!r}"
            print("  " + aborted_reason + "; stopping", flush=True)
            result["models"].append(
                {"seed": int(seed), "status": "error", "error": repr(e)})
            break

        result["models"].append(model_record)
        for run in runs:
            result["cell_results"][run["cell_id"]]["runs"].append(run)
        result["run_status"]["completed_runs"] += len(runs)

        vhs = model_record["value_heads"]
        pc = model_record["reward_head_precheck"]
        parity = model_record["stage2_reconstruction_parity"]
        print(
            f"=== seed {seed}: train={model_record['train_seconds']:.2f}s "
            f"vheads(64/256)={vhs['64']['train_seconds']:.2f}/"
            f"{vhs['256']['train_seconds']:.2f}s "
            f"params={model_record['param_count']} "
            f"reward_corr={pc['corr']:.3f} reward_auc={pc['auc']:.3f} "
            f"pred_norm="
            f"{model_record['world_model_diagnostics']['pred_norm_mse']:.4f} "
            f"stage2_parity={parity['all_exact']} "
            f"oracle_selfcheck={model_record['oracle_adapter_selfcheck']['passed']} "
            f"oracle_view_ok={model_record['oracle_view_interface_check']['passed']} "
            f"===", flush=True)
        for run in runs:
            m = run["metrics"]
            agr = run.get("stepwise_action_agreement_vs_learned")
            agr_text = ("n/a" if agr is None
                        else f"{agr['mean']:.4f}")
            dyn = run["dynamics"]
            tag = "DIAGNOSTIC_ONLY_NOT_DEPLOYABLE" \
                if dyn == "oracle_dynamics" else "deployable"
            print(
                f"  {run['cell_id']:44s} [{tag}] "
                f"pellets={m[METRIC_PLAN]:.4f} "
                f"dist={m[METRIC_DIST]:.2f} "
                f"action_agreement_vs_learned={agr_text} "
                f"plan={run['plan_seconds']:.2f}s", flush=True)

        elapsed = time.time() - t_run_start
        if elapsed > cfg["max_seconds"]:
            exceeded = True
            aborted_reason = (
                "wall_seconds_exceeded_after_run: "
                f"{elapsed:.3f}s > {cfg['max_seconds']}s")
            print("  " + aborted_reason + "; stopping", flush=True)
            break

    for cell in CELL_ORDER:
        c = result["cell_results"][cell]
        runs = c["runs"]
        c["summary"] = v2._summary_numeric(runs)
        c["cost_summary"] = v2._cost_summary(runs)

    expected_ok = bool(
        _models_aligned(result)
        and all(_cell_aligned(result, c) for c in CELL_ORDER))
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
    print(f"wrote {out_path}", flush=True)

    if mode == "healthcheck":
        hc = result["healthcheck"]
        print("\n=== health check (technical only) ===", flush=True)
        print("passed:", hc["passed"], flush=True)
        for key, val in hc["checks"].items():
            print(f"  {key}: {val}", flush=True)
        print("status:", json.dumps(status), flush=True)
        after = result["integrity_after"]
        print("integrity after:",
              after["frozen_key_files_all_unchanged"],
              after["pending"] if False else "",
              after["prior_screening_historical_hashes"].get(
                  "all_unchanged"),
              after["prior_screening_historical_hashes"].get("count"),
              flush=True)
        if not hc["passed"]:
            raise SystemExit(2)
        return

    print("\n=== summary by option (mean +/- std over seeds 139-141) ===",
          flush=True)
    dec = result["decision"]
    for oid in SELECTED_OPTIONS:
        lc = analysis["by_cell"][f"{oid}::learned"]
        oc = analysis["by_cell"][f"{oid}::oracle_dynamics"]
        print(f"[{oid}] hidden={OPTION_SPECS[oid]['value_head_hidden']}",
              flush=True)
        print(
            f"    learned (deployable):              "
            f"{lc['metrics'][METRIC_PLAN]['mean']:.4f} +/- "
            f"{lc['metrics'][METRIC_PLAN]['std']:.4f}  "
            f"dist={lc['metrics'][METRIC_DIST]['mean']:.2f}",
            flush=True)
        print(
            f"    oracle_dynamics (DIAGNOSTIC ONLY): "
            f"{oc['metrics'][METRIC_PLAN]['mean']:.4f} +/- "
            f"{oc['metrics'][METRIC_PLAN]['std']:.4f}  "
            f"dist={oc['metrics'][METRIC_DIST]['mean']:.2f}  "
            f"action_agreement="
            f"{oc['action_agreement']['mean']:.4f}",
            flush=True)
        diff = dec["oracle_minus_learned_by_option"][oid]
        print(f"    oracle_minus_learned:              {diff:+.4f}",
              flush=True)
    print(f"\nverdict: {dec['verdict']}", flush=True)
    print(
        f"predictor_error_contribution_verdict: "
        f"{dec['predictor_error_contribution_verdict']}", flush=True)
    print(f"wall_seconds: {status['wall_seconds']:.2f}", flush=True)
    after = result["integrity_after"]
    print("integrity after:",
          after["frozen_key_files_all_unchanged"],
          after["prior_screening_historical_hashes"].get("all_unchanged"),
          after["prior_screening_historical_hashes"].get("count"),
          flush=True)


if __name__ == "__main__":
    main()
