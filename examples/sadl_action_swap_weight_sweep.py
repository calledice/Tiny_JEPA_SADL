"""Pre-registered action-swap weight sweep on the fixed Stage-1 original residual model (Stage 6).

Four arms on fresh held-out seeds 150,151,152, all on the Stage-1 selected
``original`` residual world model (64 train episodes / 2048 transitions,
default capacity 219,461 params, ``pred_residual=True``, ``rollout_steps=0``,
no SADL, 600 steps / batch 128 / lr 3e-4):
  * weight_0.0 (baseline): no action-swap objective.  Because
    ``tiny_jepa.train`` forbids ``pred_action_swap=True`` with
    ``action_swap_weight <= 0``, the baseline uses ``pred_action_swap=False``
    with inert ``action_swap_weight=0.0`` and ``action_swap_tau=1.0``, which
    is behaviourally identical to the Stage 1/4/5 residual baseline.
  * weight_0.1 / weight_0.25 / weight_0.5: identical except
    ``pred_action_swap=True`` with the stated ``action_swap_weight`` and
    ``action_swap_tau=1.0``.

Each trained world model is read out with two pre-registered planning
scorers reusing the same world/reward heads:
  * value_only_h256 (no reward head; secondary readout)
  * reward_plus_value_h64 (beta=1.0; PRIMARY pre-registered endpoint)

Primary criterion (Kong's simplified mean rule, no p-value / per-seed gate):
  compare arms by mean ``planning_pellets_per_episode`` under
  ``reward_plus_value_h64`` over seeds 150-152.  If a non-zero weight arm
  beats the weight=0.0 baseline mean by more than 1e-12, the non-zero weight
  with the highest mean (ties broken toward the smallest weight) is
  ``BEST_ACTION_SWAP_WEIGHT``; otherwise the verdict is
  ``NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE`` (best weight 0.0).
  ``value_only_h256`` and all predictor/reward/action diagnostics are
  reported descriptively and never gate the verdict.

All four arms are learned, deployable models; no oracle dynamics is used.
See ``experiments/sadl_action_swap_weight_sweep/protocol.md`` for the
pre-registration.  Pure NumPy.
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
import sadl_predictor_oracle_decomp as s3  # noqa: E402
import sadl_planning_recheck as rk  # noqa: E402
import sadl_v2_compare as v2  # noqa: E402
import sadl_v7_screen as v7  # noqa: E402
import sadl_valuehead_planning_compare as vp  # noqa: E402
from tiny_jepa._orby import collect_episodes  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

EXP_DIR_REL = "experiments/sadl_action_swap_weight_sweep"
PROTOCOL_REL = EXP_DIR_REL + "/protocol.md"
RESULTS_REL = EXP_DIR_REL + "/results.json"
HEALTHCHECK_REL = EXP_DIR_REL + "/healthcheck.json"
SCRIPT_REL = "examples/sadl_action_swap_weight_sweep.py"

EXPERIMENT = "sadl_action_swap_weight_sweep"
SEEDS = [150, 151, 152]
HEALTHCHECK_SEED = 150
ARM_WEIGHTS = [0.0, 0.1, 0.25, 0.5]
ARM_ORDER = ["weight_0.0", "weight_0.1", "weight_0.25", "weight_0.5"]
BASELINE_ARM = "weight_0.0"
SCORER_ORDER = ["value_only_h256", "reward_plus_value_h64"]
CELL_ORDER = [
    f"{arm}::{oid}" for arm in ARM_ORDER for oid in SCORER_ORDER]
PRIMARY_OPTION = "reward_plus_value_h64"
SECONDARY_OPTION = "value_only_h256"
VALUE_HIDDENS = [64, 256]

EXPECTED_WORLD_MODEL_PARAMS = 219461
EXPECTED_REWARD_HEAD_PARAMS = 2497
EXPECTED_VALUE_HEAD_PARAMS = {64: 6337, 256: 74497}

ACTION_SWAP_TAU = 1.0
BASE_TRAIN_KWARGS = {
    "pred_residual": True,
    "capacity": "default",
    "rollout_steps": 0,
}
ACTION_SWAP_WEIGHTS = dict(zip(ARM_ORDER, ARM_WEIGHTS))


def _arm_spec(index, weight):
    arm = f"weight_{weight}"
    enabled = bool(weight > 0.0)
    if enabled:
        desc = ("Stage-1 original residual world model plus action-swap "
                f"predictor objective (weight={weight}, tau={ACTION_SWAP_TAU})")
    else:
        desc = ("Stage-1 original residual world model baseline; "
                "pred_action_swap=False with inert action_swap_weight=0.0 "
                f"and action_swap_tau={ACTION_SWAP_TAU}")
    return {
        "arm_order_index": int(index),
        "arm": arm,
        "pred_residual": True,
        "capacity": "default",
        "rollout_steps": 0,
        "pred_action_swap": enabled,
        "action_swap_weight": float(weight),
        "action_swap_tau": float(ACTION_SWAP_TAU),
        "sadl_enabled": False,
        "description": desc,
        "train_kwargs": {
            "pred_residual": True,
            "capacity": "default",
            "rollout_steps": 0,
            "pred_action_swap": enabled,
            "action_swap_weight": float(weight),
            "action_swap_tau": float(ACTION_SWAP_TAU),
        },
    }


ARM_SPECS = {arm: _arm_spec(i, w)
             for i, (arm, w) in enumerate(zip(ARM_ORDER, ARM_WEIGHTS))}

WORLD_MODEL_BASE = {
    "selected_config_id": "original",
    "train_episodes": 64,
    "train_transitions": 2048,
    "capacity": "default",
    "param_count": EXPECTED_WORLD_MODEL_PARAMS,
    "pred_residual": True,
    "rollout_steps": 0,
    "sadl_enabled": False,
    "source_stage1_results_rel": rk.PRIOR_SCREEN_REL,
}


def _option_spec(oid):
    base = dict(vp.OPTION_SPECS[oid])
    base["option_order_index"] = SCORER_ORDER.index(oid)
    return base


OPTION_SPECS = {oid: _option_spec(oid) for oid in SCORER_ORDER}

FIXED_CONFIG = dict(vp.FIXED_CONFIG)
FIXED_CONFIG["value_hiddens"] = list(VALUE_HIDDENS)
FIXED_CONFIG["max_seconds"] = 1200.0

# The fixed non-arm world-model settings must match Stage 2's frozen protocol
# config exactly except for the two selected hidden sizes and wall cap.
for _k, _v in vp.FIXED_CONFIG.items():
    if _k in ("value_hiddens", "max_seconds"):
        continue
    if FIXED_CONFIG[_k] != _v:
        raise RuntimeError(f"FIXED_CONFIG drift on {_k}")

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
METRIC_ACTION_EXPLAINED = "action_explained_latent_variance_fraction"
METRIC_ACTION_TO_STATE = "predictor_action_to_state_variance_ratio"
METRIC_SWAP_GAP = "predictor_action_swap_mse_gap"
METRIC_SWAP_GAP_NORM = "predictor_action_swap_mse_gap_normalized"
METRIC_SWAP_TRUE_MSE = "predictor_action_swap_true_mse"
METRIC_SWAP_OTHER_MSE = "predictor_action_swap_other_mse"
REP_RANK_KEYS = (
    "z_effective_rank", "h_effective_rank",
    "pred_z_effective_rank", "pred_h_effective_rank",
)
WORLD_DIAG_KEYS = (
    METRIC_PRED, METRIC_PRED_RAW, METRIC_COPY_RAW, METRIC_ACTION_EXPLAINED,
    METRIC_ACTION_TO_STATE,
)
SWAP_DIAG_KEYS = (
    METRIC_SWAP_GAP, METRIC_SWAP_GAP_NORM, METRIC_SWAP_TRUE_MSE,
    METRIC_SWAP_OTHER_MSE, "copy_latent_mse_1step_check",
)
REWARD_DIAG_KEYS = (
    METRIC_REWARD_CORR, METRIC_REWARD_AUC, METRIC_REWARD_R2,
    METRIC_REWARD_MSE,
)
VALUE_DIAG_KEYS = (METRIC_VALUE_REAL, METRIC_VALUE_IMAG)
DIAGNOSTIC_KEYS = (
    METRIC_VALUE_REAL, METRIC_VALUE_IMAG,
    METRIC_REWARD_CORR, METRIC_REWARD_AUC, METRIC_REWARD_R2,
    METRIC_REWARD_MSE,
    METRIC_PRED, METRIC_PRED_RAW, METRIC_COPY_RAW,
    METRIC_ACTION_EXPLAINED, METRIC_ACTION_TO_STATE,
    METRIC_SWAP_GAP, METRIC_SWAP_GAP_NORM, METRIC_SWAP_TRUE_MSE,
    METRIC_SWAP_OTHER_MSE,
) + REP_RANK_KEYS

TIE_TOL = 1e-12
VERDICT_BEST = "BEST_ACTION_SWAP_WEIGHT"
VERDICT_NO_WEIGHT = "NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE"
VERDICT_INCOMPLETE = "INCOMPLETE"
PRIMARY_CRITERION = (
    "mean over seeds 150-152 of planning_pellets_per_episode under "
    "reward_plus_value_h64: if any non-zero weight mean exceeds weight=0.0 "
    "baseline mean by > 1e-12 -> BEST_ACTION_SWAP_WEIGHT (highest non-zero "
    "weight mean; ties broken toward the smallest weight), else "
    "NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE")

# ---------------------------------------------------------------------------
# Frozen integrity: 68 Stage-1/2/3 entries + 22 Stage-3 + 21 Stage-4 +
# 18 committed Stage-5 entries (README excluded) = 129
# ---------------------------------------------------------------------------

STAGE3_FROZEN_FILES = {
    "examples/sadl_predictor_oracle_decomp.py":
        "e7d929f7849af192707f6c27bf2e81a7e6f56aa0cc35d410185347150f697a4b",
    "tests/test_sadl_predictor_oracle_decomp.py":
        "1b3990d1fb443b10837845f22b4b98ef036783ba8ae632393db6e4d4d88e3a06",
    "tests/test_sadl_predictor_oracle_decomp_artifacts.py":
        "304eb08c615940b8b50e8913cc6ab1ddc52f5a98b7f49d140e50c1e914471393",
    "experiments/sadl_predictor_oracle_decomp/protocol.md":
        "70fd16e984b37085ad7062be536878e3888fb4a9830e90fcdee9ff092874d473",
    "experiments/sadl_predictor_oracle_decomp/make_summary.py":
        "9f6f6bd03329c43daf517665ab6200837889a1dab85b27886b2d734f56ff835c",
    "experiments/sadl_predictor_oracle_decomp/report.md":
        "41f12f58e7045efdd4aeb591e169b87e15f976b666db5addcfa6720f66e3dc55",
    "experiments/sadl_predictor_oracle_decomp/results.json":
        "78c9635c0473c71250b87158a024b0a74d3f60063db1289f74da12b5c8cab239",
    "experiments/sadl_predictor_oracle_decomp/run.log":
        "548ef61271d25d871b8f08e349a2dfb72ed37419a6f330ba24fd50074f6ada65",
    "experiments/sadl_predictor_oracle_decomp/healthcheck.json":
        "a2c37d5546bb415038035c79421eed3e754c89849ad2076ba9144cdb2185421a",
    "experiments/sadl_predictor_oracle_decomp/healthcheck.log":
        "a67528810edd26d9e01beb7838430c700a5be3e5d192a69ace8867305a1ed457",
    "experiments/sadl_predictor_oracle_decomp/healthcheck_parity.json":
        "ea42a55ac592b3859de2d89705e8f43a121d0e190931fe5cfe0a7a4d9b0c6ea4",
    "experiments/sadl_predictor_oracle_decomp/summary_table.csv":
        "14227154c962e8f65c44511c70096ae5be8c51e3d0a2abc2527c0fabdbe93f0c",
    "experiments/sadl_predictor_oracle_decomp/oracle_dynamics_contrasts.csv":
        "03e9213d341b98639d1207d8649851e20d72f036b4f47b04cd6dbd53c5e67a1e",
    "experiments/sadl_predictor_oracle_decomp/per_seed_metrics.csv":
        "cd2d7d781b099a0da6a714c8089736754beaadac41755db9c6d8309853c02e58",
    "experiments/sadl_predictor_oracle_decomp/model_diagnostics.csv":
        "c2955484c748564a6fe1f715c4dcfdba1e40de4b5ce64477b9074499f66a9869",
    "experiments/sadl_predictor_oracle_decomp/predictor_oracle_summary.png":
        "e7721168b98645b6b8a1172114e08ea6dcd310ea30e1e02a8d91c745b8d35c74",
    "experiments/sadl_predictor_oracle_decomp/make_summary.log":
        "9f4efa85aa67d231ad6437c2abf385f51fffcec514424e027f174fc4f3768442",
    "experiments/sadl_predictor_oracle_decomp/test_run.log":
        "9d2d55642c3134e42f2f2d29da28722f00582ee54e38fa6856d23e0ca725717c",
    "experiments/sadl_predictor_oracle_decomp/attempt1_attempt2_parity.json":
        "e537e76698b821cc7d9074bf2785b4acf56ef9fc52d4092d2bd014b501d064d9",
    "experiments/sadl_predictor_oracle_decomp/attempts/"
    "attempt1_wall_exceeded/manifest.json":
        "a16935ce8729c8d509b804ba0e0c8213ff09dba4195ecbc855fec0399b124008",
    "experiments/sadl_predictor_oracle_decomp/attempts/"
    "attempt1_wall_exceeded/results.json":
        "18584f97c4f67a66d911b87e78bfe6c97089b70ec0f33a24966810ec82ca958a",
    "experiments/sadl_predictor_oracle_decomp/attempts/"
    "attempt1_wall_exceeded/run.log":
        "afd5d754cb4918304649e0131bb67160bbea16e2c81616d60bc976c334e88bd3",
}

STAGE4_FROZEN_FILES = {
    "examples/sadl_action_swap_compare.py":
        "53caf4c7762d0c0339d03fe87ab25b99b1f404949e58febb0c078aee27a1c5fe",
    "experiments/sadl_action_swap_compare/action_swap_contrasts.csv":
        "a8e7b3bb1d0c950a2922a80af66ac55f5df99192d71be7e61a186bc625da7363",
    "experiments/sadl_action_swap_compare/action_swap_planning_summary.png":
        "4f11484fe46c5465692b9197bd2071fc1985cf62a27de57b256d27afce1d10d5",
    "experiments/sadl_action_swap_compare/attempts/"
    "healthcheck_attempt1_keyerror/healthcheck.log":
        "94ee81156e4ddccb4306d2dc419bf0edec2bfe57cc2565be2d1337898abe57c1",
    "experiments/sadl_action_swap_compare/attempts/"
    "healthcheck_attempt2_reward_key_check/healthcheck.json":
        "a193b72e2a49ec41bc6383998ed346012b716dce4167ebab089132084d9efc13",
    "experiments/sadl_action_swap_compare/attempts/"
    "healthcheck_attempt2_reward_key_check/healthcheck.log":
        "43d1f721a61225723b977abc4f92da383cff5af33dda796e256ecc43c9c83d0a",
    "experiments/sadl_action_swap_compare/healthcheck.json":
        "0684adbb1c9baaec5213850ee62b638960a1c4ac02bdd540f33dbb07ae01172c",
    "experiments/sadl_action_swap_compare/healthcheck.log":
        "79da564328eccf07ec3f936924230ad2cd6343c1ba808d9c8822e994ca0d5bb7",
    "experiments/sadl_action_swap_compare/healthcheck_parity.json":
        "289a49241853a530cc4aee550d7a50ec4eb78281824d5e5948bee9c4862b5783",
    "experiments/sadl_action_swap_compare/make_summary.log":
        "e43dafcffab477d50e7dc5308d1cc3a48f2cc96e4989d5709a6b551e861452f5",
    "experiments/sadl_action_swap_compare/make_summary.py":
        "ec6617c0498efe75885d3bae92fd8692ba0923d967cca7ff9ee8dda29d6ace68",
    "experiments/sadl_action_swap_compare/model_diagnostics.csv":
        "8ceb550a8df00e996dc9ee11fef2460ba04dfdbbb4e6a5751a11ee284c613510",
    "experiments/sadl_action_swap_compare/per_seed_metrics.csv":
        "68553af809270cee11b871b109188757a51c82cec0c9cf0a6859811d8c43eebe",
    "experiments/sadl_action_swap_compare/protocol.md":
        "5457498e5cc2ebef30b78d706338e2b9e32f30c839d1e6d7430d691947d73d4a",
    "experiments/sadl_action_swap_compare/report.md":
        "81a38c6a40cd6a3b7195d8052d8bb256ca92faa832c91d7d61b8cee10cadfe59",
    "experiments/sadl_action_swap_compare/results.json":
        "32d15cf42c0f1ea0fbc50ba96443fa3934db92984ae6b498541704fc15d7c67d",
    "experiments/sadl_action_swap_compare/run.log":
        "ac4117872e2eaf3d24aabdee8fb5973f0b2ab59baa7d53aecc724815b1fe4b2f",
    "experiments/sadl_action_swap_compare/summary_table.csv":
        "3db94cfd6aca8d1b326d6ffff8be3cb08a27c28d33080620eb4355241247e4de",
    "experiments/sadl_action_swap_compare/test_run.log":
        "75826a33bb82f15fb37207e927260ca2b41fa72a0dca65cd7dc56285bd1d7551",
    "tests/test_sadl_action_swap_compare.py":
        "b1d7ff2c6380f89850884d8ff82e71ab31c0c451fb5c0108ce567c7cb901c697",
    "tests/test_sadl_action_swap_compare_artifacts.py":
        "7f517007f7ea84ebbf12e6b18ed180e8fdecbb569293473eab01b8ef11b8d4fd",
}

STAGE5_FROZEN_FILES = {
    "examples/sadl_action_swap_replicate.py":
        "0619d608c60140144d7144dd442c6a300ab57ddeee4f679c24ad8297cbbad8ab",
    "tests/test_sadl_action_swap_replicate.py":
        "d66cbd012189e4f64d164025cf3fbe52ff957c0289f6ee2c1dadfb0d5c199db7",
    "tests/test_sadl_action_swap_replicate_artifacts.py":
        "a033cd4ed397fb201da23f90589a10c1a0aab861006c793cd5899a7236f5912b",
    "experiments/sadl_action_swap_replicate/make_summary.py":
        "c23f955c595eb5ba16408b5ae1bca6f23c3e8e3ecfb174001ca0e926f0f6f0ad",
    "experiments/sadl_action_swap_replicate/protocol.md":
        "74b07bfd4de59d59c7f4fd39a4fa8f37d3d3fd700300974e92fc3da4c499e4c8",
    "experiments/sadl_action_swap_replicate/report.md":
        "1d0291c816b4d6aaf2a28e84463c93bb66a14a25fcd5c7463d841fb9a8500920",
    "experiments/sadl_action_swap_replicate/results.json":
        "f4f83412a1798830ef7fc0e49d70211c81621634df3c147e1e3168fe9db13bb4",
    "experiments/sadl_action_swap_replicate/run.log":
        "5d8451f986a6f785652b323a5f0cde0a4c9b4696b2dc3d4251365560a0b5aa00",
    "experiments/sadl_action_swap_replicate/healthcheck.json":
        "ee814e64492db52fc605694f2bfc77be4994df5465504090926fc00b95005ebe",
    "experiments/sadl_action_swap_replicate/healthcheck.log":
        "9eb95e941124cb909e51fe47352d05dc223d143005b08aa7effe00a42cc7346c",
    "experiments/sadl_action_swap_replicate/healthcheck_parity.json":
        "ef3d7233493746086eccd44a83f0740a9b230e18b3c041b1318b257c535463cd",
    "experiments/sadl_action_swap_replicate/summary_table.csv":
        "35f3ee4ae694ef02d7c0884d05047a9d39fb36b87e20df24e6090358b1877a78",
    "experiments/sadl_action_swap_replicate/action_swap_contrasts.csv":
        "4d0b1425f429d82c38840fe1a6bef8dc2b7b655d4590c901c3b3107e3e876781",
    "experiments/sadl_action_swap_replicate/per_seed_metrics.csv":
        "df1498859ad6aa5f6c01323a930ccd7fbe31f03aa3ed3b84e6a6857f50eabf57",
    "experiments/sadl_action_swap_replicate/model_diagnostics.csv":
        "c41e5212a760502fa81f1a25e9225d3e41307d3af0b7c427eb2aa01fa5ac3735",
    "experiments/sadl_action_swap_replicate/action_swap_planning_summary.png":
        "a76a4b23500d73adae68ca1473ea714ce9984d86ef192c1c5d56493c026e4016",
    "experiments/sadl_action_swap_replicate/make_summary.log":
        "d282f830f3018a535c8031c8ce8d236460a488150947ab97985719d2ca759d8b",
    "experiments/sadl_action_swap_replicate/test_run.log":
        "ddb790fd7137ed325d03ce4b32462b9274bc971db3ed391696c5407d2a9603fe",
}

FROZEN_HASHES = dict(s3.FROZEN_HASHES)
FROZEN_HASHES.update(STAGE3_FROZEN_FILES)
FROZEN_HASHES.update(STAGE4_FROZEN_FILES)
FROZEN_HASHES.update(STAGE5_FROZEN_FILES)
EXPECTED_FROZEN_COUNT = 129
EXPECTED_PRIOR_SCREEN_COUNT = 48
if len(FROZEN_HASHES) != EXPECTED_FROZEN_COUNT:
    raise RuntimeError(
        f"expected {EXPECTED_FROZEN_COUNT} frozen entries, got "
        f"{len(FROZEN_HASHES)}")


def _sha(path):
    return s3._sha(path)


def _is_finite_num(x):
    return vp._is_finite_num(x)


def _stats(values):
    return vp._stats(values)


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


def _arm_wm_dict(arm):
    spec_arm = ARM_SPECS[arm]
    return {
        "selected_config_id": "original",
        "train_episodes": 64,
        "train_transitions": 2048,
        "capacity": "default",
        "arm": arm,
        "param_count": EXPECTED_WORLD_MODEL_PARAMS,
        "train_kwargs": dict(spec_arm["train_kwargs"]),
        "action_swap_enabled": bool(spec_arm["pred_action_swap"]),
        "action_swap_weight": float(spec_arm["action_swap_weight"]),
        "action_swap_tau": float(spec_arm["action_swap_tau"]),
    }


def _arm_payload():
    return {
        arm: {
            "arm": arm,
            "arm_order_index": int(ARM_SPECS[arm]["arm_order_index"]),
            "pred_action_swap": bool(ARM_SPECS[arm]["pred_action_swap"]),
            "action_swap_weight": float(ARM_SPECS[arm]["action_swap_weight"]),
            "action_swap_tau": float(ARM_SPECS[arm]["action_swap_tau"]),
            "sadl_enabled": False,
            "train_kwargs": dict(ARM_SPECS[arm]["train_kwargs"]),
            "description": ARM_SPECS[arm]["description"],
        }
        for arm in ARM_ORDER
    }


def _cell_id(arm, oid):
    return f"{arm}::{oid}"


def _parse_cell_id(cell_id):
    arm, oid = str(cell_id).split("::", 1)
    return arm, oid


def _cell_descriptor(arm, oid):
    spec = OPTION_SPECS[oid]
    return {
        "cell_id": _cell_id(arm, oid),
        "arm": arm,
        "option_id": oid,
        "scorer": spec["scorer"],
        "value_head_hidden": spec["value_head_hidden"],
        "value_head_param_count": spec["value_head_param_count"],
        "use_value_head": bool(spec["use_value_head"]),
        "use_reward_head": bool(spec["use_reward_head"]),
        "reward_value_weight": spec["reward_value_weight"],
        "allow_reward": bool(spec["allow_reward"]),
        "score_definition": spec["score_definition"],
        "primary": bool(oid == PRIMARY_OPTION),
        "readout_role": "primary" if oid == PRIMARY_OPTION else "secondary",
    }


def _model_world_metrics(record):
    d = record["world_model_diagnostics"]
    rep = record["representation_diagnostics"]
    sw = record["action_swap_diagnostics"]
    pc = record["reward_head_precheck"]
    out = {
        METRIC_PRED: float(d["pred_norm_mse"]),
        METRIC_PRED_RAW: float(d["pred_mse_1step"]),
        METRIC_COPY_RAW: float(d["copy_latent_mse_1step"]),
        METRIC_ACTION_EXPLAINED: float(
            d["action_explained_latent_variance_fraction"]),
        METRIC_ACTION_TO_STATE: float(
            d["predictor_action_to_state_variance_ratio"]),
        METRIC_SWAP_GAP: float(sw["predictor_action_swap_mse_gap"]),
        METRIC_SWAP_GAP_NORM: float(
            sw["predictor_action_swap_mse_gap_normalized"]),
        METRIC_SWAP_TRUE_MSE: float(sw["predictor_action_swap_true_mse"]),
        METRIC_SWAP_OTHER_MSE: float(sw["predictor_action_swap_other_mse"]),
        METRIC_REWARD_CORR: float(pc["corr"]),
        METRIC_REWARD_AUC: float(pc["auc"]),
        METRIC_REWARD_R2: float(pc["r2"]),
        METRIC_REWARD_MSE: float(pc["mse"]),
    }
    for key in REP_RANK_KEYS:
        out[key] = float(rep[key])
    return out


# ---------------------------------------------------------------------------
# One seed x arm: 1 world model, 2 value heads (used once each), 2 readouts
# ---------------------------------------------------------------------------

def _run_seed_arm(cfg, train_data, heldout, arm, seed):
    """Train one world model for ``arm``, two value heads, two readouts."""
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown arm {arm!r}")
    spec_arm = ARM_SPECS[arm]
    t_seed0 = time.time()
    hist = []
    t0 = time.time()
    model = train_on_data(
        train_data["frames"], train_data["actions"], train_data["shaped"],
        pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
        steps=cfg["steps"], batch=cfg["batch"], seed=seed,
        log_every=0, sigreg_m=cfg["sigreg_m"], history=hist,
        lr=cfg["lr"], **spec_arm["train_kwargs"])
    t_train = time.time() - t0
    params = v2._param_count(model)
    if int(params) != int(EXPECTED_WORLD_MODEL_PARAMS):
        raise RuntimeError(
            f"world model param_count {params} != "
            f"{EXPECTED_WORLD_MODEL_PARAMS}")
    reward_params = vp._net_param_count(model.nets["reward"])
    if int(reward_params) != int(EXPECTED_REWARD_HEAD_PARAMS):
        raise RuntimeError(
            f"reward head param_count {reward_params} != "
            f"{EXPECTED_REWARD_HEAD_PARAMS}")
    model_digest_before = vp._model_param_digest(model)
    perm = vp._strict_view_permission_check(model)
    if not perm.get("passed"):
        raise RuntimeError(f"strict view permission check failed: {perm}")
    reward_pc = vp._reward_head_precheck(
        model, heldout, pred_samples=cfg["pred_samples"],
        pred_seed=cfg["pred_seed"])
    if not reward_pc.get("finite"):
        raise RuntimeError(f"non-finite reward precheck: {reward_pc}")
    swap = v7._action_swap_gap(
        model, heldout, pred_samples=cfg["pred_samples"],
        pred_seed=cfg["pred_seed"])
    for key in SWAP_DIAG_KEYS:
        if not _is_finite_num(swap.get(key)):
            raise RuntimeError(f"non-finite action-swap diagnostic {key}")
    hist_summary = v2._summarize_history(hist)
    if spec_arm["pred_action_swap"]:
        for key in ("action_swap", "action_swap_acc"):
            if key not in hist_summary:
                raise RuntimeError(
                    f"action-swap arm history missing {key}")
    else:
        if "action_swap" in hist_summary or "action_swap_acc" in hist_summary:
            raise RuntimeError(
                "baseline arm unexpectedly logged action-swap history")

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
        pc = vp._net_param_count(vh.net)
        if int(pc) != int(EXPECTED_VALUE_HEAD_PARAMS[int(h)]):
            raise RuntimeError(
                f"value head h={h} param_count {pc} != "
                f"{EXPECTED_VALUE_HEAD_PARAMS[int(h)]}")
        digest = vp._param_digest([vh.net])
        diag = lpe.latent_geometry_diagnostics(
            model, train_data, heldout, vh,
            pred_samples=cfg["pred_samples"], pred_seed=cfg["pred_seed"],
            sigma=cfg["value_sigma"])
        for key in VALUE_DIAG_KEYS:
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
        used_by = [oid for oid in SCORER_ORDER
                   if OPTION_SPECS[oid]["value_head_hidden"] == int(h)]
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
                METRIC_VALUE_REAL: float(diag[METRIC_VALUE_REAL]),
                METRIC_VALUE_IMAG: float(diag[METRIC_VALUE_IMAG]),
            },
            "used_by_options": used_by,
            "param_digest_before_planning": digest,
            "param_digest_after_planning": None,
            "params_unchanged_after_planning": None,
        }

    common_keys = (
        METRIC_ACTION_EXPLAINED, METRIC_ACTION_TO_STATE,
        METRIC_PRED_RAW, METRIC_COPY_RAW,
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
    pred_mse = float(base_diag[METRIC_PRED_RAW])
    copy_mse = float(base_diag[METRIC_COPY_RAW])
    if copy_mse == 0.0:
        raise RuntimeError("copy_latent_mse_1step is zero")
    pred_norm = float(pred_mse / copy_mse)
    world_model_diag = {
        METRIC_ACTION_EXPLAINED: float(
            base_diag[METRIC_ACTION_EXPLAINED]),
        METRIC_ACTION_TO_STATE: float(
            base_diag[METRIC_ACTION_TO_STATE]),
        METRIC_PRED_RAW: pred_mse,
        METRIC_COPY_RAW: copy_mse,
        METRIC_PRED: pred_norm,
    }
    rep = v2._representation_diagnostics(
        model, heldout, cfg["pred_samples"], cfg["pred_seed"])
    for key in REP_RANK_KEYS:
        if not _is_finite_num(rep.get(key)):
            raise RuntimeError(
                f"non-finite representation diagnostic {key}: "
                f"{rep.get(key)!r}")
    swap_diag = {
        key: float(swap[key]) for key in SWAP_DIAG_KEYS}
    swap_diag["pred_samples"] = int(swap["pred_samples"])
    swap_diag["pred_seed"] = int(swap["pred_seed"])

    runs = []
    for oid in SCORER_ORDER:
        spec = OPTION_SPECS[oid]
        h = int(spec["value_head_hidden"])
        vh = heads[h]
        t2 = time.time()
        plan = vp._evaluate_option(model, vh, oid, cfg)
        t_plan = time.time() - t2
        if not vp._plan_metrics_finite(plan, cfg["plan_episodes"]):
            raise RuntimeError(
                f"invalid planning output arm={arm} option={oid}: {plan!r}")
        d_h = diag_by_h[h]
        v_real = float(d_h[METRIC_VALUE_REAL])
        v_imag = float(d_h[METRIC_VALUE_IMAG])
        vh_param_digest = value_heads[str(h)][
            "param_digest_before_planning"]
        vh_train_seconds = float(value_heads[str(h)]["train_seconds"])
        diagnostics = {
            METRIC_VALUE_REAL: v_real,
            METRIC_VALUE_IMAG: v_imag,
            METRIC_REWARD_CORR: float(reward_pc["corr"]),
            METRIC_REWARD_AUC: float(reward_pc["auc"]),
            METRIC_REWARD_R2: float(reward_pc["r2"]),
            METRIC_REWARD_MSE: float(reward_pc["mse"]),
            METRIC_PRED: pred_norm,
            METRIC_PRED_RAW: pred_mse,
            METRIC_COPY_RAW: copy_mse,
            METRIC_ACTION_EXPLAINED: world_model_diag[
                METRIC_ACTION_EXPLAINED],
            METRIC_ACTION_TO_STATE: world_model_diag[
                METRIC_ACTION_TO_STATE],
            METRIC_SWAP_GAP: swap_diag[METRIC_SWAP_GAP],
            METRIC_SWAP_GAP_NORM: swap_diag[METRIC_SWAP_GAP_NORM],
            METRIC_SWAP_TRUE_MSE: swap_diag[METRIC_SWAP_TRUE_MSE],
            METRIC_SWAP_OTHER_MSE: swap_diag[METRIC_SWAP_OTHER_MSE],
        }
        for key in REP_RANK_KEYS:
            diagnostics[key] = float(rep[key])
        run = {
            "cell_id": _cell_id(arm, oid),
            "arm": arm,
            "option_id": oid,
            "option_order_index": int(spec["option_order_index"]),
            "scorer": spec["scorer"],
            "value_head_hidden": h,
            "value_head_param_count": int(spec["value_head_param_count"]),
            "use_value_head": bool(spec["use_value_head"]),
            "use_reward_head": bool(spec["use_reward_head"]),
            "reward_value_weight": spec["reward_value_weight"],
            "strict_view_allow_reward": bool(spec["allow_reward"]),
            "seed": int(seed),
            "status": "completed",
            "diagnostic_only": False,
            "deployable": True,
            "uses_simulator_true_dynamics": False,
            "world_model": _arm_wm_dict(arm),
            "world_model_param_digest": model_digest_before,
            "value_head_reused_from": f"value_heads.{h}",
            "value_head_train_count": 1,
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

    model_digest_after = vp._model_param_digest(model)
    if model_digest_after != model_digest_before:
        raise RuntimeError("world model parameters changed during planning")
    all_vh_unchanged = True
    for h in cfg["value_hiddens"]:
        digest_after = vp._param_digest([heads[int(h)].net])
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
        str(h): [oid for oid in SCORER_ORDER
                 if OPTION_SPECS[oid]["value_head_hidden"] == int(h)]
        for h in cfg["value_hiddens"]
    }
    swap_train_hist = {
        "enabled": bool(spec_arm["pred_action_swap"]),
        "weight": float(spec_arm["action_swap_weight"]),
        "tau": float(spec_arm["action_swap_tau"]),
        "loss": hist_summary.get("action_swap"),
        "accuracy": hist_summary.get("action_swap_acc"),
    }
    model_record = {
        "seed": int(seed),
        "arm": arm,
        "arm_order_index": int(spec_arm["arm_order_index"]),
        "status": "completed",
        "steps": int(cfg["steps"]),
        "world_model": _arm_wm_dict(arm),
        "train_episodes": 64,
        "train_transitions": 2048,
        "param_count": int(params),
        "reward_head_param_count": int(reward_params),
        "train_seconds": float(t_train),
        "train_history_summary": hist_summary,
        "action_swap_train_stats": swap_train_hist,
        "world_model_diagnostics": world_model_diag,
        "action_swap_diagnostics": swap_diag,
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
# Alignment, analysis and decision
# ---------------------------------------------------------------------------

def _model_for(result, arm, seed):
    for m in result.get("models") or []:
        if m.get("arm") == arm and int(m.get("seed", -1)) == int(seed):
            return m
    return None


def _runs_for_cell(result, cell_id):
    cell = (result.get("cell_results") or {}).get(cell_id) or {}
    return list(cell.get("runs") or [])


def _models_aligned(result, mode=None):
    mode = result.get("mode", "formal") if mode is None else mode
    expected_seeds = [HEALTHCHECK_SEED] if mode == "healthcheck" \
        else list(SEEDS)
    models = result.get("models")
    if not isinstance(models, list):
        return False
    expected_keys = [(arm, s) for s in expected_seeds for arm in ARM_ORDER]
    seen = []
    for m in models:
        if not isinstance(m, dict):
            return False
        seen.append((m.get("arm"), int(m.get("seed", -1))))
    if sorted(seen, key=str) != sorted(expected_keys, key=str):
        return False
    for arm, seed in expected_keys:
        m = _model_for(result, arm, seed)
        if m is None or m.get("status") != "completed":
            return False
        if m.get("model_params_unchanged_after_planning") is not True:
            return False
        if not m.get("reuse_audit", {}).get(
                "all_value_head_params_unchanged_after_planning"):
            return False
        if not m.get("strict_view_permission_check", {}).get("passed"):
            return False
    return True


def _cell_aligned(result, cell_id, mode=None):
    mode = result.get("mode", "formal") if mode is None else mode
    expected_seeds = [HEALTHCHECK_SEED] if mode == "healthcheck" \
        else list(SEEDS)
    arm, oid = _parse_cell_id(cell_id)
    spec = OPTION_SPECS[oid]
    h = int(spec["value_head_hidden"])
    cell = (result.get("cell_results") or {}).get(cell_id)
    if not isinstance(cell, dict):
        return False
    runs = cell.get("runs") or []
    if [int(r.get("seed", -1)) for r in runs] != expected_seeds:
        return False
    for r in runs:
        seed = int(r["seed"])
        m = _model_for(result, arm, seed)
        if m is None:
            return False
        if r.get("status") != "completed":
            return False
        if r.get("arm") != arm or r.get("option_id") != oid:
            return False
        if r.get("world_model_param_digest") != m.get(
                "model_param_digest_before_planning"):
            return False
        vh = m["value_heads"][str(h)]
        if r.get("value_head_param_digest") != vh.get(
                "param_digest_before_planning"):
            return False
        if m["model_param_digest_after_planning"] != m[
                "model_param_digest_before_planning"]:
            return False
        if not vh.get("params_unchanged_after_planning"):
            return False
        model_metrics = _model_world_metrics(m)
        if model_metrics[METRIC_PRED] != r["diagnostics"][METRIC_PRED]:
            return False
        if model_metrics[METRIC_SWAP_GAP] != r["diagnostics"][
                METRIC_SWAP_GAP]:
            return False
        vh_diag = vh.get("diagnostics") or {}
        if vh_diag.get(METRIC_VALUE_REAL) != r["diagnostics"][
                METRIC_VALUE_REAL]:
            return False
        if vh_diag.get(METRIC_VALUE_IMAG) != r["diagnostics"][
                METRIC_VALUE_IMAG]:
            return False
        if r.get("value_head_param_count") != int(vh["param_count"]):
            return False
        if r.get("value_head_train_count") != 1:
            return False
        if r.get("value_head_reused_from") != f"value_heads.{h}":
            return False
    return True


def _arm_runs(result, arm, oid):
    runs = _runs_for_cell(result, _cell_id(arm, oid))
    return sorted(runs, key=lambda r: int(r["seed"]))


def compute_analysis(result):
    """Recompute all summaries/contrasts from raw model + run records."""
    mode = result.get("mode", "formal")
    seeds = [HEALTHCHECK_SEED] if mode == "healthcheck" else list(SEEDS)
    aligned = bool(
        _models_aligned(result, mode)
        and all(_cell_aligned(result, c, mode) for c in CELL_ORDER))
    by_scorer = {}
    mean_pellets_by_cell = {}
    for oid in SCORER_ORDER:
        spec = OPTION_SPECS[oid]
        arms_out = {}
        arm_runs_by_seed = {}
        for arm in ARM_ORDER:
            runs = _arm_runs(result, arm, oid)
            arm_runs_by_seed[arm] = {int(r["seed"]): r for r in runs}
            arms_out[arm] = {
                "n": len(runs),
                "seeds": [int(r["seed"]) for r in runs],
                "pellets_per_episode": _stats(
                    [r["metrics"][METRIC_PLAN] for r in runs]),
                "mean_distance_px": _stats(
                    [r["metrics"][METRIC_DIST] for r in runs]),
                "plan_seconds": _stats(
                    [r["plan_seconds"] for r in runs]),
                "metrics_by_seed": {
                    str(int(r["seed"])): {
                        METRIC_PLAN: float(r["metrics"][METRIC_PLAN]),
                        METRIC_DIST: float(r["metrics"][METRIC_DIST]),
                    } for r in runs},
            }
            mean_pellets_by_cell[_cell_id(arm, oid)] = (
                arms_out[arm]["pellets_per_episode"]["mean"]
                if arms_out[arm]["pellets_per_episode"] is not None
                else None)
        base_runs = arm_runs_by_seed[BASELINE_ARM]
        diffs = {}
        for arm in ARM_ORDER:
            runs_map = arm_runs_by_seed[arm]
            per_seed_diff = {}
            per_seed_dist_diff = {}
            for s in seeds:
                if s in base_runs and s in runs_map:
                    per_seed_diff[str(s)] = float(
                        runs_map[s]["metrics"][METRIC_PLAN]
                        - base_runs[s]["metrics"][METRIC_PLAN])
                    per_seed_dist_diff[str(s)] = float(
                        runs_map[s]["metrics"][METRIC_DIST]
                        - base_runs[s]["metrics"][METRIC_DIST])
                else:
                    per_seed_diff[str(s)] = None
                    per_seed_dist_diff[str(s)] = None
            pa = arms_out[arm]["pellets_per_episode"]
            pb = arms_out[BASELINE_ARM]["pellets_per_episode"]
            da = arms_out[arm]["mean_distance_px"]
            db = arms_out[BASELINE_ARM]["mean_distance_px"]
            diff_mean = (
                float(pa["mean"] - pb["mean"]) if pa and pb else None)
            diff_vals = [v for v in per_seed_diff.values()
                         if v is not None]
            diff_spread = _stats(diff_vals) if diff_vals else None
            dist_diff = (
                float(da["mean"] - db["mean"]) if da and db else None)
            diffs[arm] = {
                "pellets_per_episode_difference": diff_mean,
                "pellets_per_episode_difference_by_seed": per_seed_diff,
                "pellets_per_episode_difference_by_seed_stats": diff_spread,
                "mean_distance_px_difference": dist_diff,
                "mean_distance_px_difference_by_seed": per_seed_dist_diff,
            }
        diagnostics = {}
        for key in DIAGNOSTIC_KEYS:
            per_arm = {}
            for arm in ARM_ORDER:
                vals = []
                ok = True
                for r in _arm_runs(result, arm, oid):
                    v = r.get("diagnostics", {}).get(key)
                    if not _is_finite_num(v):
                        ok = False
                        break
                    vals.append(float(v))
                if not ok or len(vals) != len(seeds):
                    per_arm[arm] = None
                else:
                    per_arm[arm] = _stats(vals)
            diagnostics[key] = per_arm
        by_scorer[oid] = {
            "option_id": oid,
            "scorer": spec["scorer"],
            "value_head_hidden": int(spec["value_head_hidden"]),
            "primary": bool(oid == PRIMARY_OPTION),
            "readout_role": "primary" if oid == PRIMARY_OPTION
            else "secondary",
            "baseline_arm": BASELINE_ARM,
            "arm_order": list(ARM_ORDER),
            "arms": arms_out,
            "difference_vs_baseline": diffs,
            "diagnostics": diagnostics,
        }

    model_by_arm = {}
    for arm in ARM_ORDER:
        ms = [m for m in (result.get("models") or [])
              if isinstance(m, dict) and m.get("arm") == arm
              and m.get("status") == "completed"]
        ms = sorted(ms, key=lambda m: int(m["seed"]))
        keys = {}
        for key in (METRIC_PRED, METRIC_PRED_RAW, METRIC_COPY_RAW,
                    METRIC_ACTION_EXPLAINED, METRIC_ACTION_TO_STATE,
                    METRIC_SWAP_GAP, METRIC_SWAP_GAP_NORM,
                    METRIC_SWAP_TRUE_MSE, METRIC_SWAP_OTHER_MSE,
                    METRIC_REWARD_CORR, METRIC_REWARD_AUC,
                    METRIC_REWARD_R2, METRIC_REWARD_MSE) + REP_RANK_KEYS:
            vals = []
            for m in ms:
                vals.append(float(_model_world_metrics(m)[key]))
            keys[key] = _stats(vals)
        train_swap = []
        train_swap_acc = []
        for m in ms:
            st = m.get("action_swap_train_stats") or {}
            if st.get("enabled"):
                if st.get("loss") is not None:
                    train_swap.append(float(st["loss"]["last"]))
                if st.get("accuracy") is not None:
                    train_swap_acc.append(float(st["accuracy"]["last"]))
        model_by_arm[arm] = {
            "n": len(ms),
            "seeds": [int(m["seed"]) for m in ms],
            "action_swap_weight": float(
                ARM_SPECS[arm]["action_swap_weight"]),
            "diagnostics": keys,
            "action_swap_train_last": (
                _stats(train_swap) if train_swap else None),
            "action_swap_acc_last": (
                _stats(train_swap_acc) if train_swap_acc else None),
            "train_seconds": _stats([m["train_seconds"] for m in ms]),
        }
    return {
        "mode": mode,
        "seeds": seeds,
        "all_cells_aligned": aligned,
        "primary_option_id": PRIMARY_OPTION,
        "secondary_option_id": SECONDARY_OPTION,
        "primary_criterion": PRIMARY_CRITERION,
        "baseline_arm": BASELINE_ARM,
        "arm_order": list(ARM_ORDER),
        "weights_evaluated": [
            float(ARM_SPECS[arm]["action_swap_weight"]) for arm in ARM_ORDER],
        "mean_pellets_by_cell": mean_pellets_by_cell,
        "by_scorer": by_scorer,
        "model_level_by_arm": model_by_arm,
    }


def _arm_means_for_scorer(by, oid):
    return {
        arm: by[oid]["arms"][arm]["pellets_per_episode"]["mean"]
        for arm in ARM_ORDER
    }


def _select_highest_mean_arm(means):
    """Return arm with highest finite mean; ties -> smallest weight."""
    best_arm = None
    best_mean = None
    for arm in ARM_ORDER:
        v = means.get(arm)
        if v is None:
            return None, None
        if best_mean is None or float(v) > float(best_mean) + TIE_TOL:
            best_arm, best_mean = arm, float(v)
    return best_arm, best_mean


def decide(result, analysis=None):
    """Apply the pre-registered simplified weight-mean criterion verbatim."""
    mode = result.get("mode", "formal")
    if analysis is None:
        analysis = result.get("analysis")
    if not isinstance(analysis, dict):
        return {
            "verdict": VERDICT_INCOMPLETE,
            "complete": False,
            "rule": PRIMARY_CRITERION,
            "reason": "missing analysis",
        }
    status = result.get("run_status") or {}
    complete = bool(status.get("complete"))
    if mode != "formal":
        return {
            "verdict": VERDICT_INCOMPLETE,
            "complete": False,
            "rule": PRIMARY_CRITERION,
            "reason": f"mode={mode!r} is healthcheck-only; no decision",
        }
    if (not complete
            or bool(status.get("exceeded"))
            or int(status.get("completed_runs", 0))
            != int(status.get("planned_runs", -1))
            or not analysis.get("all_cells_aligned")):
        return {
            "verdict": VERDICT_INCOMPLETE,
            "complete": False,
            "rule": PRIMARY_CRITERION,
            "reason": "incomplete runs / alignment / wall cap exceeded",
        }
    by = analysis.get("by_scorer") or {}
    if not all(oid in by for oid in SCORER_ORDER):
        return {
            "verdict": VERDICT_INCOMPLETE,
            "complete": False,
            "rule": PRIMARY_CRITERION,
            "reason": "missing primary or secondary scorer analysis",
        }
    p = by[PRIMARY_OPTION]
    s = by[SECONDARY_OPTION]
    p_means = _arm_means_for_scorer(by, PRIMARY_OPTION)
    s_means = _arm_means_for_scorer(by, SECONDARY_OPTION)
    if not all(_is_finite_num(v) for v in p_means.values()) or not all(
            _is_finite_num(v) for v in s_means.values()):
        return {
            "verdict": VERDICT_INCOMPLETE,
            "complete": False,
            "rule": PRIMARY_CRITERION,
            "reason": "missing/non-finite arm mean pellets_per_episode",
        }
    p_diffs = {
        arm: float(p_means[arm] - p_means[BASELINE_ARM])
        for arm in ARM_ORDER}
    p_diffs_by_seed = {}
    s_diffs_by_seed = {}
    for arm in ARM_ORDER:
        pd = (p.get("difference_vs_baseline") or {}).get(arm) or {}
        sd = (s.get("difference_vs_baseline") or {}).get(arm) or {}
        p_diffs_by_seed[arm] = pd.get(
            "pellets_per_episode_difference_by_seed")
        s_diffs_by_seed[arm] = sd.get(
            "pellets_per_episode_difference_by_seed")
    nonzero = [arm for arm in ARM_ORDER
               if float(ARM_SPECS[arm]["action_swap_weight"]) > 0.0]
    beating = [
        arm for arm in nonzero if p_diffs[arm] > TIE_TOL]
    max_nonzero_mean = max(float(p_means[arm]) for arm in nonzero)
    if beating:
        tied = [
            arm for arm in nonzero
            if abs(float(p_means[arm]) - max_nonzero_mean) <= TIE_TOL]
        best_arm = min(
            tied, key=lambda a: float(ARM_SPECS[a]["action_swap_weight"]))
        verdict = VERDICT_BEST
        any_beats = True
    else:
        best_arm = BASELINE_ARM
        verdict = VERDICT_NO_WEIGHT
        any_beats = False
    best_weight = float(ARM_SPECS[best_arm]["action_swap_weight"])
    base_mean = float(p_means[BASELINE_ARM])
    best_mean = float(p_means[best_arm])
    s_diffs = {
        arm: float(s_means[arm] - s_means[BASELINE_ARM])
        for arm in ARM_ORDER}
    s_best_arm, s_best_mean = _select_highest_mean_arm(s_means)
    secondary_by_scorer = {
        oid: {
            "baseline_mean_pellets_per_episode": float(
                _arm_means_for_scorer(by, oid)[BASELINE_ARM]),
            "arm_means_pellets_per_episode": {
                arm: float(_arm_means_for_scorer(by, oid)[arm])
                for arm in ARM_ORDER},
            "arm_minus_baseline_pellets_per_episode": {
                arm: float(_arm_means_for_scorer(by, oid)[arm]
                           - _arm_means_for_scorer(by, oid)[BASELINE_ARM])
                for arm in ARM_ORDER},
            "best_weight_by_mean_descriptive": float(
                ARM_SPECS[_select_highest_mean_arm(
                    _arm_means_for_scorer(by, oid))[0]][
                    "action_swap_weight"]),
            "role": ("primary" if oid == PRIMARY_OPTION
                     else "secondary_descriptive"),
        } for oid in SCORER_ORDER
    }
    return {
        "verdict": verdict,
        "complete": True,
        "primary_option_id": PRIMARY_OPTION,
        "primary_scorer": OPTION_SPECS[PRIMARY_OPTION]["scorer"],
        "primary_value_head_hidden": int(
            OPTION_SPECS[PRIMARY_OPTION]["value_head_hidden"]),
        "primary_metric": METRIC_PLAN,
        "rule": PRIMARY_CRITERION,
        "tie_tolerance": TIE_TOL,
        "complete_rule_used": False,
        "p_value_used": False,
        "per_seed_gate_used": False,
        "baseline_arm": BASELINE_ARM,
        "baseline_weight": 0.0,
        "weights_evaluated": [
            float(ARM_SPECS[arm]["action_swap_weight"]) for arm in ARM_ORDER],
        "best_weight": float(best_weight),
        "best_arm": best_arm,
        "best_mean_pellets_per_episode": float(best_mean),
        "baseline_mean_pellets_per_episode": float(base_mean),
        "best_minus_baseline_mean": float(best_mean - base_mean),
        "any_weight_beats_baseline": bool(any_beats),
        "beating_weights": [
            float(ARM_SPECS[arm]["action_swap_weight"]) for arm in beating],
        "max_nonzero_weight_mean_pellets_per_episode": float(
            max_nonzero_mean),
        "max_nonzero_minus_baseline_mean": float(
            max_nonzero_mean - base_mean),
        "primary_arm_means_pellets_per_episode": {
            arm: float(p_means[arm]) for arm in ARM_ORDER},
        "primary_arm_minus_baseline": {
            arm: float(p_diffs[arm]) for arm in ARM_ORDER},
        "primary_arm_minus_baseline_by_seed": p_diffs_by_seed,
        "positive": bool(any_beats),
        "secondary_option_id": SECONDARY_OPTION,
        "secondary_scorer": OPTION_SPECS[SECONDARY_OPTION]["scorer"],
        "secondary_value_head_hidden": int(
            OPTION_SPECS[SECONDARY_OPTION]["value_head_hidden"]),
        "secondary_baseline_mean_pellets_per_episode": float(
            s_means[BASELINE_ARM]),
        "secondary_arm_means_pellets_per_episode": {
            arm: float(s_means[arm]) for arm in ARM_ORDER},
        "secondary_arm_minus_baseline": {
            arm: float(s_diffs[arm]) for arm in ARM_ORDER},
        "secondary_arm_minus_baseline_by_seed": s_diffs_by_seed,
        "secondary_best_weight_descriptive": float(
            ARM_SPECS[s_best_arm]["action_swap_weight"]),
        "secondary_best_mean_descriptive": float(s_best_mean),
        "secondary_descriptive_note": (
            "secondary readout reported descriptively; never gates verdict"),
        "by_scorer": secondary_by_scorer,
        "all_arms_learned_and_deployable": True,
        "oracle_dynamics_used": False,
        "diagnostics_not_gating": [
            METRIC_PRED, METRIC_SWAP_GAP, METRIC_ACTION_EXPLAINED,
            METRIC_ACTION_TO_STATE, METRIC_VALUE_IMAG, METRIC_REWARD_CORR,
            METRIC_REWARD_R2, METRIC_REWARD_MSE, METRIC_DIST],
    }


# ---------------------------------------------------------------------------
# Record validation
# ---------------------------------------------------------------------------

def _train_kwargs_match_arm(kwargs, arm):
    return isinstance(kwargs, dict) and kwargs == ARM_SPECS[arm]["train_kwargs"]


def _model_record_ok(record, cfg, seed):
    if not isinstance(record, dict):
        return False
    arm = record.get("arm")
    if arm not in ARM_SPECS:
        return False
    spec = ARM_SPECS[arm]
    if int(record.get("seed", -1)) != int(seed):
        return False
    if record.get("status") != "completed":
        return False
    if int(record.get("steps", -1)) != int(cfg["steps"]):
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
    wm = record.get("world_model") or {}
    if wm.get("arm") != arm or wm.get("capacity") != "default":
        return False
    if wm.get("selected_config_id") != "original":
        return False
    if bool(wm.get("action_swap_enabled")) != bool(
            spec["pred_action_swap"]):
        return False
    if float(wm.get("action_swap_weight", -1.0)) != float(
            spec["action_swap_weight"]):
        return False
    if float(wm.get("action_swap_tau", -1.0)) != float(
            spec["action_swap_tau"]):
        return False
    if not _train_kwargs_match_arm(wm.get("train_kwargs"), arm):
        return False
    if not _is_finite_num(record.get("train_seconds")):
        return False
    hs = record.get("train_history_summary")
    if not isinstance(hs, dict) or not hs:
        return False
    for key, stat in hs.items():
        if not isinstance(stat, dict) or not all(
                _is_finite_num(stat.get(k))
                for k in ("mean", "std", "first", "last")):
            return False
    if spec["pred_action_swap"]:
        if "action_swap" not in hs or "action_swap_acc" not in hs:
            return False
        st = record.get("action_swap_train_stats") or {}
        if st.get("enabled") is not True:
            return False
        if st.get("loss") != hs.get("action_swap"):
            return False
        if st.get("accuracy") != hs.get("action_swap_acc"):
            return False
    else:
        if "action_swap" in hs or "action_swap_acc" in hs:
            return False
        st = record.get("action_swap_train_stats") or {}
        if st.get("enabled") is not False:
            return False
        if st.get("loss") is not None or st.get("accuracy") is not None:
            return False
    if float(st.get("weight", -1.0)) != float(
            spec["action_swap_weight"]):
        return False
    if float(st.get("tau", -1.0)) != float(spec["action_swap_tau"]):
        return False
    wd = record.get("world_model_diagnostics") or {}
    for key in WORLD_DIAG_KEYS:
        if not _is_finite_num(wd.get(key)):
            return False
    sw = record.get("action_swap_diagnostics") or {}
    for key in SWAP_DIAG_KEYS:
        if not _is_finite_num(sw.get(key)):
            return False
    if int(sw.get("pred_samples", -1)) != int(cfg["pred_samples"]):
        return False
    if int(sw.get("pred_seed", -1)) != int(cfg["pred_seed"]):
        return False
    rep = record.get("representation_diagnostics") or {}
    for key in REP_RANK_KEYS:
        if not _is_finite_num(rep.get(key)):
            return False
    pc = record.get("reward_head_precheck") or {}
    if pc.get("finite") is not True:
        return False
    for key in ("corr", "auc", "r2", "mse"):
        if not _is_finite_num(pc.get(key)):
            return False
    perm = record.get("strict_view_permission_check") or {}
    if perm.get("passed") is not True or not perm.get("checks"):
        return False
    vhs = record.get("value_heads")
    if not isinstance(vhs, dict) or set(vhs.keys()) != {
            str(h) for h in cfg["value_hiddens"]}:
        return False
    for h in cfg["value_hiddens"]:
        vh = vhs.get(str(h)) or {}
        if vh.get("hidden") != int(h) or vh.get("train_count") != 1:
            return False
        if int(vh.get("param_count", -1)) != \
                int(EXPECTED_VALUE_HEAD_PARAMS[int(h)]):
            return False
        if not _is_finite_num(vh.get("train_seconds")):
            return False
        ti = vh.get("train_info") or {}
        for key in ("initial_mse", "final_mse"):
            if not _is_finite_num(ti.get(key)):
                return False
        if int(ti.get("steps", -1)) != int(cfg["value_steps"]):
            return False
        dg = vh.get("diagnostics") or {}
        for key in VALUE_DIAG_KEYS:
            if not _is_finite_num(dg.get(key)):
                return False
        if not vh.get("param_digest_before_planning"):
            return False
        if vh.get("param_digest_after_planning") != vh.get(
                "param_digest_before_planning"):
            return False
        if vh.get("params_unchanged_after_planning") is not True:
            return False
    before = record.get("model_param_digest_before_planning")
    after = record.get("model_param_digest_after_planning")
    if not before or after != before:
        return False
    if record.get("model_params_unchanged_after_planning") is not True:
        return False
    ra = record.get("reuse_audit") or {}
    if ra.get("world_models_trained") != 1:
        return False
    if ra.get("value_heads_trained") != len(cfg["value_hiddens"]):
        return False
    if ra.get("planning_runs") != len(SCORER_ORDER):
        return False
    if ra.get("world_model_params_unchanged_after_planning") is not True:
        return False
    if ra.get("all_value_head_params_unchanged_after_planning") is not True:
        return False
    if ra.get("planning_options_evaluated") != list(SCORER_ORDER):
        return False
    if ra.get("value_heads_trained_by_hidden") != {
            str(h): 1 for h in cfg["value_hiddens"]}:
        return False
    if ra.get("value_only_and_reward_plus_value_share_head") != {
            str(h): True for h in cfg["value_hiddens"]}:
        return False
    for h in cfg["value_hiddens"]:
        if ra.get("shared_head_options_by_hidden", {}).get(str(h)) != [
                oid for oid in SCORER_ORDER
                if OPTION_SPECS[oid]["value_head_hidden"] == int(h)]:
            return False
    if not _is_finite_num(record.get("total_seed_seconds")):
        return False
    return True


def _run_record_ok(run, cell_id, cfg, seed):
    if not isinstance(run, dict):
        return False
    arm, oid = _parse_cell_id(cell_id)
    spec = OPTION_SPECS[oid]
    if arm not in ARM_SPECS:
        return False
    if run.get("cell_id") != cell_id:
        return False
    if run.get("arm") != arm or run.get("option_id") != oid:
        return False
    if int(run.get("seed", -1)) != int(seed):
        return False
    if run.get("status") != "completed":
        return False
    if run.get("diagnostic_only") is not False:
        return False
    if run.get("deployable") is not True:
        return False
    if run.get("uses_simulator_true_dynamics") is not False:
        return False
    if run.get("scorer") != spec["scorer"]:
        return False
    if int(run.get("value_head_hidden", -1)) != int(
            spec["value_head_hidden"]):
        return False
    if int(run.get("value_head_param_count", -1)) != int(
            spec["value_head_param_count"]):
        return False
    if bool(run.get("strict_view_allow_reward")) != bool(
            spec["allow_reward"]):
        return False
    if run.get("reward_value_weight") != spec["reward_value_weight"]:
        return False
    wm = run.get("world_model") or {}
    if wm.get("arm") != arm:
        return False
    if float(wm.get("action_swap_weight", -1.0)) != float(
            ARM_SPECS[arm]["action_swap_weight"]):
        return False
    if float(wm.get("action_swap_tau", -1.0)) != float(
            ARM_SPECS[arm]["action_swap_tau"]):
        return False
    if not _train_kwargs_match_arm(wm.get("train_kwargs"), arm):
        return False
    if not run.get("world_model_param_digest"):
        return False
    h = int(spec["value_head_hidden"])
    if run.get("value_head_reused_from") != f"value_heads.{h}":
        return False
    if run.get("value_head_train_count") != 1:
        return False
    if not run.get("value_head_param_digest"):
        return False
    if not _is_finite_num(run.get("value_head_train_seconds")):
        return False
    m = run.get("metrics") or {}
    for key in (METRIC_PLAN, METRIC_DIST):
        if not _is_finite_num(m.get(key)):
            return False
    pellets = run.get("per_episode_pellets")
    dists = run.get("mean_distance_per_episode")
    hist = run.get("action_histogram")
    if not isinstance(pellets, list) or len(pellets) != int(
            cfg["plan_episodes"]):
        return False
    if not all(isinstance(v, int) and not isinstance(v, bool)
               and 0 <= v <= 64 for v in pellets):
        return False
    if not isinstance(dists, list) or len(dists) != int(
            cfg["plan_episodes"]):
        return False
    if not all(_is_finite_num(v) for v in dists):
        return False
    if not isinstance(hist, list) or len(hist) != 5:
        return False
    if not all(_is_finite_num(v) and float(v) >= 0.0 for v in hist):
        return False
    if abs(float(np.mean(pellets)) - float(m[METRIC_PLAN])) > 1e-9:
        return False
    if abs(float(np.mean(dists)) - float(m[METRIC_DIST])) > 1e-9:
        return False
    diag = run.get("diagnostics") or {}
    for key in DIAGNOSTIC_KEYS:
        if not _is_finite_num(diag.get(key)):
            return False
    if not _is_finite_num(run.get("plan_seconds")):
        return False
    return True


def _result_complete(result, cfg):
    mode = result.get("mode")
    if mode not in ("healthcheck", "formal"):
        return False
    expected_seeds = [HEALTHCHECK_SEED] if mode == "healthcheck" \
        else list(SEEDS)
    expected_runs = len(ARM_ORDER) * len(SCORER_ORDER) * len(expected_seeds)
    status = result.get("run_status") or {}
    if int(status.get("completed_runs", -1)) != expected_runs:
        return False
    if int(status.get("planned_runs", -1)) != expected_runs:
        return False
    if bool(status.get("exceeded")) or status.get("aborted_reason"):
        return False
    if status.get("complete") is not True:
        return False
    if not _is_finite_num(status.get("wall_seconds")):
        return False
    if float(status["wall_seconds"]) > float(cfg["max_seconds"]):
        return False
    if not _models_aligned(result, mode):
        return False
    models = result.get("models") or []
    if len(models) != len(ARM_ORDER) * len(expected_seeds):
        return False
    for arm in ARM_ORDER:
        for seed in expected_seeds:
            m = _model_for(result, arm, seed)
            if m is None or not _model_record_ok(m, cfg, seed):
                return False
    if list((result.get("cell_results") or {}).keys()) != list(CELL_ORDER):
        return False
    for cell_id in CELL_ORDER:
        if not _cell_aligned(result, cell_id, mode):
            return False
        cell = result["cell_results"][cell_id]
        arm, oid = _parse_cell_id(cell_id)
        runs = cell.get("runs") or []
        if len(runs) != len(expected_seeds):
            return False
        for r in runs:
            if not _run_record_ok(r, cell_id, cfg, int(r["seed"])):
                return False
        desc = _cell_descriptor(arm, oid)
        for key in ("cell_id", "arm", "option_id", "scorer",
                    "value_head_hidden", "value_head_param_count",
                    "use_value_head", "use_reward_head", "reward_value_weight"):
            if cell.get(key) != desc[key]:
                return False
        # cell summaries must equal recomputed stats
        ps = _stats([r["metrics"][METRIC_PLAN] for r in runs])
        ds = _stats([r["metrics"][METRIC_DIST] for r in runs])
        if cell.get("summary", {}).get(METRIC_PLAN) != ps:
            return False
        if cell.get("summary", {}).get(METRIC_DIST) != ds:
            return False
    return True


def _analysis_matches(result, cfg):
    """Recompute analysis and require exact field parity (excluding None)."""
    expected = compute_analysis(result)
    actual = result.get("analysis")
    if not isinstance(actual, dict):
        return False, {"error": "missing analysis"}
    cmp_info = s3._compare_exact(expected, actual, prefix="analysis")
    return bool(cmp_info["all_exact"] and cmp_info["max_abs_diff"] == 0.0), \
        cmp_info


def validate_healthcheck(result, cfg=None):
    """Run the deterministic healthcheck self-validation."""
    cfg = FIXED_CONFIG if cfg is None else cfg
    checks = {}
    errors = []

    def put(name, value):
        checks[name] = bool(value)
        if not value:
            errors.append(name)

    try:
        put("mode_is_healthcheck", result.get("mode") == "healthcheck")
        put("seeds_only_healthcheck_seed",
            result.get("seeds") == [HEALTHCHECK_SEED])
        put("healthcheck_seed_is_150", HEALTHCHECK_SEED == 150)
        put("arm_order_is_four_weights",
            result.get("arm_order") == ARM_ORDER)
        put("scorer_order_is_two_scorers",
            result.get("scorer_order") == SCORER_ORDER)
        put("cell_order_is_eight_cells",
            result.get("cell_order") == CELL_ORDER)
        put("fixed_config_matches", result.get("fixed_config") == cfg)
        put("frozen_count_is_129",
            int(result.get("integrity_before", {}).get(
                "frozen_key_files_count", -1)) == EXPECTED_FROZEN_COUNT)
        put("integrity_before_ok", _integrity_ok(
            result.get("integrity_before")))
        put("integrity_after_ok", _integrity_ok(
            result.get("integrity_after")))
        put("result_complete", _result_complete(result, cfg))
        status = result.get("run_status") or {}
        put("planned_runs_8", int(status.get("planned_runs", -1)) == 8)
        put("completed_runs_8",
            int(status.get("completed_runs", -1)) == 8)
        put("not_exceeded", status.get("exceeded") is False)
        put("wall_within_cap",
            _is_finite_num(status.get("wall_seconds"))
            and float(status["wall_seconds"]) <= float(cfg["max_seconds"]))
        put("models_aligned", _models_aligned(result, "healthcheck"))
        put("model_count_4",
            len(result.get("models") or []) == 4)
        put("cell_count_8",
            len(result.get("cell_results") or {}) == 8)
        run_ok = True
        for c in CELL_ORDER:
            for r in _runs_for_cell(result, c):
                if not _run_record_ok(r, c, cfg, int(r["seed"])):
                    run_ok = False
        put("all_run_records_valid", run_ok)
        aligned = result.get("analysis", {}).get("all_cells_aligned") is True
        put("analysis_all_cells_aligned", aligned)
        put("analysis_matches_recomputation", _analysis_matches(
            result, cfg)[0])
        put("decision_is_none_for_healthcheck",
            result.get("decision") is None)
        proto_p = os.path.join(ROOT, PROTOCOL_REL)
        script_p = os.path.join(ROOT, SCRIPT_REL)
        put("protocol_sha_matches_file",
            os.path.exists(proto_p)
            and result.get("protocol_sha256") == _sha(proto_p))
        put("script_sha_matches_file",
            os.path.exists(script_p)
            and result.get("script_sha256") == _sha(script_p))
        arms_ok = all(
            _arm_payload()[arm] == result.get("arm_specs", {}).get(arm)
            for arm in ARM_ORDER)
        put("arm_specs_exact", arms_ok)
        put("primary_is_reward_plus_value_h64",
            result.get("primary_option_id") == PRIMARY_OPTION)
        put("secondary_is_value_only_h256",
            result.get("secondary_option_id") == SECONDARY_OPTION)
        put("healthcheck_expected_seeds_frozen",
            result.get("seeds_for_formal") == list(SEEDS))
        base_ok = all(
            result.get("world_model_base", {}).get(k) == v
            for k, v in WORLD_MODEL_BASE.items())
        put("world_model_base_exact", base_ok)
        action_ok = True
        for arm in ARM_ORDER:
            ms = [m for m in result.get("models") or []
                  if m.get("arm") == arm]
            if len(ms) != 1:
                action_ok = False
                continue
            st = ms[0].get("action_swap_train_stats") or {}
            if st.get("enabled") != bool(
                    ARM_SPECS[arm]["pred_action_swap"]):
                action_ok = False
            if float(st.get("weight", -1.0)) != float(
                    ARM_SPECS[arm]["action_swap_weight"]) or \
                    float(st.get("tau", -1.0)) != float(
                        ARM_SPECS[arm]["action_swap_tau"]):
                action_ok = False
        put("action_swap_arm_flags_exact", action_ok)
        train_ok = all(
            _is_finite_num(m.get("train_seconds"))
            and _is_finite_num(m.get("total_seed_seconds"))
            for m in (result.get("models") or []))
        put("timings_finite_and_nonnegative",
            train_ok and all(
                _is_finite_num(v)
                and float(v) >= 0.0
                for c in (result.get("cell_results") or {}).values()
                for r in c.get("runs", [])
                for v in (r.get("plan_seconds"), r.get("value_head_train_seconds"))))
    except Exception as e:  # noqa: BLE001
        errors.append(repr(e))
        put("validation_completed_without_exception", False)
    passed = bool(checks and all(checks.values()) and not errors)
    return {"passed": passed, "checks": checks, "errors": errors}


# ---------------------------------------------------------------------------
# Result construction and main
# ---------------------------------------------------------------------------

def _environment():
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "experiment": EXPERIMENT,
    }


def _cell_summary(runs):
    return {
        METRIC_PLAN: _stats([r["metrics"][METRIC_PLAN] for r in runs]),
        METRIC_DIST: _stats([r["metrics"][METRIC_DIST] for r in runs]),
        "plan_seconds": _stats([r["plan_seconds"] for r in runs]),
    }


def _new_result(mode, cfg, protocol_sha, script_sha):
    return {
        "experiment": EXPERIMENT,
        "mode": mode,
        "note": (
            "Pre-registered bounded action-swap weight sweep on the fixed "
            "Stage-1 original residual world model: weights 0.0, 0.1, 0.25, "
            "0.5 (tau=1.0 fixed), fresh seeds 150-152; the weight=0.0 "
            "baseline uses pred_action_swap=False (inert weight/tau) because "
            "tiny_jepa.train rejects pred_action_swap=True with weight<=0; "
            "both readouts reuse the same world/reward heads; all models "
            "learned/deployable, no oracle dynamics."),
        "protocol_file": PROTOCOL_REL,
        "protocol_sha256": protocol_sha,
        "script_file": SCRIPT_REL,
        "script_sha256": script_sha,
        "seeds": [HEALTHCHECK_SEED] if mode == "healthcheck" else list(SEEDS),
        "seeds_for_formal": list(SEEDS),
        "healthcheck_seed": HEALTHCHECK_SEED,
        "arm_order": list(ARM_ORDER),
        "arm_specs": _arm_payload(),
        "scorer_order": list(SCORER_ORDER),
        "option_specs": {oid: dict(OPTION_SPECS[oid])
                         for oid in SCORER_ORDER},
        "cell_order": list(CELL_ORDER),
        "cells": {
            c: _cell_descriptor(*_parse_cell_id(c)) for c in CELL_ORDER},
        "primary_option_id": PRIMARY_OPTION,
        "secondary_option_id": SECONDARY_OPTION,
        "primary_criterion": PRIMARY_CRITERION,
        "tie_tolerance": TIE_TOL,
        "intervention": {
            "single_variable": "action_swap_weight",
            "baseline_arm": BASELINE_ARM,
            "baseline_weight": 0.0,
            "weights": list(ARM_WEIGHTS),
            "arms": list(ARM_ORDER),
            "arm_weights": {
                arm: float(ARM_SPECS[arm]["action_swap_weight"])
                for arm in ARM_ORDER},
            "action_swap_tau": ACTION_SWAP_TAU,
            "fixed_train_kwargs_base": dict(BASE_TRAIN_KWARGS),
            "sadl_enabled": False,
            "baseline_pred_action_swap": False,
            "baseline_pred_action_swap_rationale": (
                "tiny_jepa.train requires pred_action_swap=True to have "
                "action_swap_weight > 0; the weight=0.0 baseline therefore "
                "uses pred_action_swap=False with inert "
                "action_swap_weight=0.0 and action_swap_tau=1.0, which is "
                "identical to the Stage 1/4/5 residual baseline"),
            "arm_train_kwargs_differ_only_in": [
                "pred_action_swap", "action_swap_weight"],
            "active_weight_arms_differ_only_in": ["action_swap_weight"],
        },
        "value_hiddens": list(VALUE_HIDDENS),
        "world_model_base": dict(WORLD_MODEL_BASE),
        "fixed_config": dict(cfg),
        "environment": _environment(),
        "integrity_before": None,
        "integrity_after": None,
        "run_status": {
            "max_seconds": float(cfg["max_seconds"]),
            "exceeded": False,
            "planned_runs": len(ARM_ORDER) * len(SCORER_ORDER) * len(
                [HEALTHCHECK_SEED] if mode == "healthcheck" else SEEDS),
            "completed_runs": 0,
            "complete": False,
            "wall_seconds": 0.0,
            "runs_wall_seconds": 0.0,
            "aborted_reason": None,
        },
        "models": [],
        "cell_results": {
            c: {
                **_cell_descriptor(*_parse_cell_id(c)),
                "runs": [],
                "summary": {METRIC_PLAN: None, METRIC_DIST: None,
                            "plan_seconds": None},
            } for c in CELL_ORDER},
        "analysis": None,
        "decision": None,
        "healthcheck": None,
    }


def _write_json(path, doc):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1, allow_nan=False)
        f.write("\n")


def _print_run_line(model, run):
    wd = model["world_model_diagnostics"]
    sw = model["action_swap_diagnostics"]
    print(
        f"[{run['cell_id']} seed={run['seed']}] "
        f"pellets={run['metrics'][METRIC_PLAN]:.4f} "
        f"dist={run['metrics'][METRIC_DIST]:.4f} "
        f"pred_norm={wd[METRIC_PRED]:.5f} "
        f"swap_gap={sw[METRIC_SWAP_GAP]:.6f} "
        f"action_explained={wd[METRIC_ACTION_EXPLAINED]:.5f} "
        f"plan_s={run['plan_seconds']:.3f}",
        flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--healthcheck", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    out_path = os.path.abspath(args.out)
    if os.path.exists(out_path) and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite existing result {out_path}; "
            "pass --overwrite explicitly")
    mode = "healthcheck" if args.healthcheck else "formal"
    cfg = FIXED_CONFIG
    t_wall0 = time.time()
    protocol_p = os.path.join(ROOT, PROTOCOL_REL)
    script_p = os.path.join(ROOT, SCRIPT_REL)
    if not os.path.exists(protocol_p):
        raise SystemExit(f"missing pre-registered protocol {protocol_p}")
    protocol_sha = _sha(protocol_p)
    script_sha = _sha(script_p)

    integrity_before = _integrity_snapshot()
    if not _integrity_ok(integrity_before):
        bad = [r for r, v in integrity_before["frozen_key_files"].items()
               if not v["unchanged"]]
        raise SystemExit(
            f"frozen integrity check failed before run; changed={bad}; "
            f"prior={integrity_before['prior_screening_historical_hashes']}"
            f".get('all_unchanged')")
    result = _new_result(mode, cfg, protocol_sha, script_sha)
    result["integrity_before"] = integrity_before
    print(f"experiment={EXPERIMENT} mode={mode} seeds={result['seeds']} "
          f"protocol_sha={protocol_sha[:16]} script_sha={script_sha[:16]}",
          flush=True)
    print(f"integrity_before_ok=True frozen="
          f"{integrity_before['frozen_key_files_count']} prior="
          f"{integrity_before['prior_screening_historical_hashes']['count']}",
          flush=True)

    seeds = result["seeds"]
    expected_seeds = list(seeds)
    t_data0 = time.time()
    train_data = collect_episodes(
        cfg["train_episodes"], cfg["train_ep_len"], seed=cfg["train_seed"])
    heldout = collect_episodes(
        cfg["eval_episodes"], cfg["eval_ep_len"], seed=cfg["eval_seed"])
    data_seconds = time.time() - t_data0
    print(f"data_ready: train={train_data['frames'].shape} "
          f"heldout={heldout['frames'].shape} data_s={data_seconds:.3f}",
          flush=True)

    aborted_reason = None
    completed_runs = 0
    runs_wall_sum = 0.0
    for seed in expected_seeds:
        if aborted_reason is not None:
            break
        elapsed = time.time() - t_wall0
        if elapsed > float(cfg["max_seconds"]):
            aborted_reason = (
                f"wall_seconds_exceeded_before_seed: seed={seed} "
                f"elapsed={elapsed:.6f} > cap={cfg['max_seconds']}")
            print(f"[ABORT] {aborted_reason}", flush=True)
            break
        for arm in ARM_ORDER:
            if aborted_reason is not None:
                break
            t_m0 = time.time()
            model, runs = _run_seed_arm(
                cfg, train_data, heldout, arm, seed)
            t_m = time.time() - t_m0
            result["models"].append(model)
            runs_wall_sum += t_m
            for run in runs:
                cid = run["cell_id"]
                result["cell_results"][cid]["runs"].append(run)
                completed_runs += 1
                _print_run_line(model, run)
            print(
                f"[model {arm} seed={seed}] params={model['param_count']} "
                f"reward_params={model['reward_head_param_count']} "
                f"train_s={model['train_seconds']:.3f} "
                f"value_h64_s={model['value_heads']['64']['train_seconds']:.3f}"
                f" value_h256_s="
                f"{model['value_heads']['256']['train_seconds']:.3f} "
                f"pred_norm={model['world_model_diagnostics'][METRIC_PRED]:.5f}"
                f" swap_gap={model['action_swap_diagnostics'][METRIC_SWAP_GAP]:.6f}"
                f" action_explained="
                f"{model['world_model_diagnostics'][METRIC_ACTION_EXPLAINED]:.5f}"
                f" model_s={t_m:.3f}",
                flush=True)
    # Finalize cell summaries with whatever completed.
    for cid in CELL_ORDER:
        runs = result["cell_results"][cid]["runs"]
        if runs:
            result["cell_results"][cid]["summary"] = _cell_summary(runs)

    wall_seconds = float(time.time() - t_wall0)
    exceeded = bool(wall_seconds > float(cfg["max_seconds"]))
    if exceeded and aborted_reason is None:
        aborted_reason = (
            f"wall_seconds_exceeded_after_run: elapsed={wall_seconds:.6f} "
            f"> cap={cfg['max_seconds']}")
    planned_runs = len(ARM_ORDER) * len(SCORER_ORDER) * len(expected_seeds)
    complete = bool(
        completed_runs == planned_runs
        and len(result["models"]) == len(ARM_ORDER) * len(expected_seeds)
        and not exceeded and aborted_reason is None)
    result["run_status"] = {
        "max_seconds": float(cfg["max_seconds"]),
        "exceeded": exceeded,
        "planned_runs": int(planned_runs),
        "completed_runs": int(completed_runs),
        "complete": complete,
        "wall_seconds": wall_seconds,
        "data_seconds": float(data_seconds),
        "runs_wall_seconds": float(runs_wall_sum),
        "aborted_reason": aborted_reason,
    }
    integrity_after = _integrity_snapshot()
    result["integrity_after"] = integrity_after
    result["analysis"] = compute_analysis(result)
    if mode == "formal":
        result["decision"] = decide(result, result["analysis"])
    else:
        result["decision"] = None
    if mode == "healthcheck":
        result["healthcheck"] = validate_healthcheck(result, cfg)
        hc = result["healthcheck"]
        print(
            f"[healthcheck] passed={hc['passed']} "
            f"checks={sum(1 for v in hc['checks'].values() if v)}"
            f"/{len(hc['checks'])} errors={hc['errors']}",
            flush=True)
    _write_json(out_path, result)
    print(f"wrote {out_path}", flush=True)
    print(
        f"mode={mode} completed={completed_runs}/{planned_runs} "
        f"wall_s={wall_seconds:.6f} exceeded={exceeded} "
        f"complete={complete} aborted={aborted_reason}",
        flush=True)
    print(
        f"integrity_after_ok={_integrity_ok(integrity_after)} "
        f"frozen={integrity_after['frozen_key_files_count']} "
        f"prior={integrity_after['prior_screening_historical_hashes']['count']}",
        flush=True)
    if mode == "formal":
        dec = result["decision"]
        print(
            f"DECISION verdict={dec['verdict']} "
            f"primary={dec.get('primary_option_id')} "
            f"best_weight={dec.get('best_weight')} "
            f"best_arm={dec.get('best_arm')} "
            f"best_mean={dec.get('best_mean_pellets_per_episode')} "
            f"baseline_mean={dec.get('baseline_mean_pellets_per_episode')} "
            f"best_minus_baseline={dec.get('best_minus_baseline_mean')} "
            f"max_nonzero_mean="
            f"{dec.get('max_nonzero_weight_mean_pellets_per_episode')} "
            f"max_nonzero_minus_baseline="
            f"{dec.get('max_nonzero_minus_baseline_mean')} "
            f"secondary={dec.get('secondary_option_id')} "
            f"secondary_best_weight_descriptive="
            f"{dec.get('secondary_best_weight_descriptive')} "
            f"secondary_best_mean_descriptive="
            f"{dec.get('secondary_best_mean_descriptive')}",
            flush=True)
        if "primary_arm_means_pellets_per_episode" in dec:
            print(
                "PRIMARY_ARMS "
                + " ".join(
                    f"{arm}={dec['primary_arm_means_pellets_per_episode'][arm]:.6f}"
                    for arm in ARM_ORDER),
                flush=True)
            print(
                "SECONDARY_ARMS "
                + " ".join(
                    f"{arm}="
                    f"{dec['secondary_arm_means_pellets_per_episode'][arm]:.6f}"
                    for arm in ARM_ORDER),
                flush=True)
        if dec["verdict"] == VERDICT_BEST:
            print(
                "action-swap weight "
                f"{dec['best_weight']} has the highest mean "
                "pellets/episode under reward_plus_value_h64 and beats "
                "the weight=0.0 baseline", flush=True)
        elif dec["verdict"] == VERDICT_NO_WEIGHT:
            print(
                "no non-zero action-swap weight beats the weight=0.0 "
                "baseline in mean pellets/episode under "
                "reward_plus_value_h64", flush=True)
        else:
            print(
                "INCOMPLETE: no verdict from partial/invalid results; "
                f"reason={dec.get('reason')}", flush=True)
    else:
        hc = result["healthcheck"]
        if not hc["passed"]:
            raise SystemExit(
                f"healthcheck failed: errors={hc['errors']}; "
                f"checks={hc['checks']}")


if __name__ == "__main__":
    main()
