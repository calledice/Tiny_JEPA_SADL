"""Pre-registered Snake Stage 2: SADL dose-response vs SIGReg strength.

Explores how the SADL demand-supply bridge behaves on the Snake main
environment when the demand-supply gap is opened by stronger SIGReg, and
what SADL changes in representation geometry, prediction and planning.

Arms (fixed order):
  baseline               : train_on_data defaults
  sigreg_0p03            : sigreg_weight=0.03 (Stage 1 paper setting)
  sigreg_0p03_sadl       : sigreg 0.03 + SADL (lambda=0.01)
  sigreg_0p1             : sigreg_weight=0.1
  sigreg_0p1_sadl        : sigreg 0.1 + SADL (lambda=0.01)  [primary arm]
  sigreg_0p1_sadl_strong : sigreg 0.1 + SADL (lambda=0.1)
  sigreg_0p3             : sigreg_weight=0.3
  sigreg_0p3_sadl        : sigreg 0.3 + SADL (lambda=0.01)

Primary paired gate: pred_norm_mse (lower is better) for
``sigreg_0p1_sadl`` vs ``sigreg_0p1`` (bridge-open regime).  All other
contrasts and metrics are secondary/descriptive and never gate the verdict.
See ``experiments/snake_sadl_stage2/protocol.md``.

Exploration disclosure: before registration, unregistered exploratory
screens were run on seed 201 (``examples/snake_predictor_screen.py`` and
``examples/snake_sadl_arm_screen.py``, seeds 202-204 for a subset of arms)
to choose the SIGReg/SADL dose levels; formal seeds 301-310 are fresh.

Run (pure numpy)::

    python examples/snake_sadl_stage2.py --healthcheck --overwrite \
        --out experiments/snake_sadl_stage2/healthcheck.json
    python examples/snake_sadl_stage2.py --overwrite \
        --out experiments/snake_sadl_stage2/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import snake_sadl_compare as s1  # noqa: E402
from tiny_jepa import SADLRegularizer  # noqa: E402
from tiny_jepa.sigreg import SIGReg  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

STAGE = "snake_sadl_stage2"

DATA_CONFIG = dict(s1.DATA_CONFIG)
TRAIN_CONFIG = dict(s1.TRAIN_CONFIG)

SADL = {
    "sadl_weight": 0.01,
    "sadl_ridge": 1e-3,
    "sadl_snr": 9.0,
    "sadl_demand_alpha": 0.5,
    "sadl_eps": 1e-6,
}

ARMS = {
    "baseline": {},
    "sigreg_0p03": {"sigreg_weight": 0.03},
    "sigreg_0p03_sadl": {"sigreg_weight": 0.03, **SADL},
    "sigreg_0p1": {"sigreg_weight": 0.1},
    "sigreg_0p1_sadl": {"sigreg_weight": 0.1, **SADL},
    "sigreg_0p1_sadl_strong": {
        "sigreg_weight": 0.1, **{**SADL, "sadl_weight": 0.1}},
    "sigreg_0p3": {"sigreg_weight": 0.3},
    "sigreg_0p3_sadl": {"sigreg_weight": 0.3, **SADL},
}
ARM_ORDER = [
    "baseline",
    "sigreg_0p03",
    "sigreg_0p03_sadl",
    "sigreg_0p1",
    "sigreg_0p1_sadl",
    "sigreg_0p1_sadl_strong",
    "sigreg_0p3",
    "sigreg_0p3_sadl",
]
SADL_ARMS = [a for a in ARM_ORDER if "sadl" in a]
NO_SADL_ARMS = [a for a in ARM_ORDER if "sadl" not in a]

FORMAL_SEEDS = list(range(301, 311))
HEALTHCHECK_SEED = 301

PRIMARY_METRIC = "pred_norm_mse"
PRIMARY_CONTRAST = ("sigreg_0p1_sadl", "sigreg_0p1")

# (treatment, reference) pairs; primary first.  Higher-is-better keys are
# listed explicitly, everything else is lower-is-better.
CONTRAST_PAIRS = [
    ("sigreg_0p1_sadl", "sigreg_0p1"),
    ("sigreg_0p03_sadl", "sigreg_0p03"),
    ("sigreg_0p3_sadl", "sigreg_0p3"),
    ("sigreg_0p1_sadl_strong", "sigreg_0p1"),
    ("sigreg_0p1_sadl_strong", "sigreg_0p1_sadl"),
    ("sigreg_0p03", "baseline"),
    ("sigreg_0p1", "baseline"),
    ("sigreg_0p3", "baseline"),
    ("sigreg_0p1_sadl", "baseline"),
    ("sigreg_0p3_sadl", "sigreg_0p1_sadl"),
]
HIGHER_IS_BETTER = {
    "h_effective_rank", "z_effective_rank",
    "h_centered_energy_fraction", "z_centered_energy_fraction",
    "q_reg", "q_exc", "q", "k_exc", "k_tr", "k",
    "reward_corr",
    "action_explained_latent_variance_fraction",
    "predictor_action_to_state_variance_ratio",
    "value_real_corr", "value_imag1_corr",
    "probe_h_head_row_r2", "probe_h_head_col_r2",
    "probe_h_direction_r2", "probe_h_length_r2",
    "probe_h_nearest_apple_row_r2", "probe_h_nearest_apple_col_r2",
    "probe_h_apples_left_r2",
    "probe_z_head_row_r2", "probe_z_head_col_r2",
    "probe_z_direction_r2", "probe_z_length_r2",
    "probe_z_nearest_apple_row_r2", "probe_z_nearest_apple_col_r2",
    "probe_z_apples_left_r2",
    "planning_apples_per_episode", "planning_success_rate",
    "train_bridge_active_fraction", "train_sadl_gap_max",
    "bridge_active",
}
CONTRAST_METRICS = [
    "pred_norm_mse", "pred_mse_1step", "copy_latent_mse_1step",
    "h_effective_rank", "z_effective_rank",
    "h_top_eigen_share", "z_top_eigen_share",
    "h_centered_energy_fraction", "z_centered_energy_fraction",
    "q_reg", "q_exc", "q", "k_exc", "k_tr", "k",
    "sadl_gap", "sadl_loss",
    "train_bridge_active_fraction", "train_sadl_gap_max",
    "action_explained_latent_variance_fraction",
    "predictor_action_to_state_variance_ratio",
    "reward_mse", "reward_corr", "pellet_err_px", "agent_err_px",
    "probe_h_head_row_r2", "probe_h_head_col_r2",
    "probe_h_direction_r2", "probe_h_length_r2",
    "probe_h_nearest_apple_row_r2", "probe_h_nearest_apple_col_r2",
    "probe_h_apples_left_r2",
    "probe_z_head_row_r2", "probe_z_head_col_r2",
    "probe_z_direction_r2", "probe_z_length_r2",
    "probe_z_nearest_apple_row_r2", "probe_z_nearest_apple_col_r2",
    "probe_z_apples_left_r2",
    "value_real_corr", "value_imag1_corr",
    "planning_apples_per_episode", "planning_success_rate",
    "planning_death_rate",
]

# Registered code files: hashed in protocol.md and checked by the
# artifact test.
REGISTERED_FILES = [
    "tiny_jepa/_snake.py",
    "tiny_jepa/train.py",
    "tiny_jepa/envs.py",
    "tiny_jepa/__init__.py",
    "examples/snake_sadl_compare.py",
    "examples/snake_sadl_stage2.py",
    "tests/test_snake.py",
]


def _git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_hashes():
    return {rel: _sha256(os.path.join(ROOT, rel))
            for rel in REGISTERED_FILES}


def run_one(seed, arm):
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    t0 = time.time()
    train_data, heldout = s1.build_datasets()
    hist = []
    kwargs = dict(TRAIN_CONFIG)
    kwargs.update(ARMS[arm])
    model = train_on_data(
        train_data["frames"], train_data["actions"], train_data["shaped"],
        pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
        valid=train_data["valid"], seed=seed, history=hist,
        log_every=0, **kwargs)
    train_seconds = time.time() - t0
    t1 = time.time()
    eval_reg = SADLRegularizer(SIGReg(model.latent_dim, m=128, seed=0))
    enc, _ = s1.encoder_diagnostics(model, heldout, eval_reg)
    value_head, value_info = s1.build_snake_latent_value(model, train_data)
    pred = s1.prediction_diagnostics(model, train_data, heldout, value_head)
    probes = s1.linear_probes(model, train_data, heldout)
    eval_seconds = time.time() - t1
    t2 = time.time()
    planners, plan_info = s1.evaluate_all_planners_snake(model, value_head)
    plan_seconds = time.time() - t2
    metrics = {}
    metrics.update(enc)
    metrics.update(pred)
    metrics.update(probes)
    metrics["value_final_mse"] = float(value_info["final_mse"])
    metrics["value_initial_mse"] = float(value_info["initial_mse"])
    metrics["planning_apples_per_episode"] = planners[
        "latent_value_cem"]["apples_per_episode"]
    metrics["planning_success_rate"] = planners[
        "latent_value_cem"]["success_rate"]
    metrics["planning_death_rate"] = planners[
        "latent_value_cem"]["death_rate"]
    metrics["planning_mean_steps"] = planners[
        "latent_value_cem"]["mean_steps"]
    metrics["random_apples_per_episode"] = planners[
        "random"]["apples_per_episode"]
    metrics["random_success_rate"] = planners["random"]["success_rate"]
    metrics["random_death_rate"] = planners["random"]["death_rate"]
    metrics["greedy_apples_per_episode"] = planners[
        "greedy_reference"]["apples_per_episode"]
    metrics["greedy_success_rate"] = planners[
        "greedy_reference"]["success_rate"]
    hsum = s1.history_summary(hist)
    metrics["train_loss_final"] = hsum["final_loss"]
    metrics["train_pred_final"] = hsum["final_pred"]
    metrics["train_sig_final"] = hsum.get("final_sig", 0.0)
    metrics["train_sadl_loss_final"] = hsum.get("final_sadl", 0.0)
    metrics["train_sadl_gap_max"] = hsum.get("max_sadl_gap", 0.0)
    metrics["train_bridge_active_fraction"] = hsum[
        "bridge_active_fraction"]
    metrics["train_q_final"] = hsum.get("final_q", 0.0)
    metrics["train_k_final"] = hsum.get("final_k", 0.0)
    metrics["train_k_exc_final"] = hsum.get("final_k_exc", 0.0)
    metrics["train_k_tr_final"] = hsum.get("final_k_tr", 0.0)
    metrics["train_uses_excitation_given_active"] = hsum[
        "uses_excitation_given_active"]
    return {
        "seed": int(seed),
        "arm": arm,
        "train_kwargs": kwargs,
        "train_seconds": float(train_seconds),
        "eval_seconds": float(eval_seconds),
        "plan_seconds": float(plan_seconds),
        "total_seconds": float(train_seconds + eval_seconds + plan_seconds),
        "history_summary": hsum,
        "encoder_diag": enc,
        "prediction_diag": pred,
        "probes": probes,
        "value_head": value_info,
        "planning": planners,
        "planning_info": plan_info,
        "metrics": metrics,
    }


def summarize_runs(runs):
    keys = sorted({k for r in runs for k, v in r["metrics"].items()
                   if isinstance(v, (int, float))
                   and not isinstance(v, bool)})
    out = {}
    for key in keys:
        vals = [r["metrics"][key] for r in runs if key in r["metrics"]]
        arr = np.asarray(vals, dtype=np.float64)
        out[key] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "n": int(arr.size),
        }
    return out


def bridge_summary(result):
    """Per-arm bridge activation summary (training and eval)."""
    out = {}
    for arm in ARM_ORDER:
        runs = result["arms"][arm]["runs"]
        if not runs:
            continue
        train_frac = np.asarray([
            r["metrics"]["train_bridge_active_fraction"] for r in runs],
            dtype=np.float64)
        eval_active = np.asarray([
            r["metrics"]["bridge_active"] for r in runs], dtype=np.float64)
        gap_max = np.asarray([
            r["metrics"]["train_sadl_gap_max"] for r in runs],
            dtype=np.float64)
        q = np.asarray([r["metrics"]["q"] for r in runs], dtype=np.float64)
        k = np.asarray([r["metrics"]["k_exc"] for r in runs],
                       dtype=np.float64)
        q_gap = q - k
        out[arm] = {
            "n_seeds": int(len(runs)),
            "n_seeds_train_bridge_active": int(np.sum(train_frac > 0.0)),
            "mean_train_bridge_active_fraction": float(train_frac.mean()),
            "std_train_bridge_active_fraction": (
                float(train_frac.std(ddof=1)) if len(runs) > 1 else 0.0),
            "n_seeds_eval_bridge_active": int(np.sum(eval_active > 0.5)),
            "mean_eval_bridge_active": float(eval_active.mean()),
            "mean_train_sadl_gap_max": float(gap_max.mean()),
            "mean_eval_q": float(q.mean()),
            "mean_eval_k_exc": float(k.mean()),
            "mean_eval_q_minus_k": float(q_gap.mean()),
            "n_seeds_eval_q_gt_k": int(np.sum(q_gap > 0.0)),
        }
    return out


def healthcheck_checks(result, train_data, heldout):
    """Self-checks that must pass before the formal batch."""
    checks = {}
    checks["arms_present"] = sorted(result["arms"].keys()) == sorted(
        ARM_ORDER)
    checks["seeds_present"] = (
        result["seeds"] == [HEALTHCHECK_SEED]
        and all(len(result["arms"][a]["runs"]) == 1
                for a in ARM_ORDER))
    runs = {a: result["arms"][a]["runs"][0] for a in ARM_ORDER}
    checks["all_metrics_finite"] = not s1._nonfinite_paths(
        {a: {"metrics": r["metrics"], "history": r["history_summary"],
             "planning": r["planning"]} for a, r in runs.items()})
    checks["non_sadl_arms_no_sadl_history"] = all(
        "final_sadl" not in runs[a]["history_summary"]
        for a in NO_SADL_ARMS)
    checks["sadl_arms_have_sadl_history"] = all(
        "final_sadl" in runs[a]["history_summary"]
        and "final_q" in runs[a]["history_summary"]
        and "final_k" in runs[a]["history_summary"]
        for a in SADL_ARMS)
    checks["train_valid_mask_used"] = bool(
        (train_data["valid"].shape == train_data["actions"].shape)
        and (~train_data["valid"]).any())
    checks["valid_mask_shape"] = bool(
        train_data["valid"].shape == train_data["actions"].shape)
    checks["heldout_valid_mask_shape"] = bool(
        heldout["valid"].shape == heldout["actions"].shape)
    checks["train_padding_present"] = bool((~train_data["valid"]).any())
    checks["greedy_reference_solves_all"] = all(
        runs[a]["planning"]["greedy_reference"]["success_rate"] == 1.0
        for a in ARM_ORDER)
    checks["random_reference_ran"] = all(
        len(runs[a]["planning"]["random"]["per_episode_apples"])
        == s1.PLAN_CONFIG["n_episodes"] for a in ARM_ORDER)
    checks["greedy_reference_ran"] = all(
        len(runs[a]["planning"]["greedy_reference"]["per_episode_apples"])
        == s1.PLAN_CONFIG["n_episodes"] for a in ARM_ORDER)
    checks["action_histograms_normalized"] = all(
        abs(sum(runs[a]["planning"]["latent_value_cem"][
            "action_histogram"]) - 1.0) < 1e-9 for a in ARM_ORDER)
    checks["n_actions_4"] = all(
        len(runs[a]["planning"]["latent_value_cem"]["action_histogram"])
        == s1.N_ACTIONS for a in ARM_ORDER)
    checks["history_rows"] = all(
        runs[a]["history_summary"]["n_history_rows"]
        == TRAIN_CONFIG["steps"] for a in ARM_ORDER)
    checks["sigreg_weights_match_arms"] = all(
        runs[a]["train_kwargs"].get("sigreg_weight", 0.0) == 0.0
        for a in ("baseline",)) and (
        runs["sigreg_0p03"]["train_kwargs"].get("sigreg_weight") == 0.03
        and runs["sigreg_0p1"]["train_kwargs"].get("sigreg_weight") == 0.1
        and runs["sigreg_0p3"]["train_kwargs"].get("sigreg_weight") == 0.3)
    checks["passed"] = all(bool(v) for v in checks.values())
    return checks


def compute_contrasts(result):
    """Paired contrasts.  paired_gate(reference_vals, treatment_vals, ...)."""
    seeds = result["seeds"]
    out = {}
    for treat, ref in CONTRAST_PAIRS:
        rt = {int(r["seed"]): r for r in result["arms"][treat]["runs"]}
        rr = {int(r["seed"]): r for r in result["arms"][ref]["runs"]}
        if any(s not in rt or s not in rr for s in seeds):
            out[f"{treat}_vs_{ref}"] = {"compared": False}
            continue
        entry = {"compared": True, "treatment": treat, "reference": ref}
        for key in CONTRAST_METRICS:
            if key not in rt[seeds[0]]["metrics"] \
                    or key not in rr[seeds[0]]["metrics"]:
                continue
            vt = [rt[s]["metrics"][key] for s in seeds]
            vr = [rr[s]["metrics"][key] for s in seeds]
            entry[key] = s1.paired_gate(
                vr, vt, higher_is_better=(key in HIGHER_IS_BETTER))
        out[f"{treat}_vs_{ref}"] = entry
    return out


def decide_verdict(result, contrasts):
    """Pre-registered verdict rules (see protocol.md section 6)."""
    seeds = result["seeds"]
    if len(seeds) != len(FORMAL_SEEDS):
        return "INCOMPLETE"
    for arm in ARM_ORDER:
        if [int(r["seed"]) for r in result["arms"][arm]["runs"]] != seeds:
            return "INCOMPLETE"
    treat, ref = PRIMARY_CONTRAST
    gate = contrasts.get(f"{treat}_vs_{ref}", {})
    if not gate.get("compared"):
        return "INCOMPLETE"
    primary = gate.get(PRIMARY_METRIC, {})
    if not primary:
        return "INCOMPLETE"
    bridge_active_any = False
    for arm in SADL_ARMS:
        for r in result["arms"][arm]["runs"]:
            if r["metrics"]["train_bridge_active_fraction"] > 0.0 \
                    or r["metrics"]["bridge_active"] > 0.5:
                bridge_active_any = True
    if not bridge_active_any:
        return "SNAKE_SADL_BRIDGE_INACTIVE"
    if primary.get("stable_improvement"):
        return "SNAKE_SADL_BRIDGE_OPEN_PRED_NORM_IMPROVES"
    return "SNAKE_SADL_BRIDGE_OPEN_NO_STABLE_PRED_NORM_IMPROVEMENT"


def run_experiment(seeds, out_path):
    t0 = time.time()
    train_data, heldout = s1.build_datasets()
    data_stats = {
        "train": s1.dataset_stats(train_data),
        "heldout": s1.dataset_stats(heldout),
    }
    result = {
        "stage": STAGE,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "file_hashes": file_hashes(),
        "data_config": DATA_CONFIG,
        "train_config": TRAIN_CONFIG,
        "arms_config": ARMS,
        "primary_metric": PRIMARY_METRIC,
        "primary_contrast": list(PRIMARY_CONTRAST),
        "value_config": s1.VALUE_CONFIG,
        "plan_config": s1.PLAN_CONFIG,
        "pred_samples": s1.PRED_SAMPLES,
        "pred_seed": s1.PRED_SEED,
        "probe_ridge": s1.PROBE_RIDGE,
        "seeds": list(seeds),
        "data_stats": data_stats,
        "arms": {arm: {"runs": []} for arm in ARM_ORDER},
    }
    for seed in seeds:
        for arm in ARM_ORDER:
            ts = time.time()
            run = run_one(seed, arm)
            result["arms"][arm]["runs"].append(run)
            print(f"[{STAGE}] seed={seed} arm={arm} "
                  f"pred_norm={run['metrics']['pred_norm_mse']:.4f} "
                  f"h_rank={run['metrics']['h_effective_rank']:.2f} "
                  f"q={run['metrics']['q']:.4f} "
                  f"k_exc={run['metrics']['k_exc']:.4f} "
                  f"bridge_train={run['metrics']['train_bridge_active_fraction']:.3f} "
                  f"bridge_eval={run['metrics']['bridge_active']:.0f} "
                  f"plan_apples={run['metrics']['planning_apples_per_episode']:.3f} "
                  f"({time.time()-ts:.1f}s)", flush=True)
    result["summary"] = {
        arm: summarize_runs(result["arms"][arm]["runs"])
        for arm in ARM_ORDER}
    result["bridge_summary"] = bridge_summary(result)
    result["contrasts"] = compute_contrasts(result)
    result["verdict"] = decide_verdict(result, result["contrasts"])
    result["wall_seconds"] = float(time.time() - t0)
    return result


def healthcheck_parity(health, formal):
    h = s1._strip_timing(health)
    f = s1._strip_timing(formal)
    seed = HEALTHCHECK_SEED
    f_seed = {
        "data_stats": f["data_stats"],
        "arms": {arm: {"runs": [
            r for r in f["arms"][arm]["runs"] if int(r["seed"]) == seed]}
            for arm in ARM_ORDER},
    }
    h_seed = {"data_stats": h["data_stats"], "arms": h["arms"]}
    diff, where = s1._max_abs_diff(h_seed, f_seed, f"seed{seed}")
    return {
        "seed": seed,
        "max_abs_diff": float(diff),
        "first_diff_path": where,
        "exact_match": bool(diff == 0.0),
        "excluded_fields": ["train_seconds", "eval_seconds",
                            "plan_seconds", "total_seconds",
                            "wall_seconds"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--healthcheck", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seeds", default=None)
    args = parser.parse_args(argv)

    out_path = args.out if os.path.isabs(args.out) else os.path.join(
        ROOT, args.out)
    if os.path.exists(out_path) and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite existing {args.out} without --overwrite")

    if args.healthcheck:
        seeds = [HEALTHCHECK_SEED]
    elif args.seeds:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = list(FORMAL_SEEDS)
    if not args.healthcheck and seeds != list(FORMAL_SEEDS):
        raise SystemExit(
            f"formal batch requires seeds {FORMAL_SEEDS}, got {seeds}")

    if not args.healthcheck:
        hc_path = os.path.join(ROOT, "experiments", STAGE,
                               "healthcheck.json")
        if not os.path.exists(hc_path):
            raise SystemExit(f"healthcheck missing: {hc_path}")
        with open(hc_path, "r", encoding="utf-8") as f:
            health = json.load(f)
        if not health.get("healthcheck", {}).get("passed"):
            raise SystemExit("healthcheck did not pass")
        if health.get("file_hashes") != file_hashes():
            raise SystemExit(
                "code hashes changed since healthcheck; rerun healthcheck")

    result = run_experiment(seeds, out_path)
    if args.healthcheck:
        train_data, heldout = s1.build_datasets()
        checks = healthcheck_checks(result, train_data, heldout)
        result["healthcheck"] = checks
        result["verdict"] = None
        print(f"[{STAGE}] healthcheck checks: {checks}", flush=True)
        if not checks["passed"]:
            raise SystemExit("healthcheck self-checks FAILED")
    else:
        if os.path.exists(hc_path):
            with open(hc_path, "r", encoding="utf-8") as f:
                health = json.load(f)
            parity = healthcheck_parity(health, result)
            result["healthcheck_parity"] = parity
            print(f"[{STAGE}] healthcheck parity: {parity}", flush=True)
            if not parity["exact_match"]:
                raise SystemExit("healthcheck parity FAILED")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"[{STAGE}] wrote {out_path} verdict={result.get('verdict')} "
          f"wall={result['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
