"""Merge Snake Stage 3 fragments, verify healthcheck parity, compute the
pre-registered per-config paired gates and meta verdict (see protocol.md)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import snake_sadl_compare as s1  # noqa: E402
import snake_sadl_stage3 as st3  # noqa: E402

STAGE = st3.STAGE
MIN_IMPROVED = 5

# All registered directions plus the Z-site linear probes (the frozen runner
# lists the seven H probes; protocol.md asks for all 14 probes descriptively).
ALL_METRIC_DIRECTIONS = dict(st3.METRIC_DIRECTIONS)
for _key in sorted(k for k in (
        "probe_h_head_row_r2", "probe_z_head_row_r2",
        "probe_h_head_col_r2", "probe_z_head_col_r2",
        "probe_h_direction_r2", "probe_z_direction_r2",
        "probe_h_length_r2", "probe_z_length_r2",
        "probe_h_nearest_apple_row_r2", "probe_z_nearest_apple_row_r2",
        "probe_h_nearest_apple_col_r2", "probe_z_nearest_apple_col_r2",
        "probe_h_apples_left_r2", "probe_z_apples_left_r2")
        if k not in ALL_METRIC_DIRECTIONS):
    ALL_METRIC_DIRECTIONS[_key] = True


def _git_commit():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
            text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def file_hashes():
    return {rel: _sha256(os.path.join(ROOT, rel))
            for rel in st3.REGISTERED_FILES}


def _load(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _strip_run_timing(run):
    out = json.loads(json.dumps(run))
    for key in ("train_seconds", "eval_seconds", "plan_seconds",
                "total_seconds"):
        out.pop(key, None)
    return out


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


def _index_runs(runs):
    return {(int(r["seed"]), r["config"], r["arm"]): r for r in runs}


def _check_run_finite_and_history(r):
    nonfinite = s1._nonfinite_paths(r)
    steps = int(r["train_kwargs"]["steps"])
    ok = bool(
        not nonfinite
        and int(r["history_rows"]) == steps
        and int(r["history_summary"]["n_history_rows"]) == steps
    )
    return ok, nonfinite


def healthcheck_checks(health):
    """Healthcheck structural, finiteness, config and bridge checks."""
    checks = {}
    runs = health.get("runs", [])
    expected = {(st3.HEALTHCHECK_SEED, c, a)
                for c in st3.HEALTHCHECK_CONFIGS for a in st3.ARMS}
    observed = {(int(r["seed"]), r["config"], r["arm"]) for r in runs}
    checks["healthcheck_runs_exact"] = bool(
        len(runs) == len(expected) and observed == expected
        and health.get("stage") == STAGE
        and health.get("seeds") == [st3.HEALTHCHECK_SEED]
        and health.get("configs") == st3.HEALTHCHECK_CONFIGS
        and health.get("arms") == list(st3.ARMS)
        and health.get("base_train_config") == st3.BASE_TRAIN_CONFIG
        and health.get("sadl") == st3.SADL)
    checks["healthcheck_all_finite"] = all(
        _check_run_finite_and_history(r)[0] for r in runs)
    checks["healthcheck_history_rows_equal_steps"] = all(
        int(r["history_rows"]) == int(r["train_kwargs"]["steps"])
        and int(r["history_summary"]["n_history_rows"])
        == int(r["train_kwargs"]["steps"])
        for r in runs)
    checks["healthcheck_config_assembly"] = all(
        r["train_kwargs"] == st3.resolved_train_config(r["config"], r["arm"])
        and r["data_config"] == st3.merged_data_config(
            st3.CONFIGS[r["config"]].get("data"))
        and r["train_overrides"]
        == st3.CONFIGS[r["config"]].get("train", {})
        and r["data_overrides"] == st3.CONFIGS[r["config"]].get("data", {})
        and (r["arm"] == "sadl"
             or not any(k.startswith("sadl_") for k in r["train_kwargs"]))
        and (r["arm"] != "sadl"
             or all(r["train_kwargs"].get(k) == v
                    for k, v in st3.SADL.items()))
        and r["train_kwargs"].get("sigreg_weight") == 0.1
        for r in runs)
    sadl_runs = [r for r in runs if r["arm"] == "sadl"]
    control_runs = [r for r in runs if r["arm"] == "control"]
    checks["healthcheck_bridge_active"] = bool(
        sadl_runs
        and all(r["metrics"]["train_bridge_active_fraction"] > 0.0
                and r["metrics"]["bridge_active"] > 0.5 for r in sadl_runs)
        and all(r["metrics"]["train_bridge_active_fraction"] == 0.0
                for r in control_runs))
    checks["healthcheck_planning_episode_counts"] = all(
        len(r["planning"]["latent_value_cem"]["per_episode_apples"])
        == s1.PLAN_CONFIG["n_episodes"]
        and len(r["planning"]["random"]["per_episode_apples"])
        == s1.PLAN_CONFIG["n_episodes"]
        and len(r["planning"]["greedy_reference"]["per_episode_apples"])
        == s1.PLAN_CONFIG["n_episodes"]
        for r in runs)
    return checks


def healthcheck_parity(health, formal_runs):
    formal_seed = {(r["config"], r["arm"]): r for r in formal_runs
                   if int(r["seed"]) == st3.HEALTHCHECK_SEED}
    max_diff = 0.0
    first_path = ""
    compared = 0
    for hr in health.get("runs", []):
        key = (hr["config"], hr["arm"])
        if key not in formal_seed:
            return {"seed": st3.HEALTHCHECK_SEED, "n_compared": compared,
                    "max_abs_diff": float("inf"),
                    "first_diff_path": f"missing formal run {key}",
                    "exact_match": False}
        diff, where = s1._max_abs_diff(
            _strip_run_timing(hr), _strip_run_timing(formal_seed[key]),
            f"seed{st3.HEALTHCHECK_SEED}.{key[0]}.{key[1]}")
        compared += 1
        if diff > max_diff:
            max_diff, first_path = diff, where
    return {
        "seed": st3.HEALTHCHECK_SEED,
        "n_compared": compared,
        "max_abs_diff": float(max_diff),
        "first_diff_path": first_path,
        "exact_match": bool(max_diff == 0.0
                            and compared == len(health.get("runs", []))),
    }


def formal_checks(fragments, runs):
    """Completeness, finiteness and configuration checks for formal runs."""
    checks = {}
    expected = {(seed, c, a) for seed in st3.FORMAL_SEEDS
                for c in st3.CONFIG_ORDER for a in st3.ARMS}
    keys = [(int(r["seed"]), r["config"], r["arm"]) for r in runs]
    checks["formal_run_count_180"] = len(runs) == 180
    checks["formal_run_grid_exact_no_duplicates"] = bool(
        len(keys) == len(set(keys)) and set(keys) == expected)
    checks["formal_fragments_well_formed"] = bool(
        len(fragments) == len(st3.FORMAL_SEEDS)
        and all(f.get("stage") == STAGE
                and f.get("seeds") == [seed]
                and f.get("configs") == st3.CONFIG_ORDER
                and f.get("arms") == list(st3.ARMS)
                and f.get("base_train_config") == st3.BASE_TRAIN_CONFIG
                and f.get("sadl") == st3.SADL
                for seed, f in zip(st3.FORMAL_SEEDS, fragments)))
    checks["formal_all_finite"] = all(
        _check_run_finite_and_history(r)[0] for r in runs)
    checks["formal_history_rows_equal_steps"] = all(
        int(r["history_rows"]) == int(r["train_kwargs"]["steps"])
        and int(r["history_summary"]["n_history_rows"])
        == int(r["train_kwargs"]["steps"])
        for r in runs)
    checks["formal_config_assembly"] = all(
        r["train_kwargs"] == st3.resolved_train_config(r["config"], r["arm"])
        and r["data_config"] == st3.merged_data_config(
            st3.CONFIGS[r["config"]].get("data"))
        and r["train_overrides"]
        == st3.CONFIGS[r["config"]].get("train", {})
        and r["data_overrides"] == st3.CONFIGS[r["config"]].get("data", {})
        and (r["arm"] == "sadl"
             or not any(k.startswith("sadl_") for k in r["train_kwargs"]))
        and (r["arm"] != "sadl"
             or all(r["train_kwargs"].get(k) == v
                    for k, v in st3.SADL.items()))
        and r["train_kwargs"].get("sigreg_weight") == 0.1
        for r in runs)
    sadl_runs = [r for r in runs if r["arm"] == "sadl"]
    control_runs = [r for r in runs if r["arm"] == "control"]
    checks["formal_sadl_bridge_active"] = bool(
        len(sadl_runs) == 90
        and all(r["metrics"]["train_bridge_active_fraction"] > 0.0
                and r["metrics"]["bridge_active"] > 0.5 for r in sadl_runs))
    checks["formal_control_no_sadl_bridge"] = all(
        r["metrics"]["train_bridge_active_fraction"] == 0.0
        and "final_sadl" not in r["history_summary"]
        for r in control_runs)
    checks["formal_sadl_history_present"] = all(
        "final_sadl" in r["history_summary"]
        and "final_q" in r["history_summary"]
        and "final_k" in r["history_summary"]
        for r in sadl_runs)
    # Planning evaluation must use each config's own grid / n_apples, and the
    # deterministic random/greedy references must be identical across arms
    # and seeds within a config.
    checks["formal_planning_uses_config_env"] = all(
        r["planning_info"]["budget"]["grid"] == r["data_config"]["grid"]
        and r["planning_info"]["budget"]["n_apples"]
        == r["data_config"]["n_apples"]
        and r["planning_info"]["budget"]["episodes"]
        == s1.PLAN_CONFIG["n_episodes"]
        and r["planning_info"]["budget"]["ep_len"]
        == s1.PLAN_CONFIG["ep_len"]
        and r["planning_info"]["budget"]["plan_seed"]
        == s1.PLAN_CONFIG["plan_seed"]
        and r["planning_info"]["strict_view"]
        == "latent_value_cem sees only encode + pred"
        for r in runs)
    ref_ok = True
    for c in st3.CONFIG_ORDER:
        cruns = [r for r in runs if r["config"] == c]
        rand = {tuple(r["planning"]["random"]["per_episode_apples"])
                for r in cruns}
        greedy = {tuple(r["planning"]["greedy_reference"]
                        ["per_episode_apples"]) for r in cruns}
        stats = {json.dumps(r["data_stats"], sort_keys=True) for r in cruns}
        flags = {(bool(r["planning"]["greedy_reference"].get("privileged")),
                  len(r["planning"]["latent_value_cem"]["per_episode_apples"])
                  == s1.PLAN_CONFIG["n_episodes"])
                 for r in cruns}
        if not (len(cruns) == 10 and len(rand) == 1 and len(greedy) == 1
                and len(stats) == 1 and flags == {(True, True)}):
            ref_ok = False
    checks["formal_references_and_data_stats_deterministic"] = bool(ref_ok)
    # Default environment: data stats and random/greedy references must match
    # the frozen Stage 1 builders exactly (grid=8, n_apples=5).
    default_runs = [r for r in runs if r["config"] == "default_600"]
    train_data, _heldout = s1.build_datasets()
    default_stats = s1.dataset_stats(train_data)
    cfg = dict(s1.PLAN_CONFIG)
    ep, ep_len, pseed = (cfg["n_episodes"], cfg["ep_len"], cfg["plan_seed"])

    def make_random(ep_i):
        rng = np.random.default_rng(int(pseed) * 100000 + ep_i)
        return lambda frame, step: int(rng.integers(s1.N_ACTIONS))

    s1_random = s1.evaluate_policy_snake(make_random, ep, ep_len, pseed)
    apples, steps, success, died = [], [], [], []
    for i in range(ep):
        world = st3.SnakeWorld(seed=pseed + i, grid=s1.DATA_CONFIG["grid"],
                               n_apples=s1.DATA_CONFIG["n_apples"])
        while not world.done and world.steps < ep_len:
            world.step(st3.greedy_action(world))
        apples.append(int(world.apples_eaten))
        steps.append(int(world.steps))
        success.append(int(world.done_reason == "all_apples"))
        died.append(int(world.done_reason in ("wall", "self")))
    checks["default_data_stats_match_s1"] = bool(
        default_runs and all(r["data_stats"] == default_stats
                             for r in default_runs))
    checks["default_random_reference_matches_s1"] = bool(
        default_runs
        and all(r["planning"]["random"]["per_episode_apples"]
                == s1_random["per_episode_apples"]
                and abs(r["planning"]["random"]["apples_per_episode"]
                        - s1_random["apples_per_episode"]) < 1e-15
                for r in default_runs))
    checks["default_greedy_reference_matches_s1"] = bool(
        default_runs
        and all(r["planning"]["greedy_reference"]["per_episode_apples"]
                == apples
                and abs(r["planning"]["greedy_reference"]
                        ["apples_per_episode"] - float(np.mean(apples)))
                < 1e-15
                for r in default_runs))
    # Environment variants must actually use different reference values from
    # the default environment (proves the s1 default-arg bug is bypassed).
    env_refs = {}
    for c in ("env_grid4", "env_grid16", "env_apples3", "env_apples8"):
        r = next(x for x in runs if x["config"] == c)
        env_refs[c] = {
            "random_apples_per_episode": r["metrics"][
                "random_apples_per_episode"],
            "greedy_apples_per_episode": r["metrics"][
                "greedy_apples_per_episode"],
            "planning_grid": r["planning_info"]["budget"]["grid"],
            "planning_n_apples": r["planning_info"]["budget"]["n_apples"],
        }
    checks["env_variants_use_own_references"] = all(
        env_refs[c]["planning_grid"] == st3.CONFIGS[c]["data"].get(
            "grid", s1.DATA_CONFIG["grid"])
        and env_refs[c]["planning_n_apples"] == st3.CONFIGS[c]["data"].get(
            "n_apples", s1.DATA_CONFIG["n_apples"])
        and (env_refs[c]["random_apples_per_episode"],
             env_refs[c]["greedy_apples_per_episode"]) != (
            default_runs[0]["metrics"]["random_apples_per_episode"],
            default_runs[0]["metrics"]["greedy_apples_per_episode"])
        for c in env_refs)
    return checks, default_stats, env_refs


def paired_values(runs_by_config_arm, config, metric, seeds=st3.FORMAL_SEEDS):
    control = [runs_by_config_arm[(config, "control", s)]["metrics"][metric]
               for s in seeds]
    sadl = [runs_by_config_arm[(config, "sadl", s)]["metrics"][metric]
            for s in seeds]
    return control, sadl


def compute_config_contrasts(runs):
    idx = {}
    for r in runs:
        idx[(r["config"], r["arm"], int(r["seed"]))] = r
    out = {}
    for c in st3.CONFIG_ORDER:
        entry = {}
        for metric, higher in ALL_METRIC_DIRECTIONS.items():
            control, sadl = paired_values(idx, c, metric)
            entry[metric] = s1.paired_gate(
                control, sadl, higher_is_better=higher,
                min_improved=MIN_IMPROVED)
        out[c] = entry
    return out


def classify_configs(runs, contrasts):
    idx = {}
    for r in runs:
        idx[(r["config"], r["arm"], int(r["seed"]))] = r
    out = {}
    for c in st3.CONFIG_ORDER:
        control, sadl = paired_values(idx, c, st3.PRIMARY_METRIC)
        imp = contrasts[c][st3.PRIMARY_METRIC]
        wor = s1.paired_gate(control, sadl, higher_is_better=False,
                             min_improved=MIN_IMPROVED)
        if imp["stable_improvement"]:
            cls = "improved"
        elif wor["stable_improvement"]:
            cls = "worsened"
        else:
            cls = "no_stable_difference"
        ctrl = np.asarray(control, dtype=np.float64)
        sad = np.asarray(sadl, dtype=np.float64)
        out[c] = {
            "config": c,
            "classification": cls,
            "n_seeds": len(control),
            "control_mean": float(ctrl.mean()),
            "control_std": float(ctrl.std(ddof=1)),
            "sadl_mean": float(sad.mean()),
            "sadl_std": float(sad.std(ddof=1)),
            "sadl_minus_control_mean": float(np.mean(sad - ctrl)),
            "improvement_gate": imp,
            "worsening_gate": wor,
        }
    return out


def headroom_summary(runs, classification):
    idx = {}
    for r in runs:
        idx[(r["config"], r["arm"], int(r["seed"]))] = r
    out = {}
    n_ctrl_above = 0
    n_sadl_above = 0
    for c in st3.CONFIG_ORDER:
        ref = next(r for r in runs if r["config"] == c and r["arm"] == "control")
        random_ref = float(ref["metrics"]["random_apples_per_episode"])
        greedy_ref = float(ref["metrics"]["greedy_apples_per_episode"])
        greedy_succ = float(ref["metrics"]["greedy_success_rate"])
        ctrl = classification[c]["control_mean"]
        sadl = classification[c]["sadl_mean"]
        c_above = bool(ctrl > random_ref + 1e-12)
        s_above = bool(sadl > random_ref + 1e-12)
        n_ctrl_above += int(c_above)
        n_sadl_above += int(s_above)
        out[c] = {
            "control_mean_planning": ctrl,
            "sadl_mean_planning": sadl,
            "random_reference_apples": random_ref,
            "greedy_reference_apples": greedy_ref,
            "greedy_reference_success_rate": greedy_succ,
            "control_minus_random": float(ctrl - random_ref),
            "sadl_minus_random": float(sadl - random_ref),
            "control_above_random": c_above,
            "sadl_above_random": s_above,
        }
    out["_meta"] = {
        "n_configs": len(st3.CONFIG_ORDER),
        "n_configs_control_above_random": int(n_ctrl_above),
        "n_configs_sadl_above_random": int(n_sadl_above),
    }
    return out


def bridge_summary(runs):
    out = {}
    for arm in st3.ARMS:
        arm_runs = [r for r in runs if r["arm"] == arm]
        train_frac = np.asarray([
            r["metrics"]["train_bridge_active_fraction"] for r in arm_runs],
            dtype=np.float64)
        eval_active = np.asarray([
            r["metrics"]["bridge_active"] for r in arm_runs],
            dtype=np.float64)
        out[arm] = {
            "n_runs": int(len(arm_runs)),
            "n_runs_train_bridge_active": int(np.sum(train_frac > 0.0)),
            "mean_train_bridge_active_fraction": float(train_frac.mean()),
            "min_train_bridge_active_fraction": float(train_frac.min()),
            "max_train_bridge_active_fraction": float(train_frac.max()),
            "n_runs_eval_bridge_active": int(np.sum(eval_active > 0.5)),
            "mean_eval_bridge_active": float(eval_active.mean()),
        }
    return out


def decide_verdict(checks_pass, classification):
    if not checks_pass:
        return "INCOMPLETE"
    n_improved = sum(1 for c in classification.values()
                     if c["classification"] == "improved")
    if n_improved >= 10:
        return "SNAKE_SADL_DOWNSTREAM_GAIN_IN_MAJORITY_OF_CONFIGS"
    if n_improved <= 8:
        return "SNAKE_SADL_NO_DOWNSTREAM_GAIN_IN_MAJORITY_OF_CONFIGS"
    return "SNAKE_SADL_SPLIT_NO_MAJORITY"


def _flat_checks(*check_dicts):
    out = {}
    for d in check_dicts:
        for k, v in d.items():
            out[k] = bool(v)
    return out


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def build_csvs(out_dir, result):
    runs = result["runs"]
    classification = result["primary_classification"]
    summary = result["summary"]
    headroom = result["headroom"]
    # summary_table.csv: config x arm means/stds of headline metrics.
    cols = [
        "planning_apples_per_episode", "planning_success_rate",
        "planning_death_rate", "pred_norm_mse", "pred_mse_1step",
        "copy_latent_mse_1step", "h_effective_rank", "z_effective_rank",
        "q", "k_exc", "k_tr", "sadl_gap", "sadl_loss",
        "train_bridge_active_fraction", "bridge_active",
        "value_real_corr", "value_imag1_corr", "reward_corr",
        "probe_h_direction_r2", "probe_z_direction_r2",
        "probe_h_head_row_r2", "random_apples_per_episode",
        "greedy_apples_per_episode", "greedy_success_rate",
    ]
    fields = ["config", "arm", "n_seeds"]
    for c in cols:
        fields += [f"{c}_mean", f"{c}_std"]
    rows = []
    for cfg in st3.CONFIG_ORDER:
        for arm in st3.ARMS:
            s = summary[cfg][arm]
            row = {"config": cfg, "arm": arm,
                   "n_seeds": s[cols[0]]["n"]}
            for c in cols:
                row[f"{c}_mean"] = s[c]["mean"]
                row[f"{c}_std"] = s[c]["std"]
            rows.append(row)
    write_csv(os.path.join(out_dir, "summary_table.csv"), fields, rows)

    # config_classification.csv: one row per config, primary classification.
    fields = [
        "config", "classification", "n_seeds",
        "control_planning_mean", "control_planning_std",
        "sadl_planning_mean", "sadl_planning_std",
        "sadl_minus_control_mean",
        "improvement_gate_mean_difference",
        "improvement_gate_improved_seeds",
        "improvement_gate_worsened_seeds",
        "improvement_gate_exact_p", "improvement_stable",
        "worsening_gate_mean_difference",
        "worsening_gate_improved_seeds",
        "worsening_gate_worsened_seeds",
        "worsening_gate_exact_p", "worsening_stable",
        "random_apples", "greedy_apples", "control_minus_random",
        "sadl_minus_random", "control_above_random", "sadl_above_random",
        "control_success_rate", "sadl_success_rate",
        "control_pred_norm_mse", "sadl_pred_norm_mse",
        "control_pred_mse_1step", "sadl_pred_mse_1step",
        "control_h_effective_rank", "sadl_h_effective_rank",
        "control_z_effective_rank", "sadl_z_effective_rank",
        "control_q", "sadl_q", "control_k_exc", "sadl_k_exc",
        "control_k_tr", "sadl_k_tr",
        "control_train_bridge_active_fraction",
        "sadl_train_bridge_active_fraction",
    ]
    rows = []
    for cfg in st3.CONFIG_ORDER:
        c = classification[cfg]
        h = headroom[cfg]
        sc = summary[cfg]["control"]
        ss = summary[cfg]["sadl"]
        imp, wor = c["improvement_gate"], c["worsening_gate"]
        rows.append({
            "config": cfg, "classification": c["classification"],
            "n_seeds": c["n_seeds"],
            "control_planning_mean": c["control_mean"],
            "control_planning_std": c["control_std"],
            "sadl_planning_mean": c["sadl_mean"],
            "sadl_planning_std": c["sadl_std"],
            "sadl_minus_control_mean": c["sadl_minus_control_mean"],
            "improvement_gate_mean_difference":
                imp["mean_difference_improvement"],
            "improvement_gate_improved_seeds": imp["improved_seeds"],
            "improvement_gate_worsened_seeds": imp["worsened_seeds"],
            "improvement_gate_exact_p": imp["exact_one_sided_sign_flip_p"],
            "improvement_stable": imp["stable_improvement"],
            "worsening_gate_mean_difference":
                wor["mean_difference_improvement"],
            "worsening_gate_improved_seeds": wor["improved_seeds"],
            "worsening_gate_worsened_seeds": wor["worsened_seeds"],
            "worsening_gate_exact_p": wor["exact_one_sided_sign_flip_p"],
            "worsening_stable": wor["stable_improvement"],
            "random_apples": h["random_reference_apples"],
            "greedy_apples": h["greedy_reference_apples"],
            "control_minus_random": h["control_minus_random"],
            "sadl_minus_random": h["sadl_minus_random"],
            "control_above_random": h["control_above_random"],
            "sadl_above_random": h["sadl_above_random"],
            "control_success_rate": sc["planning_success_rate"]["mean"],
            "sadl_success_rate": ss["planning_success_rate"]["mean"],
            "control_pred_norm_mse": sc["pred_norm_mse"]["mean"],
            "sadl_pred_norm_mse": ss["pred_norm_mse"]["mean"],
            "control_pred_mse_1step": sc["pred_mse_1step"]["mean"],
            "sadl_pred_mse_1step": ss["pred_mse_1step"]["mean"],
            "control_h_effective_rank": sc["h_effective_rank"]["mean"],
            "sadl_h_effective_rank": ss["h_effective_rank"]["mean"],
            "control_z_effective_rank": sc["z_effective_rank"]["mean"],
            "sadl_z_effective_rank": ss["z_effective_rank"]["mean"],
            "control_q": sc["q"]["mean"], "sadl_q": ss["q"]["mean"],
            "control_k_exc": sc["k_exc"]["mean"],
            "sadl_k_exc": ss["k_exc"]["mean"],
            "control_k_tr": sc["k_tr"]["mean"],
            "sadl_k_tr": ss["k_tr"]["mean"],
            "control_train_bridge_active_fraction":
                sc["train_bridge_active_fraction"]["mean"],
            "sadl_train_bridge_active_fraction":
                ss["train_bridge_active_fraction"]["mean"],
        })
    write_csv(os.path.join(out_dir, "config_classification.csv"),
              fields, rows)

    # contrasts.csv: every pre-registered metric gate for every config.
    fields = ["config", "metric", "higher_is_better", "control_mean",
              "sadl_mean", "mean_difference_improvement", "std_difference",
              "improved_seeds", "worsened_seeds", "tied_seeds",
              "exact_one_sided_sign_flip_p", "stable_improvement"]
    rows = []
    for cfg in st3.CONFIG_ORDER:
        for metric in ALL_METRIC_DIRECTIONS:
            g = result["contrasts"][cfg][metric]
            sc = summary[cfg]["control"][metric]["mean"]
            ss = summary[cfg]["sadl"][metric]["mean"]
            rows.append({
                "config": cfg, "metric": metric,
                "higher_is_better": g["higher_is_better"],
                "control_mean": sc, "sadl_mean": ss,
                "mean_difference_improvement":
                    g["mean_difference_improvement"],
                "std_difference": g["std_difference"],
                "improved_seeds": g["improved_seeds"],
                "worsened_seeds": g["worsened_seeds"],
                "tied_seeds": g["tied_seeds"],
                "exact_one_sided_sign_flip_p":
                    g["exact_one_sided_sign_flip_p"],
                "stable_improvement": g["stable_improvement"],
            })
    write_csv(os.path.join(out_dir, "contrasts.csv"), fields, rows)

    # per_seed_metrics.csv: raw metrics for all 180 runs.
    metric_keys = sorted({k for r in runs for k, v in r["metrics"].items()
                          if isinstance(v, (int, float))
                          and not isinstance(v, bool)})
    fields = ["config", "seed", "arm", "train_seconds", "eval_seconds",
              "plan_seconds"] + metric_keys
    rows = []
    for r in runs:
        row = {"config": r["config"], "seed": r["seed"], "arm": r["arm"],
               "train_seconds": r["train_seconds"],
               "eval_seconds": r["eval_seconds"],
               "plan_seconds": r["plan_seconds"]}
        for k in metric_keys:
            row[k] = r["metrics"].get(k, "")
        rows.append(row)
    write_csv(os.path.join(out_dir, "per_seed_metrics.csv"), fields, rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", nargs="+", required=True)
    parser.add_argument("--healthcheck", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--out-dir", default=None,
                        help="directory for CSV artifacts (default: dirname of --out)")
    args = parser.parse_args(argv)
    t0 = time.time()
    out_path = args.out if os.path.isabs(args.out) else os.path.join(
        ROOT, args.out)
    out_dir = (args.out_dir if args.out_dir else os.path.dirname(out_path))
    os.makedirs(out_dir, exist_ok=True)

    fragments = []
    for p in args.parts:
        path = p if os.path.isabs(p) else os.path.join(ROOT, p)
        frag = _load(path)
        if not frag.get("seeds") or len(frag["seeds"]) != 1:
            raise SystemExit(f"fragment must contain exactly one seed: {p}")
        frag["_path"] = p
        fragments.append(frag)
    fragments.sort(key=lambda f: int(f["seeds"][0]))
    runs = []
    for frag in fragments:
        runs.extend(frag["runs"])
    runs.sort(key=lambda r: (int(r["seed"]), st3.CONFIG_ORDER.index(
        r["config"]), st3.ARMS.index(r["arm"])))

    health_path = (args.healthcheck if os.path.isabs(args.healthcheck)
                   else os.path.join(ROOT, args.healthcheck))
    health = _load(health_path)

    h_checks = healthcheck_checks(health)
    parity = healthcheck_parity(health, runs)
    f_checks, default_stats, env_refs = formal_checks(fragments, runs)
    checks = _flat_checks(h_checks, {
        "healthcheck_parity_exact": parity["exact_match"]}, f_checks)
    all_checks_passed = all(checks.values())

    contrasts = compute_config_contrasts(runs)
    classification = classify_configs(runs, contrasts)
    headroom = headroom_summary(runs, classification)
    bridge = bridge_summary(runs)
    verdict = decide_verdict(all_checks_passed, classification)

    counts = {
        "n_configs": len(st3.CONFIG_ORDER),
        "n_improved": sum(1 for c in classification.values()
                          if c["classification"] == "improved"),
        "n_worsened": sum(1 for c in classification.values()
                          if c["classification"] == "worsened"),
        "n_neutral": sum(1 for c in classification.values()
                         if c["classification"] == "no_stable_difference"),
    }
    counts["n_no_gain"] = counts["n_configs"] - counts["n_improved"]
    counts["improved_configs"] = [
        c for c in st3.CONFIG_ORDER
        if classification[c]["classification"] == "improved"]
    counts["worsened_configs"] = [
        c for c in st3.CONFIG_ORDER
        if classification[c]["classification"] == "worsened"]
    counts["neutral_configs"] = [
        c for c in st3.CONFIG_ORDER
        if classification[c]["classification"] == "no_stable_difference"]

    summary = {}
    for cfg in st3.CONFIG_ORDER:
        summary[cfg] = {}
        for arm in st3.ARMS:
            summary[cfg][arm] = summarize_runs([
                r for r in runs
                if r["config"] == cfg and r["arm"] == arm])

    config_meta = {}
    for cfg in st3.CONFIG_ORDER:
        spec = st3.CONFIGS[cfg]
        config_meta[cfg] = {
            "train_overrides": dict(spec.get("train", {})),
            "data_overrides": dict(spec.get("data", {})),
            "data_config": st3.merged_data_config(spec.get("data")),
            "resolved_train": {
                arm: st3.resolved_train_config(cfg, arm)
                for arm in st3.ARMS},
        }
    config_data_stats = {}
    for cfg in st3.CONFIG_ORDER:
        r = next(x for x in runs if x["config"] == cfg)
        config_data_stats[cfg] = r["data_stats"]

    result = {
        "stage": STAGE,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "file_hashes": file_hashes(),
        "base_train_config": st3.BASE_TRAIN_CONFIG,
        "sadl": st3.SADL,
        "data_config": s1.DATA_CONFIG,
        "train_config": s1.TRAIN_CONFIG,
        "value_config": s1.VALUE_CONFIG,
        "plan_config": s1.PLAN_CONFIG,
        "pred_samples": s1.PRED_SAMPLES,
        "pred_seed": s1.PRED_SEED,
        "probe_ridge": s1.PROBE_RIDGE,
        "primary_metric": st3.PRIMARY_METRIC,
        "min_improved_seeds": MIN_IMPROVED,
        "formal_seeds": list(st3.FORMAL_SEEDS),
        "healthcheck_seed": st3.HEALTHCHECK_SEED,
        "healthcheck_configs": list(st3.HEALTHCHECK_CONFIGS),
        "config_order": list(st3.CONFIG_ORDER),
        "configs": config_meta,
        "config_data_stats": config_data_stats,
        "default_built_data_stats": default_stats,
        "env_reference_check": env_refs,
        "metric_directions": dict(ALL_METRIC_DIRECTIONS),
        "healthcheck": {
            "n_runs": len(health.get("runs", [])),
            "checks": h_checks,
            "parity": parity,
            "all_checks_passed": all(h_checks.values())
            and parity["exact_match"],
        },
        "verification": {
            "checks": checks,
            "all_checks_passed": all_checks_passed,
            "formal_run_count": len(runs),
            "n_failed_checks": [k for k, v in checks.items() if not v],
        },
        "runs": runs,
        "summary": summary,
        "contrasts": contrasts,
        "primary_classification": classification,
        "classification_summary": counts,
        "headroom": headroom,
        "bridge_summary": bridge,
        "verdict": verdict,
        "verdict_rules": {
            "incomplete_if_any_check_fails": True,
            "gain_majority_if_n_improved_gte": 10,
            "no_gain_majority_if_n_improved_lte": 8,
            "split_if_n_improved_eq": 9,
        },
        "wall_seconds": float(time.time() - t0),
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    build_csvs(out_dir, result)

    print(f"[{STAGE}] runs={len(runs)} checks_passed={all_checks_passed} "
          f"failed_checks={result['verification']['n_failed_checks']} "
          f"healthcheck_parity={parity['exact_match']} "
          f"(max_abs_diff={parity['max_abs_diff']})", flush=True)
    print(f"[{STAGE}] bridge: control train_frac="
          f"{bridge['control']['mean_train_bridge_active_fraction']:.4f} "
          f"sadl train_frac="
          f"{bridge['sadl']['mean_train_bridge_active_fraction']:.4f}", flush=True)
    print(f"[{STAGE}] {'config':36s} {'control':>8s} {'sadl':>8s} "
          f"{'diff':>8s} {'p_imp':>7s} {'p_wor':>7s} {'cls':22s} "
          f"{'random':>7s}")
    for cfg in st3.CONFIG_ORDER:
        c = classification[cfg]
        imp, wor = c["improvement_gate"], c["worsening_gate"]
        print(f"[{STAGE}] {cfg:36s} {c['control_mean']:8.4f} "
              f"{c['sadl_mean']:8.4f} {c['sadl_minus_control_mean']:8.4f} "
              f"{imp['exact_one_sided_sign_flip_p']:7.4f} "
              f"{wor['exact_one_sided_sign_flip_p']:7.4f} "
              f"{c['classification']:22s} "
              f"{headroom[cfg]['random_reference_apples']:7.4f}", flush=True)
    print(f"[{STAGE}] counts: improved={counts['n_improved']} "
          f"worsened={counts['n_worsened']} neutral={counts['n_neutral']} "
          f"no_gain={counts['n_no_gain']}", flush=True)
    print(f"[{STAGE}] headroom: control>random in "
          f"{headroom['_meta']['n_configs_control_above_random']}/18 configs; "
          f"sadl>random in "
          f"{headroom['_meta']['n_configs_sadl_above_random']}/18 configs",
          flush=True)
    print(f"[{STAGE}] verdict={verdict}", flush=True)
    print(f"[{STAGE}] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
