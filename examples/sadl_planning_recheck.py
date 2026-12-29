"""User-requested simplified two-arm planning recheck on fresh seeds 127-129.

NOT the frozen v2 pre-registered verdict.  This script implements the
user-specified simplified criterion exactly (see
experiments/sadl_planning_recheck/protocol.md):

  * Arms (only two, fixed order): residual, sadl_residual -- identical
    training kwargs to the frozen v2 trial (examples/sadl_v2_compare.py).
  * Seeds: 127, 128, 129 (fresh; no overlap with seeds 0-9 or 100-126).
  * Training/evaluation/planning configuration is held fixed at the v2
    values: 600 steps, batch 128, lr 3e-4, same data/heldout/pred/value-head
    seeds, strict latent-value CEM planning (24 episodes x 64 steps,
    horizon=4, n_samples=64, n_elite=16, n_iters=3, strict view
    allow_reward=False).
  * Sole decision criterion: mean(latent_value_cem_pellets_per_episode ↑ of
    sadl_residual) > mean(... of residual), strict > with a 1e-12 float
    tolerance (a tie counts as NOT higher).  No 0.75 floor, no p-value
    threshold, no per-seed-count threshold.
  * pred_norm_mse ↓ and all other metrics are diagnostics only.

Run (pure numpy; expected ~1.5 min):

    /c/ProgramData/miniforge3/python examples/sadl_planning_recheck.py \
        --out experiments/sadl_planning_recheck/results.json \
        2>&1 | tee experiments/sadl_planning_recheck/run.log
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
from tiny_jepa._orby import collect_episodes  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

SEEDS = [127, 128, 129]
ARMS = ["residual", "sadl_residual"]
TRIAL_ARMS = {
    "residual": {"pred_residual": True},
    "sadl_residual": {
        "pred_residual": True,
        "pred_sigreg_weight": 0.03,
        "pred_sadl_weight": 0.01,
        "pred_sadl_site": "residual",
    },
}

PROTOCOL_REL = "experiments/sadl_planning_recheck/protocol.md"
METRIC_PLAN = "latent_value_cem_pellets_per_episode"
METRIC_PRED = "pred_norm_mse"
METRIC_DIST = "latent_value_cem_mean_distance_px"
TIE_TOL = 1e-12

# Fixed configuration, copied verbatim from the frozen v2 trial defaults.
CONFIG = {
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
    "plan_episodes": 24,
    "plan_ep_len": 64,
    "plan_seed": 9000,
    "pred_samples": 1024,
    "pred_seed": 777,
    "value_sigma": 8.0,
    "value_imagined": 4000,
    "value_steps": 1500,
    "value_hidden": 64,
    "value_lr": 1e-3,
    "value_seed": 0,
    "max_seconds": 2400.0,
}

# Frozen artifacts that must stay byte-identical across this run.
FROZEN_HASHES = {
    "experiments/sadl_trial/results.json":
        "fc167d39781b9311afc690874389dad7093b39179948588f9dbdb581eb8e0750",
    "experiments/sadl_trial/report.md":
        "4d111e2892d23cfa8a2a6058a6e14defe1d5ddee5ab7a51e595265af07de5e0c",
    "experiments/sadl_trial_v2/preregistration.md":
        "7c350342e1ecedfe6f81e8c2ad83c44b150a16aac74d12c50f2fc6a569912790",
    "experiments/sadl_trial_v2/screening.json":
        "1f772af42142421f01914395ee28735f9e6d8203ac39a7c94edc4b17fd10e1b5",
    "experiments/sadl_trial_v2/results.json":
        "b0b1a20e28eb9baf2311cd2fa32538cfb966fb7d88d90bd9e80f305364cbcb05",
    "experiments/sadl_trial_v2/report.md":
        "308d6cb6189d7ce049f7f258ee817b85cc2c7ba352cb5383827593dad1d9a211",
    "experiments/simple_baseline_reanalysis/report.md":
        "3cfba498e1fdc9c2b8194ef2d5387470af7f415b0f32f847bea86755f062974f",
}

PRIOR_SCREEN_REL = "experiments/action_bias_screen/screening.json"


def _sha(path):
    return v2._sha256(path)


def _integrity_snapshot():
    """Read-only sha256 snapshot of frozen artifacts."""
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
    prior_path = os.path.join(ROOT, PRIOR_SCREEN_REL)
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


def _compare(first_runs, second_runs, metric, higher_is_better):
    """Descriptive comparison of ``second`` vs ``first`` for one metric.

    Positive ``mean_difference_improvement_direction`` means ``second`` is
    better.  Counts and p are background only and never gate the decision.
    """
    a = np.asarray([r["metrics"][metric] for r in first_runs],
                   dtype=np.float64)
    b = np.asarray([r["metrics"][metric] for r in second_runs],
                   dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired runs must have the same shape")
    diffs = (b - a) if higher_is_better else (a - b)
    improved = int(np.sum(diffs > TIE_TOL))
    worsened = int(np.sum(diffs < -TIE_TOL))
    tied = int(len(diffs) - improved - worsened)
    return {
        "first_arm_mean": float(a.mean()),
        "second_arm_mean": float(b.mean()),
        "first_arm_std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "second_arm_std": float(b.std(ddof=1)) if b.size > 1 else 0.0,
        "second_minus_first_mean": float(b.mean() - a.mean()),
        "mean_difference_improvement_direction": float(diffs.mean()),
        "std_difference": float(diffs.std(ddof=1)) if diffs.size > 1 else 0.0,
        "per_seed_diffs_positive_is_improvement": diffs.tolist(),
        "improved_seeds": improved,
        "worsened_seeds": worsened,
        "tied_seeds": tied,
        "higher_is_better": bool(higher_is_better),
        "exact_one_sided_sign_flip_p_background_only": (
            v2.exact_sign_flip_pvalue(diffs)),
        "background_only": True,
    }


def decide(result, seeds=None):
    """Apply the user-specified simplified criterion verbatim.

    Decision uses ONLY the strict comparison of mean pellets/episode:
    mean(sadl_residual) > mean(residual) within TIE_TOL.  No floor, p-value
    or per-seed-count rule participates.
    """
    seeds = list(SEEDS if seeds is None else seeds)
    arms = result.get("arms", {}) or {}
    complete = bool(result.get("budget", {}).get("complete"))
    aligned = complete
    for arm in ARMS:
        runs = arms.get(arm, {}).get("runs", [])
        if ([int(r.get("seed", -1)) for r in runs] != seeds
                or any("metrics" not in r for r in runs)):
            aligned = False
    if not aligned:
        return {
            "verdict": "INCOMPLETE",
            "sadl_planning_effective": None,
            "basis": "missing/incomplete/aligned runs; no decision is made "
                     "from partial results",
        }
    res_runs = arms["residual"]["runs"]
    sadl_runs = arms["sadl_residual"]["runs"]
    res_vals = [float(r["metrics"][METRIC_PLAN]) for r in res_runs]
    sadl_vals = [float(r["metrics"][METRIC_PLAN]) for r in sadl_runs]
    res_mean = float(np.mean(res_vals))
    sadl_mean = float(np.mean(sadl_vals))
    mean_diff = sadl_mean - res_mean
    effective = bool(mean_diff > TIE_TOL)
    if effective:
        verdict = "SADL_PLANNING_EFFECTIVE"
        basis = (
            f"mean {METRIC_PLAN} of sadl_residual ({sadl_mean:.6f}) > "
            f"mean of residual ({res_mean:.6f}); mean difference "
            f"sadl_residual - residual = {mean_diff:+.6f} > 0. Under the "
            "user-requested simplified mean-only criterion, SADL is judged "
            "effective for planning on seeds 127-129.")
    else:
        verdict = "SADL_PLANNING_NOT_EFFECTIVE"
        basis = (
            f"mean {METRIC_PLAN} of sadl_residual ({sadl_mean:.6f}) is not "
            f"higher than mean of residual ({res_mean:.6f}); mean difference "
            f"sadl_residual - residual = {mean_diff:+.6f} <= 0. Under the "
            "user-requested simplified mean-only criterion, SADL is NOT "
            "judged effective for planning; stop tuning SADL loss/site and "
            "do not expand seeds.")
    return {
        "verdict": verdict,
        "sadl_planning_effective": effective,
        "criterion": (
            "strict mean comparison: mean(latent_value_cem_pellets_per_episode "
            "↑ | sadl_residual) > mean(... | residual), tolerance 1e-12; "
            "tie counts as not higher; no 0.75 floor, no p-value threshold, "
            "no per-seed-count threshold; pred_norm_mse ↓ is diagnostic only"),
        "residual_mean_pellets_per_episode": res_mean,
        "sadl_residual_mean_pellets_per_episode": sadl_mean,
        "mean_difference_sadl_minus_residual": mean_diff,
        "tie_tolerance": TIE_TOL,
        "basis": basis,
        "pred_norm_mse_is_diagnostic_only": True,
        "post_hoc_simplified": True,
        "frozen_v2_verdict_unchanged": "ARCHITECTURE_ONLY",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out", default="experiments/sadl_planning_recheck/results.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if os.path.exists(args.out) and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite existing {args.out} without --overwrite")

    protocol_path = os.path.join(ROOT, PROTOCOL_REL)
    if not os.path.exists(protocol_path):
        raise SystemExit(f"missing user-specified protocol {PROTOCOL_REL}")
    protocol_sha = _sha(protocol_path)
    script_sha = _sha(os.path.abspath(__file__))

    integrity_before = _integrity_snapshot()
    if not (integrity_before["frozen_key_files_all_unchanged"]
            and integrity_before["prior_screening_historical_hashes"][
                "all_unchanged"]):
        raise SystemExit(
            "frozen historical sha256 mismatch before run; refusing to run")

    cfg = CONFIG
    print(f"collecting training data: {cfg['train_episodes']} x "
          f"{cfg['train_ep_len']} (seed {cfg['train_seed']})", flush=True)
    train_data = collect_episodes(
        cfg["train_episodes"], cfg["train_ep_len"], seed=cfg["train_seed"])
    heldout = collect_episodes(
        cfg["eval_episodes"], cfg["eval_ep_len"], seed=cfg["eval_seed"])

    result = {
        "experiment": "user-requested simplified two-arm planning recheck: "
                      "residual vs sadl_residual, seeds 127-129",
        "note": "Post-hoc, user-specified simplified criterion; NOT the "
                "frozen v2 pre-registered verdict. Only two arms, fresh "
                "seeds 127-129, same v2 config. Sole criterion: mean "
                "pellets/episode ↑ of sadl_residual > residual; no 0.75 "
                "floor, no p-value or per-seed-count gate; pred_norm_mse ↓ "
                "is diagnostic only.",
        "protocol_file": PROTOCOL_REL,
        "protocol_sha256": protocol_sha,
        "script_file": "examples/sadl_planning_recheck.py",
        "script_sha256": script_sha,
        "arms_config": {a: TRIAL_ARMS[a] for a in ARMS},
        "seeds": list(SEEDS),
        "config": {
            "steps": cfg["steps"],
            "batch": cfg["batch"],
            "lr": cfg["lr"],
            "optimizer": "Adam (train.py default)",
            "seeds": list(SEEDS),
            "sigreg_m": cfg["sigreg_m"],
            "rollout_steps": cfg["rollout_steps"],
            "architecture": "TinyJEPA default (enc 1024-128-64-32, "
                            "pred 37-64-32); residual arms add an additive "
                            "skip z + delta (no new parameters)",
            "train_data": {
                "episodes": cfg["train_episodes"],
                "ep_len": cfg["train_ep_len"],
                "seed": cfg["train_seed"],
                "transitions": int(train_data["actions"].size),
            },
            "heldout_data": {
                "episodes": cfg["eval_episodes"],
                "ep_len": cfg["eval_ep_len"],
                "seed": cfg["eval_seed"],
            },
            "planning": {
                "episodes": cfg["plan_episodes"],
                "ep_len": cfg["plan_ep_len"],
                "plan_seed": cfg["plan_seed"],
                "seed_formula": "(plan_seed*100003 + ep*1009 + step) % "
                                "(2^31-1)",
                "planner": "latent_value_cem",
                "horizon": 4,
                "n_samples": 64,
                "n_elite": 16,
                "n_iters": 3,
                "candidate_rollouts_per_decision": 64 * 3,
                "action_budget": cfg["plan_episodes"] * cfg["plan_ep_len"],
                "uses_forbidden_shortcuts": False,
                "strict_view": "encode + nets['pred'] only",
            },
            "value_head": {
                "target": "proximity exp(-||pellet-agent||^2/(2*sigma^2)) "
                          "from TRAINING labels only",
                "sigma": cfg["value_sigma"],
                "imagined_latents": cfg["value_imagined"],
                "max_rollout": 5,
                "fit_steps": cfg["value_steps"],
                "hidden": cfg["value_hidden"],
                "lr": cfg["value_lr"],
                "seed": cfg["value_seed"],
            },
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "git_commit": v2._git_commit(),
        },
        "budget": {
            "max_seconds": cfg["max_seconds"],
            "exceeded": False,
            "completed_runs": 0,
            "planned_runs": len(ARMS) * len(SEEDS),
        },
        "integrity_before": integrity_before,
        "arms": {},
    }

    t_start = time.time()
    incomplete = False
    for arm in ARMS:
        kwargs = TRIAL_ARMS[arm]
        print(f"=== arm {arm}: {kwargs} ===", flush=True)
        runs = []
        for seed in SEEDS:
            if time.time() - t_start > cfg["max_seconds"]:
                result["budget"]["exceeded"] = True
                incomplete = True
                print("  wall-clock budget exceeded; stopping", flush=True)
                break
            t0 = time.time()
            hist = []
            try:
                model = train_on_data(
                    train_data["frames"], train_data["actions"],
                    train_data["shaped"],
                    pellet_xy=train_data["pellet"],
                    agent_xy=train_data["agentxy"],
                    steps=cfg["steps"], batch=cfg["batch"], seed=seed,
                    log_every=0, sigreg_m=cfg["sigreg_m"],
                    history=hist, **kwargs)
            except Exception as e:
                print(f"  seed {seed}: training error {e!r}", flush=True)
                runs.append({"seed": seed, "error": repr(e)})
                incomplete = True
                break
            t_train = time.time() - t0
            params = v2._param_count(model)

            t1 = time.time()
            value_head, v_info = lpe.build_latent_value(
                model, train_data, sigma=cfg["value_sigma"],
                n_imagined=cfg["value_imagined"], steps=cfg["value_steps"],
                batch=cfg["batch"], lr=cfg["value_lr"],
                seed=cfg["value_seed"], hidden=cfg["value_hidden"])
            t_value = time.time() - t1

            t2 = time.time()
            diag = lpe.latent_geometry_diagnostics(
                model, train_data, heldout, value_head,
                pred_samples=cfg["pred_samples"], pred_seed=cfg["pred_seed"],
                sigma=cfg["value_sigma"])
            rep = v2._representation_diagnostics(
                model, heldout, cfg["pred_samples"], cfg["pred_seed"])
            t_diag = time.time() - t2
            pred_mse = float(diag["pred_mse_1step"])
            copy_mse = float(diag["copy_latent_mse_1step"])
            pred_norm = float(pred_mse / copy_mse)

            t3 = time.time()
            plan = v2._evaluate_planning(
                model, value_head, cfg["plan_episodes"], cfg["plan_ep_len"],
                cfg["plan_seed"])
            t_plan = time.time() - t3

            metrics = {
                "pred_mse_1step": pred_mse,
                "copy_latent_mse_1step": copy_mse,
                "pred_norm_mse": pred_norm,
                "latent_value_cem_pellets_per_episode": float(
                    plan["pellets_per_episode"]),
                "latent_value_cem_mean_distance_px": float(
                    plan["mean_distance_px"]),
                "action_explained_latent_variance_fraction": float(
                    diag["action_explained_latent_variance_fraction"]),
                "predictor_action_to_state_variance_ratio": float(
                    diag["predictor_action_to_state_variance_ratio"]),
                "value_real_corr": float(diag["value_real_corr"]),
                "value_imag1_corr": float(diag["value_imag1_corr"]),
            }
            metrics.update(rep)

            print(
                f"  seed {seed}: train={t_train:.1f}s "
                f"value={t_value:.1f}s diag={t_diag:.1f}s "
                f"plan={t_plan:.1f}s "
                f"pred_norm={pred_norm:.4f} "
                f"pellets={metrics['latent_value_cem_pellets_per_episode']:.3f} "
                f"actfrac={metrics['action_explained_latent_variance_fraction']:.4f} "
                f"actvar={metrics['predictor_action_to_state_variance_ratio']:.4f} "
                f"v_imag={metrics['value_imag1_corr']:.3f} "
                f"z_erank={rep['z_effective_rank']:.2f} "
                f"pred_erank={rep['pred_z_effective_rank']:.2f}",
                flush=True)
            runs.append({
                "seed": seed,
                "param_count": params,
                "train_seconds": t_train,
                "value_head_seconds": t_value,
                "diagnostics_seconds": t_diag,
                "plan_seconds": t_plan,
                "total_seconds": t_train + t_value + t_diag + t_plan,
                "value_head_train": v_info,
                "diagnostics": diag,
                "representation_diagnostics": rep,
                "metrics": metrics,
                "per_episode_pellets": plan["per_episode_pellets"],
                "mean_distance_per_episode":
                    plan["mean_distance_per_episode"],
                "action_histogram": plan["action_histogram"],
                "train_history_summary": v2._summarize_history(hist),
            })
            result["budget"]["completed_runs"] += 1
        result["arms"][arm] = {
            "config": {"train_kwargs": kwargs},
            "runs": runs,
            "summary": v2._summary_numeric(runs),
            "cost_summary": v2._cost_summary(runs),
        }

    complete = (
        not incomplete
        and all([r.get("seed") for r in result["arms"][a]["runs"]] == SEEDS
                and all("metrics" in r for r in result["arms"][a]["runs"])
                for a in ARMS)
    )
    result["budget"]["complete"] = bool(complete)
    result["budget"]["wall_seconds"] = time.time() - t_start
    result["budget"]["exceeded"] = bool(
        result["budget"]["exceeded"] or incomplete)

    if complete:
        res_runs = result["arms"]["residual"]["runs"]
        sadl_runs = result["arms"]["sadl_residual"]["runs"]
        result["primary_planning_comparison"] = _compare(
            res_runs, sadl_runs, METRIC_PLAN, higher_is_better=True)
        result["diagnostic_prediction_comparison"] = _compare(
            res_runs, sadl_runs, METRIC_PRED, higher_is_better=False)
        result["diagnostic_mean_distance_comparison"] = _compare(
            res_runs, sadl_runs, METRIC_DIST, higher_is_better=False)

    result["decision"] = decide(result, SEEDS)
    result["integrity_after"] = _integrity_snapshot()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {args.out}")

    print("\n=== summary (mean +/- std over seeds 127-129) ===")
    for arm in ARMS:
        print(f"[{arm}]")
        summ = result["arms"][arm]["summary"]
        for key in ("pred_mse_1step", "copy_latent_mse_1step",
                    "pred_norm_mse",
                    METRIC_PLAN, METRIC_DIST,
                    "action_explained_latent_variance_fraction",
                    "predictor_action_to_state_variance_ratio",
                    "value_real_corr", "value_imag1_corr",
                    "z_effective_rank", "pred_z_effective_rank"):
            if key in summ:
                m = summ[key]
                print(f"  {key:44s} {m['mean']:.4f} +/- {m['std']:.4f}")
    if complete:
        print("\nprimary planning comparison (sadl_residual vs residual):",
              json.dumps(result["primary_planning_comparison"]))
        print("diagnostic prediction comparison (sadl_residual vs residual):",
              json.dumps(result["diagnostic_prediction_comparison"]))
    print("decision:", json.dumps(result["decision"]))
    print("integrity after:", result["integrity_after"][
        "frozen_key_files_all_unchanged"],
        result["integrity_after"]["prior_screening_historical_hashes"].get(
            "all_unchanged"),
        result["integrity_after"]["prior_screening_historical_hashes"].get(
            "count"))


if __name__ == "__main__":
    main()
