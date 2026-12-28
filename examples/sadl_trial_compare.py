"""Pre-registered minimal SADL trial: baseline vs SADL, 10 seeds.

Only two arms are compared (see experiments/sadl_trial/preregistration.md):
  * baseline: original train_on_data defaults
  * sadl: encoder SIGReg+SADL (paper Table 7: lambda_D=0.03, lambda_S=0.01)
          plus the same SIGReg/SADL geometry terms at the predictor's
          H_pred -> Z_pred sites (no new trainable parameters).

Primary pre-registered metrics:
  * true latent-planning success: latent_value_cem pellets/episode under the
    existing no-shortcut protocol (strict view, fixed budget/seeds);
  * scale-free one-step latent prediction: pred_mse / copy_latent_mse on the
    fixed held-out transition sample (raw pred_mse is diagnostic only).

The script reuses the established evaluation functions from
examples/latent_planning_eval.py and writes only under experiments/sadl_trial/.
No historical result file is modified.

Run (pure numpy)::

    python examples/sadl_trial_compare.py
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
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

import latent_planning_eval as lpe  # noqa: E402
from tiny_jepa import SADLRegularizer  # noqa: E402
from tiny_jepa._orby import collect_episodes  # noqa: E402
from tiny_jepa.planning_latent import plan_latent_cem  # noqa: E402
from tiny_jepa.sigreg import SIGReg  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

TRIAL_ARMS = {
    "baseline": {},
    "sadl": {
        "sigreg_weight": 0.03,
        "sadl_weight": 0.01,
        "sadl_ridge": 1e-3,
        "sadl_snr": 9.0,
        "sadl_demand_alpha": 0.5,
        "sadl_eps": 1e-6,
        "pred_sigreg_weight": 0.03,
        "pred_sadl_weight": 0.01,
    },
}

PRIMARY_METRICS = {
    "pred_norm_mse": {
        "direction": "lower_is_better",
        "definition": "pred_mse_1step / copy_latent_mse_1step on fixed "
                      "held-out 1024 transitions (pred_seed=777)",
    },
    "latent_value_cem_pellets_per_episode": {
        "direction": "higher_is_better",
        "definition": "pellets eaten per episode by plan_latent_cem with a "
                      "LatentValue head; strict view (encode+pred only), "
                      "horizon=4 samples=64 elite=16 iters=3, 24x64 episodes "
                      "seeded 9000..9023",
        "validity_floor": 0.75,
        "floor_rationale": "2 x fixed random-reference mean 0.375 from the "
                           "established latent_planning protocol",
    },
}

HISTORICAL_HASHES = {
    "experiments/sadl_compare/results.json":
        "342d6273d925f158e62d4b6cc4dfa786f00629c16bb27559535fcc043c34096d",
    "experiments/latent_planning/results.json":
        "915c4b7d7abb5998fc7351bc8462f2067a4f7bafd21535b71409ac1eb74774e1",
}

ENCODER_DIAG_KEYS = [
    "h_effective_rank", "z_effective_rank",
    "h_top_eigen_share", "z_top_eigen_share",
    "h_centered_energy_fraction", "z_centered_energy_fraction",
    "q_reg", "q_exc", "q", "k_exc", "k_tr", "k",
    "bridge_active", "sadl_gap",
]

PREDICTOR_DIAG_KEYS = [
    "h_effective_rank", "z_effective_rank",
    "h_top_eigen_share", "z_top_eigen_share",
    "q_reg", "q_exc", "q", "k_exc", "k_tr", "k",
    "bridge_active", "sadl_gap",
]

HISTORY_KEYS = [
    "loss", "pred", "sig", "roll",
    "sadl", "sadl_gap", "bridge_active", "sadl_uses_excitation",
    "q", "k",
    "pred_sig", "pred_sadl", "pred_sadl_gap",
    "pred_bridge_active", "pred_sadl_uses_excitation",
    "action_swap", "action_swap_acc",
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


def exact_sign_flip_pvalue(diffs):
    """Exact one-sided paired sign-flip permutation p-value.

    Enumerates all 2^n sign assignments (n=10 -> 1024).  One-sided test for
    mean(diffs) > 0: p = fraction of sign-flipped means >= observed mean.
    """
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    if n == 0:
        return 1.0
    obs = math.fsum(d.tolist()) / n
    count = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        flipped_mean = math.fsum(
            s * x for s, x in zip(signs, d.tolist())) / n
        if flipped_mean >= obs - 1e-12:
            count += 1
        total += 1
    return float(count / total)


def paired_gate(baseline_vals, sadl_vals, higher_is_better):
    """Pre-registered stable-improvement gate for one primary metric."""
    b = np.asarray(baseline_vals, dtype=np.float64)
    s = np.asarray(sadl_vals, dtype=np.float64)
    if b.shape != s.shape:
        raise ValueError("paired arrays must have the same shape")
    diffs = (s - b) if higher_is_better else (b - s)
    improved = int(np.sum(diffs > 1e-12))
    worsened = int(np.sum(diffs < -1e-12))
    tied = int(len(diffs) - improved - worsened)
    mean_diff = float(np.mean(diffs)) if len(diffs) else float("nan")
    std_diff = (float(np.std(diffs, ddof=1))
                if len(diffs) > 1 else 0.0)
    pvalue = exact_sign_flip_pvalue(diffs)
    return {
        "higher_is_better": bool(higher_is_better),
        "per_seed_diffs_sadl_minus_improvement_direction": diffs.tolist(),
        "improved_seeds": improved,
        "worsened_seeds": worsened,
        "tied_seeds": tied,
        "mean_difference_improvement": mean_diff,
        "std_difference": std_diff,
        "exact_one_sided_sign_flip_p": pvalue,
        "criterion": {
            "min_strictly_improved_seeds": 8,
            "require_positive_mean_difference": True,
            "require_p_below": 0.05,
        },
        "stable_improvement": bool(
            improved >= 8 and mean_diff > 0.0 and pvalue < 0.05),
    }


def _summary_numeric(runs):
    """Mean/sample std over seeds for every numeric metric present."""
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


def _summarize_history(hist):
    out = {}
    for key in HISTORY_KEYS:
        vals = [float(h[key]) for h in hist if key in h]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        out[key] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "first": float(arr[0]),
            "last": float(arr[-1]),
        }
    return out


def _representation_diagnostics(model, heldout, pred_samples, pred_seed):
    flat = heldout["frames"].reshape(-1, 32, 32)
    h, z = model.encode_with_hidden_batch(flat)
    eval_reg = SADLRegularizer(
        SIGReg(model.latent_dim, m=128, seed=0))
    enc_loss, enc_diag = eval_reg.loss(h, z)
    out = {}
    for key in ENCODER_DIAG_KEYS:
        out[key] = float(enc_diag[key])
    out["enc_sadl_loss"] = float(enc_loss)
    out["enc_uses_excitation"] = float(
        enc_diag.get("active_supply") == "excitation")

    # Predictor site diagnostics on the same fixed held-out transitions used
    # by latent_geometry_diagnostics.
    rng = np.random.default_rng(pred_seed)
    n_ep, ep_len = heldout["actions"].shape
    ep_idx = rng.integers(n_ep, size=pred_samples)
    t_idx = rng.integers(ep_len, size=pred_samples)
    zt = model.encode_batch(heldout["frames"][ep_idx, t_idx])
    fa = heldout["actions"][ep_idx, t_idx]
    hp, zp = model.predict_with_hidden_batch(zt, fa)
    pred_loss, pred_diag = eval_reg.loss(hp, zp)
    for key in PREDICTOR_DIAG_KEYS:
        out["pred_" + key] = float(pred_diag[key])
    out["pred_sadl_loss"] = float(pred_loss)
    out["pred_uses_excitation"] = float(
        pred_diag.get("active_supply") == "excitation")
    return out


def _evaluate_planning(model, value_head, plan_episodes, plan_ep_len,
                       plan_seed):
    view = lpe._PlanningModelView(model, allow_reward=False)

    def make_action(ep_i):
        def fn(frame, step):
            return plan_latent_cem(
                view, frame, value_head=value_head,
                horizon=4, n_samples=64, n_elite=16, n_iters=3,
                value_score_mode="sum", gamma=1.0,
                seed=lpe._decision_seed(plan_seed, ep_i, step))
        return fn

    return lpe.evaluate_policy(
        make_action, plan_episodes, plan_ep_len, plan_seed)


def _historical_consistency(result):
    """Read-only checks against frozen historical artifacts."""
    out = {"file_hashes": {}, "baseline_matches_latent_planning": {}}
    for rel, expected in HISTORICAL_HASHES.items():
        path = os.path.join(ROOT, rel)
        if os.path.exists(path):
            actual = _sha256(path)
            out["file_hashes"][rel] = {
                "expected": expected,
                "actual": actual,
                "unchanged": actual == expected,
            }
        else:
            out["file_hashes"][rel] = {
                "expected": expected, "actual": None, "unchanged": False}

    hist_path = os.path.join(
        ROOT, "experiments", "latent_planning", "results.json")
    if not os.path.exists(hist_path) or "baseline" not in result["arms"]:
        out["baseline_matches_latent_planning"] = {
            "compared": False, "note": "historical results missing"}
        return out
    try:
        with open(hist_path, "r", encoding="utf-8") as f:
            hist = json.load(f)
        h_runs = {int(r["seed"]): r
                  for r in hist.get("arms", {}).get("baseline", {}).get(
                      "runs", [])}
        matched = 0
        max_pred = 0.0
        max_copy = 0.0
        max_pellets = 0.0
        max_ep = 0.0
        for run in result["arms"]["baseline"]["runs"]:
            seed = int(run["seed"])
            h = h_runs.get(seed)
            if h is None:
                continue
            matched += 1
            max_pred = max(
                max_pred,
                abs(run["metrics"]["pred_mse_1step"]
                    - h["diagnostics"]["pred_mse_1step"]))
            max_copy = max(
                max_copy,
                abs(run["metrics"]["copy_latent_mse_1step"]
                    - h["diagnostics"]["copy_latent_mse_1step"]))
            max_pellets = max(
                max_pellets,
                abs(run["metrics"]["latent_value_cem_pellets_per_episode"]
                    - h["metrics"]["latent_value_cem"]
                    ["pellets_per_episode"]))
            a = np.asarray(run["per_episode_pellets"], dtype=float)
            b = np.asarray(
                h["per_episode_pellets"]["latent_value_cem"], dtype=float)
            if a.shape == b.shape:
                max_ep = max(max_ep, float(np.max(np.abs(a - b))))
        out["baseline_matches_latent_planning"] = {
            "compared": matched > 0,
            "matched_seeds": matched,
            "max_abs_pred_mse_diff": max_pred,
            "max_abs_copy_mse_diff": max_copy,
            "max_abs_pellets_mean_diff": max_pellets,
            "max_abs_per_episode_pellets_diff": max_ep,
            "exact_match": bool(
                matched > 0 and max_pred == 0.0 and max_copy == 0.0
                and max_pellets == 0.0 and max_ep == 0.0),
            "note": "read-only check that baseline training/eval reproduces "
                    "experiments/latent_planning/results.json baseline arm",
        }
    except Exception as e:  # pragma: no cover - diagnostic only
        out["baseline_matches_latent_planning"] = {
            "compared": False, "error": repr(e)}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out", default="experiments/sadl_trial/results.json")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--arms", default="baseline,sadl")
    parser.add_argument("--train-episodes", type=int, default=64)
    parser.add_argument("--train-ep-len", type=int, default=32)
    parser.add_argument("--train-seed", type=int, default=12345)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--eval-ep-len", type=int, default=32)
    parser.add_argument("--eval-seed", type=int, default=54321)
    parser.add_argument("--plan-episodes", type=int, default=24)
    parser.add_argument("--plan-ep-len", type=int, default=64)
    parser.add_argument("--plan-seed", type=int, default=9000)
    parser.add_argument("--pred-samples", type=int, default=1024)
    parser.add_argument("--pred-seed", type=int, default=777)
    parser.add_argument("--sigreg-m", type=int, default=128)
    parser.add_argument("--value-sigma", type=float, default=8.0)
    parser.add_argument("--value-imagined", type=int, default=4000)
    parser.add_argument("--value-steps", type=int, default=1500)
    parser.add_argument("--value-hidden", type=int, default=64)
    parser.add_argument("--value-lr", type=float, default=1e-3)
    args = parser.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        if arm not in TRIAL_ARMS:
            raise ValueError(f"unknown arm {arm!r}; allowed: baseline, sadl")
    if arms != ["baseline", "sadl"]:
        raise ValueError("pre-registered trial requires exactly "
                         "'baseline,sadl' arms in this order")

    print(f"collecting training data: {args.train_episodes} x "
          f"{args.train_ep_len} (seed {args.train_seed})", flush=True)
    train_data = collect_episodes(
        args.train_episodes, args.train_ep_len, seed=args.train_seed)
    heldout = collect_episodes(
        args.eval_episodes, args.eval_ep_len, seed=args.eval_seed)

    result = {
        "experiment": "pre-registered minimal SADL trial: baseline vs SADL",
        "pre_registration_file": "experiments/sadl_trial/preregistration.md",
        "pre_registration": {
            "arms": {a: TRIAL_ARMS[a] for a in arms},
            "primary_metrics": PRIMARY_METRICS,
            "stable_improvement_criterion": {
                "strictly_improved_seeds_min": 8,
                "mean_difference_positive": True,
                "exact_one_sided_sign_flip_p_below": 0.05,
                "overall_pass": "pred_norm_mse OR "
                                "(latent_value_cem_pellets_per_episode AND "
                                "mean >= 0.75)",
            },
            "secondary_diagnostics_only": [
                "pred_mse_1step (raw, scale-dependent; not gating)",
                "copy_latent_mse_1step",
                "h/z effective rank and SADL q/k/bridge activity",
                "predictor action-to-state variance ratio and action-explained "
                "variance fraction",
                "value head correlations",
                "planning mean_distance_px and action histogram",
            ],
        },
        "config": {
            "steps": args.steps,
            "batch": args.batch,
            "lr": 3e-4,
            "optimizer": "Adam (train.py default)",
            "seeds": seeds,
            "sigreg_m": args.sigreg_m,
            "rollout_steps": 0,
            "architecture": "TinyJEPA default (enc 1024-128-64-32, "
                            "pred 37-64-32)",
            "train_data": {
                "episodes": args.train_episodes,
                "ep_len": args.train_ep_len,
                "seed": args.train_seed,
                "transitions": int(train_data["actions"].size),
            },
            "heldout_data": {
                "episodes": args.eval_episodes,
                "ep_len": args.eval_ep_len,
                "seed": args.eval_seed,
            },
            "planning": {
                "episodes": args.plan_episodes,
                "ep_len": args.plan_ep_len,
                "plan_seed": args.plan_seed,
                "seed_formula": "(plan_seed*100003 + ep*1009 + step) % "
                                "(2^31-1)",
                "planner": "latent_value_cem",
                "horizon": 4,
                "n_samples": 64,
                "n_elite": 16,
                "n_iters": 3,
                "candidate_rollouts_per_decision": 64 * 3,
                "action_budget": args.plan_episodes * args.plan_ep_len,
                "uses_forbidden_shortcuts": False,
                "strict_view": "encode + nets['pred'] only",
            },
            "value_head": {
                "target": "proximity exp(-||pellet-agent||^2/(2*sigma^2)) "
                          "from TRAINING labels only",
                "sigma": args.value_sigma,
                "imagined_latents": args.value_imagined,
                "max_rollout": 5,
                "fit_steps": args.value_steps,
                "hidden": args.value_hidden,
                "lr": args.value_lr,
                "seed": 0,
            },
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "git_commit": _git_commit(),
            "git_dirty_note": "working tree contains this task's uncommitted "
                              "changes; frozen pre-change snapshot is in "
                              "experiments/sadl_trial/baseline_freeze/",
        },
        "arms": {},
    }

    for arm in arms:
        kwargs = TRIAL_ARMS[arm]
        print(f"=== arm {arm}: {kwargs} ===", flush=True)
        runs = []
        for seed in seeds:
            t0 = time.time()
            hist = []
            model = train_on_data(
                train_data["frames"], train_data["actions"],
                train_data["shaped"],
                pellet_xy=train_data["pellet"],
                agent_xy=train_data["agentxy"],
                steps=args.steps, batch=args.batch, seed=seed,
                log_every=0, sigreg_m=args.sigreg_m,
                history=hist, **kwargs)
            t_train = time.time() - t0

            t1 = time.time()
            value_head, v_info = lpe.build_latent_value(
                model, train_data, sigma=args.value_sigma,
                n_imagined=args.value_imagined, steps=args.value_steps,
                batch=args.batch, lr=args.value_lr, seed=0,
                hidden=args.value_hidden)
            t_value = time.time() - t1

            diag = lpe.latent_geometry_diagnostics(
                model, train_data, heldout, value_head,
                pred_samples=args.pred_samples, pred_seed=args.pred_seed,
                sigma=args.value_sigma)
            rep = _representation_diagnostics(
                model, heldout, args.pred_samples, args.pred_seed)
            pred_mse = float(diag["pred_mse_1step"])
            copy_mse = float(diag["copy_latent_mse_1step"])
            pred_norm = float(pred_mse / copy_mse)

            t2 = time.time()
            plan = _evaluate_planning(
                model, value_head, args.plan_episodes, args.plan_ep_len,
                args.plan_seed)
            t_plan = time.time() - t2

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
                f"value={t_value:.1f}s plan={t_plan:.1f}s "
                f"pred_norm={pred_norm:.3f} "
                f"latentV={metrics['latent_value_cem_pellets_per_episode']:.3f} "
                f"actvar={diag['predictor_action_to_state_variance_ratio']:.4f} "
                f"z_erank={rep['z_effective_rank']:.2f} "
                f"pred_br={rep['pred_bridge_active']:.2f}",
                flush=True)
            runs.append({
                "seed": seed,
                "train_seconds": t_train,
                "value_head_seconds": t_value,
                "plan_seconds": t_plan,
                "value_head_train": v_info,
                "diagnostics": diag,
                "representation_diagnostics": rep,
                "metrics": metrics,
                "per_episode_pellets": plan["per_episode_pellets"],
                "mean_distance_per_episode":
                    plan["mean_distance_per_episode"],
                "action_histogram": plan["action_histogram"],
                "train_history_summary": _summarize_history(hist),
            })
        result["arms"][arm] = {
            "config": {"train_kwargs": kwargs},
            "runs": runs,
            "summary": _summary_numeric(runs),
        }

    # ---- pre-registered paired gates -------------------------------------
    base_runs = result["arms"]["baseline"]["runs"]
    sadl_runs = result["arms"]["sadl"]["runs"]
    if [r["seed"] for r in base_runs] != [r["seed"] for r in sadl_runs]:
        raise RuntimeError("paired seeds do not align")
    pred_base = [r["metrics"]["pred_norm_mse"] for r in base_runs]
    pred_sadl = [r["metrics"]["pred_norm_mse"] for r in sadl_runs]
    plan_base = [r["metrics"]["latent_value_cem_pellets_per_episode"]
                 for r in base_runs]
    plan_sadl = [r["metrics"]["latent_value_cem_pellets_per_episode"]
                 for r in sadl_runs]

    pred_gate = paired_gate(pred_base, pred_sadl, higher_is_better=False)
    plan_gate = paired_gate(plan_base, plan_sadl, higher_is_better=True)
    plan_mean_sadl = float(np.mean(plan_sadl))
    floor = float(PRIMARY_METRICS[
        "latent_value_cem_pellets_per_episode"]["validity_floor"])
    plan_floor_pass = bool(plan_mean_sadl >= floor)
    prediction_pass = bool(pred_gate["stable_improvement"])
    planning_pass = bool(plan_gate["stable_improvement"] and plan_floor_pass)
    overall_pass = bool(prediction_pass or planning_pass)

    result["paired_tests"] = {
        "pred_norm_mse": pred_gate,
        "latent_value_cem_pellets_per_episode": {
            **plan_gate,
            "sadl_mean_pellets_per_episode": plan_mean_sadl,
            "validity_floor": floor,
            "validity_floor_pass": plan_floor_pass,
            "pass_including_floor": planning_pass,
        },
    }
    result["decision"] = {
        "prediction_primary_pass": prediction_pass,
        "planning_primary_pass": planning_pass,
        "overall_pass": overall_pass,
        "verdict": "PASS" if overall_pass else "FAIL",
        "basis": (
            "at least one pre-registered primary metric (pred_norm_mse or "
            "latent_value_cem pellets/episode with validity floor) showed "
            "stable improvement over 10 paired seeds"
            if overall_pass else
            "neither pre-registered primary metric met the stable-improvement "
            "criterion over 10 paired seeds"
        ),
    }

    # ---- read-only historical consistency & integrity checks --------------
    result["consistency_check"] = _historical_consistency(result)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {args.out}")

    print("\n=== summary (mean +/- std over seeds) ===")
    for arm in arms:
        print(f"[{arm}]")
        summ = result["arms"][arm]["summary"]
        for key in ("pred_mse_1step", "copy_latent_mse_1step",
                    "pred_norm_mse",
                    "latent_value_cem_pellets_per_episode",
                    "latent_value_cem_mean_distance_px",
                    "z_effective_rank", "pred_z_effective_rank"):
            if key in summ:
                m = summ[key]
                print(f"  {key:40s} {m['mean']:.4f} +/- {m['std']:.4f}")
    print("\npred gate:", json.dumps(
        {k: result["paired_tests"]["pred_norm_mse"][k]
         for k in ("improved_seeds", "worsened_seeds", "tied_seeds",
                   "mean_difference_improvement",
                   "exact_one_sided_sign_flip_p", "stable_improvement")}))
    print("plan gate:", json.dumps(
        {k: result["paired_tests"][
            "latent_value_cem_pellets_per_episode"][k]
         for k in ("improved_seeds", "worsened_seeds", "tied_seeds",
                   "mean_difference_improvement",
                   "exact_one_sided_sign_flip_p", "stable_improvement",
                   "sadl_mean_pellets_per_episode", "validity_floor_pass",
                   "pass_including_floor")}))
    print("decision:", result["decision"])
    print("consistency:", result["consistency_check"])


if __name__ == "__main__":
    main()
