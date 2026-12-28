"""Pre-registered v2 SADL trial: baseline vs residual vs sadl_residual.

Three fixed arms (see experiments/sadl_trial_v2/preregistration.md):
  * baseline:      original TinyJEPA / train_on_data default path
  * residual:      pred_residual=True (architecture-only control)
  * sadl_residual: pred_residual=True + SADL at the predictor action-residual
                   channel (H_pred, delta) with NormalizedSIGReg demand
                   (lambda_D=0.03, lambda_S=0.01, ridge=1e-3, snr=9.0,
                    alpha=0.5, eps=1e-6; site="residual")

Primary pre-registered metrics (unchanged from the previous trial):
  * pred_norm_mse (lower is better): pred_mse_1step / copy_latent_mse_1step
    on the fixed held-out 1024 transitions (pred_seed=777)
  * latent_value_cem_pellets_per_episode (higher is better), with validity
    floor mean >= 0.75 (2 x fixed random reference 0.375)

Two paired gates:
  * Gate A (pipeline): baseline vs sadl_residual
  * Gate B (SADL incremental attribution): residual vs sadl_residual
  * Descriptive only: baseline vs residual

The script reuses the established evaluation functions from
examples/latent_planning_eval.py and writes only to --out (default
experiments/sadl_trial_v2/results.json).  Historical result files are never
modified; their sha256 is checked read-only.

Run (pure numpy)::

    python examples/sadl_v2_compare.py --out experiments/sadl_trial_v2/results.json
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
from tiny_jepa import SADLRegularizer, TinyJEPA  # noqa: E402
from tiny_jepa._orby import collect_episodes  # noqa: E402
from tiny_jepa.planning_latent import plan_latent_cem  # noqa: E402
from tiny_jepa.sigreg import NormalizedSIGReg, SIGReg  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

TRIAL_ARMS = {
    "baseline": {},
    "residual": {"pred_residual": True},
    "sadl_residual": {
        "pred_residual": True,
        "pred_sigreg_weight": 0.03,
        "pred_sadl_weight": 0.01,
        "pred_sadl_site": "residual",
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
    "experiments/sadl_trial/results.json":
        "fc167d39781b9311afc690874389dad7093b39179948588f9dbdb581eb8e0750",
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
    "pred_z_effective_rank", "pred_h_effective_rank",
    "action_aux", "action_aux_acc",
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
        "per_seed_diffs_positive_is_improvement": diffs.tolist(),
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
    keys = sorted({k for r in runs if "metrics" in r
                   for k, v in r["metrics"].items()
                   if isinstance(v, (int, float))
                   and not isinstance(v, bool)})
    out = {}
    for key in keys:
        vals = [r["metrics"][key] for r in runs
                if "metrics" in r and key in r["metrics"]]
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


def _cost_summary(runs):
    keys = ("train_seconds", "value_head_seconds", "diagnostics_seconds",
            "plan_seconds", "total_seconds")
    out = {}
    for key in keys:
        vals = [float(r[key]) for r in runs if key in r]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        out[key] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "sum": float(arr.sum()),
            "n": int(arr.size),
        }
    return out


def _param_count(model):
    total = 0
    for name in ("enc", "pred", "reward", "dec", "pellet", "agenth"):
        for p, _ in model.nets[name].params_and_grads():
            total += int(p.size)
    return total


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

    # Predictor channel diagnostics on the same fixed held-out transitions
    # used by latent_geometry_diagnostics.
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

    if getattr(model, "pred_residual", False):
        hp2, delta, zpred = model.predict_with_residual_batch(zt, fa)
        out["residual_latent_rms"] = float(
            np.sqrt(np.mean(zt.astype(np.float64) ** 2)))
        out["residual_rms"] = float(
            np.sqrt(np.mean(delta.astype(np.float64) ** 2)))
        cos = np.sum(delta * zt, axis=1) / (
            np.linalg.norm(delta, axis=1) * np.linalg.norm(zt, axis=1)
            + 1e-9)
        out["residual_latent_cosine"] = float(np.mean(cos))
        norm_reg = NormalizedSIGReg(model.latent_dim, m=128, seed=0)
        res_sadl = SADLRegularizer(
            norm_reg, ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6)
        rloss, rdiag = res_sadl.loss(hp2, delta)
        out["residual_norm_sigreg_loss"] = float(norm_reg.loss(delta))
        out["residual_sadl_loss"] = float(rloss)
        out["residual_bridge_active"] = float(rdiag["bridge_active"])
        out["residual_delta_effective_rank"] = float(rdiag["z_effective_rank"])
        out["residual_h_effective_rank"] = float(rdiag["h_effective_rank"])
        out["residual_q"] = float(rdiag["q"])
        out["residual_k"] = float(rdiag["k"])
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
    out = {"file_hashes": {}, "baseline_matches_latent_planning": {},
           "baseline_matches_sadl_trial": {}}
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

    def _compare(hist_rel, arm_name, metric_map):
        """Compare this run's baseline arm to a frozen baseline arm."""
        hist_path = os.path.join(ROOT, hist_rel)
        if not os.path.exists(hist_path) or "baseline" not in result["arms"]:
            return {"compared": False, "note": "historical results missing"}
        try:
            with open(hist_path, "r", encoding="utf-8") as f:
                hist = json.load(f)
            h_runs = {int(r["seed"]): r
                      for r in hist.get("arms", {}).get(
                          arm_name, {}).get("runs", [])}
            matched = 0
            max_diff = 0.0
            max_ep = 0.0
            for run in result["arms"]["baseline"]["runs"]:
                seed = int(run["seed"])
                h = h_runs.get(seed)
                if h is None or "metrics" not in run:
                    continue
                matched += 1
                for new_key, old_getter in metric_map.items():
                    old_val = old_getter(h)
                    max_diff = max(
                        max_diff,
                        abs(run["metrics"][new_key] - old_val))
                a = np.asarray(run.get("per_episode_pellets", []), dtype=float)
                b = np.asarray(
                    old_getter_per_episode(h), dtype=float)
                if a.shape == b.shape and a.size:
                    max_ep = max(max_ep, float(np.max(np.abs(a - b))))
            return {
                "compared": matched > 0,
                "matched_seeds": matched,
                "max_abs_metric_diff": max_diff,
                "max_abs_per_episode_pellets_diff": max_ep,
                "exact_match": bool(
                    matched > 0 and max_diff == 0.0 and max_ep == 0.0),
                "note": "read-only check that baseline reproduces frozen run",
            }
        except Exception as e:  # pragma: no cover - diagnostic only
            return {"compared": False, "error": repr(e)}

    def old_getter_per_episode(h):
        if "per_episode_pellets" in h and isinstance(
                h["per_episode_pellets"], list):
            return h["per_episode_pellets"]
        return h["per_episode_pellets"]["latent_value_cem"]

    lp_map = {
        "pred_mse_1step": lambda h: h["diagnostics"]["pred_mse_1step"],
        "copy_latent_mse_1step": lambda h: h["diagnostics"][
            "copy_latent_mse_1step"],
        "latent_value_cem_pellets_per_episode": lambda h: h["metrics"][
            "latent_value_cem"]["pellets_per_episode"],
    }
    out["baseline_matches_latent_planning"] = _compare(
        "experiments/latent_planning/results.json", "baseline", lp_map)
    st_map = {
        "pred_mse_1step": lambda h: h["metrics"]["pred_mse_1step"],
        "copy_latent_mse_1step": lambda h: h["metrics"][
            "copy_latent_mse_1step"],
        "latent_value_cem_pellets_per_episode": lambda h: h["metrics"][
            "latent_value_cem_pellets_per_episode"],
    }
    out["baseline_matches_sadl_trial"] = _compare(
        "experiments/sadl_trial/results.json", "baseline", st_map)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out", default="experiments/sadl_trial_v2/results.json")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--arms", default="baseline,residual,sadl_residual")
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
    parser.add_argument("--max-seconds", type=float, default=2400.0)
    args = parser.parse_args(argv)

    if os.path.exists(args.out) and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite existing {args.out} without --overwrite")

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        if arm not in TRIAL_ARMS:
            raise ValueError(
                f"unknown arm {arm!r}; allowed: baseline, residual, "
                "sadl_residual")
    if arms != ["baseline", "residual", "sadl_residual"]:
        raise ValueError(
            "pre-registered trial requires exactly "
            "'baseline,residual,sadl_residual' arms in this order")

    print(f"collecting training data: {args.train_episodes} x "
          f"{args.train_ep_len} (seed {args.train_seed})", flush=True)
    train_data = collect_episodes(
        args.train_episodes, args.train_ep_len, seed=args.train_seed)
    heldout = collect_episodes(
        args.eval_episodes, args.eval_ep_len, seed=args.eval_seed)

    prereg_rel = "experiments/sadl_trial_v2/preregistration.md"
    screen_rel = "experiments/sadl_trial_v2/screening.json"
    prereg_path = os.path.join(ROOT, prereg_rel)
    screen_path = os.path.join(ROOT, screen_rel)

    result = {
        "experiment": "pre-registered v2 SADL trial: baseline vs residual vs "
                      "sadl_residual",
        "pre_registration_file": prereg_rel,
        "pre_registration_sha256": (
            _sha256(prereg_path) if os.path.exists(prereg_path) else None),
        "screening_file": screen_rel,
        "screening_sha256": (
            _sha256(screen_path) if os.path.exists(screen_path) else None),
        "pre_registration": {
            "arms": {a: TRIAL_ARMS[a] for a in arms},
            "primary_metrics": PRIMARY_METRICS,
            "stable_improvement_criterion": {
                "strictly_improved_seeds_min": 8,
                "mean_difference_positive": True,
                "exact_one_sided_sign_flip_p_below": 0.05,
            },
            "paired_gates": {
                "gate_A_pipeline_baseline_vs_sadl_residual":
                    "pred_norm_mse OR (latent_value_cem_pellets_per_episode "
                    "AND sadl_residual mean >= 0.75)",
                "gate_B_sadl_incremental_residual_vs_sadl_residual":
                    "pred_norm_mse OR (latent_value_cem_pellets_per_episode "
                    "AND sadl_residual mean >= 0.75)",
                "descriptive_baseline_vs_residual": "not gating",
                "verdict_rule":
                    "PASS requires gate_B; ARCHITECTURE_ONLY if gate_A only; "
                    "FAIL otherwise",
            },
            "secondary_diagnostics_only": [
                "pred_mse_1step (raw, scale-dependent)",
                "copy_latent_mse_1step",
                "action_explained_latent_variance_fraction",
                "predictor_action_to_state_variance_ratio",
                "value_real_corr and value_imag1_corr",
                "encoder/predictor/residual effective rank and bridge activity",
                "residual channel rms, cosine, normalized SIGReg/SADL loss",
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
                            "pred 37-64-32); residual arms add an additive "
                            "skip z + delta (no new parameters)",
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
        },
        "budget": {
            "max_seconds": args.max_seconds,
            "exceeded": False,
            "completed_runs": 0,
            "planned_runs": len(arms) * len(seeds),
        },
        "arms": {},
    }

    t_start = time.time()
    incomplete = False
    for arm in arms:
        kwargs = TRIAL_ARMS[arm]
        print(f"=== arm {arm}: {kwargs} ===", flush=True)
        runs = []
        for seed in seeds:
            if time.time() - t_start > args.max_seconds:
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
                    steps=args.steps, batch=args.batch, seed=seed,
                    log_every=0, sigreg_m=args.sigreg_m,
                    history=hist, **kwargs)
            except Exception as e:
                print(f"  seed {seed}: training error {e!r}", flush=True)
                runs.append({"seed": seed, "error": repr(e)})
                incomplete = True
                break
            t_train = time.time() - t0
            params = _param_count(model)

            t1 = time.time()
            value_head, v_info = lpe.build_latent_value(
                model, train_data, sigma=args.value_sigma,
                n_imagined=args.value_imagined, steps=args.value_steps,
                batch=args.batch, lr=args.value_lr, seed=0,
                hidden=args.value_hidden)
            t_value = time.time() - t1

            t2 = time.time()
            diag = lpe.latent_geometry_diagnostics(
                model, train_data, heldout, value_head,
                pred_samples=args.pred_samples, pred_seed=args.pred_seed,
                sigma=args.value_sigma)
            rep = _representation_diagnostics(
                model, heldout, args.pred_samples, args.pred_seed)
            t_diag = time.time() - t2
            pred_mse = float(diag["pred_mse_1step"])
            copy_mse = float(diag["copy_latent_mse_1step"])
            pred_norm = float(pred_mse / copy_mse)

            t3 = time.time()
            plan = _evaluate_planning(
                model, value_head, args.plan_episodes, args.plan_ep_len,
                args.plan_seed)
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
                "train_history_summary": _summarize_history(hist),
            })
            result["budget"]["completed_runs"] += 1
        result["arms"][arm] = {
            "config": {"train_kwargs": kwargs},
            "runs": runs,
            "summary": _summary_numeric(runs),
            "cost_summary": _cost_summary(runs),
        }

    complete = (
        not incomplete
        and all([r.get("seed") for r in result["arms"][a]["runs"]] == seeds
                and all("metrics" in r for r in result["arms"][a]["runs"])
                for a in arms)
    )
    result["budget"]["complete"] = bool(complete)
    result["budget"]["wall_seconds"] = time.time() - t_start

    if not complete:
        result["decision"] = {
            "verdict": "INCOMPLETE",
            "basis": "run budget exceeded or a seed errored; no gating "
                     "decision is made from partial results",
        }
    else:
        base_runs = result["arms"]["baseline"]["runs"]
        resid_runs = result["arms"]["residual"]["runs"]
        sadl_runs = result["arms"]["sadl_residual"]["runs"]
        for arm_runs in (base_runs, resid_runs, sadl_runs):
            if [r["seed"] for r in arm_runs] != seeds:
                raise RuntimeError("paired seeds do not align")

        def _vals(runs, key):
            return [r["metrics"][key] for r in runs]

        floor = float(PRIMARY_METRICS[
            "latent_value_cem_pellets_per_episode"]["validity_floor"])
        sadl_plan_mean = float(np.mean(_vals(
            sadl_runs, "latent_value_cem_pellets_per_episode")))
        floor_pass = bool(sadl_plan_mean >= floor)

        def _gates(comp_runs, label):
            pg = paired_gate(
                _vals(comp_runs, "pred_norm_mse"),
                _vals(sadl_runs, "pred_norm_mse"),
                higher_is_better=False)
            lg = paired_gate(
                _vals(comp_runs, "latent_value_cem_pellets_per_episode"),
                _vals(sadl_runs, "latent_value_cem_pellets_per_episode"),
                higher_is_better=True)
            pred_pass = bool(pg["stable_improvement"])
            plan_pass = bool(lg["stable_improvement"] and floor_pass)
            return {
                "comparison": label,
                "pred_norm_mse": pg,
                "latent_value_cem_pellets_per_episode": {
                    **lg,
                    "sadl_residual_mean_pellets_per_episode": sadl_plan_mean,
                    "validity_floor": floor,
                    "validity_floor_pass": floor_pass,
                    "pass_including_floor": plan_pass,
                },
                "prediction_pass": pred_pass,
                "planning_pass": plan_pass,
                "any_primary_pass": bool(pred_pass or plan_pass),
            }

        gate_a = _gates(base_runs, "baseline_vs_sadl_residual")
        gate_b = _gates(resid_runs, "residual_vs_sadl_residual")
        desc = {
            "comparison": "baseline_vs_residual",
            **paired_gate(
                _vals(base_runs, "pred_norm_mse"),
                _vals(resid_runs, "pred_norm_mse"),
                higher_is_better=False),
        }
        # Descriptive comparison of raw baseline vs residual values too.
        desc_planning = paired_gate(
            _vals(base_runs, "latent_value_cem_pellets_per_episode"),
            _vals(resid_runs, "latent_value_cem_pellets_per_episode"),
            higher_is_better=True)
        result["paired_tests"] = {
            "gate_A_pipeline": gate_a,
            "gate_B_sadl_incremental": gate_b,
            "descriptive_baseline_vs_residual": {
                "pred_norm_mse": desc,
                "latent_value_cem_pellets_per_episode": desc_planning,
            },
        }
        pipeline_pass = gate_a["any_primary_pass"]
        sadl_incremental_pass = gate_b["any_primary_pass"]
        if sadl_incremental_pass:
            verdict = "PASS"
            basis = ("residual vs sadl_residual passed at least one "
                     "pre-registered primary metric gate (SADL incremental "
                     "effect at the residual channel)")
        elif pipeline_pass:
            verdict = "ARCHITECTURE_ONLY"
            basis = ("baseline vs sadl_residual passed at least one primary "
                     "gate, but residual vs sadl_residual did not; the gain "
                     "is attributable to the residual architecture, not SADL")
        else:
            verdict = "FAIL"
            basis = ("neither baseline vs sadl_residual nor residual vs "
                     "sadl_residual met the stable-improvement criterion")
        result["decision"] = {
            "gate_A_pipeline_pass": bool(pipeline_pass),
            "gate_B_sadl_incremental_pass": bool(sadl_incremental_pass),
            "verdict": verdict,
            "basis": basis,
        }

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
                    "action_explained_latent_variance_fraction",
                    "predictor_action_to_state_variance_ratio",
                    "value_real_corr", "value_imag1_corr",
                    "z_effective_rank", "pred_z_effective_rank"):
            if key in summ:
                m = summ[key]
                print(f"  {key:44s} {m['mean']:.4f} +/- {m['std']:.4f}")
    if complete:
        print("\ngate A (baseline vs sadl_residual):", json.dumps(
            {k: result["paired_tests"]["gate_A_pipeline"][
                "pred_norm_mse"][k]
             for k in ("improved_seeds", "worsened_seeds", "tied_seeds",
                       "mean_difference_improvement",
                       "exact_one_sided_sign_flip_p",
                       "stable_improvement")}))
        print("gate A planning:", json.dumps(
            {k: result["paired_tests"]["gate_A_pipeline"][
                "latent_value_cem_pellets_per_episode"][k]
             for k in ("improved_seeds", "worsened_seeds", "tied_seeds",
                       "mean_difference_improvement",
                       "exact_one_sided_sign_flip_p",
                       "stable_improvement",
                       "sadl_residual_mean_pellets_per_episode",
                       "validity_floor_pass", "pass_including_floor")}))
        print("gate B (residual vs sadl_residual):", json.dumps(
            {k: result["paired_tests"]["gate_B_sadl_incremental"][
                "pred_norm_mse"][k]
             for k in ("improved_seeds", "worsened_seeds", "tied_seeds",
                       "mean_difference_improvement",
                       "exact_one_sided_sign_flip_p",
                       "stable_improvement")}))
        print("gate B planning:", json.dumps(
            {k: result["paired_tests"]["gate_B_sadl_incremental"][
                "latent_value_cem_pellets_per_episode"][k]
             for k in ("improved_seeds", "worsened_seeds", "tied_seeds",
                       "mean_difference_improvement",
                       "exact_one_sided_sign_flip_p",
                       "stable_improvement",
                       "sadl_residual_mean_pellets_per_episode",
                       "validity_floor_pass", "pass_including_floor")}))
    print("decision:", result["decision"])
    print("consistency:", result["consistency_check"])


if __name__ == "__main__":
    main()
