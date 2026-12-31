"""Long-budget PPO control experiment on the formal JEPA checkpoints.

Reads the pre-registered formal JEPA results, loads the same CNN encoder
trunks H, and runs a reference-scale PPO budget (default 1,000,000 environment
steps) with the Torch/GPU backend.  The output directory is self-contained:
``results.json`` has the same schema consumed by
``examples/jepa_ppo_staged_analysis.py`` (JEPA entries copied as reference,
new PPO entries in ``policy``).
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tiny_jepa import TinyJEPA  # noqa: E402
from tiny_jepa.cnn import CNNEncoderBackbone  # noqa: E402
from tiny_jepa.ppo import encoder_from_world_model  # noqa: E402
from tiny_jepa.ppo_torch import train_ppo_torch  # noqa: E402
from tiny_jepa.staged import to_jsonable  # noqa: E402

ARM_ORDER = ("sadl_off", "sadl_on")
MODE_ORDER = ("scratch", "frozen", "finetune")


def _utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT,
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False,
                   allow_nan=False) + "\n", encoding="utf-8")


def _ppo_kwargs(ppo_cfg):
    allowed = set(inspect.signature(train_ppo_torch).parameters)
    unknown = sorted(set(ppo_cfg) - allowed)
    if unknown:
        raise ValueError("unknown ppo config keys: " + ", ".join(unknown))
    out = dict(ppo_cfg)
    for key in ("seed", "history", "log_fn", "encoder_lr", "freeze_encoder",
                "device"):
        out.pop(key, None)
    return out


def _load_backbone(job):
    ppo_cfg = job["ppo_cfg"]
    seed = int(job["seed"])
    policy_seed = seed + int(job.get("ppo_seed_offset", 0))
    mode = job["mode"]
    if mode == "scratch":
        encoder = CNNEncoderBackbone(
            encoder_dim=int(job["encoder_dim"]),
            seed=policy_seed + 100003)
        return encoder, None, False
    model = TinyJEPA.load(str(job["checkpoint"]))
    encoder = encoder_from_world_model(model)
    return (encoder, job["encoder_source"],
            bool(mode == "frozen"))


def _run_job(job):
    torch.set_num_threads(1)
    out_dir = Path(job["out_dir"])
    seed = int(job["seed"])
    mode = job["mode"]
    arm = job["arm"]
    policy_seed = seed + int(job.get("ppo_seed_offset", 0))
    if mode == "scratch":
        run_dir = out_dir / "ppo" / "scratch" / f"seed_{seed}"
    else:
        run_dir = out_dir / "ppo" / mode / arm / f"seed_{seed}"
    encoder, encoder_source, freeze = _load_backbone(job)
    encoder_lr = (None if mode == "scratch"
                  else float(job["ppo_cfg"].get("encoder_lr", 1e-4)))
    history = {}
    t0 = time.time()
    out = train_ppo_torch(
        encoder, seed=policy_seed, history=history,
        freeze_encoder=freeze, encoder_lr=encoder_lr,
        device=job.get("device", "cuda"), log_fn=None,
        **_ppo_kwargs(job["ppo_cfg"]))
    elapsed = time.time() - t0
    entry = {
        "mode": mode,
        "arm": arm,
        "seed": seed,
        "encoder_source": encoder_source,
        "encoder_trainable": bool(
            out["actor_critic"].encoder_trainable),
        "freeze_encoder": bool(mode == "frozen"),
        "final_eval": out["final_eval"],
        "history": history,
        "ppo_config": history.get("config", {}),
        "n_updates": int(out["n_updates"]),
        "global_steps": int(out["global_steps"]),
        "wall_time_sec": float(out.get("wall_time_sec", elapsed)),
        "backend": "torch",
        "device": str(job.get("device", "cuda")),
    }
    _write_json(run_dir / "run.json", entry)
    return entry


def _build_jobs(cfg, jepa_dir, jepa_entries, out_dir):
    by_key = {
        (e["arm"], int(e["seed"])): e for e in jepa_entries}
    seeds = [int(s) for s in cfg["seeds"]]
    jobs = []
    for seed in seeds:
        jobs.append({
            "seed": seed, "mode": "scratch", "arm": None,
            "checkpoint": None, "encoder_source": None,
            "out_dir": str(out_dir), "ppo_cfg": cfg["ppo"],
            "encoder_dim": int(cfg["jepa"]["encoder_dim"]),
            "ppo_seed_offset": int(cfg.get("ppo_seed_offset", 0)),
            "device": cfg.get("device", "cuda"),
        })
        for arm in ARM_ORDER:
            jepa_entry = by_key.get((arm, seed))
            if jepa_entry is None:
                raise ValueError(f"missing JEPA entry for {arm}/{seed}")
            checkpoint = jepa_dir / jepa_entry["checkpoint"]
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            for mode in ("frozen", "finetune"):
                jobs.append({
                    "seed": seed, "mode": mode, "arm": arm,
                    "checkpoint": str(checkpoint),
                    "encoder_source": jepa_entry["checkpoint"],
                    "out_dir": str(out_dir), "ppo_cfg": cfg["ppo"],
                    "encoder_dim": int(cfg["jepa"]["encoder_dim"]),
                    "ppo_seed_offset": int(cfg.get("ppo_seed_offset", 0)),
                    "device": cfg.get("device", "cuda"),
                })
    return jobs


def _result_path(out_dir, seed, mode, arm):
    if mode == "scratch":
        return (Path(out_dir) / "ppo" / "scratch" / f"seed_{seed}" /
                "run.json")
    return (Path(out_dir) / "ppo" / mode / arm / f"seed_{seed}" /
            "run.json")


def run_formal_ppo(jepa_dir, out_dir, ppo_overrides, seeds=None,
                   overwrite=False, jobs=1, log_fn=print):
    jepa_dir = Path(jepa_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    formal = _read_json(jepa_dir / "results.json")
    cfg = copy.deepcopy(formal["config"])
    if seeds is not None:
        cfg["seeds"] = [int(s) for s in seeds]
    cfg["ppo"] = copy.deepcopy(ppo_overrides)
    cfg["ppo_seed_offset"] = int(cfg.get("ppo_seed_offset", 0))
    cfg["device"] = ppo_overrides.get("device", "cuda")
    all_jobs = _build_jobs(cfg, jepa_dir, formal["jepa"], out_dir)
    existing = {
        (e["mode"], e["arm"], int(e["seed"])): e
        for e in (_read_json(out_dir / "results.json").get("policy", [])
                  if (out_dir / "results.json").is_file() else [])}
    pending = []
    for job in all_jobs:
        key = (job["mode"], job["arm"], job["seed"])
        path = _result_path(out_dir, job["seed"], job["mode"], job["arm"])
        if not overwrite and path.is_file():
            entry = _read_json(path)
            existing[key] = entry
            if log_fn is not None:
                log_fn(f"[ppo-full] reuse {job['mode']} "
                       f"arm={job['arm']} seed={job['seed']}")
        else:
            pending.append(job)
    for job in pending:
        if log_fn is not None:
            log_fn(f"[ppo-full] train {job['mode']} arm={job['arm']} "
                   f"seed={job['seed']} steps={cfg['ppo'].get('steps')}")
    if pending:
        if int(jobs) > 1 and len(pending) > 1:
            with ProcessPoolExecutor(
                    max_workers=min(int(jobs), len(pending))) as pool:
                futures = {pool.submit(_run_job, job): job for job in pending}
                for future in as_completed(futures):
                    job = futures[future]
                    entry = future.result()
                    existing[(job["mode"], job["arm"], job["seed"])] = entry
                    if log_fn is not None:
                        log_fn(
                            f"[ppo-full] done {job['mode']} arm={job['arm']} "
                            f"seed={job['seed']} "
                            f"success={entry['final_eval']['success_rate']:.3f} "
                            f"apples={entry['final_eval']['apples_eaten']:.2f}")
        else:
            for job in pending:
                entry = _run_job(job)
                existing[(job["mode"], job["arm"], job["seed"])] = entry
                if log_fn is not None:
                    log_fn(
                        f"[ppo-full] done {job['mode']} arm={job['arm']} "
                        f"seed={job['seed']} "
                        f"success={entry['final_eval']['success_rate']:.3f} "
                        f"apples={entry['final_eval']['apples_eaten']:.2f}")
    mode_order = {name: i for i, name in enumerate(MODE_ORDER)}
    arm_order = {None: -1, "sadl_off": 0, "sadl_on": 1}
    policy = sorted(
        existing.values(),
        key=lambda e: (int(e["seed"]), mode_order[e["mode"]],
                       arm_order.get(e["arm"], 99)))
    results = {
        "schema_version": 1,
        "protocol": {
            **copy.deepcopy(formal.get("protocol", {})),
            "control_backend": "torch",
            "control_budget_note": (
                "Long-budget control experiment on the formal JEPA "
                "checkpoints; JEPA entries copied from the formal run."),
        },
        "config": cfg,
        "data_stats": formal.get("data_stats", {}),
        "jepa": formal["jepa"],
        "policy": policy,
        "jepa_source": str(jepa_dir),
        "git_commit": _git_commit(),
        "updated_utc": _utc_now(),
    }
    _write_json(out_dir / "config.json", cfg)
    _write_json(out_dir / "results.json", results)
    return results


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jepa-dir",
                        default="experiments/jepa_ppo_staged/formal")
    parser.add_argument("--out-dir",
                        default="experiments/jepa_ppo_staged/ppo_full")
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--steps", type=int, default=1000000)
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--rollout", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--encoder-lr", type=float, default=1e-4)
    parser.add_argument("--eval-every-updates", type=int, default=8)
    parser.add_argument("--eval-episodes", type=int, default=60)
    parser.add_argument("--curriculum", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    # Defaults match tiny_jepa.ppo.train_ppo's reference recipe.
    base_ppo = {
        "steps": args.steps, "n_envs": args.n_envs, "rollout": args.rollout,
        "epochs": args.epochs, "minibatch": args.minibatch, "lr": args.lr,
        "encoder_lr": args.encoder_lr, "gamma": 0.995, "gae_lambda": 0.95,
        "clip": 0.2, "vf_coef": 0.5, "ent_coef": 0.003, "max_grad": 0.5,
        "shaping": 0.2, "curriculum": bool(args.curriculum),
        "adaptive_curriculum": False, "curriculum_threshold": 0.8,
        "curriculum_window": 200, "curriculum_min_steps": 24576,
        "random_layouts": True, "step_penalty": 0.0, "win_bonus": 0.0,
        "max_steps": 120, "head_hidden": 128, "n_actions": 4, "grid": 8,
        "n_apples": 5, "layout_ids": None,
        "eval_every_updates": args.eval_every_updates,
        "eval_episodes": args.eval_episodes, "eval_layouts": None,
        "device": args.device,
    }
    seeds = (None if args.seeds is None
             else [int(s) for s in args.seeds.split(",") if s.strip()])
    results = run_formal_ppo(
        args.jepa_dir, args.out_dir, base_ppo, seeds=seeds,
        overwrite=args.overwrite, jobs=args.jobs, log_fn=print)
    print(f"done: {Path(args.out_dir) / 'results.json'} "
          f"({len(results['policy'])} PPO runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
