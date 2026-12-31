"""Full-budget Snake experiment for the opt-in CNN architecture.

Same architecture/evaluation protocol as ``snake_cnn_sadl_pilot.py`` but with
the full training budget (Stage 1 budget 600 steps x batch 128 by default,
no reduced 200/32 budget).  Data, held-out split, probes, value head, planners
and metric definitions come from the frozen ``snake_sadl_compare`` module.

Arms:
  * cnn_baseline:     CNN trainer defaults (JEPA MSE + reward/dec/pellet/
                      agenth + done BCE, no SIGReg, no SADL)
  * cnn_sigreg:       + sigreg_weight=0.03
  * cnn_sigreg_sadl:  + sigreg_weight=0.03 + SADL (same geometry as
                      snake_sadl_compare.ARMS["sigreg_sadl"])

This is an exploratory full-budget study (not pre-registered); it reports
descriptive numbers with paired same-seed contrasts, not significance claims.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import snake_sadl_compare as s1  # noqa: E402
import snake_cnn_sadl_pilot as pilot  # noqa: E402
from tiny_jepa import SADLRegularizer  # noqa: E402
from tiny_jepa._snake import collect_episodes  # noqa: E402
from tiny_jepa.sigreg import SIGReg  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

STAGE = "snake_cnn_full"

FULL_TRAIN_CONFIG = {
    "steps": 600,
    "batch": 128,
    "lr": 3e-4,
    "lr_warmup": 0,
    "lr_schedule": "constant",
    "reward_weight": 2.0,
    "dec_weight": 0.25,
    "variance_weight": 1.0,
    "rollout_steps": 0,
    "rollout_weight": 1.0,
    "pred_residual": True,
    "pred_target": "ema",
    "capacity": "default",
    "n_actions": s1.N_ACTIONS,
    "architecture": "cnn",
    "encoder_dim": 128,
    "action_dim": 32,
    "pred_hidden": 256,
    "jepa_loss": "mse",
    "smooth_l1_beta": 1.0,
    "done_weight": 0.5,
}

FULL_ARMS = {
    "cnn_baseline": {},
    "cnn_sigreg": {"sigreg_weight": 0.03},
    "cnn_sigreg_sadl": dict(s1.ARMS["sigreg_sadl"]),
}
ARM_ORDER = ["cnn_baseline", "cnn_sigreg", "cnn_sigreg_sadl"]
FULL_SEEDS = [501, 502, 503]

HASHED_FILES = [
    "tiny_jepa/cnn.py",
    "tiny_jepa/model.py",
    "tiny_jepa/train.py",
    "tiny_jepa/ppo.py",
    "tiny_jepa/planning_latent.py",
    "tiny_jepa/_snake.py",
    "examples/snake_sadl_compare.py",
    "examples/snake_cnn_sadl_pilot.py",
    "examples/snake_cnn_full.py",
]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def file_hashes():
    return {rel: _sha256(os.path.join(ROOT, rel)) for rel in HASHED_FILES}


def build_train_data(data_episodes=None, data_seed=None, data_greedy=None):
    cfg = dict(s1.DATA_CONFIG)
    if data_episodes is not None:
        cfg["train_episodes"] = int(data_episodes)
    if data_seed is not None:
        cfg["train_seed"] = int(data_seed)
    if data_greedy is not None:
        cfg["greedy_prob"] = float(data_greedy)
    train_data = collect_episodes(
        cfg["train_episodes"], cfg["train_ep_len"],
        seed=cfg["train_seed"], greedy_prob=cfg["greedy_prob"],
        grid=cfg["grid"], n_apples=cfg["n_apples"])
    heldout = collect_episodes(
        cfg["eval_episodes"], cfg["eval_ep_len"],
        seed=cfg["eval_seed"], greedy_prob=cfg["greedy_prob"],
        grid=cfg["grid"], n_apples=cfg["n_apples"])
    return train_data, heldout, cfg


def report_sections(steps, batch):
    out = []
    for section, metrics in pilot.REPORT_SECTIONS:
        if section.startswith("训练过程"):
            section = f"训练过程（最后一步 / {steps} 步统计，batch={batch}）"
        out.append((section, metrics))
    return out


def run_one(seed, arm, train_overrides=None, data_overrides=None):
    if arm not in FULL_ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    t0 = time.time()
    data_overrides = dict(data_overrides or {})
    train_data, heldout, data_cfg = build_train_data(**data_overrides)
    hist = []
    kwargs = dict(FULL_TRAIN_CONFIG)
    if train_overrides:
        kwargs.update(train_overrides)
    kwargs.update(FULL_ARMS[arm])
    model = train_on_data(
        train_data["frames"], train_data["actions"], train_data["shaped"],
        pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
        valid=train_data["valid"], seed=seed, history=hist,
        log_every=0, **kwargs)
    train_seconds = time.time() - t0
    pilot.enable_chunked_encoding(model)
    t1 = time.time()
    eval_reg = SADLRegularizer(SIGReg(model.latent_dim, m=128, seed=0))
    enc, _ = s1.encoder_diagnostics(model, heldout, eval_reg)
    done_diag = pilot.done_head_diagnostics(model, heldout)
    value_head, value_info = s1.build_snake_latent_value(model, train_data)
    pred = s1.prediction_diagnostics(model, train_data, heldout, value_head)
    probes = s1.linear_probes(model, train_data, heldout)
    eval_seconds = time.time() - t1
    t2 = time.time()
    planners, plan_info = s1.evaluate_all_planners_snake(model, value_head)
    plan_seconds = time.time() - t2
    metrics = {}
    metrics.update(enc)
    metrics.update(done_diag)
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
    hsum.update(pilot._extra_history_summary(hist))
    metrics["train_loss_final"] = hsum["final_loss"]
    metrics["train_pred_final"] = hsum["final_pred"]
    metrics["train_rew_final"] = hsum.get("final_rew", 0.0)
    metrics["train_dec_final"] = hsum.get("final_dec", 0.0)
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
    metrics["train_done_final"] = hsum.get("final_done", 0.0)
    metrics["train_done_acc_final"] = hsum.get("final_done_acc", 0.0)
    return {
        "seed": int(seed),
        "arm": arm,
        "train_kwargs": kwargs,
        "data_config": data_cfg,
        "train_seconds": float(train_seconds),
        "eval_seconds": float(eval_seconds),
        "plan_seconds": float(plan_seconds),
        "total_seconds": float(train_seconds + eval_seconds + plan_seconds),
        "history_summary": hsum,
        "encoder_diag": enc,
        "done_diag": done_diag,
        "prediction_diag": pred,
        "probes": probes,
        "value_head": value_info,
        "planning": planners,
        "planning_info": plan_info,
        "metrics": metrics,
    }


def _run_task(spec):
    return run_one(*spec)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


def _fmt(stat):
    if stat is None:
        return "—"
    return f"{stat['mean']:.4f} ± {stat['std']:.4f}"


def _cell(run, key):
    v = run["metrics"].get(key)
    if v is None:
        return "—"
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "nan"
        return f"{float(v):.4f}"
    return str(v)


def render_report(result):
    lines = []
    add = lines.append
    meta = result["meta"]
    tc = result["train_config"]
    add("# Snake CNN Action-Conditioned JEPA 完整预算实验报告")
    add("")
    add("> **性质说明**：本报告是探索性完整预算对照实验（非预注册），"
        f"3 个 arm × {len(result['seeds'])} 个 seed，"
        f"steps={tc['steps']}，batch={tc['batch']}，lr={tc['lr']}，"
        f"warmup={tc.get('lr_warmup', 0)}，schedule={tc.get('lr_schedule', 'constant')}，"
        f"rollout_steps={tc.get('rollout_steps', 0)}。")
    add("")
    add("## 0. 配置与可复现信息")
    add("")
    add(f"- 生成时间 (UTC): {meta['created_utc']}")
    add(f"- git HEAD: `{meta['git_commit']}`（工作区含未提交改动；"
        "以下文件 sha256 见 `results.json`）")
    add(f"- 环境: Python {meta['python']}, NumPy {meta['numpy']}, "
        f"{meta['platform']}")
    add(f"- 训练配置: `{json.dumps(result['train_config'], sort_keys=True)}`")
    add(f"- 数据配置: `{json.dumps(result['data_config'], sort_keys=True)}`；"
        f"PRED_SAMPLES={result['pred_samples']}, PRED_SEED={result['pred_seed']}；"
        f"VALUE_CONFIG `{json.dumps(result['value_config'], sort_keys=True)}`；"
        f"PLAN_CONFIG `{json.dumps(result['plan_config'], sort_keys=True)}`")
    add(f"- 参数分布（CNN, n_actions=4）: "
        + ", ".join(f"{k}={v}" for k, v in result["param_counts"].items()))
    add(f"- 数据集统计: `{json.dumps(result['data_stats'], sort_keys=True)}`")
    add("")
    add("## 1. 结果汇总（均值 ± 样本标准差，n="
        f"{len(result['seeds'])} seeds）")
    add("")
    add("方向符号：↑ 越大越好，↓ 越小越好；无符号项仅作描述。")
    add("")
    add("注：`cnn_baseline` 与 `cnn_sigreg` 不启用 SADL 模块，训练日志中的 "
        "`q`/`k`/`bridge_active`/`sadl*` 诊断字段不会被计算，按 frozen "
        "`history_summary` 约定显示为 0；评估期诊断由 frozen 诊断在所有 arm "
        "上单独计算。")
    add("")
    arm_header = "| 指标 | " + " | ".join(
        f"{arm} (mean ± std)" for arm in result["arm_order"]) + " |"
    arm_sep = "|---|" + "---|" * len(result["arm_order"])
    for section, metrics in report_sections(tc["steps"], tc["batch"]):
        add(f"### {section}")
        add("")
        add(arm_header)
        add(arm_sep)
        for key, label, direction in metrics:
            row = [f"{label}{pilot._dir_sym(direction)} (`{key}`)"]
            for arm in result["arm_order"]:
                row.append(_fmt(result["summary"][arm].get(key)))
            add("| " + " | ".join(row) + " |")
        add("")
    add("## 2. 逐种子数值（关键指标）")
    add("")
    key_metrics = [
        ("pred_norm_mse", "↓"),
        ("pred_mse_1step", "↓"),
        ("copy_latent_mse_1step", "↓"),
        ("done_bce", "↓"),
        ("done_balanced_acc", "↑"),
        ("done_recall", "↑"),
        ("planning_apples_per_episode", "↑"),
        ("planning_success_rate", "↑"),
        ("planning_death_rate", "↓"),
        ("h_effective_rank", "↑"),
        ("z_effective_rank", "↑"),
        ("bridge_active", "↑"),
        ("train_bridge_active_fraction", "↑"),
    ]
    for arm in result["arm_order"]:
        runs = sorted(result["arms"][arm]["runs"], key=lambda r: r["seed"])
        add(f"### {arm}")
        add("")
        add("| 指标 | " + " | ".join(
            f"seed {r['seed']}" for r in runs) + " | 均值 ± std |")
        add("|---|" + "---|" * (len(runs) + 1))
        for key, sym in key_metrics:
            vals = [r["metrics"].get(key) for r in runs]
            stat = result["summary"][arm].get(key)
            add(f"| {key} {sym} | "
                + " | ".join(_cell(r, key) for r in runs)
                + f" | {_fmt(stat)} |")
        add("")
    add("## 3. 描述性配对差（同 seed 配对，a − b；不做显著性检验）")
    add("")
    contrast_keys = [
        "pred_norm_mse", "pred_mse_1step", "copy_latent_mse_1step",
        "done_bce", "done_acc", "done_balanced_acc", "done_recall",
        "planning_apples_per_episode", "planning_success_rate",
        "h_effective_rank", "z_effective_rank", "bridge_active",
        "train_bridge_active_fraction", "q", "k", "sadl_gap",
    ]
    for name, contrast in result["contrasts"].items():
        add(f"### {name}（{contrast['a']} − {contrast['b']}）")
        add("")
        add("| 指标 | 逐 seed 差值 | 平均差值 | 正/负/总数 |")
        add("|---|---|---|---|")
        for key in contrast_keys:
            m = contrast["metrics"].get(key)
            if not m:
                continue
            diffs = ", ".join(f"{d:+.4f}" for d in m["diffs"])
            add(f"| {key} | {diffs} | {m['mean_diff']:+.4f} | "
                f"{m['n_positive']}/{m['n_negative']}/{m['n']} |")
        add("")
    add("## 4. 阶段解读与局限")
    add("")
    n_runs = sum(len(result["arms"][arm]["runs"]) for arm in result["arm_order"])
    add(f"- **阶段 1（能否接入）**：{n_runs} 次运行均完成训练 + held-out 评估 + "
        "CEM 规划；非有限数值路径数 = "
        f"{result['nonfinite_count']}（若 >0 见 results.json `nonfinite_paths`）。")
    all_metrics = [r["metrics"] for arm in result["arm_order"]
                   for r in result["arms"][arm]["runs"]]
    pred_norms = [m.get("pred_norm_mse") for m in all_metrics
                  if m.get("pred_norm_mse") is not None]
    if pred_norms:
        frac = sum(v < 1.0 for v in pred_norms)
        add(f"- **阶段 2（预测/表征/规划）**：`pred_norm_mse`（↓）均值/范围 = "
            f"{np.mean(pred_norms):.4f}（min {min(pred_norms):.4f}, "
            f"max {max(pred_norms):.4f}）；{frac}/{len(pred_norms)} 次运行的 "
            "`pred_norm_mse < 1`（预测器优于 copy z_t 基线）。")
    plan_vals = [m.get("planning_apples_per_episode") for m in all_metrics
                 if m.get("planning_apples_per_episode") is not None]
    random_vals = [m.get("random_apples_per_episode") for m in all_metrics
                   if m.get("random_apples_per_episode") is not None]
    if plan_vals and random_vals:
        add(f"- **规划**：CEM 规划每局苹果数 ↑ 均值 = {np.mean(plan_vals):.4f}，"
            f"随机参考 = {np.mean(random_vals):.4f}，贪心参考 = "
            f"{np.mean([m.get('greedy_apples_per_episode', 5.0) for m in all_metrics]):.4f}。")
    add("- **结论边界**：表示几何/有效秩/桥激活更高不等于预测误差或规划更好；"
        "请分别看 `pred_norm_mse`、`done_balanced_acc`、规划 `apples_per_episode` "
        "与随机/贪心参考。本实验不改变既有 MLP 预注册结论。")
    add("- 规划参考：`random` 与 `greedy_reference` 在同一 24 局固定种子上"
        "评估；CEM 规划器只看到 `encode` + `pred`（严格视图，无奖励/特权信息）。")
    add("")
    return "\n".join(lines) + "\n"


def run_experiment(seeds, arms, jobs=0, train_overrides=None, data_overrides=None):
    t0 = time.time()
    train_data, heldout, data_cfg = build_train_data(**(data_overrides or {}))
    data_stats = {
        "train": s1.dataset_stats(train_data),
        "heldout": s1.dataset_stats(heldout),
    }
    train_config = dict(FULL_TRAIN_CONFIG)
    if train_overrides:
        train_config.update(train_overrides)
    result = {
        "stage": STAGE,
        "exploratory": True,
        "note": ("Full-budget exploratory CNN experiment on Snake; not "
                 "pre-registered, descriptive paired contrasts only."),
        "meta": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": pilot._git_commit(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "file_hashes": file_hashes(),
            "mlp_default_param_count": pilot._mlp_param_total(),
            "thread_env": {k: os.environ.get(k) for k in (
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS")},
        },
        "data_config": data_cfg,
        "train_config": train_config,
        "arms_config": FULL_ARMS,
        "value_config": s1.VALUE_CONFIG,
        "plan_config": s1.PLAN_CONFIG,
        "pred_samples": s1.PRED_SAMPLES,
        "pred_seed": s1.PRED_SEED,
        "probe_ridge": s1.PROBE_RIDGE,
        "eval_encode_chunk": pilot.EVAL_ENCODE_CHUNK,
        "seeds": list(seeds),
        "arm_order": list(arms),
        "param_counts": pilot.param_counts(),
        "data_stats": data_stats,
        "arms": {arm: {"runs": []} for arm in arms},
    }
    tasks = [(seed, arm, train_overrides or {}, data_overrides or {})
             for seed in seeds for arm in arms]
    max_workers = int(jobs) if jobs else min(len(tasks), os.cpu_count() or 1)
    max_workers = max(1, min(max_workers, len(tasks)))
    print(f"[{STAGE}] {len(tasks)} runs, jobs={max_workers}, "
          f"steps={train_config['steps']}, batch={train_config['batch']}, "
          f"lr={train_config['lr']}, data_overrides={data_overrides}",
          flush=True)
    done_runs = []
    if max_workers == 1:
        for spec in tasks:
            ts = time.time()
            run = _run_task(spec)
            print(f"[{STAGE}] seed={run['seed']} arm={run['arm']} "
                  f"pred_norm={run['metrics']['pred_norm_mse']:.4f} "
                  f"done_bal={run['metrics']['done_balanced_acc']:.4f} "
                  f"plan={run['metrics']['planning_apples_per_episode']:.3f} "
                  f"bridge_train="
                  f"{run['metrics']['train_bridge_active_fraction']:.3f} "
                  f"({time.time()-ts:.1f}s)", flush=True)
            done_runs.append(run)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_run_task, spec): spec for spec in tasks}
            for fut in as_completed(futures):
                run = fut.result()
                print(f"[{STAGE}] seed={run['seed']} arm={run['arm']} "
                      f"pred_norm={run['metrics']['pred_norm_mse']:.4f} "
                      f"done_bal={run['metrics']['done_balanced_acc']:.4f} "
                      f"plan={run['metrics']['planning_apples_per_episode']:.3f}"
                      f" bridge_train="
                      f"{run['metrics']['train_bridge_active_fraction']:.3f} "
                      f"({run['total_seconds']:.1f}s)", flush=True)
                done_runs.append(run)
    for run in done_runs:
        result["arms"][run["arm"]]["runs"].append(run)
    for arm in arms:
        result["arms"][arm]["runs"].sort(key=lambda r: r["seed"])
    result["summary"] = {
        arm: s1.summarize_runs(result["arms"][arm]["runs"]) for arm in arms}
    result["contrasts"] = pilot.compute_contrasts(result)
    result["sanity_checks"] = pilot.sanity_checks(result)
    result = _jsonable(result)
    nonfinite = pilot._nonfinite_paths({
        "arms": result["arms"], "summary": result["summary"]})
    result["nonfinite_paths"] = nonfinite
    result["nonfinite_count"] = len(nonfinite)
    result["wall_seconds"] = float(time.time() - t0)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out", default=os.path.join("experiments", STAGE, "results.json"))
    parser.add_argument(
        "--report", default=os.path.join("experiments", STAGE, "report.md"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seeds", default=",".join(map(str, FULL_SEEDS)))
    parser.add_argument("--arms", default=",".join(ARM_ORDER))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-warmup", type=int, default=None)
    parser.add_argument("--lr-schedule", default=None,
                        choices=["constant", "cosine"])
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--data-episodes", type=int, default=None)
    parser.add_argument("--data-seed", type=int, default=None)
    parser.add_argument("--data-greedy", type=float, default=None)
    parser.add_argument("--jobs", type=int, default=0)
    args = parser.parse_args(argv)

    out_path = args.out if os.path.isabs(args.out) else os.path.join(
        ROOT, args.out)
    report_path = args.report if os.path.isabs(args.report) else (
        os.path.join(ROOT, args.report))
    for p in (out_path, report_path):
        if os.path.exists(p) and not args.overwrite:
            raise SystemExit(
                f"refusing to overwrite existing {p} without --overwrite")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        if arm not in FULL_ARMS:
            raise SystemExit(f"unknown arm {arm!r}; choose from {ARM_ORDER}")

    train_overrides = {}
    for key, val in (("steps", args.steps), ("batch", args.batch),
                     ("lr", args.lr), ("lr_warmup", args.lr_warmup),
                     ("lr_schedule", args.lr_schedule),
                     ("rollout_steps", args.rollout_steps)):
        if val is not None:
            train_overrides[key] = val
    data_overrides = {}
    for key, val in (("data_episodes", args.data_episodes),
                     ("data_seed", args.data_seed),
                     ("data_greedy", args.data_greedy)):
        if val is not None:
            data_overrides[key] = val

    result = run_experiment(seeds, arms, jobs=args.jobs,
                            train_overrides=train_overrides,
                            data_overrides=data_overrides)
    for p in (out_path, report_path):
        os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, allow_nan=True)
    report = render_report(result)
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(report)
    print(f"[{STAGE}] wrote {out_path} and {report_path} "
          f"nonfinite={result['nonfinite_count']} "
          f"wall={result['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
