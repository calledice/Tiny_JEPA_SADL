"""Command-line entry point for the staged JEPA -> PPO protocol.

Stage 1 pretrains and evaluates a CNN Action-Conditioned JEPA with an EMA
target encoder.  Stage 2 loads only its encoder trunk ``H`` into PPO and
compares scratch, frozen and fine-tuned encoders across the SADL on/off arms.
No PPO objective is ever added to the JEPA training loss.

Typical smoke run (small and for integration checks only)::

    python examples/jepa_ppo_staged.py --preset smoke \
        --out-dir experiments/jepa_ppo_staged/smoke --overwrite

Then inspect ``REPORT.md`` and ``results.json`` in the output directory.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tiny_jepa.staged import (  # noqa: E402
    JEPA_ARM_NAMES,
    default_config,
    merge_config,
    run_staged_experiment,
)

SMOKE_OVERRIDES = {
    "seeds": [0],
    "eval_pred_samples": 128,
    "data": {
        "train_episodes": 8,
        "train_ep_len": 16,
        "eval_episodes": 2,
        "eval_ep_len": 16,
        "grid": 8,
        "n_apples": 5,
    },
    "jepa": {
        "steps": 8,
        "batch": 8,
        "encoder_dim": 32,
        "latent_dim": 32,
        "action_dim": 8,
        "pred_hidden": 32,
        "sigreg_m": 32,
        "jepa_loss": "mse",
    },
    "ppo": {
        "steps": 64,
        "n_envs": 4,
        "rollout": 8,
        "epochs": 1,
        "minibatch": 16,
        "max_steps": 20,
        "head_hidden": 32,
        "eval_every_updates": 1,
        "eval_episodes": 2,
        "curriculum": False,
        "adaptive_curriculum": False,
        "random_layouts": True,
    },
}


def build_parser():
    parser = argparse.ArgumentParser(
        description="Independent CNN JEPA pretraining followed by PPO "
                    "transfer with SADL on/off and encoder frozen/fine-tune "
                    "ablations.")
    parser.add_argument("--out-dir", default="experiments/jepa_ppo_staged",
                        help="artifact directory (results.json, REPORT.md)")
    parser.add_argument("--stages", choices=("all", "jepa", "ppo"),
                        default="all", help="which stage(s) to run or resume")
    parser.add_argument("--preset", choices=("default", "smoke"),
                        default=None,
                        help="optional config preset (smoke is only a "
                             "pipeline check)")
    parser.add_argument("--overwrite", action="store_true",
                        help="rerun matching artifacts even if they exist")
    parser.add_argument("--jobs", type=int, default=1,
                        help="parallel worker processes for independent JEPA/"
                             "PPO runs (default: 1)")
    parser.add_argument("--seeds", default=None,
                        help="comma-separated integer seeds (default: 0,1)")
    parser.add_argument("--eval-pred-samples", type=int, default=None)
    parser.add_argument("--ppo-seed-offset", type=int, default=None)

    data = parser.add_argument_group("offline Snake dataset")
    data.add_argument("--train-episodes", type=int, default=None)
    data.add_argument("--train-ep-len", type=int, default=None)
    data.add_argument("--train-seed", type=int, default=None)
    data.add_argument("--greedy-prob", type=float, default=None)
    data.add_argument("--eval-episodes", type=int, default=None)
    data.add_argument("--eval-ep-len", type=int, default=None)
    data.add_argument("--eval-seed", type=int, default=None)
    data.add_argument("--data-grid", type=int, default=None)
    data.add_argument("--data-apples", type=int, default=None)

    jepa = parser.add_argument_group("stage 1: independent JEPA")
    jepa.add_argument("--jepa-steps", type=int, default=None)
    jepa.add_argument("--jepa-batch", type=int, default=None)
    jepa.add_argument("--jepa-lr", type=float, default=None)
    jepa.add_argument("--lr-warmup", type=int, default=None)
    jepa.add_argument("--lr-schedule", choices=("constant", "cosine"),
                      default=None)
    jepa.add_argument("--encoder-dim", type=int, default=None)
    jepa.add_argument("--latent-dim", type=int, default=None)
    jepa.add_argument("--action-dim", type=int, default=None)
    jepa.add_argument("--pred-hidden", type=int, default=None)
    jepa.add_argument("--reward-weight", type=float, default=None)
    jepa.add_argument("--dec-weight", type=float, default=None)
    jepa.add_argument("--variance-weight", type=float, default=None)
    jepa.add_argument("--rollout-steps", type=int, default=None)
    jepa.add_argument("--sigreg-weight", type=float, default=None)
    jepa.add_argument("--sigreg-m", type=int, default=None)
    jepa.add_argument("--sadl-weight", type=float, default=None,
                      help="SADL weight for the sadl_on arm")
    jepa.add_argument("--sadl-ridge", type=float, default=None)
    jepa.add_argument("--sadl-snr", type=float, default=None)
    jepa.add_argument("--sadl-demand-alpha", type=float, default=None)
    jepa.add_argument("--sadl-eps", type=float, default=None)
    jepa.add_argument("--jepa-loss", choices=("mse", "smooth_l1"),
                      default=None)
    jepa.add_argument("--smooth-l1-beta", type=float, default=None)
    jepa.add_argument("--done-weight", type=float, default=None)

    ppo = parser.add_argument_group("stage 2: PPO policy transfer")
    ppo.add_argument("--ppo-steps", type=int, default=None)
    ppo.add_argument("--ppo-envs", type=int, default=None)
    ppo.add_argument("--ppo-rollout", type=int, default=None)
    ppo.add_argument("--ppo-epochs", type=int, default=None)
    ppo.add_argument("--ppo-minibatch", type=int, default=None)
    ppo.add_argument("--ppo-lr", type=float, default=None)
    ppo.add_argument("--ppo-encoder-lr", type=float, default=None)
    ppo.add_argument("--ppo-gamma", type=float, default=None)
    ppo.add_argument("--ppo-gae-lambda", type=float, default=None)
    ppo.add_argument("--ppo-clip", type=float, default=None)
    ppo.add_argument("--ppo-vf-coef", type=float, default=None)
    ppo.add_argument("--ppo-ent-coef", type=float, default=None)
    ppo.add_argument("--ppo-max-grad", type=float, default=None)
    ppo.add_argument("--ppo-shaping", type=float, default=None)
    ppo.add_argument("--ppo-max-steps", type=int, default=None)
    ppo.add_argument("--ppo-head-hidden", type=int, default=None)
    ppo.add_argument("--ppo-eval-every", type=int, default=None)
    ppo.add_argument("--ppo-eval-episodes", type=int, default=None)
    for flag, dest in (("curriculum", "curriculum"),
                       ("random-layouts", "random_layouts"),
                       ("adaptive-curriculum", "adaptive_curriculum")):
        group = ppo.add_mutually_exclusive_group()
        group.add_argument(f"--ppo-{flag}", dest=dest, action="store_true",
                           default=None)
        group.add_argument(f"--no-ppo-{flag}", dest=dest,
                           action="store_false", default=None)
    return parser


def _parse_seeds(text):
    try:
        seeds = sorted({int(part.strip()) for part in str(text).split(",")
                        if part.strip()})
    except ValueError as exc:
        raise ValueError(f"invalid --seeds: {text!r}") from exc
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")
    return seeds


def args_to_config(args, base=None):
    """Build a full config from CLI overrides (without reading files)."""
    cfg = copy.deepcopy(default_config() if base is None else base)
    if args.preset == "smoke":
        cfg = merge_config(cfg, SMOKE_OVERRIDES)
    if args.seeds is not None:
        cfg["seeds"] = _parse_seeds(args.seeds)
    simple = [
        ("eval_pred_samples", ("eval_pred_samples",)),
        ("ppo_seed_offset", ("ppo_seed_offset",)),
        ("train_episodes", ("data", "train_episodes")),
        ("train_ep_len", ("data", "train_ep_len")),
        ("train_seed", ("data", "train_seed")),
        ("greedy_prob", ("data", "greedy_prob")),
        ("eval_episodes", ("data", "eval_episodes")),
        ("eval_ep_len", ("data", "eval_ep_len")),
        ("eval_seed", ("data", "eval_seed")),
        ("data_grid", ("data", "grid")),
        ("data_apples", ("data", "n_apples")),
        ("jepa_steps", ("jepa", "steps")),
        ("jepa_batch", ("jepa", "batch")),
        ("jepa_lr", ("jepa", "lr")),
        ("lr_warmup", ("jepa", "lr_warmup")),
        ("lr_schedule", ("jepa", "lr_schedule")),
        ("encoder_dim", ("jepa", "encoder_dim")),
        ("latent_dim", ("jepa", "latent_dim")),
        ("action_dim", ("jepa", "action_dim")),
        ("pred_hidden", ("jepa", "pred_hidden")),
        ("reward_weight", ("jepa", "reward_weight")),
        ("dec_weight", ("jepa", "dec_weight")),
        ("variance_weight", ("jepa", "variance_weight")),
        ("rollout_steps", ("jepa", "rollout_steps")),
        ("sigreg_weight", ("jepa", "sigreg_weight")),
        ("sigreg_m", ("jepa", "sigreg_m")),
        ("sadl_weight", ("jepa", "sadl_weight")),
        ("sadl_ridge", ("jepa", "sadl_ridge")),
        ("sadl_snr", ("jepa", "sadl_snr")),
        ("sadl_demand_alpha", ("jepa", "sadl_demand_alpha")),
        ("sadl_eps", ("jepa", "sadl_eps")),
        ("jepa_loss", ("jepa", "jepa_loss")),
        ("smooth_l1_beta", ("jepa", "smooth_l1_beta")),
        ("done_weight", ("jepa", "done_weight")),
        ("ppo_steps", ("ppo", "steps")),
        ("ppo_envs", ("ppo", "n_envs")),
        ("ppo_rollout", ("ppo", "rollout")),
        ("ppo_epochs", ("ppo", "epochs")),
        ("ppo_minibatch", ("ppo", "minibatch")),
        ("ppo_lr", ("ppo", "lr")),
        ("ppo_encoder_lr", ("ppo", "encoder_lr")),
        ("ppo_gamma", ("ppo", "gamma")),
        ("ppo_gae_lambda", ("ppo", "gae_lambda")),
        ("ppo_clip", ("ppo", "clip")),
        ("ppo_vf_coef", ("ppo", "vf_coef")),
        ("ppo_ent_coef", ("ppo", "ent_coef")),
        ("ppo_max_grad", ("ppo", "max_grad")),
        ("ppo_shaping", ("ppo", "shaping")),
        ("ppo_max_steps", ("ppo", "max_steps")),
        ("ppo_head_hidden", ("ppo", "head_hidden")),
        ("ppo_eval_every", ("ppo", "eval_every_updates")),
        ("ppo_eval_episodes", ("ppo", "eval_episodes")),
        ("curriculum", ("ppo", "curriculum")),
        ("random_layouts", ("ppo", "random_layouts")),
        ("adaptive_curriculum", ("ppo", "adaptive_curriculum")),
    ]
    for attr, path in simple:
        value = getattr(args, attr)
        if value is not None:
            target = cfg
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
    # ``sadl_weight`` is a convenience alias for the sadl_on arm only.
    if args.sadl_weight is not None:
        cfg["jepa"]["arms"]["sadl_on"]["sadl_weight"] = float(
            args.sadl_weight)
    return cfg


def resolve_config(args, out_dir):
    """Resolve CLI overrides against a saved config for resumable stages."""
    out_dir = Path(out_dir)
    saved_cfg = None
    cfg_path = out_dir / "config.json"
    if cfg_path.is_file() and args.preset is None:
        try:
            saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved_cfg = None
    if (args.stages == "ppo" and args.preset is not None
            and cfg_path.is_file()):
        raise SystemExit(
            "--preset cannot be combined with --stages ppo when "
            "config.json already exists; use explicit PPO overrides.")
    return args_to_config(args, base=saved_cfg)


def _finite_values(entries, getter):
    values = []
    for entry in entries:
        value = getter(entry)
        if isinstance(value, (int, float, np.number)) and np.isfinite(value):
            values.append(float(value))
    return values


def _mean_std(values):
    if not values:
        return "-"
    mean = float(np.mean(values))
    if len(values) < 2:
        return f"{mean:.4g}"
    std = float(np.std(values, ddof=1))
    return f"{mean:.4g} ± {std:.4g}"


def _paired_diffs(entries, metric, left_arm="sadl_off",
                  right_arm="sadl_on"):
    left = {int(entry["seed"]): entry
            for entry in entries if entry.get("arm") == left_arm}
    right = {int(entry["seed"]): entry
             for entry in entries if entry.get("arm") == right_arm}
    diffs = []
    for key in sorted(set(left) & set(right)):
        a = left[key]["metrics"].get(metric)
        b = right[key]["metrics"].get(metric)
        if (isinstance(a, (int, float)) and isinstance(b, (int, float))
                and np.isfinite(a) and np.isfinite(b)):
            diffs.append(float(b) - float(a))
    return diffs


def _paired_delta(entries, metric, left_arm="sadl_off",
                  right_arm="sadl_on"):
    return _mean_std(_paired_diffs(entries, metric, left_arm, right_arm))


def exact_sign_flip_p(diffs, alternative="greater"):
    """Exact one/two-sided paired sign-flip randomization p-value.

    Enumerates all ``2**n`` sign assignments to the observed paired
    differences.  Zero differences are kept (they contribute zero to every
    sign assignment), matching a paired randomization test with ties.
    """
    diffs = [float(d) for d in diffs]
    n = len(diffs)
    if n == 0:
        return None
    if alternative not in ("greater", "less", "two-sided"):
        raise ValueError(
            "alternative must be 'greater', 'less' or 'two-sided'")
    observed = float(sum(diffs))
    total = 0
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        value = sum(s * d for s, d in zip(signs, diffs))
        total += 1
        if alternative == "greater":
            extreme += int(value >= observed - 1e-12)
        elif alternative == "less":
            extreme += int(value <= observed + 1e-12)
        else:
            extreme += int(abs(value) >= abs(observed) - 1e-12)
    return float(extreme / total)


def _direction_and_counts(diffs, direction):
    tolerance = 1e-12
    if direction == "up":
        improved = sum(d > tolerance for d in diffs)
        worsened = sum(d < -tolerance for d in diffs)
    else:
        improved = sum(d < -tolerance for d in diffs)
        worsened = sum(d > tolerance for d in diffs)
    tied = len(diffs) - improved - worsened
    alternative = "greater" if direction == "up" else "less"
    p_value = exact_sign_flip_p(diffs, alternative)
    return improved, worsened, tied, p_value


def _format_p(p_value):
    if p_value is None:
        return "-"
    return f"{p_value:.5g}"


def sadl_activation_warning(results):
    """Return a warning if every recorded SADL-on run had an inactive bridge."""
    on_entries = [entry for entry in results.get("jepa", [])
                  if entry.get("arm") == "sadl_on"]
    if not on_entries:
        return None
    fractions = _finite_values(
        on_entries,
        lambda e: e.get("history_summary", {}).get("bridge_active_fraction"))
    if not fractions:
        return ("SADL-on bridge_active_fraction is missing; cannot confirm "
                "whether the SADL bridge was active. Check JEPA training "
                "history.")
    if max(fractions) <= 0.0:
        return ("SADL bridge in sadl_on was never active during training "
                "(bridge_active_fraction = 0): the clipped-positive SADL "
                "loss stayed 0, so the training trajectory and checkpoint "
                "match sadl_off and paired deltas are 0. Increase "
                "steps/budget or strengthen the SIGReg demand trigger "
                "before interpreting SADL; these results say nothing about "
                "SADL's effect.")
    return None


def _policy_delta(entries, mode, metric):
    return _mean_std(_policy_diffs(entries, mode, metric))


def _policy_diffs(entries, mode, metric):
    by = {(entry["mode"], entry["arm"], int(entry["seed"])): entry
          for entry in entries}
    seeds = sorted({
        int(entry["seed"]) for entry in entries
        if entry["mode"] == mode and entry.get("arm") == "sadl_off"})
    diffs = []
    for seed in seeds:
        off = by.get((mode, "sadl_off", seed))
        on = by.get((mode, "sadl_on", seed))
        if off is None or on is None:
            continue
        a = off["final_eval"].get(metric)
        b = on["final_eval"].get(metric)
        if (isinstance(a, (int, float)) and isinstance(b, (int, float))
                and np.isfinite(a) and np.isfinite(b)):
            diffs.append(float(b) - float(a))
    return diffs


def render_report(results):
    """Render a compact Chinese Markdown report from ``results.json`` data."""
    cfg = results.get("config", {})
    jepa = list(results.get("jepa", []))
    policy = list(results.get("policy", []))
    seeds = cfg.get("seeds", [])
    protocol = results.get("protocol", {})
    lines = [
        "# 分阶段 CNN-JEPA + SADL + PPO 实验汇总",
        "",
        "## 训练边界",
        "",
        "- **先独立预训练 JEPA**：在线 CNN Encoder 输出 `H`，Projector 输出 "
        "`Z`；Action-Conditioned Predictor 预测未来 latent，目标是 EMA "
        "Target Encoder 的 stop-grad 表征。",
        "- **再独立训练 PPO**：策略只读取 Encoder 主干 `H`，不读取 JEPA "
        "Projector/Predictor，且不会把 PPO 梯度传回世界模型。",
        "- **世界模型联合损失不含 PPO**："
        f"`ppo_in_world_model_loss = {protocol.get('ppo_in_world_model_loss')}`。",
        "- **SADL 消融**：`sadl_off` 保持 SIGReg 需求项、关闭 SADL 桥；"
        "`sadl_on` 只增加 SADL 项，便于把差异归因于 SADL，而不是需求正则。",
        "- **PPO 对照**：`scratch` 为从零训练的新 CNN Encoder；`frozen` "
        "冻结预训练 Encoder 只训练 actor/critic；`finetune` 以独立 "
        "`encoder_lr` 同时微调 encoder 和策略头。",
        "",
        "## 配置与种子",
        "",
        f"- seeds：`{seeds}`（共 {len(seeds)} 个）",
        f"- JEPA：steps={cfg.get('jepa', {}).get('steps')}，"
        f"batch={cfg.get('jepa', {}).get('batch')}，"
        f"loss={cfg.get('jepa', {}).get('jepa_loss')}，"
        f"EMA target 为默认 0.99",
        f"- PPO：steps={cfg.get('ppo', {}).get('steps')}，"
        f"n_envs={cfg.get('ppo', {}).get('n_envs')}，"
        f"rollout={cfg.get('ppo', {}).get('rollout')}，"
        f"encoder_lr={cfg.get('ppo', {}).get('encoder_lr')}",
        "",
        "> 这是描述性汇总。少量种子（尤其是 smoke）只能验证流程和数值是否"
        "正常，不能据此声称统计显著或因果结论；正式结论请增加 seeds、数据"
        "与训练预算，并同时报告置信区间/配对检验。",
        "",
        "## 阶段 1：表征与世界模型预测（独立 JEPA）",
        "",
        "| JEPA 指标 | SADL off | SADL on | sadl_on - sadl_off |",
        "|---|---:|---:|---:|",
    ]
    jepa_metrics = [
        ("h_effective_rank", "H 有效秩（越高越不塌缩）"),
        ("h_top_eigen_share", "H 第一特征值占比"),
        ("probe_h_mean_r2", "H 线性探针平均 R²"),
        ("z_effective_rank", "Z 有效秩"),
        ("probe_z_mean_r2", "Z 线性探针平均 R²"),
        ("pred_norm_mse_ema", "EMA 一步预测归一化 MSE（越低越好）"),
        ("pred_mse_ema_1step", "EMA 一步预测 MSE"),
        ("pred_norm_mse_online", "在线 latent 一步预测归一化 MSE"),
        ("online_ema_z_mse", "在线 Z 与 EMA Z 的 MSE"),
        ("reward_mse", "reward 辅助头 MSE"),
        ("done_bce", "done 辅助头 BCE"),
    ]
    for metric, label in jepa_metrics:
        off_vals = _finite_values(
            [e for e in jepa if e.get("arm") == "sadl_off"],
            lambda e, m=metric: e.get("metrics", {}).get(m))
        on_vals = _finite_values(
            [e for e in jepa if e.get("arm") == "sadl_on"],
            lambda e, m=metric: e.get("metrics", {}).get(m))
        lines.append(
            f"| `{metric}` — {label} | {_mean_std(off_vals)} | "
            f"{_mean_std(on_vals)} | {_paired_delta(jepa, metric)} |")
    if not jepa:
        lines.append("| （尚未运行 JEPA 阶段） | - | - | - |")

    bridge_off = _finite_values(
        [e for e in jepa if e.get("arm") == "sadl_off"],
        lambda e: e.get("history_summary", {}).get("bridge_active_fraction"))
    bridge_on = _finite_values(
        [e for e in jepa if e.get("arm") == "sadl_on"],
        lambda e: e.get("history_summary", {}).get("bridge_active_fraction"))
    lines += [
        "",
        f"- 训练期 `bridge_active_fraction`：sadl_off "
        f"{_mean_std(bridge_off)}，sadl_on {_mean_std(bridge_on)}。",
    ]
    if bridge_on and max(bridge_on) <= 0.0:
        lines.append(
            "> 注意：`sadl_on` 的 SADL 桥在本次训练中从未激活（"
            "`bridge_active_fraction = 0`），因此两臂的差异不能用于推断 "
            "SADL 梯度效应；需要增加训练步数/预算或调整 SADL 触发条件后重跑。")
    elif bridge_off and max(bridge_off) > 0.0:
        lines.append(
            "> 注意：`sadl_off` 出现了激活的 SADL 统计，说明配置中的权重"
            "消融可能未完全关闭；请检查 jepa arms 配置后再解读差值。")

    lines += [
        "",
        "### JEPA 配对符号检验（单侧精确 p）",
        "",
        "| 指标 | 期望方向 | 平均配对差值 | 改善/恶化/持平（seeds） "
        "| 单侧精确 p |",
        "|---|---|---:|---:|---:|",
    ]
    jepa_tests = [
        ("h_effective_rank", "up"),
        ("probe_h_mean_r2", "up"),
        ("pred_norm_mse_ema", "down"),
        ("pred_mse_ema_1step", "down"),
        ("online_ema_z_mse", "down"),
        ("reward_mse", "down"),
        ("done_bce", "down"),
    ]
    for metric, direction in jepa_tests:
        diffs = _paired_diffs(jepa, metric)
        improved, worsened, tied, p_value = _direction_and_counts(
            diffs, direction)
        lines.append(
            f"| `{metric}` | {'越高越好' if direction == 'up' else '越低越好'} "
            f"| {_mean_std(diffs)} | {improved}/{worsened}/{tied} | "
            f"{_format_p(p_value)} |")

    lines += [
        "",
        "解读提示：`h_effective_rank`/`h_top_eigen_share` 与 `probe_h_mean_r2` "
        "回答“表征是否更有用”；`pred_norm_mse_ema` 与辅助头回答“世界模型"
        "预测是否更好”。两者分开报告，避免用下游 PPO 结果反推表征原因。",
        "",
        "## 阶段 2：最终控制策略（独立 PPO）",
        "",
        "| Encoder 模式 | SADL | success_rate | apples_eaten | return | "
        "length | seeds |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    scratch = [e for e in policy if e["mode"] == "scratch"]
    if scratch:
        lines.append(
            "| scratch | - | "
            f"{_mean_std(_finite_values(scratch, lambda e: e['final_eval'].get('success_rate')))} | "
            f"{_mean_std(_finite_values(scratch, lambda e: e['final_eval'].get('apples_eaten')))} | "
            f"{_mean_std(_finite_values(scratch, lambda e: e['final_eval'].get('return')))} | "
            f"{_mean_std(_finite_values(scratch, lambda e: e['final_eval'].get('length')))} | "
            f"{len(scratch)} |")
    for mode in ("frozen", "finetune"):
        for arm in JEPA_ARM_NAMES:
            entries = [e for e in policy
                       if e["mode"] == mode and e.get("arm") == arm]
            lines.append(
                f"| {mode} | {arm} | "
                f"{_mean_std(_finite_values(entries, lambda e: e['final_eval'].get('success_rate')))} | "
                f"{_mean_std(_finite_values(entries, lambda e: e['final_eval'].get('apples_eaten')))} | "
                f"{_mean_std(_finite_values(entries, lambda e: e['final_eval'].get('return')))} | "
                f"{_mean_std(_finite_values(entries, lambda e: e['final_eval'].get('length')))} | "
                f"{len(entries)} |")
    if not policy:
        lines.append("| （尚未运行 PPO 阶段） | - | - | - | - | - | - |")
    lines += [
        "",
        "### PPO 配对差值：`sadl_on - sadl_off`",
        "",
        "| Encoder 模式 | success_rate | apples_eaten | return |",
        "|---|---:|---:|---:|",
    ]
    for mode in ("frozen", "finetune"):
        lines.append(
            f"| {mode} | {_policy_delta(policy, mode, 'success_rate')} | "
            f"{_policy_delta(policy, mode, 'apples_eaten')} | "
            f"{_policy_delta(policy, mode, 'return')} |")
    if not any(e["mode"] in ("frozen", "finetune") for e in policy):
        lines.append("| （无预训练 Encoder 结果） | - | - | - |")

    lines += [
        "",
        "### PPO 配对符号检验（单侧精确 p）",
        "",
        "| Encoder 模式 | 指标 | 平均配对差值 | 改善/恶化/持平（seeds） "
        "| 单侧精确 p |",
        "|---|---|---:|---:|---:|",
    ]
    for mode in ("frozen", "finetune"):
        for metric in ("success_rate", "apples_eaten", "return"):
            diffs = _policy_diffs(policy, mode, metric)
            improved, worsened, tied, p_value = _direction_and_counts(
                diffs, "up")
            lines.append(
                f"| {mode} | `{metric}` | {_mean_std(diffs)} | "
                f"{improved}/{worsened}/{tied} | {_format_p(p_value)} |")
    if not any(e["mode"] in ("frozen", "finetune") for e in policy):
        lines.append("| （无预训练 Encoder 结果） | - | - | - | - |")
    lines += [
        "",
        "## 如何回答研究问题",
        "",
        "1. **SADL 改善表征？** 看阶段 1 的 H 有效秩、第一特征值占比与 H "
        "线性探针是否在配对种子上改善。",
        "2. **SADL 改善世界模型预测？** 看阶段 1 的 `pred_norm_mse_ema` / "
        "`pred_mse_ema_1step` 和 reward/done 辅助指标；与表征指标相互独立。",
        "3. **SADL 改善最终控制策略？** 看阶段 2 `frozen` 与 `finetune` 的"
        "配对差值及 scratch 对照。若只有 `finetune` 改善，说明策略训练能够"
        "利用该表征；若 `frozen` 也改善，则更接近“更好的现成表征直接迁移”。",
        "",
        "## 产物",
        "",
        "- `results.json`：完整机器可读结果（JEPA 指标、PPO 指标、配置与"
        "协议边界）。",
        "- `jepa/<arm>/seed_<seed>/model.npz`：在线 JEPA 模型 checkpoint。",
        "- `ppo/<mode>/<arm>/seed_<seed>/run.json`：PPO 训练/评估历史。",
        "- `REPORT.md`：本报告。",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    cfg = resolve_config(args, out_dir)
    stages = ("jepa", "ppo") if args.stages == "all" else (args.stages,)
    results = run_staged_experiment(
        cfg, out_dir=out_dir, stages=stages, overwrite=args.overwrite,
        log_fn=print, jobs=args.jobs)
    report = render_report(results)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "REPORT.md").write_text(report, encoding="utf-8")
    warning = sadl_activation_warning(results)
    if warning is not None:
        print("[WARNING] " + warning)
    print(f"done: {out_dir / 'results.json'}")
    print(f"report: {out_dir / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
