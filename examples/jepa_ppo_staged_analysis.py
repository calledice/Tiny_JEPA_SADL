"""Protocol-level analysis for the formal staged JEPA -> PPO experiment.

Reads ``results.json``, applies the pre-registered bridge gate and paired
sign-flip rules from ``formal/protocol.md``, and writes a concise formal
summary plus the full per-run report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

import jepa_ppo_staged as cli  # noqa: E402
from tiny_jepa.staged import to_jsonable  # noqa: E402

JEPA_METRICS = [
    ("h_effective_rank", "up", "H 有效秩"),
    ("h_top_eigen_share", "down", "H 第一特征值占比"),
    ("probe_h_mean_r2", "up", "H 线性探针平均 R²"),
    ("z_effective_rank", "up", "Z 有效秩"),
    ("probe_z_mean_r2", "up", "Z 线性探针平均 R²"),
    ("pred_norm_mse_ema", "down", "EMA 归一化一步预测 MSE"),
    ("pred_mse_ema_1step", "down", "EMA 一步预测 MSE"),
    ("pred_norm_mse_online", "down", "在线 latent 归一化一步预测 MSE"),
    ("online_ema_z_mse", "down", "在线/EMA Z 的 MSE"),
    ("reward_mse", "down", "reward 辅助头 MSE"),
    ("done_bce", "down", "done 辅助头 BCE"),
]
POLICY_METRICS = [
    ("success_rate", "up", "success_rate"),
    ("apples_eaten", "up", "apples_eaten"),
    ("return", "up", "return"),
    ("length", None, "length"),
]


def _mean_std(values):
    values = [float(v) for v in values]
    if not values:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def _jepa_values(entries, arm, metric):
    return cli._finite_values(
        [e for e in entries if e.get("arm") == arm],
        lambda e, m=metric: e.get("metrics", {}).get(m))


def _jepa_stat(entries, metric, direction):
    off = _jepa_values(entries, "sadl_off", metric)
    on = _jepa_values(entries, "sadl_on", metric)
    diffs = cli._paired_diffs(entries, metric)
    out = {
        "off": _mean_std(off),
        "on": _mean_std(on),
        "delta": _mean_std(diffs),
        "diffs": diffs,
    }
    if direction in ("up", "down"):
        improved, worsened, tied, p = cli._direction_and_counts(
            diffs, direction)
        out.update({
            "improved": improved, "worsened": worsened, "tied": tied,
            "p_one_sided": p,
        })
    return out


def _policy_values(entries, mode, arm, metric):
    return cli._finite_values(
        [e for e in entries
         if e.get("mode") == mode and e.get("arm") == arm],
        lambda e, m=metric: e.get("final_eval", {}).get(m))


def _policy_stat(entries, mode, metric, direction):
    off = _policy_values(entries, mode, "sadl_off", metric)
    on = _policy_values(entries, mode, "sadl_on", metric)
    diffs = cli._policy_diffs(entries, mode, metric)
    out = {
        "off": _mean_std(off), "on": _mean_std(on),
        "delta": _mean_std(diffs), "diffs": diffs,
    }
    if direction in ("up", "down"):
        improved, worsened, tied, p = cli._direction_and_counts(
            diffs, direction)
        out.update({
            "improved": improved, "worsened": worsened, "tied": tied,
            "p_one_sided": p,
        })
    return out


def compute_formal_summary(results):
    """Apply the protocol gate and summarise the pre-registered metrics."""
    jepa = list(results.get("jepa", []))
    policy = list(results.get("policy", []))
    bridge_fracs = cli._finite_values(
        [e for e in jepa if e.get("arm") == "sadl_on"],
        lambda e: e.get("history_summary", {}).get("bridge_active_fraction"))
    n_bridge = len(bridge_fracs)
    bridge_mean = float(np.mean(bridge_fracs)) if bridge_fracs else None
    bridge_zero = int(sum(v <= 0.0 for v in bridge_fracs))
    # Protocol: mean < 0.05 or > 2/5 seeds zero => under-triggered.
    bridge_triggered = bool(
        n_bridge > 0 and bridge_mean is not None
        and bridge_mean >= 0.05
        and bridge_zero <= int(np.floor(0.4 * n_bridge)))

    jepa_stats = {
        metric: _jepa_stat(jepa, metric, direction)
        for metric, direction, _ in JEPA_METRICS}
    policy_stats = {
        mode: {
            metric: _policy_stat(policy, mode, metric, direction)
            for metric, direction, _ in POLICY_METRICS}
        for mode in ("frozen", "finetune")}

    before_stats = {
        "success_rate": cli._mean_std(
            cli._finite_values(
                [e for e in policy if e.get("mode") == "scratch"],
                lambda e: e.get("final_eval", {}).get("success_rate")))
    }

    def stable_jepa(metric, direction):
        stat = jepa_stats[metric]
        n = len(stat["diffs"])
        return (n == 5 and stat.get("improved") == 5
                and stat.get("p_one_sided") is not None
                and stat["p_one_sided"] <= 0.05)

    if not bridge_triggered:
        rep_verdict = "not_triggered"
        pred_verdict = "not_triggered"
    else:
        rep_verdict = (
            "stable_improvement"
            if stable_jepa("h_effective_rank", "up")
            and stable_jepa("probe_h_mean_r2", "up")
            else "no_stable_improvement")
        pred_verdict = (
            "stable_improvement"
            if stable_jepa("pred_norm_mse_ema", "down")
            else "no_stable_improvement")

    control_verdicts = {}
    for mode in ("frozen", "finetune"):
        stat = policy_stats[mode]["success_rate"]
        diffs = stat["diffs"]
        mode_success = [
            float(e["final_eval"].get("success_rate", 0.0))
            for e in policy
            if e.get("mode") == mode and e.get("arm") in (
                "sadl_off", "sadl_on")]
        if not mode_success or max(abs(v) for v in mode_success) == 0.0:
            verdict = "inconclusive_zero_success"
        elif (len(diffs) == 5 and stat.get("improved") == 5
              and stat.get("p_one_sided") is not None
              and stat["p_one_sided"] <= 0.05):
            verdict = "stable_improvement"
        elif len(diffs) == 5 and stat.get("worsened") == 5:
            p_less = cli.exact_sign_flip_p(diffs, "less")
            verdict = ("stable_deterioration"
                       if p_less is not None and p_less <= 0.05
                       else "no_stable_difference")
        else:
            verdict = "no_stable_difference"
        control_verdicts[mode] = verdict

    return {
        "bridge": {
            "n_runs": n_bridge,
            "mean_training_bridge_active_fraction": bridge_mean,
            "n_zero_bridge_runs": bridge_zero,
            "per_seed": bridge_fracs,
            "triggered": bridge_triggered,
        },
        "bridge_triggered": bridge_triggered,
        "verdicts": {
            "representation": rep_verdict,
            "prediction": pred_verdict,
            "control": control_verdicts,
        },
        "jepa": jepa_stats,
        "policy": policy_stats,
        "scratch": before_stats,
        "n_seeds": len({int(e["seed"]) for e in jepa}),
        "n_policy_runs": len(policy),
    }


def _fmt(stat):
    if stat.get("mean") is None:
        return "-"
    if stat.get("n", 0) < 2:
        return f"{stat['mean']:.4g}"
    return f"{stat['mean']:.4g} ± {stat['std']:.4g}"


_LABELS = {
    "stable_improvement": "stable_improvement（稳定改善）",
    "no_stable_improvement": "no_stable_improvement（未见稳定改善）",
    "not_triggered": "not_triggered（SADL 桥未充分触发，判定降级）",
    "inconclusive_zero_success": "inconclusive_zero_success（全零成功率，预算下不可判定）",
    "stable_deterioration": "stable_deterioration（稳定变差）",
    "no_stable_difference": "no_stable_difference（未见稳定差异）",
}


def build_formal_report(results):
    """Return ``(markdown_with_full_report, summary_dict)``."""
    summary = compute_formal_summary(results)
    full = cli.render_report(results)
    cfg = results.get("config", {})
    lines = [
        "# 正式实验报告：CNN JEPA-SADL → PPO 配对结果",
        "",
        "## 预注册判定",
        "",
        "| 问题 | 预注册判定代码 | 说明 |",
        "|---|---|---|",
    ]
    verdict_rows = [
        ("SADL 是否改善表征 H", summary["verdicts"]["representation"],
         "要求 h_effective_rank 与 probe_h_mean_r2 均 5/5 同向且 p≤0.05"),
        ("SADL 是否改善世界模型预测", summary["verdicts"]["prediction"],
         "要求 pred_norm_mse_ema 在 5/5 seeds 下降且 p≤0.05"),
        ("SADL 是否改善控制策略（frozen）",
         summary["verdicts"]["control"]["frozen"],
         "按 success_rate；全零则控制不可判定"),
        ("SADL 是否改善控制策略（finetune）",
         summary["verdicts"]["control"]["finetune"],
         "按 success_rate；全零则控制不可判定"),
    ]
    for question, verdict, rule in verdict_rows:
        lines.append(
            f"| {question} | `{verdict}` — {_LABELS.get(verdict, verdict)} "
            f"| {rule} |")

    bridge = summary["bridge"]
    bridge_mean = bridge["mean_training_bridge_active_fraction"]
    lines += [
        "",
        "## SADL 桥触发检查",
        "",
        f"- `sadl_on` runs：{bridge['n_runs']} 个；训练期 "
        f"`bridge_active_fraction` 均值 = "
        f"{'%.4f' % bridge_mean if bridge_mean is not None else 'NA'}；"
        f"桥为 0 的 runs = {bridge['n_zero_bridge_runs']}。",
        f"- 预注册门槛（均值 ≥ 0.05 且不超过 2/5 个 seed 为 0）："
        f"**{'通过' if summary['bridge_triggered'] else '未通过'}**。",
        "",
        "## 阶段 1：关键 JEPA 指标（SADL on - off，n=5 配对 seeds）",
        "",
        "| 指标 | off（mean ± std） | on（mean ± std） | 平均配对差值 "
        "| 改善/恶化/持平 | 单侧精确 p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for metric, direction, _ in JEPA_METRICS:
        stat = summary["jepa"][metric]
        counts = (f"{stat.get('improved', '-')}/{stat.get('worsened', '-')}/"
                  f"{stat.get('tied', '-')}")
        lines.append(
            f"| `{metric}` | {_fmt(stat['off'])} | {_fmt(stat['on'])} | "
            f"{_fmt(stat['delta'])} | {counts} | "
            f"{cli._format_p(stat.get('p_one_sided'))} |")
    lines += [
        "",
        "## 阶段 2：PPO 控制迁移（成功率为 primary）",
        "",
        "| Encoder 模式 | SADL | success_rate | apples_eaten | return | "
        "n seeds |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for mode in ("scratch", "frozen", "finetune"):
        arms = (None,) if mode == "scratch" else ("sadl_off", "sadl_on")
        for arm in arms:
            arm_entries = [
                e for e in results.get("policy", [])
                if e.get("mode") == mode and e.get("arm") == arm]
            success = _mean_std([
                e["final_eval"].get("success_rate", 0.0)
                for e in arm_entries])
            apples = _mean_std([
                e["final_eval"].get("apples_eaten", 0.0)
                for e in arm_entries])
            ret = _mean_std([
                e["final_eval"].get("return", 0.0)
                for e in arm_entries])
            lines.append(
                f"| {mode} | {arm if arm is not None else '-'} | "
                f"{_fmt(success)} | {_fmt(apples)} | {_fmt(ret)} | "
                f"{len(arm_entries)} |")
    lines += [
        "",
        "### PPO 配对检验：sadl_on - sadl_off（success_rate）",
        "",
        "| Encoder 模式 | off（mean ± std） | on（mean ± std） | 差值 "
        "| 改善/恶化/持平 | 单侧精确 p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in ("frozen", "finetune"):
        stat = summary["policy"][mode]["success_rate"]
        counts = (f"{stat.get('improved', '-')}/{stat.get('worsened', '-')}/"
                  f"{stat.get('tied', '-')}")
        lines.append(
            f"| {mode} | {_fmt(stat['off'])} | {_fmt(stat['on'])} | "
            f"{_fmt(stat['delta'])} | {counts} | "
            f"{cli._format_p(stat.get('p_one_sided'))} |")
    seeds = cfg.get("seeds", [])
    ppo = cfg.get("ppo", {})
    ppo_steps = ppo.get("steps", 0) or 0
    if ppo_steps < 245760:
        budget_boundary = (
            "- PPO 是固定低预算迁移 assay，不等价于原 snake_world_model 的"
            " 245,760-step 最终配方。若所有模式成功率为 0，控制结论是"
            "不可判定，不是“SADL 对策略无影响”。")
    else:
        budget_boundary = (
            f"- PPO 预算为 {int(ppo_steps):,} 环境步（约 "
            f"{ppo_steps / 245760:.1f}× 参考 245,760 步）：scratch 与 "
            "finetune 已能形成可学习的策略成功率；frozen 若仍接近零，"
            "只说明冻结的预训练表示在该预算下不足，不能解释为 SADL 对"
            "策略无效。")
    lines += [
        "",
        "## 解释边界",
        "",
        f"- JEPA 配置：seeds={seeds}，steps="
        f"{cfg.get('jepa', {}).get('steps')}，batch="
        f"{cfg.get('jepa', {}).get('batch')}，SIGReg="
        f"{cfg.get('jepa', {}).get('sigreg_weight')}；"
        f"PPO steps={ppo.get('steps')}，n_envs={ppo.get('n_envs')}，"
        f"rollout={ppo.get('rollout')}。",
        "- 这是 5-seed 配对实验；最小单侧精确 p 为 0.03125。未作多重比较"
        "校正，p 值只用于协议中三个问题的有限一级检验。",
        budget_boundary,
        "- 预训练 JEPA 的预算（400 步 × batch 128）小于旧 MLP Stage-1 的"
        "600 步 × batch 128 × 10 seeds；结论只适用于本协议和本架构。",
        "- 本报告由 `compute_formal_summary` 按 protocol 规则自动生成；"
        "完整逐 run 指标和训练历史见 `REPORT.md` / `results.json`。",
        "",
        "---",
        "",
        full,
    ]
    return "\n".join(lines), summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir",
                        default="experiments/jepa_ppo_staged/formal")
    parser.add_argument("--report", default=None)
    parser.add_argument("--summary", default=None)
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    report, summary = build_formal_report(results)
    report_path = (Path(args.report) if args.report
                   else out_dir / "FORMAL_REPORT.md")
    summary_path = (Path(args.summary) if args.summary
                    else out_dir / "formal_summary.json")
    report_path.write_text(report, encoding="utf-8")
    summary_path.write_text(
        json.dumps(to_jsonable(summary), indent=2, ensure_ascii=False,
                   allow_nan=False) + "\n",
        encoding="utf-8")
    if args.report is None:
        (out_dir / "REPORT.md").write_text(
            cli.render_report(results), encoding="utf-8")
    verdicts = summary["verdicts"]
    print("bridge_triggered:", summary["bridge_triggered"])
    print("representation:", verdicts["representation"])
    print("prediction:", verdicts["prediction"])
    print("control:", verdicts["control"])
    print("report:", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
