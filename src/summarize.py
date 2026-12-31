"""Aggregate final experiment runs into JSON and markdown tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "final"

WM_VARIANTS = {
    "standard / no SADL": "wm_std_nosadl",
    "standard / SADL": "wm_std_sadl",
    "stress / no SADL": "wm_stress_nosadl",
    "stress / SADL": "wm_stress_sadl",
}
PPO_VARIANTS = {
    "PPO scratch": "ppo_scratch",
    "Frozen WM std, no SADL": "ppo_frozen_std_nosadl",
    "Frozen WM std, SADL": "ppo_frozen_std_sadl",
    "Frozen WM stress, no SADL": "ppo_frozen_stress_nosadl",
    "Frozen WM stress, SADL": "ppo_frozen_stress_sadl",
    "Fine-tune WM std, no SADL": "ppo_ft_std_nosadl",
    "Fine-tune WM std, SADL": "ppo_ft_std_sadl",
    "Fine-tune WM stress, no SADL": "ppo_ft_stress_nosadl",
    "Fine-tune WM stress, SADL": "ppo_ft_stress_sadl",
}


def seeds_for(prefix: str) -> list[int]:
    seeds = []
    for d in RUNS.glob(f"{prefix}_s*"):
        if d.is_dir():
            try:
                seeds.append(int(d.name.rsplit("_s", 1)[1]))
            except ValueError:
                pass
    return sorted(seeds)


def mean_std(values):
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def gather_wm():
    rows = []
    for label, prefix in WM_VARIANTS.items():
        metrics, analysis = [], []
        for seed in seeds_for(prefix):
            d = RUNS / f"{prefix}_s{seed}"
            mpath, apath = d / "metrics.json", d / "analysis.json"
            if mpath.exists():
                metrics.append(json.load(open(mpath))["final"])
            if apath.exists():
                analysis.append(json.load(open(apath)))
        if not metrics:
            continue
        row = {"label": label, "n": len(metrics)}
        for key in [
            "pred_loss",
            "latent_cosine",
            "reward_loss",
            "done_acc",
            "input_capacity",
            "canonical_capacity",
            "mincut_capacity",
            "sadl_bridge",
            "er_h_pooled",
            "er_z_pooled",
        ]:
            m, s = mean_std([x.get(key) for x in metrics])
            row[key] = m
            row[key + "_sd"] = s
        for key in ["rollout_mse_h10", "rollout_cosine_h10"]:
            m, s = mean_std([x.get(key) for x in analysis])
            row[key] = m
            row[key + "_sd"] = s
        for key in ["h_action_acc", "h_nearest_apple_vec_r2", "z_action_acc", "z_nearest_apple_vec_r2"]:
            m, s = mean_std([x.get("probes", {}).get(key) for x in analysis])
            row[key] = m
            row[key + "_sd"] = s
        m, s = mean_std([x.get("effective_rank_h") for x in analysis])
        row["analysis_er_h"] = m
        row["analysis_er_h_sd"] = s
        rows.append(row)
    return rows


def gather_ppo():
    rows = []
    for label, prefix in PPO_VARIANTS.items():
        vals = []
        for seed in seeds_for(prefix):
            base = RUNS / f"{prefix}_s{seed}"
            post = base / "posthoc_eval.json"
            p = base / "metrics.json"
            if post.exists():
                vals.append(json.load(open(post))["deterministic"])
            elif p.exists():
                vals.append(json.load(open(p))["final"])
        if not vals:
            continue
        row = {"label": label, "n": len(vals)}
        for key in ["win_rate", "apples_eaten", "return", "length"]:
            m, s = mean_std([x.get(key) for x in vals])
            row[key] = m
            row[key + "_sd"] = s
        thresholds = []
        for seed in seeds_for(prefix):
            p = RUNS / f"{prefix}_s{seed}" / "history.json"
            if not p.exists():
                continue
            train = json.load(open(p))["train"]
            hit = None
            for rec in train:
                if rec.get("train_win_rate", 0.0) >= 0.5:
                    hit = rec.get("global_step")
                    break
            thresholds.append(float(hit) if hit is not None else None)
        row["steps_to_50_train"] = mean_std(thresholds)[0]
        row["steps_to_50_train_sd"] = mean_std(thresholds)[1]
        rows.append(row)
    return rows


def ppo_value(prefix: str, seed: int):
    base = RUNS / f"{prefix}_s{seed}"
    post = base / "posthoc_eval.json"
    p = base / "metrics.json"
    if post.exists():
        return json.load(open(post))["deterministic"]["win_rate"]
    if p.exists():
        return json.load(open(p))["final"]["win_rate"]
    return None


def paired_ppo(a: str, b: str):
    deltas = []
    for seed in sorted(set(seeds_for(a)) & set(seeds_for(b))):
        va, vb = ppo_value(a, seed), ppo_value(b, seed)
        if va is not None and vb is not None:
            deltas.append(va - vb)
    m, sd = mean_std(deltas)
    return {"mean": m, "sd": sd, "n": len(deltas), "deltas": deltas}


def fmt(row, key, digits=3):
    m, s = row.get(key), row.get(key + "_sd")
    if m is None:
        return "-"
    if s is None:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def main():
    wm = gather_wm()
    ppo = gather_ppo()
    paired = {
        "fine_tune_standard_sadl_minus_nosadl": paired_ppo("ppo_ft_std_sadl", "ppo_ft_std_nosadl"),
        "fine_tune_stress_sadl_minus_nosadl": paired_ppo("ppo_ft_stress_sadl", "ppo_ft_stress_nosadl"),
    }
    out = {"world_model": wm, "ppo": ppo, "paired_ppo_deltas": paired}
    (RUNS / "results_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8", newline="\n"
    )

    lines = []
    n_wm = max((r["n"] for r in wm), default=0)
    lines.append(f"### World model (held-out layouts, mean ± SD over {n_wm} seeds)\n")
    lines.append(
        "| Condition | Pred MSE | Latent cos | Eff. rank h | Input cap. | SADL bridge | Rollout MSE H=10 | h action acc |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in wm:
        lines.append(
            f"| {r['label']} | {fmt(r,'pred_loss',4)} | {fmt(r,'latent_cosine')} | "
            f"{fmt(r,'analysis_er_h',1)} | {fmt(r,'input_capacity')} | "
            f"{fmt(r,'sadl_bridge',2)} | {fmt(r,'rollout_mse_h10',3)} | {fmt(r,'h_action_acc')} |"
        )
    n_ppo = max((r["n"] for r in ppo), default=0)
    lines.append(f"\n### PPO on held-out layouts (mean ± SD over {n_ppo} seeds)\n")
    lines.append("| Policy | Seeds | Success (%) | Apples eaten | Steps to 50% train win |")
    lines.append("|---|---|---|---|---|")
    for r in ppo:
        win = None if r.get("win_rate") is None else r["win_rate"] * 100
        win_sd = None if r.get("win_rate_sd") is None else r["win_rate_sd"] * 100
        win_s = "-" if win is None else (f"{win:.1f} ± {win_sd:.1f}" if win_sd is not None else f"{win:.1f}")
        st = r.get("steps_to_50_train")
        st_s = "-" if st is None else f"{st/1000:.1f}k"
        lines.append(
            f"| {r['label']} | {r['n']} | {win_s} | "
            f"{fmt(r,'apples_eaten',2)} | {st_s} |"
        )
    lines.append("\n### Paired SADL effect on fine-tuned PPO (same seed)\n")
    for key, d in paired.items():
        if d["n"]:
            lines.append(
                f"- `{key}`: {d['mean']*100:+.1f} ± {d['sd']*100:.1f} percentage points "
                f"(n={d['n']}; per-seed {[round(x*100,1) for x in d['deltas']]})"
            )
    text = "\n".join(lines) + "\n"
    (RUNS / "results_tables.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
