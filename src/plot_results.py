"""Create publication-style figures from the final runs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "final"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

COLORS = {
    "standard / no SADL": "#9aa0a6",
    "standard / SADL": "#1a73e8",
    "stress / no SADL": "#d93025",
    "stress / SADL": "#188038",
}
PPO_COLORS = {
    "PPO scratch": "#202124",
    "Frozen WM std, no SADL": "#bdc1c6",
    "Frozen WM std, SADL": "#1a73e8",
    "Frozen WM stress, no SADL": "#f28b82",
    "Frozen WM stress, SADL": "#188038",
    "Fine-tune WM std, no SADL": "#5f6368",
    "Fine-tune WM std, SADL": "#174ea6",
    "Fine-tune WM stress, no SADL": "#a50e0e",
    "Fine-tune WM stress, SADL": "#0d652d",
}

WM = {
    "standard / no SADL": "wm_std_nosadl",
    "standard / SADL": "wm_std_sadl",
    "stress / no SADL": "wm_stress_nosadl",
    "stress / SADL": "wm_stress_sadl",
}
PPO = {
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


def load_histories(prefix: str, key: str, xkey: str = "step"):
    xs, ys = [], []
    for seed in seeds_for(prefix):
        p = RUNS / f"{prefix}_s{seed}" / "history.json"
        if not p.exists():
            continue
        h = json.load(open(p))[key]
        xs.append([r[xkey] for r in h])
        ys.append([r.get("er_h_pooled", r.get("win_rate")) for r in h])
    return xs, ys


def mean_curve(prefix, key, metric, xkey="step"):
    xs, ys = [], []
    for seed in seeds_for(prefix):
        p = RUNS / f"{prefix}_s{seed}" / "history.json"
        if not p.exists():
            continue
        h = json.load(open(p))[key]
        xs.append([r[xkey] for r in h])
        ys.append([r[metric] for r in h])
    if not ys:
        return None, None, None
    n = min(len(y) for y in ys)
    x = np.mean([np.asarray(xs[i][:n], dtype=float) for i in range(len(xs))], axis=0)
    y = np.stack([np.asarray(y[:n], dtype=float) for y in ys])
    return x, y.mean(0), y.std(0, ddof=1) if len(y) > 1 else np.zeros_like(y[0])


def panel(ax, prefix, key, metric, ylabel, title, color, logy=False):
    x, m, s = mean_curve(prefix, key, metric)
    if x is None:
        ax.text(0.5, 0.5, "no data", ha="center", va="center")
        return
    ax.plot(x, m, color=color, lw=2)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.18, linewidth=0)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25)


def fig_wm_curves():
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    specs = [
        ("pred_loss", "latent prediction MSE", "World-model prediction", False),
        ("er_h_pooled", "effective rank of h", "Encoder effective rank", False),
        ("input_capacity", "relative excitation capacity", "Encoder supply capacity", False),
        ("sadl_bridge", "SADL bridge (unweighted)", "Supply-demand gap", True),
    ]
    for ax, (metric, ylabel, title, logy) in zip(axes.ravel(), specs):
        for label, prefix in WM.items():
            panel(ax, prefix, "eval", metric, ylabel, title, COLORS[label], logy)
    handles = [
        plt.Line2D([], [], color=COLORS[label], lw=2, label=label) for label in WM
    ]
    axes[0, 0].legend(handles=handles, fontsize=8, frameon=False)
    fig.suptitle("Snake JEPA world model: standard vs. collapse-stress training", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / "fig_wm_training.png", dpi=180)
    plt.close(fig)


def bar_from_analysis(metric, ylabel, title, fname, logy=False):
    labels, means, sds = [], [], []
    for label, prefix in WM.items():
        vals = []
        for seed in seeds_for(prefix):
            p = RUNS / f"{prefix}_s{seed}" / "analysis.json"
            if p.exists():
                vals.append(json.load(open(p)).get(metric))
        if vals:
            labels.append(label)
            means.append(np.mean(vals))
            sds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=sds, capsize=4, color=[COLORS[l] for l in labels], width=0.65)
    ax.set_xticks(x, labels, rotation=12, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if logy:
        ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=180)
    plt.close(fig)


def fig_ppo_curves():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    groups = [
        ("Frozen encoder", ["PPO scratch", "Frozen WM std, no SADL", "Frozen WM std, SADL",
                            "Frozen WM stress, no SADL", "Frozen WM stress, SADL"]),
        ("Encoder fine-tuned by PPO", ["PPO scratch", "Fine-tune WM std, no SADL", "Fine-tune WM std, SADL",
                                       "Fine-tune WM stress, no SADL", "Fine-tune WM stress, SADL"]),
    ]
    for ax, (title, labels) in zip(axes, groups):
        for label in labels:
            prefix = PPO[label]
            x, m, s = mean_curve(prefix, "train", "train_win_rate", xkey="global_step")
            if x is None:
                continue
            ax.plot(x, 100 * m, color=PPO_COLORS[label], lw=2, label=label)
            ax.fill_between(x, 100 * (m - s), 100 * (m + s), color=PPO_COLORS[label], alpha=0.15, linewidth=0)
        ax.set_xlabel("environment steps")
        ax.set_title(title)
        ax.set_ylim(-2, 102)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    axes[0].set_ylabel("training success on random layouts (%)")
    fig.suptitle("PPO learning curves (stochastic policy during training)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ppo_curves.png", dpi=180)
    plt.close(fig)


def fig_final_bars():
    labels, means, sds = [], [], []
    for label, prefix in PPO.items():
        vals = []
        for seed in seeds_for(prefix):
            base = RUNS / f"{prefix}_s{seed}"
            post = base / "posthoc_eval.json"
            p = base / "metrics.json"
            if post.exists():
                vals.append(json.load(open(post))["deterministic"]["win_rate"])
            elif p.exists():
                vals.append(json.load(open(p))["final"]["win_rate"])
        if vals:
            labels.append(label)
            means.append(100 * np.mean(vals))
            sds.append(100 * np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=sds, capsize=4, color=[PPO_COLORS[l] for l in labels], width=0.65)
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(0, 100)
    n_seeds = len(seeds_for("ppo_scratch"))
    ax.set_title(f"Final held-out success (mean ± SD over {n_seeds} seeds)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_final_bars.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    fig_wm_curves()
    bar_from_analysis("effective_rank_h", "effective rank of h", "Encoder rank on held-out layouts", "fig_wm_rank.png")
    bar_from_analysis("rollout_mse_h10", "latent rollout MSE (H=10)", "10-step latent rollout error", "fig_wm_rollout.png")
    fig_ppo_curves()
    fig_final_bars()
    print("figures written to", FIG)