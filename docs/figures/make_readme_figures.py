"""Regenerate the two README result figures from committed results.json."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})

ROOT = Path(__file__).resolve().parents[2]
FORMAL = ROOT / "experiments" / "jepa_ppo_staged" / "formal" / "results.json"
PPO_FULL = ROOT / "experiments" / "jepa_ppo_staged" / "ppo_full" / "results.json"
OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [701, 702, 703, 704, 705]
BLUE = "#0072B2"
ORANGE = "#D55E00"
SKY = "#56B4E9"
SAND = "#E69F00"
GRAY = "#666666"


def _sign_flip_p(diffs, direction):
    diffs = [float(d) for d in diffs]
    observed = sum(diffs)
    values = [
        sum(sign * d for sign, d in zip(signs, diffs))
        for signs in itertools.product((-1.0, 1.0), repeat=len(diffs))]
    if direction == "up":
        count = sum(v >= observed - 1e-12 for v in values)
    else:
        count = sum(v <= observed + 1e-12 for v in values)
    return count / len(values)


def _jepa_metric(entries, arm, metric):
    by = {(e["arm"], int(e["seed"])): e["metrics"]
          for e in entries}
    return np.asarray([by[(arm, seed)][metric] for seed in SEEDS], dtype=float)


def make_jepa_figure(formal):
    entries = formal["jepa"]
    panels = [
        ("h_effective_rank", "H effective rank", "up"),
        ("pred_norm_mse_ema", "EMA norm. prediction MSE", "down"),
        ("pred_mse_ema_1step", "EMA raw prediction MSE", "down"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35),
                             layout="constrained")
    for ax, (metric, title, direction) in zip(axes, panels):
        off = _jepa_metric(entries, "sadl_off", metric)
        on = _jepa_metric(entries, "sadl_on", metric)
        x = np.arange(len(SEEDS))
        for i in range(len(SEEDS)):
            ax.plot(x[[i, i]], [off[i], on[i]], color="#999999",
                    linewidth=0.8, zorder=1)
        ax.scatter(x, off, marker="o", s=23, color=BLUE, label="SADL off",
                   zorder=2)
        ax.scatter(x, on, marker="^", s=25, color=ORANGE, label="SADL on",
                   zorder=3)
        delta = on - off
        improved = int(np.sum(delta > 0)) if direction == "up" else int(
            np.sum(delta < 0))
        p_value = _sign_flip_p(delta, direction)
        better = "higher is better" if direction == "up" else "lower is better"
        ax.set_title(f"{title}\n({better})")
        ax.set_xticks(x, [str(s) for s in SEEDS])
        ax.set_xlabel("paired seed")
        ax.grid(axis="y", color="#dddddd", linewidth=0.5, zorder=0)
        ax.text(
            0.02, 0.03,
            f"mean Δ = {delta.mean():+.3f}\n"
            f"{improved}/5 improved, p = {p_value:.4g}",
            transform=ax.transAxes, fontsize=6.5, color="#333333")
        ax.margins(y=0.14)
    axes[0].legend(frameon=False, loc="upper left")
    fig.savefig(OUT / "jepa_staged_effects.png")
    fig.savefig(OUT / "jepa_staged_effects.pdf")
    plt.close(fig)


def make_ppo_figure(ppo):
    entries = ppo["policy"]
    groups = [
        ("scratch", None, "scratch", GRAY),
        ("frozen", "sadl_off", "frozen\nSADL off", BLUE),
        ("frozen", "sadl_on", "frozen\nSADL on", SKY),
        ("finetune", "sadl_off", "finetune\nSADL off", ORANGE),
        ("finetune", "sadl_on", "finetune\nSADL on", SAND),
    ]
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.55), layout="constrained",
        gridspec_kw={"width_ratios": [1.7, 1.0]})
    for i, (mode, arm, label, color) in enumerate(groups):
        values = np.asarray([
            e["final_eval"]["success_rate"] for e in entries
            if e["mode"] == mode and e.get("arm") == arm], dtype=float)
        # Deterministic jitter keeps all 5 paired seeds visible.
        offsets = np.linspace(-0.10, 0.10, len(values))
        ax.scatter(i + offsets, values, s=15, facecolors="none",
                   edgecolors="#333333", linewidths=0.7, zorder=2)
        ax.errorbar(
            i, float(values.mean()), yerr=float(values.std(ddof=1)),
            fmt="D", color=color, capsize=2.5, elinewidth=0.9,
            markersize=5, zorder=3)
    ax.set_xticks(np.arange(len(groups)),
                  [g[2] for g in groups])
    ax.set_ylim(-0.04, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("held-out success rate")
    ax.set_title("(a) Long-budget PPO (1M env steps, n=5)")
    ax.grid(axis="y", color="#dddddd", linewidth=0.5, zorder=0)
    ax.text(1.6, 0.98, "diamond = mean ± SD\nopen circle = paired seed",
            fontsize=6.5, color="#333333", va="top")

    by = {(e["mode"], e["arm"], int(e["seed"])): e["final_eval"]
          for e in entries}
    off = np.asarray([by[("finetune", "sadl_off", s)]["success_rate"]
                      for s in SEEDS])
    on = np.asarray([by[("finetune", "sadl_on", s)]["success_rate"]
                     for s in SEEDS])
    for i in range(len(SEEDS)):
        ax2.plot([0, 1], [off[i], on[i]], color="#999999",
                 linewidth=0.8, zorder=1)
    ax2.scatter(np.zeros(len(SEEDS)), off, marker="o", s=24, color=ORANGE,
                zorder=2)
    ax2.scatter(np.ones(len(SEEDS)), on, marker="^", s=26, color=SAND,
                zorder=3)
    ax2.set_xlim(-0.25, 1.25)
    ax2.set_ylim(-0.04, 1.08)
    ax2.set_xticks([0, 1], ["SADL off", "SADL on"])
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_title("(b) Finetune: paired SADL effect")
    ax2.grid(axis="y", color="#dddddd", linewidth=0.5, zorder=0)
    delta = on - off
    ax2.text(
        0.02, 0.03,
        f"mean Δ = {delta.mean():+.3f}\n"
        f"{int(np.sum(delta > 0))}/5 improved, "
        f"p = {_sign_flip_p(delta, 'up'):.4g}",
        transform=ax2.transAxes, fontsize=6.5, color="#333333")
    fig.savefig(OUT / "ppo_long_budget.png")
    fig.savefig(OUT / "ppo_long_budget.pdf")
    plt.close(fig)


def main():
    formal = json.loads(FORMAL.read_text(encoding="utf-8"))
    ppo = json.loads(PPO_FULL.read_text(encoding="utf-8"))
    make_jepa_figure(formal)
    make_ppo_figure(ppo)
    print("wrote", OUT / "jepa_staged_effects.png")
    print("wrote", OUT / "ppo_long_budget.png")


if __name__ == "__main__":
    main()
