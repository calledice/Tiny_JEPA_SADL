"""Build training-curve, metric-summary and Snake rollout figures for seed 601.

Reads artifacts produced by ``export_seed601.py`` and the saved full-budget
results.json.  Writes PNG/GIF files under ``docs/images/``.
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLES = os.path.join(ROOT, "examples")
STAGE = os.path.join(ROOT, "experiments", "snake_sadl_stage3")
for _p in (ROOT, EXAMPLES, STAGE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import make_visuals as mv  # noqa: E402

ART = os.path.join(ROOT, "experiments", "snake_cnn_full", "artifacts")
OUT = os.path.join(ROOT, "docs", "images")
ARMS = ["cnn_baseline", "cnn_sigreg", "cnn_sigreg_sadl"]
SHORT = {"cnn_baseline": "baseline", "cnn_sigreg": "sigreg",
         "cnn_sigreg_sadl": "sigreg_sadl"}
LABELS = {
    "cnn_baseline": "cnn_baseline（无 SIGReg / 无 SADL）",
    "cnn_sigreg": "cnn_sigreg（SIGReg 0.03）",
    "cnn_sigreg_sadl": "cnn_sigreg_sadl（SIGReg 0.03 + SADL 0.01）",
}
COLORS = {"cnn_baseline": "#2563eb", "cnn_sigreg": "#059669",
          "cnn_sigreg_sadl": "#d97706"}
LIGHT = {"cnn_baseline": "#93c5fd", "cnn_sigreg": "#6ee7b7",
         "cnn_sigreg_sadl": "#fcd34d"}


def setup_mpl():
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#94a3b8",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.8,
        "font.size": 10,
    })


def smooth(y, window=50):
    y = np.asarray(y, dtype=np.float64)
    if len(y) < window:
        return y
    kernel = np.ones(window) / window
    pad = window // 2
    yp = np.pad(y, (pad, pad), mode="edge")
    return np.convolve(yp, kernel, mode="valid")[:len(y)]


def training_curves():
    setup_mpl()
    histories = {}
    for arm in ARMS:
        with open(os.path.join(ART, f"{arm}_seed601.history.json"),
                  encoding="utf-8") as fh:
            histories[arm] = __import__("json").load(fh)
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.8), dpi=160)
    ax = axes[0, 0]
    for arm in ARMS:
        h = histories[arm]
        steps = [int(r["step"]) for r in h]
        pred = smooth([float(r.get("pred", np.nan)) for r in h], 50)
        ax.plot(steps, pred, color=COLORS[arm], lw=1.8, label=LABELS[arm])
    ax.set_title("训练 JEPA 预测 MSE（窗口 50 平滑）", fontsize=12, fontweight="bold")
    ax.set_xlabel("step")
    ax.set_ylabel("MSE")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 1]
    for arm in ARMS:
        h = histories[arm]
        steps = [int(r["step"]) for r in h]
        done = smooth([float(r.get("done", np.nan)) for r in h], 50)
        ax.plot(steps, done, color=COLORS[arm], lw=1.8, label=arm)
    ax.set_title("训练 done 头 BCE（窗口 50 平滑）", fontsize=12, fontweight="bold")
    ax.set_xlabel("step")
    ax.set_ylabel("BCE")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 0]
    h = histories["cnn_sigreg_sadl"]
    steps = [int(r["step"]) for r in h]
    active = smooth([float(r.get("bridge_active", 0.0)) for r in h], 50)
    sadl = smooth([float(r.get("sadl", 0.0)) for r in h], 50)
    ax.plot(steps, active, color="#d97706", lw=1.8, label="bridge_active 比例")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("SADL 臂：训练桥激活比例与供给损失（窗口 50）", fontsize=12,
                 fontweight="bold")
    ax.set_xlabel("step")
    ax.set_ylabel("bridge_active")
    ax2 = ax.twinx()
    ax2.plot(steps, sadl, color="#7c3aed", lw=1.5, ls="--", label="SADL loss")
    ax2.set_ylabel("SADL loss", color="#7c3aed")
    ax2.tick_params(axis="y", colors="#7c3aed")
    ax2.grid(False)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8, frameon=False,
              loc="lower right")

    ax = axes[1, 1]
    diag_path = os.path.join(ROOT, "experiments", "snake_cnn_full",
                             "diag_b64_1200.json")
    with open(diag_path, encoding="utf-8") as fh:
        diag = __import__("json").load(fh)
    curve = diag["curve"]
    ds = [int(c["step"]) for c in curve]
    pn = [float(c["pred_norm_mse"]) for c in curve]
    db = [float(c["done_balanced_acc"]) for c in curve]
    ax.plot(ds, pn, color="#2563eb", marker="o", lw=1.8,
            label="pred_norm_mse ↓")
    ax.axhline(1.0, color="#94a3b8", lw=1.1, ls="--", label="copy 基线 = 1.0")
    ax.set_xlabel("step")
    ax.set_ylabel("pred_norm_mse", color="#2563eb")
    ax.tick_params(axis="y", colors="#2563eb")
    ax.set_title("Held-out 收敛诊断（seed 501 · cnn_baseline 配方）",
                 fontsize=12, fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(ds, db, color="#059669", marker="s", lw=1.5,
             label="done_balanced_acc ↑")
    ax2.set_ylim(0.4, 0.85)
    ax2.set_ylabel("done_balanced_acc", color="#059669")
    ax2.tick_params(axis="y", colors="#059669")
    ax2.grid(False)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8,
              frameon=False, loc="upper right")

    fig.suptitle("Tiny-JEPA-SADL CNN 完整预算训练曲线与收敛诊断",
                 fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(OUT, "cnn_training_curves.png")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[visual] wrote {out}")


def metric_summary():
    setup_mpl()
    with open(os.path.join(ROOT, "experiments", "snake_cnn_full",
                           "results.json"), encoding="utf-8") as fh:
        res = __import__("json").load(fh)
    metrics = [
        ("pred_norm_mse", "pred_norm_mse ↓", "copy 基线 1.0", 1.15),
        ("done_balanced_acc", "done_balanced_acc ↑", "随机 0.5", 1.0),
        ("planning_apples_per_episode", "规划每局苹果数 ↑", "随机 0.667", 1.0),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=160)
    x = np.arange(len(ARMS))
    for ax, (key, title, ref_label, ymax) in zip(axes, metrics):
        means = [res["summary"][a][key]["mean"] for a in ARMS]
        stds = [res["summary"][a][key]["std"] for a in ARMS]
        bars = ax.bar(x, means, yerr=stds, capsize=4,
                      color=[COLORS[a] for a in ARMS], width=0.62,
                      edgecolor="white", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([a.replace("cnn_", "") for a in ARMS], fontsize=8.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylim(0, ymax)
        ref = 1.0 if key == "pred_norm_mse" else (
            0.5 if key == "done_balanced_acc" else 0.6667)
        ax.axhline(ref, color="#94a3b8", ls="--", lw=1.1)
        ax.text(0.01, ref, f" {ref_label}", transform=ax.get_yaxis_transform(),
                va="bottom", ha="left", fontsize=8, color="#64748b")
        for b, m, s in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, min(ymax, m + s + 0.03),
                    f"{m:.3f}", ha="center", va="bottom", fontsize=9,
                    fontweight="bold")
        if key == "planning_apples_per_episode":
            ax.text(0.98, 0.96, "贪心参考 5.0", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8, color="#64748b")
    fig.suptitle("完整预算 3 seeds × 3 arms 指标汇总（均值 ± std）",
                 fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = os.path.join(OUT, "cnn_full_metrics.png")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[visual] wrote {out}")


def _load_clips(arm):
    with open(os.path.join(ART, f"{arm}_seed601.clips.json"),
              encoding="utf-8") as fh:
        return __import__("json").load(fh)


def _load_eval(arm):
    with open(os.path.join(ART, f"{arm}_seed601.eval.json"),
              encoding="utf-8") as fh:
        return __import__("json").load(fh)


def _pick_episode(clips, override=None):
    if override is not None:
        return int(override)
    return int(max(range(len(clips)),
                   key=lambda i: (clips[i]["apples_eaten"], clips[i]["steps"])))


def render_rollout_png(arm, ep, outpath):
    data = _load_clips(arm)
    clips = data["clips"]
    clip = clips[ep]
    states = clip["states"]
    n_frames = 10
    picks = [int(round(i)) for i in np.linspace(0, len(states) - 1, n_frames)]
    ev = _load_eval(arm)
    mean_apples = float(np.mean([c["apples_eaten"] for c in clips]))
    success = float(np.mean([c["success"] for c in clips]))
    death = float(np.mean([c["death"] for c in clips]))
    board, gap, pad = 128, 12, 18
    cols, rows = 5, 2
    top = 72
    cell_h = board + 34
    W = pad * 2 + cols * board + (cols - 1) * gap
    H = top + rows * cell_h + 54
    Image, ImageDraw, _ = mv._pil()
    img = Image.new("RGB", (W, H), (15, 20, 27))
    draw = ImageDraw.Draw(img)
    draw.text((pad, 12), f"{LABELS[arm]} · seed 601 · CEM 规划回放",
              font=mv._font(17, True), fill=(230, 237, 243))
    reason = {"all_apples": "吃完所有苹果", "wall": "撞墙",
              "self": "撞到自己", None: "步数上限"}.get(clip["done_reason"],
                                                         str(clip["done_reason"]))
    sub = (f"env seed {9000 + ep} · 回合 #{ep} · 本局吃到 {clip['apples_eaten']}/5 "
           f"· {clip['steps']} 步 · 结束：{reason}")
    draw.text((pad, 38), sub, font=mv._font(11), fill=(154, 167, 180))
    draw.text((pad, top - 20),
              f"24 局均值：{mean_apples:.3f} 苹果/局 · 成功率 {success*100:.1f}% "
              f"· 死亡率 {death*100:.1f}%　|　随机 0.667 / 贪心 5.0",
              font=mv._font(11), fill=(148, 163, 184))
    for k, idx in enumerate(picks):
        row, col = divmod(k, cols)
        x = pad + col * (board + gap)
        y = top + row * cell_h
        st = states[idx]
        mv._draw_board_pil(draw, x, y, board, clip, st)
        draw.text((x, y + board + 7),
                  f"第 {idx} 步 · 已吃 {st['eaten']}/5",
                  font=mv._font(11, True), fill=(210, 220, 230))
    img.save(outpath, optimize=True)
    print(f"[visual] wrote {outpath}")


def _gif_frame(arm, ep, clip, states, t, stats):
    Image, ImageDraw, _ = mv._pil()
    board, pad = 320, 20
    W = 720
    H = 520
    img = Image.new("RGB", (W, H), (15, 20, 27))
    draw = ImageDraw.Draw(img)
    draw.text((pad, 14), f"{LABELS[arm]} · seed 601",
              font=mv._font(16, True), fill=(230, 237, 243))
    draw.text((pad, 42),
              f"CEM 规划回放 · 回合 #{ep}（env seed {9000 + ep}）",
              font=mv._font(11), fill=(154, 167, 180))
    idx = min(int(t), len(states) - 1)
    st = states[idx]
    mv._draw_board_pil(draw, pad, 80, board, clip, st)
    x0 = pad + board + 26
    draw.ellipse([x0, 86, x0 + 10, 96], fill=mv._hex(COLORS[arm]))
    draw.text((x0 + 16, 80), arm, font=mv._font(13, True),
              fill=(230, 237, 243))
    draw.text((x0, 122), f"第 {idx} 步 / 共 {len(states)-1} 步",
              font=mv._font(12), fill=(210, 220, 230))
    draw.text((x0, 148), f"已吃 {st['eaten']} / {clip['n_apples']} 个苹果",
              font=mv._font(14, True), fill=(230, 237, 243))
    if st["action"] is not None:
        draw.text((x0, 180), f"动作：{mv.ARROWS[st['action']]}",
                  font=mv._font(12), fill=(210, 220, 230))
    if st["reward"] > 0.5:
        draw.text((x0, 206), "吃到苹果 +1", font=mv._font(12, True),
                  fill=(63, 185, 80))
    elif st["reward"] < -0.5:
        draw.text((x0, 206), "碰撞：任务结束", font=mv._font(12, True),
                  fill=(248, 81, 73))
    reason = {"all_apples": "吃完所有苹果 · 成功",
              "wall": "撞墙", "self": "撞到自己",
              None: "达到步数上限"}.get(st["done_reason"], "")
    if st["done"]:
        draw.text((x0, 234), f"结束：{reason}", font=mv._font(12, True),
                  fill=(248, 81, 73) if st["done_reason"] in ("wall", "self")
                  else (63, 185, 80))
    draw.text((x0, 286),
              f"24 局均值：{stats['mean']:.3f} 苹果/局",
              font=mv._font(11), fill=(154, 167, 180))
    draw.text((x0, 308),
              f"成功率 {stats['success']*100:.1f}% · 死亡率 {stats['death']*100:.1f}%",
              font=mv._font(11), fill=(154, 167, 180))
    draw.text((x0, 330), "随机 0.667 / 贪心参考 5.0",
              font=mv._font(11), fill=(154, 167, 180))
    draw.text((pad, 430),
              "固定 8×8 棋盘、5 个固定苹果、无重生；规划器仅访问 encode + pred。",
              font=mv._font(10.5), fill=(120, 136, 152))
    return img


def render_rollout_gif(arm, ep, outpath):
    data = _load_clips(arm)
    clips = data["clips"]
    clip = clips[ep]
    stats = {
        "mean": float(np.mean([c["apples_eaten"] for c in clips])),
        "success": float(np.mean([c["success"] for c in clips])),
        "death": float(np.mean([c["death"] for c in clips])),
    }
    states = clip["states"]
    frames = [_gif_frame(arm, ep, clip, states, t, stats)
              for t in range(len(states))]
    durations = [380] * (len(frames) - 1) + [1600]
    frames[0].save(outpath, save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=True, disposal=2)
    print(f"[visual] wrote {outpath} ({os.path.getsize(outpath)} bytes, "
          f"{len(frames)} frames)")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="",
                    help="comma list arm=episode overrides")
    args = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    overrides = {}
    for part in args.episodes.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            overrides[k.strip()] = int(v)
    training_curves()
    metric_summary()
    for arm in ARMS:
        data = _load_clips(arm)
        ep = _pick_episode(data["clips"], overrides.get(arm))
        base = f"{arm}_rollout"
        render_rollout_png(arm, ep, os.path.join(OUT, f"{base}.png"))
        render_rollout_gif(arm, ep, os.path.join(OUT, f"{base}.gif"))
        print(f"[visual] {arm}: selected episode {ep}")


if __name__ == "__main__":
    main()
