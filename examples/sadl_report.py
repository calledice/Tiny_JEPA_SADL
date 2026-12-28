"""Render a self-contained HTML/SVG report from sadl_compare.py results.

Pure standard library (no matplotlib / no extra dependencies)::

    python examples/sadl_report.py experiments/sadl_compare/results.json \
        --out experiments/sadl_compare/report.html

The report shows, with arm colors fixed in categorical order (baseline blue,
SIGReg orange, SIGReg+SADL aqua) and a summary table as the accessible table
view:

* paired (same-seed) differences of SIGReg+SADL vs SIGReg;
* representation-health and demand/supply metrics on held-out frames;
* task metrics (one-step latent prediction error, head errors, greedy planning);
* training curves (loss, prediction, SIGReg, SADL-arm q/k, H/Z ranks, bridge).

Values are read from the JSON; no number is hard-coded in this file.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from collections import OrderedDict

# Fixed categorical order (slot 1..3) from the validated reference palette.
ARM_ORDER = ["baseline", "sigreg", "sigreg_sadl"]
ARM_LABELS = {
    "baseline": "baseline",
    "sigreg": "SIGReg",
    "sigreg_sadl": "SIGReg+SADL",
}
ARM_SHORT = {"baseline": "base", "sigreg": "SIG", "sigreg_sadl": "SADL"}
ARM_SERIES_CLASS = {"baseline": "s1", "sigreg": "s2", "sigreg_sadl": "s3"}

DIR_SYMBOL = {"up": "↑", "down": "↓", "context": "•"}

REPRESENTATION_METRICS = [
    "h_effective_rank",
    "z_effective_rank",
    "h_top_eigen_share",
    "z_top_eigen_share",
    "h_centered_energy_fraction",
    "z_centered_energy_fraction",
    "q_reg",
    "q_exc",
    "q",
    "k_exc",
    "k_tr",
    "k",
    "bridge_active",
    "sadl_gap",
    "sadl_loss",
]

TASK_METRICS = [
    "pred_mse",
    "pellet_err_px",
    "agent_err_px",
    "pellets_per_episode",
    "mean_distance_px",
    "latent_std_mean",
]

PAIRED_METRICS = [
    "h_effective_rank",
    "z_effective_rank",
    "h_top_eigen_share",
    "z_top_eigen_share",
    "q",
    "k_exc",
    "k_tr",
    "k",
    "sadl_gap",
    "sadl_loss",
    "pred_mse",
    "pellet_err_px",
    "pellets_per_episode",
    "mean_distance_px",
]


def esc(text):
    return html.escape(str(text), quote=True)


def fmt(value, digits=3):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            return "—"
        if abs(value) >= 1000 or (abs(value) < 1e-4 and value != 0):
            return f"{value:.2e}"
        return f"{value:.{digits}f}"
    return str(value)


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def std(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def metric_label(results, key):
    info = results.get("metric_info", {}).get(key)
    if info:
        return info[0], info[1]
    return key, "context"


def get_runs(block):
    return {int(r["seed"]): r for r in block["runs"]}


def paired_diffs(results, key, arm_a="sigreg_sadl", arm_b="sigreg"):
    a = get_runs(results["arms"][arm_a])
    b = get_runs(results["arms"][arm_b])
    seeds = sorted(set(a) & set(b))
    out = []
    for s in seeds:
        va = a[s]["metrics"][key]
        vb = b[s]["metrics"][key]
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            out.append((s, float(va) - float(vb)))
    return out


# ---------------------------------------------------------------------------
# SVG primitives
# ---------------------------------------------------------------------------

def bar_panel(results, key, height=215, width=255):
    """Small multiple: mean bar +/- std across seeds, dots per seed."""
    label, direction = metric_label(results, key)
    all_values = []
    arm_stats = []
    for arm in ARM_ORDER:
        block = results["arms"][arm]
        s = block["summary"][key]
        seed_vals = []
        for r in block["runs"]:
            v = r["metrics"][key]
            if isinstance(v, (int, float)):
                seed_vals.append((int(r["seed"]), float(v)))
        vals = [v for _, v in seed_vals]
        all_values.extend(vals)
        all_values.extend([s["mean"] - (s["std"] or 0.0),
                           s["mean"] + (s["std"] or 0.0)])
        arm_stats.append((arm, s, seed_vals))
    all_values.extend([0.0])
    y_max = max(all_values)
    if y_max <= 0:
        y_max = 1.0
    y_max *= 1.14
    left, right, top, bottom = 38, 8, 42, 30
    plot_w = width - left - right
    plot_h = height - top - bottom

    def ypos(v):
        return top + plot_h * (1.0 - v / y_max)

    parts = [f'<svg class="panel" viewBox="0 0 {width} {height}" '
             f'role="img" aria-label="{esc(label)} by arm">']
    # Title and direction.
    sym = DIR_SYMBOL.get(direction, "")
    title = f"{label} {sym}"
    parts.append(f'<text x="{left}" y="17" class="panel-title">'
                 f'{esc(title)}</text>')
    # Grid + y labels (recessive).
    for frac in (0.0, 0.5, 1.0):
        val = y_max * frac
        y = ypos(val)
        cls = "axis" if frac == 0.0 else "grid"
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" '
                     f'y2="{y:.1f}" class="{cls}"/>')
        parts.append(f'<text x="{left - 5}" y="{y + 3:.1f}" '
                     f'class="tick" text-anchor="end">{esc(fmt(val, 2))}</text>')
    # Bars.
    n = len(arm_stats)
    bar_w = 42
    gap = (plot_w - n * bar_w) / (n + 1)
    for i, (arm, s, seed_vals) in enumerate(arm_stats):
        cx = left + gap + i * (bar_w + gap) + bar_w / 2
        m = float(s["mean"])
        sd = float(s["std"] or 0.0)
        y_m = ypos(m)
        y0 = ypos(0.0)
        cls = ARM_SERIES_CLASS[arm]
        cls_bg = f"{cls}-bg"
        tip = (f"{label}: {fmt(m, 4)} ± {fmt(sd, 4)} "
               f"(n={s['n']}, {ARM_LABELS[arm]})")
        parts.append(
            f'<rect x="{cx - bar_w / 2:.1f}" y="{y_m:.1f}" '
            f'width="{bar_w}" height="{max(0.0, y0 - y_m):.1f}" rx="4" '
            f'class="{cls_bg}" data-tip="{esc(tip)}"/>')
        # Error bar +/- SD.
        if sd > 0:
            y_hi = ypos(m + sd)
            y_lo = ypos(max(0.0, m - sd))
            parts.append(
                f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" '
                f'y2="{y_lo:.1f}" class="errbar"/>')
            parts.append(
                f'<line x1="{cx - 6:.1f}" y1="{y_hi:.1f}" '
                f'x2="{cx + 6:.1f}" y2="{y_hi:.1f}" class="errbar"/>')
            parts.append(
                f'<line x1="{cx - 6:.1f}" y1="{y_lo:.1f}" '
                f'x2="{cx + 6:.1f}" y2="{y_lo:.1f}" class="errbar"/>')
        # Per-seed dots (smaller when many seeds so individual dots stay legible).
        dot_r = 2.4 if len(seed_vals) > 6 else 3.6
        for j, (seed, v) in enumerate(seed_vals):
            jitter = ((j % len(seed_vals)) - (len(seed_vals) - 1) / 2.0) * 4.0
            parts.append(
                f'<circle cx="{cx + jitter:.1f}" cy="{ypos(v):.1f}" r="{dot_r}" '
                f'class="{cls}-dot" data-tip="'
                f'{esc(f"{label} · {ARM_LABELS[arm]} · seed {seed}: {fmt(v, 4)}")}"/>')
        # Mean value label (visible label relief, also readable without color),
        # placed above the highest mark (error bar cap / seed dot).
        top_mark = min([ypos(m + sd)] + [ypos(v) for _, v in seed_vals])
        label_y = max(13.0, top_mark - 6.0)
        parts.append(
            f'<text x="{cx:.1f}" y="{label_y:.1f}" '
            f'class="value-label" text-anchor="middle">{esc(fmt(m, 3))}</text>')
        parts.append(
            f'<text x="{cx:.1f}" y="{height - 10}" class="arm-label" '
            f'text-anchor="middle">{esc(ARM_SHORT[arm])}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def line_chart(title, steps, series, y_zero=False, width=520, height=235,
               y_fmt="{:.3f}", aria=None, y_max=None):
    """Line chart with mean +/- std band per series and hover hit columns.

    series: list of dicts {name, cls, mean, std} where mean/std are lists
    aligned with steps.
    """
    left, right, top, bottom = 50, 64, 52, 30
    plot_w = width - left - right
    plot_h = height - top - bottom
    vals = []
    for s in series:
        for v in s["mean"]:
            if v is not None:
                vals.append(v)
        for v, d in zip(s["mean"], s["std"]):
            if v is not None and d is not None:
                vals.extend([v - d, v + d])
    if not vals:
        return ""
    raw_lo = min(vals)
    raw_hi = max(vals)
    nonnegative = raw_lo >= 0.0
    lo = min(vals + ([0.0] if y_zero else []))
    hi = max(vals + ([0.0] if y_zero else []))
    if y_zero or nonnegative:
        lo = 0.0
        if y_max is not None:
            hi = float(y_max)
        else:
            hi = max(hi, 1e-9) * 1.12
    else:
        span = hi - lo
        if span <= 1e-12:
            hi = lo + 1.0
            span = 1.0
        lo -= span * 0.08
        hi += span * 0.12
    if y_max is not None:
        hi = float(y_max)
    x_min, x_max = min(steps), max(steps)
    if x_max == x_min:
        x_max = x_min + 1

    def xp(step):
        return left + plot_w * (step - x_min) / (x_max - x_min)

    def yp(v):
        return top + plot_h * (1.0 - (v - lo) / (hi - lo))

    parts = [f'<svg class="linechart" viewBox="0 0 {width} {height}" '
             f'role="img" aria-label="{esc(aria or title)}">']
    parts.append(f'<text x="{left}" y="17" class="panel-title">'
                 f'{esc(title)}</text>')
    # Legend on its own row under the title (left-aligned, fixed order).
    lx = left
    for s in series:
        text_w = 6.6 * len(s["name"]) + 24
        parts.append(f'<line x1="{lx:.1f}" y1="34" x2="{lx + 13:.1f}" '
                     f'y2="34" class="stroke-{s["cls"]} line-legend"/>')
        parts.append(f'<text x="{lx + 17:.1f}" y="37.5" class="legend-label">'
                     f'{esc(s["name"])}</text>')
        lx += text_w
    # Grid / y ticks.
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        v = lo + (hi - lo) * frac
        y = yp(v)
        cls = "axis" if frac == 0.0 else "grid"
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" '
                     f'y2="{y:.1f}" class="{cls}"/>')
        parts.append(f'<text x="{left - 5}" y="{y + 3:.1f}" class="tick" '
                     f'text-anchor="end">{esc(y_fmt.format(v))}</text>')
    # x ticks.
    n_ticks = 4
    for i in range(n_ticks + 1):
        step_val = x_min + (x_max - x_min) * i / n_ticks
        x = xp(step_val)
        parts.append(f'<text x="{x:.1f}" y="{height - 10}" class="tick" '
                     f'text-anchor="middle">{int(round(step_val))}</text>')
    # Bands + lines.
    for s in series:
        m, sd = s["mean"], s["std"]
        pts_hi = [(xp(t), yp(v + d)) for t, v, d in zip(steps, m, sd)]
        pts_lo = [(xp(t), yp(max(lo, v - d)))
                  for t, v, d in zip(steps, m, sd)]
        band = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_hi + pts_lo[::-1])
        parts.append(f'<polygon points="{band}" class="fill-{s["cls"]}" '
                     f'fill-opacity="0.15"/>')
        path = " ".join(
            f"{'M' if i == 0 else 'L'} {xp(t):.1f} {yp(v):.1f}"
            for i, (t, v) in enumerate(zip(steps, m)))
        parts.append(f'<path d="{path}" class="stroke-{s["cls"]} '
                     f'line-main" fill="none"/>')
    # Endpoint labels, collision-avoided, with leader lines.
    ends = []
    for s in series:
        ends.append([yp(s["mean"][-1]), s["mean"][-1], s])
    ends.sort(key=lambda item: item[0])
    min_gap = 12.0
    placed = []
    for e in ends:
        y = e[0]
        if placed and y < placed[-1] + min_gap:
            y = placed[-1] + min_gap
        placed.append(y)
    # If pushed below plot, shift whole block up.
    overflow = placed[-1] - (top + plot_h)
    if overflow > 0:
        placed = [y - overflow for y in placed]
    for (y_orig, val, s), y_lab in zip(ends, placed):
        x_end = xp(steps[-1])
        y_end = yp(val)
        parts.append(f'<circle cx="{x_end:.1f}" cy="{y_end:.1f}" r="3" '
                     f'class="stroke-{s["cls"]} endpoint"/>')
        parts.append(f'<line x1="{x_end + 3:.1f}" y1="{y_end:.1f}" '
                     f'x2="{x_end + 9:.1f}" y2="{y_lab:.1f}" class="leader"/>')
        parts.append(f'<text x="{x_end + 12:.1f}" y="{y_lab + 3:.1f}" '
                     f'class="endpoint-label">{esc(fmt(val, 3))}</text>')
    # Invisible hover columns for tooltip (about 24 columns).
    n_cols = min(24, len(steps))
    if n_cols >= 1 and len(steps) > 1:
        for c in range(n_cols):
            i0 = int(round(c * (len(steps) - 1) / max(1, n_cols)))
            i1 = int(round((c + 1) * (len(steps) - 1) / max(1, n_cols)))
            if c == n_cols - 1:
                i1 = len(steps) - 1
            x0 = xp(steps[i0]) - (plot_w / n_cols) / 2.0
            x1 = xp(steps[i1]) + (plot_w / n_cols) / 2.0
            idx = min(len(steps) - 1, max(0, (i0 + i1) // 2))
            tip_lines = [f"step {steps[idx]}"]
            for s in series:
                tip_lines.append(
                    f"{s['name']}: {fmt(s['mean'][idx], 4)} "
                    f"± {fmt(s['std'][idx], 4)}")
            parts.append(
                f'<rect x="{max(left, x0):.1f}" y="{top}" '
                f'width="{max(1.0, min(left + plot_w, x1) - max(left, x0)):.1f}" '
                f'height="{plot_h}" fill="transparent" pointer-events="all" '
                f'data-tip="{esc(chr(10).join(tip_lines))}"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def grouped_series(block, key):
    runs = block["runs"]
    series = []
    for r in runs:
        vals = [h.get(key) for h in r["history"]]
        series.append(vals)
    n = min(len(v) for v in series)
    steps = [runs[0]["history"][i]["step"] for i in range(n)]
    means, stds = [], []
    for i in range(n):
        col = [float(s[i]) for s in series if s[i] is not None]
        means.append(mean(col) if col else None)
        stds.append(std(col) if col else 0.0)
    return steps, means, stds


# ---------------------------------------------------------------------------
# HTML assembly
# ---------------------------------------------------------------------------

def build_report(results):
    cfg = results["config"]
    env = results["environment"]
    arms = results["arms"]
    steps = cfg["steps"]
    n_seeds = len(cfg["seeds"])

    # ---- paired differences (SADL vs SIGReg) ----
    paired_rows = []
    for key in PAIRED_METRICS:
        label, direction = metric_label(results, key)
        diffs = paired_diffs(results, key, "sigreg_sadl", "sigreg")
        if not diffs:
            continue
        dvals = [d for _, d in diffs]
        if direction == "up":
            better = sum(1 for d in dvals if d > 0)
        elif direction == "down":
            better = sum(1 for d in dvals if d < 0)
        else:
            better = None
        paired_rows.append((key, label, direction, dvals, diffs, better))

    # ---- headline bullets computed from data ----
    def bullet_for(key, name=None, digits=3):
        label, direction = metric_label(results, key)
        name = name or label
        a = arms["sigreg_sadl"]["summary"][key]
        b = arms["sigreg"]["summary"][key]
        diffs = [d for _, d in paired_diffs(results, key, "sigreg_sadl", "sigreg")]
        if not diffs:
            return ""
        sym = DIR_SYMBOL.get(direction, "")
        better = (sum(1 for d in diffs if d > 0) if direction == "up"
                  else sum(1 for d in diffs if d < 0) if direction == "down"
                  else None)
        better_txt = (f"，按指标方向更优 {better}/{len(diffs)} 个 seed"
                      if better is not None else "")
        return (f"{name} {sym}: SIGReg {fmt(b['mean'], digits)} → "
                f"SIGReg+SADL {fmt(a['mean'], digits)}"
                f"（配对差 {fmt(mean(diffs), digits)} ± {fmt(std(diffs), digits)}"
                f"{better_txt}）")

    bullets = []
    for key in ("h_effective_rank", "z_effective_rank", "k", "q"):
        txt = bullet_for(key)
        if txt:
            bullets.append(txt)
    for key in ("pred_mse", "pellet_err_px", "pellets_per_episode"):
        txt = bullet_for(key)
        if txt:
            bullets.append(txt)

    # Training bridge activity of SADL arm.
    acts = [r["train_activity"] for r in arms["sigreg_sadl"]["runs"]
            if r.get("train_activity")]
    if acts:
        bf = [a["bridge_active_fraction"] for a in acts]
        bl = [a["bridge_active_last100"] for a in acts]
        exc = [a["excitation_active_fraction"] for a in acts]
        active_hist = [
            h for r in arms["sigreg_sadl"]["runs"] for h in r["history"]
            if h.get("bridge_active", 0.0) > 0.0]
        exc_when_active = (
            mean([1.0 if h.get("sadl_uses_excitation", 0.0) > 0.5 else 0.0
                  for h in active_hist]) if active_hist else float("nan"))
        bullets.append(
            f"SADL 训练期桥激活比例（step 1..{steps}）均值 "
            f"{fmt(mean(bf), 3)}（最后 100 步 {fmt(mean(bl), 3)}）；"
            f"sadl_uses_excitation 步占比 {fmt(mean(exc), 3)}，"
            f"其中桥激活步中走 excitation 支路占比 {fmt(exc_when_active, 3)}")

    # ---- summary table ----
    def summary_table(metrics, group_title):
        rows = []
        for key in metrics:
            if key not in arms["baseline"]["summary"]:
                continue
            label, direction = metric_label(results, key)
            sym = DIR_SYMBOL.get(direction, "")
            cells = []
            for arm in ARM_ORDER:
                s = arms[arm]["summary"][key]
                if isinstance(s["mean"], (int, float)):
                    cells.append(f"{fmt(s['mean'], 4)} ± {fmt(s['std'], 4)}")
                else:
                    cells.append(esc(s["mean"]))
            rows.append(
                f"<tr><td><code>{esc(key)}</code> {esc(sym)}</td>"
                f"<td>{esc(label)}</td>" +
                "".join(f"<td class='num'>{c}</td>" for c in cells) +
                "</tr>")
        head = ("<tr><th>指标</th><th>说明</th>" +
                f"<th class='num'>{ARM_LABELS['baseline']}</th>"
                f"<th class='num'>{ARM_LABELS['sigreg']}</th>"
                f"<th class='num'>{ARM_LABELS['sigreg_sadl']}</th></tr>")
        return (f"<h3>{esc(group_title)}</h3><div class='table-wrap'><table>"
                f"<thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>"
                "</div>")

    paired_table_rows = []
    for key, label, direction, dvals, diffs, better in paired_rows:
        sym = DIR_SYMBOL.get(direction, "")
        per_seed = ", ".join(f"s{s}: {fmt(d, 4)}" for s, d in diffs)
        better_txt = (f"{better}/{len(diffs)}" if better is not None else "—")
        diff_mean = mean(dvals)
        if diff_mean == 0.0:
            same_sign_txt = "—"
        else:
            same_sign = sum(1 for d in dvals
                            if d != 0.0 and ((d > 0.0) == (diff_mean > 0.0)))
            same_sign_txt = f"{same_sign}/{len(diffs)}"
        paired_table_rows.append(
            f"<tr><td><code>{esc(key)}</code> {esc(sym)}</td>"
            f"<td>{esc(label)}</td>"
            f"<td class='num'>{fmt(diff_mean, 4)} ± {fmt(std(dvals), 4)}</td>"
            f"<td class='num'>{better_txt}</td>"
            f"<td class='num'>{same_sign_txt}</td>"
            f"<td class='small'>{esc(per_seed)}</td></tr>")
    paired_table = (
        "<p class='sub'>“同向 seed”按该指标的期望方向统计：↑ 指标取差值 &gt; 0，"
        "↓ 指标取差值 &lt; 0，差值为 0 不计；“与均值同号”统计差值符号与配对差均值"
        "相同的 seed 数，用于区分均值方向与逐 seed 波动。</p>"
        "<div class='table-wrap'><table><thead><tr>"
        "<th>指标</th><th>说明</th><th class='num'>配对差 (SADL−SIGReg)</th>"
        "<th class='num'>同向 seed（按方向更优）</th>"
        "<th class='num'>与均值同号</th><th>逐 seed 差</th></tr></thead>"
        f"<tbody>{''.join(paired_table_rows)}</tbody></table></div>")

    # ---- panels ----
    rep_panels = "".join(bar_panel(results, key)
                         for key in REPRESENTATION_METRICS
                         if key in arms["sigreg_sadl"]["summary"])
    task_panels = "".join(bar_panel(results, key)
                          for key in TASK_METRICS
                          if key in arms["sigreg_sadl"]["summary"])

    # ---- line charts ----
    charts = []
    for key, title, y_zero in (
        ("loss", "Training loss (mean ± SD across seeds)", False),
        ("pred", "Training prediction MSE (mean ± SD)", False),
        ("sig", "Training SIGReg loss (mean ± SD)", True),
    ):
        series = []
        for arm in ARM_ORDER:
            st, mn, sd = grouped_series(arms[arm], key)
            if any(v is not None for v in mn):
                series.append({"name": ARM_LABELS[arm],
                               "cls": ARM_SERIES_CLASS[arm],
                               "mean": [v if v is not None else 0.0 for v in mn],
                               "std": sd})
        if series:
            charts.append(line_chart(title, st, series, y_zero=y_zero))
    # SADL arm diagnostics only.
    if "q" in arms["sigreg_sadl"]["runs"][0]["history"][0]:
        st, mn, sd = grouped_series(arms["sigreg_sadl"], "q")
        _, mn_k, sd_k = grouped_series(arms["sigreg_sadl"], "k")
        charts.append(line_chart(
            "SADL arm: demand q vs supply k (mean ± SD)",
            st,
            [{"name": "q (demand)", "cls": "s1", "mean": mn, "std": sd},
             {"name": "k (supply)", "cls": "s2", "mean": mn_k, "std": sd_k}],
            y_zero=True, y_fmt="{:.2f}"))
        _, mn_h, sd_h = grouped_series(arms["sigreg_sadl"], "h_effective_rank")
        _, mn_z, sd_z = grouped_series(arms["sigreg_sadl"], "z_effective_rank")
        charts.append(line_chart(
            "SADL arm: H / Z effective rank during training (mean ± SD)",
            st,
            [{"name": "H effective rank", "cls": "s1",
              "mean": mn_h, "std": sd_h},
             {"name": "Z effective rank", "cls": "s2",
              "mean": mn_z, "std": sd_z}],
            y_zero=True, y_fmt="{:.1f}"))
        _, mn_b, sd_b = grouped_series(arms["sigreg_sadl"], "bridge_active")
        charts.append(line_chart(
            "SADL arm: bridge active share (mean across seeds)",
            st,
            [{"name": "bridge_active", "cls": "s1",
              "mean": mn_b, "std": [0.0] * len(mn_b)}],
            y_zero=True, y_fmt="{:.2f}", y_max=1.0))
        _, mn_s, sd_s = grouped_series(arms["sigreg_sadl"], "sadl")
        charts.append(line_chart(
            "SADL arm: SADL loss (mean ± SD)", st,
            [{"name": "SADL loss", "cls": "s1",
              "mean": mn_s, "std": sd_s}],
            y_zero=True, y_fmt="{:.2f}"))

    # ---- per-seed details table ----
    detail_rows = []
    for arm in ARM_ORDER:
        for r in sorted(arms[arm]["runs"], key=lambda x: x["seed"]):
            m = r["metrics"]
            act = r.get("train_activity") or {}
            detail_rows.append(
                "<tr>"
                f"<td>{esc(ARM_LABELS[arm])}</td><td class='num'>{r['seed']}</td>"
                f"<td class='num'>{fmt(m['h_effective_rank'], 2)}</td>"
                f"<td class='num'>{fmt(m['z_effective_rank'], 2)}</td>"
                f"<td class='num'>{fmt(m['h_top_eigen_share'], 3)}</td>"
                f"<td class='num'>{fmt(m['q'], 3)}</td>"
                f"<td class='num'>{fmt(m['k'], 3)}</td>"
                f"<td class='num'>{fmt(m['bridge_active'], 0)}</td>"
                f"<td class='num'>{fmt(m['pred_mse'], 4)}</td>"
                f"<td class='num'>{fmt(m['pellet_err_px'], 2)}</td>"
                f"<td class='num'>{fmt(m['pellets_per_episode'], 2)}</td>"
                f"<td class='num'>{fmt(act.get('bridge_active_fraction'), 2)}</td>"
                f"<td class='num'>{fmt(r['train_seconds'], 1)}</td>"
                "</tr>")
    detail_table = (
        "<div class='table-wrap'><table><thead><tr>"
        "<th>arm</th><th class='num'>seed</th><th class='num'>H eff rank</th>"
        "<th class='num'>Z eff rank</th><th class='num'>H top share</th>"
        "<th class='num'>q</th><th class='num'>k</th>"
        "<th class='num'>eval bridge</th><th class='num'>pred MSE</th>"
        "<th class='num'>pellet err px</th><th class='num'>pellets/ep</th>"
        "<th class='num'>train bridge frac</th><th class='num'>train s</th>"
        "</tr></thead><tbody>" + "".join(detail_rows) + "</tbody></table></div>")

    # Complete per-seed table: every numeric metric, all arms and seeds.
    all_metric_keys = []
    for key in REPRESENTATION_METRICS + TASK_METRICS:
        if key not in all_metric_keys:
            all_metric_keys.append(key)
    for arm in ARM_ORDER:
        for r in arms[arm]["runs"]:
            for key, value in r["metrics"].items():
                if (key not in all_metric_keys
                        and isinstance(value, (int, float))
                        and not isinstance(value, bool)):
                    all_metric_keys.append(key)
    full_head_cells = []
    for key in all_metric_keys:
        label, direction = metric_label(results, key)
        sym = DIR_SYMBOL.get(direction, "")
        full_head_cells.append(
            f"<th class='num'>{esc(label)} {esc(sym)}</th>")
    full_rows = []
    for arm in ARM_ORDER:
        for r in sorted(arms[arm]["runs"], key=lambda x: x["seed"]):
            m = r["metrics"]
            cells = "".join(
                f"<td class='num'>{fmt(m.get(key), 4)}</td>"
                for key in all_metric_keys)
            supply = m.get("active_supply", "")
            full_rows.append(
                "<tr>"
                f"<td>{esc(ARM_LABELS[arm])}</td><td class='num'>{r['seed']}</td>"
                f"{cells}<td>{esc(supply)}</td></tr>")
    full_table = (
        "<div class='table-wrap'><table><thead><tr>"
        "<th>arm</th><th class='num'>seed</th>"
        + "".join(full_head_cells)
        + "<th>eval active_supply</th></tr></thead><tbody>"
        + "".join(full_rows) + "</tbody></table></div>")

    config_pretty = esc(json.dumps(cfg, indent=1, ensure_ascii=False))
    env_pretty = esc(json.dumps(env, indent=1, ensure_ascii=False))
    bullets_html = "".join(f"<li>{esc(b)}</li>" for b in bullets)
    active_counts = {
        arm: sum(1 for r in arms[arm]["runs"]
                 if float(r["metrics"].get("bridge_active", 0.0)) > 0.0)
        for arm in ARM_ORDER
    }
    train_ep = cfg["train_data"]["episodes"]
    heldout_ep = cfg["heldout_data"]["episodes"]

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>tiny-jepa × SADL 最小对照实验报告</title>
<style>
:root {{
  --surface-1: #ffffff;
  --surface-2: #f6f7f9;
  --border: #d9dde3;
  --text-primary: #191919;
  --text-secondary: #5b6470;
  --grid: #e6e9ee;
  --series-1: #257de0;
  --series-2: #f47230;
  --series-3: #00b894;
  --series-1-bg: #257de0;
  --series-2-bg: #f47230;
  --series-3-bg: #00b894;
}}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])) {{
    color-scheme: dark;
    --surface-1: #191919;
    --surface-2: #222428;
    --border: #3a3d44;
    --text-primary: #efefef;
    --text-secondary: #a7adb7;
    --grid: #2e3138;
    --series-1: #338ced;
    --series-2: #e76624;
    --series-3: #00a888;
    --series-1-bg: #338ced;
    --series-2-bg: #e76624;
    --series-3-bg: #00a888;
  }}
}}
:root[data-theme="dark"] {{
  color-scheme: dark;
  --surface-1: #191919;
  --surface-2: #222428;
  --border: #3a3d44;
  --text-primary: #efefef;
  --text-secondary: #a7adb7;
  --grid: #2e3138;
  --series-1: #338ced;
  --series-2: #e76624;
  --series-3: #00a888;
  --series-1-bg: #338ced;
  --series-2-bg: #e76624;
  --series-3-bg: #00a888;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: var(--surface-1); color: var(--text-primary);
  font-family: -apple-system, "Segoe UI", "Microsoft YaHei", "PingFang SC",
               Roboto, Helvetica, Arial, sans-serif;
  font-size: 14px; line-height: 1.55;
}}
main {{ max-width: 1180px; margin: 0 auto; padding: 26px 22px 60px; }}
h1 {{ font-size: 23px; margin: 0 0 4px; }}
h2 {{ font-size: 17px; margin: 34px 0 10px; padding-top: 8px;
      border-top: 1px solid var(--border); }}
h3 {{ font-size: 14px; margin: 18px 0 6px; color: var(--text-secondary);
      font-weight: 600; }}
.sub {{ color: var(--text-secondary); font-size: 12.5px; margin: 0 0 14px; }}
.verdict {{
  background: var(--surface-2); border: 1px solid var(--border);
  border-radius: 10px; padding: 12px 16px; margin: 16px 0;
}}
.verdict ul {{ margin: 4px 0 0; padding-left: 20px; }}
.verdict li {{ margin: 3px 0; }}
.note {{
  border-left: 3px solid var(--border); padding: 4px 12px; margin: 12px 0;
  color: var(--text-secondary); font-size: 12.8px;
}}
.panel-grid {{
  display: grid; grid-template-columns: repeat(auto-fill, minmax(255px, 1fr));
  gap: 12px;
}}
.chart-grid {{
  display: grid; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr));
  gap: 14px;
}}
.card {{
  background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 10px; padding: 6px;
}}
svg.panel, svg.linechart {{ display: block; width: 100%; height: auto; }}
.table-wrap {{ overflow-x: auto; border: 1px solid var(--border);
               border-radius: 10px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 12.8px; }}
th, td {{ padding: 6px 9px; border-bottom: 1px solid var(--grid);
          text-align: left; vertical-align: top; }}
th {{ color: var(--text-secondary); font-weight: 600; background: var(--surface-2);
      white-space: nowrap; }}
tr:last-child td {{ border-bottom: none; }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums;
                  white-space: nowrap; }}
td.small {{ font-size: 11.5px; color: var(--text-secondary); }}
code {{ font-family: ui-monospace, Consolas, monospace; font-size: 12px; }}
pre {{
  background: var(--surface-2); border: 1px solid var(--border);
  border-radius: 10px; padding: 12px; overflow-x: auto; font-size: 12px;
}}
details {{ margin-top: 8px; }}
summary {{ cursor: pointer; color: var(--text-secondary); }}
/* SVG text and marks */
.panel-title {{ fill: var(--text-primary); font-size: 12.5px; font-weight: 600; }}
.tick {{ fill: var(--text-secondary); font-size: 10.5px; }}
.arm-label {{ fill: var(--text-secondary); font-size: 11px; }}
.value-label {{ fill: var(--text-primary); font-size: 10.5px; font-weight: 600; }}
.legend-label {{ fill: var(--text-secondary); font-size: 10.5px; }}
.endpoint-label {{ fill: var(--text-primary); font-size: 10.5px; }}
line.grid {{ stroke: var(--grid); stroke-width: 1; }}
line.axis {{ stroke: var(--border); stroke-width: 1.2; }}
line.errbar {{ stroke: var(--text-secondary); stroke-width: 1.2; }}
line.leader {{ stroke: var(--text-secondary); stroke-width: 1; }}
line.line-legend {{ stroke-width: 2; }}
path.line-main {{ stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }}
circle.endpoint {{ stroke-width: 2; stroke: var(--surface-1); }}
/* Series colors: categorical slots 1..3 (validated light and dark) */
.s1-bg {{ fill: var(--series-1); }}
.s2-bg {{ fill: var(--series-2); }}
.s3-bg {{ fill: var(--series-3); }}
.s1-dot {{ fill: var(--series-1); stroke: var(--surface-1); stroke-width: 2; }}
.s2-dot {{ fill: var(--series-2); stroke: var(--surface-1); stroke-width: 2; }}
.s3-dot {{ fill: var(--series-3); stroke: var(--surface-1); stroke-width: 2; }}
.stroke-s1 {{ stroke: var(--series-1); }}
.stroke-s2 {{ stroke: var(--series-2); }}
.stroke-s3 {{ stroke: var(--series-3); }}
.fill-s1 {{ fill: var(--series-1); }}
.fill-s2 {{ fill: var(--series-2); }}
.fill-s3 {{ fill: var(--series-3); }}
</style>
</head>
<body>
<div id="tip" role="tooltip" style="position:fixed; display:none; z-index:10;
  pointer-events:none; background:var(--text-primary); color:var(--surface-1);
  padding:7px 10px; border-radius:7px; font-size:12px; line-height:1.45;
  white-space:pre-line; max-width:360px; box-shadow:0 2px 10px rgba(0,0,0,.25);"></div>
<main>
<h1>tiny-jepa × SADL 最小对照实验报告</h1>
<p class="sub">
  {esc(results['experiment'])} · seeds={esc(cfg['seeds'])} ·
  steps={cfg['steps']} · batch={cfg['batch']} · 自动生成，全部数值来自结果 JSON
</p>

<div class="verdict">
<strong>结论（自动计算；配对差 = 同 seed 下 SIGReg+SADL − SIGReg）</strong>
<ul>{bullets_html}</ul>
</div>
<div class="note">
  <strong>证据边界：</strong>这是小规模单数据集对照（OrbyWorld 固定 {train_ep} 条训练 episode、
  {heldout_ep} 条 held-out episode；{n_seeds} 个 seed、{steps} 步、batch={cfg['batch']}、tiny-jepa 默认架构）。
  表示健康指标（有效秩、top eigen share、centered energy fraction、q/k、桥激活）
  只说明表示/需求–供给几何，不等于最终任务效果；任务侧只有一步潜空间预测 MSE、
  辅助头像素误差与 greedy <code>model.plan</code> 吃 pellet 数，其中潜空间预测 MSE
  以各模型自身 online encoder 的下一帧潜变量为目标，跨模型比较有表示尺度差异的
  局限；greedy planner 使用 pellet 头 + 运动学，并不直接使用潜空间几何。
  <code>bridge_active=0</code> 也不能单独当作健康：必须同时看 demand q
  （baseline 多数 seed 因 q≈0 而桥未激活）。held-out eval 桥激活 seed 数：
  baseline {active_counts['baseline']}/{n_seeds}、SIGReg {active_counts['sigreg']}/{n_seeds}、
  SIGReg+SADL {active_counts['sigreg_sadl']}/{n_seeds}。
  n={n_seeds}，均值±样本标准差，不构成显著性结论。
</div>

<h2>1. 表示健康与需求–供给（held-out 528 帧，均值 ± SD，点 = 各 seed）</h2>
<p class="sub">↑ 越大越好 · ↓ 越小越好（按指标预期角色标注；<code>q/k/bridge</code> 为表示健康诊断，不是任务指标）。
  baseline=蓝，SIGReg=橙，SIGReg+SADL=青；每个面板独立 y 轴。</p>
<div class="panel-grid">{rep_panels}</div>

<h2>2. 任务与感知指标（held-out 转移 / 固定 24 个规划 episode）</h2>
<div class="panel-grid">{task_panels}</div>

<h2>3. 训练曲线</h2>
<p class="sub">每条线是 {n_seeds} 个 seed 的均值，带 ± SD 阴影；曲线图右侧端点标出最终均值。
  SADL 诊断（q/k、H/Z 有效秩、桥激活、SADL loss）只在开启 <code>sadl_weight&gt;0</code>
  的 arm 里逐步计算，所以只画 SIGReg+SADL arm。</p>
<div class="chart-grid">{''.join(f'<div class="card">{c}</div>' for c in charts)}</div>

<h2>4. 汇总表（数值视图）</h2>
{summary_table(REPRESENTATION_METRICS, "表示健康 / 需求–供给指标")}
{summary_table(TASK_METRICS, "任务与感知指标")}

<h2>5. 配对对比（SIGReg+SADL vs SIGReg，同 seed）</h2>
{paired_table}

<h2>6. 逐 seed 明细</h2>
<h3>关键指标逐 seed 明细</h3>
<details open><summary>展开/收起</summary>{detail_table}</details>
<h3>全部指标逐 seed 明细（含均值±SD 表所覆盖的全部数值指标）</h3>
<details open><summary>展开/收起</summary>{full_table}</details>

<h2>7. 复现配置与环境</h2>
<pre>{config_pretty}</pre>
<pre>{env_pretty}</pre>
<div class="note">
  复现命令：<code>python examples/sadl_compare.py --out experiments/sadl_compare/results.json
  --steps {cfg['steps']} --batch {cfg['batch']} --seeds {",".join(str(s) for s in cfg['seeds'])}</code>；
  再运行 <code>python examples/sadl_report.py experiments/sadl_compare/results.json
  --out experiments/sadl_compare/report.html</code>。<br>
  公式与官方实现区分：默认按论文 v2（Eq. 3/5 的 <code>min(d, N−1)</code> 归一化与
  Alg. 1 的 ε 平滑）实现；官方仓库代码在容量分母和零需求边界上有两处差异，已通过
  <code>capacity_normalization="official_code"</code> /
  <code>demand_smoothing="official_code"</code> 可选复现。
  本实验 batch=128 ≥ d_H=64、d_Z=32+1，两种容量归一化在此 batch 下数值等价。
</div>
</main>
<script>
(function() {{
  const tip = document.getElementById('tip');
  function hide() {{ tip.style.display = 'none'; }}
  document.addEventListener('mousemove', function(e) {{
    const el = e.target.closest ? e.target.closest('[data-tip]') : null;
    if (!el) {{ hide(); return; }}
    tip.textContent = el.getAttribute('data-tip');
    tip.style.display = 'block';
    const pad = 14;
    const rect = tip.getBoundingClientRect();
    let x = e.clientX + pad, y = e.clientY + pad;
    if (x + rect.width > window.innerWidth - 8) x = e.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 8) y = e.clientY - rect.height - pad;
    tip.style.left = Math.max(4, x) + 'px';
    tip.style.top = Math.max(4, y) + 'px';
  }});
  document.addEventListener('mouseleave', hide);
}})();
</script>
</body>
</html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input", help="results.json from examples/sadl_compare.py")
    parser.add_argument("--out", default="experiments/sadl_compare/report.html")
    parser.add_argument("--json-out", default=None,
                        help="optional path to save the compact summary JSON")
    args = parser.parse_args(argv)
    with open(args.input, encoding="utf-8") as f:
        results = json.load(f)
    report = build_report(results)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(report)
    if args.json_out:
        compact = {
            "config": results["config"],
            "environment": results["environment"],
            "arms": {
                arm: {
                    "summary": results["arms"][arm]["summary"],
                    "runs": [
                        {k: v for k, v in r.items() if k != "history"}
                        for r in results["arms"][arm]["runs"]
                    ],
                }
                for arm in ARM_ORDER
                if arm in results["arms"]
            },
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(compact, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
