"""Visual playback for Snake Stage 3: environment, references and trained planners.

Extracts deterministic Snake replays (greedy / random references and actual
Stage 3 seed-411 control/SADL latent-CEM planners for two configurations),
verifies the extracted episodes against the stored Stage 3 fragment, then
writes a self-contained interactive HTML page and GIFs under ``visuals/``.

Run with single-thread BLAS from the repo root::

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python experiments/snake_sadl_stage3/make_visuals.py

Use ``--skip-extract`` to rebuild HTML/GIFs from the cached ``clips.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import snake_sadl_compare as s1  # noqa: E402
import snake_sadl_stage3 as st3  # noqa: E402
from tiny_jepa._snake import SnakeWorld, greedy_action  # noqa: E402
from tiny_jepa.planning_latent import plan_latent_cem  # noqa: E402
from tiny_jepa.train import train_on_data  # noqa: E402

OUTDIR = os.path.join(ROOT, "experiments", "snake_sadl_stage3", "visuals")
STAGE_DIR = os.path.join(ROOT, "experiments", "snake_sadl_stage3")
FORMAL_SEED = 411
SHOW_CONFIGS = ["default_600", "action_bias_residual_600"]
ACTION_NAMES = ["上", "下", "左", "右"]
REASON_TEXT = {
    "all_apples": "吃完所有苹果",
    "wall": "撞墙",
    "self": "撞到自己",
    None: "步数上限",
}


def snapshot(world, action=None, reward=0.0):
    return {
        "body": [[int(r), int(c)] for r, c in world.body],
        "apples": [[int(r), int(c)] for r, c in world.apples],
        "dir": [int(world.direction[0]), int(world.direction[1])],
        "eaten": int(world.apples_eaten),
        "action": None if action is None else int(action),
        "reward": float(reward),
        "done": bool(world.done),
        "done_reason": world.done_reason,
    }


def record_episode(world, policy, ep_len):
    states = [snapshot(world)]
    actions = []
    frame = world.render()
    for step in range(ep_len):
        if world.done:
            break
        action = int(policy(frame, step))
        frame, reward = world.step(action)
        actions.append(action)
        states.append(snapshot(world, action, reward))
    return {
        "grid": int(world.grid),
        "n_apples": int(world.n_apples),
        "apples_eaten": int(world.apples_eaten),
        "steps": int(world.steps),
        "done_reason": world.done_reason,
        "success": bool(world.done_reason == "all_apples"),
        "death": bool(world.done_reason in ("wall", "self")),
        "actions": actions,
        "states": states,
    }


def reference_clips(pseed, ep_len, n_episodes):
    greedy, random = [], []
    for ep_i in range(n_episodes):
        world = SnakeWorld(seed=pseed + ep_i,
                           grid=s1.DATA_CONFIG["grid"],
                           n_apples=s1.DATA_CONFIG["n_apples"])
        greedy.append(record_episode(world, lambda frame, step, w=world:
                                     greedy_action(w), ep_len))
        world = SnakeWorld(seed=pseed + ep_i,
                           grid=s1.DATA_CONFIG["grid"],
                           n_apples=s1.DATA_CONFIG["n_apples"])
        rng = np.random.default_rng(int(pseed) * 100000 + ep_i)
        random.append(record_episode(
            world, lambda frame, step, r=rng: int(r.integers(s1.N_ACTIONS)),
            ep_len))
    return greedy, random


def build_model_clips(model, value_head, data_cfg, plan_cfg, pseed,
                      ep_len, n_episodes):
    cfg = dict(plan_cfg)
    view = s1.lpe._PlanningModelView(model, allow_reward=False)
    clips = []
    for ep_i in range(n_episodes):
        world = SnakeWorld(seed=pseed + ep_i, grid=data_cfg["grid"],
                           n_apples=data_cfg["n_apples"])

        def policy(frame, step, ep_i=ep_i):
            return plan_latent_cem(
                view, frame, value_head=value_head,
                horizon=cfg["horizon"], n_samples=cfg["n_samples"],
                n_elite=cfg["n_elite"], n_iters=cfg["n_iters"],
                value_score_mode="sum", gamma=cfg["gamma"],
                seed=s1._decision_seed(pseed, ep_i, step))

        clips.append(record_episode(world, policy, ep_len))
    return clips


def extract():
    t0 = time.time()
    plan_cfg = dict(s1.PLAN_CONFIG)
    pseed = plan_cfg["plan_seed"]
    ep_len = plan_cfg["ep_len"]
    n_episodes = plan_cfg["n_episodes"]
    greedy, random = reference_clips(pseed, ep_len, n_episodes)

    stored = {}
    frag = json.load(open(os.path.join(STAGE_DIR, "parts", "seed411.json"),
                          encoding="utf-8"))
    for run in frag["runs"]:
        if run["seed"] == FORMAL_SEED:
            stored[(run["config"], run["arm"])] = run

    data = {
        "meta": {
            "stage": "snake_sadl_stage3",
            "formal_seed": FORMAL_SEED,
            "plan_seed": pseed,
            "ep_len": ep_len,
            "n_episodes": n_episodes,
            "plan_config": plan_cfg,
            "value_config": dict(s1.VALUE_CONFIG),
            "action_names": ACTION_NAMES,
            "reason_text": {"all_apples": "吃完所有苹果",
                            "wall": "撞墙", "self": "撞到自己",
                            "null": "步数上限"},
            "configs_shown": SHOW_CONFIGS,
        },
        "refs": {"greedy": greedy, "random": random},
        "configs": {},
        "gallery": [],
        "reproduction": {},
    }

    # Environment variant gallery (initial frames).
    variants = [
        ("default_600", 8, 5, "默认 8×8 / 5 苹果"),
        ("env_grid4", 4, 5, "grid=4 / 5 苹果"),
        ("env_grid16", 16, 5, "grid=16 / 5 苹果"),
        ("env_apples3", 8, 3, "8×8 / 3 苹果"),
        ("env_apples8", 8, 8, "8×8 / 8 苹果"),
    ]
    for name, grid, n_apples, label in variants:
        w = SnakeWorld(seed=pseed, grid=grid, n_apples=n_apples)
        data["gallery"].append({
            "config": name, "label": label, "grid": grid,
            "n_apples": n_apples, "state": snapshot(w),
        })

    results = json.load(open(os.path.join(STAGE_DIR, "results.json"),
                             encoding="utf-8"))
    summaries = {}
    for name, arms in results["summary"].items():
        summaries[name] = {
            arm: {
                "planning_apples_per_episode":
                    arms[arm]["planning_apples_per_episode"]["mean"],
                "planning_apples_per_episode_std":
                    arms[arm]["planning_apples_per_episode"]["std"],
                "random_apples_per_episode":
                    arms[arm]["random_apples_per_episode"]["mean"],
                "greedy_apples_per_episode":
                    arms[arm]["greedy_apples_per_episode"]["mean"],
            } for arm in ("control", "sadl")
        }
    data["summary18"] = {
        "order": results["config_order"],
        "means": summaries,
        "classification": results["primary_classification"],
        "verdict": results["verdict"],
        "n_improved": results["classification_summary"].get("improved"),
        "n_worsened": results["classification_summary"].get("worsened"),
        "n_no_stable_difference":
            results["classification_summary"].get("no_stable_difference"),
    }

    for name in SHOW_CONFIGS:
        spec = st3.CONFIGS[name]
        data_cfg = st3.merged_data_config(spec.get("data"))
        data["configs"][name] = {"arms": {}, "data_config": data_cfg}

        # Build the same fixed training dataset as run_one().
        saved = dict(s1.DATA_CONFIG)
        s1.DATA_CONFIG.clear()
        s1.DATA_CONFIG.update(data_cfg)
        try:
            train_data, _heldout = s1.build_datasets()
        finally:
            s1.DATA_CONFIG.clear()
            s1.DATA_CONFIG.update(saved)

        for arm in st3.ARMS:
            train_kwargs = st3.resolved_train_config(name, arm)
            t1 = time.time()
            model = train_on_data(
                train_data["frames"], train_data["actions"],
                train_data["shaped"], pellet_xy=train_data["pellet"],
                agent_xy=train_data["agentxy"], valid=train_data["valid"],
                seed=FORMAL_SEED, history=None, log_every=0,
                **train_kwargs)
            value_head, value_info = s1.build_snake_latent_value(
                model, train_data)
            clips = build_model_clips(
                model, value_head, data_cfg, plan_cfg, pseed, ep_len,
                n_episodes)
            per_ep = [c["apples_eaten"] for c in clips]
            mean_apples = float(np.mean(per_ep))
            success_rate = float(np.mean([c["success"] for c in clips]))
            death_rate = float(np.mean([c["death"] for c in clips]))

            run = stored[(name, arm)]
            ps = run["planning"]["latent_value_cem"]
            rec = {
                "per_episode_apples": per_ep,
                "apples_per_episode": mean_apples,
                "success_rate": success_rate,
                "death_rate": death_rate,
                "stored_per_episode_apples": ps["per_episode_apples"],
                "stored_apples_per_episode": ps["apples_per_episode"],
                "stored_success_rate": ps["success_rate"],
                "stored_death_rate": ps["death_rate"],
                "per_episode_exact_match":
                    per_ep == list(ps["per_episode_apples"]),
                "mean_abs_diff": abs(
                    mean_apples - float(ps["apples_per_episode"])),
                "training_seconds": float(time.time() - t1),
                "value_head_final_mse": value_info["final_mse"],
                "stored_value_final_mse": run["metrics"]["value_final_mse"],
            }
            data["reproduction"][f"{name}:{arm}"] = rec
            data["configs"][name]["arms"][arm] = clips
            print(f"[visual] {name:24s} {arm:7s} per_ep={per_ep} "
                  f"mean={mean_apples:.4f} stored={rec['stored_apples_per_episode']:.4f} "
                  f"exact={rec['per_episode_exact_match']} "
                  f"({rec['training_seconds']:.1f}s)", flush=True)

    data["meta"]["extract_seconds"] = float(time.time() - t0)
    return data


# --------------------------------------------------------------------------
# GIF / PNG rendering with Pillow (Chinese labels via Windows font)
# --------------------------------------------------------------------------
BOARD = 176
PGAP = 12
PAD = 16
ARROWS = ["↑", "↓", "←", "→"]
FONT_REG = "C:/Windows/Fonts/msyh.ttc"
FONT_BOLD = "C:/Windows/Fonts/msyhbd.ttc"


def _pil():
    from PIL import Image, ImageDraw, ImageFont
    return Image, ImageDraw, ImageFont


def _font(size, bold=False):
    _, _, ImageFont = _pil()
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)
    except OSError:
        return ImageFont.load_default()


def _hex(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _mix(c1, c2, t):
    a, b = _hex(c1), _hex(c2)
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def _draw_board_pil(draw, x, y, size, clip, state):
    draw.rounded_rectangle([x - 3, y - 3, x + size + 3, y + size + 3],
                           radius=6, fill=(11, 17, 24), outline=(36, 50, 65))
    g = clip["grid"]
    cell = size / g
    gap = max(1.0, cell * 0.09)
    inner = cell - gap
    rad = max(1, min(4, int(round(inner * 0.16))))

    def cell_rect(r, c):
        x0 = x + c * cell + gap / 2
        y0 = y + r * cell + gap / 2
        return [x0, y0, x0 + inner, y0 + inner]

    for r, c in state["apples"]:
        draw.rounded_rectangle(cell_rect(r, c), radius=rad,
                               fill=(228, 87, 86))
        # tiny highlight
        rx0, ry0, rx1, ry1 = cell_rect(r, c)
        hw = max(1, int(inner * 0.2))
        draw.ellipse([rx0 + inner * 0.22, ry0 + inner * 0.22,
                      rx0 + inner * 0.22 + hw, ry0 + inner * 0.22 + hw],
                     fill=(255, 190, 185))
    body = state["body"]
    n = len(body)
    for idx in range(n - 1, 0, -1):
        r, c = body[idx]
        t = idx / max(1, n - 1)
        draw.rounded_rectangle(cell_rect(r, c), radius=rad,
                               fill=_mix("#3f6f98", "#7ab0dc", 1.0 - t))
    if n:
        r, c = body[0]
        draw.rounded_rectangle(cell_rect(r, c), radius=rad,
                               fill=(244, 247, 250))
        # direction indicator: a small dark dot toward the heading
        dr, dc = state["dir"]
        rx0, ry0, rx1, ry1 = cell_rect(r, c)
        cx = (rx0 + rx1) / 2 + dc * inner * 0.2
        cy = (ry0 + ry1) / 2 + dr * inner * 0.2
        dot = max(1.5, inner * 0.10)
        draw.ellipse([cx - dot, cy - dot, cx + dot, cy + dot],
                     fill=(20, 32, 44))


def _gif_panel_labels(config):
    return [
        ("贪心参照（特权）", "#3fb950"),
        ("随机策略", "#9aa7b4"),
        ("Control（无 SADL）", "#4ea1ff"),
        ("SADL 0.01", "#f0883e"),
    ]


def _panel_clips(data, config, ep):
    arms = data["configs"][config]["arms"]
    return [
        data["refs"]["greedy"][ep],
        data["refs"]["random"][ep],
        arms["control"][ep],
        arms["sadl"][ep],
    ]


def _gif_frame(data, config, ep, t, labels):
    Image, ImageDraw, _ = _pil()
    meta = data["meta"]
    pseed = meta["plan_seed"]
    W = PAD * 2 + 4 * BOARD + 3 * PGAP
    H = 326
    img = Image.new("RGB", (W, H), (15, 20, 27))
    draw = ImageDraw.Draw(img)
    f_title = _font(18, True)
    f_sub = _font(11)
    f_label = _font(13, True)
    f_stat = _font(12, True)
    f_status = _font(11)

    draw.text((PAD, 12), "固定苹果贪吃蛇 · Stage 3 真实模型回放",
              font=f_title, fill=(230, 237, 243))
    sub = (f"{config} · seed {meta['formal_seed']} · 回合 #{ep} "
           f"(env seed {pseed + ep}) · 5 个固定苹果，无重生 · 吃完或撞死即结束")
    draw.text((PAD, 39), sub, font=f_sub, fill=(154, 167, 180))

    clips = _panel_clips(data, config, ep)
    max_t = max(len(c["states"]) - 1 for c in clips)
    frame_t = min(t, max_t)
    for idx, ((label, color), clip) in enumerate(zip(labels, clips)):
        x = PAD + idx * (BOARD + PGAP)
        y_board = 88
        sidx = min(frame_t, len(clip["states"]) - 1)
        st = clip["states"][sidx]
        draw.ellipse([x, 67, x + 8, 75], fill=_hex(color))
        draw.text((x + 13, 62), label, font=f_label, fill=(230, 237, 243))
        _draw_board_pil(draw, x, y_board, BOARD, clip, st)
        stat = f"已吃 {st['eaten']}/{clip['n_apples']} · 第 {sidx} 步"
        draw.text((x, 273), stat, font=f_stat, fill=(230, 237, 243))
        finished = sidx >= len(clip["states"]) - 1
        if not finished:
            if st["action"] is None:
                status, sc = "初始状态", (154, 167, 180)
            else:
                status = f"进行中 · 动作 {ARROWS[st['action']]}"
                sc = (210, 153, 34)
                if st["reward"] > 0.5:
                    status += " · 吃到苹果 +1"
                    sc = (63, 185, 80)
        else:
            reason = st["done_reason"]
            if reason == "all_apples":
                status, sc = "吃完所有苹果 · 成功", (63, 185, 80)
            elif reason == "wall":
                status, sc = "撞墙", (248, 81, 73)
            elif reason == "self":
                status, sc = "撞到自己", (248, 81, 73)
            else:
                status, sc = "步数上限", (154, 167, 180)
        draw.text((x, 293), status, font=f_status, fill=sc)
    return img


def build_gif(data, outpath, config, ep):
    Image, _, _ = _pil()
    labels = _gif_panel_labels(config)
    clips = _panel_clips(data, config, ep)
    max_t = max(len(c["states"]) - 1 for c in clips)
    frames = [_gif_frame(data, config, ep, t, labels)
              for t in range(max_t + 1)]
    # Hold the terminal board a little longer, then loop.
    durations = [380] * max_t + [1800]
    frames[0].save(
        outpath, save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=True, disposal=2)
    print(f"[visual] wrote {outpath} ({os.path.getsize(outpath)} bytes, "
          f"{len(frames)} frames)")


def build_greedy_contact(data, outpath, ep=0, n_frames=10):
    Image, ImageDraw, _ = _pil()
    clip = data["refs"]["greedy"][ep]
    states = clip["states"]
    picks = [int(round(i)) for i in np.linspace(0, len(states) - 1, n_frames)]
    board = 128
    gap = 12
    pad = 18
    cols = 5
    rows = 2
    top = 58
    cell_h = board + 34
    W = pad * 2 + cols * board + (cols - 1) * gap
    H = top + rows * cell_h + 10
    img = Image.new("RGB", (W, H), (15, 20, 27))
    draw = ImageDraw.Draw(img)
    draw.text((pad, 12), "贪心参照（特权）· 默认 8×8 / 5 个固定苹果",
              font=_font(17, True), fill=(230, 237, 243))
    pseed = data["meta"]["plan_seed"]
    draw.text((pad, 37),
              f"env seed {pseed + ep} · 每一步走最短路径，吃到全部 5 个苹果结束",
              font=_font(11), fill=(154, 167, 180))
    for k, idx in enumerate(picks):
        row, col = divmod(k, cols)
        x = pad + col * (board + gap)
        y = top + row * cell_h
        st = states[idx]
        _draw_board_pil(draw, x, y, board, clip, st)
        draw.text((x, y + board + 7),
                  f"第 {idx} 步 · 已吃 {st['eaten']}/5",
                  font=_font(11, True), fill=(210, 220, 230))
    img.save(outpath, optimize=True)
    print(f"[visual] wrote {outpath} ({os.path.getsize(outpath)} bytes)")


# --------------------------------------------------------------------------
# Self-contained interactive HTML
# --------------------------------------------------------------------------
HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { color-scheme: light dark; }
  body { margin: 0; font-family: var(--font-sans, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif);
         color: var(--color-text-primary, #e6edf3); font-size: 13px; line-height: 1.45; }
  .wrap { display: flex; flex-direction: column; gap: 10px; }
  h3 { margin: 0 0 2px; font-size: 15px; }
  .sub { margin: 0; color: var(--color-text-secondary, #9aa7b4); font-size: 12px; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
              background: var(--color-background-secondary, rgba(127,127,127,.10));
              border-radius: 10px; padding: 8px 10px; }
  .seg { display: inline-flex; gap: 3px; background: rgba(127,127,127,.14);
         padding: 2px; border-radius: 8px; }
  .seg button { border: 0; background: transparent; color: inherit; padding: 4px 8px;
                border-radius: 6px; font-size: 11.5px; cursor: pointer; white-space: nowrap; }
  .seg button.active { background: var(--color-text-info, #4ea1ff); color: #fff; }
  .btn { border: 1px solid var(--color-border-primary, rgba(127,127,127,.35));
         background: transparent; color: inherit; border-radius: 8px;
         padding: 4px 9px; cursor: pointer; font: inherit; font-size: 12px; }
  .btn.primary { background: var(--color-text-info, #4ea1ff); border-color: transparent; color: #fff; }
  select { font: inherit; font-size: 12px; color: inherit; background: transparent;
           border: 1px solid var(--color-border-primary, rgba(127,127,127,.35));
           border-radius: 7px; padding: 3px 5px; }
  select option { color: #111; }
  input[type=range] { flex: 1 1 110px; min-width: 90px; accent-color: var(--color-text-info, #4ea1ff); }
  .steplabel { font-size: 11.5px; color: var(--color-text-secondary, #9aa7b4);
               min-width: 74px; text-align: right; font-variant-numeric: tabular-nums; }
  .info { display: flex; flex-direction: column; gap: 2px; font-size: 12px; }
  .info .line1 { color: var(--color-text-primary, #e6edf3); }
  .info .line2 { color: var(--color-text-secondary, #9aa7b4); }
  .panels { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }
  @media (max-width: 560px) { .panels { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .panel { background: var(--color-background-secondary, rgba(127,127,127,.10));
           border-radius: 10px; padding: 8px; display: flex; flex-direction: column;
           gap: 4px; min-width: 0; }
  .ptitle { display: flex; align-items: center; gap: 5px; font-weight: 600; font-size: 12px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; flex: none; }
  .psub { font-size: 10.5px; color: var(--color-text-secondary, #9aa7b4); min-height: 14px; }
  canvas.board { width: 100%; height: auto; aspect-ratio: 1 / 1; border-radius: 7px; display: block; }
  .readout { font-size: 11px; color: var(--color-text-secondary, #9aa7b4); min-height: 31px;
             font-variant-numeric: tabular-nums; }
  .readout b { color: var(--color-text-primary, #e6edf3); }
  .tag { display: inline-block; padding: 0 5px; border-radius: 5px; font-size: 10.5px;
         margin-left: 3px; }
  .tag.ok { background: rgba(63,185,80,.18); color: #3fb950; }
  .tag.bad { background: rgba(248,81,73,.16); color: #f85149; }
  .tag.mid { background: rgba(210,153,34,.16); color: #d29922; }
  .legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px;
            color: var(--color-text-secondary, #9aa7b4); }
  .key { display: inline-flex; align-items: center; gap: 4px; }
  .sw { width: 9px; height: 9px; border-radius: 2px; display: inline-block; }
  details { background: var(--color-background-secondary, rgba(127,127,127,.08));
            border-radius: 10px; padding: 7px 10px; }
  summary { cursor: pointer; font-size: 12px; color: var(--color-text-secondary, #9aa7b4); }
  .gallery { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px;
             margin-top: 8px; }
  @media (max-width: 560px) { .gallery { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .gal-item { display: flex; flex-direction: column; gap: 3px; font-size: 10.5px;
              color: var(--color-text-secondary, #9aa7b4); }
  .gal-item canvas { width: 100%; height: auto; aspect-ratio: 1 / 1; border-radius: 6px; }
  .row18 { display: grid; grid-template-columns: 155px 1fr 128px 18px; gap: 8px;
           align-items: center; margin-top: 6px; font-size: 11px; }
  @media (max-width: 560px) { .row18 { grid-template-columns: 112px 1fr 96px 14px; } }
  .name18 { overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
            font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 10.5px; }
  .track18 { position: relative; height: 15px; border-radius: 4px;
             background: rgba(127,127,127,.12); }
  .bar18 { position: absolute; left: 0; height: 6px; border-radius: 3px; }
  .bar18.c { top: 1px; background: #4ea1ff; }
  .bar18.s { bottom: 1px; background: #f0883e; }
  .mark18 { position: absolute; top: 0; bottom: 0; width: 1.5px; background: #b7c3cf; }
  .val18 { font-variant-numeric: tabular-nums; white-space: nowrap; color: var(--color-text-secondary, #9aa7b4); }
  .impr { color: #3fb950; font-weight: 700; }
</style>
</head>
<body>
<div class="wrap">
  <div>
    <h3>固定苹果贪吃蛇 · Stage 3 真实回放</h3>
    <p class="sub">8×8 棋盘、初始长度 3、5 个苹果固定不重生；吃完所有苹果成功，撞墙/撞自己失败。颜色仅用于辨识（模型输入为 32×32 灰阶帧）。</p>
  </div>
  <div class="controls">
    <div class="seg" id="configTabs"></div>
    <label>回合 <select id="epSel"></select></label>
    <button class="btn primary" id="playBtn">▶ 播放</button>
    <button class="btn" id="stepBack">◀</button>
    <button class="btn" id="stepFwd">▶|</button>
    <label>速度 <select id="speedSel"><option value="520">慢</option><option value="260" selected>中</option><option value="110">快</option></select></label>
    <input type="range" id="stepRange" min="0" max="0" value="0">
    <span class="steplabel" id="stepLabel">第 0 步</span>
  </div>
  <div class="info">
    <div class="line1" id="info1"></div>
    <div class="line2" id="info2"></div>
  </div>
  <div class="panels" id="panels"></div>
  <div class="legend">
    <span class="key"><span class="sw" style="background:#f4f7fa"></span>蛇头</span>
    <span class="key"><span class="sw" style="background:#5b8fb9"></span>蛇身</span>
    <span class="key"><span class="sw" style="background:#e45756"></span>苹果（固定）</span>
    <span>贪心参照使用特权坐标，仅作上界；Control 与 SADL 只看到编码帧 + 预测器 + 价值头。</span>
  </div>
  <details>
    <summary>环境变体初始画面（env_grid4 / env_grid16 / env_apples3 / env_apples8）</summary>
    <div class="gallery" id="gallery"></div>
  </details>
  <details>
    <summary>全部 18 个配置的 5 种子均值（planning_apples_per_episode ↑；蓝=Control，橙=SADL，竖线=随机参照）</summary>
    <div id="all18"></div>
  </details>
</div>
<script>
const DEMO = __DEMO_JSON__;
(function () {
  const ARROWS = ["↑", "↓", "←", "→"];
  const REASON = { all_apples: "吃完所有苹果", wall: "撞墙", self: "撞到自己" };
  const PANELS = [
    { key: "greedy", title: "贪心参照（特权）", sub: "直接读取坐标，走最短路", color: "#3fb950" },
    { key: "random", title: "随机策略", sub: "4 个动作均匀随机", color: "#9aa7b4" },
    { key: "control", title: "Control（无 SADL）", sub: "潜空间 CEM 规划", color: "#4ea1ff" },
    { key: "sadl", title: "SADL 0.01", sub: "同配置配对模型", color: "#f0883e" }
  ];
  const SHORT = { default_600: "default_600（中性代表）", action_bias_residual_600: "action_bias_residual_600（唯一改善）" };
  const state = { cfg: DEMO.meta.configs_shown[0], ep: 10, t: 0, playing: false,
                  speed: 260, lastAdvance: 0, holdSince: 0 };

  const $ = (id) => document.getElementById(id);
  const tabsEl = $("configTabs"), epSel = $("epSel"), playBtn = $("playBtn");
  const stepRange = $("stepRange"), stepLabel = $("stepLabel");
  const panelsEl = $("panels"), info1 = $("info1"), info2 = $("info2");

  function fmt(x, d = 4) { return Number(x).toFixed(d); }
  function getClip(key) {
    if (key === "greedy" || key === "random") return DEMO.refs[key][state.ep];
    return DEMO.configs[state.cfg].arms[key][state.ep];
  }
  function panelClips() { return PANELS.map((p) => getClip(p.key)); }
  function maxT() { return Math.max(...panelClips().map((c) => c.states.length - 1)); }
  function reasonText(st) {
    if (!st.done) return null;
    return REASON[st.done_reason] || "步数上限";
  }

  // Build tab buttons.
  DEMO.meta.configs_shown.forEach((cfg) => {
    const b = document.createElement("button");
    b.dataset.cfg = cfg;
    b.textContent = SHORT[cfg] || cfg;
    b.addEventListener("click", () => {
      state.cfg = cfg; state.t = 0; state.holdSince = 0;
      renderAll();
    });
    tabsEl.appendChild(b);
  });
  // Build episode selector.
  for (let i = 0; i < DEMO.meta.n_episodes; i++) {
    const o = document.createElement("option");
    o.value = String(i);
    epSel.appendChild(o);
  }
  epSel.addEventListener("change", () => {
    state.ep = Number(epSel.value); state.t = 0; state.holdSince = 0; renderAll();
  });
  // Build panels.
  PANELS.forEach((p) => {
    const div = document.createElement("div");
    div.className = "panel";
    div.innerHTML =
      '<div class="ptitle"><span class="dot" style="background:' + p.color + '"></span>' + p.title + '</div>' +
      '<div class="psub">' + p.sub + '</div>' +
      '<canvas class="board" width="320" height="320"></canvas>' +
      '<div class="readout"><div class="r1"></div><div class="r2"></div></div>';
    panelsEl.appendChild(div);
    p.el = div;
  });

  function drawBoard(canvas, clip, st) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#0b1118";
    ctx.fillRect(0, 0, W, H);
    const g = clip.grid;
    const pad = Math.max(2, Math.round(W * 0.012));
    const board = W - 2 * pad;
    const cell = board / g;
    const gap = Math.max(1, Math.floor(cell * 0.09));
    const inner = cell - gap;
    const rad = Math.min(5, Math.max(1.5, inner * 0.16));
    function rr(r, c, color) {
      const x = pad + c * cell + gap / 2;
      const y = pad + r * cell + gap / 2;
      ctx.fillStyle = color;
      if (ctx.roundRect) {
        ctx.beginPath(); ctx.roundRect(x, y, inner, inner, rad); ctx.fill();
      } else {
        ctx.fillRect(x, y, inner, inner);
      }
    }
    ctx.fillStyle = "#101923";
    ctx.fillRect(pad, pad, board, board);
    for (const [r, c] of st.apples) rr(r, c, "#e45756");
    const body = st.body;
    const n = body.length;
    for (let i = n - 1; i >= 1; i--) {
      const t = i / Math.max(1, n - 1);
      const light = Math.round(38 + 20 * (1 - t));
      rr(body[i][0], body[i][1], "hsl(208 42% " + light + "%)");
    }
    if (n) {
      rr(body[0][0], body[0][1], "#f4f7fa");
      const [dr, dc] = st.dir;
      const x = pad + body[0][1] * cell + cell / 2 + dc * inner * 0.18;
      const y = pad + body[0][0] * cell + cell / 2 + dr * inner * 0.18;
      ctx.fillStyle = "#14202c";
      ctx.beginPath(); ctx.arc(x, y, Math.max(1.5, inner * 0.09), 0, Math.PI * 2); ctx.fill();
    }
  }

  function updateTabs() {
    [...tabsEl.children].forEach((b) => b.classList.toggle("active", b.dataset.cfg === state.cfg));
  }
  function updateEpisodeOptions() {
    const arms = DEMO.configs[state.cfg].arms;
    [...epSel.options].forEach((o, i) => {
      o.textContent = "#" + i + " (seed " + (DEMO.meta.plan_seed + i) + ") · control " +
        arms.control[i].apples_eaten + " / sadl " + arms.sadl[i].apples_eaten;
    });
    epSel.value = String(state.ep);
  }
  function renderInfo() {
    const m = DEMO.summary18.means[state.cfg];
    const c = m.control, s = m.sadl;
    info1.textContent = "5 种子均值 planning_apples_per_episode ↑：Control " + fmt(c.planning_apples_per_episode) +
      " → SADL " + fmt(s.planning_apples_per_episode) +
      "（随机参照 " + fmt(c.random_apples_per_episode) + "，贪心参照 " + fmt(c.greedy_apples_per_episode) + "）";
    const arms = DEMO.configs[state.cfg].arms;
    const ce = arms.control[state.ep], se = arms.sadl[state.ep];
    const re = DEMO.refs.random[state.ep], ge = DEMO.refs.greedy[state.ep];
    info2.textContent = "当前回合 #" + state.ep + "：Control 吃 " + ce.apples_eaten + "/" + ce.n_apples +
      "，SADL 吃 " + se.apples_eaten + "/" + se.n_apples +
      "，随机 " + re.apples_eaten + "/" + re.n_apples +
      "，贪心 " + ge.apples_eaten + "/" + ge.n_apples +
      "。18 配置配对判定：1 改善 / 0 变差 / 17 无稳定差异。";
  }
  function render() {
    const clips = panelClips();
    const mt = maxT();
    state.t = Math.max(0, Math.min(state.t, mt));
    stepRange.max = String(mt);
    stepRange.value = String(state.t);
    stepLabel.textContent = "第 " + state.t + " / " + mt + " 步";
    PANELS.forEach((p, idx) => {
      const clip = clips[idx];
      const sidx = Math.min(state.t, clip.states.length - 1);
      const st = clip.states[sidx];
      const canvas = p.el.querySelector("canvas");
      drawBoard(canvas, clip, st);
      const r1 = p.el.querySelector(".r1"), r2 = p.el.querySelector(".r2");
      let extra = "";
      if (st.reward > 0.5) extra = " <span class='tag ok'>+1 苹果</span>";
      else if (st.reward < -0.5) extra = " <span class='tag bad'>死亡 −1</span>";
      r1.innerHTML = "已吃 <b>" + st.eaten + "/" + clip.n_apples + "</b> · 第 " + sidx + " 步" + extra;
      const finished = sidx >= clip.states.length - 1;
      if (!finished) {
        if (st.action === null) r2.textContent = "初始状态";
        else r2.innerHTML = "进行中 · 动作 <b>" + ARROWS[st.action] + "</b>";
      } else {
        const ok = st.done_reason === "all_apples";
        r2.innerHTML = (reasonText(st) || "结束") +
          (ok ? ' <span class="tag ok">成功</span>'
              : (st.done_reason ? ' <span class="tag bad">失败</span>' : ' <span class="tag mid">上限</span>'));
      }
    });
  }
  function renderAll() { updateTabs(); updateEpisodeOptions(); renderInfo(); render(); }
  function setPlaying(v) {
    state.playing = v;
    playBtn.textContent = v ? "⏸ 暂停" : "▶ 播放";
    state.lastAdvance = performance.now();
    state.holdSince = 0;
    if (v && state.t >= maxT()) state.t = 0;
    render();
  }
  playBtn.addEventListener("click", () => setPlaying(!state.playing));
  $("stepBack").addEventListener("click", () => {
    setPlaying(false); state.t = Math.max(0, state.t - 1); render();
  });
  $("stepFwd").addEventListener("click", () => {
    setPlaying(false); state.t = Math.min(maxT(), state.t + 1); render();
  });
  stepRange.addEventListener("input", () => {
    setPlaying(false); state.t = Number(stepRange.value); render();
  });
  $("speedSel").addEventListener("change", (e) => { state.speed = Number(e.target.value); });

  function tick(ts) {
    if (state.playing) {
      const mt = maxT();
      if (state.t >= mt) {
        if (!state.holdSince) state.holdSince = ts;
        if (ts - state.holdSince >= 1000) {
          state.t = 0; state.holdSince = 0; state.lastAdvance = ts; render();
        }
      } else if (ts - state.lastAdvance >= state.speed) {
        state.t += 1; state.lastAdvance = ts; render();
      }
    }
    requestAnimationFrame(tick);
  }

  // Gallery of environment variants.
  const gal = $("gallery");
  DEMO.gallery.forEach((g) => {
    const d = document.createElement("div");
    d.className = "gal-item";
    d.innerHTML = '<canvas class="board" width="220" height="220"></canvas><div>' + g.label + '</div>';
    gal.appendChild(d);
    drawBoard(d.querySelector("canvas"), { grid: g.grid, n_apples: g.n_apples }, g.state);
  });

  // Compact 18-config chart.
  const all18 = $("all18");
  const S = DEMO.summary18;
  const scaleMax = 1.0;
  S.order.forEach((name) => {
    const m = S.means[name];
    const c = m.control.planning_apples_per_episode;
    const s = m.sadl.planning_apples_per_episode;
    const r = m.control.random_apples_per_episode;
    const cls = (S.classification[name] && S.classification[name].classification) || "no_stable_difference";
    const mark = cls === "improved" ? '<span class="impr" title="improved">●</span>' : "";
    const row = document.createElement("div");
    row.className = "row18";
    row.innerHTML =
      '<div class="name18" title="' + name + '">' + name + '</div>' +
      '<div class="track18">' +
        '<div class="bar18 c" style="width:' + Math.min(100, c / scaleMax * 100).toFixed(1) + '%"></div>' +
        '<div class="bar18 s" style="width:' + Math.min(100, s / scaleMax * 100).toFixed(1) + '%"></div>' +
        '<div class="mark18" style="left:' + Math.min(100, r / scaleMax * 100).toFixed(1) + '%"></div>' +
      '</div>' +
      '<div class="val18">' + fmt(c, 3) + " → " + fmt(s, 3) + '</div>' +
      '<div>' + mark + '</div>';
    all18.appendChild(row);
  });

  renderAll();
  requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""


def build_html(data, outpath):
    html = HTML_TEMPLATE.replace(
        "__DEMO_JSON__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    with open(outpath, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"[visual] wrote {outpath} ({os.path.getsize(outpath)} bytes)")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--outdir", default=OUTDIR)
    args = parser.parse_args(argv)
    outdir = args.outdir if os.path.isabs(args.outdir) else os.path.join(ROOT, args.outdir)
    os.makedirs(outdir, exist_ok=True)
    clips_path = os.path.join(outdir, "clips.json")
    if args.skip_extract:
        data = json.load(open(clips_path, encoding="utf-8"))
    else:
        data = extract()
        with open(clips_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, separators=(",", ":"))
        print(f"[visual] wrote {clips_path} ({os.path.getsize(clips_path)} bytes)")

    build_html(data, os.path.join(outdir, "index.html"))
    build_gif(data, os.path.join(outdir, "snake_default_600_ep10.gif"),
              "default_600", 10)
    build_gif(data, os.path.join(outdir, "snake_action_bias_ep4.gif"),
              "action_bias_residual_600", 4)
    build_greedy_contact(data, os.path.join(outdir, "snake_greedy_ep0.png"), ep=0)


if __name__ == "__main__":
    main()
