"""Exploratory reduced-budget Snake pilot for the opt-in CNN architecture.

NOT a pre-registered formal experiment.  Purpose: after the CNN architecture
(``architecture="cnn"``) passed the interface / finite-difference checks in
``tests/test_cnn_architecture.py``, run a small 3-arm x 3-seed training
comparison on the frozen Snake setup to see whether the pieces integrate in a
real training loop and to collect descriptive numbers:

  * cnn_baseline:     CNN trainer defaults (JEPA MSE + reward/dec/pellet/
                      agenth + done BCE, no SIGReg, no SADL)
  * cnn_sigreg:       + sigreg_weight=0.03
  * cnn_sigreg_sadl:  + sigreg_weight=0.03 + SADL (same geometry as
                      snake_sadl_compare.ARMS["sigreg_sadl"])

Budget is reduced relative to the frozen Stage 1 config (steps=200,
batch=32 instead of 600/128) because the pure-NumPy CNN is ~15x slower per
step than the MLP on this host; with 3 seeds per arm the pilot has no
statistical power and must not be read as evidence about downstream effects.
Data, held-out split, probes, value head, planners and metric definitions are
reused unchanged from ``examples/snake_sadl_compare.py``; the only added
evaluation is the CNN-only ``done`` head (BCE / accuracy / balanced accuracy
on held-out valid transitions).

Run (single-thread BLAS; pure numpy)::

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python examples/snake_cnn_sadl_pilot.py --overwrite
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
from tiny_jepa import SADLRegularizer  # noqa: E402
from tiny_jepa.model import TinyJEPA, one_hot  # noqa: E402
from tiny_jepa.sigreg import SIGReg  # noqa: E402
from tiny_jepa.train import _done_from_valid, train_on_data  # noqa: E402

STAGE = "snake_cnn_pilot"

PILOT_TRAIN_CONFIG = {
    "steps": 200,
    "batch": 32,
    "lr": 3e-4,
    "reward_weight": 2.0,
    "dec_weight": 0.25,
    "variance_weight": 1.0,
    "rollout_steps": 0,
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

PILOT_ARMS = {
    "cnn_baseline": {},
    "cnn_sigreg": {"sigreg_weight": 0.03},
    "cnn_sigreg_sadl": dict(s1.ARMS["sigreg_sadl"]),
}
ARM_ORDER = ["cnn_baseline", "cnn_sigreg", "cnn_sigreg_sadl"]
PILOT_SEEDS = [501, 502, 503]

HASHED_FILES = [
    "tiny_jepa/cnn.py",
    "tiny_jepa/model.py",
    "tiny_jepa/train.py",
    "tiny_jepa/ppo.py",
    "tiny_jepa/planning_latent.py",
    "examples/snake_sadl_compare.py",
    "examples/snake_cnn_sadl_pilot.py",
]

# Evaluation-time encode chunk size.  Conv2d caches its im2col matrix for
# backward; on the full 2184-transition training set one forward pass holds
# >1 GiB of float32 intermediates, and 9 parallel workers exhausted memory.
# Chunking only the evaluation-time encode_batch /
# encode_with_hidden_batch calls (training batch is 32) keeps results within
# float32 GEMM rounding while running in a few hundred MB per worker.
EVAL_ENCODE_CHUNK = 256


def enable_chunked_encoding(model, chunk=EVAL_ENCODE_CHUNK):
    """Chunk large ``encode_batch`` / ``encode_with_hidden_batch`` calls."""
    orig_batch = model.encode_batch
    orig_hidden = model.encode_with_hidden_batch

    def encode_batch(frames):
        frames = np.asarray(frames, dtype=np.float32)
        if frames.shape[0] <= chunk:
            return orig_batch(frames)
        return np.concatenate([
            orig_batch(frames[i:i + chunk])
            for i in range(0, frames.shape[0], chunk)], axis=0)

    def encode_with_hidden_batch(frames):
        frames = np.asarray(frames, dtype=np.float32)
        if frames.shape[0] <= chunk:
            return orig_hidden(frames)
        parts = [orig_hidden(frames[i:i + chunk])
                 for i in range(0, frames.shape[0], chunk)]
        return (np.concatenate([p[0] for p in parts], axis=0),
                np.concatenate([p[1] for p in parts], axis=0))

    model.encode_batch = encode_batch
    model.encode_with_hidden_batch = encode_with_hidden_batch
    return model

# (key, Chinese label, direction) with direction "up" (higher better),
# "down" (lower better) or None (descriptive only).
REPORT_SECTIONS = [
    ("训练过程（最后一步 / 200 步统计）", [
        ("train_loss_final", "训练总损失", "down"),
        ("train_pred_final", "JEPA 预测 MSE", "down"),
        ("train_rew_final", "奖励头损失", "down"),
        ("train_dec_final", "解码重建损失", "down"),
        ("train_sig_final", "SIGReg 损失", "down"),
        ("train_sadl_loss_final", "SADL 供给损失", "down"),
        ("train_bridge_active_fraction", "训练桥激活比例", "up"),
        ("train_uses_excitation_given_active", "激活时激发供给占比", "up"),
        ("train_q_final", "训练末 q", "up"),
        ("train_k_final", "训练末 k", "up"),
        ("train_k_exc_final", "训练末 k_exc", "up"),
        ("train_k_tr_final", "训练末 k_tr", "up"),
        ("train_sadl_gap_max", "训练最大 sadl_gap", "down"),
        ("train_done_final", "done 头 BCE", "down"),
        ("train_done_acc_final", "done 头训练准确率", "up"),
    ]),
    ("表示几何（held-out 访问态）与 SADL 评估诊断", [
        ("h_effective_rank", "H 有效秩", "up"),
        ("z_effective_rank", "Z 有效秩", "up"),
        ("h_top_eigen_share", "H 第一特征值占比", "down"),
        ("z_top_eigen_share", "Z 第一特征值占比", "down"),
        ("h_centered_energy_fraction", "H 中心化能量占比", "up"),
        ("z_centered_energy_fraction", "Z 中心化能量占比", "up"),
        ("h_std_mean", "H 维度标准差均值", None),
        ("z_std_mean", "Z 维度标准差均值", None),
        ("q_reg", "评估 q_reg", "up"),
        ("q_exc", "评估 q_exc", "up"),
        ("q", "评估 q", "up"),
        ("k_exc", "评估 k_exc", "up"),
        ("k_tr", "评估 k_tr", "up"),
        ("k", "评估 k", "up"),
        ("bridge_active", "评估桥激活(0/1)", "up"),
        ("sadl_gap", "评估 sadl_gap", "down"),
        ("sadl_loss", "评估 SADL 损失", "down"),
    ]),
    ("线性探针 R²（H）", [
        ("probe_h_head_row_r2", "头行", "up"),
        ("probe_h_head_col_r2", "头列", "up"),
        ("probe_h_direction_r2", "方向", "up"),
        ("probe_h_length_r2", "长度", "up"),
        ("probe_h_nearest_apple_row_r2", "最近苹果行", "up"),
        ("probe_h_nearest_apple_col_r2", "最近苹果列", "up"),
        ("probe_h_apples_left_r2", "剩余苹果数", "up"),
    ]),
    ("线性探针 R²（Z）", [
        ("probe_z_head_row_r2", "头行", "up"),
        ("probe_z_head_col_r2", "头列", "up"),
        ("probe_z_direction_r2", "方向", "up"),
        ("probe_z_length_r2", "长度", "up"),
        ("probe_z_nearest_apple_row_r2", "最近苹果行", "up"),
        ("probe_z_nearest_apple_col_r2", "最近苹果列", "up"),
        ("probe_z_apples_left_r2", "剩余苹果数", "up"),
    ]),
    ("预测与辅助头（held-out）", [
        ("pred_norm_mse", "归一化预测误差 pred_mse/copy_mse", "down"),
        ("pred_mse_1step", "1 步预测 MSE", "down"),
        ("copy_latent_mse_1step", "copy 基线 MSE", "down"),
        ("pellet_err_px", "苹果位置误差(px)", "down"),
        ("agent_err_px", "头位置误差(px)", "down"),
        ("reward_mse", "奖励头 MSE", "down"),
        ("reward_corr", "奖励头相关", "up"),
        ("action_explained_latent_variance_fraction",
         "动作可解释潜变量方差比例", "up"),
        ("predictor_action_to_state_variance_ratio",
         "预测器动作/状态方差比", "up"),
        ("done_bce", "done 头 BCE", "down"),
        ("done_acc", "done 头准确率", "up"),
        ("done_balanced_acc", "done 头平衡准确率", "up"),
        ("done_recall", "done 头正类召回", "up"),
        ("done_specificity", "done 头负类特异度", "up"),
        ("done_positive_rate", "终局转移占比", None),
    ]),
    ("价值头与规划（held-out / 24 局固定种子）", [
        ("value_final_mse", "LatentValue 末步训练 MSE", "down"),
        ("value_real_corr", "V(z_t) 与真实 nearness 相关", "up"),
        ("value_imag1_corr", "V(pred(z_t,a)) 与下一步 nearness 相关", "up"),
        ("planning_apples_per_episode", "CEM 规划 每局苹果数", "up"),
        ("planning_success_rate", "CEM 规划 成功率", "up"),
        ("planning_death_rate", "CEM 规划 死亡率", "down"),
        ("planning_mean_steps", "CEM 规划 平均步数", None),
        ("random_apples_per_episode", "随机策略 每局苹果数", "up"),
        ("random_success_rate", "随机策略 成功率", "up"),
        ("random_death_rate", "随机策略 死亡率", "down"),
        ("greedy_apples_per_episode", "贪心参考 每局苹果数", "up"),
        ("greedy_success_rate", "贪心参考 成功率", "up"),
    ]),
]


def _git_commit():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
            text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def file_hashes():
    return {rel: _sha256(os.path.join(ROOT, rel)) for rel in HASHED_FILES}


def param_counts():
    m = TinyJEPA(latent_dim=128, n_actions=s1.N_ACTIONS,
                 architecture="cnn", seed=0)
    counts = {}
    for name, net in m.nets.items():
        counts[name] = int(sum(np.asarray(p).size
                               for p, _ in net.params_and_grads()))
    counts["total"] = int(sum(counts.values()))
    return counts


def _mlp_param_total():
    m = TinyJEPA(latent_dim=32, n_actions=s1.N_ACTIONS,
                 architecture="mlp", seed=0)
    return int(sum(np.asarray(p).size for net in m.nets.values()
                   for p, _ in net.params_and_grads()))


def sanity_checks(result):
    """Checks that hold by construction and catch integration mistakes."""
    runs = result["arms"]
    out = {}
    if "cnn_sigreg" in runs and "cnn_sigreg_sadl" in runs:
        a = {r["seed"]: r for r in runs["cnn_sigreg"]["runs"]}
        b = {r["seed"]: r for r in runs["cnn_sigreg_sadl"]["runs"]}
        diagnostics = {"train_q_final", "train_k_final",
                       "train_k_exc_final", "train_k_tr_final"}
        checks = []
        for seed in sorted(set(a) & set(b)):
            frac = float(b[seed]["metrics"].get(
                "train_bridge_active_fraction", 0.0))
            if frac != 0.0:
                continue
            ma, mb = a[seed]["metrics"], b[seed]["metrics"]
            keys = [k for k in ma if k not in diagnostics]
            mism = [k for k in keys if ma[k] != mb.get(k)]
            checks.append({
                "seed": int(seed),
                "train_bridge_active_fraction": frac,
                "metrics_compared": int(len(keys)),
                "mismatches": mism,
            })
        out["sadl_inactive_noop"] = {
            "description": (
                "Seeds where cnn_sigreg_sadl had train_bridge_active_fraction "
                "== 0; every metric except the SADL-only training diagnostic "
                "fields (train_q_final, train_k_final, train_k_exc_final, "
                "train_k_tr_final) should match cnn_sigreg exactly."),
            "checks": checks,
        }
    return out


def _extra_history_summary(hist):
    out = {}
    for key in ("done", "done_acc"):
        vals = [float(h[key]) for h in hist if key in h]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out[f"final_{key}"] = float(arr[-1])
            out[f"mean_{key}"] = float(arr.mean())
    return out


def done_head_diagnostics(model, heldout):
    """CNN-only done head on all held-out valid transitions."""
    vi, vt = s1.valid_transition_indices(heldout)
    flat = heldout["frames"][vi, vt]
    actions = heldout["actions"][vi, vt]
    z = model.encode_batch(flat)
    pa = np.concatenate(
        [z, one_hot(actions, model.n_actions)], axis=1)
    logits = np.asarray(
        model.nets["done"].forward(pa), dtype=np.float64).ravel()
    y = _done_from_valid(heldout["valid"])[vi, vt].astype(np.float64)
    bce = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
    pred = logits > 0.0
    pos = y > 0.5
    acc = float(np.mean(pred == pos))
    pos_rate = float(np.mean(pos))
    recall = float(np.mean(pred[pos])) if pos.any() else float("nan")
    spec = float(np.mean(~pred[~pos])) if (~pos).any() else float("nan")
    bal = (0.5 * (recall + spec)
           if np.isfinite(recall) and np.isfinite(spec) else float("nan"))
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0)))
    return {
        "done_bce": bce,
        "done_acc": acc,
        "done_balanced_acc": bal,
        "done_positive_rate": pos_rate,
        "done_recall": recall,
        "done_specificity": spec,
        "done_prob_pos_mean":
            float(np.mean(prob[pos])) if pos.any() else float("nan"),
        "done_prob_neg_mean":
            float(np.mean(prob[~pos])) if (~pos).any() else float("nan"),
        "done_transitions": int(len(y)),
        "done_positives": int(pos.sum()),
    }


def run_one(seed, arm, steps=None, batch=None):
    if arm not in PILOT_ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    t0 = time.time()
    train_data, heldout = s1.build_datasets()
    hist = []
    kwargs = dict(PILOT_TRAIN_CONFIG)
    if steps is not None:
        kwargs["steps"] = int(steps)
    if batch is not None:
        kwargs["batch"] = int(batch)
    kwargs.update(PILOT_ARMS[arm])
    model = train_on_data(
        train_data["frames"], train_data["actions"], train_data["shaped"],
        pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
        valid=train_data["valid"], seed=seed, history=hist,
        log_every=0, **kwargs)
    train_seconds = time.time() - t0
    enable_chunked_encoding(model)
    t1 = time.time()
    eval_reg = SADLRegularizer(SIGReg(model.latent_dim, m=128, seed=0))
    enc, _ = s1.encoder_diagnostics(model, heldout, eval_reg)
    done_diag = done_head_diagnostics(model, heldout)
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
    hsum.update(_extra_history_summary(hist))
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


def compute_contrasts(result):
    runs = result["arms"]
    out = {}
    pairs = [
        ("cnn_baseline", "cnn_sigreg"),
        ("cnn_sigreg", "cnn_sigreg_sadl"),
        ("cnn_baseline", "cnn_sigreg_sadl"),
    ]
    for a, b in pairs:
        if a not in runs or b not in runs:
            continue
        by_seed_a = {r["seed"]: r for r in runs[a]["runs"]}
        by_seed_b = {r["seed"]: r for r in runs[b]["runs"]}
        seeds = sorted(set(by_seed_a) & set(by_seed_b))
        keys = sorted({
            k for s in seeds for k, v in by_seed_a[s]["metrics"].items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)})
        metrics = {}
        for key in keys:
            diffs = []
            for s in seeds:
                va = by_seed_a[s]["metrics"].get(key)
                vb = by_seed_b[s]["metrics"].get(key)
                if (isinstance(va, (int, float))
                        and isinstance(vb, (int, float))
                        and not isinstance(va, bool)
                        and not isinstance(vb, bool)
                        and np.isfinite(va) and np.isfinite(vb)):
                    diffs.append(float(va) - float(vb))
            if diffs:
                metrics[key] = {
                    "diffs": diffs,
                    "mean_diff": float(np.mean(diffs)),
                    "n_positive": int(sum(d > 0 for d in diffs)),
                    "n_negative": int(sum(d < 0 for d in diffs)),
                    "n": len(diffs),
                }
        out[f"{a}_minus_{b}"] = {
            "a": a, "b": b, "diff_definition": "a - b", "metrics": metrics}
    return out


def _nonfinite_paths(obj, prefix=""):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(_nonfinite_paths(v, f"{prefix}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.extend(_nonfinite_paths(v, f"{prefix}[{i}]"))
    elif isinstance(obj, (float, np.floating)):
        if not np.isfinite(obj):
            out.append(prefix)
    return out


def _fmt(stat):
    if stat is None:
        return "—"
    return f"{stat['mean']:.4f} ± {stat['std']:.4f}"


def _dir_sym(direction):
    return {"up": " ↑", "down": " ↓", None: ""}[direction]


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
    add("# Snake CNN Action-Conditioned JEPA 探索性预实验报告")
    add("")
    add("> **性质声明（先读）**：本报告是**缩减预算的探索性预实验**"
        "（3 个 arm × 3 个 seed，steps=200，batch=32），**不是预注册正式实验**，"
        "没有统计功效，不构成显著性结论，也不构成“SADL/表示健康改善导致下游"
        "任务提升”的证据。目的是：在 CNN 架构通过接口与数值梯度校验后，验证"
        "训练/评估/规划全链路可接入，并给出描述性对照数字。")
    add("")
    add("## 0. 配置与可复现信息")
    add("")
    add(f"- 生成时间 (UTC): {meta['created_utc']}")
    add(f"- git HEAD: `{meta['git_commit']}`（工作区含未提交改动；"
        "以下文件 sha256 见 `results.json`）")
    add(f"- 环境: Python {meta['python']}, NumPy {meta['numpy']}, "
        f"{meta['platform']}")
    add(f"- 训练配置: `{json.dumps(result['train_config'], sort_keys=True)}`")
    add(f"- 数据/评估配置（沿用 frozen Stage 1）: "
        f"DATA_CONFIG `{json.dumps(result['data_config'], sort_keys=True)}`；"
        f"PRED_SAMPLES={result['pred_samples']}, PRED_SEED={result['pred_seed']}；"
        f"VALUE_CONFIG `{json.dumps(result['value_config'], sort_keys=True)}`；"
        f"PLAN_CONFIG `{json.dumps(result['plan_config'], sort_keys=True)}`")
    add(f"- 参数分布（CNN, default, n_actions=4）: "
        + ", ".join(f"{k}={v}" for k, v in result["param_counts"].items()))
    add(f"- 对照 MLP 默认架构参数（n_actions=4）: "
        f"{result['meta'].get('mlp_default_param_count')}")
    add(f"- 数据集统计: `{json.dumps(result['data_stats'], sort_keys=True)}`")
    add(f"- 评估编码分块: `eval_encode_chunk={result['eval_encode_chunk']}`"
        "（仅评估期的大 batch encode 分块；训练 batch=32 不分块；"
        "分块只影响 float32 GEMM 舍入 ~1e-6 量级）")
    add("")
    add("## 1. 结果汇总（均值 ± 样本标准差，n=3 seeds）")
    add("")
    add("方向符号：↑ 越大越好，↓ 越小越好；无符号项仅作描述。"
        "方向沿用 Stage 3 预注册指标方向；`done_*`、`probe_z_*` 等 CNN/补充"
        "指标方向为直观标注，不参与任何门槛判断。")
    add("")
    add("注：`cnn_baseline` 与 `cnn_sigreg` 不启用 SADL 模块，训练日志中的 "
        "`q`/`k`/`bridge_active`/`sadl*` 诊断字段不会被计算，汇总表中按 "
        "frozen `history_summary` 约定显示为 0，**不代表几何桥关闭**；"
        "评估期 `bridge_active` 等由 frozen 诊断在所有 arm 上单独计算。")
    add("")
    arm_header = "| 指标 | " + " | ".join(
        f"{arm} (mean ± std)" for arm in result["arm_order"]) + " |"
    arm_sep = "|---|" + "---|" * len(result["arm_order"])
    for section, metrics in REPORT_SECTIONS:
        add(f"### {section}")
        add("")
        add(arm_header)
        add(arm_sep)
        for key, label, direction in metrics:
            row = [f"{label}{_dir_sym(direction)} (`{key}`)"]
            for arm in result["arm_order"]:
                row.append(_fmt(result["summary"][arm].get(key)))
            add("| " + " | ".join(row) + " |")
        add("")
    add("## 2. 逐种子数值（关键指标）")
    add("")
    key_metrics = [
        ("pred_norm_mse", "↓"),
        ("done_bce", "↓"),
        ("done_balanced_acc", "↑"),
        ("planning_apples_per_episode", "↑"),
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
        "pred_norm_mse", "done_bce", "done_acc", "done_balanced_acc",
        "planning_apples_per_episode", "h_effective_rank",
        "z_effective_rank", "bridge_active", "train_bridge_active_fraction",
        "q", "k", "sadl_gap",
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
    cnn_total = result["param_counts"]["total"]
    mlp_total = result["meta"].get("mlp_default_param_count")
    all_metrics = [r["metrics"] for arm in result["arm_order"]
                   for r in result["arms"][arm]["runs"]]
    pred_norms = [m.get("pred_norm_mse") for m in all_metrics
                  if m.get("pred_norm_mse") is not None]
    pred_norm_note = ""
    if pred_norms and min(pred_norms) > 1.0:
        pred_norm_note = (
            f"，所有运行的 `pred_norm_mse` 仍大于 1（最小 {min(pred_norms):.3f}，"
            "预测误差高于 copy-z_t 基线）")
    add("- **阶段 2（表示/预测/规划描述性对比）**：见第 1–3 节。CNN 模型参数"
        f"（n_actions=4）为 {cnn_total:,}（测试里默认 n_actions=5 的构造口径为 "
        f"477,606），MLP 默认架构（n_actions=4）为 {mlp_total:,}；本预实验仅 "
        f"{result['train_config']['steps']} 步 × batch "
        f"{result['train_config']['batch']}，属于欠训练预算{pred_norm_note}；"
        "CEM 规划苹果数明显低于贪心参考（5.0）且接近或低于随机参考，"
        "各组差异混杂初始化、随机采样和低预算，不能外推为架构或正则化优劣。")
    sadl_runs = result["arms"].get("cnn_sigreg_sadl", {}).get("runs", [])
    if sadl_runs:
        parts = ", ".join(
            f"seed {r['seed']}={r['metrics']['train_bridge_active_fraction']:.3f}"
            for r in sorted(sadl_runs, key=lambda x: x["seed"]))
        add("- **SADL 实际激活情况**：`cnn_sigreg_sadl` 训练期桥激活步比例为 "
            f"{parts}（n={len(sadl_runs)}，steps="
            f"{result['train_config']['steps']}）。桥未激活时 SADL 不产生"
            "损失/梯度，该预实验多数步处于 no-op，因此**不能据此评价 SADL 的"
            "效果**，只能确认接口、门控与无梯度退化行为正确。")
    noop = result.get("sanity_checks", {}).get("sadl_inactive_noop", {})
    for chk in noop.get("checks", []):
        add(f"- **一致性自检（no-op）**：seed {chk['seed']} 训练桥全程未激活，"
            f"`cnn_sigreg_sadl` 与 `cnn_sigreg` 除训练 q/k 诊断字段外的 "
            f"{chk['metrics_compared']} 项指标差异数 = "
            f"{len(chk['mismatches'])}"
            + (f"（{chk['mismatches'][:5]}）" if chk["mismatches"] else ""))
    add("- **阶段 3（结论边界）**：即使某组有效秩/桥激活更高，也不等于预测误差"
        "或规划表现更好；请分别看 `pred_norm_mse`、规划 `apples_per_episode` "
        "与随机/贪心参考。本预实验不改变 Stage 1–3 关于 MLP 的既有结论。")
    add("- 规划参考：`random` 与 `greedy_reference` 在同一 24 局固定种子上"
        "评估；CEM 规划器只看到 `encode` + `pred`（严格视图，无奖励/特权信息）。")
    add("")
    return "\n".join(lines) + "\n"


def run_experiment(seeds, arms, jobs=0, steps=None, batch=None):
    t0 = time.time()
    train_data, heldout = s1.build_datasets()
    data_stats = {
        "train": s1.dataset_stats(train_data),
        "heldout": s1.dataset_stats(heldout),
    }
    result = {
        "stage": STAGE,
        "exploratory": True,
        "note": ("Reduced-budget exploratory pilot of the opt-in CNN "
                 "architecture; not pre-registered, n=3 seeds, no "
                 "significance claims."),
        "meta": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": _git_commit(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "file_hashes": file_hashes(),
            "mlp_default_param_count": _mlp_param_total(),
            "thread_env": {k: os.environ.get(k) for k in (
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS")},
        },
        "data_config": s1.DATA_CONFIG,
        "train_config": dict(PILOT_TRAIN_CONFIG),
        "arms_config": PILOT_ARMS,
        "value_config": s1.VALUE_CONFIG,
        "plan_config": s1.PLAN_CONFIG,
        "pred_samples": s1.PRED_SAMPLES,
        "pred_seed": s1.PRED_SEED,
        "probe_ridge": s1.PROBE_RIDGE,
        "eval_encode_chunk": EVAL_ENCODE_CHUNK,
        "seeds": list(seeds),
        "arm_order": list(arms),
        "param_counts": param_counts(),
        "data_stats": data_stats,
        "arms": {arm: {"runs": []} for arm in arms},
    }
    tasks = [(seed, arm, steps, batch) for seed in seeds for arm in arms]
    max_workers = int(jobs) if jobs else min(len(tasks), os.cpu_count() or 1)
    max_workers = max(1, min(max_workers, len(tasks)))
    print(f"[{STAGE}] {len(tasks)} runs, jobs={max_workers}, "
          f"steps={steps or PILOT_TRAIN_CONFIG['steps']}, "
          f"batch={batch or PILOT_TRAIN_CONFIG['batch']}", flush=True)
    if max_workers == 1:
        done_runs = []
        for spec in tasks:
            ts = time.time()
            run = _run_task(spec)
            print(f"[{STAGE}] seed={run['seed']} arm={run['arm']} "
                  f"pred_norm={run['metrics']['pred_norm_mse']:.4f} "
                  f"plan={run['metrics']['planning_apples_per_episode']:.3f} "
                  f"bridge_train="
                  f"{run['metrics']['train_bridge_active_fraction']:.3f} "
                  f"({time.time()-ts:.1f}s)", flush=True)
            done_runs.append(run)
    else:
        done_runs = []
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_run_task, spec): spec for spec in tasks}
            for fut in as_completed(futures):
                run = fut.result()
                print(f"[{STAGE}] seed={run['seed']} arm={run['arm']} "
                      f"pred_norm={run['metrics']['pred_norm_mse']:.4f} "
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
    result["contrasts"] = compute_contrasts(result)
    result["sanity_checks"] = sanity_checks(result)
    result = _jsonable(result)
    nonfinite = _nonfinite_paths({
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
    parser.add_argument("--seeds", default=",".join(map(str, PILOT_SEEDS)))
    parser.add_argument("--arms", default=",".join(ARM_ORDER))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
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
        if arm not in PILOT_ARMS:
            raise SystemExit(f"unknown arm {arm!r}; choose from {ARM_ORDER}")

    result = run_experiment(seeds, arms, jobs=args.jobs, steps=args.steps,
                            batch=args.batch)
    for p in (out_path, report_path):
        os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, allow_nan=True)
    report = render_report(result)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[{STAGE}] wrote {out_path} and {report_path} "
          f"nonfinite={result['nonfinite_count']} "
          f"wall={result['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
