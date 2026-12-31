# Tiny-JEPA-SADL

**纯 NumPy、零依赖的 Action-Conditioned JEPA 世界模型 + 固定苹果贪吃蛇主环境上的 SADL 对照实验。**

本仓库基于 [OpenSourceRulesz/tiny-jepa](https://github.com/OpenSourceRulesz/tiny-jepa) 改造：保留原版 MLP 路径与旧 checkpoint 兼容，加入可选的 **CNN Action-Conditioned JEPA**、显式 **H / Z** 表征接口、**EMA Target Encoder**、动作嵌入残差预测器，以及可开关的 SIGReg / SADL 正则。

> 当前分支：`feature/cnn-action-jepa`
> 完整结构图与逐项指标：[`docs/model_structure_and_results.md`](docs/model_structure_and_results.md)

---

## 0. 核心结论

1. **CNN 世界模型已经训好**：完整预算（每次 76,800 样本，等于 Stage 1 的 `600×128`）后，9/9 个 CNN 模型 held-out `pred_norm_mse ↓` 为 **0.553–0.594**（全部 <1，预测器优于 copy 基线；缩减预算 pilot 为 2.29–3.12），`done_balanced_acc ↑` 为 **0.743–0.764**（pilot ≈0.50）。
2. **规划仍是明确短板**：CEM 潜空间规划每局苹果数 ↑ 为 0.40–0.61，低于随机策略 0.667，成功率 0%；1 步预测变好没有转化为下游规划收益。
3. **SADL 改善表示几何，但没有稳定改善预测/下游**：Snake Stage 1–3（MLP，含 180 次配对运行）与完整预算 CNN 对照均显示有效秩↑、桥激活↑，但 `pred_norm_mse ↓` 无稳定改善、规划无稳定提升；不能把表示健康当作任务效果。

---

## 1. 当前模型结构

![CNN Action-Conditioned JEPA 结构](docs/model_structure_cnn.svg)

- **Observation**：32×32 灰度帧（8×8 棋盘，每格 4px；`to_patches` 成 4×4 个 8×8 patch 后由 CNN 还原为 NCHW 图像）。
- **CNN Encoder（H）**：Conv(1→32, k3, s1)-GroupNorm(4)-ReLU → Conv(32→64, k3, s2)-GroupNorm(8)-ReLU → Conv(64→96, k3, s2)-GroupNorm(8)-ReLU → 全局平均池化 → Linear(96→128)-LayerNorm = **H（128 维）**。
- **Projector（Z）**：Linear(128→128)-GELU-Linear(128→128)-LayerNorm = **Z（128 维）**；H 与 Z 显式分离。
- **Action-Conditioned Residual Predictor**：`e = ActionEmbedding(a_t)`（4→32）；`[z_t | e]`（160）→ Linear 160→256-SiLU → Linear 256→256-SiLU（H_pred）→ Linear 256→128 得 `δ`；`ẑ_{t+1} = LayerNorm(z_t + δ)`。
- **EMA Target Encoder**：online CNN 编码器的同结构克隆，`m=0.99`，stop-grad；目标为 `z^EMA_{t+1}`。
- **辅助头（读 Z / [z|a]）**：Reward（MSE ×2.0）、Done（BCE ×0.5）、Decoder（重构 patches，MSE ×0.25）、Pellet / Agent（位置 MSE ×1.0）。
- **可选正则**：`SIGReg(Z) ×0.03`；SADL 位于 `H→Z` 桥（`sadl_weight=0.01`），仅向 H 单侧写入梯度，**不新增参数**，默认关闭。
- **规划**：`LatentValue V(z)`（128→64→1 回归 nearness）+ CEM（horizon=4、samples=64、elite=16、iters=3，严格视图仅可访问 `encode + pred`）。

参数规模（`n_actions=4`，Snake 口径）：

| 模块 | 参数量 |
|---|---:|
| `enc`（CNN Encoder + Projector） | 120,544 |
| `pred`（残差 Predictor） | 140,320 |
| `reward` / `done` | 17,153 × 2 |
| `dec` | 148,608 |
| `pellet` / `agenth` | 16,770 × 2 |
| **CNN 总计** | **477,318** |
| 对照：原版 MLP 默认架构 | 219,333 |

---

## 2. 完整预算 CNN 结果（3 arms × 3 seeds）

- 数据：frozen Snake Stage 1 设置（训练 128 episodes × 32 步，2,184 个有效转移；held-out 32 episodes × 32 步，593 个有效转移；8×8 棋盘、5 个苹果、4 个动作）。
- 预算：`batch=64 × 1200 步 = 76,800 样本`，与 `600×128` 总样本预算等价（未缩减）；`lr=1e-3`、warmup 120 + cosine；`pred_target="ema"`、`pred_residual=True`、`rollout_steps=0`；单线程 BLAS。
- 正式种子：601、602、603（3 seeds）；9/9 运行完成，非有限数值 0。
- 三个 arm：`cnn_baseline` / `cnn_sigreg`（+SIGReg 0.03）/ `cnn_sigreg_sadl`（+SIGReg 0.03 + SADL）。

均值 ± 样本标准差（n=3）；↑ 越大越好，↓ 越小越好：

| 指标（方向） | `cnn_baseline` | `cnn_sigreg` | `cnn_sigreg_sadl` |
|---|---:|---:|---:|
| `pred_norm_mse ↓` | **0.5726 ± 0.0160** | **0.5757 ± 0.0182** | **0.5788 ± 0.0222** |
| `pred_mse_1step ↓` | 0.1779 ± 0.0134 | 0.1671 ± 0.0099 | 0.1729 ± 0.0027 |
| `copy_latent_mse_1step ↓` | 0.3112 ± 0.0319 | 0.2907 ± 0.0246 | 0.2991 ± 0.0164 |
| `done_balanced_acc ↑` | 0.7430 ± 0.0236 | 0.7641 ± 0.0295 | 0.7641 ± 0.0153 |
| `done_recall ↑` | 0.4896 ± 0.0477 | 0.5313 ± 0.0625 | 0.5313 ± 0.0313 |
| `reward_corr ↑` | 0.6366 ± 0.0097 | 0.6300 ± 0.0192 | 0.6304 ± 0.0020 |
| `value_real_corr ↑` | 0.6977 ± 0.0086 | 0.7068 ± 0.0036 | 0.6918 ± 0.0077 |
| `value_imag1_corr ↑` | 0.4582 ± 0.0780 | 0.5162 ± 0.0059 | 0.4850 ± 0.0124 |
| `h_effective_rank ↑` | 5.8053 ± 0.4577 | 6.0305 ± 0.0313 | **6.5289 ± 0.1860** |
| `z_effective_rank ↑` | 4.6006 ± 0.4547 | 4.6790 ± 0.3624 | **4.9087 ± 0.2818** |
| `train_bridge_active_fraction ↑`（仅 SADL 臂） | — | — | **0.8850 ± 0.0224** |
| `planning_apples_per_episode ↑` | 0.4028 ± 0.1684 | 0.6111 ± 0.0636 | 0.4306 ± 0.1273 |
| `planning_success_rate ↑` | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| `planning_death_rate ↓` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9861 ± 0.0241 |

参考：同一 24 局固定种子上，随机策略每局苹果数 **0.6667**、成功率 0、死亡率 1.0；特权贪心参考每局 **5.0**、成功率 1.0。

![完整预算指标汇总](docs/images/cnn_full_metrics.png)

训练曲线（seed 601 三个 arm 的真实训练历史 + seed 501 的 held-out 收敛诊断；窗口 50 平滑）：

![训练曲线与收敛诊断](docs/images/cnn_training_curves.png)

完整预算收敛证据（seed 501 诊断，`batch=64, steps=1200`）：`pred_norm_mse ↓` 2.19（step 200）→ 0.93（400）→ 0.70（600）→ 0.60（900）→ **0.5506**（1200）；在线/EMA Z MSE 0.2366 → **0.0016**。同 seed 600 步 × batch 128 的诊断 `pred_norm_mse=0.6685`，故正式批采用同等样本预算的 `64×1200`。

---

## 3. 对比：缩减预算 vs 完整预算

| 指标（方向） | 缩减预算 pilot（200 步 × batch 32） | 完整预算 CNN（1200 步 × batch 64） |
|---|---:|---:|
| `pred_norm_mse ↓` | 2.65（均值，单臂） | **0.553–0.594**（9/9 均 <1） |
| `done_balanced_acc ↑` | ≈0.50（多数类） | **0.743–0.764** |
| `done_recall ↑` | ≈0.00 | **0.490–0.531** |
| `h_effective_rank ↑` | 5.83–5.86 | 5.81–6.53 |
| `z_effective_rank ↑` | 4.50–4.58 | 4.60–4.91 |
| CEM 规划每局苹果数 ↑ | 0.36–0.43 | 0.40–0.61（仍低于随机 0.667） |

- 预算放大后 CNN 的预测与终止预测明显收敛；**但规划指标仍低于随机策略**，说明“预测误差下降”不等于“可规划”。

---

## 4. 三个 arm 在 Snake 环境中的规划效果（seed 601）

三个模型按正式配置重训，与 `results.json` seed 601 指标逐项一致（最大绝对差 `0.000e+00`）。下面展示每个 arm **24 局中表现最好的一局**（均为 2/5 苹果后撞墙），**不是成功演示**；三臂规划成功率均为 0%。

| `cnn_baseline` | `cnn_sigreg` | `cnn_sigreg_sadl` |
|---|---|---|
| ![cnn_baseline](docs/images/cnn_baseline_rollout.png) | ![cnn_sigreg](docs/images/cnn_sigreg_rollout.png) | ![cnn_sigreg_sadl](docs/images/cnn_sigreg_sadl_rollout.png) |
| 回合 #7 · 2/5 苹果 · 27 步 · 撞墙；24 局均值 **0.250** 苹果/局，死亡率 100% | 回合 #22 · 2/5 苹果 · 22 步 · 撞墙；24 局均值 **0.667** 苹果/局，死亡率 100% | 回合 #17 · 2/5 苹果 · 12 步 · 撞墙；24 局均值 **0.542** 苹果/局，死亡率 95.8% |

动图回放：[`cnn_baseline_rollout.gif`](docs/images/cnn_baseline_rollout.gif)、[`cnn_sigreg_rollout.gif`](docs/images/cnn_sigreg_rollout.gif)、[`cnn_sigreg_sadl_rollout.gif`](docs/images/cnn_sigreg_sadl_rollout.gif)。

> 读图注意：展示的是每臂最好一局，只用于直观看蛇头移动、吃苹果与最终撞墙；不能据此推断模型普遍能吃到 2 个苹果，也不能把 arm 间差异当作显著性结论。

---

## 5. SADL 对照实验（Snake Stage 1–3，已预注册）

| 阶段 | 设置 | 关键结果 |
|---|---|---|
| Stage 1 | 10 seeds，MLP，600 步，SIGReg 0.03；baseline / sigreg / sigreg_sadl | `pred_norm_mse ↓` SIGReg 1.1838 → SIGReg+SADL 1.1824，5/10 改善，精确单侧 p=0.1387，verdict **`SNAKE_SADL_NO_STABLE_PRED_NORM_IMPROVEMENT`**；SADL 提升 H/Z 有效秩，但预测/规划无稳定改善；规划均低于随机 0.667。 |
| Stage 2 | 10 seeds，剂量-响应；SIGReg 0.03/0.1/0.3，SADL 权重/强度变化 | 训练桥激活比例随剂量单调上升 0.4660 → 0.8232 → 0.8863（10/10 seeds 激活）；表示有效秩、容量稳定提升；但主指标 `pred_norm_mse ↓` 无稳定改善（SIGReg 0.1 档 1.2399 → 1.2430，3/10 改善，p=0.9600），高剂量 SADL 预测略变差。 |
| Stage 3 | 18 个配置 × 2 臂 × 5 新 seeds = **180 次配对运行**（MLP） | 下游规划每局苹果数 ↑：**1/18 配置稳定改善**，17/18 无稳定差异，0/18 稳定变差；唯一改善 `action_bias_residual_600`（0.4833 → 0.6917，p=0.03125，但仍低于贪心、成功率 0%）；verdict **`SNAKE_SADL_NO_DOWNSTREAM_GAIN_IN_MAJORITY_OF_CONFIGS`**；15/18 配置的对照模型规划也低于随机，评测分辨力本身有限。 |
| 本轮 CNN 完整预算 | 3 arms × 3 seeds，1200 步 × batch 64 | SADL vs SIGReg：H 有效秩 6.03→6.53，Z 4.68→4.91，训练桥激活 88.5%；但 `pred_norm_mse` 0.5757→0.5788（略差），规划每局苹果数 0.611→0.431（3/3 seeds 更低）。 |

**SADL 结论**：SADL 是一个可开关、无新增参数量、作用明确的表征几何调节器；它在多个 Snake 配置中稳定提高有效秩/容量/桥激活，但**没有稳定转化预测误差或下游规划收益**。表示健康 ≠ 任务效果。

---

## 6. 项目结构与复现

```text
tiny_jepa/                 # 纯 NumPy 核心：model, train, cnn, sadl, sigreg, planning_latent, ppo, safety...
examples/                  # python examples/snake_cnn_full.py 等实验入口
tests/                     # test_cnn_architecture.py 等数值/接口测试
docs/
  model_structure_and_results.md
  model_structure_cnn.svg
  images/                  # 训练曲线、指标图、三个 arm 环境回放 PNG/GIF
experiments/
  snake_cnn_full/          # 完整预算报告、结果 JSON、协议、脚本、checkpoint/历史/回放 artifacts
  snake_cnn_pilot/         # 缩减预算 pilot 报告与结果
  snake_sadl_stage1/       # SADL Stage 1 预注册与结果
  snake_sadl_stage2/       # SADL Stage 2 剂量-响应
  snake_sadl_stage3/       # SADL Stage 3 多配置下游效应（180 runs）
  snake_safety/            # CollisionHead 安全规划筛选结果
```

### 快速加载已训练 CNN checkpoint

```python
import numpy as np
from tiny_jepa import TinyJEPA, SnakeWorld

model = TinyJEPA.load("experiments/snake_cnn_full/artifacts/cnn_sigreg_seed601.npz")
env = SnakeWorld(seed=9000)
frame = env.render()                  # (32, 32) float32
z = model.encode(frame)               # (128,)
```

### 复现完整预算 CNN 实验

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
C:/ProgramData/miniforge3/python.exe examples/snake_cnn_full.py \
  --steps 1200 --batch 64 --lr 0.001 --lr-warmup 120 --lr-schedule cosine \
  --seeds 601,602,603 --jobs 9 --overwrite
```

### 复现三个展示模型与环境效果图

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for arm in cnn_baseline cnn_sigreg cnn_sigreg_sadl; do
  C:/ProgramData/miniforge3/python.exe \
    experiments/snake_cnn_full/export_seed601.py --arm $arm &
done
wait
C:/ProgramData/miniforge3/python.exe experiments/snake_cnn_full/make_cnn_visuals.py
```

### 测试

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
C:/ProgramData/miniforge3/python.exe -m pytest \
  tests/test_cnn_architecture.py tests/test_ppo.py \
  tests/test_snake_safety.py tests/test_snake.py -q
# 50 passed
```

---

## 7. 产物与深入阅读

- **结构与完整结果**：[`docs/model_structure_and_results.md`](docs/model_structure_and_results.md)（含结构图、Mermaid 源、指标表、训练曲线、环境回放）
- **完整预算 CNN 报告**：[`experiments/snake_cnn_full/report.md`](experiments/snake_cnn_full/report.md) · [`results.json`](experiments/snake_cnn_full/results.json) · [`protocol.md`](experiments/snake_cnn_full/protocol.md)
- **缩减预算 pilot**：[`experiments/snake_cnn_pilot/report.md`](experiments/snake_cnn_pilot/report.md)
- **SADL 预注册阶段**：
  - [`experiments/snake_sadl_stage1/report.md`](experiments/snake_sadl_stage1/report.md)
  - [`experiments/snake_sadl_stage2/report.md`](experiments/snake_sadl_stage2/report.md)
  - [`experiments/snake_sadl_stage3/report.md`](experiments/snake_sadl_stage3/report.md)
- **模型 checkpoint / 历史 / 回放**：`experiments/snake_cnn_full/artifacts/`
- **上游基线**：[`OpenSourceRulesz/tiny-jepa`](https://github.com/OpenSourceRulesz/tiny-jepa)（MIT License，原版 MLP 路径与旧 checkpoint 保持兼容）

## 8. 局限

- CNN 结果基于 3 seeds × 3 arms，属于探索性完整预算对照，非预注册，不构成统计显著性结论。
- 训练集仅 128 episodes / 2,184 有效转移；128 维 H/Z 的有效秩仅约 5.8–6.5 / 4.6–4.9，容量未用满。
- 当前配置 `rollout_steps=0`（单步 JEPA 训练）；CEM 多步规划失败，下一步优先级是多步 rollout/规划器与数据扩展，而非继续加宽网络。
- 纯 NumPy 训练成本高；本机完整 9 次运行 wall 约 5,703 秒（且与其他进程共享 CPU）。
