# Tiny-JEPA-SADL 当前模型结构与效果

> 更新时间：2026-12-31 · 项目：`D:\Tianji\project\Tiny_JEPA_SADL`
> 范围：当前可选 CNN 主干（`architecture="cnn"`）；原版 `architecture="mlp"` 路径保持逐位兼容。
> 所有数字来自本地完整预算实验（`experiments/snake_cnn_full/`、`experiments/snake_cnn_full/report.md`）。

## 0. 先给结论

- **当前结构**：CNN Encoder + 显式 `H/Z` 分离 + Projector + Action-Embedding 残差 Predictor + EMA Target Encoder + Reward/Done/Decoder/Pellet/Agent 辅助头；纯 NumPy、零依赖，SADL/SIGReg 为可开关正则。
- **训练效果**：完整预算（每次 76,800 样本，等于 `600×128`；实际 `batch=64 × 1200 步`）后，9/9 个模型 held-out `pred_norm_mse` 为 **0.553–0.594**（全部 <1，优于 copy z_t 基线；缩减预算 pilot 为 2.65），done 平衡准确率 **0.74–0.76**，线性探针和奖励/位置头正常，CNN 世界模型预测部分已经训好。
- **两个边界**：
  1. **CEM 规划仍低于随机策略**（每局苹果数 0.40–0.61 vs 随机 0.667，成功率 0%），不能把预测/表示改善当成下游任务收益。
  2. SADL 臂有效秩 ↑、桥激活 ↑，但预测误差未改善（0.5788 vs 0.5757），规划更低（0.431 vs 0.611）；3 seeds 探索性结果，非预注册。

---

## 1. 当前模型结构

![当前 CNN Action-Conditioned JEPA 结构](model_structure_cnn.svg)

> 图也保存在 `docs/model_structure_cnn.svg`，Markdown 中直接按相对路径嵌入。

### 1.1 主数据流（Mermaid 可编辑版）

```mermaid
flowchart LR
  X["观测帧 x_t<br/>32×32×1（8×8 棋盘渲染）"] --> ENC["CNN Encoder → H (128)<br/>Conv-GN-ReLU ×3 → GAP → Linear+LN"]
  ENC --> Z["Projector → Z (128)<br/>Linear 128→128 + GELU<br/>Linear 128→128 + LayerNorm"]
  Z --> PRED["动作条件残差预测器 P(z_t, a_t)<br/>ActionEmbedding(4→32)<br/>[z | e] 160 → 256 → 256 → δ"]
  A["动作 a_t<br/>one-hot 4"] --> PRED
  PRED --> ZP["ẑ_{t+1} (128)<br/>LayerNorm(z_t + δ)"]
  XN["下一帧 x_{t+1}<br/>32×32×1"] --> ENCT["EMA Target Encoder<br/>同结构克隆，m=0.99，stop-grad"]
  ENCT --> ZT["z^EMA_{t+1} (128)"]
  ZP --> LJ["JEPA MSE Loss"]
  ZT --> LJ
  Z --> AUX["辅助头<br/>Reward / Done: [z | a]<br/>Decoder / Pellet / Agent: z"]
  ENC -. "可选 SADL 单侧写入 H" .-> REG["SIGReg(Z) ×0.03<br/>SADL(H→Z) ×0.01"]
```

### 1.2 逐模块规格

#### Observation → CNN Encoder（H）→ Projector（Z）

- 输入：32×32 灰度帧（`to_patches` 切成 4×4 个 8×8 patch，CNN 内部还原为 NCHW 32×32×1）。
- 编码器：3 个卷积阶段 + 全局平均池化 + 线性层 + LayerNorm，输出 **H（128 维）**。

| 阶段 | 操作 | 输出形状 |
|---|---|---|
| Conv1 | 1→32，k3，stride 1，pad 1；GroupNorm(4)+ReLU | 32×32×32 |
| Conv2 | 32→64，k3，stride 2，pad 1；GroupNorm(8)+ReLU | 16×16×64 |
| Conv3 | 64→96，k3，stride 2，pad 1；GroupNorm(8)+ReLU | 8×8×96 |
| Pool | Global Average Pooling | 96 |
| H | Linear 96→128 + LayerNorm | 128（H） |
| Projector | Linear 128→128 → GELU → Linear 128→128 → LayerNorm | 128（Z） |

> `H` 是编码器内部表示，是 SADL 的供给/写入点；`Z` 是最终投影输出，供预测器、辅助头和探针读取。整个网络不使用 BatchNorm。

#### Action-Conditioned Residual Predictor

```text
e      = ActionEmbedding(a_t)                 # one-hot 4 → 32
u      = [z_t | e]                            # 128 + 32 = 160
h1     = SiLU(Linear(160→256)(u))
H_pred = SiLU(Linear(256→256)(h1))            # 256，供 SADL/动作辅助分析
delta  = Linear(256→128)(H_pred)
ẑ_t+1  = LayerNorm(z_t + delta)               # 128 残差预测
```

#### EMA Target Encoder

- `enc_tgt` 是 online CNN 编码器的**同结构、同权重克隆**。
- 每步用 EMA（`m=0.99`）更新：`θ_tgt ← 0.99 θ_tgt + 0.01 θ_online`，不参与反传。
- JEPA 目标：`x_{t+1}` 经 `enc_tgt` 得到 stop-grad 的 `z^EMA_{t+1}`；预测器输出 `ẑ_{t+1}` 与其做 MSE。

#### 辅助头（共享 Z）

| 头 | 输入 | 结构 | 损失权重 |
|---|---|---|---:|
| Reward | `[z \| one_hot(a)]`（132） | Linear 132→128→1 | MSE × 2.0 |
| Done | `[z \| one_hot(a)]`（132） | Linear 132→128→1 | BCE × 0.5 |
| Decoder | `z`（128） | Linear 128→128→1024，重构 patches + pellet spotlight | MSE × 0.25 |
| Pellet | `z`（128） | Linear 128→128→2，归一化像素坐标 | MSE × 1.0 |
| Agent | `z`（128） | Linear 128→128→2，归一化像素坐标 | MSE × 1.0 |

#### 可选正则与 SADL

- 默认（`cnn_baseline`）：无 SIGReg / SADL。
- `cnn_sigreg`：`SIGReg(Z) × 0.03`。
- `cnn_sigreg_sadl`：`SIGReg(Z) × 0.03` + SADL（`H→Z` 桥，`sadl_weight=0.01`、`ridge=1e-3`、`snr=9.0`、`demand_alpha=0.5`、`eps=1e-6`）。
- SADL 不新增参数；只把供给/需求桥梯度**单侧写入 H**，不改变 projector 的普通输出梯度；桥未激活时为 no-op。

#### 规划评估（推理阶段）

- `LatentValue V(z)`：128 → 64 → 1 MLP，回归 `nearness = exp(-d²/(2σ²))`（σ=8 px）。
- CEM：`horizon=4`、`n_samples=64`、`n_elite=16`、`n_iters=3`、`gamma=1.0`；严格视图只允许访问 `encode + pred`。
- 评估：24 个固定 Snake episode（种子 9000–9023，最多 32 步），同时对照随机策略与特权贪心参考。

### 1.3 参数规模（`n_actions=4`，Snake 口径）

| 模块 | 参数量 |
|---|---:|
| `enc`（CNN Encoder + Projector） | 120,544 |
| `pred`（残差 Predictor） | 140,320 |
| `reward` | 17,153 |
| `done` | 17,153 |
| `dec` | 148,608 |
| `pellet` | 16,770 |
| `agenth` | 16,770 |
| **CNN 总计** | **477,318** |
| 对照：原版 MLP 默认架构 | 219,333 |

### 1.4 损失与训练配置

```text
L = L_JEPA
    + 2.0 · L_reward
    + 0.25 · L_dec
    + 1.0 · L_var（z 各维 std ≥ 1 的方差下限）
    + L_aux（pellet + agenth）
    + 0.5 · L_done
    + 0.03 · L_SIGReg（仅 sigreg 臂）
    + 0.01 · L_SADL（仅 sigreg+sadl 臂）
```

- 完整预算实验：`steps=1200`、`batch=64`（总样本 **76,800**，与 Stage 1 的 `600×128` 等价）、`lr=1e-3`、线性 warmup 120 步 + cosine 衰减至 5%、`pred_target="ema"`、`pred_residual=True`、`jepa_loss="mse"`、`rollout_steps=0`、单线程 BLAS。
- 数据沿用 frozen Stage 1：训练 128 episodes × 32 steps（2,184 个有效转移），held-out 32 episodes × 32 steps（593 个有效转移）；8×8 棋盘、5 个苹果、`greedy_prob=0.8`。

---

## 2. 效果怎么样

### 2.1 完整预算主结果

3 个 arm × 3 个全新种子（601–603），均值 ± 样本标准差（n=3）；9/9 运行完成，非有限数值 0。方向符号：↑ 越大越好，↓ 越小越好。

| 指标（方向） | `cnn_baseline` | `cnn_sigreg` | `cnn_sigreg_sadl` |
|---|---:|---:|---:|
| 归一化预测误差 `pred_norm_mse ↓` | **0.5726 ± 0.0160** | **0.5757 ± 0.0182** | **0.5788 ± 0.0222** |
| 1 步预测 MSE `pred_mse_1step ↓` | 0.1779 ± 0.0134 | 0.1671 ± 0.0099 | 0.1729 ± 0.0027 |
| copy 基线 MSE `copy_latent_mse_1step ↓` | 0.3112 ± 0.0319 | 0.2907 ± 0.0246 | 0.2991 ± 0.0164 |
| done BCE `done_bce ↓` | 0.1314 ± 0.0047 | 0.1268 ± 0.0048 | 0.1257 ± 0.0054 |
| done 平衡准确率 `done_balanced_acc ↑` | 0.7430 ± 0.0236 | 0.7641 ± 0.0295 | 0.7641 ± 0.0153 |
| done 正类召回 `done_recall ↑` | 0.4896 ± 0.0477 | 0.5313 ± 0.0625 | 0.5313 ± 0.0313 |
| 奖励头相关 `reward_corr ↑` | 0.6366 ± 0.0097 | 0.6300 ± 0.0192 | 0.6304 ± 0.0020 |
| 苹果位置误差 `pellet_err_px ↓` | 9.5920 ± 0.3886 | 9.5667 ± 0.2568 | 9.6264 ± 0.2188 |
| 蛇头位置误差 `agent_err_px ↓` | 7.1478 ± 0.2193 | 7.2334 ± 0.2686 | 7.1703 ± 0.1121 |
| `V(z_t)` 与真实 nearness 相关 `value_real_corr ↑` | 0.6977 ± 0.0086 | 0.7068 ± 0.0036 | 0.6918 ± 0.0077 |
| `V(ẑ_{t+1})` 与下一步 nearness 相关 `value_imag1_corr ↑` | 0.4582 ± 0.0780 | 0.5162 ± 0.0059 | 0.4850 ± 0.0124 |
| CEM 规划每局苹果数 `planning_apples_per_episode ↑` | 0.4028 ± 0.1684 | 0.6111 ± 0.0636 | 0.4306 ± 0.1273 |
| CEM 规划成功率 `planning_success_rate ↑` | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| CEM 规划死亡率 `planning_death_rate ↓` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9861 ± 0.0241 |

参考：同一 24 局固定种子上，随机策略每局苹果数 **0.6667**、成功率 0、死亡率 1.0；特权贪心参考每局 **5.0**、成功率 1.0。

### 2.2 表示几何与探针

| 指标（方向） | `cnn_baseline` | `cnn_sigreg` | `cnn_sigreg_sadl` |
|---|---:|---:|---:|
| H 有效秩 `h_effective_rank ↑` | 5.8053 ± 0.4577 | 6.0305 ± 0.0313 | **6.5289 ± 0.1860** |
| Z 有效秩 `z_effective_rank ↑` | 4.6006 ± 0.4547 | 4.6790 ± 0.3624 | **4.9087 ± 0.2818** |
| H 第一特征值占比 `h_top_eigen_share ↓` | 0.4302 ± 0.0664 | 0.3958 ± 0.0543 | 0.3835 ± 0.0434 |
| Z 第一特征值占比 `z_top_eigen_share ↓` | 0.5114 ± 0.0600 | 0.4940 ± 0.0665 | 0.4915 ± 0.0466 |
| H 中心化能量占比 `h_centered_energy_fraction ↑` | 0.1156 ± 0.0266 | 0.1254 ± 0.0328 | 0.2222 ± 0.0420 |
| Z 中心化能量占比 `z_centered_energy_fraction ↑` | 0.7954 ± 0.0141 | 0.8087 ± 0.0105 | 0.8152 ± 0.0098 |
| 训练桥激活比例 `train_bridge_active_fraction ↑` | — | — | **0.8850 ± 0.0224** |
| 探针 H / 头行 R² `probe_h_head_row_r2 ↑` | 0.6659 ± 0.0187 | 0.6695 ± 0.0349 | 0.6565 ± 0.0192 |
| 探针 H / 长度 R² `probe_h_length_r2 ↑` | 0.9615 ± 0.0058 | 0.9563 ± 0.0084 | 0.9666 ± 0.0064 |
| 探针 Z / 头行 R² `probe_z_head_row_r2 ↑` | 0.5814 ± 0.0131 | 0.5758 ± 0.0210 | 0.5530 ± 0.0221 |
| 探针 Z / 长度 R² `probe_z_length_r2 ↑` | 0.8872 ± 0.0106 | 0.8806 ± 0.0273 | 0.8762 ± 0.0319 |

### 2.3 学习曲线：CNN 确实训下去了

seed 501 诊断（不属于正式 3 seeds；配置与正式批相同：`batch=64, steps=1200, lr=1e-3, warmup=120, cosine`）：

| step | `pred_norm_mse ↓` | `done_balanced_acc ↑` | H 有效秩 ↑ | Z 有效秩 ↑ | online–EMA Z MSE ↓ |
|---:|---:|---:|---:|---:|---:|
| 200 | 2.1934 | 0.6406 | 4.86 | 3.51 | 0.2366 |
| 400 | 0.9286 | 0.7473 | 5.32 | 4.29 | 0.0790 |
| 600 | 0.6993 | 0.6406 | 5.92 | 4.67 | 0.0475 |
| 900 | 0.5971 | 0.6094 | 6.31 | 5.04 | 0.0107 |
| 1200 | **0.5506** | **0.7482** | 6.55 | 5.24 | **0.0016** |

- 缩减预算 pilot（200 步 × batch 32）的 `pred_norm_mse` 为 **2.29–3.12**、done 平衡准确率约 0.50；完整预算后为 **0.553–0.594**、done 平衡准确率 0.74–0.76。
- 同样本预算 `batch=128 × 600 步` 诊断（`lr=1e-3, warmup=60, cosine`）在 step 600 为 `pred_norm_mse=0.6685`；`batch=64 × 1200` 为 0.5506，因此正式批采用后者（总样本预算仍为 76,800，未缩减）。

![CNN 完整预算训练曲线与收敛诊断](images/cnn_training_curves.png)

图注：左上/右上/左下为 seed 601 三个 arm 的实际训练历史（窗口 50 平滑）：JEPA 训练 MSE 从约 0.55 降到约 0.11，done BCE 从约 0.44 降到 0.10–0.13，SADL 桥约在 130 步后被激活；右下为 seed 501 的 held-out 收敛诊断（`cnn_baseline` 配方，只用于检查收敛趋势，不进入正式 3 seeds），`pred_norm_mse ↓` 随训练从 2.19 降到 0.55，最终低于 copy 基线 1.0。

### 2.4 三个 arm 在 Snake 环境中的规划效果

![完整预算 3 seeds × 3 arms 指标汇总](images/cnn_full_metrics.png)

指标汇总图（均值 ± std，3 seeds）：左为 `pred_norm_mse ↓`，中为 `done_balanced_acc ↑`，右为 CEM 规划每局苹果数 ↑；虚线为对应参考基线（copy 1.0 / 随机 0.5 / 随机规划 0.667，贪心参考 5.0）。

下面是 seed 601 三个实际模型在 Snake 环境中的 CEM 规划回放。模型由 `export_seed601.py` 按正式配置重训，关键指标与 `results.json` 中 seed 601 逐项一致（复现最大绝对差 `0.000e+00`）。每张静态图展示该 arm **24 局中效果最好的一局**（按苹果数/步数挑选），**不是成功演示**：三臂规划成功率仍为 0%，死亡率接近 100%。详细逐局 apple 数保存在 `experiments/snake_cnn_full/artifacts/*_seed601.clips.json`。

#### cnn_baseline

![cnn_baseline Snake 规划回放](images/cnn_baseline_rollout.png)

- seed 601 · 回合 #7（env seed 9007）：本局吃到 **2/5** 苹果、27 步、结束原因撞墙；24 局均值 **0.250** 苹果/局、成功率 0%、死亡率 100%。
- 动图回放：[cnn_baseline_rollout.gif](images/cnn_baseline_rollout.gif)

#### cnn_sigreg

![cnn_sigreg Snake 规划回放](images/cnn_sigreg_rollout.png)

- seed 601 · 回合 #22（env seed 9022）：本局吃到 **2/5** 苹果、22 步、结束原因撞墙；24 局均值 **0.667** 苹果/局、成功率 0%、死亡率 100%（与随机参考持平）。
- 动图回放：[cnn_sigreg_rollout.gif](images/cnn_sigreg_rollout.gif)

#### cnn_sigreg_sadl

![cnn_sigreg_sadl Snake 规划回放](images/cnn_sigreg_sadl_rollout.png)

- seed 601 · 回合 #17（env seed 9017）：本局吃到 **2/5** 苹果、12 步、结束原因撞墙；24 局均值 **0.542** 苹果/局、成功率 0%、死亡率 95.8%。
- 动图回放：[cnn_sigreg_sadl_rollout.gif](images/cnn_sigreg_sadl_rollout.gif)

> 读图注意：三张图都是各自 24 局里选出的“最好一局”，只用于直观展示模型在环境中的行为（蛇头移动、吃苹果、最终撞墙）；不能据此推断模型普遍会吃 2 个苹果，也不能把 SIGReg/SADL 的差异当作显著结论。规划短板仍需通过多步 rollout 训练/规划器改进来验证。

### 2.5 当前结构评价

**优点（值得保留）：**

1. **空间归纳偏置**：Conv + GroupNorm 适合 32×32（8×8 棋盘）空间网格，局部结构与位置关系比展平 MLP 更自然。
2. **动作条件动力学**：ActionEmbedding + 残差 Predictor 显式建模 `P(z_t, a_t)`；残差 + LayerNorm 输出与 `z_t` 同尺度，训练稳定。
3. **标准 JEPA 目标编码器**：EMA Target Encoder（m=0.99，stop-grad）已接入；在线/EMA 差在训练末降到 0.0016，目标收敛。
4. **H/Z 解耦**：`H` 和 `Z` 明确分开，SADL 只写 H、无新增参数；默认 MLP 和旧 checkpoint 保持兼容。
5. **辅助监督实用**：Reward、Done、Decoder、Pellet/Agent 头把位置/终止/奖励信号注入共享 Z；H 的长度探针 R²≈0.96，蛇头行探针 R²≈0.66。

**不足 / 风险：**

1. **下游规划仍不可用**：1 步预测已经优于 copy（0.57 vs 1.0 基线），但 CEM 4 步规划低于随机，成功率 0%，死亡率≈1；`value_imag1_corr` 只有 0.46–0.52，说明想象 rollout 的价值读出或多步动力学仍是瓶颈，且当前配置 `rollout_steps=0`（未做多步 rollout 训练）。
2. **容量未用满**：128 维 H 有效秩约 5.8–6.5，128 维 Z 有效秩约 4.6–4.9；继续加宽网络暂时不是优先项，更需要数据/多步目标/规划器改进。
3. **数据规模小**：训练集只有 128 episodes、2,184 个有效转移；477k 参数下虽已能泛化（held-out `pred_norm_mse < 1`），但仍是小数据探索性结果。
4. **实验性质**：3 seeds × 3 arms 为探索性描述性对比，非预注册，不构成统计显著性结论；SADL 有效秩改善未转化为预测/规划收益。
5. **纯 NumPy 速度**：单线程 batch=64 约 0.84 秒/步；本次 9 个完整预算运行因与其他进程共享 CPU，wall 约 5,703 秒。

---

## 3. 产物与复现

| 产物 | 路径 |
|---|---|
| 本报告 | `docs/model_structure_and_results.md` |
| 结构矢量图 | `docs/model_structure_cnn.svg` |
| 完整预算报告 | `experiments/snake_cnn_full/report.md` |
| 完整预算结果 | `experiments/snake_cnn_full/results.json` |
| 实验协议 | `experiments/snake_cnn_full/protocol.md` |
| 实验脚本 | `examples/snake_cnn_full.py` |
| 收敛诊断 | `experiments/snake_cnn_full/diag_b64_1200.json`、`diag_lr1e-3_cos.json` |
| 训练曲线与指标图 | `docs/images/cnn_training_curves.png`、`cnn_full_metrics.png` |
| 三个 arm 环境回放 | `docs/images/cnn_baseline_rollout.png` / `.gif`、`cnn_sigreg_rollout.png` / `.gif`、`cnn_sigreg_sadl_rollout.png` / `.gif` |
| 展示模型 checkpoint、训练历史、规划回放 | `experiments/snake_cnn_full/artifacts/` |
| 展示模型导出与绘图脚本 | `experiments/snake_cnn_full/export_seed601.py`、`make_cnn_visuals.py` |
| 核心代码 | `tiny_jepa/cnn.py`、`tiny_jepa/model.py`、`tiny_jepa/train.py` |

复现命令（在仓库根目录）：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
C:/ProgramData/miniforge3/python.exe examples/snake_cnn_full.py \
  --steps 1200 --batch 64 --lr 0.001 --lr-warmup 120 --lr-schedule cosine \
  --seeds 601,602,603 --jobs 9 --overwrite
```

复现 seed 601 三个展示模型与效果图：

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for arm in cnn_baseline cnn_sigreg cnn_sigreg_sadl; do
  C:/ProgramData/miniforge3/python.exe \
    experiments/snake_cnn_full/export_seed601.py --arm $arm &
done
wait
C:/ProgramData/miniforge3/python.exe \
  experiments/snake_cnn_full/make_cnn_visuals.py
```

回归测试：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
C:/ProgramData/miniforge3/python.exe -m pytest \
  tests/test_cnn_architecture.py tests/test_snake.py -q
# 33 passed
```
