# SADL v2 预注册：残差 predictor + 动作残差通道 SADL 接入（10 seeds 有界对照）

- 预注册时间（UTC）：2026-12-28T09:46:43Z
- 代码基线：`feature/sadl`，HEAD `612b2af` + 本轮未提交改动（见 `git diff`；正式运行前冻结为 commit）
- 复现脚本：`examples/sadl_v2_compare.py`
- 原始结果：`experiments/sadl_trial_v2/results.json`（本次预注册唯一正式输出）
- 开发筛选（非正式）：`examples/sadl_v2_screen.py` → `experiments/sadl_trial_v2/screening.json`

## 0. 事实来源约定

本文严格区分三类陈述：
- **[论文公式]**：SADL 目标 `L = L_task + λ_D D(Z) + λ_S S(H, sg(Z))`，`S = [log(q+eps) − log(k+eps)]_+²`，`q` 为 `q_reg` 与 `q_exc` 的几何混合，`k = min(F_exc(H), F_tr(H, sg(Z)))`；默认表 7 超参 `λ_D=0.03, λ_S=0.01, ridge=1e-3, snr=9.0, alpha=0.5, eps=1e-6`。
- **[项目代码事实]**：`tiny_jepa/sadl.py` 实现上述 one-sided 梯度（`loss_and_grad(h, z)` 只返回对 `H` 的梯度；`Z` 只经 demand 项 `D(Z)` 获得梯度）；`tiny_jepa/sigreg.py` 的 `SIGReg` 在 `m=128` 个固定随机单位投影上匹配一阶/二阶矩，目标使投影标准差为 1（尺度敏感，`D(0)=1`）。
- **[实验事实]**：本仓库此前实验的数值结果，均可在对应 JSON 中复核。

## 1. 前一轮结论复核（已按本地结果核实）

`experiments/sadl_trial/results.json`（sha256 `fc167d39…0750`）：
- 决策 `verdict = FAIL`。前一轮接入点为“编码器 `H_enc→Z_enc` + predictor `H_pred→Z_pred`”，demand 均为原始 `SIGReg`。
- 主指标 `pred_norm_mse ↓`：baseline 1.1119±0.0473 → SADL 1.1635±0.0417，0/10 seeds 改善，exact one-sided sign-flip p = 1.0。
- 主指标 `latent_value_cem_pellets_per_episode ↑`：baseline 0.3958±0.1062 → SADL 0.4333±0.1834，6/10 改善，p = 0.33496，且均值低于预注册有效性下限 0.75。
- 表示诊断：编码器 `H_enc` 有效秩 3.55→4.33、`Z_enc` 2.40→2.75；predictor `H_pred` 2.88→4.03、`Z_pred` 2.35→2.73；预测桥 80% 评估 batch 激活。但 `action_explained_latent_variance_fraction ↑` 0.98%→0.87%，`predictor_action_to_state_variance_ratio ↑` 0.63%→0.88%。原始 `pred_mse_1step ↓` 0.2617→0.2187、`copy_latent_mse_1step ↓` 0.2363→0.1884 同时下降（归一化比值变差）。

结论：前一轮接入点使表示有效秩升高，但没有带来预测或规划改善，按预注册判据失败，不应继续增加 seeds。

## 2. 机制诊断（本轮开发前实测，seed 0，600 steps，baseline）

- 动作对下一 latent 的解释力极小：`[z, a]` 相对 `z` 对 next-latent 残差的线性解释增量仅 0.66%（`action_explained_latent_variance_fraction`）；predictor 5 个动作在状态上的方差 0.00763 相对状态方差 1.6017，比值 0.48%。
- `pred_mse_1step` 0.2423 > `copy_latent_mse_1step` 0.2133：predictor 还不如直接复制当前 latent。JEPA 一步 MSE 主要由不可预测的干扰球运动和状态变化主导，动作效应只占很小部分。
- 延长训练不修复：600/1500/3000 steps 下 `action_explained_latent_variance_fraction` 分别为 0.66%/0.82%/1.96%，`pred_mse_1step` 仍 ≥ copy（3000 steps 归一化 1.493），predictor 动作输出方差比值仅 0.30–0.49%。
- 机制解释：SADL 的 supply 梯度只写 `H`，`Z` 只收到 `D(Z)` 的 batch 边缘分布梯度；原始 `SIGReg` 的 std=1 目标作用于状态主导的预测输出 `Z_pred`（或编码器 `Z_enc`）时只改变边缘分布/秩，无法创造对动作的敏感度；且对 predictor 输出施加 std=1 会把 `Z_pred` 拉离 EMA target 几何。SADL 的几何供给需要作用在有动作含义的通道上。

## 3. 最小架构修正与接入位置假设

### 3.1 修正内容（默认关闭，默认路径逐位不变）
1. **残差 predictor**：`TinyJEPA(pred_residual=True)` 用 `ResidualMLP` 包裹原 predictor MLP：`ẑ_{t+1} = z_t + Δ(z_t, a_t)`。参数形状、初始化方式、checkpoint 键名与原版完全相同（不新增可训练参数；`save/load` 只在 config 增加 `pred_residual` 字段，旧 checkpoint 缺省为 `False`）。
2. **新 SADL 接入位置**：predictor 的 `(H_pred, Δ)` 通道，即 `L_SADL = λ_S S(H_pred, sg(Δ))`，`H_pred` 是 predictor 末层 ReLU 隐藏表示，`Δ` 是动作残差输出。demand 项改用尺度不变的 `NormalizedSIGReg`：`D_norm(Δ) = SIGReg(Δ / rms(Δ))`，`D_norm(0)=1.0`。原因：`Δ` 的量级约 0.1–0.5，原始 `SIGReg` 的“std=1”目标会强行放大残差、与预测损失冲突；归一化保留零均值/各向同性形状约束而不指定尺度。公式仍为 `[论文公式]` 的 `L = L_task + λ_D D_norm(Δ) + λ_S S(H_pred, sg(Δ))`，supply 梯度仍只写 `H_pred`。
3. **不包含编码器 SADL 项**：本轮 SADL 臂只在新接入点施加 SADL，以隔离接入位置效果；编码器项保留为可选开关，未纳入正式臂（见筛选 §4）。

### 3.2 假设（运行前写定）
- **H1（架构）**：残差参数化把“复制当前 latent”变成零残差基线，使 predictor 专注学习动作引起的增量 `Δ`；预期 `pred_norm_mse ↓` 相对 baseline 下降。
- **H2（SADL 新接入点）**：在 `(H_pred, Δ)` 上施加 SADL（shape demand + supply bridge）可改善动作残差通道的激活/容量，从而在**同架构对照** `residual` 之上进一步降低 `pred_norm_mse ↓` 或提高 `latent_value_cem_pellets_per_episode ↑`。
- **零假设**：SADL 在新接入点相对同架构 `residual` 对照无稳定增量；若仅 `baseline vs sadl_residual` 通过，则归因于残差架构而非 SADL。

## 4. 开发筛选（held-out seeds 100,101,102；非正式）

在正式 seeds 0–9 之外，用 3 个筛选种子跑了 6 个候选（600 steps，batch 128，同一评测函数），结果存于 `experiments/sadl_trial_v2/screening.json`（sha256 `1f772af4…0e1b5`）。筛选均值：

| 筛选臂 | pred_norm_mse ↓ | pellets/episode ↑ | action_explained_var ↑ | pred action/state var ratio ↑ | value_imag1_corr ↑ | pred_z_effective_rank ↑ |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 1.1299 | 0.264 | 0.0053 | 0.0072 | 0.319 | 2.88 |
| residual_only | 1.0186 | 0.250 | 0.0063 | 0.0044 | 0.341 | 2.01 |
| residual + pred SIGReg(Δ) only | 1.0164 | 0.306 | 0.0060 | 0.0047 | 0.340 | 1.94 |
| residual + pred SADL @ latent | 1.0330 | 0.264 | 0.0064 | 0.0052 | 0.348 | 2.19 |
| **residual + pred SADL @ residual** | **1.0209** | **0.375** | **0.0064** | **0.0056** | **0.386** | **2.16** |
| residual + pred SADL @ residual + encoder SADL | 1.0324 | 0.333 | 0.0064 | 0.0068 | 0.387 | 2.47 |

选择理由（仅基于筛选数据，3 seeds 不具统计效力）：
- 残差架构本身已把 `pred_norm_mse ↓` 从 1.1299 降到约 1.02；
- 在新接入点加入完整 SADL（`residual + pred SADL @ residual`）在残差变体中取得最高 `pellets/episode ↑`（0.375）和最高 `value_imag1_corr ↑`（0.386），同时 `pred_norm_mse ↓` 仅比 residual_only 高 0.0023；`SIGReg only` 消融的规划收益较小（0.306）；
- 额外叠加编码器 SADL 未改善预测归一化误差（1.0324 vs 1.0209）且规划略低（0.333 vs 0.375），因此正式 SADL 臂不包含编码器项，保持最小修正与单一归因；
- 筛选种子 100–102 与正式种子 0–9 不重叠。开发期间只在 seed 0 上做过 baseline 一致性复现（确认与旧结果逐位相同），未在正式种子 0–9 上运行任何 v2 臂。

## 5. 正式预注册协议（运行前冻结）

### 5.1 固定配置
- 臂（顺序固定，3 臂）：
  - `baseline`: `{}`（原版 `TinyJEPA`/`train_on_data` 默认路径）
  - `residual`: `{"pred_residual": true}`（仅架构对照）
  - `sadl_residual`: `{"pred_residual": true, "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}`（SADL 新接入点，`SADLRegularizer` 内部默认 `ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6`，demand 为 `NormalizedSIGReg(m=128, seed=0)`；`sigreg_weight=0.0`，`sadl_weight=0.0`，`rollout_steps=0`）
- 训练 seeds：`0,1,2,3,4,5,6,7,8,9`（与上一轮完全配对）
- 优化/预算：`steps=600`，`batch=128`，`lr=3e-4`（Adam），`sigreg_m=128`，`rollout_steps=0`；无早停、无中途调参
- 训练数据：`collect_episodes(64, 32, seed=12345)`（2048 transitions）；held-out：`collect_episodes(16, 32, seed=54321)`
- 预测评估样本：1024 transitions，`pred_seed=777`（与 `latent_planning_eval.latent_geometry_diagnostics` 相同）
- 价值头：`build_latent_value(..., sigma=8.0, n_imagined=4000, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`（与上一轮相同）
- 规划器：`plan_latent_cem`，strict view 仅暴露 `encode` + `nets["pred"]`；`horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`；24 episodes × 64 steps，`plan_seed=9000`，决策种子公式不变
- 评测代码：复用 `examples/latent_planning_eval.py` 与 `examples/latent_planning_eval.py` 的既有函数（与上一轮预注册同一实现）；不修改 verifier/评测协议

### 5.2 主指标（仅这两个参与判定）
- `pred_norm_mse ↓`：`pred_mse_1step / copy_latent_mse_1step`，固定 held-out 1024 transitions（`pred_seed=777`），越小越好。
- `latent_value_cem_pellets_per_episode ↑`：严格视角 latent 规划每 episode 吃到 pellet 数，越大越好；有效性下限 `mean ≥ 0.75`（固定随机参考 0.375 的 2 倍，沿用上一轮预注册）。
- 稳定改善判据（对每个配对比较分别计算）：≥8/10 seeds 严格改善、平均差（改善方向）> 0、exact one-sided paired sign-flip p < 0.05。

### 5.3 配对比较与判定规则（写定于运行前）
1. **Gate A（管线整体，与上一轮主比较对应）**：`baseline` vs `sadl_residual`。
   - `prediction_A` = `pred_norm_mse ↓` 满足稳定改善判据；
   - `planning_A` = `pellets/episode ↑` 满足稳定改善判据且 `sadl_residual` 均值 ≥ 0.75；
   - `pipeline_pass = prediction_A or planning_A`。
2. **Gate B（SADL 增量归因，最关键）**：`residual` vs `sadl_residual`（同架构，仅差新接入点 SADL）。
   - `prediction_B` = `pred_norm_mse ↓` 满足稳定改善判据；
   - `planning_B` = `pellets/episode ↑` 满足稳定改善判据且 `sadl_residual` 均值 ≥ 0.75；
   - `sadl_incremental_pass = prediction_B or planning_B`。
3. **描述性（不用于通过判定）**：`baseline` vs `residual` 的配对差，用于量化架构本身的效果。
4. **最终结论标签**：
   - `verdict = "PASS"`：仅当 `sadl_incremental_pass` 为真（同时报告 Gate A）；
   - `"ARCHITECTURE_ONLY"`：Gate A 通过但 Gate B 未通过（说明相对 baseline 的改善来自残差架构，SADL 在新接入点无稳定增量）；
   - `"FAIL"`：两者均未通过；
   - 任何种子失败/超时/预算耗尽按实际记录，不删除种子、不放宽判据、不改用子集结果。

### 5.4 次要诊断（仅报告，不参与判定；均标注方向）
- 原始 `pred_mse_1step ↓`、`copy_latent_mse_1step ↓`（尺度相关，仅诊断）
- `action_explained_latent_variance_fraction ↑`
- `predictor_action_to_state_variance_ratio ↑`
- `value_real_corr ↑`、`value_imag1_corr ↑`
- `z_effective_rank ↑`、`pred_z_effective_rank ↑`、`h_effective_rank ↑`（表示健康，不等于任务效果）
- `pred_bridge_active ↑`（评估 batch 上 SADL 桥激活比例）、`enc_bridge_active ↑`
- 残差通道诊断（仅 `pred_residual` 臂）：`residual_rms`（诊断用，无方向）、`residual_latent_cosine`（诊断用）、`residual_delta_effective_rank ↑`、`residual_bridge_active ↑`、`residual_sadl_loss`（诊断）
- `latent_value_cem_mean_distance_px ↓`、action histogram、训练 history 汇总
- 资源成本：每 seed 的 `train_seconds`、`value_head_seconds`、`plan_seconds`、`diagnostics_seconds`；参数总量（三臂应相同）；CPU-only NumPy 环境

### 5.5 完整性约束
- 不修改历史结果文件（sha256 校验）：
  - `experiments/sadl_compare/results.json` = `342d6273d925f158e62d4b6cc4dfa786f00629c16bb27559535fcc043c34096d`
  - `experiments/latent_planning/results.json` = `915c4b7d7abb5998fc7351bc8462f2067a4f7bafd21535b71409ac1eb74774e1`
  - `experiments/sadl_trial/results.json` = `fc167d39781b9311afc690874389dad7093b39179948588f9dbdb581eb8e0750`
- `baseline` 臂应与 `experiments/latent_planning/results.json` 的 baseline 以及 `experiments/sadl_trial/results.json` 的 baseline 逐位一致（脚本内只读校验）。
- 资源上界：固定 600 steps × 128 batch × 10 seeds × 3 臂；预计每臂约 2.5–4 分钟、总计 < 15 分钟；脚本设 wall-clock 上限 40 分钟，超出即中止并如实报告已完成部分，不补跑挑选。
- 正式运行命令（唯一）：`python examples/sadl_v2_compare.py --out experiments/sadl_trial_v2/results.json`
