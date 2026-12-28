# SADL v2 实验报告：残差 predictor + 动作残差通道 SADL（10 seeds）

- 日期（UTC）：2026-12-28
- 预注册：`experiments/sadl_trial_v2/preregistration.md`（sha256 见 `results.json`）
- 代码 commit：`a328c01`（正式运行时 `results.json` 记录的 `git_commit`）
- 原始结果：`experiments/sadl_trial_v2/results.json`
- 运行日志：`experiments/sadl_trial_v2/run.log`
- 筛选记录：`experiments/sadl_trial_v2/screening.json`（held-out seeds 100–102，非正式）
- 复现命令：`python examples/sadl_v2_compare.py --out experiments/sadl_trial_v2/results.json`

## 1. 结论（先给结果）

**结论：`ARCHITECTURE_ONLY`（SADL 新接入点增量未通过，残差架构本身通过预测主指标 Gate A）。**

- **Gate A（管线整体，`baseline` vs `sadl_residual`）**：`pred_norm_mse ↓` 从 1.1119±0.0473 降到 1.0266±0.0266，10/10 seeds 严格改善，平均改善 0.0853±0.0358，exact one-sided sign-flip **p = 0.0009766**，满足预注册稳定改善判据。但规划主指标 `latent_value_cem_pellets_per_episode ↑` 7/10 改善，均值 0.4875 < 有效性下限 0.75，p = 0.0752，未通过。
- **Gate B（SADL 增量归因，同架构 `residual` vs `sadl_residual`）**：`pred_norm_mse ↓` 4/10 改善（6/10 变差），平均差 **−0.0046±0.0229**（负值=变差），p = 0.7314；规划 6/10 改善，平均 +0.0500±0.1710，p = 0.2021，且 `sadl_residual` 规划均值 0.4875 仍低于 0.75 下限。**未通过。**
- **架构对照（描述性，`baseline` vs `residual`）**：`pred_norm_mse ↓` 10/10 改善，平均改善 0.0899±0.0360，p = 0.0009766；规划 6/10 改善，p = 0.2998。即 Gate A 的预测改善几乎全部由**残差 predictor 架构**贡献（0.1119→1.0220），新接入点 SADL 在此基础上没有稳定增量（1.0220→1.0266）。
- **表示健康与任务效果的区分**：新接入点确实改变了残差通道（`residual_delta_effective_rank ↑` 8.72→12.22、`pred_h_effective_rank ↑` 2.38→9.88、`predictor_action_to_state_variance_ratio ↑` 0.0043→0.0056、`value_imag1_corr ↑` 0.369→0.384、规划均值 0.438→0.488），但这些都是次要诊断/方向性趋势，**未转化为稳定主指标改善**，不能当作任务效果宣称。
- **完整性**：30/30 runs 完成，无超时、无预算耗尽（总耗时 386.9 s，上限 2400 s）；三臂参数总量均 219,461；历史结果文件 sha256 全部未变；本实验 `baseline` 臂与 `experiments/latent_planning/results.json`、`experiments/sadl_trial/results.json` 的 baseline 逐位一致（10/10 seeds，最大差 0.0）。

## 2. 预注册判定结果

| Gate | 比较 | 主指标 | 改善 seeds | 平均改善±std | p（单侧符号翻转） | 稳定改善 | 下限/通过 |
|---|---|---|---:|---:|---:|---|---|
| A 管线整体 | baseline → sadl_residual | pred_norm_mse ↓ | 10/10 | +0.0853±0.0358 | 0.0009766 | 是 | 通过 |
| A 管线整体 | baseline → sadl_residual | pellets/episode ↑ | 7/10 | +0.0917±0.1699 | 0.0752 | 否 | 均值 0.4875 < 0.75，未通过 |
| B SADL 增量 | residual → sadl_residual | pred_norm_mse ↓ | 4/10 | −0.0046±0.0229 | 0.7314 | 否 | 未通过 |
| B SADL 增量 | residual → sadl_residual | pellets/episode ↑ | 6/10 | +0.0500±0.1710 | 0.2021 | 否 | 均值 0.4875 < 0.75，未通过 |
| 描述性 | baseline → residual | pred_norm_mse ↓ | 10/10 | +0.0899±0.0360 | 0.0009766 | 是 | 不判定 |
| 描述性 | baseline → residual | pellets/episode ↑ | 6/10 | +0.0417±0.2222 | 0.2998 | 否 | 不判定 |

判定规则（运行前写定）：`PASS` 需 Gate B 通过；仅 Gate A 通过为 `ARCHITECTURE_ONLY`；两者均未通过为 `FAIL`。本次结果 = `ARCHITECTURE_ONLY`。

## 3. 主指标与诊断指标（10 seeds 均值 ± 样本 std）

### 3.1 主指标

| 指标（方向） | baseline | residual（仅架构对照） | sadl_residual（新接入点） |
|---|---:|---:|---:|
| pred_norm_mse ↓ | 1.1119 ± 0.0473 | 1.0220 ± 0.0250 | 1.0266 ± 0.0266 |
| latent_value_cem_pellets_per_episode ↑ | 0.3958 ± 0.1062 | 0.4375 ± 0.2267 | 0.4875 ± 0.1390 |
| 规划有效性下限 mean ≥ 0.75 | 否 | 否 | 否（0.4875） |

### 3.2 次要指标（仅诊断，不参与判定）

| 指标（方向） | baseline | residual | sadl_residual |
|---|---:|---:|---:|
| pred_mse_1step ↓（原始，尺度敏感） | 0.2617 ± 0.0274 | 0.2670 ± 0.0386 | 0.2348 ± 0.0242 |
| copy_latent_mse_1step ↓ | 0.2363 ± 0.0318 | 0.2615 ± 0.0385 | 0.2290 ± 0.0259 |
| latent_value_cem_mean_distance_px ↓ | 15.9001 ± 1.1228 | 16.0143 ± 1.4815 | 15.5093 ± 1.1136 |
| action_explained_latent_variance_fraction ↑ | 0.0098 ± 0.0043 | 0.0073 ± 0.0028 | 0.0076 ± 0.0029 |
| predictor_action_to_state_variance_ratio ↑ | 0.0063 ± 0.0021 | 0.0043 ± 0.0018 | 0.0056 ± 0.0017 |
| value_real_corr ↑ | 0.5200 ± 0.0702 | 0.5079 ± 0.0665 | 0.5299 ± 0.0614 |
| value_imag1_corr ↑ | 0.2590 ± 0.1027 | 0.3693 ± 0.0393 | 0.3842 ± 0.0388 |
| h_effective_rank（编码器）↑ | 3.5463 ± 0.8931 | 3.0430 ± 0.7642 | 3.5879 ± 0.7333 |
| z_effective_rank（编码器）↑ | 2.4021 ± 0.6355 | 1.9621 ± 0.5421 | 2.2582 ± 0.5244 |
| pred_h_effective_rank（predictor）↑ | 2.8809 ± 0.9293 | 2.3820 ± 0.9309 | 9.8814 ± 2.7835 |
| pred_z_effective_rank（predictor 输出）↑ | 2.3513 ± 0.6509 | 2.1086 ± 0.6176 | 2.4138 ± 0.6204 |
| residual_delta_effective_rank ↑ | — | 8.7210 ± 2.7092 | 12.2247 ± 2.1629 |
| residual_h_effective_rank ↑ | — | 2.3820 ± 0.9309 | 9.8814 ± 2.7835 |
| residual_bridge_active ↑（评估 batch） | — | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| residual_norm_sigreg_loss ↓（demand 能量） | — | 0.1269 ± 0.0450 | 0.0642 ± 0.0172 |
| residual_sadl_loss ↓（诊断） | — | 2.5967 ± 0.9235 | 0.6536 ± 0.3862 |
| bridge_active（编码器，评估）↑ | 0.1000 ± 0.3162 | 0.2000 ± 0.4216 | 0.2000 ± 0.4216 |
| pred_bridge_active（latent 站点，评估）↑ | 0.2000 ± 0.4216 | 0.2000 ± 0.4216 | 0.0000 ± 0.0000 |

说明：残差臂的 `pred_z_effective_rank` 来自 latent 站点 `(H_pred, Z_pred)` 诊断；新接入点训练/评估的是残差通道 `(H_pred, Δ)`，对应 `residual_*` 行。`sadl_residual` 的 latent 站点未训练，所以 `pred_bridge_active` 为 0；`residual_bridge_active` 为 1 表示评估 batch 上残差通道 SADL 桥全部激活（训练 history 中 `pred_sadl_uses_excitation` 均值 1.0，`pred_bridge_active` 均值 0.991）。

### 3.3 中性诊断（无优劣方向，不参与判定）

| 中性诊断 | residual | sadl_residual |
|---|---:|---:|
| residual_rms | 0.2051 ± 0.0105 | 0.1889 ± 0.0169 |
| residual_latent_rms | 1.6574 ± 0.2390 | 1.5381 ± 0.2003 |
| residual_latent_cosine | −0.4404 ± 0.0717 | −0.3940 ± 0.0726 |
| residual_q | 0.7332 ± 0.0561 | 0.8111 ± 0.0281 |
| residual_k | 0.1539 ± 0.0382 | 0.3784 ± 0.0723 |

## 4. 机制解释（为什么只通过架构、不通过 SADL 增量）

1. **残差架构解决了“predictor 不如 copy”的问题**：原版 MLP predictor 必须用 64 维隐藏层重新构造下一 latent 的状态分量，`pred_mse_1step ↓` 0.2617 > `copy_latent_mse_1step ↓` 0.2363，`pred_norm_mse ↓` 1.1119 > 1。改成 `ẑ = z + Δ` 后，输出自带恒等捷径，`pred_norm_mse ↓` 降到 1.0220（`pred_mse_1step ↓` 0.2670 vs `copy_latent_mse_1step ↓` 0.2615），且 10/10 seeds 改善。注意残差臂的原始 pred/copy MSE 都略高于 baseline（编码器表示尺度随训练目标改变），归一化比值下降主要来自“不再需要重建状态”的架构效应；这是尺度敏感原始 MSE 会误导、必须看归一化主指标的原因。
2. **SADL 新接入点只改善了残差通道的健康度/读出一致性，没有带来稳定任务增量**：新接入点训练后，predictor `H_pred` 有效秩 2.38→9.88、`Δ` 有效秩 8.72→12.22、归一化 demand 能量 0.127→0.064、`predictor_action_to_state_variance_ratio ↑` 0.0043→0.0056（+30%）、`value_imag1_corr ↑` 0.369→0.384、`latent_value_cem_pellets_per_episode ↑` 0.4375→0.4875（+0.05，6/10 seeds）。但 `pred_norm_mse ↓` 反而从 1.0220 略升到 1.0266（Gate B 4/10 改善，p=0.7314），规划 p=0.2021 且均值仍远低于 0.75 下限。即：**有效秩和桥激活上升属于表示健康改善，不能冒充最终任务效果**。
3. **失败机制——动作信号仍然太弱，几何正则无法“制造”动作敏感性**：
   - `action_explained_latent_variance_fraction ↑` 仅 0.76%（residual 0.73%，baseline 0.98%）；`predictor_action_to_state_variance_ratio ↑` 0.0056 仍 <1%；编码器 latent 中动作可解释的下一 latent 残差方差不足 1%。
   - `residual_latent_cosine` 为 −0.39 至 −0.44：残差通道 `Δ` 有相当部分与当前状态 `z` 反相关，更像是在补偿 online encoder 与 EMA target encoder 的几何差/状态漂移，而不是纯粹的动作效应；`Δ` 幅度 0.19 相对 latent 幅度 1.54 也较小（约 12%）。
   - SADL 的 supply 梯度只写 `H_pred`，demand 只约束 `Δ` 的边缘分布（零均值/各向同性），不改变 JEPA 一步 MSE 的信号结构：损失仍主要被不可控的干扰球运动和状态变化主导，动作效应占比太小，因此 SADL 能把残差方向“铺开”却不能提高动作相关的预测精度。
4. **与上一轮接入点对比**：上一轮 SADL（编码器 + predictor latent 站点）`pred_norm_mse ↓` 1.1635、规划 0.4333、编码器 H/Z 秩 4.33/2.75；本轮 `sadl_residual` 为 1.0266、0.4875、残差通道秩 12.22。预测主指标差距主要来自残差架构（`residual` 1.0220），SADL 增量在 10 seeds 上不成立。

## 5. 有效输出与资源成本边界

- **有效输出（工件的实际作用）**：
  - `experiments/sadl_trial_v2/results.json`：3 臂 × 10 seeds = 30 runs，含每 seed 主/次指标、诊断、规划 per-episode pellets、action histogram、训练 history 汇总、耗时、值头训练信息、预注册判定与只读一致性校验。
  - `experiments/sadl_trial_v2/run.log`：正式运行原始 stdout。
  - 代码/测试：commit `a328c01`（`ResidualMLP`、`NormalizedSIGReg`、`pred_residual`、`pred_sadl_site`、测试 `tests/test_sadl_v2.py` 等）。
- **资源成本边界**：
  - 环境：纯 NumPy CPU，无 GPU、无额外依赖；参数总量三臂均 219,461（残差 skip 不增加参数）。
  - 训练：30 runs × 600 steps × batch 128 = 2,304,000 step-samples；每 seed 训练耗时均值 baseline 9.34 s、residual 9.77 s、sadl_residual 11.26 s。
  - 评测：每 seed 价值头 0.58–0.60 s（1500 steps × batch 128） + 诊断 0.05 s + 规划 2.05–2.17 s（24 episodes × 64 steps = 1536 次决策；每次 CEM 64×3 次候选 rollout，horizon 4）。
  - 单 seed 总耗时均值：baseline 12.02 s、residual 12.59 s、sadl_residual 14.08 s；30 runs 总 wall time 386.9 s（预算上限 2400 s，未触发；`completed_runs=30/30`）。
  - 内存峰值未单独测量；固定上限由 600×128 batch 与既有数组形状约束。

## 6. 已尝试的修正与下一步动作

**本轮已尝试的修正**（均有代码/测试/原始结果）：把 predictor 改为无新增参数的残差形式 `z + Δ`，把 SADL 从 `(H_pred, Z_pred)` 移到 `(H_pred, Δ)` 并改用尺度不变的 `NormalizedSIGReg` 作为 demand；在 held-out seeds 100–102 上筛选 6 个候选后，按预注册在 seeds 0–9 做了 3 臂对照。结果：残差架构通过 Gate A 的预测指标，SADL 新接入点在 Gate B 失败。

**下一轮具体动作（按证据优先级）**：
1. **先补动作敏感信号，再谈 SADL 几何**：在 `residual` 架构上加入多步 rollout 训练（上一轮单 seed 探针中 `rollout_steps=4` 使 `value_imag1_corr ↑` 0.034→0.230、单 seed 规划 0.333→0.542，但未做正式多 seed 对照），同时先把 `_rollout_branch` 的 loss 与梯度按 H 统一缩放（当前返回 `loss/H` 但梯度是未除 H 的和，属既有不一致，须补测试）。在**新的 held-out 筛选种子 103–105** 上比较 `residual` vs `residual + rollout_steps=4` vs `residual + rollout_steps=4 + SADL@residual`（同预算 600 steps、batch 128）；若 Gate B 方向性信号稳定，再预注册 10-seed 正式对照，继续使用同一 `pred_norm_mse ↓` + `pellets/episode ↑`（下限 0.75 不降低）判据。
2. **若 rollout 后 Gate B 仍失败，改接入更直接的动作条件目标**：增加动作条件辅助损失（如逆动力学 / 动作对比辅助头）以提升 `action_explained_latent_variance_fraction ↑`，再在 `(H_pred, Δ)` 上启用 SADL；或将 SADL 接入位置迁到动作条件辅助头的表示层，并要求在新接入点预注册同架构对照 + 10 seeds。
3. **规划上限问题单独排查**：当前即使最佳 `sadl_residual` 规划均值 0.4875 仍低于 0.75 下限（随机参考 0.375），下一轮需同时检查 `LatentValue`/CEM 的规划瓶颈（例如值头质量 `value_real_corr` ~0.53、`value_imag1_corr` ~0.38），避免把规划上限误归因于 SADL；在规划主指标未过下限前不宣称规划效果。
