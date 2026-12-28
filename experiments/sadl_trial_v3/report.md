# SADL v3 筛选报告：rollout 扩展 + SADL@residual（seeds 103–105）

- **筛选判定：`NO_GO`**（预声明判据 G1 未通过；不启动正式 seeds 0–9，不扩批）。
- 筛选 seeds：`103,104,105`（与此前筛选 100–102、正式 0–9 均不重叠）；**本报告是筛选结果，不是正式对照成绩**。
- 代码基线：`feature/sadl`，`aff39c1`（`_rollout_branch` 缩放修复）→ `dbd1e14`（预声明协议 + 筛选脚本）。
- 原始结果：`experiments/sadl_trial_v3/screening.json`（sha256 `f3f28a6acf0325081cda0b6845b126e9fe8b08aa4d33d011e1a216930f905d79`）
- 原始日志：`experiments/sadl_trial_v3/screening.log`（sha256 `dd28e111bcaa68c50512c3b9557cd7147863936581cb3a24a9a63a3204928fbf`）
- 预声明协议：`experiments/sadl_trial_v3/screening_protocol.md`（sha256 `047a057f101ce496d18f3e6e4b8ab72adf2b4f2d031519241515c423c835ed0d`，运行前已提交，运行后未修改）
- 筛选脚本：`examples/sadl_v3_screen.py`（sha256 `64afa5997088806ebd0693e18ae655cb078a7b7a1ae94551186c08daf380a315`）

事实来源约定沿用前轮：**[论文公式]** SADL 目标 `L = L_task + λ_D D(Z) + λ_S S(H, sg(Z))`；**[项目代码事实]** 本仓库实现与脚本行为；**[实验事实]** 以下均为 `screening.json` 中的实测值。

## 1. 本轮改动与筛选配置

### 1.1 `_rollout_branch` 缩放一致性修复（commit `aff39c1`）

**[项目代码事实]** `tiny_jepa/train.py` 的 `_rollout_branch` 原实现返回的 `loss`、`geom_sig_loss`、`geom_sadl_loss` 已按 `H` 取平均，但：
- `gz0`（编码器路径）与 predictor 层累计梯度是 `H` 步之和，未除 `H`（逻辑上比返回的 loss 大 `H` 倍）；
- `rollout_weight` 只乘到了编码器梯度和标量 loss，未乘到 predictor 的 rollout 梯度；
- 几何项（`pred_sigreg_weight`、`pred_sadl_weight`）的 loss 与梯度缩放不一致。

修复：所有 rollout 梯度项（MSE、SIGReg、SADL）统一乘 `1/H`；MSE 项在编码器与 predictor 两侧都乘 `rollout_weight`；几何项按自身系数加权（与 `step()` 组装的标量 loss 一致）；`step()` 不再对已含权重的 `g_roll_z0` 二次乘 `rollout_weight`。`rollout_steps=0` 与默认路径不经过 `_rollout_branch`，逐位不变。

回归测试（`tests/test_sadl_v2.py`，全部通过）：
- `test_rollout_branch_loss_and_gradients_share_h_and_weight_scaling`：独立前向核对返回 loss 为 `H` 步衰减均值（步 k 权重 `0.9^(H-1-k)`，保持既有反向循环衰减顺序不变）；有限差分验证 `gz0` 与 predictor 权重梯度等于 `rollout_weight * loss` 的梯度（`rollout_weight=0.7, H=3`）。
- `test_rollout_branch_residual_skip_gradient_matches_finite_differences`：残差 predictor + `SIGReg` + `SADL@residual` + `rollout_weight=0.5, H=2`，验证 `gz0` 与 predictor 权重梯度等于 `rollout_weight*loss_roll + w_sig*loss_sig + w_sadl*loss_sadl` 的梯度。
- `test_rollout_off_paths_bitwise_unchanged`：与修复前（HEAD `7d561b1`）捕获的参数 sha256 逐位一致：
  - 默认路径：`13851156cd7a86ec15d0ed1407b22e5eb50dfd515422fbd605d2b00f08b1f283`
  - `pred_residual + SADL@residual`（`rollout_steps=0`）：`099f05120ad694b656cd2e5cd46415169652d99e2865f420657600da6e379e2f`

测试命令与结果（Python 3.12.10，NumPy 2.4.6）：
```bash
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_v2.py tests/test_sadl_trial.py tests/test_sadl.py tests/test_planning_latent.py tests/test_model.py tests/test_planning.py -q
# 73 passed, 1 skipped
```
（全量 `pytest tests` 另有 7 个与本轮无关的既有失败：`test_hjepa.py` 5 个、`test_bench.py` 2 个，均因硬编码 checkpoint 路径 `/home/hatch/workspace/tinyjepa/...` 不存在。）

### 1.2 筛选臂与固定配置

| 臂名 | `train_on_data` 参数 | 备注 |
|---|---|---|
| `residual`（A） | `pred_residual=True` | 上轮正式最佳架构 |
| `rollout`（R） | `pred_residual=True, rollout_steps=4` | 已修复缩放的 4 步 rollout；Gate B 同架构对照 |
| `rollout_sadl_residual`（C） | `pred_residual=True, rollout_steps=4, pred_sigreg_weight=0.03, pred_sadl_weight=0.01, pred_sadl_site="residual"` | 候选：rollout + SADL@residual，demand 为 `NormalizedSIGReg(m=128, seed=0)` |

- 训练：`steps=600`、`batch=128`、`lr=3e-4`（Adam）、`sigreg_m=128`、`rollout_weight=1.0`；`SADLRegularizer` 默认 `ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6`；无早停、无中途调参。
- 数据与评测：训练 `collect_episodes(64,32,seed=12345)`（2048 transitions）；held-out `collect_episodes(16,32,seed=54321)`；预测 1024 transitions `pred_seed=777`；价值头 `sigma=8.0, n_imagined=4000, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64`；规划 `plan_latent_cem` strict view（仅 `encode` + `nets["pred"]`），`horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`，24×64 episodes，`plan_seed=9000`。全部复用 `examples/latent_planning_eval.py` 与 `examples/sadl_v2_compare.py` 的既有函数，未修改 verifier/规划协议。
- 运行命令：
```bash
/c/ProgramData/miniforge3/python examples/sadl_v3_screen.py \
  --out experiments/sadl_trial_v3/screening.json \
  2>&1 | tee experiments/sadl_trial_v3/screening.log
```

## 2. 预声明 go/no-go 判据核对

记 `imp` 为改善量（正 = 前者更好）：`C`=`rollout_sadl_residual`，`R`=`rollout`，`A`=`residual`；阈值与 `screening_protocol.md` 完全一致，运行后未改动。

| 判据 | 预声明条件 | 实测 | 结果 |
|---|---|---|---|
| **G0** 完成与完整性 | 9/9 完成，无错误/超时/预算耗尽，历史哈希不变 | 9/9，0 失败，`exceeded=false`，4 个历史结果哈希全部未变 | **通过** |
| **G1-P** SADL 增量-预测路线 | C vs R：3/3 seeds `pred_norm_mse ↓` 严格改善；`Δ_pred ≥ 0.02`；`Δ_plan ≥ −0.05` | 3/3 seeds 均**变差**（`imp_pred = −0.0176, −0.0313, −0.0014`）；`Δ_pred = −0.0168`；`Δ_plan = −0.0972` | **未通过** |
| **G1-Q** SADL 增量-规划路线 | C vs R：3/3 seeds `pellets/episode ↑` 严格改善；`Δ_plan ≥ 0.10`；C 均值 `≥ 0.75`；`Δ_pred ≥ −0.02` | 仅 1/3 改善、1/3 变差、1/3 持平（`+0.0417, −0.3333, 0.0`）；`Δ_plan = −0.0972`；C 均值 `0.4306 < 0.75` | **未通过** |
| **G2-a** 候选 vs 上轮最佳 | C vs A：`Δ_pred_A ≥ −0.02`、`Δ_plan_A ≥ −0.05`，且至少一项严格 > 0 | `Δ_pred_A = +0.0107`（2/3 改善）；`Δ_plan_A = +0.0694`（1/3 改善、1/3 变差、1/3 持平） | **通过** |
| **G2-b** rollout 对照保护 | R vs A：`Δ_pred_R ≥ −0.02`、`Δ_plan_R ≥ −0.05` | `Δ_pred_R = +0.0274`（3/3 改善）；`Δ_plan_R = +0.1667`（2/3 改善） | **通过** |
| **总判定** | G0 ∧ G1 ∧ G2 | G1 两条路线均失败 | **`NO_GO`** |

`decision.basis`：`pre-declared go criteria not met: G1 SADL incremental (Gate B precursor); do not run formal seeds`。**因此没有运行任何正式 seeds 0–9 的 v3 训练。**

## 3. 主指标结果（3 seeds 均值 ± 样本 std）

| 指标（方向） | `residual` | `rollout` | `rollout_sadl_residual` |
|---|---:|---:|---:|
| `pred_norm_mse ↓` | 1.0271 ± 0.0118 | **0.9996 ± 0.0067** | 1.0164 ± 0.0105 |
| `latent_value_cem_pellets_per_episode ↑` | 0.3611 ± 0.1049 | **0.5278 ± 0.1684** | 0.4306 ± 0.1735 |
| `latent_value_cem_mean_distance_px ↓` | 18.0342 ± 1.6764 | 15.5288 ± 1.4165 | 15.4639 ± 0.2096 |

分 seed 配对改善量（正 = 改善；C vs R 为 Gate B 前兆，C vs A 为管线，R vs A 为 rollout 架构描述性）：

| seed | C−R `pred_norm_mse` 改善 ↑ | C−R `pellets` 改善 ↑ | C−A `pred_norm_mse` 改善 ↑ | C−A `pellets` 改善 ↑ | R−A `pred_norm_mse` 改善 ↑ | R−A `pellets` 改善 ↑ |
|---:|---:|---:|---:|---:|---:|---:|
| 103 | −0.0176 | +0.0417 | +0.0132 | 0.0000 | +0.0307 | −0.0417 |
| 104 | −0.0313 | −0.3333 | −0.0097 | −0.1667 | +0.0216 | +0.1667 |
| 105 | −0.0014 | 0.0000 | +0.0286 | +0.3750 | +0.0300 | +0.3750 |
| **均值** | **−0.0168** | **−0.0972** | +0.0107 | +0.0694 | +0.0274 | +0.1667 |

要点：
- **SADL 增量（C vs R）在两个主指标上均无正信号**：`pred_norm_mse ↓` 3/3 seeds 变差；`pellets/episode ↑` 均值下降 0.0972，且候选均值 0.4306 远低于正式有效性下限 0.75。
- **rollout 自身（R vs A）在 3 seeds 上方向性改善**：`pred_norm_mse ↓` 3/3 改善（均值 +0.0274），`pellets/episode ↑` 2/3 改善（0.3611 → 0.5278，均值 +0.1667），但仍低于 0.75；样本仅 3 seeds，属筛选观察，不能当正式成绩。
- `rollout_sadl_residual` 相对 `residual` 均值略优（`pred_norm_mse ↓` +0.0107，`pellets/episode ↑` +0.0694），满足 G2 非劣保护，但显著弱于 `rollout`，说明其增量主要来自 rollout 而非 SADL。

## 4. 次要诊断与失败机制

| 指标（方向） | `residual` | `rollout` | `rollout_sadl_residual` |
|---|---:|---:|---:|
| `pred_mse_1step ↓`（原始尺度） | 0.2605 ± 0.0281 | 0.2121 ± 0.0299 | 0.1804 ± 0.0088 |
| `copy_latent_mse_1step ↓`（原始尺度） | 0.2538 ± 0.0295 | 0.2122 ± 0.0300 | 0.1776 ± 0.0103 |
| `action_explained_latent_variance_fraction ↑` | 0.0062 ± 0.0056 | 0.0035 ± 0.0017 | 0.0044 ± 0.0009 |
| `predictor_action_to_state_variance_ratio ↑` | 0.0034 ± 0.0012 | 0.0041 ± 0.0001 | 0.0061 ± 0.0002 |
| `value_real_corr ↑` | 0.4581 ± 0.0632 | 0.5329 ± 0.0853 | 0.5267 ± 0.1058 |
| `value_imag1_corr ↑` | 0.3308 ± 0.0665 | 0.3401 ± 0.0804 | 0.3412 ± 0.0848 |
| `z_effective_rank ↑` | 2.0673 ± 0.7369 | 1.5376 ± 0.3028 | 1.8438 ± 0.4085 |
| `pred_z_effective_rank ↑` | 2.0770 ± 0.6769 | 1.6336 ± 0.3961 | 1.9192 ± 0.4688 |
| `pred_h_effective_rank ↑` | 3.1934 ± 1.5387 | 2.4005 ± 1.0008 | **8.8590 ± 4.6333** |
| `residual_delta_effective_rank ↑` | 9.9395 ± 2.5994 | 5.5820 ± 1.9736 | **8.7916 ± 1.5370** |
| `residual_norm_sigreg_loss ↓` | 0.1474 ± 0.0222 | 0.2127 ± 0.0656 | **0.1065 ± 0.0124** |
| `residual_sadl_loss ↓` | 1.9223 ± 1.2804 | 1.7023 ± 1.7000 | **0.4315 ± 0.4026** |
| `residual_latent_rms`（尺度诊断，无方向） | 1.7825 ± 0.1285 | 1.5397 ± 0.0867 | 1.4051 ± 0.0661 |
| `residual_rms`（尺度诊断，无方向） | 0.2000 ± 0.0180 | 0.1920 ± 0.0362 | 0.1788 ± 0.0107 |
| `residual_latent_cosine`（诊断，无固定方向） | −0.4419 ± 0.0639 | −0.4205 ± 0.0814 | −0.4285 ± 0.0546 |
| `residual_bridge_active ↑`（评估几何） | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

**失败机制（基于上述实测）：**

1. **SADL 在 rollout 之上仍把任务指标拉差，而不是补齐动作信号。** 相对 `rollout`，`rollout_sadl_residual` 的 `pred_norm_mse ↓` 3/3 seeds 变差（0.9996 → 1.0164，均值 −0.0168），`latent_value_cem_pellets_per_episode ↑` 均值下降 0.0972（0.5278 → 0.4306）。SADL 的 supply 梯度仍只写 `H_pred`，demand `NormalizedSIGReg` 只约束 `Δ` 的 batch 边缘几何，不能凭空产生动作条件信息。
2. **表示健康改善不等于任务收益。** 加入 SADL 后，`pred_h_effective_rank ↑` 2.4005 → 8.8590、`residual_delta_effective_rank ↑` 5.5820 → 8.7916、`residual_norm_sigreg_loss ↓` 0.2127 → 0.1065、`residual_sadl_loss ↓` 1.7023 → 0.4315、`predictor_action_to_state_variance_ratio ↑` 0.0041 → 0.0061，`action_explained_latent_variance_fraction ↑` 仅 0.0035 → 0.0044（均仍 <1%）；与此同时归一化预测误差与规划均变差。这些是容量/几何指标，不能当作任务效果。
3. **原始尺度误差下降主要来自 latent/残差尺度收缩，而非相对 copy 的预测优势。** SADL 臂 `pred_mse_1step ↓` 0.2121 → 0.1804 与 `copy_latent_mse_1step ↓` 0.2122 → 0.1776 同时下降，`residual_latent_rms` 1.5397 → 1.4051、`residual_rms` 0.1920 → 0.1788；copy 基线下降更多，导致比值 `pred_norm_mse ↓` 变差。这与 v2 正式对照中观察到的尺度效应一致。
4. **动作信号本身仍是瓶颈。** 即使有 4 步 rollout，`rollout` 臂 `action_explained_latent_variance_fraction ↑` 仅 0.35%（`residual` 0.62%），`predictor_action_to_state_variance_ratio ↑` 0.41%；rollout 改善了预测/规划方向（描述性 3/3 `pred_norm_mse ↓`、均值规划 0.5278 ↑），但离 0.75 下限仍远，且动作敏感性没有成为主导因素，SADL 无法在此基础上产生稳定增量。

## 5. 成本、完成率与失败分类

- 运行：9 个计划 run 全部完成（`completed_runs=9/9`，`completion_rate=1.0`），wall time **147.18 s**（上限 900 s，未超时，`exceeded=false`）。
- 失败分类：`none=9`，`training_error=0`，`evaluation_error=0`，`budget_exceeded=0`。
- 参数总量：三臂均为 **219,461**（残差 skip 不新增参数）。
- 每 run 均值（秒）：

| 臂 | train | value_head | diagnostics | plan | total |
|---|---:|---:|---:|---:|---:|
| `residual` | 9.01 | 0.57 | 0.05 | 2.15 | 11.79 |
| `rollout` | 11.34 | 0.55 | 0.05 | 2.20 | 14.14 |
| `rollout_sadl_residual` | 20.27 | 0.58 | 0.05 | 2.23 | 23.13 |

- 每 seed 规划预算：24 episodes × 64 steps = 1536 次决策，每次 `n_samples=64 × n_iters=3 = 192` 个 horizon-4 候选 rollout（评估代码沿用上一轮，无捷径）。
- 完整性：历史结果只读校验全部未变：
  - `experiments/sadl_compare/results.json` = `342d6273…c34096d`
  - `experiments/latent_planning/results.json` = `915c4b7d…4774e1`
  - `experiments/sadl_trial/results.json` = `fc167d39…e0750`
  - `experiments/sadl_trial_v2/results.json` = `b0b1a20e…cbcb05`

## 6. 结论与下一项直接动作

**结论：`NO_GO`。** 预声明 G1（SADL 相对同架构 `rollout` 的增量，预测或规划任一）未通过：`rollout_sadl_residual` 相对 `rollout` 在 `pred_norm_mse ↓` 上 3/3 seeds 变差（均值 −0.0168），规划均值下降 0.0972 且低于 0.75 下限；因此不扩批、不运行正式 seeds 0–9，筛选结果不作为正式成绩。SADL 仍只改善残差通道的几何/有效秩/几何损失，但动作解释方差仍 <1%，且伴随 latent/残差尺度收缩，未能转化为预测或规划收益。

**下一项直接动作（下一轮）：**

1. 在 `rollout` 架构上新增 **动作条件辅助目标**：一个 opt-in 的 predictor 隐藏态动作分类头 `H_pred → a_t`（5 类交叉熵；`H_pred` 正是 SADL supply 写入的站点），强制 `H_pred` 编码动作信息；默认关闭、不改变默认路径与 checkpoint 键，先写梯度有限差分测试与 `rollout_steps=0`/默认路径逐位不变回归。
2. 先做验证：在 seed 0 的小预算探针确认 `action_explained_latent_variance_fraction ↑` / `predictor_action_to_state_variance_ratio ↑` 明显上升且 `pred_norm_mse ↓` 不退步；然后在新 held-out 筛选 seeds `106–108` 上按“先写协议、再运行”的流程比较 `rollout` vs `rollout + action_aux` vs `rollout + action_aux + SADL@residual`（沿用 600 steps、batch 128 与同一 verifier/规划协议），只有达到预声明 go 条件才为正式 seeds 0–9 单独预注册 10-seed 三臂对照；Gate B 与 0.75 下限不放宽。
3. 不在本轮直接对 `rollout` 单独扩正式批：rollout 的 3-seed 方向性改善仅作筛选观察，且规划均值 0.5278 仍低于 0.75；下一轮先解决动作信号瓶颈，再评估是否需要正式对照 rollout。

## 7. 复现命令

```bash
# 修复回归 + 相关测试
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_v2.py tests/test_sadl_trial.py tests/test_sadl.py tests/test_planning_latent.py tests/test_model.py tests/test_planning.py -q

# 本轮筛选（预声明协议见 experiments/sadl_trial_v3/screening_protocol.md）
/c/ProgramData/miniforge3/python examples/sadl_v3_screen.py \
  --out experiments/sadl_trial_v3/screening.json \
  2>&1 | tee experiments/sadl_trial_v3/screening.log
```
