# SADL v3 筛选方案与 go/no-go 判据（运行前写定）

- 写定时间（UTC）：2026-12-28T10:00:31Z
- 代码基线：`feature/sadl`，commit `aff39c1b6b6fa66d5c42c92b2459ad35bcf0a546`（已包含 `_rollout_branch` 的 1/H 与 `rollout_weight` 缩放一致性修复及回归测试）
- 筛选脚本：`examples/sadl_v3_screen.py`
- 原始结果：`experiments/sadl_trial_v3/screening.json`
- 原始日志：`experiments/sadl_trial_v3/screening.log`
- 本文件在运行任何筛选 seed 之前写定并提交；运行后不得修改判据。脚本在结果 JSON 中记录本文件的 sha256。

## 0. 定位

本轮筛选只回答“是否值得为这三个臂投入正式 10-seed 对照”，**不是正式结果**，不进入任何最终 PASS/FAIL 判定。筛选 seeds `103,104,105` 与此前筛选 seeds `100–102`、正式 seeds `0–9` 均不重叠。

## 1. 固定配置（与 v2 正式对照相同，仅新增 rollout 臂）

三臂（顺序固定）：

| 臂名 | `train_on_data` 参数 | 说明 |
|---|---|---|
| `residual` | `{"pred_residual": true}` | 上轮最佳架构，作为参照（`A`） |
| `rollout` | `{"pred_residual": true, "rollout_steps": 4}` | 残差架构 + 已修复缩放的 4 步 rollout（`R`），Gate B 同架构对照 |
| `rollout_sadl_residual` | `{"pred_residual": true, "rollout_steps": 4, "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}` | 候选臂（`C`）：rollout + SADL@residual（demand 为 `NormalizedSIGReg(m=128, seed=0)`） |

- `rollout_weight=1.0`（默认），`SADLRegularizer` 内部默认 `ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6`；`sigreg_weight=0.0`，`sadl_weight=0.0`。
- 训练：`steps=600`，`batch=128`，`lr=3e-4`（Adam），`sigreg_m=128`，无早停、无中途调参。
- 数据：`collect_episodes(64, 32, seed=12345)`（2048 transitions）；held-out：`collect_episodes(16, 32, seed=54321)`。
- 评估（完全复用上一轮 verifier/规划协议，不修改）：
  - `pred_mse_1step`、`copy_latent_mse_1step`、`pred_norm_mse = pred_mse/copy_mse`：固定 held-out 1024 transitions，`pred_seed=777`；
  - 价值头：`build_latent_value(..., sigma=8.0, n_imagined=4000, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`；
  - 规划：`plan_latent_cem`，strict view 仅 `encode` + `nets["pred"]`，`horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`；24 episodes × 64 steps，`plan_seed=9000`，决策种子公式不变；
  - 复用 `examples/latent_planning_eval.py` 与 `examples/sadl_v2_compare.py` 中的既有评测函数。
- 资源上界：`max_seconds=900`（9 个 run，预计 3–7 分钟）。超时立即停止后续 run；不删除已完成 run、不挑选子集。

## 2. 记录项

- 每个 run：`seed`、`status`（`completed`/`error`）、`failure_class`（`none`/`training_error`/`evaluation_error`/`budget_exceeded`）、各阶段时间（`train_seconds`、`value_head_seconds`、`diagnostics_seconds`、`plan_seconds`、`total_seconds`）、参数总量、全部主指标/次要诊断、`per_episode_pellets`、训练 history 汇总。
- 总预算：`planned_runs=9`、`completed_runs`、`completion_rate`、`wall_seconds`、`max_seconds`、`exceeded`、`failure_counts`。
- 完整性：历史结果文件 sha256 只读校验（见 §5）。

## 3. 主指标（仅这两个用于判据）

- `pred_norm_mse ↓`：`pred_mse_1step / copy_latent_mse_1step`，越小越好。
- `latent_value_cem_pellets_per_episode ↑`：严格视角 latent 规划每 episode 吃 pellet 数，越大越好；正式有效性下限 `mean ≥ 0.75`（固定随机参考 0.375 的 2 倍，不放宽）。

次要诊断仅报告、不参与筛选决策：原始 `pred_mse_1step ↓`、`copy_latent_mse_1step ↓`、`action_explained_latent_variance_fraction ↑`、`predictor_action_to_state_variance_ratio ↑`、`value_real_corr ↑`、`value_imag1_corr ↑`、有效秩 `↑`、`residual_bridge_active ↑`、`residual_delta_effective_rank ↑`、残差 RMS/cosine、规划距离 `↓`、action histogram。

## 4. 预先写定的 go/no-go 判据（3 个配对 seed：103,104,105）

记每个 seed 的“改善量”（正值表示候选/比较对象更好，严格改善阈值 `1e-12`）：

- SADL 增量（`C` 相对 `R`）：
  - `imp_pred(s) = pred_norm_mse(R,s) − pred_norm_mse(C,s)`
  - `imp_plan(s) = pellets(C,s) − pellets(R,s)`
- 管线（`C` 相对 `A`）：
  - `imp_pred_A(s) = pred_norm_mse(A,s) − pred_norm_mse(C,s)`
  - `imp_plan_A(s) = pellets(C,s) − pellets(A,s)`
- rollout 相对 residual（`R` 相对 `A`）：
  - `imp_pred_R(s) = pred_norm_mse(A,s) − pred_norm_mse(R,s)`
  - `imp_plan_R(s) = pellets(R,s) − pellets(A,s)`

以上对 3 个 seed 取均值记作 `Δ_pred`、`Δ_plan`、`Δ_pred_A`、`Δ_plan_A`、`Δ_pred_R`、`Δ_plan_R`。

**GO 当且仅当以下 G0、G1、G2 全部成立：**

- **G0（完成与完整性）**：`completed_runs == planned_runs == 9`，无 `training_error` / `evaluation_error` / `budget_exceeded`，`exceeded == false`，历史结果文件 sha256 未变。
- **G1（Gate B 前兆：SADL 增量，`C` vs `R`），以下两条路线至少一条成立：**
  - **P（预测路线）**：3/3 seeds `imp_pred(s) > 1e-12`；`Δ_pred ≥ 0.02`；且 `Δ_plan ≥ −0.05`（规划不得明显变差）。
  - **Q（规划路线）**：3/3 seeds `imp_plan(s) > 1e-12`；`Δ_plan ≥ 0.10`；`C` 的 `pellets/episode ↑` 均值 `≥ 0.75`（正式下限在当前筛选中可达）；且 `Δ_pred ≥ −0.02`（预测不得明显变差）。
- **G2（管线与对照保护）**：
  - `C` 相对 `A` 非劣：`Δ_pred_A ≥ −0.02` 且 `Δ_plan_A ≥ −0.05`；并且 `Δ_pred_A > 0` 或 `Δ_plan_A > 0` 至少一个严格成立（组合臂均值至少优于上轮最佳 `residual` 一项）；
  - `R` 相对 `A` 非劣：`Δ_pred_R ≥ −0.02` 且 `Δ_plan_R ≥ −0.05`（防止 SADL 只是修补一个明显退化的 rollout 对照）。

**阈值依据（运行前）**：v2 正式对照 Gate B 的配对差标准差为 `pred_norm_mse` 0.0229、`pellets/episode` 0.1710；容差 0.02 / 0.05 约为 0.9σ / 0.3σ，路线阈值 0.02 / 0.10 约为 0.9σ / 0.6σ。`pred_norm_mse` 阈值 0.02 约为残差架构效果（0.0899）的 22%。3/3 严格改善配合效应量阈值，避免纯噪声触发扩批。

**判定规则**：

- `verdict = "GO"`：G0 ∧ G1 ∧ G2；唯一允许进入正式预注册的情形。
- `verdict = "NO_GO"`：任一不成立（含任何未完成/超时/错误）。
- 不得在看到结果后修改本文件、阈值或臂定义。

## 5. 完整性约束

历史结果文件 sha256 只读校验（不得修改）：

- `experiments/sadl_compare/results.json` = `342d6273d925f158e62d4b6cc4dfa786f00629c16bb27559535fcc043c34096d`
- `experiments/latent_planning/results.json` = `915c4b7d7abb5998fc7351bc8462f2067a4f7bafd21535b71409ac1eb74774e1`
- `experiments/sadl_trial/results.json` = `fc167d39781b9311afc690874389dad7093b39179948588f9dbdb581eb8e0750`
- `experiments/sadl_trial_v2/results.json` = `b0b1a20e28eb9baf2311cd2fa32538cfb966fb7d88d90bd9e80f305364cbcb05`
- `experiments/sadl_trial_v2/preregistration.md`（只读基准，不在本轮修改）
- 运行前 `_rollout_branch` 修复已由 `tests/test_sadl_v2.py::test_rollout_off_paths_bitwise_unchanged` 锁定 `rollout_steps=0` 默认路径与 residual+SADL 路径的参数哈希与修复前逐位一致。

## 6. 若 GO：正式实验的预定规则（届时单独预注册并记录文件哈希）

- 正式 seeds：`0,1,2,3,4,5,6,7,8,9`（10 seeds，配对）；三臂：`residual`、`rollout`、`rollout_sadl_residual`（同 §1 配置，`steps=600, batch=128`）。
- 主指标与正式判据完全沿用 v2，不放宽：
  - 稳定改善判据：≥8/10 seeds 严格改善、平均改善 > 0、exact one-sided paired sign-flip p < 0.05；
  - `pred_norm_mse ↓` 单独可过；`latent_value_cem_pellets_per_episode ↑` 需同时满足稳定改善且 `rollout_sadl_residual` 均值 `≥ 0.75`；
- **Gate B（SADL 增量，最关键）**：`rollout` vs `rollout_sadl_residual`；**Gate A（管线整体）**：`residual` vs `rollout_sadl_residual`；`residual` vs `rollout` 为描述性；
- `verdict = "PASS"` 仅当 Gate B 通过；Gate A 通过而 Gate B 未通过记 `"ARCHITECTURE_ONLY"`；两者均未通过记 `"FAIL"`；任何错误/超时/预算耗尽按实际记录，判 `"INCOMPLETE"`。
- 正式预注册必须在看到任何正式 seed 结果之前写定并记录 sha256。

## 7. 运行命令（唯一）

```bash
/c/ProgramData/miniforge3/python examples/sadl_v3_screen.py \
  --out experiments/sadl_trial_v3/screening.json \
  2>&1 | tee experiments/sadl_trial_v3/screening.log
```
