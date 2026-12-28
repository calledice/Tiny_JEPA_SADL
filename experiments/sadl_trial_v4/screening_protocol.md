# SADL v4 筛选方案与 go/no-go 判据（运行前写定）

- 写定时间（UTC）：2026-12-28T10:17:53Z
- 代码基线：`feature/sadl`，commit `27d19c5435f6132b0c5b56f587670f071a90d815`（已包含默认关闭的 `action_aux` 动作条件辅助头、梯度检查与逐位不变回归测试）
- 筛选脚本：`examples/sadl_v4_screen.py`
- 原始结果：`experiments/sadl_trial_v4/screening.json`
- 原始日志：`experiments/sadl_trial_v4/screening.log`
- 本文件在运行任何筛选 seed 之前写定并提交；运行后不得修改判据。脚本在结果 JSON 中记录本文件的 sha256。

## 0. 定位

本轮筛选检验两件事：(a) 在 `rollout` 上加入 `action_aux`（`H_pred → a_t` 五分类交叉熵辅助头）是否真正抬高 `action_explained_latent_variance_fraction ↑`（编码器 latent 中由动作解释的下一状态残差方差比例）；(b) 在动作信号被抬高之后，SADL@residual 是否相对同架构 `rollout_action_aux` 对照在 Gate B 前兆（预测或规划）上出现稳定增量。筛选只回答“是否值得为这三个臂投入正式 10-seed 对照”，**不是正式结果**，不进入任何最终 PASS/FAIL 判定。筛选 seeds `106,107,108` 与此前筛选 seeds `100–102`、`103–105` 及正式 seeds `0–9` 均不重叠。

## 1. 固定配置（与 v3 筛选相同，仅新增 `action_aux`）

三臂（顺序固定）：

| 臂名 | `train_on_data` 参数 | 说明 |
|---|---|---|
| `rollout`（`A`） | `{"pred_residual": true, "rollout_steps": 4}` | 同架构对照（v3 筛选的 rollout 臂） |
| `rollout_action_aux`（`B`） | `{"pred_residual": true, "rollout_steps": 4, "action_aux": true, "action_aux_weight": 0.1}` | 动作条件辅助臂：检验动作信号是否被真正抬高 |
| `rollout_action_aux_sadl_residual`（`C`） | `{"pred_residual": true, "rollout_steps": 4, "action_aux": true, "action_aux_weight": 0.1, "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}` | 候选臂：动作辅助 + SADL@residual |

`action_aux` 定义（`tiny_jepa/train.py`，默认关闭）：

- 线性辅助头 `Linear(H_pred(64) → n_actions(5))`，固定初始化种子 0（独立 RNG，不影响模型/数据采样随机流）；head 只存在于 trainer，不在 `model.nets` 中，不新增模型参数或 checkpoint 键，评估/规划阶段不使用。
- 损失：交叉熵 `CE(head(H_pred), a_t)`；同时施加在单步 predictor 站点（`step()` 的 `pred_h`）和每个 rollout 步的 `H_pred`（`_rollout_branch` 的 `h_hats[k]` 对 `fa_seq[:, k]`），rollout 侧对 H 步取均匀平均 `1/H`（不随 MSE 的 `0.9` 衰减，与几何项一致）。
- 权重：`action_aux_weight=0.1`（作用于标量损失的加项与对应梯度，隐含梯度进入 `H_pred` 站点并回传到 predictor 与 encoder）。`action_aux=False`（默认）时 head 不创建，默认、residual+SADL、rollout、rollout+SADL 四条路径的参数哈希与改动前逐位一致（已由 `tests/test_sadl_v2.py::test_rollout_off_paths_bitwise_unchanged` 锁定）。
- 其余超参：`rollout_weight=1.0`（默认），`SADLRegularizer` 内部默认 `ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6`；`sigreg_weight=0.0`，`sadl_weight=0.0`；`pred_sigreg_weight=0.03, pred_sadl_weight=0.01, pred_sadl_site="residual"`（仅 `C` 臂）。

- 训练：`steps=600`，`batch=128`，`lr=3e-4`（Adam），`sigreg_m=128`，无早停、无中途调参。
- 数据：`collect_episodes(64, 32, seed=12345)`（2048 transitions）；held-out：`collect_episodes(16, 32, seed=54321)`。
- 评估（完全复用上一轮 verifier/规划协议，不修改）：
  - `pred_mse_1step`、`copy_latent_mse_1step`、`pred_norm_mse = pred_mse/copy_mse`：固定 held-out 1024 transitions，`pred_seed=777`；
  - `action_explained_latent_variance_fraction`、`predictor_action_to_state_variance_ratio`：`latent_geometry_diagnostics` 既有实现（训练数据 OLS / held-out 动作方差比）；
  - 价值头：`build_latent_value(..., sigma=8.0, n_imagined=4000, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`；
  - 规划：`plan_latent_cem`，strict view 仅 `encode` + `nets["pred"]`（`allow_reward=False`，不使用 action head 或任何感知头），`horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`；24 episodes × 64 steps，`plan_seed=9000`，决策种子公式不变；
  - 复用 `examples/latent_planning_eval.py` 与 `examples/sadl_v2_compare.py` 中的既有评测函数。
- 资源上界：`max_seconds=900`（9 个 run，预计 3–7 分钟）。超时立即停止后续 run；不删除已完成 run、不挑选子集。

## 2. 记录项

- 每个 run：`seed`、`status`（`completed`/`error`）、`failure_class`（`none`/`training_error`/`evaluation_error`/`budget_exceeded`）、各阶段时间（`train_seconds`、`value_head_seconds`、`diagnostics_seconds`、`plan_seconds`、`total_seconds`）、模型参数总量、全部主指标/次要诊断、`per_episode_pellets`、`mean_distance_per_episode`、`action_histogram`、训练 history 汇总（含 `action_aux`、`action_aux_acc`，若该臂启用了 action_aux）。
- 总预算：`planned_runs=9`、`completed_runs`、`completion_rate`、`wall_seconds`、`max_seconds`、`exceeded`、`failure_counts`。
- 完整性：历史结果文件 sha256 只读校验（见 §5）。

## 3. 主指标（仅这两个用于任务判据）

- `pred_norm_mse ↓`：`pred_mse_1step / copy_latent_mse_1step`，越小越好。
- `latent_value_cem_pellets_per_episode ↑`：严格视角 latent 规划每 episode 吃 pellet 数，越大越好；正式有效性下限 `mean ≥ 0.75`（固定随机参考 0.375 的 2 倍，不放宽）。

动作信号前置指标（仅用于 G_aux 判据）：

- `action_explained_latent_variance_fraction ↑`：编码器 latent 中由动作 one-hot 解释的下一状态残差方差比例，越大越好（既有 `latent_geometry_diagnostics` 定义，未改动）。

次要诊断仅报告、不参与筛选决策：原始 `pred_mse_1step ↓`、`copy_latent_mse_1step ↓`、`predictor_action_to_state_variance_ratio ↑`、`value_real_corr ↑`、`value_imag1_corr ↑`、有效秩 `↑`、`residual_bridge_active ↑`、`residual_delta_effective_rank ↑`、残差 RMS/cosine、规划距离 `↓`、action histogram、训练 history 的 `action_aux`/`action_aux_acc` 及其他既有指标。

## 4. 预先写定的 go/no-go 判据（3 个配对 seed：106,107,108）

记每个 seed 的“改善量”（正值表示候选/比较对象更好，严格改善阈值 `1e-12`）：

- 动作信号（`B` 相对 `A`）：
  - `imp_action(s) = frac(B,s) − frac(A,s)`，其中 `frac` 为 `action_explained_latent_variance_fraction`。
- SADL 增量（`C` 相对 `B`，Gate B 前兆）：
  - `imp_pred(s) = pred_norm_mse(B,s) − pred_norm_mse(C,s)`
  - `imp_plan(s) = pellets(C,s) − pellets(B,s)`
- 管线（`C` 相对 `A`）：
  - `imp_pred_A(s) = pred_norm_mse(A,s) − pred_norm_mse(C,s)`
  - `imp_plan_A(s) = pellets(C,s) − pellets(A,s)`
- 动作辅助对照保护（`B` 相对 `A`）：
  - `imp_pred_BA(s) = pred_norm_mse(A,s) − pred_norm_mse(B,s)`
  - `imp_plan_BA(s) = pellets(B,s) − pellets(A,s)`

以上对 3 个 seed 取均值记作 `Δ_pred`、`Δ_plan`、`Δ_action_BA`、`Δ_pred_CA`、`Δ_plan_CA`、`Δ_pred_BA`、`Δ_plan_BA`。

**GO 当且仅当以下 G0、G_aux、G1、G2 全部成立：**

- **G0（完成与完整性）**：`completed_runs == planned_runs == 9`，无 `training_error` / `evaluation_error` / `budget_exceeded`，`exceeded == false`，历史结果文件 sha256 未变。
- **G_aux（动作信号确实被抬高，`B` vs `A`）**：3/3 seeds `imp_action(s) > 1e-12`；`Δ_action_BA ≥ 0.01`（绝对 +1 个百分点）；`B` 的 `action_explained_latent_variance_fraction ↑` 均值 `≥ 0.01`（达到 1% 绝对水平）。
- **G1（Gate B 前兆：SADL 增量，`C` vs `B`），以下两条路线至少一条成立：**
  - **P（预测路线）**：3/3 seeds `imp_pred(s) > 1e-12`；`Δ_pred ≥ 0.02`；且 `Δ_plan ≥ −0.05`（规划不得明显变差）。
  - **Q（规划路线）**：3/3 seeds `imp_plan(s) > 1e-12`；`Δ_plan ≥ 0.10`；`C` 的 `pellets/episode ↑` 均值 `≥ 0.75`（正式下限在当前筛选中可达）；且 `Δ_pred ≥ −0.02`（预测不得明显变差）。
- **G2（管线与对照保护）**：
  - `C` 相对 `A` 非劣：`Δ_pred_CA ≥ −0.02` 且 `Δ_plan_CA ≥ −0.05`；并且 `Δ_pred_CA > 0` 或 `Δ_plan_CA > 0` 至少一个严格成立（组合臂均值至少优于 `rollout` 一项）；
  - `B` 相对 `A` 非劣：`Δ_pred_BA ≥ −0.02` 且 `Δ_plan_BA ≥ −0.05`（防止 SADL 只是修补一个明显退化的 `rollout_action_aux` 对照）。

**阈值依据（运行前）**：任务指标阈值沿用 v3：v2 正式对照 Gate B 的配对差标准差为 `pred_norm_mse` 0.0229、`pellets/episode` 0.1710；容差 0.02 / 0.05 约为 0.9σ / 0.3σ，路线阈值 0.02 / 0.10 约为 0.9σ / 0.6σ；`pred_norm_mse` 阈值 0.02 约为残差架构效果（0.0899）的 22%。3/3 严格改善配合效应量阈值，避免纯噪声触发扩批。G_aux 阈值：v3 筛选 `rollout` 臂 `action_explained_latent_variance_fraction` 为 0.0035 ± 0.0017（seeds 103–105，均值 ± 样本 std），跨 seed 波动约 0.17 个百分点；要求均值绝对提升 ≥ 1.0 个百分点（约 6 倍跨 seed std、约 2.8 倍 v3 基线均值）且 `B` 均值 ≥ 1% 绝对水平，保证“动作信号被真正抬高”不是把 0.35% 抬到 0.5% 的噪声级变化。

**判定规则**：

- `verdict = "GO"`：G0 ∧ G_aux ∧ G1 ∧ G2；唯一允许进入正式预注册的情形。
- `verdict = "NO_GO"`：任一不成立（含任何未完成/超时/错误）。
- 不得在看到结果后修改本文件、阈值、臂定义或判据。

## 5. 完整性约束

历史结果文件 sha256 只读校验（不得修改）：

- `experiments/sadl_compare/results.json` = `342d6273d925f158e62d4b6cc4dfa786f00629c16bb27559535fcc043c34096d`
- `experiments/latent_planning/results.json` = `915c4b7d7abb5998fc7351bc8462f2067a4f7bafd21535b71409ac1eb74774e1`
- `experiments/sadl_trial/results.json` = `fc167d39781b9311afc690874389dad7093b39179948588f9dbdb581eb8e0750`
- `experiments/sadl_trial_v2/results.json` = `b0b1a20e28eb9baf2311cd2fa32538cfb966fb7d88d90bd9e80f305364cbcb05`
- `experiments/sadl_trial_v3/screening.json` = `f3f28a6acf0325081cda0b6845b126e9fe8b08aa4d33d011e1a216930f905d79`
- `experiments/sadl_trial_v3/screening_protocol.md` = `047a057f101ce496d18f3e6e4b8ab72adf2b4f2d031519241515c423c835ed0d`
- `experiments/sadl_trial_v3/screening.log` = `dd28e111bcaa68c50512c3b9557cd7147863936581cb3a24a9a63a3204928fbf`
- `experiments/sadl_trial_v3/report.md` = `c3d15273d813d327c19907acc76dd074b964e7d6836a541e6797a38d6a90fe02`
- `experiments/sadl_trial_v2/preregistration.md`（只读基准，不在本轮修改）
- `action_aux=False` 逐位不变已由 `tests/test_sadl_v2.py::test_rollout_off_paths_bitwise_unchanged` 锁定四条路径金哈希：默认 `13851156…1f283`、residual+SADL `099f0512…9e2f`、rollout `3f7baa0f…f36f81`、rollout+SADL@residual `31f80573…aff66`；本轮提交 `27d19c5` 上相关测试 77 passed, 1 skipped。

## 6. 若 GO：正式实验的预定规则（届时单独预注册并记录文件哈希）

- 正式 seeds：`0,1,2,3,4,5,6,7,8,9`（10 seeds，配对）；三臂：`rollout`、`rollout_action_aux`、`rollout_action_aux_sadl_residual`（同 §1 配置，`steps=600, batch=128`）。
- 主指标与正式判据完全沿用 v2/v3，不放宽：
  - 稳定改善判据：≥8/10 seeds 严格改善、平均改善 > 0、exact one-sided paired sign-flip p < 0.05；
  - `pred_norm_mse ↓` 单独可过；`latent_value_cem_pellets_per_episode ↑` 需同时满足稳定改善且候选均值 `≥ 0.75`；
- **Gate B（SADL 增量，最关键）**：`rollout_action_aux` vs `rollout_action_aux_sadl_residual`；**Gate A（管线整体）**：`rollout` vs `rollout_action_aux_sadl_residual`；`rollout` vs `rollout_action_aux` 为描述性（含动作信号前置指标 `action_explained_latent_variance_fraction ↑`）；
- `verdict = "PASS"` 仅当 Gate B 通过；Gate A 通过而 Gate B 未通过记 `"ARCHITECTURE_ONLY"`；两者均未通过记 `"FAIL"`；任何错误/超时/预算耗尽按实际记录，判 `"INCOMPLETE"`。
- 正式预注册必须在看到任何正式 seed 结果之前写定并记录 sha256。

## 7. 运行命令（唯一）

```bash
/c/ProgramData/miniforge3/python examples/sadl_v4_screen.py \
  --out experiments/sadl_trial_v4/screening.json \
  2>&1 | tee experiments/sadl_trial_v4/screening.log
```
