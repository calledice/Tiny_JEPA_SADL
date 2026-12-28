# 预测器目标筛选报告：seeds 121–123 `ema` vs `online_stop_grad`（仅筛选，非正式 10-seed）

> **定位：筛选专用（screening only），不是正式 10-seed 成绩，不进入正式 PASS/FAIL 判定，不改写任何冻结历史结果。**
> 本轮只评估预测器目标对齐：同架构、同训练/评估预算下比较 `pred_target="ema"`（A，基线）与 `pred_target="online_stop_grad"`（B，同一在线编码器 stop-grad 常量目标）；不含任何 SADL 臂、SADL 权重、action_swap、action_aux 或评分改动。

- 日期（UTC）：2026-12-28
- 预注册协议（运行前写定并提交）：`experiments/pred_target_screen/protocol.md`
  - sha256：`e03332c38ac4bc375ea0fe61816133910c4db39e2e8a889c273f18c54838ac6c`（与 `screening.json` 记录的 `protocol_sha256` 及实际文件一致）
- 协议预提交 commit：`ca63ca534fc7d3bfc4787e8fd4cacb42550376b2`（`Pre-register seeds 121-123 predictor-target screening protocol`）
- 实现基线 commit：`d901bf769f1c702f0c6730b7453bf91e6815bdb0`（`Add opt-in online_stop_grad predictor target and latent geometry diagnostics`）
- 脚本/测试/协议哈希定稿 commit：`b07154540b58ee2ffab867085cf87b6e6daac776`（`Add seeds 121-123 predictor-target screening script and tests`）
- 筛选脚本：`examples/pred_target_screen.py`
  - sha256：`4cc41405c6102e2ffa5febc864f72525fc12d9243ba68e163184ea279c870fcb`（与 `screening.json` 记录一致）
- 测试：`tests/test_pred_target_screen.py`
  - sha256：`caca4b3f23b0881313c21b9853890e19c16ae41c749a2ce8fad3a3da453c9a38`
- 原始结果：`experiments/pred_target_screen/screening.json`
  - sha256：`baeb73342387ab1fde4bec284ab4f258f09c0de25b6cc2081412bba2b1870b86`
  - `screening_only: true`、`formal_results: false`
- 原始日志：`experiments/pred_target_screen/screening.log`
  - sha256：`a3fffc11af182493dbe73b16d799889151e448ebfb2bb4f1df3fa0f47726b27b`
- 运行环境：Python 3.12.10 / NumPy 2.4.6 / Windows-10-10.0.19045-SP0；`screening.json` 记录运行环境 commit `b071545`
- 运行预算：`max_seconds=900`，实际 `wall_seconds ↓ = 77.1533 s`，`exceeded=false`；`6/6` 模型、`6/6` 价值头完成；规划按协议被 G_pred 跳过（`0/6` run）

## 0. 结论（先给判断）

**筛选判定：`NO_GO`（`status = predictor_gate_failed`）。**

- **G0（完成度/权限/完整性/预算）：通过。** 6/6 基础模型训练完成、6/6 价值头完成；无错误、无 NaN、无超时；strict value-only 权限自检 6/6 通过（每模型 16/16 项检查）；42/42 冻结历史文件 sha256 运行前后一致；协议/脚本 sha256 已记录且与实际文件一致；wall `77.1533 s ≤ 900 s`。因 G_pred 失败，规划按预声明不触发；`G_plan` **未评估**（不是通过）。
- **G_pred（预测器与几何前置门）：失败。** 20 条子判据 8 条通过、12 条失败：
  - **h1 预测误差**：通过。`pred_norm_mse_h1 ↓` 3/3 seeds 严格低于 A，均值 `1.0127` vs `1.0669`，配对均值改善 `+0.0541 ≥ 0.05`（刚过门槛）。
  - **h4 预测误差**：失败。仅 1/3 seeds 低于 A，均值 `0.9782` vs `0.9812`，配对均值改善 `+0.0030 < 0.05`（seed 121/123 均变差）。
  - **动作条件差异**：失败。`action_swap_gap_h1 ↑` 3/3 seeds 均低于 A（均值 `0.00258` vs `0.00549`，B 均值 `0.00258 < 0.02`）；`action_swap_gap_h4 ↑` 仅 2/3 seeds 高于 A（seed 122 为负）。
  - **value-on-rollout 相关**：失败。`value_rollout_corr_h1 ↑` 仅 2/3 seeds 高于 A，B 均值 `0.3374 < 0.45`（且低于 A 的 `0.3608`）；`value_rollout_corr_h4 ↑` 0/3 seeds 高于 A，B 均值 `0.0162 < 0.20`（低于 A 的 `0.0801`）。
  - **防塌缩几何**：部分失败。有效秩下限两臂均通过（`online_z_effective_rank ↑` 均 `> 1.10`、`online_h_effective_rank ↑` 均 `> 1.29`、`ema_z_effective_rank ↑` 均 `> 1.10`）；但 `online_z_centered_energy_fraction ↑` 与 `ema_z_centered_energy_fraction ↑` 因 B seed 121 分别为 `0.1964 / 0.1946 < 0.25` 而失败；相对 EMA 的 `centered_energy_fraction` 保留率在 3/3 seeds 均低于 `0.75`（`0.345 / 0.636 / 0.589`），`online_z_rms` 保留率通过。**本轮不能以“表示健康”解释 h1 的微小改善。**
- **G_plan（规划门）：未评估。** 按协议 G_pred 失败即不运行任何规划对照；两臂 `pellets_per_episode ↑` / `mean_distance_px ↓` **本轮无结果**（6 个规划 run 全部标记 `skipped_gate_failed`）。
- **本轮未运行正式 seeds 0–9；未微调同一目标、阈值、超参或臂定义；未扩臂；未混入 SADL。**
- 失败机制见 §4：`online_stop_grad` 只带来 h1 预测误差的小幅下降，h4、动作条件化、预测 rollout 上的价值相关性均未改善，且 B seed 121 出现中心化能量偏低/均值偏移放大；预测器仍未学会动作条件动力学。下一项独立动作见 §5。

## 1. 本轮改动、代码事实与运行口径

### 1.1 实现（commit `d901bf7`，本轮运行前已提交）

- **默认 `pred_target="ema"` 逐位不变：**
  - `_Trainer.__init__` / `_run_training` / `train_on_env` / `train_on_data` 新增 `pred_target="ema"`；默认路径仍用 `self.enc_tgt`（EMA 目标编码器，`ema=0.99`）作为单步与 rollout 预测目标；
  - `tests/test_pred_target.py` 验证省略参数与显式 `"ema"` 的 `train_on_data` 全参数金哈希等于既有 golden `3f7baa0fcee5ba4795660b1c1552c28ce19def3ff0b404fe5e1de6f452f36f81`；`trainer_out` 不改变 EMA 训练。
- **Opt-in `pred_target="online_stop_grad"`：**
  - `_predictor_target(frames)` 在候选路径返回 `self.model.nets["enc"].forward(to_patches(frames))`，用于单步 `step()` 与 `_rollout_branch()` 的目标帧；
  - 目标 forward 作为 stop-grad 常量，不进入反向图；梯度进入 predictor 参数与在线编码器 context 侧（单步 `z_t`、rollout 起点/状态）；`enc_tgt` 的 `gW/gb` 保持全零；
  - 无新增参数、无 checkpoint 键变化（`219461` 参数，与 A 完全相同）；`pred_action_swap` 若启用仍用 EMA target，但本筛选未启用。
- **诊断：** `tiny_jepa/train.py::latent_geometry_diagnostics(model, frames, target_encoder=None)` 暴露在线 `H` / `Z` 与 EMA target `Z` 的 `effective_rank`、`top_eigen_share`、`centered_energy_fraction`、RMS 及在线-EMA MSE/cosine/RMS 比；`tests/test_pred_target.py` 含有限差分、EMA 目标零梯度、默认金哈希、`train_on_data` 回归与塌缩诊断测试（`tests/test_pred_target.py` 5 passed）。
- **未改动：** 训练/规划配置、数据、价值头、strict value-only 视图、评分和任何冻结历史文件均未改动。

### 1.2 固定实验口径（与协议逐项一致，未调参）

- 基础模型：`train_on_data(..., pred_residual=True, rollout_steps=4)`；`steps=600, batch=128, lr=3e-4, sigreg_m=128`；训练数据 `collect_episodes(64, 32, seed=12345)`；held-out `collect_episodes(16, 32, seed=54321)`；无 SADL/action_swap/action_aux；每模型参数数 `219461`。
- 两臂仅在 `pred_target` 上不同：A=`"ema"`，B=`"online_stop_grad"`；每臂每 seed（121/122/123）独立训练一个模型。
- 价值头：`build_latent_value(model, train_data, sigma=8.0, n_imagined=4000, max_rollout=5, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`；每模型实际 real latents `2112` + imagined latents `3742`。
- 规划器配置（本协议预声明，本轮未实际触发）：strict value-only（`_PlanningModelView(model, allow_reward=False)`）、`plan_latent_cem(value_head=..., value_score_mode="sum", horizon=4, n_samples=64, n_elite=16, n_iters=3, gamma=1.0)`、24 episodes × 64 steps、`plan_seed=9000`、`_decision_seed(9000, ep, step)`。
- 诊断口径：`horizon_diagnostics(model, value_head, heldout)`（h1/h4 等）；`latent_geometry_diagnostics(model, heldout_frames, target_encoder=ema_encoder)` 对 held-out 全部 `528` 帧计算；预测器输出有效秩在固定 1024 转移抽样（`pred_seed=777`）上计算；`latent_geometry_diagnostics`（`latent_planning_eval.py`）记录动作解释方差等辅助量。
- 运行前协议/脚本 sha256 与当前文件一致（见报告头）。

## 2. 预声明判据核对（G0 / G_pred / G_plan）

### 2.1 G0：完成度、权限、完整性与预算

| 检查项（方向） | 预声明条件 | 实测 | 结果 |
|---|---|---|---|
| 基础模型完成数 | 每臂 3 个共 `6/6`，seed 顺序 `[121,122,123]` | `6/6`（参数各 `219461`；训练耗时 `13.06/12.28/11.76 s`（A）与 `11.82/11.31/12.85 s`（B）） | 通过 |
| 价值头完成数 | `6/6` | `6/6`（耗时 `0.549/0.537/0.546 s`（A）与 `0.564/0.552/0.564 s`（B）；末次训练 MSE ↓ `0.03864/0.04241/0.04077`（A）、`0.05309/0.04113/0.04220`（B）） | 通过 |
| 错误 / NaN / 超时 | 无 | 模型 `none=6`、价值头 `none=6`；未见错误或非有限值；`exceeded=false` | 通过 |
| wall 时间 `↓` | `≤ 900 s` | `77.1533 s`（数据收集 `0.18 s`） | 通过 |
| 42 项冻结历史哈希 | 运行前后全部 unchanged | 运行前 `42/42`、运行后 `42/42` 均 unchanged | 通过 |
| strict value-only 权限自检 | `6/6` 通过 | `6/6` 通过；每模型 16/16 项检查为真 | 通过 |
| 协议/脚本 sha256 | 记录在 JSON 且与文件一致 | `e03332c3…ac6c` / `4cc41405…870fcb`，与文件实测一致 | 通过 |
| 规划完成（触发时） | G_pred 通过才要求 `6/6` | G_pred 失败，规划按协议不触发；`0/6` run 被记为 `skipped_gate_failed` | 通过（条件未触发） |
| **G0 总判定** | 全部满足 | 全部满足 | **通过** |

权限自检 16 项覆盖：允许 `encode`、`nets["pred"]`；`allow_reward=False` 时禁止 `nets["reward"]`、`nets["pellet"]`、`nets["agenth"]`、`nets["dec"]`、`nets["enc"]` 五类 head；禁止 `plan/perceive_pellet/perceive_agent/encode_batch/encode_with_hidden_batch/agent/pellet/world/simulator` 九类属性；全部通过。

### 2.2 G_pred：预测器与几何配对前置门（6 个模型，3 个配对 seed）

严格比较使用 `1e-12` 数值容差；A=`ema`，B=`online_stop_grad`。逐项结果：

| # | G_pred 子判据（方向） | 预声明条件 | 实测 | 结果 |
|---:|---|---|---|---|
| 1 | 完成与有限性 | 6/6 完成；所需字段均有限 | 6/6；全部 horizon/geometry 字段有限 | 通过 |
| 2 | `pred_norm_mse_h1 ↓` 逐 seed 严格下降 | 3/3 B < A | 3/3；`[1.0041→0.9938, 1.1655→1.0603, 1.0309→0.9840]` | 通过 |
| 3 | `pred_norm_mse_h1 ↓` 配对均值改善 | `mean(A−B) ≥ 0.05` | `+0.0541`（`1.0669 → 1.0127`） | 通过 |
| 4 | `pred_norm_mse_h4 ↓` 逐 seed 严格下降 | 3/3 B < A | 仅 1/3（仅 seed 122；121/123 变差） | **失败** |
| 5 | `pred_norm_mse_h4 ↓` 配对均值改善 | `mean(A−B) ≥ 0.05` | `+0.0030`（`0.9812 → 0.9782`） | **失败** |
| 6 | `action_swap_gap_h1 ↑` 逐 seed 严格上升 | 3/3 B > A | 0/3（3 个 seed 均下降） | **失败** |
| 7 | `action_swap_gap_h1 ↑` B 均值下限 | `≥ 0.02` | `0.00258`（A `0.00549`） | **失败** |
| 8 | `action_swap_gap_h4 ↑` 逐 seed 严格上升 | 3/3 B > A | 2/3（seed 122 变差为负） | **失败** |
| 9 | `value_rollout_corr_h1 ↑` 逐 seed 严格上升 | 3/3 B > A | 2/3（seed 123 下降） | **失败** |
| 10 | `value_rollout_corr_h1 ↑` B 均值下限 | `≥ 0.45` | `0.3374`（A `0.3608`） | **失败** |
| 11 | `value_rollout_corr_h4 ↑` 逐 seed 严格上升 | 3/3 B > A | 0/3（3 个 seed 均下降） | **失败** |
| 12 | `value_rollout_corr_h4 ↑` B 均值下限 | `≥ 0.20` | `0.0162`（A `0.0801`） | **失败** |
| 13 | `online_z_effective_rank ↑` 两臂下限 | 6/6 `≥ 1.0` | 6/6（A `1.106/1.387/2.026`；B `1.255/1.519/1.993`） | 通过 |
| 14 | `online_h_effective_rank ↑` 两臂下限 | 6/6 `≥ 1.0` | 6/6（A `1.295/1.893/2.955`；B `1.705/2.472/3.222`） | 通过 |
| 15 | `ema_z_effective_rank ↑` 两臂下限 | 6/6 `≥ 1.0` | 6/6（A `1.108/1.395/2.015`；B `1.249/1.559/2.028`） | 通过 |
| 16 | `online_z_centered_energy_fraction ↑` 两臂下限 | 6/6 `≥ 0.25` | 仅 5/6：B seed 121=`0.1964` 低于下限（A min `0.5697`） | **失败** |
| 17 | `ema_z_centered_energy_fraction ↑` 两臂下限 | 6/6 `≥ 0.25` | 仅 5/6：B seed 121=`0.1946` 低于下限（A min `0.5650`） | **失败** |
| 18 | `online_z_effective_rank ↑` 相对 EMA 保留率 | 3/3 `B ≥ 0.75×A` | 3/3；比值 `1.134 / 1.095 / 0.984` | 通过 |
| 19 | `online_z_centered_energy_fraction ↑` 相对 EMA 保留率 | 3/3 `B ≥ 0.75×A` | 0/3；比值 `0.345 / 0.636 / 0.589` | **失败** |
| 20 | `online_z_rms` 相对 EMA 保留率（尺度保留，防塌缩） | 3/3 `B ≥ 0.75×A` | 3/3；比值 `1.614 / 1.226 / 1.210` | 通过 |

**G_pred 总判定：失败（8/20 条通过）。** 任一前置门失败即 `NO_GO`；按协议未运行规划对照，`status = predictor_gate_failed`。

### 2.3 G_plan：规划门

| 总门 | 结果 |
|---|---|
| G0 | 通过 |
| G_pred | 失败（13 条子判据失败） |
| G_plan | **未评估**（G_pred 失败，按协议跳过规划；`G_plan_evaluated=false`） |
| **筛选 verdict** | **`NO_GO`（`status = predictor_gate_failed`）** |
| 失败门 | `["G_pred"]` |
| 正式 seeds 0–9 是否运行 | **否**（`formal_seeds_0_9_run = false`） |
| 事后调参/扩批/混入 SADL | **无** |

`decision.basis` 原文：`G_pred failed: online_stop_grad did not satisfy the pre-declared h1/h4 prediction, action-conditioned gap, value-on-rollout correlation and non-collapse geometry criteria vs ema; planning controls were NOT run per protocol; NO_GO; do not tune and do not expand to formal seeds`。

## 3. 两臂结果、几何指标与成本

### 3.1 预测器与价值相关指标（3 seeds，均值 ± 样本标准差 ddof=1；方向见指标名）

| 指标（方向） | A `ema` | B `online_stop_grad` | 备注 |
|---|---:|---:|---|
| `pred_norm_mse_h1 ↓` | `1.0669 ± 0.0865` | `1.0127 ± 0.0415` | B 低 `0.0541`，仅 h1 过门 |
| `pred_norm_mse_h4 ↓` | `0.9812 ± 0.2873` | `0.9782 ± 0.1605` | B 仅低 `0.0030`，1/3 seeds 严格更低 |
| `action_swap_gap_h1 ↑` | `0.00549 ± 0.00320` | `0.00258 ± 0.00214` | 3/3 seeds B 更差 |
| `action_swap_gap_h4 ↑` | `0.00672 ± 0.00852` | `0.00283 ± 0.01602` | 2/3 seeds B 更高；seed 122 B 为负 |
| `value_rollout_corr_h1 ↑` | `0.3608 ± 0.0077` | `0.3374 ± 0.0647` | 2/3 seeds B 更高；均值下降 |
| `value_rollout_corr_h4 ↑` | `0.0801 ± 0.0276` | `0.0162 ± 0.0117` | 0/3 seeds B 更高 |
| `value_real_future_corr_h1 ↑`（参考） | `0.5317 ± 0.0753` | `0.4465 ± 0.0874` | 价值头在真实未来潜变量上读值变差 |
| `value_copy_corr_h1 ↑`（参考） | `0.3979 ± 0.0609` | `0.3537 ± 0.0713` | 0 步 copy 基线读值亦变差 |
| `value_real_corr ↑`（1 步，参考） | `0.5439 ± 0.0509` | `0.4843 ± 0.0674` | `latent_geometry_diagnostics` 真实潜变量读值 |
| `value_imag1_corr ↑`（1 步，参考） | `0.3571 ± 0.0243` | `0.3552 ± 0.0553` | 1 步 imagined 读值，两者接近 |
| `action_explained_latent_variance_fraction ↑` | `0.00670 ± 0.00297` | `0.00523 ± 0.00285` | 潜变量下一步方差中被动作解释的比例（<1%） |
| `predictor_action_to_state_variance_ratio ↑` | `0.00421 ± 0.00066` | `0.00281 ± 0.00039` | 预测器动作导致的方差占比（<0.5%） |
| `pred_mse_h1 ↓`（参考） | `0.2501 ± 0.0954` | `0.2305 ± 0.1007` | 原始 h1 MSE（未归一化） |
| `copy_mse_h1` ↔（基线参考，无单一好坏方向） | `0.2394 ± 0.1058` | `0.2293 ± 0.1047` | 直接 copy 的未来 MSE |
| `pred_mse_h4 ↓`（参考） | `1.0394 ± 0.3087` | `1.0274 ± 0.3860` | 原始 h4 MSE（未归一化） |
| `copy_mse_h4` ↔（基线参考，无单一好坏方向） | `1.1511 ± 0.5480` | `1.0916 ± 0.5167` | 直接 copy 的未来 MSE |

逐 seed 预测误差与动作/值相关：

| seed | A `h1_norm ↓` | B `h1_norm ↓` | A `h4_norm ↓` | B `h4_norm ↓` | A `gap1 ↑` | B `gap1 ↑` | A `gap4 ↑` | B `gap4 ↑` | A `vroll1 ↑` | B `vroll1 ↑` | A `vroll4 ↑` | B `vroll4 ↑` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 121 | `1.0041` | `0.9938` | `0.8138` | `0.8841` | `0.00908` | `0.00466` | `0.01549` | `0.01900` | `0.3597` | `0.3835` | `0.1097` | `0.0296` |
| 122 | `1.1655` | `1.0603` | `1.3130` | `1.1636` | `0.00441` | `0.00270` | `0.00618` | `-0.01303` | `0.3538` | `0.3653` | `0.0551` | `0.0084` |
| 123 | `1.0309` | `0.9840` | `0.8167` | `0.8870` | `0.00297` | `0.00038` | `-0.00152` | `0.00252` | `0.3690` | `0.2634` | `0.0754` | `0.0106` |

注：`h*_norm` = `pred_norm_mse ↓`；`gap*` = `action_swap_gap_h* ↑`；`vroll*` = `value_rollout_corr_h* ↑`。`pred_norm_mse` 在 A 的 h1 为 `1.0041–1.1655`，B 为 `0.9840–1.0603`（h1 上仅 seed 123 略低于 1）；h4 的 copy 基线参考值 >1 时低 `pred_norm_mse` 未必代表动作条件化，需结合 `gap` 一起看。

### 3.2 在线/EMA 潜变量几何与有效秩（held-out 528 帧；方向见指标名）

| 指标（方向） | A `ema` 均值 ± std | B `online_stop_grad` 均值 ± std | 预声明几何判据 |
|---|---:|---:|---|
| `online_z_effective_rank ↑` | `1.506 ± 0.471` | `1.589 ± 0.374` | 两臂下限 ≥1.0 通过；相对保留率 3/3 通过 |
| `online_h_effective_rank ↑` | `2.048 ± 0.841` | `2.467 ± 0.758` | 两臂下限 ≥1.0 通过 |
| `ema_z_effective_rank ↑` | `1.506 ± 0.463` | `1.612 ± 0.392` | 两臂下限 ≥1.0 通过 |
| `online_z_centered_energy_fraction ↑` | `0.7049 ± 0.1256` | `0.3816 ± 0.1669` | **失败**：B seed 121 `0.1964 < 0.25`；相对保留 0/3 通过 |
| `online_h_centered_energy_fraction ↑`（参考） | `0.5587 ± 0.0457` | `0.2963 ± 0.0868` | 未作为门，但 B 明显更低 |
| `ema_z_centered_energy_fraction ↑` | `0.6991 ± 0.1252` | `0.3788 ± 0.1597` | **失败**：B seed 121 `0.1946 < 0.25` |
| `online_z_top_eigen_share ↓`（塌缩越集中越差） | `0.891 ± 0.123` | `0.895 ± 0.078` | 记录非门；两臂均高（近秩 1） |
| `online_h_top_eigen_share ↓`（参考） | `0.820 ± 0.168` | `0.770 ± 0.124` | 记录非门 |
| `online_z_rms` ↔（尺度参考，无单一好坏方向） | `1.631 ± 0.401` | `2.262 ± 0.963` | 相对保留率 3/3 通过；B 尺度更大 |
| `online_ema_z_mse ↓`（参考） | `0.0196 ± 0.0060` | `0.0385 ± 0.0243` | 记录非门；B 在线-EMA 差异更大 |
| `online_ema_z_cosine ↑`（参考） | `0.99686 ± 0.00044` | `0.99610 ± 0.00300` | 记录非门 |
| `pred_z_effective_rank ↑`（参考，1024 转移） | `1.573 ± 0.506` | `1.629 ± 0.380` | 记录非门 |
| `true_next_z_effective_rank ↑`（参考） | `1.497 ± 0.484` | `1.571 ± 0.392` | 记录非门 |

逐 seed 几何明细：

| seed | 臂 | `z_erank ↑` | `h_erank ↑` | `ema_erank ↑` | `z_ce ↑` | `h_ce ↑` | `ema_ce ↑` | `z_top ↓` | `h_top ↓` | `z_rms ↔`（参考） | `ema_rms ↔`（参考） | `oe_mse ↓` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 121 | A | `1.106` | `1.295` | `1.108` | `0.5697` | `0.5552` | `0.5650` | `0.9864` | `0.9612` | `2.090` | `1.980` | `0.0188` |
| 121 | B | `1.255` | `1.705` | `1.249` | `0.1964` | `0.1979` | `0.1946` | `0.9608` | `0.8894` | `3.372` | `3.311` | `0.0236` |
| 122 | A | `1.387` | `1.893` | `1.395` | `0.8180` | `0.6060` | `0.8129` | `0.9350` | `0.8636` | `1.351` | `1.266` | `0.0140` |
| 122 | B | `1.519` | `2.472` | `1.559` | `0.5205` | `0.3619` | `0.4761` | `0.9147` | `0.7791` | `1.657` | `1.652` | `0.0254` |
| 123 | A | `2.026` | `2.955` | `2.015` | `0.7271` | `0.5149` | `0.7193` | `0.7520` | `0.6345` | `1.452` | `1.321` | `0.0260` |
| 123 | B | `1.993` | `3.222` | `2.028` | `0.4279` | `0.3291` | `0.4658` | `0.8088` | `0.6419` | `1.756` | `1.553` | `0.0665` |

注：`z_erank ↑` = `online_z_effective_rank ↑`；`h_erank ↑` = `online_h_effective_rank ↑`；`ema_erank ↑` = `ema_z_effective_rank ↑`；`z_ce ↑` = `online_z_centered_energy_fraction ↑`；`h_ce ↑` = `online_h_centered_energy_fraction ↑`；`ema_ce ↑` = `ema_z_centered_energy_fraction ↑`；`z_top ↓` = `online_z_top_eigen_share ↓`；`h_top ↓` = `online_h_top_eigen_share ↓`；`oe_mse ↓` = `online_ema_z_mse ↓`。两臂有效秩均很低（`~1.1–3.2`，32 维上限），top eigen share 高（`0.64–0.99`）；B 的 centered energy 在 3/3 seeds 均明显低于 A，其中 seed 121 跌破预声明下限。

训练历史摘要（`sadl_v2_compare._summarize_history` 固定字段 `loss/pred/sig/roll`；全部有限）：

| seed | 臂 | `loss` 末值 ↓ | `pred` 末值 ↓ | `roll` 末值 ↓ |
|---:|---|---:|---:|---:|
| 121 | A | `0.4560` | `0.1262` | `0.2367` |
| 121 | B | `0.6595` | `0.1581` | `0.3743` |
| 122 | A | `0.6376` | `0.1881` | `0.3521` |
| 122 | B | `0.6503` | `0.1893` | `0.3563` |
| 123 | A | `0.5260` | `0.1269` | `0.3198` |
| 123 | B | `0.5573` | `0.1483` | `0.3278` |

### 3.3 规划结果

**无规划结果。** 按预注册协议 §4 硬规则，G_pred 失败后不运行规划对照；`screening.json` 中 `arms.*.runs` 均为 `[]`，`budget.completed_runs=0`，`planning_failure_counts.skipped_gate_failed=6`，`decision.G_plan_evaluated=false`。因此本轮不报告 `pellets_per_episode ↑` 或 `mean_distance_px ↓`，也不据此推断规划层表现；任何“规划是否改善”的说法均为未验证。

### 3.4 成本与预算

| 项目 | 实测（s） | 说明 |
|---|---:|---|
| 数据收集 | `0.18` | train 64×32 + held-out 16×32 |
| 6 个基础模型训练 | `73.071` | A `13.056/12.280/11.757`；B `11.824/11.307/12.847` |
| 6 个价值头 | `3.311` | A `0.549/0.537/0.546`；B `0.564/0.552/0.564` |
| 几何诊断（6 模型） | `0.096` | `latent_geometry_diagnostics` |
| horizon/latent precheck（6 模型） | `0.455` | h1/h2/h4/h8 + 1 步检查 |
| 规划 run（6 个） | `0.000` | 按协议跳过（G_pred 失败） |
| **wall 总耗时 ↓** | **`77.1533`** | 上限 `900 s`，`exceeded=false`；`6/6` 模型、`6/6` 价值头完成；`0/6` 规划 run（跳过） |

预算边界与失败处理（预声明）：`max_seconds=900`；若超限则停止新增 run、标记 `exceeded=true`、不挑选子集，G0 失败；本轮未触发。正式 10-seed 方案与预算外推仅在筛选 `GO` 时启用，本轮 `NO_GO` 不触发。

### 3.5 原始文件与可追溯性

- `screening.json` 记录：协议/脚本 sha256、git commit、完整 config、环境、每模型（训练/价值头/诊断/权限自检/历史摘要）、两臂 `pre_summary`、预算计数、42 项历史哈希前后值、`decision`（G0/G_pred 20 项子判据与配对数值、G_plan 未评估标志）与条件式正式预注册模板。
- `screening.json` 与 `screening.log` 运行后未修改；本报告数字均由两文件复核。

## 4. 失败机制分析

**结论：把预测目标从滞后 EMA 换成同一在线编码器 stop-grad 常量，只改善了最近 1 步的归一化预测误差（h1 均值改善刚过 `0.05`），没有改善 4 步预测、动作条件化、预测 rollout 上的价值相关性，且 B 的潜变量能量结构在 seed 121 触发了预声明几何下限失败；因此预测器仍未形成可靠的动作条件动力学。** 证据分四层：

1. **h1 改善很小且未超过 copy 基线级别，h4 无改善。** `pred_norm_mse_h1 ↓` B 仍为 `0.9938/1.0603/0.9840`（仅 1 个 seed 略低于 1），h4 仅 1/3 seeds 更低、均值改善 `0.0030`；原始 `pred_mse_h1 ↓` `0.2305` vs `copy_mse_h1` `0.2293`，说明预测器 h1 仍几乎与直接 copy 无异。`delta_cosine_h1 ↑` B 均值 `0.0575` 高于 A `0.0217`，但绝对值仍很低，与“预测残差方向与真实变化方向几乎不对齐”一致。
2. **动作条件化信号反而更弱。** `action_swap_gap_h1 ↑` 3/3 seeds 低于 A（`0.00258` vs `0.00549`，B 均值仅为门槛 `0.02` 的约 13%），h4 gap 仅 2/3 高于 A；`action_explained_latent_variance_fraction ↑` 仅 `0.52%`（A `0.67%`）、`predictor_action_to_state_variance_ratio ↑` 仅 `0.0028`（A `0.0042`），都说明编码器/预测器潜空间对动作几乎不敏感。`online_stop_grad` 目标虽然与评估坐标一致，但目标帧来自在线编码器且无梯度，不能自动把动作信息注入表示。
3. **预测 rollout 上的价值读值变差，而不是改善。** `value_rollout_corr_h1 ↑` 均值从 A `0.3608` 降至 B `0.3374`（仅 2/3 seeds 更高，seed 123 降至 `0.2634` < 门槛 `0.45`）；h4 从 `0.0801` 降至 `0.0162`（0/3 seeds 更高、B 均值 < `0.20`）。同时价值头在真实/真实未来潜变量上的读值也变差（`value_real_corr ↑ 0.4843` vs `0.5439`、`value_real_future_corr_h1 ↑ 0.4465` vs `0.5317`），提示 B 的潜空间几何本身对价值头更不友好，不能把问题仅归咎于规划器。
4. **表示几何未显示“健康改善”。** 两臂有效秩都低（`online_z_effective_rank ↑ 1.11–2.03`、`top_eigen_share ↓ 0.75–0.99`），B 的 effective rank 略高但 top share 仍高；B 的 `online_h_centered_energy_fraction ↑` 均值 `0.296` vs A `0.559`，`online_z_centered_energy_fraction ↑` 均值 `0.382` vs A `0.705`，seed 121 为 `0.196 < 0.25`（相对 EMA 保留率 0.345），且 `online_z_rms` 增至 `2.262` vs `1.631`。这说明 B 的在线表示可能存在均值偏移/能量集中，而不是用“更健康的表示”换取更低 MSE；按预声明几何门，B 未通过防塌缩判据。

**不能由此推出的结论：** 不能证明“`online_stop_grad` 本身在别的步数/架构/超参下无效”，也不能把失败归因于 CEM 规划或价值头容量（本轮未运行规划、未换价值头/架构）；同样不能把 h1 的 `+0.0541` 当作任务收益。按预声明，任一 G_pred 失败即 `NO_GO`，不微调同一目标、不调阈值、不扩正式 seeds。

## 5. 下一步（独立预注册建议；本轮未实现、未运行）

> 本轮按预声明失败分支停止：**不再微调 `pred_target`、不改阈值、不扩到正式 seeds 0–9、不进入 SADL 主对照**。下列仅作下一项独立动作的候选方向，须另立协议、脚本与测试并在运行前提交冻结 sha256。

- **优先诊断，不直接改训练目标：** 两臂的 `action_explained_latent_variance_fraction ↑`（`0.005–0.007`）、`predictor_action_to_state_variance_ratio ↑`（`0.003–0.004`）与 `action_swap_gap_h* ↑`（`~0.003–0.007`）都表明编码器/预测器潜空间几乎不编码动作；下一步应先独立预注册机制诊断（例如潜空间容量/动作可解码性/预测器对动作输入的梯度与敏感性），确认瓶颈在表示容量、动作条件结构还是目标形式，再决定是否设计新的训练改造。
- **不要重复已失败路线：** v5/v6 inverse-dynamics `action_aux`、v7 `pred_action_swap`、SADL@residual、reward/value 评分组合以及本轮 `online_stop_grad` 均已 `NO_GO`；在没有新机制证据前不重试、不扫超参。
- **不进入正式 seeds 0–9：** 本轮为筛选 `NO_GO`，正式 10-seed 条件式预注册方案不启用；`screening.json` 中的 `formal_follow_up_plan` 仅保留为模板，未运行。

## 6. 复现命令与测试

筛选运行命令（实际执行时工作目录为仓库根，协议与脚本已在运行前提交且未改动）：

```bash
/c/ProgramData/miniforge3/python examples/pred_target_screen.py \
  --out experiments/pred_target_screen/screening.json \
  2>&1 | tee experiments/pred_target_screen/screening.log
```

测试命令与结果（本轮）：

```bash
/c/ProgramData/miniforge3/python -m pytest tests/test_pred_target_screen.py -q
# 35 passed
/c/ProgramData/miniforge3/python -m pytest tests/test_pred_target.py \
  tests/test_pred_target_screen.py tests/test_planner_scoring_screen.py \
  tests/test_planning_latent.py tests/test_sadl_v2.py tests/test_sadl.py \
  tests/test_model.py tests/test_sadl_bottleneck_diag.py -q
# 153 passed, 1 skipped
```

历史完整性：`screening.json` 的 `integrity.historical_hashes_before/after` 均含 42 项，`unchanged=true` 42/42；运行前后本报告未触碰任何冻结历史文件。

## 7. 已做 / 未验证（Done / Unverified）

**Done（本轮已核验）：**

- 实现并提交 opt-in `pred_target="online_stop_grad"`（默认 `"ema"` 逐位不变、EMA 金哈希保持、stop-grad 目标零梯度与有限差分测试、在线/EMA/H/Z 几何与塌缩诊断），commit `d901bf7`。
- 运行前提交预注册协议（commit `ca63ca5`）及定稿哈希、筛选脚本与测试（commit `b071545`）；脚本、协议、测试文件 sha256 与 `screening.json` 记录一致。
- 运行 seeds 121–123 两臂筛选一次并保存原始 `screening.json` / `screening.log`；G0 通过、G_pred 失败（8/20 子判据通过）、G_plan 按协议未评估；判定 `NO_GO`；未运行正式 seeds 0–9，未调参/扩批。
- 42 项冻结历史文件 sha256 运行前后全部未变。

**Unverified / 未做（明确边界）：**

- 未运行正式 seeds 0–9；无正式 10-seed 成绩。
- 未运行规划对照，故没有两臂 `pellets_per_episode ↑` / `mean_distance_px ↓` 测量，不能判断 `online_stop_grad` 对规划表现的影响（预声明禁止在 G_pred 失败后运行）。
- 未改变架构/容量/预算/价值头/评分，未测试其他 `pred_target`、步数或超参；§5 仅为建议，未实现、未运行。
- 未进入 SADL 主对照；本轮结论不外推到 SADL 效果、其他 seeds 或正式任务下限。
