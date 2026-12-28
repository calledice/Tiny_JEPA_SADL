# 动作偏置残差筛选报告：seeds 124–126 `no_action_bias` vs `action_bias`（仅筛选，非正式 10-seed）

> **定位：筛选专用（screening only），不是正式 10-seed 成绩，不进入正式 PASS/FAIL 判定，不改写任何冻结历史结果。**
> 本轮只验证一个结构性假设：残差 predictor 的 MLP 输入已拼接 action one-hot，但缺少显式、低方差的加性动作残差通道；因此在固定训练/评估预算下，只比较 `action_bias=False`（A）与 `action_bias=True`（B，增加可学习动作偏置表 `E[a]`）。不含任何 SADL 臂、SADL 权重、`action_swap`、`action_aux` 或评分改动。

- 日期（UTC）：2026-12-28
- 预注册协议（运行前写定并提交）：`experiments/action_bias_screen/protocol.md`
  - sha256：`1f79a92b7795afd187c01e363962fff541f09f3e1e858f7be7d30a8953db906d`（与 `screening.json` 记录的 `protocol_sha256` 及实际文件一致）
- 协议预提交 commit：`8eb5acb`（`Pre-register seeds 124-126 action-bias residual screening protocol`）
- 实现基线 commit：`d77d6647cda7f45460b8789aeee1101cd6f18d90`（`Add opt-in action-bias residual predictor and gradient/regression tests`）
- 脚本/测试/协议哈希定稿 commit：`615c8699e772478bf336c259416ebf7a3386be44`（`Add seeds 124-126 action-bias residual screening script and tests`）
- 筛选脚本：`examples/action_bias_screen.py`
  - sha256：`bcc9f3a195d280d9c76b49d335d00f90e15fd2138aef64c361372fd67f292e65`（与 `screening.json` 记录一致）
- 测试：`tests/test_action_bias_screen.py`
  - sha256：`d353658c19a9330e485e6bbad1f668156dc45a944ca0a50c78cc3fe4aa000671`
- 原始结果：`experiments/action_bias_screen/screening.json`
  - sha256：`c164b25a9f214574a679b12be24decb477a1982fcdf017e95c1941cb27befcd6`
  - `screening_only: true`、`formal_results: false`
- 原始日志：`experiments/action_bias_screen/screening.log`
  - sha256：`da738f597994c2b5cb3d937698e1564d97c9f7c396d37bcd8645a75900726a5f`
- 运行环境：Python 3.12.10 / NumPy 2.4.6 / Windows-10-10.0.19045-SP0；`screening.json` 记录运行环境 commit `615c8699e772478bf336c259416ebf7a3386be44`
- 运行预算：`max_seconds=900`，实际 `wall_seconds ↓ = 80.7446 s`，`exceeded=false`；`6/6` 模型、`6/6` 价值头完成；规划按协议被 G_pred 跳过（`0/6` run，`skipped_gate_failed=6`）

事实来源约定沿用前轮：**[论文公式]** SADL 目标 `L = L_task + λ_D D(Z) + λ_S S(H, sg(Z))`（本轮未测试 SADL）；**[项目代码事实]** 本仓库实现与脚本行为；**[实验事实]** 以下均为 `screening.json` 中的实测值。

## 0. 结论（先给判断）

**筛选判定：`NO_GO`（`status = predictor_gate_failed`）。**

- **G0（完成度/权限/完整性/预算）：通过。** 6/6 基础模型训练完成、6/6 价值头完成；无错误、无 NaN、无超时；strict value-only 权限自检 6/6 通过（每模型 16/16 项检查）；48/48 冻结历史文件 sha256 运行前后一致；协议/脚本 sha256 已记录且与实际文件一致；wall `80.7446 s ≤ 900 s`。因 G_pred 失败，规划按预声明不触发；`G_plan` **未评估**（不是通过，也不是规划失败）。
- **G_pred（预测器与几何前置门）：失败。** 20 条子判据 10 条通过、10 条失败；全部 10 个几何防塌缩下限/保留率子判据通过，失败集中在预测、动作条件化和 value-on-rollout 相关：
  - **h1 预测误差**：失败。`pred_norm_mse_h1 ↓` 仅 2/3 seeds 严格低于 A（seed 126 变差），均值 `1.0228` vs `1.0260`，配对均值改善 `+0.0032 < 0.05`。
  - **h4 预测误差**：失败。仅 1/3 seeds 严格低于 A（seed 124），均值 `0.8999` vs `0.8941`，配对均值改善 `-0.0059`（B 反而变差，远低于 `0.05`）。
  - **动作条件差异**：失败。`action_swap_gap_h1 ↑` 虽 3/3 seeds 严格高于 A，但 B 均值 `0.00575 < 0.02`（A `0.00430`）；`action_swap_gap_h4 ↑` 仅 1/3 seeds 高于 A（B 均值 `-0.00310` vs A `-0.00040`）。
  - **value-on-rollout 相关**：失败。`value_rollout_corr_h1 ↑` 0/3 seeds 高于 A，B 均值 `0.3461 < 0.45`（A `0.3942`）；`value_rollout_corr_h4 ↑` 仅 1/3 seeds 高于 A，B 均值 `0.0630 < 0.20`（A `0.0992`）。
  - **防塌缩几何**：通过。`online_z/online_h/ema_z` 有效秩下限 `6/6` 通过；`online_z/ema_z` 中心化能量下限 `6/6` 通过；相对 A 的 effective rank、centered energy、RMS 保留率均 3/3 `≥ 0.75`。**本轮不能以“表示塌缩”解释预测门失败。**
- **动作偏置表确实被训练。** B 的 `E` 表（shape `[5, 32]`）在 3/3 seeds 的 5/5 行均非零，`total_l2 ↓` 为 `0.4562 / 0.4454 / 0.4365`，`max_abs ↓` 约 `0.080–0.091`，checkpoint key `pred.action_bias` 存在；不是“参数没更新/梯度没接通”。
- **G_plan（规划门）：未评估。** 按协议 G_pred 失败即不运行任何规划对照；两臂 `pellets_per_episode ↑` / `mean_distance_px ↓` **本轮无结果**（6 个规划 run 全部标记 `skipped_gate_failed`）。任何“规划变好/变差”的说法均为未验证。
- **本轮未运行正式 seeds 0–9；未微调结构、阈值、超参或臂定义；未扩臂；未混入 SADL。** 按预声明失败分支，停止同类微调；`screening.json` 中的 `formal_follow_up_plan` 未启用（仅为条件式模板）。
- 综合判断见 §4：该最小加性动作偏置在固定 600 步预算下确实学到非零常量动作残差，但未转化为一致的 h1/h4 预测改善、动作条件化提升或 value-on-rollout 改善；`E` 即便带来 h1 gap 的小幅上升，幅度仍远低于门槛，且 h4 与价值相关性退化。**不能由此断言更复杂结构/更长训练/其他超参一定无效，也不能把本轮失败归因于规划器或价值头容量（规划未运行、价值头/评分未改）。**

## 1. 本轮改动、代码事实与运行口径

### 1.1 实现（commit `d77d664`，本轮运行前已提交）

**[项目代码事实]**

- `tiny_jepa/nn.py` 新增 `ActionBiasResidualMLP(ResidualMLP)`：输入 `x = [z | one_hot(a)]`（`skip_dim = latent_dim = 32`，`n_actions = 5`），计算
  `delta(z, a) = MLP(z, a) + E[a]`，`Z_pred = z + delta(z, a)`；`E` 为可学习参数表，形状 `(n_actions, skip_dim) = (5, 32)`，**零初始化**，因此初始化时与同种子普通残差 predictor 相同；`forward_residual` 返回 `(hidden, delta, delta + z)`，`forward_with_hidden` 返回包含 `E[a]` 的 `(H, Z)`。
- 梯度与参数接口：`forward` / `backward` 从 MLP 第一层缓存的动作列计算 `a.T @ grad_delta` 写入 `g_action_bias`；`backward_from_sites` 只对 `grad_z` 累加动作偏置梯度（`E` 不依赖 hidden 站点）；`params_and_grads` 包含 `(action_bias, g_action_bias)`，`parameters()` 使用 key `action_bias`；`tiny_jepa/train.py` 的单步及 `_rollout_branch` / `_action_swap_loss` 路径负责保存/累加各步 `g_action_bias`，并在更新后恢复。
- `tiny_jepa/model.py`：`TinyJEPA.__init__` 新增 `action_bias=False`；`action_bias=True` 必须同时 `pred_residual=True`，否则报 `ValueError`。默认 `action_bias=False` 构造普通残差 predictor，不增加模型参数/checkpoint 键，默认路径逐位不变；仅在 `action_bias=True` 时 checkpoint `config` 写入 `"action_bias": true`，参数 key 多出 `pred.action_bias`（默认 keys 仍为 `pred.0.W/pred.0.b/pred.1.W/pred.1.b`）。
- 参数量：A `no_action_bias` 为 `219461`；B `action_bias` 为 `219621 = 219461 + 5×32`，增加 `160` 个参数（约 `+0.0729%`）。
- 本筛选**未改动**训练步数、batch、学习率、价值头、strict 视图、规划器、评分协议或任何冻结历史文件。

测试（本轮重跑）：

```bash
/c/ProgramData/miniforge3/python -m pytest tests/test_action_bias_screen.py tests/test_action_bias.py -q
# 42 passed in 1.67s
```

其中 `tests/test_action_bias.py`（6 tests）覆盖：参数校验与直接动作偏置通道、参数量/checkpoint 键、checkpoint 往返、默认路径金哈希与 `train_on_data` 回归、`backward_from_sites` 的 `E` 梯度与 hidden 独立性、单步+rollout 合并及 `action_swap` 梯度合并的有限差分校验。`tests/test_action_bias_screen.py` 覆盖本筛选的 48 项历史哈希、A/B strict-view 权限、几何判据、20 条 G_pred 失败用例、G_plan 与 G0 分支、错误 seeds/受保护文件防护等。

### 1.2 固定实验口径（与协议逐项一致，未调参）

| 项目 | 固定值 |
|---|---|
| 筛选 seeds | `124, 125, 126`（不与此前筛选/正式 seeds 重叠） |
| 臂 A | `no_action_bias`：`pred_residual=True, rollout_steps=4, pred_target="ema", action_bias=False` |
| 臂 B | `action_bias`：同 A，仅 `action_bias=True` |
| 训练 | `steps=600, batch=128, lr=3e-4`（Adam），`sigreg_m=128`；训练数据 `collect_episodes(64, 32, seed=12345)`（2048 transitions） |
| held-out | `collect_episodes(16, 32, seed=54321)`；诊断 1024 transitions（`pred_seed=777`） |
| 价值头 | `build_latent_value(model, train_data, sigma=8.0, n_imagined=4000, max_rollout=5, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`；每模型 real latents `2112` + imagined latents `3742` |
| 规划（预声明，本轮未触发） | strict `value_only`（`_PlanningModelView(model, allow_reward=False)`）、`plan_latent_cem(value_head=..., value_score_mode="sum", horizon=4, n_samples=64, n_elite=16, n_iters=3, gamma=1.0)`；24 episodes × 64 steps；`plan_seed=9000`；决策种子 `_decision_seed(9000, ep, step)` |
| 诊断口径 | `horizon_diagnostics` h1/h2/h4/h8；`latent_geometry_diagnostics(model, heldout_frames, target_encoder=ema_encoder)` 在 held-out 全部 528 帧计算在线 H/Z 与 EMA target Z 几何；预测器 `Z` 有效秩在 1024 转移抽样上计算；`latent_planning_eval.latent_geometry_diagnostics` 记录动作解释方差等辅助量 |
| 未混入 | 无 SADL、`action_swap`、`action_aux`、reward scoring；两臂仅 `action_bias` 不同 |

## 2. 预声明判据核对（G0 / G_pred / G_plan）

### 2.1 G0：完成度、权限、完整性与预算

| 检查项（方向） | 预声明条件 | 实测 | 结果 |
|---|---|---|---|
| 基础模型完成数 | 每臂 3 个共 `6/6`，seed 顺序 `[124,125,126]` | `6/6`（A 参数各 `219461`；B 参数各 `219621`；训练耗时 A `12.820/13.234/12.817 s`、B `13.114/12.171/12.238 s`） | 通过 |
| 价值头完成数 | `6/6` | `6/6`（A `0.599/0.577/0.561 s`、B `0.649/0.592/0.591 s`；末次 MSE ↓ A `0.04198/0.03846/0.02841`、B `0.03969/0.04255/0.02787`） | 通过 |
| 错误 / NaN / 超时 | 无 | 模型 `none=6`、价值头 `none=6`；全部模型 `nonfinite=false`；`exceeded=false` | 通过 |
| wall 时间 ↓ | `≤ 900 s` | `80.7446 s`（数据收集 `0.19 s`） | 通过 |
| 48 项冻结历史哈希 | 运行前后全部 unchanged | 运行前 `48/48`、运行后 `48/48` 均 unchanged | 通过 |
| strict value-only 权限自检 | `6/6` 通过 | `6/6` 通过；每模型 16/16 项检查为真 | 通过 |
| 协议/脚本 sha256 | 记录在 JSON 且与文件一致 | `1f79a92b…906d` / `bcc9f3a1…2e65`，与文件实测一致 | 通过 |
| 规划完成（触发时） | G_pred 通过才要求 `6/6` | G_pred 失败，规划按协议不触发；`0/6` run 被记为 `skipped_gate_failed` | 通过（条件未触发） |
| **G0 总判定** | 全部满足 | 全部满足 | **通过** |

权限自检 16 项覆盖：允许 `encode`、`nets["pred"]`；`allow_reward=False` 时禁止 `nets["reward"]`、`nets["pellet"]`、`nets["agenth"]`、`nets["dec"]`、`nets["enc"]` 五类 head；禁止 `plan/perceive_pellet/perceive_agent/encode_batch/encode_with_hidden_batch/agent/pellet/world/simulator` 九类属性；全部通过。

### 2.2 G_pred：预测器与几何配对前置门（6 个模型，3 个配对 seed）

严格比较使用 `1e-12` 数值容差；A=`no_action_bias`，B=`action_bias`；配对方向为 B 相对 A。逐项结果：

| # | G_pred 子判据（方向） | 预声明条件 | 实测 | 结果 |
|---:|---|---|---|---|
| 1 | 完成与有限性 | 6/6 完成；所需字段均有限 | 6/6；所有 horizon/geometry 字段有限 | 通过 |
| 2 | `pred_norm_mse_h1 ↓` 逐 seed 严格下降 | 3/3 B < A | 2/3（seed 124/125 下降，seed 126 变差） | **失败** |
| 3 | `pred_norm_mse_h1 ↓` 配对均值改善 | `mean(A−B) ≥ 0.05` | `+0.0032`（A `1.0260` → B `1.0228`） | **失败** |
| 4 | `pred_norm_mse_h4 ↓` 逐 seed 严格下降 | 3/3 B < A | 1/3（仅 seed 124；125/126 变差） | **失败** |
| 5 | `pred_norm_mse_h4 ↓` 配对均值改善 | `mean(A−B) ≥ 0.05` | `-0.0059`（A `0.8941` → B `0.8999`，B 更差） | **失败** |
| 6 | `action_swap_gap_h1 ↑` 逐 seed 严格上升 | 3/3 B > A | 3/3 | 通过 |
| 7 | `action_swap_gap_h1 ↑` B 均值下限 | `≥ 0.02` | `0.00575`（A `0.00430`） | **失败** |
| 8 | `action_swap_gap_h4 ↑` 逐 seed 严格上升 | 3/3 B > A | 1/3（仅 seed 124） | **失败** |
| 9 | `value_rollout_corr_h1 ↑` 逐 seed 严格上升 | 3/3 B > A | 0/3（3 个 seed 均下降） | **失败** |
| 10 | `value_rollout_corr_h1 ↑` B 均值下限 | `≥ 0.45` | `0.3461`（A `0.3942`） | **失败** |
| 11 | `value_rollout_corr_h4 ↑` 逐 seed 严格上升 | 3/3 B > A | 1/3（仅 seed 124） | **失败** |
| 12 | `value_rollout_corr_h4 ↑` B 均值下限 | `≥ 0.20` | `0.0630`（A `0.0992`） | **失败** |
| 13 | `online_z_effective_rank ↑` 两臂下限 | 6/6 `≥ 1.0` | 6/6（A `2.122/1.238/1.972`；B `2.030/1.186/2.344`） | 通过 |
| 14 | `online_h_effective_rank ↑` 两臂下限 | 6/6 `≥ 1.0` | 6/6（A `3.337/1.529/3.115`；B `3.252/1.454/3.735`） | 通过 |
| 15 | `ema_z_effective_rank ↑` 两臂下限 | 6/6 `≥ 1.0` | 6/6（A `2.087/1.244/2.032`；B `1.999/1.193/2.420`） | 通过 |
| 16 | `online_z_centered_energy_fraction ↑` 两臂下限 | 6/6 `≥ 0.25` | 6/6（A `0.695/0.636/0.549`；B `0.709/0.636/0.553`） | 通过 |
| 17 | `ema_z_centered_energy_fraction ↑` 两臂下限 | 6/6 `≥ 0.25` | 6/6（A `0.691/0.630/0.545`；B `0.705/0.634/0.547`） | 通过 |
| 18 | `online_z_effective_rank ↑` 相对 A 保留率 | 3/3 `B ≥ 0.75×A` | 3/3；比值 `0.956 / 0.959 / 1.189` | 通过 |
| 19 | `online_z_centered_energy_fraction ↑` 相对 A 保留率 | 3/3 `B ≥ 0.75×A` | 3/3；比值 `1.020 / 1.000 / 1.006` | 通过 |
| 20 | `online_z_rms` 相对 A 保留率（尺度保留，防塌缩） | 3/3 `B ≥ 0.75×A` | 3/3；比值 `1.008 / 1.005 / 0.945` | 通过 |

**G_pred 总判定：失败（10/20 条通过）。** 任一前置门失败即 `NO_GO`；按协议未运行规划对照，`status = predictor_gate_failed`。

### 2.3 G_plan：规划门

| 总门 | 结果 |
|---|---|
| G0 | 通过（10/10 子项） |
| G_pred | 失败（10/20 子判据通过；10 条失败） |
| G_plan | **未评估**（G_pred 失败，按协议跳过规划；`G_plan_evaluated=false`；`G_plan_parts` 四项均未评估，不代表四项真实失败） |
| **筛选 verdict** | **`NO_GO`（`status = predictor_gate_failed`）** |
| 失败门 | `["G_pred"]` |
| 正式 seeds 0–9 是否运行 | **否**（`formal_seeds_0_9_run = false`） |
| 事后调参/扩批/混入 SADL | **无** |

`decision.basis` 原文：`G_pred failed: action_bias=True did not satisfy the pre-declared h1/h4 prediction, action-conditioned gap, value-on-rollout correlation and non-collapse geometry criteria vs no_action_bias baseline; planning controls were NOT run per protocol; NO_GO; do not tune and do not expand to formal seeds`。

## 3. 两臂结果、几何指标与成本

### 3.1 预测器与价值相关指标（3 seeds，均值 ± 样本标准差 ddof=1；方向见指标名）

| 指标（方向） | A `no_action_bias` | B `action_bias` | 备注 |
|---|---:|---:|---|
| `pred_norm_mse_h1 ↓` | `1.0260 ± 0.0184` | `1.0228 ± 0.0256` | B 低 `0.0032`；2/3 seeds 更低；改善 `< 0.05` |
| `pred_norm_mse_h4 ↓` | `0.8941 ± 0.0340` | `0.8999 ± 0.0316` | B 高 `0.0059`；1/3 seeds 更低；mean reduction `-0.0059` |
| `action_swap_gap_h1 ↑` | `0.00430 ± 0.00189` | `0.00575 ± 0.00309` | 3/3 seeds 更高，但 B 均值 `< 0.02` |
| `action_swap_gap_h4 ↑` | `-0.00040 ± 0.01675` | `-0.00310 ± 0.01376` | 1/3 seeds 更高；B 均值更差 |
| `value_rollout_corr_h1 ↑` | `0.3942 ± 0.0333` | `0.3461 ± 0.0427` | 0/3 seeds 更高；均值低于 A，且 `< 0.45` |
| `value_rollout_corr_h4 ↑` | `0.0992 ± 0.0194` | `0.0630 ± 0.1031` | 1/3 seeds 更高；均值低于 A，且 `< 0.20` |
| `value_real_future_corr_h1 ↑`（参考） | `0.5612 ± 0.0133` | `0.5253 ± 0.0278` | 价值头在真实未来潜变量上的读值变差 |
| `value_real_corr ↑`（1 步，参考） | `0.5642 ± 0.0107` | `0.5137 ± 0.0290` | `latent_geometry_diagnostics` 真实潜变量读值变差 |
| `value_imag1_corr ↑`（1 步，参考） | `0.3656 ± 0.0326` | `0.3320 ± 0.0298` | 1 步 imagined 读值变差 |
| `action_explained_latent_variance_fraction ↑` | `0.00593 ± 0.00337` | `0.00640 ± 0.00304` | 仅 `0.593% → 0.640%`（`+0.047 pp`），仍 `<1%` |
| `predictor_action_to_state_variance_ratio ↑` | `0.00490 ± 0.00162` | `0.00499 ± 0.00198` | `0.490% → 0.499%`（`+0.009 pp`），仍 `<0.5%` |
| `pred_z_effective_rank ↑`（参考，1024 转移） | `1.896 ± 0.549` | `1.962 ± 0.672` | 记录非门 |
| `online_z_top_eigen_share ↓`（参考） | `0.860 ± 0.089` | `0.845 ± 0.119` | 记录非门；两臂均高（近秩 1） |
| `online_z_rms` ↔（尺度参考，无单一好坏方向） | `1.572 ± 0.183` | `1.552 ± 0.199` | 记录非门 |

逐 seed 预测误差与动作/值相关：

| seed | A `h1_norm ↓` | B `h1_norm ↓` | A `h4_norm ↓` | B `h4_norm ↓` | A `gap1 ↑` | B `gap1 ↑` | A `gap4 ↑` | B `gap4 ↑` | A `vroll1 ↑` | B `vroll1 ↑` | A `vroll4 ↑` | B `vroll4 ↑` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 124 | `1.0344` | `1.0241` | `0.9326` | `0.8866` | `0.00464` | `0.00651` | `-0.01852` | `-0.01714` | `0.4326` | `0.3771` | `0.1066` | `0.1539` |
| 125 | `1.0048` | `0.9965` | `0.8683` | `0.8772` | `0.00226` | `0.00236` | `0.01451` | `0.01037` | `0.3730` | `0.2973` | `0.0772` | `-0.0490` |
| 126 | `1.0387` | `1.0476` | `0.8813` | `0.9360` | `0.00600` | `0.00839` | `0.00282` | `-0.00253` | `0.3770` | `0.3638` | `0.1139` | `0.0841` |

注：`h*_norm` = `pred_norm_mse ↓`；`gap*` = `action_swap_gap_h* ↑`；`vroll*` = `value_rollout_corr_h* ↑`。两臂 `pred_norm_mse_h1 ↓` 接近或高于 1（`0.9965–1.0476`），h4 为 `0.8683–0.9360`；低 norm MSE 需结合 `gap` 和 `vroll` 一起看，不能单独当作动作条件动力学改善。

### 3.2 在线/EMA 潜变量几何与有效秩（held-out 528 帧；方向见指标名）

| 指标（方向） | A `no_action_bias` 均值 ± std | B `action_bias` 均值 ± std | 预声明几何判据 |
|---|---:|---:|---|
| `online_z_effective_rank ↑` | `1.777 ± 0.473` | `1.853 ± 0.599` | 两臂下限 ≥1.0 通过；相对 A 保留率 3/3 通过 |
| `online_h_effective_rank ↑` | `2.660 ± 0.986` | `2.813 ± 1.202` | 两臂下限 ≥1.0 通过 |
| `ema_z_effective_rank ↑` | `1.788 ± 0.471` | `1.871 ± 0.624` | 两臂下限 ≥1.0 通过 |
| `online_z_centered_energy_fraction ↑` | `0.6271 ± 0.0734` | `0.6328 ± 0.0784` | 两臂下限 ≥0.25 通过；相对 A 保留率 3/3 通过 |
| `ema_z_centered_energy_fraction ↑` | `0.6220 ± 0.0730` | `0.6288 ± 0.0791` | 两臂下限 ≥0.25 通过 |
| `online_z_rms` ↔（尺度参考） | `1.572 ± 0.183` | `1.552 ± 0.199` | 相对 A 保留率 3/3 通过 |
| `online_z_top_eigen_share ↓`（参考） | `0.860 ± 0.089` | `0.845 ± 0.119` | 记录非门；两臂均高（近秩 1） |
| `pred_z_effective_rank ↑`（参考，1024 转移） | `1.896 ± 0.549` | `1.962 ± 0.672` | 记录非门 |

逐 seed 几何明细：

| seed | 臂 | `z_erank ↑` | `h_erank ↑` | `ema_erank ↑` | `z_ce ↑` | `h_ce ↑` | `ema_ce ↑` | `z_top ↓` | `h_top ↓` | `z_rms ↔`（参考） |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 124 | A | `2.122` | `3.337` | `2.087` | `0.6953` | `0.5476` | `0.6905` | `0.8046` | `0.6888` | `1.411` |
| 124 | B | `2.030` | `3.252` | `1.999` | `0.7094` | `0.5484` | `0.7053` | `0.8228` | `0.6991` | `1.422` |
| 125 | A | `1.238` | `1.529` | `1.244` | `0.6365` | `0.6109` | `0.6302` | `0.9627` | `0.9276` | `1.771` |
| 125 | B | `1.186` | `1.454` | `1.193` | `0.6363` | `0.6114` | `0.6339` | `0.9728` | `0.9404` | `1.780` |
| 126 | A | `1.972` | `3.115` | `2.032` | `0.5494` | `0.4808` | `0.5452` | `0.8117` | `0.7134` | `1.536` |
| 126 | B | `2.344` | `3.735` | `2.420` | `0.5526` | `0.4767` | `0.5473` | `0.7389` | `0.6298` | `1.452` |

注：`z_erank ↑` = `online_z_effective_rank ↑`；`h_erank ↑` = `online_h_effective_rank ↑`；`ema_erank ↑` = `ema_z_effective_rank ↑`；`z_ce ↑` = `online_z_centered_energy_fraction ↑`；`h_ce ↑` = `online_h_centered_energy_fraction ↑`；`ema_ce ↑` = `ema_z_centered_energy_fraction ↑`；`z_top ↓` = `online_z_top_eigen_share ↓`；`h_top ↓` = `online_h_top_eigen_share ↓`。两臂有效秩整体仍低（约 `1.19–3.73`，32 维上限），top eigen share 高（`0.63–0.97`）；但本轮所有预声明防塌缩几何下限与保留率均通过。`ema_z_*` 指两臂共用的 EMA target encoder，不是动作偏置 EMA。

### 3.3 动作偏置表 `E`（仅 B 臂；A 臂不存在该参数）

| seed | E shape | `total_l2 ↓` | `max_abs ↓` | 各行 L2（动作 0..4）↓ | 非零行数 ↑ | `pred.action_bias` key |
|---:|---|---:|---:|---|---:|---|
| 124 | `[5, 32]` | `0.4562` | `0.0804` | `[0.2020, 0.1895, 0.1904, 0.1848, 0.2469]` | 5/5 | 存在 |
| 125 | `[5, 32]` | `0.4454` | `0.0914` | `[0.2239, 0.1967, 0.1879, 0.1741, 0.2096]` | 5/5 | 存在 |
| 126 | `[5, 32]` | `0.4365` | `0.0872` | `[0.1549, 0.2124, 0.1924, 0.2289, 0.1790]` | 5/5 | 存在 |

A 臂 `action_bias_info`：`enabled=false, checkpoint_key_present=false, shape=null`（日志 `bias_l2=0.0000`）。B 臂 `E` 的梯度通路与更新可追溯（零初始化 → 训练后非零、5/5 行非零），排除了“参数未接通/未学习”的解释。

### 3.4 规划结果

**无规划结果。** 按预注册协议硬规则，G_pred 失败后不运行规划对照；`screening.json` 中 `arms.*.runs` 均为空，`budget.completed_runs=0`，`planning_failure_counts.skipped_gate_failed=6`，`decision.G_plan_evaluated=false`。因此本轮不报告 `pellets_per_episode ↑` 或 `mean_distance_px ↓`，也不据此推断规划层表现；任何“规划是否改善”的说法均为未验证。

### 3.5 参数与成本

| 项目 | 实测 | 说明 |
|---|---:|---|
| 模型参数量 A ↓ | `219461` | 3/3 seeds 一致；`pred_residual=True, action_bias=False` |
| 模型参数量 B ↓ | `219621` | 3/3 seeds 一致；`= A + 160`（`5×32`，`+0.0729%`）；仅多 `pred.action_bias` |
| 数据收集（s）↓ | `0.19` | train 64×32 + held-out 16×32（日志记录） |
| 6 个基础模型训练合计（s）↓ | `76.3945` | A `12.820/13.234/12.817`（均值 `12.957`）；B `13.114/12.171/12.238`（均值 `12.508`） |
| 6 个价值头合计（s）↓ | `3.5690` | A `0.599/0.577/0.561`；B `0.649/0.592/0.591` |
| 几何诊断（6 模型，s）↓ | `0.0960` | `latent_geometry_diagnostics` |
| horizon/latent precheck（6 模型，s）↓ | `0.4581` | h1/h2/h4/h8 + 1 步检查 |
| 规划 run（6 个，s）↓ | `0.0000` | 按协议跳过（G_pred 失败） |
| **wall 总耗时 ↓** | **`80.7446`** | 上限 `900 s`，`exceeded=false`；`6/6` 模型、`6/6` 价值头完成；`0/6` 规划 run（跳过） |

预算边界与失败处理（预声明）：`max_seconds=900`；若超限则停止新增 run、标记 `exceeded=true`、不挑选子集，G0 失败；本轮未触发。条件式正式 10-seed 方案与预算外推规则仅在筛选 `GO` 时启用，本轮 `NO_GO` 不触发（模板仍保存在 `screening.json` 的 `formal_follow_up_plan`，未运行）。

### 3.6 原始文件与可追溯性

- `screening.json` 记录：协议/脚本 sha256、git commit、完整 config、环境、每模型（训练/价值头/诊断/权限自检/`action_bias_info`/历史摘要）、两臂 `pre_summary`、预算计数、48 项历史哈希前后值、`decision`（G0/G_pred 20 项子判据与配对数值、G_plan 未评估标志）与条件式正式预注册模板。
- 训练历史末值（`loss/pred/roll/` 全有限）摘要：A 为 `0.5012/0.7749/0.4534`（loss 末值）、`0.1243/0.2392/0.1045`（pred 末值）、`0.2675/0.4441/0.2561`（roll 末值）；B 为 `0.5161/0.7690/0.4753`、`0.1327/0.2431/0.1164`、`0.2770/0.4426/0.2671`（seed 124/125/126）。
- `screening.json` 与 `screening.log` 运行后未修改；本报告数字均由两文件复核。

## 4. 失败机制分析（先观察、后解释）

**结论：最小加性动作偏置通道被训练（`E` 5/5 行非零、`total_l2 ≈ 0.44–0.46`），但在固定 600 步预算下未转化为一致的预测误差下降、动作条件化达标或 value-on-rollout 改善；几何防塌缩全部通过，说明失败不是表示塌缩造成的。**

1. **预测误差没有一致改善。** `pred_norm_mse_h1 ↓` 仅 2/3 seeds 下降，改善 `0.0032`，远低于预声明 `0.05`；`h4 ↓` 仅 1/3 下降，均值反而变差 `-0.0059`。两臂 `pred_norm_mse_h1` 仍接近/高于 1（B `0.9965–1.0476`），与既有诊断“预测器接近 copy 基线、动作条件动力学弱”一致；本轮没有改变这一点。
2. **动作条件差异只出现小幅 h1 提升，且 h4 退化。** `action_swap_gap_h1 ↑` 3/3 seeds 上升（`0.00430 → 0.00575`，约 `+33.8%` 相对），说明显式 `E[a]` 确实让预测对动作更敏感一点；但 B 均值仅为门槛 `0.02` 的约 `29%`，`action_swap_gap_h4 ↑` 仅 1/3 上升且均值为负。`action_explained_latent_variance_fraction ↑` 仅从 `0.593%` 升至 `0.640%`（`+0.047 pp`），`predictor_action_to_state_variance_ratio ↑` 从 `0.490%` 升至 `0.499%`，都仍远低于有意义的动作条件化水平。
3. **预测 rollout 上的价值相关性变差。** `value_rollout_corr_h1 ↑` 0/3 seeds 高于 A，均值 `0.3461` vs `0.3942`（且低于 `0.45` 下限）；`value_rollout_corr_h4 ↑` 均值 `0.0630` vs `0.0992`（seed 125 为负 `-0.0490`，低于 `0.20` 下限）。同时参考指标 `value_real_corr ↑`（`0.5137` vs `0.5642`）与 `value_imag1_corr ↑`（`0.3320` vs `0.3656`）也低于 A，说明 B 的潜空间/预测 rollout 对共享价值头并不更友好。
4. **表示几何健康保持，但不是任务收益。** 所有有效秩、centered energy、RMS 下限和相对 A 的保留率均通过（保留率 `0.945–1.189`，均 `≥ 0.75`）；但有效秩整体仍低（约 `1.19–3.73`）、top eigen share 高（`0.63–0.97`）。本轮表示健康没有塌缩，但 `pred_norm_mse`、`gap` 和 `value_rollout_corr` 未达门槛，不能把几何保持当作任务效果。
5. **机制解释（假设级，不是因果定论）：** `E[a]` 是**与状态无关的常量动作偏置**，只能给每个动作一个固定方向偏移；而任务中动作效应依赖状态（不同位置/朝向吃 pellet 的动作不同），常量偏置可能很快被共享 MLP/状态动态吸收或只带来微小的一阶动作区分，无法形成强动作条件转移。梯度已接通、`E` 已非零，因此失败不能归因于“没有动作偏置通道”；更可能是“常量加性通道表达力/优化耦合不足”或“固定 600 步/固定架构下预测器整体仍接近 copy 基线”。**本轮没有做消融或更长训练，不能确认唯一原因。**

**不能由此推出的结论：** 不能证明动作偏置结构在更长训练/更大表/状态条件化动作通道下无效，也不能把失败归因于 CEM 规划器或价值头容量（本轮 G_pred 失败，规划未运行，价值头/评分未改动）；不能把 h1 gap 的 `+33.8%` 相对提升或几何保持当作任务收益。

## 5. 历史轮次汇总（v1–v9 + 本轮）与最终可交付结论建议

> 说明：`v1–v2` 为正式 10-seed 试验，`v3–v7` 为 3-seed 有界筛选，`v8` 为规划评分筛选，`v9` 为预测器目标筛选；`sadl_bottleneck_diag` 为不计入版本号的只读诊断。下表所有数字均来自各自冻结报告/`screening.json`，本轮不修改任何历史文件。

| 轮次 / 实验（seeds） | 改动 / 对照 | 判定 | 高层结论 |
|---|---|---|---|
| v1 `sadl_trial`（正式 0–9） | baseline vs 原版 SADL | `FAIL` | SADL 改善表示几何/桥激活，但 `pred_norm_mse ↓` 10/10 变差（`1.1119→1.1635`），规划 `pellets/episode ↑` 6/10 改善、均值 `0.4333 < 0.75`、p=0.335；无任务收益 |
| v2 `sadl_trial_v2`（正式 0–9） | baseline vs residual vs SADL@residual | `ARCHITECTURE_ONLY` | 残差 predictor 使 `pred_norm_mse ↓` 10/10 改善（`1.1119→1.0266`）；SADL 增量 Gate B 失败（4/10 改善，差 `-0.0046`）；规划 `0.4875 < 0.75`。架构有效，SADL 增量无效 |
| v3 `sadl_trial_v3`（筛选 103–105） | 修复 rollout 缩放；rollout + SADL@residual | `NO_GO` | SADL 相对同架构 rollout 的 `pred_norm_mse ↓` 3/3 变差（`-0.0168`），规划下降 `0.0972` 且 `<0.75`；只改变几何/秩，动作解释方差仍 `<1%` |
| v4 `sadl_trial_v4`（筛选 106–108） | `action_aux`（`H_pred` 动作分类头）+ SADL@residual | `NO_GO` | 动作解释方差 `0.47%→0.72%`（`+0.26 pp`，未达 `+1 pp`/`1%` 门槛）；相对 rollout 预测/规划退化（G2-b 失败）；SADL@residual 仅混合方向性改善且规划均值 `0.3889 <0.75` |
| v5 `sadl_trial_v5`（筛选 109–111） | `encoder_transition` 逆动力学头 `[z_t,z_{t+1}]→a` + SADL@residual | `NO_GO` | 动作解释方差 `0.70%→0.89%`（`+0.19 pp`，未达 G_aux）；B 相对 rollout `pred_norm_mse ↓` 恶化 `-0.0329`（超 `-0.02` 非劣容差，G2-b 失败）；SADL 在 B 上预测仅 1/3 改善，规划 `0.4861 <0.75` |
| v6 `sadl_trial_v6`（筛选 112–114） | `encoder_transition` + `z_t` 侧 stop-grad + SADL@residual | `NO_GO` | stop-grad 修复了 B 相对 A 的退化（G2 通过，预测 Δ `+0.0235`、规划 Δ `+0.0278`），但动作解释方差仅 `0.44%→0.56%`（`+0.12 pp`，头末步 acc `38–45%`），G_aux 失败；SADL 在 B 上预测 3/3 变差（Δ `-0.0156`）、规划 `0.3750`（随机参考水平），G1-P/Q 失败 |
| v7 `sadl_trial_v7`（筛选 115–117） | `pred_action_swap` 反事实 InfoNCE + SADL@residual | `NO_GO` | action gap 3/3 上升（`0.00723→0.01091`，`+50.9%` 相对）但仍仅为 `0.02` 门槛的 `54.5%`；动作解释方差 `0.52%→0.62%`（`+0.096 pp`），G_swap 失败；B 相对 A 预测 3/3 变差（Δ `-0.0405`），SADL 在 B 上预测改善 `+0.0124 < 0.02`、规划 3/3 变差（C 均值 `0.3194 < 0.75`） |
| （诊断）`sadl_bottleneck_diag`（重放 115–117） | 只读瓶颈分解，不判定 PASS/FAIL | 诊断 only | **双主因：预测器失效 + 评分目标错位。** 严格规划合并 `pellets/episode ↑ 0.4722±0.1804`；换真动力学+同学习价值头升至 `2.0185±0.4478`（9/9 seeds 升）；真奖励 greedy `11.0`，真 nearness CEM 仅 `0.2917`；预测器 `pred_norm_mse >1`、`value_rollout_corr` 从 h1 `~0.42` 衰减到 h4 `~0.14`；价值头容量非主因；CEM 为放大因素 |
| v8 `planner_scoring_screen`（筛选 118–120） | 三臂 strict-CEM：`value_only` A vs `reward_only` B vs `reward_plus_value` C | `NO_GO`（`main_gate_failed`） | G_pre 通过（真实转移 reward head corr `0.236–0.411`、AUC `0.729–0.831`），但主门失败：C 的 `pellets/episode ↑ 0.3333` 低于 A `0.3750`；C 仅 1/3 seeds 优于 A，配对差 `-0.0417 <0.25`；C 好于 B `0.1944` 但未超 A；reward 回归校准差（`R²` 为负） |
| v9 `pred_target_screen`（筛选 121–123） | `pred_target="ema"` vs `"online_stop_grad"`，其余同架构 | `NO_GO`（`predictor_gate_failed`） | G0 通过，G_pred 仅 8/20：h1 改善 `+0.0541 ≥0.05`（刚过门），但 h4 `+0.0030`、`action_swap_gap_h1 ↑` B `0.00258 <0.02`（0/3 高于 A）、`value_rollout_corr_h1 ↑ 0.3374 <0.45`、h4 `0.0162 <0.20`；中心化能量 seed 121 跌破 `0.25`；规划跳过 |
| **本轮** `action_bias_screen`（筛选 124–126） | `action_bias=False` vs `True`（`Δ=MLP+E[a]`），其余同架构 | **`NO_GO`（`predictor_gate_failed`）** | G0 通过；G_pred 10/20：h1 均值改善 `+0.0032 <0.05`、h4 `-0.0059`（B 变差）、`action_swap_gap_h1 ↑` B `0.00575 <0.02`、h4 仅 1/3 上升、`value_rollout_corr_h1/h4 ↑` 均低于 A 且远低于下限；几何全过、`E` 已训练非零；规划跳过；参数 `+160`（`+0.0729%`） |

**最终可交付结论建议（供 Kong/小秘决定是否收口）：**

- **可交付结论（建议表述）：** tiny-jepa 项目已具备可复现的 SADL 接入与完整审计链路（默认路径逐位不变、H/Z 分离、opt-in SADL bridge、残差 predictor、rollout、动作辅助/反事实/目标/动作偏置等 opt-in 结构均有梯度/金哈希/回归测试与冻结报告）；但 **在 v1–v9 与本轮共 10 轮训练/筛选对照中，未观察到稳定、可复现的 SADL 任务收益**。SADL 对有效秩、容量、桥激活、几何损失等表示健康指标有可测影响时，预测误差/动作条件化/规划表现未同步改善；唯一显著的非 SADL 收益是 v2 残差 predictor 架构本身把 `pred_norm_mse ↓` 从 `1.1119` 降到 `1.0266`（10/10 seeds），但规划仍未达到 `0.75` 下限。
- **为什么支持收口为“接入完成但未观察到 SADL 任务收益”：** v8/v9（以及本轮）逐步排除了评分目标、预测目标、显式加性动作偏置等替代解释：瓶颈诊断确认预测器失效与 nearness 评分错位是双主因；修复评分（v8）未过主门；换预测目标（v9）只在 h1 边际改善；动作偏置（本轮）已确认 `E` 被训练但预测/动作条件化/价值一致性未过 G_pred。继续对同一套 600-step/128-batch/固定小架构做权重、站点、目标或结构微调，已被多轮预声明 `NO_GO` 证明收益期望很低。
- **边界与保留：** 该结论只针对当前 2D 玩具环境、固定预算、当前架构与已测试的 SADL/动作条件改造；“未观察到收益”不等于“SADL 方法在任何设置下无效”。如未来继续，需转向新的机制性假设（例如状态条件动作动力学结构、预测器容量/训练预算或环境/任务定义的根本改变），并另行预注册、冻结协议，而不是继续同一类微调。
- **正式 seeds 0–9 状态：** 本轮 `NO_GO`，**未运行**；`screening.json` 中的正式 10-seed 条件方案未激活，v1–v9 的历史正式/筛选文件均未改动（48/48 历史哈希运行前后 unchanged）。

## 6. 复现命令与测试

筛选运行命令（实际执行时工作目录为仓库根，协议与脚本已在运行前提交且未改动）：

```bash
/c/ProgramData/miniforge3/python examples/action_bias_screen.py \
  --out experiments/action_bias_screen/screening.json \
  2>&1 | tee experiments/action_bias_screen/screening.log
```

测试命令与结果（本轮重跑）：

```bash
/c/ProgramData/miniforge3/python -m pytest tests/test_action_bias_screen.py tests/test_action_bias.py -q
# 42 passed in 1.67s
```

历史完整性：`screening.json` 的 `integrity.historical_hashes_before/after` 均含 48 项，`unchanged=true` 48/48；运行前后本报告未触碰任何冻结历史文件。全量 `pytest tests` 中 `test_bench.py`/`test_hjepa.py` 因既有缺失 checkpoint 路径 `/home/hatch/workspace/tinyjepa/.../orby_v1.npz` 失败（预存在环境问题，与本轮无关）；排除后的相关套件此前已通过 `187 passed, 1 skipped`（见提交历史/测试记录）。

## 7. 已做 / 未验证（Done / Unverified）

**Done（本轮已核验）：**

- 实现并提交 opt-in `action_bias` 动作偏置残差结构（默认 `action_bias=False` 逐位不变；`E` 形状 `(5,32)` 零初始化；仅 B 增加 `pred.action_bias` 与 160 参数；梯度/参数/checkpoint/默认金哈希回归测试通过），commit `d77d664`。
- 运行前提交预注册协议（commit `8eb5acb`）及定稿哈希、筛选脚本与测试（commit `615c869`）；脚本、协议、测试文件 sha256 与 `screening.json` 记录一致。
- 运行 seeds 124–126 两臂筛选一次并保存原始 `screening.json` / `screening.log`；G0 通过、G_pred 失败（10/20 子判据通过）、G_plan 按协议未评估；判定 `NO_GO`；未运行正式 seeds 0–9，未调参/扩批/混入 SADL。
- 48 项冻结历史文件 sha256 运行前后全部未变。
- 汇总 v1–v9 及瓶颈诊断/本轮的历史结论与最终可交付结论建议。

**Unverified / 未做（明确边界）：**

- 未运行正式 seeds 0–9；无正式 10-seed 成绩。
- 未运行规划对照，故没有两臂 `pellets_per_episode ↑` / `mean_distance_px ↓` 测量，不能判断 `action_bias` 对规划表现的影响（预声明禁止在 G_pred 失败后运行）。
- 未测试更长训练、更大 `E`、状态条件动作通道、其他架构或超参；§4 的机制解释是假设级，不是因果定论。
- 未在第 5 节之外修改任何历史轮次、报告、脚本或阈值；未进入 SADL 主对照；本轮结论不外推到 SADL 效果、其他 seeds 或正式任务下限。
