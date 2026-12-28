# 规划评分筛选报告：seeds 118–120 三臂 strict-CEM 评分（仅筛选，非正式 10-seed）

> **定位：筛选专用（screening only），不是正式 10-seed 成绩，不进入正式 PASS/FAIL 判定，不改写任何冻结历史结果。**
> 本报告只评估“修复评分/规划链路”（价值头 nearness 评分 + 预动作 reward head 评分）能否通过预声明筛选；不含任何 SADL 臂、SADL 权重、action_swap 或新训练变体。

- 日期（UTC）：2026-12-28
- 预注册协议（运行前写定并提交）：`experiments/planner_scoring_screen/protocol.md`
  - sha256：`cc97aa54a3596aa4d6ae65bb209717bee0450f27725b76fb77e04c5eb3c4e5de`（`screening.json` 记录的协议 sha256 与实际文件一致）
- 协议/脚本预提交 commit：`85fb5c722239e4d332fb8194f39eac1f0d421818`
  （`Pre-register seeds 118-120 three-arm strict-CEM scoring screening protocol`）
- 评分实现与权限修复基线 commit：`f24394725a7743baaff3bf601093a2cb79525096`
  （`Add reward/value strict-CEM scoring arms and fix pre-action reward indexing`）
- 筛选脚本：`examples/planner_scoring_screen.py`
  - sha256：`d44513e9b43328caf5302adbc9f3ea85a7046ca3d407f836c8b7ba1321fa846a`（与 `screening.json` 记录一致）
- 测试：`tests/test_planner_scoring_screen.py`
  - sha256：`c692965da3ba39fdb9e5b1c0c6b7fa4a89270d00621c37732b1447060e318608`
- 原始结果：`experiments/planner_scoring_screen/screening.json`
  - sha256：`e1b26157c0d681470e8a6bc66b8e9a4c586be40d4b846c9ab9c3af799630fd3d`
  - `screening_only: true`、`formal_results: false`
- 原始日志：`experiments/planner_scoring_screen/screening.log`
  - sha256：`0a6d4f65b455a061bc7a71140f70ecff76083100ad7ad38e6f724aaf978a2cc2`
- 运行环境：Python 3.12.10 / NumPy 2.4.6 / Windows-10-10.0.19045-SP0；`screening.json` 记录运行环境 commit `85fb5c7`
- 运行预算：`max_seconds=900`，实际 `wall_seconds ↓ = 58.2564 s`，`exceeded=false`，`3/3` 模型、`9/9` 规划 run 完整完成

## 0. 结论（先给判断）

**筛选判定：`NO_GO`（`status = main_gate_failed`）。**

- **G0（完成度/权限/完整性/预算）：通过。** 3/3 模型训练完成、3/3 价值头完成、9/9 规划 run 完成；无错误、无 NaN、无超时；strict-view 权限自检 3/3 通过（每个模型 18 项检查）；36/36 冻结历史文件 sha256 运行前后一致；协议/脚本 sha256 已记录且与实际文件一致；wall `58.2564 s ≤ 900 s`。
- **G_pre（reward head 真实转移前置信号）：通过。** held-out 1024 条真实转移上，pre-action `[enc(frame_t), one_hot(a_t)] → R_hat` 在 3/3 个模型上 `corr(R_hat, shaped_reward) ↑ > 0`（`0.3663 / 0.4110 / 0.2360`）且 eat/非 eat `AUC ↑ > 0.5`（`0.8149 / 0.8309 / 0.7292`）。这只是低门槛的正向信号确认，不代表 reward head 在规划 rollout 上可用。
- **G_main（C `reward_plus_value` 对 A `value_only` 配对主门）：失败。** 4 条子判据仅 1 条通过：
  1. 逐 seed 严格改进 `pellets_per_episode ↑`：C 只在 **1/3** seeds 高于 A（要求 3/3），差值为 `[-0.0833, +0.0417, -0.0833]`（seed 118/119/120），`n_seeds_C_strictly_gt_A = 1`；
  2. 配对均值差 `mean[pellets(C) − pellets(A)] ↑ = -0.0417`（要求 `≥ 0.25`）；
  3. 候选均值 `mean[pellets(C)] ↑ = 0.3333`（要求 `≥ 0.75`）；
  4. 候选不劣于 reward-only：`mean[pellets(C)] ↑ = 0.3333 ≥ mean[pellets(B)] ↑ = 0.1944`，**通过**（C 相对 B 在 3/3 seeds 上更高，均值差 `+0.1389`）。
- **本轮未运行正式 seeds 0–9；未调 β、horizon、阈值、采样数或臂定义；未扩批；未新增 SADL 臂。**
- 失败机制见 §4：reward head 在真实 held-out 转移上仅有中等排序信号且回归校准差（`R² ↑` 为 `-0.400 / -0.372 / -0.745`），接入 strict-CEM 后虽然 C 比纯 reward-only B 挽回一部分 pellets（3/3 seeds，均值 `+0.1389 ↑`），但 reward 项使动作分布明显偏向 left/right（B 73.1%、C 62.4% vs A 31.5%，参考比例），平均到 pellet 距离 `mean_distance_px ↓` 在 B/C 上均差于 A，仍未超过已有的 `value_only` 基线；既有诊断（同基础配置 seeds 115–117）的 predictor 失效问题未修复，预测 rollout 上的评分信号不可靠，与“真实转移 precheck 通过但规划不获益”一致。
- 下一项独立预注册动作见 §5：不重试本轮评分组合、不扫 β；转向预测器目标对齐（`pred_target="online_stop_grad"` 对比现有 EMA 目标）并保持 strict `value_only` 评分，在全新 seeds `121–123` 上另行预注册；本轮仅提出，**未实现、未运行**。

**一句话指标：** strict 规划主指标 `pellets_per_episode ↑`：A `0.3750 ± 0.0833` > C `0.3333 ± 0.1102` > B `0.1944 ± 0.0481`；`mean_distance_px ↓`：A `15.4458 ± 0.7591` < C `17.6252 ± 1.0462` < B `17.9336 ± 2.0451`（均值±样本标准差，3 seeds；越小距离越好）。C 未达到预声明主门。

## 1. 本轮改动、代码事实与运行口径

### 1.1 评分与权限实现（commit `f243947`，本轮运行前已提交）

- **评分实现（项目代码事实）：** `tiny_jepa/planning_latent.py::plan_latent_cem`
  - 新增/规范化三臂目标（`gamma=1.0`）：
    - A `value_only`：`Σ_{t=1}^{H} V(z_t)`（`value_score_mode="sum"`，沿用旧 strict V-only 目标）；
    - B `reward_only`：`Σ_{t=0}^{H-1} R(z_t, a_t)`，**修正旧实现 post-action 索引错位**：`t=0` 用 `z_0=enc(frame)`，`t≥1` 用 `z_t=traj[:, t-1]`，与动作 `a_t` 配对作为 reward head 输入（与 `tiny_jepa/train.py` 中 reward head 使用 `[enc(frame_t), one_hot(a_t)]` 的训练口径一致）；
    - C `reward_plus_value`：`Σ_{t=0}^{H-1} R(z_t, a_t) + β·Σ_{t=1}^{H} V(z_t)`，固定 `β=1.0`，`reward_score_mode="sum"`、`value_score_mode="sum"`（报告 §4 的 `value_plus_reward` 同义，本轮按任务命名为 `reward_plus_value`）。
  - `β/horizon/阈值/采样数` 运行后未改动。
- **strict-view 权限（项目代码事实）：** `examples/latent_planning_eval.py::_PlanningModelView`
  - 仅暴露 `encode`、`nets["pred"]`；`allow_reward=True` 时额外暴露 `nets["reward"]`；
  - 访问其他 head（`pellet/agenth/dec/enc` 等）、模型属性（`plan/perceive_pellet/perceive_agent/encode_batch/encode_with_hidden_batch/agent/pellet/world/simulator` 等）抛出 `PermissionError`；`allow_reward=False` 时访问 `nets["reward"]` 也抛出 `PermissionError`。
- **测试（运行前已通过）：**
  - `tests/test_planning_latent.py`：17 passed，包含 pre-action 索引、分数累加与 β=0 等价、非法组合报错、确定性/有限值、旧 `value`/`goal` 默认路径 golden 输出不变、strict-view 权限及三臂可运行；
  - `tests/test_planner_scoring_screen.py`：15 passed，包含阈值常量、36 项历史哈希守卫、corr/AUC 辅助、G_pre 3/3 严格门槛、运行时权限自检、reward precheck、`_decide` 的 GO / G_pre 失败跳过规划 / G_main 四条子判据逐项失败 / G0 各类失败、`_plan_metrics_finite`、JSON 清洗、拒绝错误 seeds/覆盖与受保护历史文件。
  - 运行前相关测试合并执行：`tests/test_planner_scoring_screen.py tests/test_planning_latent.py tests/test_sadl_bottleneck_diag.py tests/test_sadl_v2.py` → **75 passed**。

### 1.2 固定实验口径（与协议逐项一致，未调参）

- 基础模型：`train_on_data(..., pred_residual=True, rollout_steps=4)`；`steps=600, batch=128, lr=3e-4, sigreg_m=128`；训练数据 `collect_episodes(64, 32, seed=12345)`；held-out `collect_episodes(16, 32, seed=54321)`；无 SADL/action_swap；每个模型参数数 `219461`。
- 价值头：`build_latent_value(model, train_data, sigma=8.0, n_imagined=4000, max_rollout=5, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`；每模型实际 real latents `2112` + imagined latents `3742`；末次训练 MSE ↓：`0.04122 / 0.03818 / 0.03719`（seed 118/119/120）。
- 规划：strict view（`allow_reward=True` 但 A 臂不调用 reward head；B/C 调用修正后的 pre-action reward）；`plan_latent_cem`；`horizon=4, n_samples=64, n_elite=16, n_iters=3, gamma=1.0`；24 episodes × 64 steps，`plan_seed=9000`，决策种子 `_decision_seed(9000, ep, step)`。
- 运行前协议/脚本 sha256 与实际文件核对一致；运行前后历史哈希核对见 §2.1。

## 2. 预声明判据核对（G0 / G_pre / G_main）

### 2.1 G0：完成度、权限、完整性与预算

| 检查项（方向） | 预声明条件 | 实测 | 结果 |
|---|---|---|---|
| 基础模型完成数 | `3/3`，seed 顺序 `[118,119,120]` | `3/3`（参数各 `219461`；训练耗时 `13.232 / 12.111 / 12.476 s`） | 通过 |
| 价值头完成数 | `3/3` | `3/3`（耗时 `0.552 / 0.576 / 0.552 s`） | 通过 |
| 规划 run 完成数 | `9/9`（A/B/C × 3 seeds） | `9/9`；`completion_rate=1.0`；`complete=true` | 通过 |
| 错误 / NaN / 超时 | 无 | 模型 `none=3`、规划 `none=9`；无错误/非有限值；`exceeded=false` | 通过 |
| wall 时间 `↓` | `≤ 900 s` | `58.2564 s`（数据收集 `0.19 s`） | 通过 |
| 36 项冻结历史哈希 | 运行前后全部 unchanged | 运行前 `36/36`、运行后 `36/36` 均 unchanged | 通过 |
| strict-view 权限自检 | 3/3 通过 | 3/3 通过；每模型 18/18 检查为真 | 通过 |
| 协议/脚本 sha256 | 运行前记录并一致 | JSON 记录 `cc97aa54…4e5de` / `d44513e9…846a`，与文件实测一致 | 通过 |
| **G0 总判定** | 全部满足 | 全部满足 | **通过** |

权限自检 18 项覆盖：允许 `encode`、`nets["pred"]`、`nets["reward"]`（`allow_reward=True`）；禁止 `pellet/agenth/dec/enc` 四类 head；禁止 `plan/perceive_pellet/perceive_agent/encode_batch/encode_with_hidden_batch/agent/pellet/world/simulator` 九类属性；`allow_reward=False` 时仍允许 `pred`、禁止 `reward`；全部检查通过。

### 2.2 G_pre：reward head 在 held-out 1024 条真实转移上的前置信号（规划前）

输入为 pre-action `[enc(frame_t), one_hot(a_t)]`，目标为真实 `shaped` reward；抽样 `default_rng(777)`，1024 条转移；n_eat=112、n_non_eat=912。

| seed | `corr(R_hat, shaped) ↑` | `AUC ↑`（eat vs non-eat） | `MSE ↓`（参考） | `R² ↑`（参考） | `mean_pred_eat ↑`（参考） | `mean_pred_non_eat ↑`（参考） | 结果 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 118 | `0.3663` | `0.8149` | `0.1247` | `-0.4002` | `0.6433` | `0.2797` | 通过 |
| 119 | `0.4110` | `0.8309` | `0.1222` | `-0.3720` | `0.6624` | `0.2616` | 通过 |
| 120 | `0.2360` | `0.7292` | `0.1554` | `-0.7453` | `0.4977` | `0.2379` | 通过 |
| 门槛 | 有限且 `> 0` | 有限且 `> 0.5` | 仅报告 | 仅报告 | 仅报告 | 仅报告 | 3/3 通过 |

补充：目标 `shaped` 均值（参考）= `0.2281`；预测均值（参考）= `0.3195 / 0.3054 / 0.2663`，整体偏高；`R² ↑` 为负说明 reward head 的回归校准差，仅具中等排序信号（AUC）和正相关（corr）。**G_pre 通过，仅确认奖励头有正向信息，不等于其在 CEM 预测 rollout 上可用。**

### 2.3 G_main：三臂配对主判据（C vs A，B 为对照）

主指标 `pellets_per_episode ↑`（24 episodes 均值），同 seed 同基础模型配对：

| seed | A `value_only` ↑ | B `reward_only` ↑ | C `reward_plus_value` ↑ | `C − A`（↑ 为改进） | `C − B`（↑ 为改进） |
|---:|---:|---:|---:|---:|---:|
| 118 | `0.2917` | `0.1667` | `0.2083` | `-0.0833` | `+0.0417` |
| 119 | `0.3750` | `0.1667` | `0.4167` | `+0.0417` | `+0.2500` |
| 120 | `0.4583` | `0.2500` | `0.3750` | `-0.0833` | `+0.1250` |
| 均值 | `0.3750` | `0.1944` | `0.3333` | `-0.0417` | `+0.1389` |

| G_main 子判据（方向） | 预声明条件 | 实测 | 结果 |
|---|---|---|---|
| 逐 seed 严格改进 `pellets(C) > pellets(A) ↑` | 3/3 seeds 严格 `> 1e-12` | 1/3（仅 seed 119） | **失败** |
| 配对均值差 `mean(C − A) ↑` | `≥ 0.25` | `-0.0417` | **失败** |
| 候选均值 `mean(pellets(C)) ↑` | `≥ 0.75` | `0.3333` | **失败** |
| 候选不劣于 reward-only `mean(C) ≥ mean(B) ↑` | `≥` | `0.3333 ≥ 0.1944`（3/3 seeds C > B） | 通过 |
| **G_main 总判定** | 4/4 满足 | 1/4 满足 | **失败** |

### 2.4 总判定

| 总门 | 结果 |
|---|---|
| G0 | 通过 |
| G_pre | 通过 |
| G_main | 失败 |
| **筛选 verdict** | **`NO_GO`（`status = main_gate_failed`）** |
| 失败门 | `["G_main"]` |
| 正式 seeds 0–9 是否运行 | **否**（`formal_seeds_0_9_run = false`） |
| 事后调参/扩批 | **无**（β/horizon/阈值/臂定义未改） |

`decision.basis` 原文：`G_main failed: candidate reward_plus_value did not satisfy the pre-declared paired improvement/floor/non-inferiority criteria against value_only and reward_only; NO_GO; do not tune and do not expand to formal seeds`。

## 3. 三臂结果、机制证据与成本

### 3.1 主指标与次指标（3 seeds，均值 ± 样本标准差 ddof=1）

| 指标（方向） | A `value_only` | B `reward_only` | C `reward_plus_value` |
|---|---:|---:|---:|
| `pellets_per_episode ↑`（主指标） | **`0.3750 ± 0.0833`** | `0.1944 ± 0.0481` | `0.3333 ± 0.1102` |
| `mean_distance_px ↓`（次指标，越小越好） | **`15.4458 ± 0.7591`** | `17.9336 ± 2.0451` | `17.6252 ± 1.0462` |

逐 seed 的 `mean_distance_px ↓` / `per_episode_pellets` 原始明细：

| seed | A 距离 ↓ | B 距离 ↓ | C 距离 ↓ | A pellets ↑ | B pellets ↑ | C pellets ↑ |
|---:|---:|---:|---:|---:|---:|---:|
| 118 | `16.3186` | `15.7207` | `16.4190` | `0.2917` | `0.1667` | `0.2083` |
| 119 | `15.0791` | `18.3259` | `18.2862` | `0.3750` | `0.1667` | `0.4167` |
| 120 | `14.9397` | `19.7540` | `18.1704` | `0.4583` | `0.2500` | `0.3750` |

补充：C 相对 B 在 3/3 seeds 上主指标更高（`pellets ↑` 差 `+0.0417 / +0.2500 / +0.1250`，均值 `+0.1389`），说明 value 项能部分挽回纯 reward-only 的损失；但 C 相对 A 仅 seed 119 更高，`mean_distance_px ↓` 在 3/3 seeds 都不如 A（均值差 `+2.1794 px`，距离变差），且 C 的 `pellets ↑` 均值 `0.3333` 低于 bootstrap 基线 A 的 `0.3750` 且远低于 `0.75` 下限。

### 3.2 动作分布（参考量，无单一好坏方向；0=stay, 1=up, 2=down, 3=left, 4=right）

| 臂 | action 0 stay | action 1 up | action 2 down | action 3 left | action 4 right | stay 比例（参考） | left+right 比例（参考） |
|---|---:|---:|---:|---:|---:|---:|---:|
| A `value_only` | `0.3963` | `0.1248` | `0.1641` | `0.1376` | `0.1773` | `39.6%` | `31.5%` |
| B `reward_only` | `0.0605` | `0.0985` | `0.1102` | `0.4670` | `0.2637` | `6.1%` | `73.1%` |
| C `reward_plus_value` | `0.1011` | `0.1022` | `0.1727` | `0.4008` | `0.2231` | `10.1%` | `62.4%` |

与 A 相比，B/C 大幅减少 stay、集中在 left/right 动作；该动作分布偏移与同向变差的 `mean_distance_px ↓`（以及奖励项未带来吃 pellet 增益）同时出现，作为机制解释线索，不单独当作因果证明。

### 3.3 成本与预算

| 项目 | 实测（s） | 说明 |
|---|---:|---|
| 数据收集 | `0.19` | train 64×32 + held-out 16×32 |
| 3 个基础模型训练 | `37.819` | `13.232 / 12.111 / 12.476` |
| 3 个价值头 | `1.680` | 每模型 `0.552 / 0.576 / 0.552` |
| 预检+权限自检 | `0.016` | 1024 条 held-out 转移 |
| A 臂规划（3 seeds） | `6.151` | `2.081 / 2.049 / 2.021` |
| B 臂规划（3 seeds） | `4.574` | `1.524 / 1.549 / 1.501` |
| C 臂规划（3 seeds） | `7.792` | `2.598 / 2.678 / 2.517` |
| **wall 总耗时 ↓** | **`58.2564`** | 上限 `900 s`，`exceeded=false`；`3/3` 模型、`9/9` 规划完成 |

预算边界与失败处理（预声明）：`max_seconds=900`；若超限则停止新增 run、标记 `exceeded=true`、不挑选子集，G0 失败；本轮未触发。

### 3.4 原始文件与可追溯性

- `screening.json` 中包含：协议/脚本 sha256、完整配置、环境、每模型（训练/价值头/precheck/权限自检/训练历史摘要）、三臂每 seed 的完整 metrics 与 `per_episode_pellets`、`mean_distance_per_episode`、`action_histogram`、预算计数、36 项历史哈希前后值、`decision`（含 G0/G_pre/G_main 子项与配对数值）。
- `screening.json` 与 `screening.log` 运行后未再修改；本报告 §3 数字均可由这两个文件复核。

## 4. 失败机制分析

**结论：本轮失败发生在“真实转移 precheck 通过但规划不获益”的评分接入环节，直接表现为 reward 项没有把规划主指标抬过已验证的 strict value-only 基线；与既有诊断记录的 predictor 失效叠加一致。** 证据分三层：

1. **G_pre 低门槛信号确实存在，但 reward head 校准差。** 3/3 模型在 held-out 1024 真实转移上 `corr ↑ 0.236–0.411 > 0`、`AUC ↑ 0.729–0.831 > 0.5`；但 `R² ↑` 全为负（`-0.400 / -0.372 / -0.745`）、`MSE ↓ 0.122–0.155`，预测均值 `0.266–0.319` 高于目标均值 `0.228`（参考量）。reward head 能排序 eat 与非 eat，但对 shaped reward 的幅度/偏移估计并不准；把这类分数直接加进 CEM 序列评分，会放大不准确的幅度信号。
2. **reward 评分在规划中的效果是负向的，value 项只能部分对冲。** B `reward_only` 相对 A `value_only` 的 `pellets ↑` 均值从 `0.3750` 降到 `0.1944`（差值 `-0.1806`），`mean_distance_px ↓` 从 `15.4458` 恶化到 `17.9336`（`+2.4878 px`）；动作从 A 的 stay `39.6%` 偏到 B 的 left+right `73.1%`（参考比例）。C `reward_plus_value` 相对 B 在 3/3 seeds 上 `pellets ↑` 提高（均值 `+0.1389`），但相对 A 只有 1/3 seeds 更高、均值低 `0.0417`，且距离在 3/3 seeds 更差（均值 `+2.1794 px`）。因此 C 的主门三条核心判据（3/3 严格、均值差 ≥0.25、均值 ≥0.75）均未通过。
3. **既有诊断的 predictor 失效是未修复的上游背景（本轮按协议未重测该指标）。** 同基础配置的冻结诊断（seeds 115–117）显示：h1 `pred_norm_mse ↓ = 1.0349–1.0720`（>1，差于 copy 基线）、`action_swap_gap_h ↑ = 0.0074–0.0108`（动作区分度弱）、`value_imag1_corr ↑ = 0.4235–0.4328`（低于 copy 基线 `0.4438–0.4797`）、`value_rollout_corr ↑` 随 horizon 衰减至 h8 约 `0`。这些诊断数字**不是本轮 seeds 118–120 的测量**，但说明同一基础配置下奖励/价值评分依赖的预测 rollout latent 本身不可靠；reward head 的真实转移信号不能自动迁移到 CEM 预测状态上。本轮没有运行 predictor 指标，不能把诊断重放值写成当前结果。

**不能由此推出的结论：** 不能证明“β 应调到别的值”或“reward head 容量不足”（本轮未扫 β、未换 reward head 容量），也不能把失败归因于 CEM 算法本身；协议预声明已禁止本轮事后调参。按报告 §4 既有规则：主门失败且 predictor 指标仍差时，下一项应另立预注册的 predictor/representation 动作，不混入当前评分动作。

## 5. 下一项独立预注册动作（提案；本轮未实现、未运行）

> 以下仅在协议 §6/§7 失败分支要求下提出；**本轮不写训练实现、不运行、不占正式 seeds 0–9**。动作实施前须另立独立协议、脚本与测试，并在运行前提交冻结 sha256。

- **动作名称：** 预测器目标对齐 `pred_target="online_stop_grad"`（对照现有 `"ema"` 目标）。
- **依据（代码事实 + 诊断事实）：**
  - 代码事实：`tiny_jepa/train.py` 当前单步与 rollout 分支的预测 MSE 目标均为 `self.enc_tgt`（EMA 目标编码器，`ema=0.99`，`_sync_target` 每步软更新）；而 `examples/latent_planning_eval.py` / `examples/sadl_bottleneck_diag.py` 在评估 predictor 与规划时使用在线 `model.encode` 得到的 `z_true_future` 作为参照。训练目标（滞后 EMA 坐标）与评估/规划目标（在线编码坐标）可能不一致。
  - 诊断事实（seeds 115–117，同 base config；非本轮新测）：h1 `pred_norm_mse ↓ > 1`、预测残差幅度约真实一半（`delta_rms_pred` `0.214–0.238` vs `delta_rms_true` `0.443–0.471`，参考量）、`delta_cosine ↑ 0.024–0.043`，且 `value_imag1_corr ↑` 低于 copy 基线。
  - 已失败路线不重复：v7 `pred_action_swap`（InfoNCE）与 SADL@residual 已 `NO_GO`；v5/v6 inverse-dynamics action_aux 已 `NO_GO`；本轮 `reward_plus_value` 评分已 `NO_GO`。本动作只改预测目标的坐标对齐，不新增参数、不新增 head、不加 SADL、不加 action_swap。
- **代码改动边界（下一轮实现时）：**
  - 在 `_Trainer` / `_run_training` / `train_on_data` / `train_on_env` 增加 opt-in `pred_target="ema"` 默认（保持旧路径逐位不变），候选 `pred_target="online_stop_grad"`：单步和 rollout 分支用在线编码器 `m.nets["enc"].forward(to_patches(target_frames))` 的值作为停止梯度目标（不反传到目标侧；模型参数/checkpoint 键不变）；先做有限差分/梯度校验与默认路径 golden 测试，再训练。
- **建议筛选设计（另行预注册后执行，本轮不运行）：**
  - 新 seeds：`121,122,123`（继续避开已用筛选 seeds 100–120、诊断 115–117 与正式 `0–9`；正式 `0–9` 保留，不在筛选轮运行）。
  - 两臂配对（同 seed、同训练数据/预算）：
    - A `rollout`：`{"pred_residual": true, "rollout_steps": 4}`（EMA 目标，现有基线）；
    - B `rollout_online_target`：同 A + `pred_target="online_stop_grad"`。
  - 评分冻结为本轮筛选的 strict `value_only`（只使用 `encode + nets["pred"]`，价值头同配置），不接入 reward 项，避免与本轮失败动作混淆；规划 24 episodes × 64 steps、`plan_seed=9000`、同一决策种子与预算口径；`max_seconds=900`（3 seeds × 2 臂预计 < 120 s）。
  - 辅助评估（不替代主判据）：held-out 1024 转移 `pred_norm_mse ↓`、`action_swap_gap ↑`、`action_explained_latent_variance_fraction ↑`、`value_imag1_corr ↑`、`value_real_next_corr ↑`，以及规划 `pellets_per_episode ↑`、`mean_distance_px ↓`、动作直方图。
  - 建议预注册判据（**仅为提案，须在下一份独立协议中运行前冻结；本轮未固化/未执行**）：
    - G0：6/6 模型/规划完成、无错误/NaN/超时、历史哈希与 strict-view 权限通过、协议/脚本 sha256 记录；
    - G_pred（规划前置门）：3/3 seeds 上 B 相对 A `pred_norm_mse ↓` 严格下降且配对均值改善 `≥ 0.05`，同时 `action_swap_gap ↑` 3/3 严格上升且 B 均值 `≥ 0.02`（沿用 v7 基于 v6 数据标定的绝对 gap 门槛）；若 G_pred 失败则 `NO_GO`，不运行规划对照；
    - G_plan（主门）：3/3 seeds `pellets(B) > pellets(A) ↑`、配对均值差 `≥ 0.25`、`mean(pellets(B)) ↑ ≥ 0.75`；全部通过才可进入正式 10-seed 预注册提案，且仍需 @小秘 核验，不自动运行正式 seeds 0–9。
  - 失败分支：任一门失败即 `NO_GO`，不扫 `pred_target` 以外超参、不修改阈值、不扩正式 seeds。

## 6. 复现命令与测试

筛选运行命令（实际执行时工作目录为仓库根，协议与脚本已在运行前提交）：

```bash
/c/ProgramData/miniforge3/python examples/planner_scoring_screen.py \
  --out experiments/planner_scoring_screen/screening.json \
  2>&1 | tee experiments/planner_scoring_screen/screening.log
```

测试命令与结果（本轮）：

```bash
/c/ProgramData/miniforge3/python -m pytest tests/test_planner_scoring_screen.py -q
/c/ProgramData/miniforge3/python -m pytest tests/test_planning_latent.py -q
/c/ProgramData/miniforge3/python -m pytest tests/test_planner_scoring_screen.py \
  tests/test_planning_latent.py tests/test_sadl_bottleneck_diag.py \
  tests/test_sadl_v2.py -q
# 75 passed（运行前阶段；最终全量相关测试见交付汇报）
```

历史完整性：`screening.json` 的 `integrity.historical_hashes_before/after` 均含 36 项，`unchanged=true` 36/36；运行前后本报告未触碰任何冻结历史文件。

## 7. 已做 / 未验证（Done / Unverified）

**Done（本轮已核验）：**

- 实现并提交三臂 strict-CEM 评分（`value_only`、修正 pre-action 索引的 `reward_only`、`reward_plus_value` β=1.0）与 strict-view `nets["reward"]` 权限；旧 value/goal 默认路径 golden 不变。
- 运行前提交协议、筛选脚本与测试（commit `85fb5c7`）；运行 seeds 118–120 一次并保存原始 `screening.json` / `screening.log`。
- G0、G_pre 通过，G_main 失败，判定 `NO_GO`；未运行正式 seeds 0–9，未调参/扩批。
- 36 项冻结历史文件的 sha256 运行前后全部未变。

**Unverified / 未做（明确边界）：**

- 未运行正式 seeds 0–9；无正式 10-seed 成绩。
- 未在本轮 seeds 118–120 上重测 predictor 几何指标/action_swap 指标；§4 中的 predictor 数值引用自既有诊断（seeds 115–117），仅作上游背景，不是本轮新测量。
- 未实现、未运行 §5 的 `pred_target="online_stop_grad"` 动作；该动作的阈值/实现/测试需下一轮独立预注册后执行。
- 未验证 reward head 校准改善或 β 其他取值（按预声明禁止事后调 β）；本轮结论不外推到 SADL 效果或正式任务下限。
