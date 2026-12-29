# 冻结 v2 三臂对比与固定测试用例效果图（baseline / residual / sadl_residual）

- 日期：2026-12-29（Asia/Shanghai）
- 只读输入：`experiments/sadl_trial_v2/results.json`（冻结 v2 正式 10-seed 结果，30 runs）
- 冻结结果 sha256：`b0b1a20e28eb9baf2311cd2fa32538cfb966fb7d88d90bd9e80f305364cbcb05`
- 冻结 v2 判定：**`ARCHITECTURE_ONLY`（未改动）**
- 本目录：`experiments/baseline_residual_sadl_visualization/`
- 复现命令：
  ```bash
  PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
    experiments/baseline_residual_sadl_visualization/make_figures.py
  ```
- 说明：本目录只做**只读结果汇总与可视化**；没有重训 seeds 0–9 的正式 10-seed，也没有修改任何冻结 JSON、报告或旧 verdict。图中所有 10-seed 数值直接来自冻结 `results.json`；只有固定测试用例（seed 0 / episode 0 / plan_seed 9000）的三条轨迹按冻结配置重新训练并核验。

## 1. 三臂正式 10-seed 对比结果

### 1.1 三项核心指标均值 ± 样本标准差（n=10 seeds，seeds 0–9）

| 指标（方向） | baseline | residual | sadl_residual |
|---|---:|---:|---:|
| `pred_norm_mse ↓` | 1.1119 ± 0.0473 | 1.0220 ± 0.0250 | 1.0266 ± 0.0266 |
| `latent_value_cem_pellets_per_episode ↑` | 0.3958 ± 0.1062 | 0.4375 ± 0.2267 | 0.4875 ± 0.1390 |
| `latent_value_cem_mean_distance_px ↓` | 15.9001 ± 1.1228 | 16.0143 ± 1.4815 | 15.5093 ± 1.1136 |

读表：
- 规划主指标 `latent_value_cem_pellets_per_episode ↑`：`sadl_residual` 均值最高（0.4875），`residual` 次之（0.4375），`baseline` 最低（0.3958）；但三臂均值均低于 v2 旧的 0.75 下限。
- 预测主指标 `pred_norm_mse ↓`：`residual`（1.0220）与 `sadl_residual`（1.0266）均优于 `baseline`（1.1119），其中 `residual` 略低于 `sadl_residual`。
- `latent_value_cem_mean_distance_px ↓`：`sadl_residual`（15.5093）低于 `baseline`（15.9001）和 `residual`（16.0143）；`residual` 略高于 `baseline`。该指标仅作规划诊断。
- 以上不改变冻结 v2 预注册结论 `ARCHITECTURE_ONLY`。

### 1.2 逐对比较：改善方向差（正数 = 后者更好）

定义：`改善方向差 = +（second − first）` 对越大越好的指标，`−（second − first）` 对越小越好的指标；`改善 seeds` 以逐 seed 差 > `1e-12` 计为改善。原始差 `second − first` 同时列在括号中。

| 指标（方向） | residual − baseline（原始差；改善方向差；改善/Worse/Tie seeds） | sadl_residual − baseline（原始差；改善方向差；改善/Worse/Tie seeds） | sadl_residual − residual（原始差；改善方向差；改善/Worse/Tie seeds） |
|---|---:|---:|---:|
| `latent_value_cem_pellets_per_episode ↑` | +0.041667；**+0.041667**；6/4/0 | +0.091667；**+0.091667**；7/3/0 | +0.050000；**+0.050000**；6/4/0 |
| `pred_norm_mse ↓` | −0.089895；**+0.089895**；10/0/0 | −0.085267；**+0.085267**；10/0/0 | +0.004627；**−0.004627**；4/6/0 |
| `latent_value_cem_mean_distance_px ↓` | +0.114271；**−0.114271**；4/6/0 | −0.390812；**+0.390812**；7/3/0 | −0.505082；**+0.505082**；8/2/0 |

### 1.3 可选诊断指标（不参与判定）

| 诊断指标（方向） | baseline | residual | sadl_residual | residual−baseline 改善方向差 | sadl_residual−baseline 改善方向差 | sadl_residual−residual 改善方向差 |
|---|---:|---:|---:|---:|---:|---:|
| `value_imag1_corr ↑` | 0.2590 ± 0.1027 | 0.3693 ± 0.0393 | 0.3842 ± 0.0388 | +0.1103（9/1/0） | +0.1253（9/1/0） | +0.0150（6/4/0） |
| `pred_h_effective_rank ↑` | 2.8809 ± 0.9293 | 2.3820 ± 0.9309 | 9.8814 ± 2.7835 | −0.4989（1/9/0） | +7.0005（10/0/0） | +7.4994（10/0/0） |

括号内为 `改善/Worse/Tie seeds`。这些量只作诊断；表示健康/有效秩变化不能替代最终任务效果。

### 1.4 总体效果图

![three_arm_10seed_summary](three_arm_10seed_summary.png)

- 文件：`three_arm_10seed_summary.png`（2959×1081 px）。
- 三个子图依次为 `latent_value_cem_pellets_per_episode ↑`、`pred_norm_mse ↓`、`latent_value_cem_mean_distance_px ↓`。
- 柱高 = 10-seed 均值，误差条 = ±1 样本标准差（ddof=1，n=10），空心圆点 = 各 seed 原始值；颜色固定：baseline 蓝色 `#0072B2`、residual 橙色 `#E69F00`、sadl_residual 绿色 `#009E73`。
- 所有数值直接从冻结 `results.json` 读取；重算的 summary 与冻结 summary 的最大绝对差为 `0.0`。

## 2. 固定测试用例：seed 0 / episode 0 / plan_seed 9000 三臂轨迹

![seed0_episode0_trajectories](seed0_episode0_trajectories.png)

- 文件：`seed0_episode0_trajectories.png`（2950×1863 px）。
- 固定选择 **seed 0 / episode 0 / plan_seed 9000**，不挑最优案例；三臂使用完全相同的初始世界（同一 `OrbyWorld(seed=9000)`，agent、pellet、distractor balls/velocity 完全相同，`initial_state_identical_across_arms=true`）。
- 上排三联：每条 64 步移动轨迹，坐标为 32×32 canvas（y 向下）。★ = agent 起点，■ = 第 64 步终点，黄色圆 = pellet 位置（初始/重生），红色 X = 被吃掉的 pellet（本 episode 无），灰色虚线圆 = 吃 pellet 半径 4.5 px；标题写该臂 `pellets/episode ↑`。
- 下排：三条 0–64 步累计 pellets 曲线。
- **如实说明**：冻结 seed 0 / episode 0 中，三臂均未吃到 pellet（`pellets/episode ↑ = 0.000`，被吃掉的 pellet 数为 0），因此三条累计曲线在 0 处重叠。轨迹形态和到 pellet 的距离不同：ep0 平均距离 baseline 15.46 px ↓、residual 23.75 px ↓、sadl_residual 10.78 px ↓；ep0 最近距离分别约 10.78、20.26、6.35 px（均大于 4.5 px 吃半径）。这是固定单个 episode 的原始轨迹，不是 cherry-pick，也不用于单独宣称规划效果。

### 2.1 与冻结 v2 结果的一致性核验（seed 0 全量重训 + 24 episodes）

每臂按冻结 v2 配置重新训练 seed 0：`steps=600, batch=128, lr=3e-4, sigreg_m=128, rollout_steps=0`，相同 train/heldout 数据（seed 12345 / 54321），相同 value head（`sigma=8.0, n_imagined=4000, steps=1500, hidden=64, lr=1e-3, seed=0`），strict `_PlanningModelView(allow_reward=False)` + `plan_latent_cem(horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode='sum', gamma=1.0)`，完整跑 24 episodes × 64 步（不只是 ep0）。所有对比差值如下（reproduced − frozen，绝对值）：

| 臂 | `pred_norm_mse ↓` | `pellets/episode ↑`（24 ep 均值） | `mean_distance_px ↓`（24 ep 均值） | ep0 `pellets/episode ↑` | ep0 `mean_distance_px ↓` | 最大绝对差（全部核验项） |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 1.146358926487391（差 0.0） | 0.3333333333333333（差 0.0） | 15.309923023418293（差 0.0） | 0.0（差 0.0） | 15.45998438937071（差 0.0） | **0.0** |
| residual | 1.0330227147794606（差 0.0） | 0.375（差 0.0） | 16.67096828106541（差 0.0） | 0.0（差 0.0） | 23.74740615569751（差 0.0） | **0.0** |
| sadl_residual | 1.0733935426157826（差 0.0） | 0.5833333333333334（差 0.0） | 14.859056692484744（差 0.0） | 0.0（差 0.0） | 10.782488783296072（差 0.0） | **0.0** |

补充核验（三臂均精确一致，差 0.0）：`per_episode_pellets` 24 项数组最大差 0.0；`mean_distance_per_episode` 最大差 0.0；`action_histogram` 最大差 0.0；value head `final_mse` 差 0.0。核验文件为 `seed0_episode0_trajectories.json` 中每臂的 `verification_against_frozen_seed0`（`all_match=true`）。

### 2.2 10-seed 数值与冻结文件一致性

- `summary_recompute_check.max_abs_diff_vs_frozen_summary = 0.0`（三臂 × 5 个指标：core 3 项 + optional 2 项）。
- `pairwise_vs_frozen_paired_tests_check`：与冻结 `paired_tests` 中可对照的 6 组改善方向差/改善 seeds 全部匹配，`max_abs_diff = 2.33e-16`（仅浮点求和舍入，`all_match=true`）。
- 冻结 `experiments/sadl_trial_v2/results.json` 的 sha256 在运行前后均为 `b0b1a20e…cbcb05`，未被修改。

## 3. 文件清单

| 文件 | 内容 |
|---|---|
| `make_figures.py` | 可视化脚本：只读冻结 JSON 生成表格/总览图；按冻结配置复现 seed 0 并生成 ep0 轨迹及核验记录 |
| `summary_table.csv` | 三臂 10-seed 核心指标 + 可选诊断指标 mean/std/n |
| `pairwise_differences.csv` | 三组两两比较的原始差、改善方向差、逐 seed 改善/Worse/Tie 计数 |
| `per_seed_metrics.csv` | 三臂 × 10 seeds 逐 seed 核心/诊断指标及 seed 0 ep0 指标（30 行） |
| `visualization_data.json` | 10-seed 汇总、两两比较、指标方向、冻结来源与一致性检查 |
| `seed0_episode0_trajectories.json` | 三臂 ep0 轨迹、动作、累计 pellets、pellet 位置、初始状态与冻结一致性核验 |
| `seed0_trajectory_points.csv` | 三臂 65 个轨迹点（step 0–64）的长表数据 |
| `three_arm_10seed_summary.png` | 10-seed 均值 ± 误差条三联总览图 |
| `seed0_episode0_trajectories.png` | seed 0 / episode 0 三联轨迹 + 下方累计 pellets 曲线 |
| `report.md` | 本说明 |

脚本运行环境：Python 3.12 / NumPy / matplotlib（仅可视化脚本使用 matplotlib；tiny-jepa 核心库未改动、保持零依赖）。完整复现运行耗时约 45–60 s（3 臂 seed 0 各训练一次）；`--skip-reproduce` 只重建 10-seed 表格/总览图和已有轨迹 JSON 的图，不重新训练。

## 4. 边界与未验证项

- **范围**：10-seed 表格与总体图是冻结 v2 正式结果的只读可视化；本目录不替代、不修改 v2 预注册判定（仍为 `ARCHITECTURE_ONLY`）。
- **重训核验范围**：只对 seed 0 的 3 个臂进行了重训复现（训练、value head、诊断、24-episode planning 均与冻结 seed 0 逐项精确一致）；seeds 1–9 未重训，直接读取冻结 JSON。
- **测试用例局限性**：固定 seed 0 / episode 0 三臂均 0 个 pellet 被吃，累计 pellets 曲线平在 0；因此该图只展示固定案例的三条实际轨迹与距离差异，不能单独作为规划优劣的统计依据；规划主指标以 10-seed 汇总图和表格为准。
- **未做**：没有新增 seed、没有新训练配置、没有修改 SADL 损失/接入位置、没有对冻结结果重算 verdict；单 seed/单 episode 轨迹也不用于显著性声明。
