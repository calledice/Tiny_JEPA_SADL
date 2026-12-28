# 规划/价值头/预测器瓶颈分解诊断协议（运行前写定）

- 写定时间（UTC）：2026-12-28T11:03:27Z
- 代码基线：`feature/sadl`，commit `a049e575384d0d3a6ee19927c042b63b5224fd98`（`HISTORY_KEYS` 记录缺口修复：`action_swap`、`action_swap_acc` 已加入汇总白名单并补测试；不修改任何冻结历史结果）
- 诊断脚本：`examples/sadl_bottleneck_diag.py`（sha256 `10075261d6f9b69f6aed12b01d35f211749c4ceca398a2095bc25425690b91a5`）
- 测试：`tests/test_sadl_bottleneck_diag.py`
- 原始诊断结果：`experiments/sadl_bottleneck_diag/diagnostics.json`
- 原始诊断日志：`experiments/sadl_bottleneck_diag/diagnostics.log`
- 报告：`experiments/sadl_bottleneck_diag/report.md`
- 本文件在运行任何诊断 seed（115–117 重放）之前写定并提交；运行后不得修改诊断定义、对照口径或解释规则。脚本在结果 JSON 中记录本文件 sha256 与自身 sha256。

## 0. 定位与边界

v7 筛选（seeds 115–117，`experiments/sadl_trial_v7/`）已核验为 **`NO_GO`**：仅 G0 通过，`G_swap`、`G1-P`、`G1-Q`、`G2-a`、`G2-b` 均失败。按 v7 协议 §4 预声明的失败分支，**停止在 SADL 接入层继续追加臂/权重/站点，转为定位真正限制规划与价值头的环节**。

本诊断是**对 v7 已冻结配置在既有 seeds 115–117 上的确定性重放与只读分解**：

- **不引入任何新训练变体**；三臂配置、数据、超参、价值头配置、规划预算与 v7 逐项相同。
- **不占用任何新 seed**；不运行正式 seeds `0–9`；不改变既有筛选/正式判据或任务阈值（0.75 下限不动）。
- 诊断结果**不是正式成绩**，不进入任何最终 PASS/FAIL 判定，不用于替代或改写 v7 的 `NO_GO`。
- 所有使用模拟器状态/真实下一帧的对照（oracle/greedy）都明确标为**诊断上限**，使用模拟器状态捷径，**不是可部署的 latent 规划器**。
- 历史缺口说明：v7 因 `HISTORY_KEYS` 缺少 `action_swap`/`action_swap_acc` 导致 `screening.json` 的 `train_history_summary` 未落盘这两项（仅日志有末步值）。该缺口已在 `a049e57` 修复，后续训练会落盘；**已冻结的 `experiments/sadl_trial_v7/screening.json` 不改写（sha256 保持 `458e66552cef7c2292d5d2c8b17ed7d5257e5d3d023c0252d1815c358e5c2c9f`），旧 v7 结果不追溯重算**。

## 1. 固定配置（与 v7 筛选逐项相同，不调参）

三臂（顺序固定，均以 v7 冻结定义重训）：

| 臂名 | `train_on_data` 参数 |
|---|---|
| `rollout`（A） | `{"pred_residual": true, "rollout_steps": 4}` |
| `rollout_action_swap`（B） | `{"pred_residual": true, "rollout_steps": 4, "pred_action_swap": true, "action_swap_weight": 0.1, "action_swap_tau": 1.0}` |
| `rollout_action_swap_sadl_residual`（C） | `{"pred_residual": true, "rollout_steps": 4, "pred_action_swap": true, "action_swap_weight": 0.1, "action_swap_tau": 1.0, "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}` |

- 训练：`steps=600, batch=128, lr=3e-4, sigreg_m=128, log_every=0`；数据 `collect_episodes(64, 32, seed=12345)`；held-out `collect_episodes(16, 32, seed=54321)`；seeds `115, 116, 117`（与 v7 相同，配对）。
- 价值头：`build_latent_value(model, train_data, sigma=8.0, n_imagined=4000, max_rollout=5, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`。
- 规划：`plan_latent_cem` strict view（仅 `encode` + `nets["pred"]`，`allow_reward=False`），`horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`；24 episodes × 64 steps，`plan_seed=9000`，决策种子 `_decision_seed(9000, ep, step) = (9000*100003 + ep*1009 + step) % (2^31−1)`。
- 资源上界：`max_seconds=1800`（9 个 run；预计 6–12 分钟）。超时则跳过后续 run 并记录 `budget_exceeded`，不删除已完成 run、不挑选子集。
- 诊断只读：不写回、不修改 v7 目录任何文件；`HISTORICAL_HASHES`（v7 的 23 项历史文件 + 7 项 v7 产物 = 30 项）在运行前后各校验一次 sha256。

## 2. 诊断内容与精确定义

除非特别说明，held-out 抽样均为与 `latent_geometry_diagnostics` 相同的固定抽取：`rng = default_rng(777)`，先 `ep_idx = rng.integers(16, size=1024)`，再 `t_idx = rng.integers(32, size=1024)`；`nearness(p, a; sigma=8) = exp(−||p−a||²/(2σ²))`。`pred_norm_mse = pred_mse / copy_mse`。

### 2.1 价值头质量与信息可用性（`value_diagnostics`）

在这 1024 条 held-out transitions 上比较以下 4 组 `(分数 v, 目标 y)`，每组报告 Pearson 相关、Spearman 相关、R²（`1 − MSE/Var(y)`）、MSE、OLS 校准斜率与截距（`y ~ v`）、预测均值与目标均值：

| 名称 | 输入 latent | 目标 y |
|---|---|---|
| `value_real_current` | `z_t = enc(ft)` | `y_t`（当前 nearness） |
| `value_real_next` | `z_{t+1} = enc(fn)`（真实 next latent） | `y_{t+1}` |
| `value_imag1` | `pred(z_t, one_hot(a_t))`（1 步想象 latent） | `y_{t+1}` |
| `value_copy` | `z_t` | `y_{t+1}` |

排序质量（对 `value_real_next` 与 `value_imag1`）：`pairwise_acc` = 所有满足 `y_i − y_j > 0.1` 的样本对中 `v_i > v_j` 的比例；`top1of5_random_groups_acc` = 将这 1024 条抽样按连续 5 条随机分为一组（组内为不同状态的随机过渡，**不是同一状态的 5 个候选动作**），组内 V 最大者命中真实 y 最大者的比例（随机参考 0.2）。

诊断探针（**仅诊断，不参与规划、不进入任何后续训练/判据**）：
- `probe_linear`：岭回归 `z → y`（λ=1e-2，偏置不正则化），仅用训练集真实 latent 训练，在 held-out 上分别评估 `z_{t+1}` 与 `z_pred`；
- `probe_mlp_strong_real`：`LatentValue(latent_dim, hidden=128, seed=0).fit(..., steps=4000, batch=128, lr=1e-3, seed=0)`，仅用训练集真实 latent 训练；
- `probe_mlp_strong_mixed`：同结构/同训练步数，但用与 `build_latent_value` 完全相同的真实 latent + 4000 条 imagined latent（`rng(5)`, `max_rollout=5` 混合）训练；
- 每组探针在 `z_{t+1}` 与 `z_pred` 上报告 corr/Spearman/R²；记录两个强探针末步训练 MSE、混合训练 imagined 条数、以及原价值头末步训练 MSE（`value_head.train_loss[-1]`，仅参考，是最后一个 minibatch 的 MSE）。

目的：区分“价值头本身拟合不足/容量不足”与“编码器 latent 中 nearness 信息不足或目标抖动”。

### 2.2 预测器相对 copy 基线的误差累积（`horizon_diagnostics`）

对每个 `k ∈ {1, 2, 4, 8}`，使用 held-out 全部有效转移 `t = 0..T−k`（E=16, T=32，N=16·(33−k)）：

- 从 `z_t` 用真实动作序列 `a_t..a_{t+k−1}` 滚 predictor k 步得 `z_roll`；`z_true_future = enc(frame_{t+k})`（在线编码器）；`y_future = nearness_{t+k}`。
- 报告：`pred_mse`、`copy_mse`（`z_t` 对 `z_true_future` 的 MSE）、`pred_norm_mse = pred_mse/copy_mse ↓`、`delta_rms_true/pred`、`delta_cosine`；
- 动作反事实首步 gap：保留真实后续动作 `a_{t+1}..a_{t+k−1}`，把首步动作替换为其余 4 个动作各滚一次，`action_swap_gap_h = mean_b [mean_{a'≠a_t} err(b,a') − err(b,a_t)]`（正值表示首步动作预测有区分度）；
- 价值头排序：`value_rollout_*` = `V(z_roll)` vs `y_future` 的 corr/Spearman/R²；`value_real_future_*` = `V(z_true_future)` vs `y_future`；`value_copy_*` = `V(z_t)` vs `y_future`。

目的：预测误差是否随 horizon 快速累积到不比 copy 好；动作条件化是否在更长 horizon 上消失；价值头在多步 rollout latent 上是否失效。

### 2.3 CEM 上限对照（同样规划预算；`planning_controls`）

在每个 arm × seed 模型上，用**完全相同的规划预算/采样/决策种子**（见 §1）运行以下 6 种规划器，报告 `pellets_per_episode ↑`、`mean_distance_px ↓`、逐 episode 与动作直方图：

1. `learned_value_cem`：严格 latent 规划器（`plan_latent_cem` + strict view + 学习价值头），即 v7 重放；**诊断中的对照基线**。
2. `true_dyn_true_nearness_cem`（oracle）：真动力学 + 真 nearness 评分 `Σ_t nearness(agent_t, pellet_t; σ=8)`，CEM 采样/更新与 `plan_latent_cem` 逐行一致（相同 logits 初始化、softmax、`rng.random((K,H,1))`、elite top-16、Laplace 平滑 `log((counts+1)/(n_elite+5))`）。
3. `true_dyn_true_reward_cem`（oracle）：真动力学 + 真吃 pellet 奖励 `Σ_t eaten_t`。
4. `true_dyn_learned_value_cem`（oracle）：真动力学渲染候选下一帧（agent/pellet 候选 + 共享球轨迹），经**在线编码器**编码后由**学习价值头**打分求和；不使用 predictor。
5. `true_1step_nearness_greedy`（oracle）：5 个动作中取真实 1 步 nearness 最大者。
6. `true_1step_reward_greedy`（oracle）：若存在动作 1 步内吃到 pellet，则在能吃的动作中取 nearness 最大者；否则取 nearness 最大者。

**真动力学诊断模拟器定义**（`_simulate_candidates`，仅用于上述 oracle/greedy 与 §2.4 的 h4 反事实）：
- agent 每步按动作移动 2px（0=stay, 1=up, 2=down, 3=left, 4=right），截断到 `[2.5, 29.5]`；动作后若 `||agent − pellet|| < 4.5` 则吃中，`reward=1`，pellet 重采样：`uniform[4, 28]^2`，拒绝若到 agent 距离 `≤ 6.0`，最多 20 次，若 20 次均不满足取第 20 次抽样（与 `OrbyWorld._respawn_pellet` 规则一致）。
- 重采样随机流与执行中的 world rng 独立：CEM 每次决策用 `default_rng((decision_seed + 424242) % (2^31−1))`；h4 反事实用 `default_rng((decision_seed + 999983) % (2^31−1))`。每个吃中的候选在候选索引顺序下消耗一个固定 `(20, 2)` 抽样块（因此与 `OrbyWorld.rng` 的消耗顺序不同；仅影响重采样后的 pellet 位置，不影响 agent 移动、吃中判定与 reward）。oracle 的分数期望/重采样流不用于部署，仅作诊断上限。
- 球轨迹 `_advance_balls` 复现 `OrbyWorld` 的漂移/反弹（与动作无关，所有候选共享）；`_render_batch` 用 float32 原地 blob 计算并与 `OrbyWorld.render` 对齐（随机状态实测最大绝对误差 ~1.8e-5；测试锁定 `< 1e-4`）。
- 1 步 greedy 对照使用同一 `+424242` 重采样流（仅当该动作吃中时需要）。

参考锚点（不参与判据）：固定随机策略 0.375 pellets/episode；v7 三臂严格规划均值 A 0.5139、B 0.5833、C 0.3194；冻结 baseline `legacy_greedy` 6.32 pellets/episode（`experiments/latent_planning/results.json`，使用 env.agent 捷径，仅作为参考上限/任务可解性证据）。

### 2.4 规划失败分解（严格规划器逐决策；`decision_decomposition`）

独立重跑严格 latent 规划器（24 episodes × 64 steps = 1536 决策，seeds 与 §1 相同，strict view），在每个决策的真实 world 状态上：

- `z_t = enc(frame)`；真实 `y_t = nearness(agent_t, pellet_t)`。
- 克隆当前 world（含其 rng 状态，`_clone_world`）对 5 个动作各执行一步：得到真实下一帧、真实奖励 `r(a) ∈ {0,1}`、真实下一 nearness `y_next(a)`；`Z_next_real(a) = enc(真实下一帧)`；
- `v_true(a) = V(Z_next_real(a))`；`Z_pred(a) = pred(z_t, one_hot(a))`；`v_pred(a) = V(Z_pred(a))`；
- `star = argmax_a y_next(a)`；`chosen = planner action`。

记录（1536 决策上的平均/比例）：
- 奖励相关：`planner_reward_rate`（选中动作真实吃中率）、`oracle_any_reward_rate`（5 个动作中存在吃中动作的决策比例，任务机会率）、`chosen_reward_when_any_rate`（有机会时选中吃中动作的比例）。
- nearness 相关：`nearness_gain_chosen`、`nearness_gain_best_action`、`nearness_regret_1step = y_next(star) − y_next(chosen)`、`nearness_regret_random_expectation = y_next(star) − mean_a y_next(a)`、`true_nearness_range_5actions`（5 动作 nearness 极差均值；接近 0 表示一步 nearness 几乎不区分动作）。
- 排序归因：`argmax_agreement_chosen_vs_star`、`argmax_agreement_vtrue_vs_star`（价值头在真实 next latent 上是否排对）、`argmax_agreement_vpred_vs_vtrue`（预测误差/价值头在预测 latent 上是否保留排序）、`argmax_agreement_vpred_vs_star`、`argmax_agreement_chosen_vs_vpred`（CEM 选择是否跟随 V(pred) argmax）；`value_true_range_5actions`、`value_pred_range_5actions`（价值头 5 动作分差均值）。
- 预测误差：`pred_next_mse_env`、`copy_next_mse_env`、`pred_next_norm_mse_env`（实际规划状态分布上，非 held-out 固定集）；`planner_first_iter_score_std`（CEM 首轮候选分数标准差，判断评分是否有区分度/搜索是否有信号）。
- Horizon-4 后缀反事实：固定规划器 `best_seq[1:]`，对首步动作 `a ∈ 0..4` 组成 `[a] + best_seq[1:]`，用真动力学模拟（`+999983` 重采样流）计算 4 步真实 nearness 之和与真实奖励之和。记录：`h4_chosen_true_nearness_sum`、`h4_best_first_action_nearness_sum`、`h4_first_action_regret = best − chosen`、`h4_first_action_oracle_agreement`（chosen 是否等于 5 个首步中真实 4 步 nearness 和最大的动作）、`h4_predicted_score_mean`（规划器 best_score，即预测 V 和）、`h4_predicted_minus_true_nearness_sum`（预测分数 − 选中序列真实 nearness 和）、`h4_chosen_true_reward_sum`。
- 规划重放一致性：本函数内严格规划器 `pellets_per_episode` 与 §2.3 `learned_value_cem` / v7 重放值的绝对差记录为 `decomp_planning_pellets_diff`（预期 0）。

注意：h4 的 nearness 和是诊断目标，不是吃 pellet 奖励；吃中后 pellet 重采样会使该步 nearness 降低。

### 2.5 重放真实性校验（`replay_checks`）

每个 arm × seed 重训模型后，与冻结的 `experiments/sadl_trial_v7/screening.json` 对照（只读）：

1. 训练末步 loss 绝对差：`|hist[-1]["loss"] − v7_run["train_history_summary"]["loss"]["last"]|`（预期 0）；
2. 6 个 held-out 几何/价值指标绝对差（`pred_mse_1step`、`copy_latent_mse_1step`、`value_real_corr`、`value_imag1_corr`、`action_explained_latent_variance_fraction`、`predictor_action_to_state_variance_ratio`）（预期 0）；
3. 严格 latent 规划 `pellets_per_episode` 绝对差与 24 维逐 episode `per_episode_pellets` 完全相等（预期均为 0/true）。

若任一校验不符，如实记录数值，不修改冻结文件，不把该 run 当成已核验重放；报告需说明影响。

## 3. 记录项与输出

- 结果 JSON：`experiment`、`diagnostic_only: true`、`note`（明确表明重放/非正式结果/oracle 非可部署）、`protocol_sha256`、`script_sha256`、`config`（臂、数据、价值头、规划、oracle 口径与模拟器语义）、`environment`（Python/NumPy/平台/git commit）、`integrity.historical_hashes`（30 项 expected/actual/unchanged）与运行后 `historical_hashes_unchanged_after_run`、`replay_checks`、`budget`（planned=9、completed、failure_counts、wall_seconds、exceeded、complete）、`arms[arm]`（label、config、逐 seed runs、`summary` 数值均值/样本标准差 ddof=1、`cost_summary`）。
- 每个 completed run：`seed`、`status`、`failure_class`、`param_count`、各阶段时间（`train_seconds`、`value_head_seconds`、`diagnostics_seconds`、`plan_seconds`、`replay_seconds`、`value_horizon_seconds`、`controls_seconds`、`decomposition_seconds`、`total_seconds`）、`value_head_train`、`replay`、`value_diagnostics`、`horizon_diagnostics`、`planning_controls`（含完整 per-episode 与 action histogram）、`decision_decomposition`、`metrics`（全部标量扁平化，供 summary）、`per_episode_pellets`、`action_histogram`。
- 日志：脚本 stdout 逐 run 打印阶段耗时、重放校验差值、规划 pellets、oracle 对照、价值头相关与 h8 预测归一化误差；保存为 `diagnostics.log`。

## 4. 预先写定的结果归因规则（描述性，不设新 go/no-go 门槛）

以下比较均基于三臂三 seed 的均值与配对 seed 差值，且必须同时参考 §2.5 重放校验是否通过。若某环节证据相互矛盾或效应接近噪声（< seed 间波动），报告为“不确定”，不得强行归因。

1. **预测器瓶颈**（若成立）：`true_dyn_learned_value_cem`（去掉 predictor）显著高于 `learned_value_cem`，且/或 `true_dyn_true_nearness_cem` 显著高于 `learned_value_cem`；同时预测器 `pred_norm_mse` 在各 horizon ≥ ~1 或明显恶化、`action_swap_gap_h` 接近 0、`pred_next_norm_mse_env` 高、`h4_predicted_minus_true_nearness_sum` 大而 `argmax_agreement_vpred_vtrue` 低。
2. **价值头/评分目标瓶颈**（若成立）：`true_dyn_learned_value_cem` 与 `learned_value_cem` 同样低，而 `true_dyn_true_nearness_cem` 或（尤其）`true_dyn_true_reward_cem` / `true_1step_reward_greedy` 明显更高；或价值头在真实 next latent 上 `value_real_next_corr` 明显高于 `value_imag1_corr`，但 `true_dyn_learned_value_cem` 仍显著低于 `true_dyn_true_nearness_cem`/`true_dyn_true_reward_cem`（价值头误差 + nearness 目标与吃 pellet 奖励不一致）；对应 `argmax_agreement_vtrue_vs_star` 低而异构 oracle 高；若 `true_dyn_true_nearness_cem` 明显低于 `true_dyn_true_reward_cem`，直接表明 nearness 目标与任务奖励错位。
3. **CEM/搜索瓶颈**（若成立）：真实奖励/真实 nearness 的 CEM 对照显著低于同预算的 1 步 greedy 对照，或价值头在真实 next latent 的 argmax 很准（`vtrue_vs_star` 高）但严格规划器选择不匹配（`chosen_vs_vpred` 或 `h4_first_action_oracle_agreement` 低），或首轮 score std 很小、CEM 预算不足以区分候选。
4. **任务本身/不可达部分**（若成立）：全部 oracle 对照（含 `true_1step_reward_greedy`、`true_dyn_true_reward_cem`）均在低水平，`oracle_any_reward_rate` 很低；但注意冻结 `legacy_greedy` 6.32 pellets/episode 已证明任务在具备充分状态信息时可解，因此若 oracle 高而严格规划低，不能归因于任务不可解；若测试时 oracle 也低则检查规划预算/奖励稀疏性（含 `oracle_any_reward_rate`）。
5. 报告必须明确：**主因**、**次要/共同因素**、**被证据排除或证据不足的候选**、**剩余不确定项**（例如 oracle 使用模拟器状态/不同重采样流、单 seed 波动、诊断样本仅 3 seeds/24 episodes、价值头探针非规划器、CEM 固定预算与 horizon=4 限制等）。
6. 报告据此提出**恰好一项**有数据支持的最小训练或架构动作，并给出：动作的机制假设（对应上面哪条证据）、改动范围（优先仅训练目标/损失或单处架构接口，不新增 SADL 权重/站点堆叠）、配对对照臂（至少一个同架构 baseline + 一个改动臂；如涉及 SADL 只允许作为一个明确对照且不得预判其有效）、固定配置与**预注册判据**（主指标/前置指标、阈值/方向、seeds 预算、GO/NO_GO 规则），并说明本轮**不运行**该新动作。预注册判据要避免直接使用本诊断结果当正式成绩；未来运行前另写协议并记录哈希。

## 5. 完整性约束

历史文件 sha256 只读校验（`HISTORICAL_HASHES` 共 30 项：v7 冻结的 23 项 + v7 目录 7 项产物/脚本；在运行前后校验）：

- `experiments/sadl_trial_v7/screening.json` = `458e66552cef7c2292d5d2c8b17ed7d5257e5d3d023c0252d1815c358e5c2c9f`（**不得修改**）
- `experiments/sadl_trial_v7/screening_protocol.md` = `b985eb8c2e509d07f3395816c1999c6823900cffe8852fe3a1996d94eb983efb`
- `experiments/sadl_trial_v7/screening.log` = `ed7248847bdde1cfac95b428f0c69fa11104f9df610793589626aa3526b92b15`
- `experiments/sadl_trial_v7/report.md` = `ebdef8be01adfc7951047bda9c198e874acf8941e368ebb78dd9d19df10d5d37`
- `experiments/sadl_trial_v7/gap_calibration_v6.json` = `04f2b7372e4ab298bfb2ae8f83400dcdedd552f56188bd4774ebe81218c7beae`
- `examples/sadl_v7_screen.py` = `70e7881ff159b16fc094fe6ba30a77ab3e6aa75159888e056ff21651c599385b`
- `examples/sadl_v7_calibrate.py` = `17922985e58c948939c2c8cfb7fa391478823633e8acb2ac66eabfa25fa5425b`
- 其余 23 项见 `examples/sadl_bottleneck_diag.py::HISTORICAL_HASHES`（复制自 `examples/sadl_v7_screen.py::HISTORICAL_HASHES`，未修改）。
- 本轮修复的 `HISTORY_KEYS` 改动位于 `examples/sadl_v2_compare.py`、`examples/sadl_trial_compare.py` 与 `tests/test_sadl_v2.py`（commit `a049e57`）；v7 金哈希与历史结果文件全部未改。

## 6. 运行命令（唯一）

```bash
/c/ProgramData/miniforge3/python examples/sadl_bottleneck_diag.py \
  --out experiments/sadl_bottleneck_diag/diagnostics.json \
  2>&1 | tee experiments/sadl_bottleneck_diag/diagnostics.log
```

## 7. 非目标（本轮不做）

- 不运行任何新训练变体、不新增 SADL 臂/权重/站点、不运行正式 seeds `0–9`、不占用新 seed。
- 不修改 v7 已冻结结果/协议/报告/日志及其哈希；不追溯重写旧 `train_history_summary`。
- 不把 oracle/greedy 诊断上限当成可部署规划器或正式成绩；不根据诊断结果改动既有 0.75 任务阈值。
- 不运行 §4 提出的下一项最小动作（仅提出并在报告中给出待另立预注册协议）。
