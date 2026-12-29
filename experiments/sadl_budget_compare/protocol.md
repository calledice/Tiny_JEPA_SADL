# 用户指定训练预算验证协议：seeds 130–132 两臂 × 600/1200/2400 步（事后追加，非旧预注册）

- 协议写入时间（UTC）：2026-12-29T02:54:21Z
- 判据来源：Kong 直接指定的训练预算验证 brief（2026-12-29）；本协议与结果均为事后（post-hoc）追加分析，不改写任何冻结历史结果或原 verdict（v1 `FAIL`、v2 `ARCHITECTURE_ONLY` 保持原样）。
- 代码基线 commit：`4177969`（`Add rule-selected seed 0 episode 1 trajectory figure`；`feature/sadl` 分支）
- 正式脚本：`examples/sadl_budget_compare.py`
  - 本协议提交时脚本 sha256：`b85bc0612654d063a472cf2c5ec99ef39f163c8b140c45c426950cbce89cdf2b`
- 测试文件：`tests/test_sadl_budget_compare.py`
  - 本协议提交时测试文件 sha256：`37345df5f1df24b481321eebcb333ef61b51fb6b15ba50dba04596e2d13feb6c`
- 汇总表/图脚本：`experiments/sadl_budget_compare/make_summary.py`
  - 本协议提交时脚本 sha256：`cefedd2d413793c81af243f46ae64384a7f9cd7ad8c01d51162049b1dcb28d56`
- 输出文件（均在 `experiments/sadl_budget_compare/`）：
  - 健康检查（独立，可选前置）：`healthcheck.json`、`healthcheck.log`
  - 正式 18-run 原始结果与日志：`results.json`、`run.log`
  - 汇总表/图：`summary_table.csv`、`per_seed_metrics.csv`、`budget_planning_summary.png`
  - 报告：`report.md`

> 本协议在运行完整 18-run 批次之前写入并提交；运行后不得修改本协议的判据、臂定义、训练/评估配置、预算或健康检查规则。结果 JSON 记录运行时的协议/脚本 sha256、运行前/后完整性快照与 git commit。

## 1. 用户指定口径（唯一主指标与诊断边界）

- **唯一主指标**：`latent_value_cem_pellets_per_episode ↑`（每 episode 吃 pellet 数，越大越好）的**臂均值**。
  - 逐训练预算（600、1200、2400 steps）比较 `mean(sadl_residual) − mean(residual)`（浮点并列容差 `1e-12`；>0 记为“SADL 均值优势存在”，=0 或 <0 记为“不存在”）。
  - 训练步数趋势：分别看两臂在 `600 → 1200 → 2400` 的均值变化（`delta_1200_minus_600`、`delta_2400_minus_1200`、`delta_2400_minus_600`、是否单调递增、600→2400 总体方向）；用相同容差 `1e-12`。
  - **不启用** `0.75` 规划有效性下限。
  - **不启用** p 值阈值，**不启用**逐 seed 改善数阈值；不新增其他主指标，不新增任何门槛。脚本可在 `background_only=true` 下记录逐 seed 改善数与 exact one-sided sign-flip p，但不参与判定。
- **仅作诊断（不参与判定、不设门槛）**：
  - `pred_norm_mse ↓` = `pred_mse_1step / copy_latent_mse_1step`（固定 held-out 1024 transitions，`pred_seed=777`；越小越好；`< 1` 表示 predictor 单步 MSE 低于 copy-last-latent baseline，即“超过 copy”）。
  - 同时报告 `pred_mse_1step ↓`、`copy_latent_mse_1step ↓`、`latent_value_cem_mean_distance_px ↓`、`action_explained_latent_variance_fraction ↑`、`predictor_action_to_state_variance_ratio ↑`、`value_real_corr ↑`、`value_imag1_corr ↑`、有效秩/桥激活/残差通道诊断、参数数量与耗时（↔ 参考量）。
  - 对每个预算 × 臂报告 `pred_norm_mse ↓` 均值 ± std、`pred_norm_mse < 1` 的 run 数（/3）、以及均值是否 <1；这些数字仅用于回答“更长训练后 predictor 是否真正超过 copy / 动作条件动力学是否学起来”，不改变或门控主结论。
- 不调 SADL 权重/接入位置/损失，不改训练/评估超参，不新增第三臂（不跑 `baseline`），不改单局步数（规划 episodes 长度仍为 64 步），不拿旧 seeds 0–9 拼接比较，不做任何按结果挑选/补跑。

## 2. 范围、seeds、臂与训练预算

- 全新 seeds：`130, 131, 132`（与此前正式 0–9、筛选 100–126、复验 127–129 均不重叠）。
- 仅两臂（固定顺序）：
  - `residual`：`{"pred_residual": true}`；
  - `sadl_residual`：`{"pred_residual": true, "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}`（与冻结 v2 的 `sadl_residual` 完全相同；`SADLRegularizer` 默认 `ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6`；demand 为 `NormalizedSIGReg(m=128, seed=0)`；`sigreg_weight=0.0, sadl_weight=0.0, rollout_steps=0`）。
- 训练预算（训练步数）：`600, 1200, 2400`。
- 正式共 `2 臂 × 3 seeds × 3 预算 = 18` 个 run；固定运行顺序：预算外层 `600 → 1200 → 2400`，其内臂 `residual → sadl_residual`，其内 seed `130 → 131 → 132`。
- 两臂训练 kwargs 与 `examples/sadl_v2_compare.py::TRIAL_ARMS` 逐项一致（测试校验）。

## 3. 固定配置（除训练步数外完全沿用 v2，不调参）

- 每 run：`steps ∈ {600,1200,2400}`，`batch=128`，`lr=3e-4`（Adam，`train_on_data` 默认），`sigreg_m=128`，`rollout_steps=0`；无早停、无中途调参；每 run 训练、价值头、诊断、规划步骤相同。
- 训练数据：`collect_episodes(64, 32, seed=12345)`（2048 transitions）。
- held-out：`collect_episodes(16, 32, seed=54321)`。
- 预测诊断样本：`1024` transitions，`pred_seed=777`。
- 价值头：`build_latent_value(model, train_data, sigma=8.0, n_imagined=4000, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`。
- 严格规划：`_PlanningModelView(model, allow_reward=False)`（仅允许 `encode` + `nets["pred"]`）；`plan_latent_cem`：`horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`；`24` episodes × `64` steps，`plan_seed=9000`，决策种子公式 `(plan_seed*100003 + ep*1009 + step) % (2^31-1)`；复用 `examples/latent_planning_eval.py` 与 `examples/sadl_v2_compare.py` 既有训练/评估/诊断函数，不修改评测实现。
- 单局评估长度仍为 `64` 步（不是训练步数 600/1200/2400；训练预算只改变 `train_on_data(steps=...)`）。
- wall-clock 上限：`max_seconds=2400.0`。脚本在 run 阶段每次 run 前与 run 后检查已用 run 墙钟；超限立即停止整批并标记 `run_status.exceeded=true`、`complete=false`、`ABORTED` 原因，不补跑、不挑选；`run_status.wall_seconds` 同时记录从数据收集前到结束的总墙钟，`runs_wall_seconds` 记录 run 阶段墙钟。若任一 run 发生技术异常，立即停止整批并如实记录 `error` 与 `aborted_reason`，不硬跑剩余 run。

## 4. 运行前最小健康检查（独立于正式 18 runs）

- 入口：`examples/sadl_budget_compare.py --healthcheck`，仅运行 2 个 run：
  - `seed=130`、`arm=sadl_residual`、`steps=1200`；
  - `seed=130`、`arm=sadl_residual`、`steps=2400`；
  - 固定顺序 1200 → 2400，其余配置/数据/价值头/规划与 §3 完全一致。
- 健康检查输出独立写入 `experiments/sadl_budget_compare/healthcheck.json` 与 `healthcheck.log`；**不计入、不合并进正式 18-run 结果**。正式批次会按 §2 重跑全部 18 个 run（含 seed 130 的 `sadl_residual` 1200/2400）；若正式重跑与健康检查数值不一致，仅作为技术一致性说明如实记录，不修改主判据、不重试挑选。
- 通过标准（仅技术健康，不是科学/主判据门槛，全部满足才算 `healthcheck.passed=true`）：
  1. `mode=healthcheck`；2 个 run 均完成且 `run_status.complete=true`、`completed_runs=2`、`planned_runs=2`；
  2. `aborted_reason` 为空、`exceeded=false`、`wall_seconds <= 2400`；
  3. 每个 run 的必需指标（`pred_mse_1step`、`copy_latent_mse_1step`、`pred_norm_mse`、`latent_value_cem_pellets_per_episode`、`latent_value_cem_mean_distance_px`、`action_explained_latent_variance_fraction`、`predictor_action_to_state_variance_ratio`、`value_real_corr`、`value_imag1_corr`）均为有限数值，且全部 `metrics` 数值无 NaN/Inf；
  4. `pred_norm_mse` 与 `pred_mse_1step / copy_latent_mse_1step` 一致（误差 ≤ `1e-9`）；
  5. 每个 run 的 `per_episode_pellets` 为 24 个整数且均在 `[0, 64]`，其均值等于 `latent_value_cem_pellets_per_episode`（误差 ≤ `1e-12`）；`mean_distance_per_episode` 为 24 个有限数；
  6. 运行前后冻结关键文件 7/7 与历史 48 项 sha256 全部不变。
- 决策规则：先运行健康检查；**仅当 `healthcheck.json["healthcheck"]["passed"] == true`（脚本退出码 0）才扩展到正式 18 runs**。若首次 run 技术失败、超时或任何检查不通过：立即停止，不运行正式批次，在 `report.md`/`healthcheck.log` 如实记录失败信息；不通过挑选/重试来凑通过。

## 5. 判定实现与结果字段（运行前写定）

- 脚本 `compute_analysis(result)` 计算：
  - 每个预算的 `primary_planning_comparison`（`sadl_residual` vs `residual`，`latent_value_cem_pellets_per_episode ↑`，`higher_is_better=true`）：两臂均值/std，并沿用既有 `_compare` 字段（`second_minus_first_mean`、`mean_difference_improvement_direction`、逐 seed 差、逐 seed 改善/变差/并列数、`exact_one_sided_sign_flip_p_background_only`、`background_only=true`）；
  - `diagnostic_prediction_comparison`（`pred_norm_mse ↓`）、`diagnostic_pred_mse_comparison`（`pred_mse_1step ↓`）、`diagnostic_copy_mse_comparison`（`copy_latent_mse_1step ↓`）、`diagnostic_mean_distance_comparison`（`latent_value_cem_mean_distance_px ↓`），全部诊断；
  - `copy_baseline_diagnostics`：按臂 × 预算记录 `pred_norm_mse_mean/std`、`pred_mse_1step_mean`、`copy_latent_mse_1step_mean`、`n_runs_pred_norm_mse_lt_1`、逐 seed 值/是否 `<1`、`beats_copy_by_mean_pred_norm_lt_1 = (mean pred_norm_mse < 1 − 1e-12)`、`diagnostic_only=true`；
  - `trends_by_arm`：两臂均值随 `600→1200→2400` 的变化、`monotonic_increasing`、`overall_improves_600_to_2400`、`direction_600_to_2400 ∈ {increasing,decreasing,flat}`；
  - `all_budgets_complete`：仅当 3 个预算 × 2 臂的 runs 均严格对齐 seeds `[130,131,132]` 且含 metrics 时为真。
- 脚本 `decide(result)`：
  - 若 `mode=formal` 非真、`run_status.complete` 非真或 `all_budgets_complete` 非真 → `verdict="INCOMPLETE"`、`complete=false`、所有结论字段为 `null`；不对部分结果做结论。
  - 否则仅用每个预算主指标两臂均值差 `d_b = mean(sadl_residual) − mean(residual)`：
    - `sadl_mean_advantage_positive_by_budget[b] = bool(d_b > 1e-12)`；
    - `sadl_mean_advantage_maintained_all_budgets = all(b 的三个预算均为 true)`；
    - `verdict = "SADL_ADVANTAGE_MAINTAINED_ALL_BUDGETS"` 或 `"SADL_ADVANTAGE_NOT_MAINTAINED_ALL_BUDGETS"`；
    - 同时输出 `longer_training_improves_planning_600_to_2400_by_arm`（各臂 `mean_2400 > mean_600` 严格符号）、`longer_training_monotonic_by_arm`、`predictor_beats_copy_at_2400_diagnostic_only`（各臂 2400 steps 的 `mean pred_norm_mse < 1`）与 `predictor_beats_copy_by_budget_diagnostic_only`；后两者明确标注 `diagnostic_only`，不参与 `verdict`。
  - 输出字段另含 `criterion`、`pred_norm_mse_is_diagnostic_only=true`、`tie_tolerance=1e-12`、`planning_trend_direction_by_arm`、`planning_delta_2400_minus_600_by_arm`。
- 结果 JSON 记录全部 18 runs 的原始 `metrics`、`diagnostics`、`representation_diagnostics`、`per_episode_pellets`、`mean_distance_per_episode`、`action_histogram`、`train_history_summary`、`value_head_train` 与分阶段耗时；顶层记录 `protocol_sha256`、`script_sha256`、`environment.git_commit`、`integrity_before/after`、`run_status`、`training_budget_analysis`、`decision`。

## 6. 冻结与完整性约束

- 以下冻结文件运行前后 sha256 必须一致（脚本只读校验；不一致则拒绝运行）：
  - `experiments/sadl_trial/results.json` = `fc167d39781b9311afc690874389dad7093b39179948588f9dbdb581eb8e0750`
  - `experiments/sadl_trial/report.md` = `4d111e2892d23cfa8a2a6058a6e14defe1d5ddee5ab7a51e595265af07de5e0c`
  - `experiments/sadl_trial_v2/preregistration.md` = `7c350342e1ecedfe6f81e8c2ad83c44b150a16aac74d12c50f2fc6a569912790`
  - `experiments/sadl_trial_v2/screening.json` = `1f772af42142421f01914395ee28735f9e6d8203ac39a7c94edc4b17fd10e1b5`
  - `experiments/sadl_trial_v2/results.json` = `b0b1a20e28eb9baf2311cd2fa32538cfb966fb7d88d90bd9e80f305364cbcb05`
  - `experiments/sadl_trial_v2/report.md` = `308d6cb6189d7ce049f7f258ee817b85cc2c7ba352cb5383827593dad1d9a211`
  - `experiments/simple_baseline_reanalysis/report.md` = `3cfba498e1fdc9c2b8194ef2d5387470af7f415b0f32f847bea86755f062974f`
- 同时复核 `experiments/action_bias_screen/screening.json` 中记录的历史 48 项冻结文件 sha256（运行前后全部不变）。
- 不修改、不覆盖任何冻结历史文件或原 verdict（含 `experiments/sadl_planning_recheck/` 与可视化目录既有结果）；本轮只新增 `experiments/sadl_budget_compare/` 下文件、`examples/sadl_budget_compare.py`、`tests/test_sadl_budget_compare.py` 及 README 记录小节。

## 7. 正式运行命令与顺序（唯一）

```bash
# 0) 运行前测试（不训练 seeds 130-132，不触碰冻结结果）
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_budget_compare.py -q

# 1) 先做独立最小健康检查（seed 130, sadl_residual, 1200/2400）
/c/ProgramData/miniforge3/python examples/sadl_budget_compare.py \
  --healthcheck \
  --out experiments/sadl_budget_compare/healthcheck.json \
  2>&1 | tee experiments/sadl_budget_compare/healthcheck.log
# 仅当 healthcheck.json 的 healthcheck.passed == true 且退出码为 0，才执行下一步；
# 否则立即停止扩展，不运行正式 18 runs。

# 2) 正式 18-run 批次（输出已存在时默认拒绝覆盖）
/c/ProgramData/miniforge3/python examples/sadl_budget_compare.py \
  --out experiments/sadl_budget_compare/results.json \
  2>&1 | tee experiments/sadl_budget_compare/run.log

# 3) 汇总表与图（仅接受 complete 的 18-run results.json）
/c/ProgramData/miniforge3/python experiments/sadl_budget_compare/make_summary.py
```

- 预算：正式 `max_seconds=2400`；预计 18 runs 约 5–9 分钟（600 步训练约十几秒/run，2400 步约数十秒/run，另加固定价值头/诊断/规划耗时），若超 2400 s 即如实标记 `INCOMPLETE`。
- 本轮是用户指定的事后预算追加检查，**不是**旧预注册；无论结果如何，旧 v1 `FAIL` / v2 `ARCHITECTURE_ONLY` 判定保持不变。
