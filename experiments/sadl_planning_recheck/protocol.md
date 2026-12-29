# 用户指定简化口径两臂复验协议：seeds 127–129 的 `residual` vs `sadl_residual`（事后简化判据，非旧预注册）

- 协议写入时间（UTC）：2026-12-29T01:51:37Z
- 判据来源：Kong 直接指定的**简化口径**（2026-12-29），不是 v2 预注册判据的修改或追认；本协议与结果均为事后（post-hoc）追加分析，不改写任何冻结历史结果或原 verdict（v1 `FAIL`、v2 `ARCHITECTURE_ONLY` 保持原样）。
- 代码基线 commit：`d8cffa4`（`Add post-hoc simplified baseline reanalysis report`；`feature/sadl` 分支）
- 复验脚本：`examples/sadl_planning_recheck.py`
  - 本协议提交时脚本 sha256：`40d892bcd4ba1aedcc61104edd684ce87fbe53d23c25bc48af52db38e1300533`
- 测试文件：`tests/test_sadl_planning_recheck.py`
  - 本协议提交时测试文件 sha256：`3ce598fe58fb4e1b656e85b4c4cd6f90e8ef10b026e2a30bf32b7941955779c7`
- 唯一正式输出：`experiments/sadl_planning_recheck/results.json`；日志：`experiments/sadl_planning_recheck/run.log`；报告：`experiments/sadl_planning_recheck/report.md`

> 本协议在运行 seeds 127–129 之前写入并提交；运行后不得修改本文件的判据、臂定义、训练/评估配置或预算。结果 JSON 记录运行时的协议/脚本 sha256 与运行前后冻结文件 sha256。

## 1. 用户指定口径（唯一主判据）

- 仅看 `latent_value_cem_pellets_per_episode ↑`（每 episode 吃 pellet 数，越大越好）的**臂均值**：
  - 判据：`mean(sadl_residual 的 pellets/episode ↑) > mean(residual 的 pellets/episode ↑)`（严格大于，浮点并列容差 `1e-12`；并列/等于视为“没有超过”）。
  - **若为“是”**：按用户简化口径判定 **SADL 对规划有效**。
  - **若为“否”**：判定 **SADL 对规划未有效**；按用户指示**立即停止**对 SADL 损失和接入位置的微调，不扩 seed；仅在报告中给出下一阶段扩大训练数据/训练步数/模型容量的最小方案，**本轮不混跑**该扩展实验。
- **不启用** `0.75` 规划有效性下限。
- **不启用** p 值阈值（不要求 p < 0.05），**不启用**逐 seed 改善数阈值（不要求 8/10 或 10/10），不以逐 seed 改善数或 p 值决定胜负。脚本仍可把逐 seed 改善数与 exact one-sided sign-flip p 作为 `background_only` 记录，但 `decide()` 只读取两臂 `pellets/episode ↑` 均值。
- `pred_norm_mse ↓`（`pred_mse_1step / copy_latent_mse_1step`）及其他所有指标**仅作诊断记录**，不参与胜负，不设门槛。
- 不新增第三臂（不跑 `baseline`），不调 SADL 权重/位点/损失，不调任何超参，不改训练/评估/规划协议；不拿旧 seeds 0–9 的 `baseline` 跨 seed 拼接比较。

## 2. 范围、seeds 与臂定义

- 全新 seeds：`127, 128, 129`（与此前正式 0–9、筛选 100–126 均不重叠）。
- 仅两臂（固定顺序，每臂 3 个 seed，共 6 个 run）：
  - `residual`：`{"pred_residual": true}`（无 SADL 的同架构对照）；
  - `sadl_residual`：`{"pred_residual": true, "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}`（与冻结 v2 的 `sadl_residual` 完全相同；`SADLRegularizer` 默认 `ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6`，demand 为 `NormalizedSIGReg(m=128, seed=0)`；`sigreg_weight=0.0, sadl_weight=0.0, rollout_steps=0`）。
- 两臂训练 kwargs 与 `examples/sadl_v2_compare.py::TRIAL_ARMS` 逐项一致（测试 `test_constants_arms_and_config_match_frozen_v2` 校验）。

## 3. 固定配置（完全沿用 v2 预注册，不调参）

- 优化/预算：`steps=600`，`batch=128`，`lr=3e-4`（Adam），`sigreg_m=128`，`rollout_steps=0`；无早停、无中途调参；wall-clock 上限 `2400 s`（与 v2 相同），耗尽即如实标记 `INCOMPLETE`，不补跑挑选。
- 训练数据：`collect_episodes(64, 32, seed=12345)`（2048 transitions）。
- held-out：`collect_episodes(16, 32, seed=54321)`。
- 预测诊断样本：`1024` transitions，`pred_seed=777`。
- 价值头：`build_latent_value(model, train_data, sigma=8.0, n_imagined=4000, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`。
- 严格规划：`_PlanningModelView(model, allow_reward=False)`（仅允许 `encode` + `nets["pred"]`）；`plan_latent_cem`：`horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`；`24` episodes × `64` steps，`plan_seed=9000`，决策种子公式 `(plan_seed*100003 + ep*1009 + step) % (2^31-1)`；复用 `examples/latent_planning_eval.py` 与 `examples/sadl_v2_compare.py` 的既有训练/评估/诊断函数，不修改评测实现。
- 指标：
  - **唯一主判据**：`latent_value_cem_pellets_per_episode ↑`（越大越好）；
  - **诊断（不参与判定）**：`pred_norm_mse ↓`、`pred_mse_1step ↓`、`copy_latent_mse_1step ↓`、`latent_value_cem_mean_distance_px ↓`、`action_explained_latent_variance_fraction ↑`、`predictor_action_to_state_variance_ratio ↑`、`value_real_corr ↑`、`value_imag1_corr ↑`、有效秩/桥激活等表示诊断、参数数量与耗时。

## 4. 判定实现与结果字段（运行前写定）

- 脚本 `decide(result, seeds)`：
  - 若 `budget.complete` 非真、任一臂 seeds 不等于 `[127,128,129]` 或存在缺失 `metrics` → `verdict="INCOMPLETE"`, `sadl_planning_effective=null`，不做判定。
  - 否则取两臂每 seed 的 `metrics["latent_value_cem_pellets_per_episode"]` 求均值：
    - `mean_diff = mean(sadl_residual) - mean(residual)`；
    - `sadl_planning_effective = bool(mean_diff > 1e-12)`；
    - `verdict = "SADL_PLANNING_EFFECTIVE"`（是）或 `"SADL_PLANNING_NOT_EFFECTIVE"`（否）。
  - 输出字段：`criterion`、`residual_mean_pellets_per_episode`、`sadl_residual_mean_pellets_per_episode`、`mean_difference_sadl_minus_residual`、`tie_tolerance`、`sadl_planning_effective`、`verdict`、`basis`、`pred_norm_mse_is_diagnostic_only=true`、`post_hoc_simplified=true`、`frozen_v2_verdict_unchanged="ARCHITECTURE_ONLY"`。
- 结果 JSON 同时记录：
  - `primary_planning_comparison`（sadl_residual vs residual，`higher_is_better=true`）：两臂均值/std、`second_minus_first_mean`、改善方向差、逐 seed 差、逐 seed 改善/变差/并列数、`exact_one_sided_sign_flip_p_background_only`、`background_only=true`（均不参与 `decide`）；
  - `diagnostic_prediction_comparison`（`pred_norm_mse ↓`，仅诊断）与 `diagnostic_mean_distance_comparison`（仅诊断）；
  - 全部 run 的原始 `metrics`、`per_episode_pellets`、`mean_distance_per_episode`、`action_histogram`、`diagnostics`、`representation_diagnostics`、训练 history 汇总与耗时；
  - `protocol_sha256`、`script_sha256`、`environment.git_commit`、运行前后完整性快照。

## 5. 冻结与完整性约束

- 以下冻结文件运行前后 sha256 必须一致（脚本内只读校验；不一致则拒绝运行）：
  - `experiments/sadl_trial/results.json` = `fc167d39781b9311afc690874389dad7093b39179948588f9dbdb581eb8e0750`
  - `experiments/sadl_trial/report.md` = `4d111e2892d23cfa8a2a6058a6e14defe1d5ddee5ab7a51e595265af07de5e0c`
  - `experiments/sadl_trial_v2/preregistration.md` = `7c350342e1ecedfe6f81e8c2ad83c44b150a16aac74d12c50f2fc6a569912790`
  - `experiments/sadl_trial_v2/screening.json` = `1f772af42142421f01914395ee28735f9e6d8203ac39a7c94edc4b17fd10e1b5`
  - `experiments/sadl_trial_v2/results.json` = `b0b1a20e28eb9baf2311cd2fa32538cfb966fb7d88d90bd9e80f305364cbcb05`
  - `experiments/sadl_trial_v2/report.md` = `308d6cb6189d7ce049f7f258ee817b85cc2c7ba352cb5383827593dad1d9a211`
  - `experiments/simple_baseline_reanalysis/report.md` = `3cfba498e1fdc9c2b8194ef2d5387470af7f415b0f32f847bea86755f062974f`
- 同时复核 `experiments/action_bias_screen/screening.json` 中记录的历史 48 项冻结文件 sha256（运行前后全部不变）。
- 不修改、不覆盖任何冻结历史文件或原 verdict；本轮只新增 `experiments/sadl_planning_recheck/` 下的输出、`examples/sadl_planning_recheck.py`、`tests/test_sadl_planning_recheck.py` 及 README 记录小节。

## 6. 正式运行命令（唯一）

```bash
/c/ProgramData/miniforge3/python examples/sadl_planning_recheck.py \
  --out experiments/sadl_planning_recheck/results.json \
  2>&1 | tee experiments/sadl_planning_recheck/run.log
```

- 运行前测试：`/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_planning_recheck.py -q`
- 预算：`max_seconds=2400`；预计 6 runs，每 run 约 13–15 s，总计约 1.5–2 分钟。
- 协议是用户指定的简化事后复验，**不是**旧预注册；无论结果“是/否”，旧 v1 `FAIL` / v2 `ARCHITECTURE_ONLY` 判定保持不变。
