# SADL v7 筛选方案与 go/no-go 判据（运行前写定）

- 写定时间（UTC）：2026-12-28T10:50:18Z
- 代码基线：`feature/sadl`，commit `48440db88eda02008e3e27efd45b4962d54b3947`（新增 opt-in `pred_action_swap`：单步转移上对残差 predictor 的 5 个候选动作预测做 5 类 InfoNCE，正例为真实下一 EMA stop-grad latent；默认关闭与既有路径逐位不变）
- 筛选脚本：`examples/sadl_v7_screen.py`（sha256 `70e7881ff159b16fc094fe6ba30a77ab3e6aa75159888e056ff21651c599385b`）
- 门槛标定脚本：`examples/sadl_v7_calibrate.py`（sha256 `17922985e58c948939c2c8cfb7fa391478823633e8acb2ac66eabfa25fa5425b`）
- 门槛标定结果：`experiments/sadl_trial_v7/gap_calibration_v6.json`（sha256 `04f2b7372e4ab298bfb2ae8f83400dcdedd552f56188bd4774ebe81218c7beae`）
- 原始结果：`experiments/sadl_trial_v7/screening.json`
- 原始日志：`experiments/sadl_trial_v7/screening.log`
- 本文件在运行任何 v7 筛选 seed（115–117）之前写定并提交；运行后不得修改判据。脚本在结果 JSON 中记录本文件的 sha256 与脚本自身 sha256。

## 0. 定位

v6 筛选（seeds 112–114，`experiments/sadl_trial_v6/`）判定 `NO_GO`：`encoder_transition` 辅助头加 `z_t` 侧 stop-grad 消除了 v5 的预测退化（B 相对 A 的 `pred_norm_mse ↓` 3/3 改善，1.0210 → 0.9975），但 `action_explained_latent_variance_fraction ↑` 仅 0.44% → 0.56%（2/3 seeds 上升，未过 G_aux），且 SADL@residual 在 B 之上未带来预测或规划增量（G1-P/Q 失败）。v6 报告据此给出的下一项最小方向是**动作反事实预测目标**：不再用线性探测头/逆向动力学中间量，而是直接要求残差 predictor 在给定同一 `z_t` 时对真实动作的下一 latent 预测优于错配动作。

v7 实现（`tiny_jepa/train.py`，默认 `pred_action_swap=False`）：对 `step()` 采样的单步转移 `(ft, fa, fn)`，取在线编码器 `z_t = enc(ft)`，把 5 个候选动作 one-hot 分别拼接后送入残差 predictor `pred(z_t, one_hot(a))`，得到 `(B, 5, D)` 预测；正例为真实下一 EMA 目标编码器 latent `z*_next = enc_tgt(fn)`（stop-grad），其余 4 个候选动作为负例；logits `= −||pred(z_t, a) − z*_next||² / τ`（对 latent 维求和），损失为 batch 平均交叉熵，权重 `action_swap_weight=0.1`，温度 `action_swap_tau=1.0`。梯度只经 predictor（全部 5 个候选前向、所有层）与在线编码器 `z_t`；EMA 目标编码器不求导；不施加到 rollout 分支。无新增模型参数/checkpoint 键。数值梯度（核心损失、单步 `_action_swap_loss`、整步 `step()`）、温度/权重、默认关闭逐位不变均由 `tests/test_sadl_v2.py` 新增 7 个测试锁定（金哈希见 §5）。

本轮筛选只回答“是否值得为这三个臂投入正式 10-seed 对照”，**不是正式结果**，不进入任何最终 PASS/FAIL 判定。筛选 seeds `115,116,117` 与此前筛选 seeds `100–102`、`103–105`、`106–108`、`109–111`、`112–114` 及正式 seeds `0–9` 均不重叠。

## 1. 固定配置（与 v6 筛选相同，仅将动作辅助替换为 `pred_action_swap`）

三臂（顺序固定）：

| 臂名 | `train_on_data` 参数 | 说明 |
|---|---|---|
| `rollout`（`A`） | `{"pred_residual": true, "rollout_steps": 4}` | 同架构对照（v3–v6 筛选的 rollout 臂） |
| `rollout_action_swap`（`B`） | `{"pred_residual": true, "rollout_steps": 4, "pred_action_swap": true, "action_swap_weight": 0.1, "action_swap_tau": 1.0}` | 动作反事实预测臂：检验 predictor 是否真正按动作条件化预测，并抬高编码器动作可解释方差 |
| `rollout_action_swap_sadl_residual`（`C`） | `{"pred_residual": true, "rollout_steps": 4, "pred_action_swap": true, "action_swap_weight": 0.1, "action_swap_tau": 1.0, "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}` | 候选臂：动作反事实预测 + SADL@residual |

`pred_action_swap=True` 定义（`tiny_jepa/train.py`，默认 `False`；要求 `pred_residual=True` 否则 `ValueError`；`action_swap_weight` 必须有限且 `> 0`（启用时）/`≥ 0`（关闭时），`action_swap_tau` 必须有限且 `> 0`，否则 `ValueError`；关闭时 `weight`/`tau` 惰性）：

- 每个训练步在 `step()` 内对单步转移 `(ft, fa, fn)` 施加一次；`rollout_steps=4` 的主 rollout 分支 `_rollout_branch` 不做 action-swap 计算，也不向其回传 action-swap 梯度。
- 在线编码器 `z_t = enc(ft)` 一次前向/反向；残差 predictor 对 5 个候选动作各前向一次，反向后将各候选的 `g_z` 求和、各层 `gW/gb` 累加并叠加到既有主预测梯度上（不覆盖主损失梯度）。
- EMA 目标编码器 `enc_tgt(fn)` 仅作为正例（stop-grad 目标），不接收任何 action-swap 梯度。
- 其余超参：`rollout_weight=1.0`（默认），`sigreg_weight=0.0`，`sadl_weight=0.0`，`SADLRegularizer` 内部默认 `ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6`；`pred_sigreg_weight=0.03, pred_sadl_weight=0.01, pred_sadl_site="residual"`（仅 `C` 臂）；`action_aux=False`（v4–v6 辅助头不启用）。
- 训练：`steps=600`，`batch=128`，`lr=3e-4`（Adam），`sigreg_m=128`，无早停、无中途调参。
- 数据：`collect_episodes(64, 32, seed=12345)`（2048 transitions）；held-out：`collect_episodes(16, 32, seed=54321)`。
- 评估（完全复用上一轮 verifier/规划协议，不修改）：
  - `pred_mse_1step`、`copy_latent_mse_1step`、`pred_norm_mse = pred_mse/copy_mse`：固定 held-out 1024 transitions，`pred_seed=777`；
  - `action_explained_latent_variance_fraction`、`predictor_action_to_state_variance_ratio`：`latent_geometry_diagnostics` 既有实现（训练数据 OLS / held-out 动作方差比）；
  - 新增 `predictor_action_swap_mse_gap`（仅用于 G_swap）：固定 held-out 1024 transitions，同一 `pred_seed=777` 的 episode/step 抽取（`default_rng(777)` 先 `integers(n_ep, size=1024)` 再 `integers(ep_len, size=1024)`，与既有 `latent_geometry_diagnostics` 相同）；`z_t = enc(ft)`、`z_next = enc(fn)` 均取**在线编码器**（与 `pred_mse_1step` 一致）；对每条转移 `b` 与 5 个候选动作 `a`：
    `err[b, a] = mean_d (pred(z_t[b], one_hot(a))_d − z_next[b]_d)²`，
    `gap = mean_b [ mean_{a' ≠ a_true} err[b, a'] − err[b, a_true] ]`；
    单位与 `pred_mse_1step` 相同（每 latent 元素 MSE），正值表示真实动作的预测下一个 latent 更接近真实编码的下一帧。归一化 gap `gap_normalized = gap / copy_latent_mse_1step` 仅报告、不参与判据；
  - 价值头：`build_latent_value(..., sigma=8.0, n_imagined=4000, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`；
  - 规划：`plan_latent_cem`，strict view 仅 `encode` + `nets["pred"]`（`allow_reward=False`），`horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`；24 episodes × 64 steps，`plan_seed=9000`，决策种子公式不变；
  - 复用 `examples/latent_planning_eval.py` 与 `examples/sadl_v2_compare.py` 既有评测函数。
- 资源上界：`max_seconds=900`（9 个 run，预计 4–6 分钟）。超时立即停止后续 run；不删除已完成 run、不挑选子集。

## 2. 记录项

- 每个 run：`seed`、`status`（`completed`/`error`）、`failure_class`（`none`/`training_error`/`evaluation_error`/`budget_exceeded`）、各阶段时间（`train_seconds`、`value_head_seconds`、`diagnostics_seconds`、`plan_seconds`、`total_seconds`）、模型参数总量、全部主指标/次要诊断、`action_swap_gap` 完整字典、`per_episode_pellets`、`mean_distance_per_episode`、`action_histogram`、训练 history 汇总（含 `action_swap`、`action_swap_acc`，仅启用臂）。
- 总预算：`planned_runs=9`、`completed_runs`、`completion_rate`、`wall_seconds`、`max_seconds`、`exceeded`、`failure_counts`。
- 完整性：历史结果文件 sha256 只读校验（见 §5）。

## 3. 主指标与前置指标

主指标（仅这两个用于任务判据，与 v3–v6 相同）：

- `pred_norm_mse ↓`：`pred_mse_1step / copy_latent_mse_1step`，越小越好。
- `latent_value_cem_pellets_per_episode ↑`：严格视角 latent 规划每 episode 吃 pellet 数，越大越好；正式有效性下限 `mean ≥ 0.75`（固定随机参考 0.375 的 2 倍，不放宽）。

动作条件化前置指标（仅用于 G_swap 判据）：

- `predictor_action_swap_mse_gap ↑`：上述动作反事实 MSE gap，越大越好（单位：每 latent 元素 MSE）。
- `action_explained_latent_variance_fraction ↑`：编码器 latent 中由动作 one-hot 解释的下一状态残差方差比例，越大越好（既有 `latent_geometry_diagnostics` 定义，未改动）。

次要诊断仅报告、不参与筛选决策：`predictor_action_swap_mse_gap_normalized ↑`、`predictor_action_swap_true_mse ↓`、`predictor_action_swap_other_mse ↓`、原始 `pred_mse_1step ↓`、`copy_latent_mse_1step ↓`、`predictor_action_to_state_variance_ratio ↑`、`value_real_corr ↑`、`value_imag1_corr ↑`、有效秩 `↑`、`residual_bridge_active ↑`、`residual_delta_effective_rank ↑`、残差 RMS/cosine、规划距离 `↓`、action histogram、训练 history 的 `action_swap`/`action_swap_acc` 及其他既有指标。

## 4. 预先写定的 go/no-go 判据（3 个配对 seed：115,116,117；任务阈值与 v3–v6 完全一致，未改动）

记每个 seed 的“改善量”（正值表示候选/比较对象更好，严格改善阈值 `1e-12`）：

- 动作条件化（`B` 相对 `A`）：
  - `imp_gap(s) = gap(B,s) − gap(A,s)`，其中 `gap` 为 `predictor_action_swap_mse_gap`；
  - `imp_action(s) = frac(B,s) − frac(A,s)`，其中 `frac` 为 `action_explained_latent_variance_fraction`。
- SADL 增量（`C` 相对 `B`，Gate B 前兆）：
  - `imp_pred(s) = pred_norm_mse(B,s) − pred_norm_mse(C,s)`
  - `imp_plan(s) = pellets(C,s) − pellets(B,s)`
- 管线（`C` 相对 `A`）：
  - `imp_pred_A(s) = pred_norm_mse(A,s) − pred_norm_mse(C,s)`
  - `imp_plan_A(s) = pellets(C,s) − pellets(A,s)`
- 动作反事实对照保护（`B` 相对 `A`）：
  - `imp_pred_BA(s) = pred_norm_mse(A,s) − pred_norm_mse(B,s)`
  - `imp_plan_BA(s) = pellets(B,s) − pellets(A,s)`

以上对 3 个 seed 取均值记作 `Δ_gap`、`Δ_pred`、`Δ_plan`、`Δ_action_BA`、`Δ_pred_CA`、`Δ_plan_CA`、`Δ_pred_BA`、`Δ_plan_BA`（对应脚本中的 `delta_gap`、`delta_pred`、`delta_plan`、`delta_action`、`delta_pred_A`、`delta_plan_A`、`delta_pred_B`、`delta_plan_B`）。

**GO 当且仅当以下 G0、G_swap、G1、G2 全部成立：**

- **G0（完成与完整性）**：`completed_runs == planned_runs == 9`，无 `training_error` / `evaluation_error` / `budget_exceeded`，`exceeded == false`，历史结果文件 sha256 未变。
- **G_swap（动作条件化预测确实被抬高，`B` vs `A`）**：
  - 反事实 gap 方向：3/3 seeds `gap(B,s) > 1e-12`；且 `B` 的 3-seed 均值 `mean_s gap(B,s) ≥ GAP_ABS`（绝对门槛 `GAP_ABS = 0.02`，标定见 §4.1）；
  - 编码器动作方差：3/3 seeds `imp_action(s) > 1e-12`；`Δ_action_BA ≥ 0.01`（绝对 +1 个百分点）；`B` 的 `action_explained_latent_variance_fraction ↑` 均值 `≥ 0.01`（沿用 v6 G_aux 阈值，未改动）。
- **G1（Gate B 前兆：SADL 增量，`C` vs `B`），以下两条路线至少一条成立（与 v6 相同）**：
  - **P（预测路线）**：3/3 seeds `imp_pred(s) > 1e-12`；`Δ_pred ≥ 0.02`；且 `Δ_plan ≥ −0.05`（规划不得明显变差）。
  - **Q（规划路线）**：3/3 seeds `imp_plan(s) > 1e-12`；`Δ_plan ≥ 0.10`；`C` 的 `pellets/episode ↑` 均值 `≥ 0.75`（正式下限在当前筛选中可达）；且 `Δ_pred ≥ −0.02`（预测不得明显变差）。
- **G2（管线与对照保护，与 v6 相同）**：
  - `C` 相对 `A` 非劣：`Δ_pred_CA ≥ −0.02` 且 `Δ_plan_CA ≥ −0.05`；并且 `Δ_pred_CA > 0` 或 `Δ_plan_CA > 0` 至少一个严格成立；
  - `B` 相对 `A` 非劣：`Δ_pred_BA ≥ −0.02` 且 `Δ_plan_BA ≥ −0.05`（防止 SADL 只是修补一个明显退化的 `rollout_action_swap` 对照）。

**任务阈值依据（运行前，沿用 v3–v6，未改动）**：v2 正式对照 Gate B 的配对差标准差为 `pred_norm_mse` 0.0229、`pellets/episode` 0.1710；容差 0.02 / 0.05 约为 0.9σ / 0.3σ，路线阈值 0.02 / 0.10 约为 0.9σ / 0.6σ；`pred_norm_mse` 阈值 0.02 约为残差架构效果（0.0899）的 22%。动作方差阈值沿用 v6 G_aux（要求均值绝对提升 ≥ 1.0 个百分点且 B 均值 ≥ 1%）以保证不是噪声级变化。

### 4.1 G_swap 绝对门槛 `GAP_ABS` 的预声明标定（只用 v6 已有 held-out 数据）

- 标定数据与模型：v6 筛选三臂（`rollout`、`rollout_action_aux_encoder_transition_stop_gt_z_t`、`rollout_action_aux_encoder_transition_stop_gt_z_t_sadl_residual`）在 v6 seeds `112,113,114` 上以完全相同的数据/超参（`collect_episodes(64,32,seed=12345)`，`steps=600, batch=128, sigreg_m=128`）确定性重训；9/9 个 run 的末步训练 loss 与 `experiments/sadl_trial_v6/screening.json` 的 `train_history_summary.loss.last` 绝对差均为 `0.00e+00`，确认重训模型即 v6 模型。**全程未运行、未读取任何 v7 seed（115–117）的数据或模型。**
- 度量：在 v6 held-out `collect_episodes(16,32,seed=54321)` 上按 §1 定义计算 `predictor_action_swap_mse_gap`（`pred_samples=1024, pred_seed=777`）。
- 命令：`/c/ProgramData/miniforge3/python examples/sadl_v7_calibrate.py`；输出 `experiments/sadl_trial_v7/gap_calibration_v6.json`。
- 标定结果（`gap` 原始值；`normalized` 仅记录）：

| v6 臂 | seed 112 | seed 113 | seed 114 | mean | sample std (ddof=1) | mean normalized |
|---|---|---|---|---|---|---|
| `rollout`（A） | 0.002836 | 0.003330 | 0.007179 | 0.004448 | 0.002377 | 0.016186 |
| `rollout_action_aux_encoder_transition_stop_gt_z_t`（B） | 0.003666 | 0.003803 | 0.006481 | 0.004650 | 0.001587 | 0.016460 |
| `rollout_action_aux_encoder_transition_stop_gt_z_t_sadl_residual`（C） | 0.002541 | 0.003064 | 0.007209 | 0.004272 | 0.002557 | 0.017416 |

- 预写规则：`GAP_ABS = ceil(max(0.02, mean_B + 3 × sample_std_B) × 100) / 100`，其中 `B` 取 v6 的动作条件臂（上表第二行），`sample_std_B` 为 3 个 seed 的 ddof=1 标准差，`0.02` 为预先固定的绝对效应下限（每 latent 元素 MSE 单位）；A/C 的 gap 只记录、不进入规则。
- 代入：`mean_B = 0.004650`，`sample_std_B = 0.001587`，`mean_B + 3σ = 0.009412 < 0.02`，故下限生效，**`GAP_ABS = 0.02`**。该值约为 v6 B 均值 gap 的 4.3 倍、约为 v6 held-out 单步 copy latent MSE（由 normalized gap 反推 ≈ 0.28）的 7%；即要求 B 臂 3-seed 平均动作反事实 gap 达到明显高于 v6 全部三臂观测水平（均值 0.0043–0.0047）的绝对效应。

**判定规则**：

- `verdict = "GO"`：G0 ∧ G_swap ∧ G1 ∧ G2；唯一允许进入正式预注册的情形。
- `verdict = "NO_GO"`：任一不成立（含任何未完成/超时/错误）。
- 不得在看到结果后修改本文件、阈值、臂定义或判据。
- 预先声明的失败分支：若 G_swap 通过但 G1（SADL 增量）失败，下一轮把 SADL 直接接到动作条件预测输出/转移；若 G_swap 失败，停止在 SADL 接入层打转，转为定位规划/价值头与预测瓶颈。无论何种 NO_GO，都不在未另行预注册的情况下运行正式 seeds 0–9。

## 5. 完整性约束

历史结果文件 sha256 只读校验（不得修改；脚本 `HISTORICAL_HASHES` 共 23 项，在基线提交 `48440db` 上全部匹配）：

- `experiments/sadl_compare/results.json` = `342d6273d925f158e62d4b6cc4dfa786f00629c16bb27559535fcc043c34096d`
- `experiments/latent_planning/results.json` = `915c4b7d7abb5998fc7351bc8462f2067a4f7bafd21535b71409ac1eb74774e1`
- `experiments/sadl_trial/results.json` = `fc167d39781b9311afc690874389dad7093b39179948588f9dbdb581eb8e0750`
- `experiments/sadl_trial_v2/results.json` = `b0b1a20e28eb9baf2311cd2fa32538cfb966fb7d88d90bd9e80f305364cbcb05`
- `experiments/sadl_trial_v3/screening.json` = `f3f28a6acf0325081cda0b6845b126e9fe8b08aa4d33d011e1a216930f905d79`
- `experiments/sadl_trial_v3/screening_protocol.md` = `047a057f101ce496d18f3e6e4b8ab72adf2b4f2d031519241515c423c835ed0d`
- `experiments/sadl_trial_v3/screening.log` = `dd28e111bcaa68c50512c3b9557cd7147863936581cb3a24a9a63a3204928fbf`
- `experiments/sadl_trial_v3/report.md` = `c3d15273d813d327c19907acc76dd074b964e7d6836a541e6797a38d6a90fe02`
- `experiments/sadl_trial_v4/screening.json` = `c82666b603da06d6e38b23092f8c91a3f0f45fc6458dff363396464ca84a619e`
- `experiments/sadl_trial_v4/screening_protocol.md` = `255b77127a9d95ef98fd9f19906a7c23daf1d12a3f038c22921a0c58b383a768`
- `experiments/sadl_trial_v4/screening.log` = `8a69ab80a89e8e4f330acfad0dadabe46c51d2917c330c6ffcdcde2ecf021859`
- `experiments/sadl_trial_v4/report.md` = `483133754a15e22d6d31c9c7da8b89bc784766b65cfe514f70608eb9a5158437`
- `examples/sadl_v4_screen.py` = `ef5a7189491b3ddfd619abff2eae494f675963dbfb3ad6aa0133b33b0dd55b20`
- `experiments/sadl_trial_v5/screening.json` = `84ee3d7e04bc6bc02534d4d1629bda442190dc3f6129ad566c956197bd2f27f4`
- `experiments/sadl_trial_v5/screening_protocol.md` = `ae1acf9da9c7c72063a69609dca5e6ea4f73ef514225bad6276061419569a7e6`
- `experiments/sadl_trial_v5/screening.log` = `56636d9480ec8fdbadc2008b986c727d71e7c447d955bb4f67042e8b66ac0120`
- `experiments/sadl_trial_v5/report.md` = `094a1a74634e01f2ac9097bfb8542cb4d1f075f309cacd8ad8f57df6a67df8b8`
- `examples/sadl_v5_screen.py` = `941fc77cb1dc293b881b998af23efbb7baac8a10822d2dbc29cb2b63d1bc3387`
- `experiments/sadl_trial_v6/screening.json` = `4cf8c4a60d930146289fc065264bafee8dc9171d6ca5161fdf4a768ff19bd551`
- `experiments/sadl_trial_v6/screening_protocol.md` = `37015c71d0660a7dec27cab1e9ac0e7293bef92bd36d5dbebec5f70b4382b5ca`
- `experiments/sadl_trial_v6/screening.log` = `6d3fccf57301ca8db3c265e8fda1cc25999825c2423d0a7c2b17d45bf6aee7be`
- `experiments/sadl_trial_v6/report.md` = `49d3db9336cc46cf9e979eb456d2c655dd372b189c6fd80571759650716f23af`
- `examples/sadl_v6_screen.py` = `2684b7d27b38ab511e270ee44e19e9c9665cb5f0aca469f4798c2863ce2f484f`
- `experiments/sadl_trial_v2/preregistration.md`（只读基准，不在本轮修改）
- 新增 v7 金哈希回归（`tests/test_sadl_v2.py::test_pred_action_swap_golden_and_off_paths_unchanged`，金哈希取自 HEAD `110e59f`）：`rollout` `3f7baa0fcee5ba4795660b1c1552c28ce19def3ff0b404fe5e1de6f452f36f81`、`rollout+SADL@residual` `31f8057392ab240c627e3ad35a7df012f518175bfc2b73bc4811ba8be96aff66`、v6 `encoder_transition` `bef0b9a0d177c22174ba4ec85bcd733c55b97f56491d2814e7fe5f80f2b2df8b`；显式 `pred_action_swap=False`（含非默认 weight/tau）与 `rollout` 金哈希相同；启用 `pred_action_swap` 的 B/C 路径确实改变参数哈希。
- v7 新增测试（`tests/test_sadl_v2.py`，共 7 个）：核心 `_action_swap_infonce_loss_and_grad` 的有限差分/权重/温度/形状校验；`pred_action_swap` 默认值与参数校验（不新增参数/checkpoint 键）；trainer `_action_swap_loss` 对 z 与 predictor W/b 的有限差分及 sentinel 梯度累加；整步 `step()` 的 on/off 差分与编码器/predictor W/b 有限差分（EMA 目标梯度全零，确认 stop-grad）；`_rollout_branch` 输出与梯度 on/off 逐位相等（rollout 分支不施加）；`train_on_data` 冒烟（模型参数数/checkpoint 键不变，B/C 权重确实改变）；金哈希与默认关闭逐位不变。
- 基线提交 `48440db` 上：`tests/test_sadl_v2.py` 33 passed；相关测试集（`test_sadl.py test_sadl_trial.py test_sadl_v2.py test_model.py test_planning.py test_planning_latent.py test_roam.py test_worldgen.py`）109 passed, 1 skipped。

## 6. 若 GO：正式实验的预定规则（届时单独预注册并记录文件哈希）

- 正式 seeds：`0,1,2,3,4,5,6,7,8,9`（10 seeds，配对）；三臂：`rollout`、`rollout_action_swap`、`rollout_action_swap_sadl_residual`（同 §1 配置，`steps=600, batch=128`）。
- 主指标与正式判据完全沿用 v2/v3，不放宽：
  - 稳定改善判据：≥8/10 seeds 严格改善、平均改善 > 0、exact one-sided paired sign-flip p < 0.05；
  - `pred_norm_mse ↓` 单独可过；`latent_value_cem_pellets_per_episode ↑` 需同时满足稳定改善且候选均值 `≥ 0.75`；
- **Gate B（SADL 增量，最关键）**：`rollout_action_swap` vs `rollout_action_swap_sadl_residual`；**Gate A（管线整体）**：`rollout` vs `rollout_action_swap_sadl_residual`；`rollout` vs `rollout_action_swap` 为描述性（含动作反事实指标 `predictor_action_swap_mse_gap ↑` 与 `action_explained_latent_variance_fraction ↑`）；
- `verdict = "PASS"` 仅当 Gate B 通过；Gate A 通过而 Gate B 未通过记 `"ARCHITECTURE_ONLY"`；两者均未通过记 `"FAIL"`；任何错误/超时/预算耗尽按实际记录，判 `"INCOMPLETE"`。
- 正式预注册必须在看到任何正式 seed 结果之前写定并记录 sha256。

## 7. 运行命令（唯一）

```bash
/c/ProgramData/miniforge3/python examples/sadl_v7_screen.py \
  --out experiments/sadl_trial_v7/screening.json \
  2>&1 | tee experiments/sadl_trial_v7/screening.log
```
