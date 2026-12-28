# SADL v6 筛选方案与 go/no-go 判据（运行前写定）

- 写定时间（UTC）：2026-12-28T10:36:47Z
- 代码基线：`feature/sadl`，commit `c1ab5cc0025056bb698e076cd076aa1a20a6d34e`（已包含 opt-in `action_aux_site="encoder_transition"` + `action_aux_stop_grad_z_t=True`：头输入仍为 `[z_t, z_{t+1}]`，但对 `z_t` 侧做 stop-grad，动作辅助梯度只经 `z_{t+1}` 侧进入在线编码器；默认关闭与旧 `h_pred`/v5 路径逐位不变回归测试）
- 筛选脚本：`examples/sadl_v6_screen.py`
- 原始结果：`experiments/sadl_trial_v6/screening.json`
- 原始日志：`experiments/sadl_trial_v6/screening.log`
- 本文件在运行任何筛选 seed 之前写定并提交；运行后不得修改判据。脚本在结果 JSON 中记录本文件的 sha256。

## 0. 定位

v5 筛选（seeds 109–111，`experiments/sadl_trial_v5/`）判定 `NO_GO`：`encoder_transition` 逆动力学头在 `z_t` 与 `z_{t+1}` 两侧都回传梯度时，`action_explained_latent_variance_fraction ↑` 3/3 seeds 方向上升但仅 0.70% → 0.89%（B−A 平均 +0.19 个百分点，未达到 +1 个百分点与 1% 均值门槛；头末步训练准确率仅 41%–48%、CE 1.34–1.40），同时 B 相对 `rollout` 的 `pred_norm_mse ↓` 变差（1.0233 → 1.0561，Δ −0.0329 超出 −0.02 非劣容差）；SADL@residual 在 B 之上 `pred_norm_mse ↓` 仅 1/3 seeds 改善（均值 +0.0016）、`pellets/episode ↑` 均值 +0.0556 且 C 均值 0.4861 < 0.75，G1-P/Q 与 G2 均不通过（详见 `experiments/sadl_trial_v5/report.md`）。

本轮 v6 筛选只检验 v5 报告提出的单一假设修正：对 `encoder_transition` 的 `z_t` 侧做 stop-grad，保留 `[z_t, z_{t+1}]` 作为头输入但只让动作辅助梯度经 `z_{t+1}`（`fn`）侧进入在线编码器。理由：该度量定义的是给定 `z_t` 后 `z_{t+1}` 残差中动作可线性解释的方差，流向 `z_t` 的梯度并不直接服务于该度量，且可能把动作/状态信息推向动作前状态并扰动主预测目标。筛选只回答“是否值得为这三个臂投入正式 10-seed 对照”，**不是正式结果**，不进入任何最终 PASS/FAIL 判定。筛选 seeds `112,113,114` 与此前筛选 seeds `100–102`、`103–105`、`106–108`、`109–111` 及正式 seeds `0–9` 均不重叠。

## 1. 固定配置（与 v5 筛选相同，仅追加 `action_aux_stop_grad_z_t=True`）

三臂（顺序固定）：

| 臂名 | `train_on_data` 参数 | 说明 |
|---|---|---|
| `rollout`（`A`） | `{"pred_residual": true, "rollout_steps": 4}` | 同架构对照（v3/v4/v5 筛选的 rollout 臂） |
| `rollout_action_aux_encoder_transition_stop_gt_z_t`（`B`） | `{"pred_residual": true, "rollout_steps": 4, "action_aux": true, "action_aux_weight": 0.1, "action_aux_site": "encoder_transition", "action_aux_stop_grad_z_t": true}` | 编码器转移逆动力学辅助臂（仅 `z_{t+1}` 侧可微）：检验动作信号是否被真正抬高 |
| `rollout_action_aux_encoder_transition_stop_gt_z_t_sadl_residual`（`C`） | `{"pred_residual": true, "rollout_steps": 4, "action_aux": true, "action_aux_weight": 0.1, "action_aux_site": "encoder_transition", "action_aux_stop_grad_z_t": true, "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}` | 候选臂：编码器转移动作辅助（`z_t` 侧 stop-grad）+ SADL@residual |

`action_aux_site="encoder_transition"` + `action_aux_stop_grad_z_t=True` 定义（`tiny_jepa/train.py`，默认 `action_aux_stop_grad_z_t=False`；该标志要求 `action_aux_site="encoder_transition"`，否则报 `ValueError`；`action_aux=False` 时标志惰性、不创建头）：

- 线性辅助头 `Linear([z_t, z_{t+1}] → n_actions)`，输入维 `2 * latent_dim = 64`（`latent_dim=32`），固定初始化种子 0（独立 RNG，不影响模型/数据采样随机流）；head 只存在于 trainer，不在 `model.nets` 中，不新增模型参数或 checkpoint 键，评估/规划阶段不使用。
- 特征来源：对 `step()` 采样的单步转移 `(ft, fa, fn)`（rollout 模式下为采样序列的首个转移），`z_t = enc_online(ft)`，`z_{t+1} = enc_online(fn)`，均取**在线编码器**前向输出，拼接为 `[z_t, z_{t+1}]`。头输入仍包含 `z_t` 与 `z_{t+1}` 两半，头自身参数（`W`、`b`）的梯度与 v5 相同。
- 损失：交叉熵 `CE(head([z_t, z_{t+1}]), fa)`，每个训练步施加一次；**不**施加在 `_rollout_branch` 的 rollout `H_pred` 步上（该分支在 encoder 站点下不读取 head，`aux_loss=0`，不写 head 梯度）。
- 梯度路径：**`z_t` 侧 stop-grad**——`g_action_zt = None`，动作辅助损失不对 `ft` 侧的在线编码器产生任何梯度；动作辅助梯度**只经 `z_{t+1}` 侧**通过在线编码器对 `fn` 单独前向/反向并将参数梯度累加到编码器（`g_action_z_next`）。EMA 目标编码器 `enc_tgt` 仍只作为 JEPA MSE 目标（stop-grad），不接收动作辅助梯度。
- 权重：`action_aux_weight=0.1`（作用于标量损失的加项与对应梯度，隐含权重同样乘入动作辅助损失及 `z_{t+1}` 侧梯度）。`action_aux=False`（默认）时 head 不创建，默认、residual+SADL、rollout、rollout+SADL 四条路径的参数哈希与改动前逐位一致；`action_aux=True` 的旧 `"h_pred"` 路径与 v4 提交 `22ff937` 逐位一致；v5 `encoder_transition`（省略或 `action_aux_stop_grad_z_t=False`）路径与 v5 提交 `28c0208` 逐位一致（三组金哈希均由 `tests/test_sadl_v2.py` 锁定）。
- 其余超参：`rollout_weight=1.0`（默认），`SADLRegularizer` 内部默认 `ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6`；`sigreg_weight=0.0`，`sadl_weight=0.0`；`pred_sigreg_weight=0.03, pred_sadl_weight=0.01, pred_sadl_site="residual"`（仅 `C` 臂）。

- 训练：`steps=600`，`batch=128`，`lr=3e-4`（Adam），`sigreg_m=128`，无早停、无中途调参。
- 数据：`collect_episodes(64, 32, seed=12345)`（2048 transitions）；held-out：`collect_episodes(16, 32, seed=54321)`。
- 评估（完全复用上一轮 verifier/规划协议，不修改）：
  - `pred_mse_1step`、`copy_latent_mse_1step`、`pred_norm_mse = pred_mse/copy_mse`：固定 held-out 1024 transitions，`pred_seed=777`；
  - `action_explained_latent_variance_fraction`、`predictor_action_to_state_variance_ratio`：`latent_geometry_diagnostics` 既有实现（训练数据 OLS / held-out 动作方差比）；
  - 价值头：`build_latent_value(..., sigma=8.0, n_imagined=4000, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`；
  - 规划：`plan_latent_cem`，strict view 仅 `encode` + `nets["pred"]`（`allow_reward=False`，不使用 action head 或任何感知头），`horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`；24 episodes × 64 steps，`plan_seed=9000`，决策种子公式不变；
  - 复用 `examples/latent_planning_eval.py` 与 `examples/sadl_v2_compare.py` 中的既有评测函数。
- 资源上界：`max_seconds=900`（9 个 run，预计 3–5 分钟）。超时立即停止后续 run；不删除已完成 run、不挑选子集。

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

## 4. 预先写定的 go/no-go 判据（3 个配对 seed：112,113,114；与 v5 完全一致，未改动）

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

以上对 3 个 seed 取均值记作 `Δ_pred`、`Δ_plan`、`Δ_action_BA`、`Δ_pred_CA`、`Δ_plan_CA`、`Δ_pred_BA`、`Δ_plan_BA`（对应脚本中的 `delta_action`、`delta_pred`、`delta_plan`、`delta_pred_A`、`delta_plan_A`、`delta_pred_B`、`delta_plan_B`）。

**GO 当且仅当以下 G0、G_aux、G1、G2 全部成立：**

- **G0（完成与完整性）**：`completed_runs == planned_runs == 9`，无 `training_error` / `evaluation_error` / `budget_exceeded`，`exceeded == false`，历史结果文件 sha256 未变。
- **G_aux（动作信号确实被抬高，`B` vs `A`）**：3/3 seeds `imp_action(s) > 1e-12`；`Δ_action_BA ≥ 0.01`（绝对 +1 个百分点）；`B` 的 `action_explained_latent_variance_fraction ↑` 均值 `≥ 0.01`（达到 1% 绝对水平）。
- **G1（Gate B 前兆：SADL 增量，`C` vs `B`），以下两条路线至少一条成立：**
  - **P（预测路线）**：3/3 seeds `imp_pred(s) > 1e-12`；`Δ_pred ≥ 0.02`；且 `Δ_plan ≥ −0.05`（规划不得明显变差）。
  - **Q（规划路线）**：3/3 seeds `imp_plan(s) > 1e-12`；`Δ_plan ≥ 0.10`；`C` 的 `pellets/episode ↑` 均值 `≥ 0.75`（正式下限在当前筛选中可达）；且 `Δ_pred ≥ −0.02`（预测不得明显变差）。
- **G2（管线与对照保护）**：
  - `C` 相对 `A` 非劣：`Δ_pred_CA ≥ −0.02` 且 `Δ_plan_CA ≥ −0.05`；并且 `Δ_pred_CA > 0` 或 `Δ_plan_CA > 0` 至少一个严格成立（组合臂均值至少优于 `rollout` 一项）；
  - `B` 相对 `A` 非劣：`Δ_pred_BA ≥ −0.02` 且 `Δ_plan_BA ≥ −0.05`（防止 SADL 只是修补一个明显退化的 `rollout_action_aux_encoder_transition_stop_gt_z_t` 对照）。

**阈值依据（运行前，沿用 v3/v4/v5，未改动）**：任务指标阈值沿用 v3/v4：v2 正式对照 Gate B 的配对差标准差为 `pred_norm_mse` 0.0229、`pellets/episode` 0.1710；容差 0.02 / 0.05 约为 0.9σ / 0.3σ，路线阈值 0.02 / 0.10 约为 0.9σ / 0.6σ；`pred_norm_mse` 阈值 0.02 约为残差架构效果（0.0899）的 22%。3/3 严格改善配合效应量阈值，避免纯噪声触发扩批。G_aux 阈值：v3 筛选 `rollout` 臂 `action_explained_latent_variance_fraction` 为 0.0035 ± 0.0017（seeds 103–105）；v4 筛选 `rollout` 为 0.0047 ± 0.0015、`rollout_action_aux` 为 0.0072 ± 0.0027（B−A 平均 +0.26 个百分点）；v5 筛选 `rollout` 为 0.0070 ± 0.0036、`rollout_action_aux_encoder_transition` 为 0.0089 ± 0.0050（B−A 平均 +0.19 个百分点）；要求均值绝对提升 ≥ 1.0 个百分点（约 6 倍 v3 跨 seed std、约 2.8 倍 v3 基线均值）且 `B` 均值 ≥ 1% 绝对水平，保证“动作信号被真正抬高”不是把 0.35% 抬到 0.5% 的噪声级变化。本轮的 stop-grad 只改变辅助梯度路径，不改变度量定义与阈值；v6 失败后不再围绕同一逆动力学头微调，改按 v5/v6 证据选择方向不同的方案。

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
- `experiments/sadl_trial_v2/preregistration.md`（只读基准，不在本轮修改）
- `action_aux=False` 逐位不变已由 `tests/test_sadl_v2.py::test_rollout_off_paths_bitwise_unchanged` 锁定四条路径金哈希：默认 `13851156…1f283`、residual+SADL `099f0512…9e2f`、rollout `3f7baa0f…f36f81`、rollout+SADL@residual `31f80573…aff66`；旧 `h_pred` 动作辅助路径逐位不变由 `tests/test_sadl_v2.py::test_action_aux_site_h_pred_bitwise_unchanged_and_encoder_site_off` 锁定金哈希：rollout+`h_pred` `cac5c4ca…4aa87`、rollout+`h_pred`+SADL@residual `bdda42fd…ff66f`、单步+`h_pred` `49bbae61…368ad`；v5 `encoder_transition` 路径逐位不变由 `tests/test_sadl_v2.py::test_action_aux_stop_grad_z_t_golden_and_off_paths_unchanged` 锁定金哈希：rollout+`encoder_transition` `bef0b9a0…df8b`、rollout+`encoder_transition`+SADL@residual `72f852c7…25f6`，且 `action_aux_stop_grad_z_t=True` 关闭 `action_aux` 时与 rollout 关闭路径金哈希 `3f7baa0f…f36f81` 相同。
- v6 实现新增测试（`tests/test_sadl_v2.py`）：`test_action_aux_stop_grad_z_t_validation_and_transition_loss`（校验标志仅允许 encoder 站点、`stop_grad_z_t=True` 时 `grad_z_t is None`、`grad_z_{t+1}` 与头梯度同 v5 全梯度路径逐位一致）、`test_action_aux_encoder_transition_stop_grad_z_t_full_step_grads`（整步梯度差 `stop_false − stop_true` 恰等于 `z_t` 侧辅助梯度且非零；对“`z_t` 冻结在基线、`z_{t+1}` 随当前权重”的停止梯度目标做编码器 W/b 有限差分，与解析梯度一致）、`test_action_aux_stop_grad_z_t_golden_and_off_paths_unchanged`（v5 金哈希、`stop_grad_z_t=True` 确实改变训练参数、`action_aux=False` 时标志惰性）。
- 基线提交 `c1ab5cc` 上：`tests/test_sadl_v2.py` 26 passed；相关测试集（`test_sadl.py test_sadl_trial.py test_sadl_v2.py test_model.py test_planning.py test_planning_latent.py test_roam.py test_worldgen.py`）102 passed, 1 skipped。

## 6. 若 GO：正式实验的预定规则（届时单独预注册并记录文件哈希）

- 正式 seeds：`0,1,2,3,4,5,6,7,8,9`（10 seeds，配对）；三臂：`rollout`、`rollout_action_aux_encoder_transition_stop_gt_z_t`、`rollout_action_aux_encoder_transition_stop_gt_z_t_sadl_residual`（同 §1 配置，`steps=600, batch=128`）。
- 主指标与正式判据完全沿用 v2/v3，不放宽：
  - 稳定改善判据：≥8/10 seeds 严格改善、平均改善 > 0、exact one-sided paired sign-flip p < 0.05；
  - `pred_norm_mse ↓` 单独可过；`latent_value_cem_pellets_per_episode ↑` 需同时满足稳定改善且候选均值 `≥ 0.75`；
- **Gate B（SADL 增量，最关键）**：`rollout_action_aux_encoder_transition_stop_gt_z_t` vs `rollout_action_aux_encoder_transition_stop_gt_z_t_sadl_residual`；**Gate A（管线整体）**：`rollout` vs `rollout_action_aux_encoder_transition_stop_gt_z_t_sadl_residual`；`rollout` vs `rollout_action_aux_encoder_transition_stop_gt_z_t` 为描述性（含动作信号前置指标 `action_explained_latent_variance_fraction ↑`）；
- `verdict = "PASS"` 仅当 Gate B 通过；Gate A 通过而 Gate B 未通过记 `"ARCHITECTURE_ONLY"`；两者均未通过记 `"FAIL"`；任何错误/超时/预算耗尽按实际记录，判 `"INCOMPLETE"`。
- 正式预注册必须在看到任何正式 seed 结果之前写定并记录 sha256。

## 7. 运行命令（唯一）

```bash
/c/ProgramData/miniforge3/python examples/sadl_v6_screen.py \
  --out experiments/sadl_trial_v6/screening.json \
  2>&1 | tee experiments/sadl_trial_v6/screening.log
```
