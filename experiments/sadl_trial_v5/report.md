# SADL v5 筛选报告：encoder_transition 逆动力学辅助头与 SADL@residual（seeds 109–111）

- **筛选判定：`NO_GO`**（预声明判据 G_aux、G1、G2 均未通过；不启动正式 seeds 0–9，不扩批）。
- 筛选 seeds：`109,110,111`（与此前筛选 100–102、103–105、106–108 及正式 0–9 均不重叠）；**本报告是 3-seed 有界筛选结果，不是正式对照成绩**。
- 代码基线：`feature/sadl`，`5ba3a6a`（`action_aux_site="encoder_transition"` 实现、梯度/回归测试）→ `4d4aa76`（运行前提交的 v5 预声明协议与筛选脚本）；`screening.json` 记录的环境 `git_commit` 为 `4d4aa76040da2eee901affe98beaaeb92a6b15f7`。
- 原始结果：`experiments/sadl_trial_v5/screening.json`（sha256 `84ee3d7e04bc6bc02534d4d1629bda442190dc3f6129ad566c956197bd2f27f4`）
- 原始日志：`experiments/sadl_trial_v5/screening.log`（sha256 `56636d9480ec8fdbadc2008b986c727d71e7c447d955bb4f67042e8b66ac0120`）
- 预声明协议：`experiments/sadl_trial_v5/screening_protocol.md`（sha256 `ae1acf9da9c7c72063a69609dca5e6ea4f73ef514225bad6276061419569a7e6`，写定时间 2026-12-28T10:29:08Z，运行前已提交，运行后未修改；`screening.json` 记录的协议 sha256 与之一致）
- 筛选脚本：`examples/sadl_v5_screen.py`（sha256 `941fc77cb1dc293b881b998af23efbb7baac8a10822d2dbc29cb2b63d1bc3387`，与 `screening.json` 记录一致）
- 运行环境：Python 3.12.10，NumPy 2.4.6，Windows-10-10.0.19045-SP0。

事实来源约定沿用前轮：**[论文公式]** SADL 目标 `L = L_task + λ_D D(Z) + λ_S S(H, sg(Z))`；**[项目代码事实]** 本仓库实现与脚本行为；**[实验事实]** 以下均为 `screening.json` 中的实测值。

## 1. 本轮改动与验证

### 1.1 `action_aux_site="encoder_transition"`：默认关闭的编码器转移逆动力学头（commit `5ba3a6a`）

**[项目代码事实]**（`tiny_jepa/train.py`）：

- `_Trainer.__init__`、`_run_training`、`train_on_env`、`train_on_data` 新增 `action_aux_site="h_pred"`（默认保持 v4 行为）；合法值仅 `"h_pred"` 与 `"encoder_transition"`，其他值报 `ValueError`。`action_aux=False`（默认）时头不创建，即使 `action_aux_site="encoder_transition"` 也不改变现有路径。
- `"encoder_transition"` 启用时 `_Trainer` 自持线性逆动力学头 `Linear([z_t, z_{t+1}] → n_actions)`：输入维 `2 * latent_dim`（默认 `64`），输出 `5` 类，固定初始化种子 0（独立 RNG，不影响模型/数据采样随机流）；默认配置下头有 `64*5+5 = 325` 个参数，**只存在于 trainer，不在 `model.nets` 中，不新增模型参数或 checkpoint 键**，评估/规划阶段不使用。
- 特征与损失：在 `step()` 对采样的单步转移 `(ft, fa, fn)` 计算在线编码器输出 `z_t = enc_online(ft)` 与 `z_{t+1} = enc_online(fn)`，拼接为 `[z_t, z_{t+1}]`，做交叉熵 `CE(head([z_t, z_{t+1}]), fa)`；每个训练步施加一次，标量损失加 `action_aux_weight * loss_action`（默认权重 `0.1`）。`"encoder_transition"` **不施加在** `_rollout_branch` 的 rollout `H_pred` 步上（该分支不读取 head，`aux_loss=0`，不写 head 梯度）。
- 梯度路径（明确回答“是否进入两侧”）：**进入 `z_t` 与 `z_{t+1}` 两侧，均无 stop-grad**。`z_t` 侧梯度并入 `step()` 主编码器反向（`ft` 分支的 `g_action_zt`）；`z_{t+1}` 侧对 `fn` 用在线编码器单独前向/反向，将编码器各层梯度保存后累加到主反向结果（`g_action_z_next`/`saved_next`）。EMA 目标编码器 `enc_tgt` 仍只作为 JEPA MSE 目标（stop-grad），不接收动作辅助梯度。
- 训练 stats 仅在启用 `action_aux` 时新增 `action_aux`（本步采样转移的 CE，未乘权重；rollout 侧为 0）与 `action_aux_acc`（该采样转移 batch 的动作分类准确率）；现有 `"h_pred"` 路径的 stats 与参数更新保持逐位不变。
- 新增 `_action_aux_transition_loss(z_t, z_next, targets, scale)`：校验两半形状一致，拼接后调用既有 `_action_aux_loss`，返回 `(loss, grad_z_t, grad_z_next, acc)`。

测试命令与结果（本轮重跑）：

```bash
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_v2.py -q
# 23 passed in 1.80s
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl.py tests/test_sadl_trial.py tests/test_sadl_v2.py tests/test_model.py tests/test_planning.py tests/test_planning_latent.py tests/test_roam.py tests/test_worldgen.py -q
# 99 passed, 1 skipped in 4.85s
```

`tests/test_sadl_v2.py` 新增 7 项检查（连同既有测试共 23 项）：

- `test_action_aux_site_validation_and_head_shapes`：`action_aux_site` 参数校验；默认/显式 `"h_pred"` 与 `"encoder_transition"` 的头形状（`64 → 5` vs `2*latent_dim → 5`）；关闭时头为 `None`。
- `test_action_aux_transition_loss_gradient_matches_finite_differences`：`[z_t, z_{t+1}]` 两半输入的梯度与头 `W` 梯度均与有限差分一致；拼接等价于 `_action_aux_loss`。
- `test_action_aux_encoder_transition_gradients_flow_to_both_z_sides`：分别冻结一侧，对 `z_t` 侧（`ft` 分支）与 `z_{t+1}` 侧（`fn` 分支）的编码器权重做有限差分，并对两侧之和做有限差分；确认两侧都产生非零梯度且解析值一致。
- `test_action_aux_encoder_transition_full_step_encoder_grads_match_fd`：在 `rollout_steps=2` + `pred_sadl@residual` + encoder SIGReg/SADL + `action_aux(encoder_transition)` 组合配置下冻结 EMA 目标、替换 no-op 优化器，对 `step()` 总损失的编码器权重与偏置做有限差分，与解析梯度一致。
- `test_action_aux_encoder_transition_not_applied_in_rollout_branch`：encoder 站点下 `_rollout_branch` 不读取头、`aux_loss=0`、头梯度保持为零。
- `test_action_aux_site_h_pred_bitwise_unchanged_and_encoder_site_off`：金哈希回归（见下）。
- `test_action_aux_encoder_transition_train_on_data_smoke`：`train_on_data` 冒烟；history 含有限值 `action_aux`/`action_aux_acc`/`roll`/`loss`；模型参数数量/键/checkpoint 文件键不变；编码器权重确实更新；非残差无 rollout 路径也可用。

逐位不变金哈希（`tests/test_sadl_v2.py` 锁定）：

- `action_aux=False` 四条既有路径（沿用前轮，均通过）：
  - 默认：`13851156cd7a86ec15d0ed1407b22e5eb50dfd515422fbd605d2b00f08b1f283`
  - `pred_residual + SADL@residual`：`099f05120ad694b656cd2e5cd46415169652d99e2865f420657600da6e379e2f`
  - `rollout`（`rollout_steps=3`）：`3f7baa0fcee5ba4795660b1c1552c28ce19def3ff0b404fe5e1de6f452f36f81`
  - `rollout + SADL@residual`：`31f8057392ab240c627e3ad35a7df012f518175bfc2b73bc4811ba8be96aff66`
- `action_aux=True` 的旧 `"h_pred"` 路径（金哈希在改动前 HEAD `22ff937` 捕获，显式 `"h_pred"` 与默认一致）：
  - `rollout + h_pred`：`cac5c4ca6c76fc1b24f02499d8c7b7ebd1529f2bb66a4aa737963e455ac4aa87`
  - `rollout + h_pred + SADL@residual`：`bdda42fd319865be1b32f1d5528cfabcef76c5c9c618f765c5c14748c02ff66f`
  - 单步 predictor + `h_pred`：`49bbae61d7f3d3e0534c7e11ebffb181b781cc8829456bf112680d540fc368ad`
- `action_aux=False, action_aux_site="encoder_transition"`：与关闭路径 `rollout` 金哈希 `3f7baa0f…f36f81` 逐位一致（不创建头）。

### 1.2 筛选臂与固定配置（与预声明协议一致，运行前后未改动）

| 臂名 | `train_on_data` 参数 | 说明 |
|---|---|---|
| `rollout`（A） | `{"pred_residual": true, "rollout_steps": 4}` | 同架构对照 |
| `rollout_action_aux_encoder_transition`（B） | `{"pred_residual": true, "rollout_steps": 4, "action_aux": true, "action_aux_weight": 0.1, "action_aux_site": "encoder_transition"}` | 编码器转移逆动力学辅助臂 |
| `rollout_action_aux_encoder_transition_sadl_residual`（C） | `{"pred_residual": true, "rollout_steps": 4, "action_aux": true, "action_aux_weight": 0.1, "action_aux_site": "encoder_transition", "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}` | 候选臂：编码器转移动作辅助 + SADL@residual |

- 训练：`steps=600`，`batch=128`，`lr=3e-4`（Adam），`sigreg_m=128`，`rollout_weight=1.0`；`SADLRegularizer` 内部默认 `ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6`；无早停、无中途调参。
- 数据：训练 `collect_episodes(64,32,seed=12345)`（2048 transitions）；held-out `collect_episodes(16,32,seed=54321)`。
- 评估完全复用既有 verifier/规划协议：预测 1024 transitions、`pred_seed=777`；价值头 `sigma=8.0, n_imagined=4000, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64`；规划 `plan_latent_cem` strict view（仅 `encode` + `nets["pred"]`，`allow_reward=False`，不使用 action head 或任何感知头），`horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`，24 episodes × 64 steps，`plan_seed=9000`，决策种子公式不变。
- 运行命令（唯一）：

```bash
/c/ProgramData/miniforge3/python examples/sadl_v5_screen.py \
  --out experiments/sadl_trial_v5/screening.json \
  2>&1 | tee experiments/sadl_trial_v5/screening.log
```

## 2. 预声明 go/no-go 判据核对

记改善量为正 = 前者/候选更好（严格阈值为 `1e-12`）：`imp_action = frac(B) − frac(A)`；`imp_pred = pred_norm_mse(B) − pred_norm_mse(C)`；`imp_plan = pellets(C) − pellets(B)`；`C vs A`、`B vs A` 同理。阈值与 `screening_protocol.md` 完全一致，运行后未改动。

| 判据 | 预声明条件 | 实测（seeds 109,110,111） | 结果 |
|---|---|---|---|
| **G0** 完成与完整性 | 9/9 完成，无错误/超时/预算耗尽，历史哈希不变 | 9/9 完成，0 失败，`exceeded=false`，13 个历史文件 sha256 全部未变 | **通过** |
| **G_aux** 动作信号确实抬高（B vs A） | 3/3 `imp_action > 1e-12`；`Δ_action ≥ 0.01`；B 均值 `≥ 0.01` | 3/3 为正（`+0.00114, +0.00057, +0.00405`，即 +0.11/+0.06/+0.41 pp）；`Δ_action = +0.00192 < 0.01`（+0.19 pp）；B 均值 `0.00887 < 0.01`（0.89%，A 均值 `0.00695` = 0.70%） | **未通过** |
| **G1-P** SADL 增量-预测路线（C vs B） | 3/3 `imp_pred > 1e-12`；`Δ_pred ≥ 0.02`；`Δ_plan ≥ −0.05` | 1/3 为正（`−0.01391, −0.01030, +0.02915`，seed 109/110 变差）；`Δ_pred = +0.00164 < 0.02`；`Δ_plan = +0.05556 ≥ −0.05` | **未通过**（不满足 3/3 与 Δ_pred） |
| **G1-Q** SADL 增量-规划路线（C vs B） | 3/3 `imp_plan > 1e-12`；`Δ_plan ≥ 0.10`；C 均值 `≥ 0.75`；`Δ_pred ≥ −0.02` | 2/3 严格为正、1/3 持平（`+0.1250, 0.0000, +0.0417`）；`Δ_plan = +0.05556 < 0.10`；`Δ_pred = +0.00164 ≥ −0.02`；C 均值 `0.48611 < 0.75` | **未通过**（不满足 3/3、0.10 与 0.75 下限） |
| **G2-a** 候选 vs rollout 非劣 | `Δ_pred_CA ≥ −0.02`、`Δ_plan_CA ≥ −0.05`，且至少一项严格 > 0 | `Δ_pred_CA = −0.03121 < −0.02`（改善量 `−0.01387, −0.01350, −0.06626`，3/3 seeds 变差）；`Δ_plan_CA = +0.01389 ≥ −0.05`（`−0.2500, +0.4167, −0.1250`，有 1 项严格 > 0） | **未通过**（预测非劣不满足） |
| **G2-b** action_aux 对照保护（B vs A） | `Δ_pred_BA ≥ −0.02`、`Δ_plan_BA ≥ −0.05` | `Δ_pred_BA = −0.03285 < −0.02`（改善量 `+0.00004, −0.00320, −0.09540`）；`Δ_plan_BA = −0.04167 ≥ −0.05`（`−0.3750, +0.4167, −0.1667`，在容差内） | **未通过**（预测非劣不满足） |
| **总判定** | G0 ∧ G_aux ∧ G1 ∧ G2 | G_aux、G1-P、G1-Q、G2-a、G2-b 均不成立 | **`NO_GO`** |

`decision.basis`：`pre-declared go criteria not met: G_aux action signal raised, G1 SADL incremental (Gate B precursor), G2 pipeline/control guard; do not run formal seeds`。**因此没有运行任何正式 seeds 0–9 的 v5 训练，也没有扩批。**

## 3. 主指标结果（3 seeds 均值 ± 样本 std）

| 指标（方向） | `rollout`（A） | `rollout_action_aux_encoder_transition`（B） | `rollout_action_aux_encoder_transition_sadl_residual`（C） |
|---|---:|---:|---:|
| `pred_norm_mse ↓` | **1.0233 ± 0.0410** | 1.0561 ± 0.0838 | 1.0545 ± 0.0634 |
| `latent_value_cem_pellets_per_episode ↑` | 0.4722 ± 0.1925 | 0.4306 ± 0.2295 | **0.4861 ± 0.1684** |
| `latent_value_cem_mean_distance_px ↓` | 15.9570 ± 0.9334 | 15.9590 ± 0.8106 | **15.4773 ± 1.9128** |
| `action_explained_latent_variance_fraction ↑` | 0.0070 ± 0.0036（0.70%） | **0.0089 ± 0.0050（0.89%）** | 0.0088 ± 0.0030（0.88%） |
| `predictor_action_to_state_variance_ratio ↑` | 0.0049 ± 0.0013 | 0.0052 ± 0.0014 | **0.0064 ± 0.0006** |

分 seed 配对改善量（正 = 改善）：

| seed | B−A `action_frac` 改善 ↑ | C−B `pred_norm_mse` 改善 ↑ | C−B `pellets` 改善 ↑ | C−A `pred_norm_mse` 改善 ↑ | C−A `pellets` 改善 ↑ | B−A `pred_norm_mse` 改善 ↑ | B−A `pellets` 改善 ↑ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 109 | +0.0011 | −0.0139 | +0.1250 | −0.0139 | −0.2500 | +0.0000 | −0.3750 |
| 110 | +0.0006 | −0.0103 | 0.0000 | −0.0135 | +0.4167 | −0.0032 | +0.4167 |
| 111 | +0.0041 | +0.0291 | +0.0417 | −0.0663 | −0.1250 | −0.0954 | −0.1667 |
| **均值** | **+0.0019** | **+0.0016** | **+0.0556** | **−0.0312** | **+0.0139** | **−0.0329** | **−0.0417** |

分 seed 原始值（主指标；完整逐 seed 字段见 `screening.json`）：

| seed | A `pred_norm` ↓ | B `pred_norm` ↓ | C `pred_norm` ↓ | A `pellets` ↑ | B `pellets` ↑ | C `pellets` ↑ | A `action_frac` ↑ | B `action_frac` ↑ | C `action_frac` ↑ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 109 | 1.0437 | 1.0437 | 1.0576 | 0.5833 | 0.2083 | 0.3333 | 0.0087 | 0.0099 | 0.0102 |
| 110 | 0.9761 | 0.9793 | 0.9896 | 0.2500 | 0.6667 | 0.6667 | 0.0028 | 0.0034 | 0.0054 |
| 111 | 1.0500 | 1.1454 | 1.1163 | 0.5833 | 0.4167 | 0.4583 | 0.0093 | 0.0133 | 0.0109 |

要点（均为 3-seed 筛选观察，不作统计显著性结论）：

- **动作信号方向一致，但幅度仍远低于预声明门槛（G_aux 失败）**：`action_explained_latent_variance_fraction ↑` 3/3 seeds 为正（0.70% → 0.89%，相对约 1.28×），但绝对提升仅 +0.19 个百分点，低于 +1 个百分点与 B 均值 ≥1% 两条硬门槛；B 均值 0.89% 仍 <1%。`predictor_action_to_state_variance_ratio ↑` 仅 0.0049 → 0.0052（+5.7%），远小于 v4 `H_pred` 头的 0.0031 → 0.0079。
- **B 相对 A 的预测非劣保护失败（G2-b 失败）**：B vs A 的 `pred_norm_mse ↓` 均值 1.0233 → 1.0561（改善量 −0.0329 < −0.02；seed 111 单独恶化 −0.0954）；`pellets ↑` 均值 0.4722 → 0.4306（改善量 −0.0417，在 −0.05 容差内，但 2/3 seeds 下降）。
- **SADL 在 B 之上没有形成稳定增量（G1 失败）**：C vs B 的 `pred_norm_mse ↓` 仅 1/3 seeds 改善（seed 111 +0.0291，seed 109/110 变差），均值 +0.0016 远低于 0.02；`pellets ↑` 2/3 严格改善、1/3 持平，均值 +0.0556 低于 0.10，且 C 规划均值 0.4861 远低于 0.75 下限。两条预声明路线均要求 3/3 严格改善，P/Q 均不成立。
- **候选 C 相对 rollout A 也未保持预测非劣（G2-a 失败）**：`Δ_pred_CA = −0.0312 < −0.02`，3/3 seeds 的 `pred_norm_mse` 均比 A 差；规划改善均值 +0.0139 为混合（seed 110 +0.4167，seed 109 −0.2500，seed 111 −0.1250），不构成稳定收益。全部三臂的规划 pellets 均值都低于 0.75（0.4306–0.4861），本轮规划水平整体偏低。

## 4. 次要诊断与失败机制

| 指标（方向） | `rollout`（A） | `rollout_action_aux_encoder_transition`（B） | `rollout_action_aux_encoder_transition_sadl_residual`（C） |
|---|---:|---:|---:|
| `pred_mse_1step ↓`（原始尺度） | 0.2263 ± 0.0372 | 0.2165 ± 0.0294 | **0.1931 ± 0.0125** |
| `copy_latent_mse_1step ↓`（原始尺度） | 0.2221 ± 0.0434 | 0.2072 ± 0.0439 | **0.1839 ± 0.0220** |
| `value_real_corr ↑` | 0.5015 ± 0.0890 | **0.5254 ± 0.0909** | 0.5052 ± 0.0569 |
| `value_imag1_corr ↑` | 0.3455 ± 0.0804 | 0.3850 ± 0.1069 | **0.3932 ± 0.0727** |
| `z_effective_rank ↑` | 1.5234 ± 0.3828 | 1.7363 ± 0.5224 | **1.9009 ± 0.5636** |
| `pred_z_effective_rank ↑` | 1.6016 ± 0.4048 | 1.8098 ± 0.5593 | **1.9781 ± 0.5951** |
| `pred_h_effective_rank ↑` / `residual_h_effective_rank ↑` | 2.9802 ± 1.3345 | 3.3266 ± 1.5851 | **8.3648 ± 1.4292** |
| `residual_delta_effective_rank ↑` | 4.9193 ± 1.1051 | 5.0919 ± 0.8512 | **6.8709 ± 1.5878** |
| `residual_norm_sigreg_loss ↓` | 0.2482 ± 0.0589 | 0.2332 ± 0.0292 | **0.1335 ± 0.0508** |
| `residual_sadl_loss ↓`（评估诊断，非 A/B 训练项） | 1.4469 ± 1.3451 | 1.3532 ± 1.0353 | **0.4157 ± 0.2134** |
| `residual_latent_rms`（尺度诊断，无方向） | 1.6329 ± 0.2215 | 1.6068 ± 0.2001 | 1.4810 ± 0.0989 |
| `residual_rms`（尺度诊断，无方向） | 0.1977 ± 0.0222 | 0.2024 ± 0.0247 | 0.1881 ± 0.0311 |
| `residual_latent_cosine`（诊断，无固定方向） | −0.4199 ± 0.0672 | −0.4459 ± 0.0832 | −0.4218 ± 0.0460 |
| `residual_bridge_active ↑`（评估几何） | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

`action_aux` 头训练诊断（仅 B/C 臂；`action_aux_acc` 为采样单步转移训练准确率，`action_aux` 为该转移 CE，均未乘权重；随机基线准确率 0.20、`ln 5 = 1.609`）：

| 臂 / seed | `action_aux_acc` 首步 → 末步 | `action_aux` CE 首步 → 末步 |
|---|---:|---:|
| B / 109 | 0.2109 → 0.4062 | 1.6421 → 1.3526 |
| B / 110 | 0.1953 → 0.4297 | 1.6421 → 1.3372 |
| B / 111 | 0.1797 → 0.4453 | 1.6604 → 1.3966 |
| C / 109 | 0.2109 → 0.4766 | 1.6421 → 1.3421 |
| C / 110 | 0.1953 → 0.4609 | 1.6421 → 1.3351 |
| C / 111 | 0.1797 → 0.4219 | 1.6604 → 1.3971 |

**失败机制（基于实测与代码事实；因果归因为待下轮消融确认的解释）：**

1. **编码器转移逆动力学头确实学到了非平凡动作信号，但仍不足以把 `action_explained_latent_variance_fraction ↑` 抬到预声明门槛。** 与 v4 `H_pred` 头直接读取 predictor 输入中的动作 one-hot 不同，v5 头必须从 `[z_t, z_{t+1}]` 推断动作：末步 CE 仅从 1.64–1.66 降到 1.34–1.40，准确率从 ~20% 升到 41%–48%（v4 头为 85%–93%），说明从 32 维帧间 latent 可恢复的动作信息仍弱。结果编码器动作解释方差比例 3/3 seeds 上升但仅 +0.11/+0.06/+0.41 pp（均值 +0.19 pp），B 均值 0.89% 低于 1%。**G_aux 未通过，“先抬高动作信号再看 SADL 增量”的前提仍未建立。**
2. **B 相对 A 的归一化预测变差（G2-b 失败），尽管原始尺度误差下降。** B 的原始 `pred_mse_1step ↓` 0.2263 → 0.2165 和 `copy_latent_mse_1step ↓` 0.2221 → 0.2072 都下降，但 copy 基线降幅更大，导致归一化 `pred_norm_mse ↓` 1.0233 → 1.0561（3/3 seeds 不优于 A，seed 111 恶化 −0.0954）；`pellets ↑` 均值也下降 0.0417。与此同时 B 的 `value_real_corr ↑`、`value_imag1_corr ↑`、`z_effective_rank ↑`、`pred_z_effective_rank ↑`、`pred_h_effective_rank ↑`、`residual_delta_effective_rank ↑` 均高于 A，但 `residual_latent_cosine` 更负（−0.4199 → −0.4459）。表示容量/价值相关性改善仍不能抵消任务指标退化，不能把表示健康当成任务收益。
3. **SADL@residual 仍只显著改变 predictor 残差几何/尺度，未转化为稳定任务增量（G1、G2-a 失败）。** C vs B：`pred_h_effective_rank ↑` 3.3266 → 8.3648、`residual_delta_effective_rank ↑` 5.0919 → 6.8709、`residual_norm_sigreg_loss ↓` 0.2332 → 0.1335、`residual_sadl_loss ↓` 1.3532 → 0.4157、`z_effective_rank ↑` 1.7363 → 1.9009、`pred_z_effective_rank ↑` 1.8098 → 1.9781、`value_imag1_corr ↑` 0.3850 → 0.3932（但 `value_real_corr ↑` 0.5254 → 0.5052 下降）；原始 `pred_mse_1step ↓` 0.2165 → 0.1931、`copy_latent_mse_1step ↓` 0.2072 → 0.1839 下降，但归一化比值几乎不变（1.0561 → 1.0545，仅 seed 111 改善，均值 +0.0016）。规划 `pellets ↑` 均值 +0.0556（2/3 严格改善、1/3 持平）方向为正但仍低于 0.10 路线阈值，且 C 规划均值 0.4861 远低于 0.75 下限；C 相对 A 的 `pred_norm_mse` 3/3 变差（Δ −0.0312），超过 −0.02 非劣容差。SADL 的几何改善再次未转为任务收益，与 v2/v3/v4 一致。
4. **筛选本身只有 3 个 seed，且阈值在运行前已写定，不做事后修改。** `pellets` 以 24 episodes 为分母（单 episode 步长 1/24 ≈ 0.0417），3-seed 均值波动大，不能据此声称 SADL 有效或无效；只能按预声明判据判 `NO_GO`。

## 5. 成本、完成率与完整性

- 运行：9 个计划 run 全部完成（`completed_runs=9/9`，`completion_rate=1.0`），总 wall time **169.05 s**（上限 900 s，`exceeded=false`）。
- 失败分类：`none=9`，`training_error=0`，`evaluation_error=0`，`budget_exceeded=0`。
- 模型参数总量：三臂每 seed 均为 **219,461**（残差 skip 不新增参数）；启用 `action_aux` 时 trainer 额外持有 325 个临时头参数，不进入 checkpoint。
- 每 run 均值（秒）：

| 臂 | train | value_head | diagnostics | plan | total |
|---|---:|---:|---:|---:|---:|
| `rollout` | 12.33 | 0.54 | 0.05 | 2.05 | 14.97 |
| `rollout_action_aux_encoder_transition` | 13.54 | 0.57 | 0.05 | 2.07 | 16.23 |
| `rollout_action_aux_encoder_transition_sadl_residual` | 22.39 | 0.58 | 0.05 | 2.14 | 25.15 |

- 每 seed 规划预算：24 episodes × 64 steps = 1536 次决策，每次 `n_samples=64 × n_iters=3 = 192` 个 horizon-4 候选 rollout（沿用既有评估代码，无捷径）。
- 完整性：13 个历史文件 sha256 只读校验全部未变（`screening.json.integrity.historical_hashes` 全部 `unchanged=true`，并已独立复核）：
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

## 6. 结论与下一项最小修正

**结论：`NO_GO`。** 本轮 9 个有界 run 全部完成且无错误/超时，但预声明 go 判据未通过：编码器转移逆动力学头使 `action_explained_latent_variance_fraction ↑` 3/3 seeds 方向上升（0.70% → 0.89%），但 +0.19 pp 与 B 均值 0.89% 均未达到 +1 pp / 1% 门槛（G_aux 失败），且 B 相对 `rollout` 的 `pred_norm_mse ↓` 恶化 −0.0329，超过 −0.02 非劣容差（G2-b 失败）；SADL@residual 在 B 之上预测仅 1/3 seeds 改善（均值 +0.0016）、规划均值 +0.0556 且 C 均值 0.4861 < 0.75（G1-P/Q 失败），C 相对 A 的预测非劣也未满足（G2-a 失败）。因此不扩批、不运行正式 seeds 0–9，筛选结果不作为正式成绩。

**失败机制归纳：** 把动作辅助头移到在线编码器 `[z_t, z_{t+1}]` 后，头只能从帧间表示推断动作，训练准确率仅升到 41%–48%（CE 1.34–1.40），编码器动作解释方差仅小幅上升 0.19 pp；与此同时 `z_t` 与 `z_{t+1}` 两侧都接收动作辅助梯度，而 `action_explained_latent_variance_fraction` 度量的是给定 `z_t` 后 `z_{t+1}` 残差中动作可线性解释的方差，流向 `z_t` 的梯度并不直接服务于该度量，且可能把动作/状态信息推向动作前状态，伴随 B 相对 A 的归一化预测退化。SADL 依然只改变 `H_pred`/`Δ` 的几何（有效秩、SIGReg/SADL 损失）与原始误差尺度，归一化预测与规划没有稳定任务收益。

**下一项最小修正（仅提出，不在本轮执行；保持所有阈值与 0.75 下限不变）：**

1. **对 `encoder_transition` 的 `z_t` 侧做 stop-grad（只让梯度进入 `z_{t+1}` 侧）。** 保持头的输入仍为 `[z_t, z_{t+1}]`（`z_t` 作为条件上下文不删），但在 `_action_aux_transition_loss` / `step()` 中把 `z_t` 的梯度截断（`g_action_zt = None`，仅保留对 `fn` 在线编码器的 `g_action_z_next` 反向与累加）。理由：v5 实测动作信号弱（头末步准确率 41%–48%）、编码器动作解释方差增量仅 +0.19 pp，且 B 已相对 A 出现 −0.0329 的归一化预测退化；按度量定义，动作信息应体现在 `z_{t+1}` 相对 `z_t` 的变化中，而不应通过 `z_t` 侧泄漏。该修改不需要新参数或 checkpoint 键，默认关闭且保持 v5 `encoder_transition` 与 `h_pred` 行为逐位不变（以新 opt-in 标志或新站点值隔离），并补“`z_t` 侧梯度为零、`z_{t+1}` 侧梯度与有限差分一致、关闭路径金哈希不变”的测试；之后用新 held-out seeds 重新写定并提交协议再做有界三臂筛选，G_aux/G1/G2 与 0.75 下限全部不放宽。该解释是待下轮验证的假设，不作为本轮结论。
2. 不修改本轮任何阈值、结果或脚本；在看到新一轮协议与结果之前，不把任何方向性改善（包括 `action_explained_latent_variance_fraction ↑` 的 3/3 正向或 C 的原始误差下降）当作 SADL 有效的证据。

## 7. 复现命令

```bash
# 相关测试（只读验证，不修改结果）
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_v2.py -q
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl.py tests/test_sadl_trial.py tests/test_sadl_v2.py tests/test_model.py tests/test_planning.py tests/test_planning_latent.py tests/test_roam.py tests/test_worldgen.py -q

# 本轮 v5 筛选（会重写 screening.json 与 screening.log）
/c/ProgramData/miniforge3/python examples/sadl_v5_screen.py \
  --out experiments/sadl_trial_v5/screening.json \
  2>&1 | tee experiments/sadl_trial_v5/screening.log
```

注：重跑筛选会因 `wall_seconds` 及各阶段耗时字段变化而产生不同的 JSON/日志文件哈希；本轮冻结产物以文首列出的 sha256 为准，不应覆盖原产物后声称复现原哈希。
