# SADL v6 筛选报告：encoder_transition 的 z_t 侧 stop-grad 与 SADL@residual（seeds 112–114）

- **筛选判定：`NO_GO`**（预声明判据 G_aux、G1-P、G1-Q 未通过；G0、G2 通过；不启动正式 seeds 0–9，不扩批）。
- 筛选 seeds：`112,113,114`（与此前筛选 100–102、103–105、106–108、109–111 及正式 0–9 均不重叠）；**本报告是 3-seed 有界筛选结果，不是正式对照成绩**。
- 代码基线：`feature/sadl`，`c1ab5cc`（`action_aux_stop_grad_z_t` opt-in 实现与测试）→ `f2c8b68`（运行前提交的 v6 预声明协议与筛选脚本）；`screening.json` 记录的环境 `git_commit` 为 `f2c8b687617db5906b164608821fbf3a0bcc9897`。
- 原始结果：`experiments/sadl_trial_v6/screening.json`（sha256 `4cf8c4a60d930146289fc065264bafee8dc9171d6ca5161fdf4a768ff19bd551`）
- 原始日志：`experiments/sadl_trial_v6/screening.log`（sha256 `6d3fccf57301ca8db3c265e8fda1cc25999825c2423d0a7c2b17d45bf6aee7be`）
- 预声明协议：`experiments/sadl_trial_v6/screening_protocol.md`（sha256 `37015c71d0660a7dec27cab1e9ac0e7293bef92bd36d5dbebec5f70b4382b5ca`，写定时间 2026-12-28T10:36:47Z，运行前已提交，运行后未修改；`screening.json` 记录的协议 sha256 与之一致）
- 筛选脚本：`examples/sadl_v6_screen.py`（sha256 `2684b7d27b38ab511e270ee44e19e9c9665cb5f0aca469f4798c2863ce2f484f`，与 `screening.json` 记录一致）
- 运行环境：Python 3.12.10，NumPy 2.4.6，Windows-10-10.0.19045-SP0。

事实来源约定沿用前轮：**[论文公式]** SADL 目标 `L = L_task + λ_D D(Z) + λ_S S(H, sg(Z))`；**[项目代码事实]** 本仓库实现与脚本行为；**[实验事实]** 以下均为 `screening.json` 中的实测值。

## 1. 本轮改动与验证

### 1.1 `action_aux_stop_grad_z_t`：`encoder_transition` 的 `z_t` 侧 stop-grad（commit `c1ab5cc`）

**[项目代码事实]**（`tiny_jepa/train.py`）：

- `_Trainer`、`_run_training`、`train_on_env`、`train_on_data` 新增 `action_aux_stop_grad_z_t=False`（默认关闭）。仅当 `action_aux_site="encoder_transition"` 时允许为 `True`（其他站点组合报 `ValueError`）；`action_aux=False`（默认）时标志惰性，不创建头。
- 头输入仍为 `[z_t, z_{t+1}]`（在线编码器 `enc_online(ft)` 与 `enc_online(fn)` 拼接，64 → 5，固定初始化种子 0，325 个临时参数，只在 trainer，不在 `model.nets`，不新增模型参数或 checkpoint 键，评估/规划不使用）；头自身 `W`/`b` 梯度不变。
- `_action_aux_transition_loss(z_t, z_next, targets, scale=1.0, stop_grad_z_t=False)` 在 `stop_grad_z_t=True` 时返回 `grad_z_t = None`（`z_t` 作为常数上下文特征，不向 `ft` 侧在线编码器回传任何动作辅助梯度），`grad_z_{t+1}` 与 v5 全梯度路径相同。
- `step()` 调用该函数时传入 `self.action_aux_stop_grad_z_t`：`z_t` 侧不再把 `g_action_zt` 加到主编码器反向；`z_{t+1}` 侧仍通过在线编码器对 `fn` 单独前向/反向并累加参数梯度到编码器。EMA 目标编码器 `enc_tgt` 仍只作 JEPA MSE 目标（stop-grad）。每训练步施加一次，不施加在 `_rollout_branch` 的 rollout `H_pred` 步上；权重 `action_aux_weight=0.1` 不变。
- 默认关闭与旧 `"h_pred"` 路径逐位不变；v5 `encoder_transition` 路径（省略或 `action_aux_stop_grad_z_t=False`）与 v5 提交 `28c0208` 逐位不变（金哈希见下）。

测试命令与结果（本轮重跑）：

```bash
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_v2.py -q
# 26 passed in 2.45s
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl.py tests/test_sadl_trial.py tests/test_sadl_v2.py tests/test_model.py tests/test_planning.py tests/test_planning_latent.py tests/test_roam.py tests/test_worldgen.py -q
# 102 passed, 1 skipped in 7.56s
```

`tests/test_sadl_v2.py` 新增 3 项测试（共 26 项）：

- `test_action_aux_stop_grad_z_t_validation_and_transition_loss`：`h_pred` 站点配 `stop_grad_z_t=True` 报 `ValueError`；默认与 `encoder_transition` 默认均为 `False`；`action_aux=False` 时标志惰性且不建头；`stop_grad_z_t=True` 时 `grad_z_t is None`、`grad_z_{t+1}` 与头 `gW/gb` 和全梯度路径逐位一致、损失/准确率相同。
- `test_action_aux_encoder_transition_stop_grad_z_t_full_step_grads`（rich 配置：`rollout_steps=2` + encoder SIGReg/SADL + `pred_sadl@residual` + `encoder_transition`）：冻结 EMA、no-op 优化器，验证整步编码器梯度差 `stop_false − stop_true` 恰等于 `z_t` 侧辅助编码器梯度（非零），即 stop-grad 路径在 `z_t` 侧贡献为 0；对停止梯度目标（除动作项外其余项用当前权重，动作项用冻结在基线的 `z_t0` 与当前 `enc_W(fn)`）的编码器 `W`/`b` 做有限差分，与解析梯度在容差内一致（`z_{t+1}` 侧有限差分一致）。
- `test_action_aux_stop_grad_z_t_golden_and_off_paths_unchanged`：v5 `encoder_transition` 金哈希逐位不变——rollout+`encoder_transition` `bef0b9a0d177c22174ba4ec85bcd733c55b97f56491d2814e7fe5f80f2b2df8b`、rollout+`encoder_transition`+SADL@residual `72f852c722af59d59a69511fb2efc0724ef19b2336bf94a5b3b795e28f1225f6`（金哈希在改动前 HEAD `28c0208` 捕获；显式 `action_aux_stop_grad_z_t=False` 与之相同）；`action_aux_stop_grad_z_t=True` 确实改变训练参数；`action_aux=False, action_aux_site="encoder_transition", action_aux_stop_grad_z_t=True` 与 rollout 关闭路径金哈希 `3f7baa0fcee5ba4795660b1c1552c28ce19def3ff0b404fe5e1de6f452f36f81` 逐位一致。
- 旧路径金哈希（沿用前轮，均仍通过）：默认 `13851156…1f283`、residual+SADL `099f0512…9e2f`、rollout `3f7baa0f…f36f81`、rollout+SADL@residual `31f80573…aff66`；旧 `h_pred` 三条 `cac5c4ca…4aa87`、`bdda42fd…ff66f`、`49bbae61…368ad`。

### 1.2 筛选臂与固定配置（与预声明协议一致，运行前后未改动）

| 臂名 | `train_on_data` 参数 | 说明 |
|---|---|---|
| `rollout`（A） | `{"pred_residual": true, "rollout_steps": 4}` | 同架构对照 |
| `rollout_action_aux_encoder_transition_stop_gt_z_t`（B） | `{"pred_residual": true, "rollout_steps": 4, "action_aux": true, "action_aux_weight": 0.1, "action_aux_site": "encoder_transition", "action_aux_stop_grad_z_t": true}` | `z_t` 侧 stop-grad 的逆动力学辅助臂 |
| `rollout_action_aux_encoder_transition_stop_gt_z_t_sadl_residual`（C） | `{"pred_residual": true, "rollout_steps": 4, "action_aux": true, "action_aux_weight": 0.1, "action_aux_site": "encoder_transition", "action_aux_stop_grad_z_t": true, "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}` | 候选臂：stop-grad 动作辅助 + SADL@residual |

- 训练：`steps=600`，`batch=128`，`lr=3e-4`（Adam），`sigreg_m=128`，`rollout_weight=1.0`；`SADLRegularizer` 内部默认 `ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6`；无早停、无中途调参。
- 数据：训练 `collect_episodes(64,32,seed=12345)`（2048 transitions）；held-out `collect_episodes(16,32,seed=54321)`。
- 评估完全复用既有 verifier/规划协议：预测 1024 transitions、`pred_seed=777`；价值头 `sigma=8.0, n_imagined=4000, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64`；规划 `plan_latent_cem` strict view（仅 `encode` + `nets["pred"]`，`allow_reward=False`，不使用 action head 或任何感知头），`horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`，24 episodes × 64 steps，`plan_seed=9000`，决策种子公式不变。
- 运行命令（唯一）：

```bash
/c/ProgramData/miniforge3/python examples/sadl_v6_screen.py \
  --out experiments/sadl_trial_v6/screening.json \
  2>&1 | tee experiments/sadl_trial_v6/screening.log
```

- 运行前校验：v6 `_decide` 与 v5 `_decide` 在 20 组随机合成数据上判定完全一致（仅 seed 标签不同）；全部阈值 `TOL_PRED=0.02, TOL_PLAN=0.05, ROUTE_PRED_DELTA=0.02, ROUTE_PLAN_DELTA=0.10, PLAN_FLOOR=0.75, ACTION_FRAC_DELTA=0.01, ACTION_FRAC_MEAN=0.01, STRICT_EPS=1e-12` 与 v5 相同。

## 2. 预声明 go/no-go 判据核对

记改善量为正 = 前者/候选更好（严格阈值为 `1e-12`）：`imp_action = frac(B) − frac(A)`；`imp_pred = pred_norm_mse(B) − pred_norm_mse(C)`；`imp_plan = pellets(C) − pellets(B)`；`C vs A`、`B vs A` 同理。阈值与 `screening_protocol.md` 完全一致，运行后未改动。

| 判据 | 预声明条件 | 实测（seeds 112,113,114） | 结果 |
|---|---|---|---|
| **G0** 完成与完整性 | 9/9 完成，无错误/超时/预算耗尽，历史哈希不变 | 9/9 完成，0 失败，`exceeded=false`，18 个历史文件 sha256 全部未变 | **通过** |
| **G_aux** 动作信号确实抬高（B vs A） | 3/3 `imp_action > 1e-12`；`Δ_action ≥ 0.01`；B 均值 `≥ 0.01` | 2/3 为正、1/3 为负（`+0.000425, −0.000185, +0.003264`，即 +0.043/−0.019/+0.326 pp）；`Δ_action = +0.00117 < 0.01`（+0.12 pp）；B 均值 `0.00558 < 0.01`（0.56%，A 均值 `0.00442` = 0.44%） | **未通过** |
| **G1-P** SADL 增量-预测路线（C vs B） | 3/3 `imp_pred > 1e-12`；`Δ_pred ≥ 0.02`；`Δ_plan ≥ −0.05` | 0/3 为正（`−0.02915, −0.01601, −0.00169`，3/3 seeds 变差）；`Δ_pred = −0.01562 < 0.02`；`Δ_plan = −0.01389 ≥ −0.05` | **未通过** |
| **G1-Q** SADL 增量-规划路线（C vs B） | 3/3 `imp_plan > 1e-12`；`Δ_plan ≥ 0.10`；C 均值 `≥ 0.75`；`Δ_pred ≥ −0.02` | 1/3 为正、1/3 持平、1/3 为负（`0.0000, −0.3333, +0.2917`）；`Δ_plan = −0.01389 < 0.10`；`Δ_pred = −0.01562 ≥ −0.02`；C 均值 `0.37500 < 0.75` | **未通过** |
| **G2-a** 候选 vs rollout 非劣 | `Δ_pred_CA ≥ −0.02`、`Δ_plan_CA ≥ −0.05`，且至少一项严格 > 0 | `Δ_pred_CA = +0.00783 ≥ −0.02`（`+0.00265, +0.00254, +0.01831`）；`Δ_plan_CA = +0.01389 ≥ −0.05`（`+0.1667, −0.2083, +0.0833`）；两项均值均 > 0 | **通过** |
| **G2-b** action_aux 对照保护（B vs A） | `Δ_pred_BA ≥ −0.02`、`Δ_plan_BA ≥ −0.05` | `Δ_pred_BA = +0.02345 ≥ −0.02`（`+0.03180, +0.01856, +0.02000`，3/3 为正）；`Δ_plan_BA = +0.02778 ≥ −0.05`（`+0.1667, +0.1250, −0.2083`） | **通过** |
| **总判定** | G0 ∧ G_aux ∧ G1 ∧ G2 | G_aux、G1-P、G1-Q 不成立 | **`NO_GO`** |

`decision.basis`：`pre-declared go criteria not met: G_aux action signal raised, G1 SADL incremental (Gate B precursor); do not run formal seeds`。**因此没有运行任何正式 seeds 0–9 的 v6 训练，也没有扩批。**

## 3. 主指标结果（3 seeds 均值 ± 样本 std）

| 指标（方向） | `rollout`（A） | `+ encoder_transition(stop_gt_z_t)`（B） | `+ encoder_transition(stop_gt_z_t) + SADL@residual`（C） |
|---|---:|---:|---:|
| `pred_norm_mse ↓` | 1.0210 ± 0.0349 | **0.9975 ± 0.0291** | 1.0131 ± 0.0346 |
| `latent_value_cem_pellets_per_episode ↑` | 0.3611 ± 0.0636 | **0.3889 ± 0.1969** | 0.3750 ± 0.1443 |
| `latent_value_cem_mean_distance_px ↓` | **16.0395 ± 0.4532** | 16.2184 ± 0.5068 | 16.4212 ± 1.7370 |
| `action_explained_latent_variance_fraction ↑` | 0.0044 ± 0.0030（0.44%） | **0.0056 ± 0.0047（0.56%）** | 0.0051 ± 0.0045（0.51%） |
| `predictor_action_to_state_variance_ratio ↑` | 0.0039 ± 0.0021 | 0.0034 ± 0.0017 | **0.0046 ± 0.0020** |

分 seed 配对改善量（正 = 改善）：

| seed | B−A `action_frac` 改善 ↑ | C−B `pred_norm_mse` 改善 ↑ | C−B `pellets` 改善 ↑ | C−A `pred_norm_mse` 改善 ↑ | C−A `pellets` 改善 ↑ | B−A `pred_norm_mse` 改善 ↑ | B−A `pellets` 改善 ↑ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 112 | +0.000425 | −0.02915 | 0.0000 | +0.00265 | +0.1667 | +0.03180 | +0.1667 |
| 113 | −0.000185 | −0.01601 | −0.3333 | +0.00254 | −0.2083 | +0.01856 | +0.1250 |
| 114 | +0.003264 | −0.00169 | +0.2917 | +0.01831 | +0.0833 | +0.02000 | −0.2083 |
| **均值** | **+0.00117** | **−0.01562** | **−0.01389** | **+0.00783** | **+0.01389** | **+0.02345** | **+0.02778** |

分 seed 原始值（主指标）：

| seed | A `pred_norm` ↓ | B `pred_norm` ↓ | C `pred_norm` ↓ | A `pellets` ↑ | B `pellets` ↑ | C `pellets` ↑ | A `action_frac` ↑ | B `action_frac` ↑ | C `action_frac` ↑ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 112 | 1.0523 | 1.0205 | 1.0497 | 0.2917 | 0.4583 | 0.4583 | 0.004959 | 0.005384 | 0.003959 |
| 113 | 0.9834 | 0.9648 | 0.9808 | 0.4167 | 0.5417 | 0.2083 | 0.001202 | 0.001017 | 0.001345 |
| 114 | 1.0273 | 1.0073 | 1.0089 | 0.3750 | 0.1667 | 0.4583 | 0.007085 | 0.010348 | 0.010097 |

要点（3-seed 筛选观察，不作统计显著性结论）：

- **stop-grad 消除了 v5 的 B 退化，B 相对 A 的非劣通过（G2-b 通过）**：B 的 `pred_norm_mse ↓` 1.0210 → 0.9975（3/3 seeds 改善，Δ +0.02345 ≥ +0.02），`pellets ↑` 0.3611 → 0.3889（2/3 改善，Δ +0.02778）；`value_imag1_corr ↑` 0.3694 → 0.3894。对照 v5：B 曾相对 A 预测恶化 −0.0329；本轮 stop-grad 后预测反而小幅改善。
- **但动作信号未被真正抬高（G_aux 失败）**：`action_explained_latent_variance_fraction ↑` 仅 2/3 seeds 为正（seed 113 为 −0.000185），均值 0.44% → 0.56%（Δ +0.12 pp，小于 +1 pp 门槛），B 均值 0.56% 远低于 1%。头末步训练准确率仅 38%–45%、CE 1.41–1.45（v5 为 41%–48%、CE 1.34–1.40），即去掉 `z_t` 侧辅助梯度后，从 `z_{t+1}` 单独推断动作更弱。
- **SADL@residual 在 B 之上预测 3/3 seeds 变差（G1-P 失败），规划无稳定增量（G1-Q 失败）**：C vs B 的 `pred_norm_mse ↓` 三 seed 全部变差（Δ −0.01562；raw MSE 从 0.2886 降到 0.2473，但 copy 基线同步从 0.2906 降到 0.2453）；`pellets ↑` seed 112 持平、113 从 0.5417 降到 0.2083（−0.3333）、114 从 0.1667 升到 0.4583（+0.2917），均值 0.3889 → 0.3750（Δ −0.01389），C 均值 0.3750 恰为 0.75 下限的一半（随机参考 0.375）。G1-P、G1-Q 均不成立。
- **C 相对 A 满足非劣且两项均值方向为正（G2-a 通过），但幅度极小**：`pred_norm_mse ↓` 改善均值 +0.00783（3/3 seeds 正向）、`pellets ↑` 改善均值 +0.01389（2/3 正向），两项均远低于路线阈值（0.02 / 0.10），规划均值 0.3750 < 0.75；G2 通过只是“没有像 v5 那样退化”，不构成任务收益。
- **三臂规划均在随机参考附近**：A 0.3611、B 0.3889、C 0.3750，而随机参考 0.375、有效性下限 0.75；当前规划水平还不足以承接 SADL 的表示变化。

## 4. 次要诊断与失败机制

| 指标（方向） | `rollout`（A） | `+ stop_gt_z_t`（B） | `+ stop_gt_z_t + SADL@residual`（C） |
|---|---:|---:|---:|
| `pred_mse_1step ↓`（原始尺度） | 0.2814 ± 0.0822 | 0.2886 ± 0.0685 | **0.2473 ± 0.0481** |
| `copy_latent_mse_1step ↓`（原始尺度） | 0.2773 ± 0.0874 | 0.2906 ± 0.0758 | **0.2453 ± 0.0553** |
| `value_real_corr ↑` | 0.5276 ± 0.0507 | 0.5340 ± 0.0856 | **0.5394 ± 0.0344** |
| `value_imag1_corr ↑` | 0.3694 ± 0.0510 | **0.3894 ± 0.0504** | 0.3748 ± 0.0909 |
| `h_effective_rank ↑` | **2.2056 ± 1.0380** | 2.0081 ± 0.8550 | 2.1542 ± 0.7158 |
| `z_effective_rank ↑` | **1.5598 ± 0.5578** | 1.5387 ± 0.6007 | 1.5250 ± 0.3744 |
| `pred_z_effective_rank ↑` | **1.6851 ± 0.6754** | 1.6255 ± 0.6665 | 1.6262 ± 0.4564 |
| `pred_h_effective_rank ↑` / `residual_h_effective_rank ↑` | 2.6545 ± 1.5249 | 2.4589 ± 1.0329 | **6.7416 ± 1.9345** |
| `residual_delta_effective_rank ↑` | 3.3373 ± 1.5706 | 3.3858 ± 1.7874 | **4.1143 ± 1.3099** |
| `residual_norm_sigreg_loss ↓` | 0.2718 ± 0.0849 | 0.2630 ± 0.0694 | **0.1960 ± 0.0625** |
| `residual_sadl_loss ↓`（评估诊断，非 A/B 训练项） | 1.1435 ± 0.6080 | 1.1239 ± 0.3717 | **0.2472 ± 0.0562** |
| `residual_latent_rms`（尺度诊断，无方向） | 1.7452 ± 0.3419 | 1.8050 ± 0.3022 | 1.6546 ± 0.2276 |
| `residual_rms`（尺度诊断，无方向） | 0.2346 ± 0.0494 | 0.2323 ± 0.0463 | 0.2135 ± 0.0275 |
| `residual_latent_cosine`（诊断，无固定方向） | −0.2801 ± 0.1708 | −0.2685 ± 0.2140 | −0.2775 ± 0.1101 |
| `residual_bridge_active ↑`（评估几何） | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

`action_aux` 头训练诊断（仅 B/C 臂；`action_aux_acc` 为采样单步转移训练准确率，`action_aux` 为该转移 CE，未乘权重；随机基线准确率 0.20、`ln 5 = 1.609`）：

| 臂 / seed | `action_aux_acc` 首步 → 末步 | `action_aux` CE 首步 → 末步 |
|---|---:|---:|
| B / 112 | 0.1641 → 0.3828 | 1.9913 → 1.4457 |
| B / 113 | 0.2188 → 0.4531 | 1.6216 → 1.4133 |
| B / 114 | 0.2031 → 0.3984 | 1.7064 → 1.4504 |
| C / 112 | 0.1641 → 0.3750 | 1.9913 → 1.4381 |
| C / 113 | 0.2188 → 0.4688 | 1.6216 → 1.4067 |
| C / 114 | 0.2031 → 0.4219 | 1.7064 → 1.4417 |

C 臂训练 history：`pred_bridge_active` 均值 0.9900 / 0.9983 / 0.9950（首步 0、末步 1）；`pred_sadl` CE 均值 0.4950 / 0.7527 / 0.7967（末步 0.5022 / 0.5376 / 0.7598）；`pred_sig` 均值 0.4078 / 0.5460 / 0.5672。评估 `pred_bridge_active` 三臂均为 0、`pred_sadl_loss` 三臂均为 0（训练时启用/评估未启用 predictor SADL 的既有诊断口径不变）。

**失败机制（基于实测与代码事实）：**

1. **stop-grad 只移除了 v5 的副作用，没有抬高动作信号。** 去掉 `z_t` 侧辅助梯度后，`z_t` 不再被动作辅助损失扭曲，B 的归一化预测从 v5 的退化（−0.0329）转为 3/3 seeds 改善（+0.02345）；但 `z_{t+1}` 单侧能提供的动作信息更少，头末步准确率 38%–45%、CE 1.41–1.45，`action_explained_latent_variance_fraction ↑` 仅 0.44% → 0.56%（2/3 正向），远低于 G_aux 门槛。**G_aux 仍未通过，“先抬高动作信号再看 SADL 增量”的前提在本路径上未建立。**
2. **SADL@residual 的几何/尺度效应再次没有转化为任务收益（G1 失败）。** C 相对 B：`pred_h_effective_rank ↑` 2.46 → 6.74、`residual_delta_effective_rank ↑` 3.39 → 4.11、`residual_norm_sigreg_loss ↓` 0.263 → 0.196、`residual_sadl_loss ↓` 1.124 → 0.247、原始 `pred_mse_1step ↓` 0.2886 → 0.2473 与 `copy_latent_mse_1step ↓` 0.2906 → 0.2453 同步下降；但归一化 `pred_norm_mse ↓` 3/3 seeds 变差（0.9975 → 1.0131），`pellets ↑` 均值 0.3889 → 0.3750，`z_effective_rank ↑` 1.5387 → 1.5250 与 `pred_z_effective_rank ↑` 1.6255 → 1.6262 基本不变。表示容量/原始尺度变化未转为任务指标，且 C 的 `h_effective_rank` 2.0081 → 2.1542 仍远低于同批 A 的 2.2056。
3. **v6 的 G2 通过与 v5 的 G2 失败说明本轮变化主要来自去掉 `z_t` 副作用，而非 SADL 起效。** B 相对 A 的预测提升（+0.02345）恰好刚过路线阈值 0.02，但规划均值 0.3889 仅略高于随机参考 0.375、远低于 0.75；C 相对 A 的改善（pred +0.00783、plan +0.01389）均远低于路线阈值。SADL@residual 没有在动作条件预测仍接近随机规划的阶段提供可归因的任务增量。

## 5. 成本、完成率与完整性

- 运行：9 个计划 run 全部完成（`completed_runs=9/9`，`completion_rate=1.0`），总 wall time **168.97 s**（上限 900 s，`exceeded=false`）。
- 失败分类：`none=9`，`training_error=0`，`evaluation_error=0`，`budget_exceeded=0`。
- 模型参数总量：三臂每 seed 均为 **219,461**（停止梯度不新增参数；启用 `action_aux` 时 trainer 额外持有 325 个临时头参数，不进入 checkpoint）。
- 每 run 均值（秒）：

| 臂 | train | value_head | diagnostics | plan | total |
|---|---:|---:|---:|---:|---:|
| `rollout` | 12.40 | 0.55 | 0.05 | 2.09 | 15.09 |
| `+ encoder_transition(stop_gt_z_t)` | 13.47 | 0.58 | 0.05 | 2.00 | 16.09 |
| `+ encoder_transition(stop_gt_z_t) + SADL@residual` | 22.51 | 0.54 | 0.05 | 2.04 | 25.14 |

- 每 seed 规划预算：24 episodes × 64 steps = 1536 次决策，每次 `n_samples=64 × n_iters=3 = 192` 个 horizon-4 候选 rollout（沿用既有评估代码，无捷径）。
- 完整性：18 个历史文件 sha256 只读校验全部未变（`screening.json.integrity.historical_hashes` 全部 `unchanged=true`，并已独立复核）：
  - v1–v4 的 13 个文件沿用 v5 报告所列哈希（`screening.json` 逐项 `expected == actual`）：`experiments/sadl_compare/results.json` `342d6273…4096d`、`experiments/latent_planning/results.json` `915c4b7d…7474e1`、`experiments/sadl_trial/results.json` `fc167d39…e0750`、`v2/results.json` `b0b1a20e…cb05`、v3 四个文件 `f3f28a6a…5d79` / `047a057f…ed0d` / `dd28e111…8fbf` / `c3d15273…fe02`、v4 四个文件 `c82666b6…619e` / `255b7712…a768` / `8a69ab80…1859` / `48313375…8437`、`examples/sadl_v4_screen.py` `ef5a7189…b20`。
  - v5 的 5 个文件（本轮新增校验）：
  - `experiments/sadl_trial_v5/screening.json` = `84ee3d7e04bc6bc02534d4d1629bda442190dc3f6129ad566c956197bd2f27f4`
  - `experiments/sadl_trial_v5/screening_protocol.md` = `ae1acf9da9c7c72063a69609dca5e6ea4f73ef514225bad6276061419569a7e6`
  - `experiments/sadl_trial_v5/screening.log` = `56636d9480ec8fdbadc2008b986c727d71e7c447d955bb4f67042e8b66ac0120`
  - `experiments/sadl_trial_v5/report.md` = `094a1a74634e01f2ac9097bfb8542cb4d1f075f309cacd8ad8f57df6a67df8b8`
  - `examples/sadl_v5_screen.py` = `941fc77cb1dc293b881b998af23efbb7baac8a10822d2dbc29cb2b63d1bc3387`

## 6. 结论、SADL 失效环节判断与下一项不同方向的最小方案

**结论：`NO_GO`。** 本轮 9 个有界 run 全部完成且无错误/超时，但预声明 go 判据未通过：`z_t` 侧 stop-grad 使 B 相对 A 的预测/规划不再退化（G2 通过：`pred_norm_mse ↓` 3/3 改善，Δ +0.02345；`pellets ↑` Δ +0.02778），但 `action_explained_latent_variance_fraction ↑` 仅 0.44% → 0.56%（2/3 正向，Δ +0.12 pp；头末步准确率 38%–45%、CE 1.41–1.45），G_aux 失败；SADL@residual 在 B 之上 `pred_norm_mse ↓` 3/3 seeds 变差（Δ −0.01562）、`pellets ↑` Δ −0.01389（C 均值 0.3750 恰为随机参考、远低于 0.75），G1-P/Q 失败。因此不扩批、不运行正式 seeds 0–9，筛选结果不作为正式成绩。

### 6.1 基于 v1–v6 的证据：SADL 在哪一环失效

| 版本 | 接入位置/改动 | 判定 | 关键证据 |
|---|---|---|---|
| v1（`experiments/sadl_trial`，正式 10 seeds 0–9） | SADL 接在编码器/predictor 表示层 | `FAIL` | 两条预注册主指标均未达到稳定改善；SADL 只改善有效秩/容量 |
| v2（`experiments/sadl_trial_v2`，正式 10 seeds 0–9） | 残差 predictor + SADL@residual | `ARCHITECTURE_ONLY` | Gate A 预测改善 10/10（p=0.0009766）全部来自残差架构（baseline→residual Δ +0.0899）；SADL 增量 Gate B 预测 4/10 改善、Δ −0.0046、p=0.7314，规划 6/10、Δ +0.0500、p=0.2021、均值 0.4875 < 0.75 |
| v3（seeds 103–105，筛选） | 修复 `_rollout_branch` 缩放 + rollout + SADL@residual | `NO_GO` | G1 未通过；SADL 仍未带来稳定增量 |
| v4（seeds 106–108，筛选） | predictor `H_pred → a_t` 动作辅助头 + SADL@residual | `NO_GO` | 头准确率 85%–93% 但编码器动作解释方差仅 0.47% → 0.72%（Δ +0.26 pp < 1 pp）；B 相对 A 预测/规划退化；C 在 B 上预测/规划 2/3 方向改善但均值 0.3889 < 0.75，G1/G2 失败 |
| v5（seeds 109–111，筛选） | 编码器转移逆动力学 `[z_t, z_{t+1}] → a_t`（两侧回传）+ SADL@residual | `NO_GO` | 动作解释方差 0.70% → 0.89%（Δ +0.19 pp < 1 pp；头准确率 41%–48%）；B 相对 A 预测退化 −0.0329；C vs B 预测 1/3 改善（Δ +0.0016）、规划 Δ +0.0556、C 均值 0.4861 < 0.75 |
| v6（seeds 112–114，筛选） | `z_t` 侧 stop-grad 的逆动力学 + SADL@residual | `NO_GO` | 动作解释方差 0.44% → 0.56%（Δ +0.12 pp；2/3 正向；头准确率 38%–45%）；B 相对 A 预测 +0.02345（G2 通过）；C vs B 预测 3/3 变差（Δ −0.01562）、规划 Δ −0.01389、C 均值 0.3750 < 0.75 |

**机制判断（基于以上证据的推断，非本轮新实验的因果证明）：**

1. **SADL 本身每次都“起效”在几何上，但从未改变任务归因。** 从 v1 到 v6，SADL 要么在编码器 H→Z、要么在 predictor 的 H_pred→Z_pred / H_pred→Δ 上运行；它每次都能改变有效秩、SIGReg/SADL 损失、残差 RMS/cosine（v6 C：`pred_h_effective_rank ↑` 2.46 → 6.74、`residual_sadl_loss ↓` 1.124 → 0.247），v2 正式 10-seed 中 SADL 增量 Gate B 的 p=0.73/0.20，v4/v5/v6 三次筛选 G1 全部失败。**失效不在“SADL 是否写入表示/梯度是否接通”，而在“SADL 约束的量与任务误差之间没有因果通道”**。
2. **失效环节是动作条件转移预测（action-conditioned transition），而不是表示容量。** 任务瓶颈有两个可测事实：(a) 编码器 latent 中动作可解释的帧间残差方差在所有变体下都 <1%（v4 0.72%、v5 0.89%、v6 0.56%；`action_explained_latent_variance_fraction ↑`），即 online 编码器/预测器的动作条件依赖几乎缺失；(b) 严格视角 latent 规划三臂都在随机参考 0.375 附近（v6 A 0.3611、B 0.3889、C 0.3750，下限 0.75）。动作辅助头（v4 读 H_pred、v5/v6 逆动力学读帧间 z）只是增加一个“解码动作”的读出压力：v4 头准确率 85%–93% 也只把度量抬到 0.72%，v5/v6 帧间头准确率 41%–48% 只抬到 0.89%/0.56%。**让表示“可线性解码动作”不等于让 predictor 的下一状态预测真正依赖动作**。
3. **SADL 的目标函数对动作条件不敏感。** `D(Z)`/`D(Δ)` 与 `S(H, sg(Z))` 是 batch 边际统计（批内分布、协方差/投影、H 到 Z 的回归桥），对“同一 `z_t` 下不同动作应给出不同 `z_{t+1}`”没有项；predictor 输入是 `[z_t, one_hot(a_t)]`，在动作信号几乎未被使用时，边际正则只能把方差沿与动作无关的方向摊开（有效秩上升）。对残差通道 `Δ` 做 NormalizedSIGReg 时，残差 RMS/方差被拉开，但 `copy_latent_mse` 基线相同步变化，归一化预测 `pred_norm_mse` 在 v6 C vs B 甚至 3/3 变差（−0.01562），规划也无增量（Δ −0.01389）。v5 在 `z_t` 侧也回传梯度会扰动主预测（B 相对 A 预测 −0.0329），v6 去掉该副作用后 B 相对 A 预测改善（+0.02345），但 SADL@residual 叠加其上依然没有任务增量——**这直接说明在动作条件动态尚未建立时，继续在同一个几何正则家族内换站点、换梯度侧或调权重，无法把 SADL 转为任务收益**。
4. **结论性判断：** SADL 失效在“几何正则 → 动作条件转移预测”这一环：当前 tiny-jepa 的预测器主要靠复制/状态外推（`copy_latent_mse` 与 `pred_mse` 同量级），动作条件项几近于零，规划在随机参考附近；SADL 只对这一几乎不含任务信号的表示/残差做边际几何整形，因此表示健康改善（有效秩、SIGReg/SADL 损失）无法传导到 `pred_norm_mse ↓` 与 `pellets/episode ↑`。**在动作条件转移预测本身达到可用水平（动作解释方差 ≥1%、规划显著高于随机参考）之前，不应再对同一逆动力学头或同一类 SADL@residual 接入做权重/站点微调。**

### 6.2 下一项不同方向的最小方案（仅提出，不在本轮执行；须先单独预注册协议）

**方案：动作条件反事实（action-swap）预测损失直接约束 predictor 的条件输出分布，再在其上检验 SADL 增量。**

- **方向差异**：v4–v6 的动作辅助都是“从表示读动作”的副头（对表示加压以可解码动作），从未要求 predictor 的输出随动作改变。本方案直接在 predictor 输出端施加动作条件对比损失：对同一 `(z_t, a_t)`，要求真实动作下的预测 `pred(z_t, a_t)` 比错误动作 `pred(z_t, a'_t)` 更接近 stop-grad 的目标 `z_{t+1}`，把梯度的主战场放到“动作 → 下一状态预测”的映射上，而不是动作读出或边际几何。
- **实现最小改动（opt-in，默认关闭）**：在 `tiny_jepa/train.py` 增加 `pred_action_swap=False`（默认）、`action_swap_weight=0.1`、`action_swap_tau=1.0`（默认）；在 `step()` 的采样单步转移 `(ft, fa, fn)` 上用在线编码器 `z_t = enc(ft)` 与 EMA stop-grad 目标 `z*_{t+1} = enc_tgt(fn)`，对 5 个动作 `a∈{0..4}` 各过一次残差 predictor 得 `ẑ_a = pred(z_t, one_hot(a))`，计算 5 类 InfoNCE：`L_swap = −log[ exp(−||ẑ_{a_t} − z*_{t+1}||²/τ) / Σ_a exp(−||ẑ_a − z*_{t+1}||²/τ) ]`，标量损失加 `action_swap_weight * L_swap`；梯度只经 predictor 与在线编码器 `z_t`（目标 `enc_tgt(fn)` stop-grad），不进入 EMA 目标、不施加在 rollout 分支；训练主线仍为 `rollout_steps=4` 的既有目标。与原版/所有现有 opt-in 路径逐位不变（默认关闭）；补有限差分梯度测试、关闭路径金哈希回归测试、默认关闭且无新 checkpoint 键测试。
- **新增参数**：模型参数 **0**（predictor 输入已有 5 维动作 one-hot，只是同一 predictor 多次前向）、trainer 参数 **0**、checkpoint 键 **0**；评估/规划不使用任何新头；训练每步 predictor 前向/反向约 5 次（原 1 次），预计单 run 训练时间增加约 10%–25%（9 run 筛选预计 3–5 分钟，预算仍 `max_seconds=900`）。
- **对照臂（全新 held-out seeds `115,116,117`，三臂，其余配置/评估完全沿用 v6）**：
  - `rollout`（A）；
  - `rollout_action_swap`（B）：`{"pred_residual": true, "rollout_steps": 4, "pred_action_swap": true, "action_swap_weight": 0.1, "action_swap_tau": 1.0}`；
  - `rollout_action_swap_sadl_residual`（C）：B + `{"pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}`。
- **预声明判据（在新协议中写定，不改 v6 阈值）**：沿用 G0（9/9 完成与完整性）、G1-P/Q（C vs B 的 `pred_norm_mse ↓` / `pellets ↑` 路线阈值 0.02 / 0.10、3/3 严格改善、0.75 下限、非劣容差 0.02 / 0.05）、G2（C vs A 与 B vs A 非劣）。动作条件前置判据 `G_swap` 改为直接检验 predictor 条件输出：在固定 held-out 转移上，对每条转移比较真实动作预测 MSE 与 4 个错配动作预测 MSE 的差，定义 `predictor_action_swap_mse_gap ↑ = mean_a'||pred(z,a')−z_next||² − ||pred(z,a_true)−z_next||²`（越大越好）；要求 3/3 seeds `gap > 0` 且 B 均值达到预声明绝对值门槛（建议以 v6 B 臂同一 held-out 上的 gap 分布为基准，在协议中写定一个可区分“动作真正进入预测输出”的阈值，例如均值 `≥ 0.02` 原始 MSE 或归一化 gap `≥ 0.02`，并同时要求 `action_explained_latent_variance_fraction ↑ ≥ 0.01`）。只有 G0 ∧ G_swap ∧ G1 ∧ G2 全过才另行预注册正式 10-seed（0–9）；否则再次停扩。若 `G_swap` 通过但 G1 仍失败，则说明障碍在 SADL 接入表示选择，届时再评估把 SADL 的 demand/supply 接到动作条件预测输出/潜变量转移（而非边际残差）；若 `G_swap` 本身失败，则停止在 SADL 接入层面打转，转而检查规划/价值头与 `pred_norm_mse` 的瓶颈。

## 7. 复现命令

```bash
# 相关测试（只读验证，不修改结果）
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_v2.py -q
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl.py tests/test_sadl_trial.py tests/test_sadl_v2.py tests/test_model.py tests/test_planning.py tests/test_planning_latent.py tests/test_roam.py tests/test_worldgen.py -q

# 本轮 v6 筛选（会重写 screening.json 与 screening.log）
/c/ProgramData/miniforge3/python examples/sadl_v6_screen.py \
  --out experiments/sadl_trial_v6/screening.json \
  2>&1 | tee experiments/sadl_trial_v6/screening.log
```

注：重跑筛选会因 `wall_seconds` 及各阶段耗时字段变化而产生不同的 JSON/日志文件哈希；本轮冻结产物以文首列出的 sha256 为准，不应覆盖原产物后声称复现原哈希。
