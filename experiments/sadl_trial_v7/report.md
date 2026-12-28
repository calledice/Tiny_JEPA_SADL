# SADL v7 筛选报告：pred_action_swap 动作反事实预测与 SADL@residual（seeds 115–117）

- **筛选判定：`NO_GO`**（预声明判据 G_swap、G1-P、G1-Q、G2-a、G2-b 未通过；仅 G0 通过；不启动正式 seeds 0–9，不扩批）。
- 筛选 seeds：`115,116,117`（与此前筛选 100–102、103–105、106–108、109–111、112–114 及正式 0–9 均不重叠）；**本报告是 3-seed 有界筛选结果，不是正式对照成绩**。
- 代码基线：`feature/sadl`，`48440db`（opt-in `pred_action_swap` 实现与测试）→ `8d27b8b`（运行前提交的 v7 预声明协议、标定与筛选脚本）；`screening.json` 记录的环境 `git_commit` 为 `8d27b8bdef099f5bf97fed2ff6089bc2fd094314`。
- 原始结果：`experiments/sadl_trial_v7/screening.json`（sha256 `458e66552cef7c2292d5d2c8b17ed7d5257e5d3d023c0252d1815c358e5c2c9f`）
- 原始日志：`experiments/sadl_trial_v7/screening.log`（sha256 `ed7248847bdde1cfac95b428f0c69fa11104f9df610793589626aa3526b92b15`）
- 预声明协议：`experiments/sadl_trial_v7/screening_protocol.md`（sha256 `b985eb8c2e509d07f3395816c1999c6823900cffe8852fe3a1996d94eb983efb`，写定时间 2026-12-28T10:50:18Z，运行前已提交，运行后未修改；`screening.json` 记录的协议 sha256 与之一致）
- 筛选脚本：`examples/sadl_v7_screen.py`（sha256 `70e7881ff159b16fc094fe6ba30a77ab3e6aa75159888e056ff21651c599385b`，与 `screening.json` 记录一致）
- 门槛标定：`examples/sadl_v7_calibrate.py`（sha256 `17922985e58c948939c2c8cfb7fa391478823633e8acb2ac66eabfa25fa5425b`）→ `experiments/sadl_trial_v7/gap_calibration_v6.json`（sha256 `04f2b7372e4ab298bfb2ae8f83400dcdedd552f56188bd4774ebe81218c7beae`）
- 运行环境：Python 3.12.10，NumPy 2.4.6，Windows-10-10.0.19045-SP0。

事实来源约定沿用前轮：**[论文公式]** SADL 目标 `L = L_task + λ_D D(Z) + λ_S S(H, sg(Z))`；**[项目代码事实]** 本仓库实现与脚本行为；**[实验事实]** 以下均为 `screening.json` 中的实测值。

## 1. 本轮改动与验证

### 1.1 opt-in `pred_action_swap`：残差 predictor 的 5 类动作反事实 InfoNCE（commit `48440db`）

**[项目代码事实]**（`tiny_jepa/train.py`）：

- `_Trainer`、`_run_training`、`train_on_env`、`train_on_data` 新增 `pred_action_swap=False`（默认关闭）、`action_swap_weight=0.1`、`action_swap_tau=1.0`。启用要求 `pred_residual=True`；启用时 `action_swap_weight` 必须有限且 `> 0`，`action_swap_tau` 必须有限且 `> 0`（否则 `ValueError`）；`pred_action_swap=False` 时 weight/tau 惰性，默认关闭不改变任何既有路径。
- 损失 `_action_swap_infonce_loss_and_grad(pred_next, z_target, targets, tau, weight)`：`pred_next` 形状 `(B, A=5, D)`，`z_target` 为 `(B, D)` 且不参与求导，logits `= −||pred(z_t, a) − z*_next||² / τ`（对 D 求和），稳定 log-softmax 后取 batch 平均交叉熵；每样本梯度 `g_pred[b,a] = (softmax_a − 1[a=a_true]) / B · (−2(pred − z*) / τ) · weight`。
- `_action_swap_loss(z, targets, z_target, scale=1.0)`（`_Trainer` 方法）：对采样的单步转移 `(ft, fa, fn)`，取在线编码器 `z = enc(ft)`，对 5 个候选动作 one-hot 逐一拼接并调用 `pred.forward_residual(...)` 得到 5 个预测 next latent；正例为 `zt = enc_tgt(fn)`（EMA 目标编码器，stop-grad，不求导）；保留主预测损失对 predictor 各层的既有梯度，5 个候选反向的 `g_z` 求和、`gW/gb` 跨候选累加后叠加回 predictor；返回 `(loss, g_z, acc)`。
- `step()`：在单步转移上施加一次，权重 `action_swap_weight` 既乘入标量损失也乘入梯度；`g_z` 只加到在线编码器的 `g_enc`（`z_t` 侧），EMA 目标编码器无梯度；`_rollout_branch` 不调用该损失、不接收其梯度；新统计键 `action_swap`（原始 InfoNCE CE）、`action_swap_acc`（5 类准确率）仅在启用时写入训练 history。
- 不新增模型参数/checkpoint 键（predictor 输入已有 5 维 one-hot，只是同一 predictor 多次前向），评估/规划不使用任何新头。

测试命令与结果（本轮重跑）：

```bash
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_v2.py -q
# 33 passed in 3.26s
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl.py tests/test_sadl_trial.py tests/test_sadl_v2.py tests/test_model.py tests/test_planning.py tests/test_planning_latent.py tests/test_roam.py tests/test_worldgen.py -q
# 109 passed, 1 skipped in 6.78s
```

`tests/test_sadl_v2.py` 新增 7 项测试（共 33 项）：

- `test_action_swap_infonce_loss_and_grad_matches_finite_differences`：核心损失对 `pred_next` 的有限差分、权重线性缩放与 `weight=0` 零梯度、等距时任意 τ 均为 `ln 5`、尖锐/平坦 τ 排序、τ 导数解析式对有限差分、形状/目标校验。
- `test_pred_action_swap_validation_and_defaults`：默认值（`False, 0.1, 1.0`）、关闭时参数惰性、要求残差 predictor、weight/tau 非法值（含 nan/inf）报错、不新增参数/checkpoint 键。
- `test_pred_action_swap_loss_grads_match_finite_differences`：对 z 与 predictor 全部层 W/b 的有限差分（在两个层与多个有效索引上）、sentinel 梯度保留并叠加。
- `test_pred_action_swap_full_step_grads_match_finite_differences`：整步 `step()` on/off 差分；EMA 目标梯度全零（确认 stop-grad）；编码器与 predictor 参数差的有限差分与解析一致。
- `test_pred_action_swap_not_applied_in_rollout_branch`：`_rollout_branch` 输出与梯度 on/off 逐位相等；单步 `step()` 仍有 `action_swap` 统计。
- `test_pred_action_swap_train_on_data_smoke_and_model_unchanged`：`train_on_data` 冒烟、history 末项含 `action_swap`/`action_swap_acc`、参数数与 checkpoint 键不变、B/C 权重确实改变。
- `test_pred_action_swap_golden_and_off_paths_unchanged`：金哈希取自 HEAD `110e59f`——`rollout` `3f7baa0fcee5ba4795660b1c1552c28ce19def3ff0b404fe5e1de6f452f36f81`、`rollout+SADL@residual` `31f8057392ab240c627e3ad35a7df012f518175bfc2b73bc4811ba8be96aff66`、v6 `encoder_transition` `bef0b9a0d177c22174ba4ec85bcd733c55b97f56491d2814e7fe5f80f2b2df8b`；显式 `pred_action_swap=False`（weight=0.3, tau=0.5）与 `rollout` 金哈希相同；启用 B/C 确实改变参数。

### 1.2 G_swap 绝对门槛标定（只用 v6 held-out 数据；见协议 §4.1）

`examples/sadl_v7_calibrate.py` 在 v6 seeds `112,113,114` 上按 v6 完全相同的三臂配置重训（`collect_episodes(64,32,seed=12345)`，`steps=600, batch=128, sigreg_m=128`），9/9 个 run 的末步训练 loss 与 v6 `screening.json` 对应值绝对差均为 `0.00e+00`（确认重训模型即 v6 模型），再在 v6 held-out `collect_episodes(16,32,seed=54321)` 上按固定抽样（1024 transitions，`pred_seed=777`）计算 `predictor_action_swap_mse_gap ↑`：

| v6 臂 | seed 112 | seed 113 | seed 114 | mean | sample std (ddof=1) | mean normalized |
|---|---:|---:|---:|---:|---:|---:|
| `rollout`（A） | 0.002836 | 0.003330 | 0.007179 | 0.004448 | 0.002377 | 0.016186 |
| `action_aux(encoder_transition, stop_gt_z_t)`（B） | 0.003666 | 0.003803 | 0.006481 | 0.004650 | 0.001587 | 0.016460 |
| B + `SADL@residual`（C） | 0.002541 | 0.003064 | 0.007209 | 0.004272 | 0.002557 | 0.017416 |

预写规则 `GAP_ABS = ceil(max(0.02, mean_B + 3 × sample_std_B) × 100) / 100` 代入得 `mean_B + 3σ = 0.009412 < 0.02`，下限生效，**`GAP_ABS = 0.02`**（约为 v6 B 均值 gap 的 4.3 倍）。标定过程未运行、未读取任何 v7 seed（115–117）的数据或模型。

### 1.3 筛选臂与固定配置（与预声明协议一致，运行前后未改动）

| 臂名 | `train_on_data` 参数 | 说明 |
|---|---|---|
| `rollout`（A） | `{"pred_residual": true, "rollout_steps": 4}` | 同架构对照 |
| `rollout_action_swap`（B） | `{"pred_residual": true, "rollout_steps": 4, "pred_action_swap": true, "action_swap_weight": 0.1, "action_swap_tau": 1.0}` | 动作反事实预测臂 |
| `rollout_action_swap_sadl_residual`（C） | `{"pred_residual": true, "rollout_steps": 4, "pred_action_swap": true, "action_swap_weight": 0.1, "action_swap_tau": 1.0, "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}` | 候选臂：动作反事实预测 + SADL@residual |

- 训练：`steps=600`，`batch=128`，`lr=3e-4`（Adam），`sigreg_m=128`，`rollout_weight=1.0`，`action_aux=False`；`SADLRegularizer` 内部默认 `ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6`；无早停、无中途调参。
- 数据：训练 `collect_episodes(64,32,seed=12345)`（2048 transitions）；held-out `collect_episodes(16,32,seed=54321)`。
- 评估完全复用既有 verifier/规划协议：预测 1024 transitions、`pred_seed=777`；`action_explained_latent_variance_fraction` / `predictor_action_to_state_variance_ratio` 用既有 `latent_geometry_diagnostics`；`predictor_action_swap_mse_gap ↑` 用同一 1024 抽样、在线编码器 `z_t=enc(ft)`/`z_next=enc(fn)`、5 个候选动作 `err[b,a]=mean_d(pred(z_t,a)_d−z_next_d)²`、`gap=mean_b[mean_{a'≠a_true}err[b,a']−err[b,a_true]]`（每 latent 元素 MSE 单位）；价值头 `sigma=8.0, n_imagined=4000, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64`；规划 `plan_latent_cem` strict view（仅 `encode` + `nets["pred"]`，`allow_reward=False`，不使用 action head 或任何感知头），`horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`，24 episodes × 64 steps，`plan_seed=9000`，决策种子公式不变。
- 运行命令（唯一）：

```bash
/c/ProgramData/miniforge3/python examples/sadl_v7_screen.py \
  --out experiments/sadl_trial_v7/screening.json \
  2>&1 | tee experiments/sadl_trial_v7/screening.log
```

## 2. 预声明 go/no-go 判据核对

记改善量为正 = 前者/候选更好（严格阈值为 `1e-12`）：`gap` 为 `predictor_action_swap_mse_gap ↑`，`frac` 为 `action_explained_latent_variance_fraction ↑`；`imp_gap = gap(B) − gap(A)`；`imp_action = frac(B) − frac(A)`；`imp_pred = pred_norm_mse(B) − pred_norm_mse(C)`；`imp_plan = pellets(C) − pellets(B)`；`C vs A`、`B vs A` 同理。阈值与 `screening_protocol.md` 完全一致，运行后未改动。

| 判据 | 预声明条件 | 实测（seeds 115,116,117） | 结果 |
|---|---|---|---|
| **G0** 完成与完整性 | 9/9 完成，无错误/超时/预算耗尽，历史哈希不变 | 9/9 完成，0 失败，`exceeded=false`，23 个历史文件 sha256 全部未变，协议与脚本 sha256 与运行前一致 | **通过** |
| **G_swap** 动作条件化预测确实抬高（B vs A） | (a) `gap ↑`：3/3 `gap(B) > 1e-12` 且 `mean gap(B) ≥ 0.02`；(b) `frac ↑`：3/3 `imp_action > 1e-12`、`Δ_action ≥ 0.01`、B 均值 `≥ 0.01` | (a) 3/3 `gap(B)` 为正（`0.009157, 0.011853, 0.011708`；A 为 `0.006043, 0.008976, 0.006661`），B−A 3/3 正向（`+0.003113, +0.002876, +0.005047`，均值 `+0.003679`；归一化 gap `3.12% → 4.95%`），但 **B 均值 `0.010906 < 0.02`**；(b) 仅 2/3 为正（`−0.000349, +0.000114, +0.003104`），`Δ_action = +0.000956 < 0.01`，B 均值 `0.006202 < 0.01`（A 均值 `0.005246`） | **未通过** |
| **G1-P** SADL 增量-预测路线（C vs B） | 3/3 `imp_pred > 1e-12`；`Δ_pred ≥ 0.02`；`Δ_plan ≥ −0.05` | 3/3 为正（`+0.011024, +0.004968, +0.021346`），但 `Δ_pred = +0.012446 < 0.02`；且 `Δ_plan = −0.263889 < −0.05` | **未通过** |
| **G1-Q** SADL 增量-规划路线（C vs B） | 3/3 `imp_plan > 1e-12`；`Δ_plan ≥ 0.10`；C 均值 `≥ 0.75`；`Δ_pred ≥ −0.02` | 0/3 为正（`−0.1250, −0.3333, −0.3333`，3/3 变差）；`Δ_plan = −0.263889 < 0.10`；C 均值 `0.319444 < 0.75`；`Δ_pred = +0.012446 ≥ −0.02` | **未通过** |
| **G2-a** 候选 vs rollout 非劣（C vs A） | `Δ_pred_CA ≥ −0.02`、`Δ_plan_CA ≥ −0.05`，且至少一项严格 > 0 | `Δ_pred_CA = −0.028095 < −0.02`（`−0.023429, −0.029137, −0.031717`，3/3 变差）；`Δ_plan_CA = −0.194444 < −0.05`（`−0.375, −0.125, −0.083333`） | **未通过** |
| **G2-b** action-swap 对照保护（B vs A） | `Δ_pred_BA ≥ −0.02`、`Δ_plan_BA ≥ −0.05` | `Δ_pred_BA = −0.040541 < −0.02`（`−0.034453, −0.034105, −0.053064`，3/3 变差）；`Δ_plan_BA = +0.069444 ≥ −0.05`（`−0.25, +0.208333, +0.25`） | **未通过** |
| **总判定** | G0 ∧ G_swap ∧ G1 ∧ G2 | G_swap、G1-P、G1-Q、G2-a、G2-b 不成立 | **`NO_GO`** |

`decision.basis`：`pre-declared go criteria not met: G_swap action-conditioned prediction, G1 SADL incremental (Gate B precursor), G2 pipeline/control guard; do not run formal seeds`。**因此没有运行任何正式 seeds 0–9 的 v7 训练，也没有扩批。**

## 3. 主指标结果（3 seeds 均值 ± 样本 std）

| 指标（方向） | `rollout`（A） | `+ pred_action_swap`（B） | `+ pred_action_swap + SADL@residual`（C） |
|---|---:|---:|---:|
| `pred_norm_mse ↓` | **0.9869 ± 0.0237** | 1.0274 ± 0.0338 | 1.0150 ± 0.0278 |
| `latent_value_cem_pellets_per_episode ↑` | 0.5139 ± 0.2295 | **0.5833 ± 0.1102** | 0.3194 ± 0.0962 |
| `latent_value_cem_mean_distance_px ↓` | **14.7008 ± 0.5408** | 14.9019 ± 1.2655 | 14.9494 ± 0.8758 |
| `predictor_action_swap_mse_gap ↑` | 0.007227 ± 0.001546 | **0.010906 ± 0.001517** | 0.010745 ± 0.001968 |
| `predictor_action_swap_mse_gap_normalized ↑` | 0.031187 ± 0.006167 | 0.049517 ± 0.010868 | **0.053641 ± 0.015300** |
| `action_explained_latent_variance_fraction ↑` | 0.005246 ± 0.002892（0.52%） | 0.006202 ± 0.004767（0.62%） | **0.008057 ± 0.007053（0.81%）** |
| `predictor_action_to_state_variance_ratio ↑` | 0.005367 ± 0.000764 | 0.008280 ± 0.000618 | **0.009736 ± 0.000802** |

分 seed 配对改善量（正 = 改善）：

| seed | B−A `gap` 改善 ↑ | B−A `action_frac` 改善 ↑ | C−B `pred_norm_mse` 改善 ↑ | C−B `pellets` 改善 ↑ | C−A `pred_norm_mse` 改善 ↑ | C−A `pellets` 改善 ↑ | B−A `pred_norm_mse` 改善 ↑ | B−A `pellets` 改善 ↑ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 115 | +0.003113 | −0.000349 | +0.011024 | −0.1250 | −0.023429 | −0.3750 | −0.034453 | −0.2500 |
| 116 | +0.002876 | +0.000114 | +0.004968 | −0.3333 | −0.029137 | −0.1250 | −0.034105 | +0.2083 |
| 117 | +0.005047 | +0.003104 | +0.021346 | −0.3333 | −0.031717 | −0.0833 | −0.053064 | +0.2500 |
| **均值** | **+0.003679** | **+0.000956** | **+0.012446** | **−0.263889** | **−0.028095** | **−0.194444** | **−0.040541** | **+0.069444** |

分 seed 原始值（主指标）：

| seed | A `pred_norm` ↓ | B `pred_norm` ↓ | C `pred_norm` ↓ | A `pellets` ↑ | B `pellets` ↑ | C `pellets` ↑ | A `gap` ↑ | B `gap` ↑ | C `gap` ↑ | A `action_frac` ↑ | B `action_frac` ↑ | C `action_frac` ↑ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 115 | 0.9646 | 0.9990 | 0.9880 | 0.7500 | 0.5000 | 0.3750 | 0.006043 | 0.009157 | 0.008893 | 0.003304 | 0.002955 | 0.003159 |
| 116 | 0.9843 | 1.0184 | 1.0135 | 0.5000 | 0.7083 | 0.3750 | 0.008976 | 0.011853 | 0.010530 | 0.003863 | 0.003977 | 0.004870 |
| 117 | 1.0118 | 1.0649 | 1.0435 | 0.2917 | 0.5417 | 0.2083 | 0.006661 | 0.011708 | 0.012812 | 0.008570 | 0.011674 | 0.016141 |

要点（3-seed 筛选观察，不作统计显著性结论）：

- **`pred_action_swap` 确实把动作信号写进了 predictor 输出，但绝对效应未达预声明门槛（G_swap 失败）。** B 的 `predictor_action_swap_mse_gap ↑` 3/3 seeds 高于 A（0.007227 → 0.010906，Δ +0.003679，相对 +50.9%；归一化 gap 3.12% → 4.95%，相对 +58.8%），训练末步 5 类动作判别准确率 0.469–0.492（随机 0.20）、CE 1.376–1.422（`ln 5 = 1.609`），`predictor_action_to_state_variance_ratio ↑` 3/3 上升（0.005367 → 0.008280，+54%）。但 B 均值 gap **0.010906 仅为 `GAP_ABS = 0.02` 的 54.5%**；同时编码器动作可解释方差 `action_explained_latent_variance_fraction ↑` 仅 0.52% → 0.62%（2/3 正向，Δ +0.096 pp < 1 pp，B 均值 0.62% < 1%）。
- **动作条件化以归一化预测退化为代价，且没有转化为规划收益。** B 相对 A：`pred_norm_mse ↓` 3/3 seeds 变差（0.9869 → 1.0274，Δ −0.040541，超出 −0.02 非劣容差；原始 `pred_mse_1step ↓` 基本持平 0.2293 → 0.2289，但 `copy_latent_mse_1step ↓` 从 0.2328 降到 0.2234，归一化分母变小放大了退化）；`pellets/episode ↑` 均值 0.5139 → 0.5833（2/3 上升、1/3 下降）但 B 均值仍远低于 0.75 下限，且 `mean_distance_px ↓` 略升（14.70 → 14.90）。
- **SADL@residual 在 B 之上预测仅小幅且未达阈值的改善，规划 3/3 seeds 变差（G1-P/Q 失败）。** C vs B：`pred_norm_mse ↓` 3/3 seeds 改善（1.0274 → 1.0150，Δ +0.012446 < 0.02 路线阈值；原始 `pred_mse_1step ↓` 0.2289 → 0.2068，但 copy 基线同步 0.2234 → 0.2041）；`pellets/episode ↑` 3/3 seeds 变差（0.5833 → 0.3194，Δ −0.263889；C 均值 0.3194 低于随机参考 0.375，更远低于 0.75 下限）。
- **C 与 B 相对 A 的归一化预测均退化（G2 失败）。** C vs A：`pred_norm_mse ↓` 3/3 变差（Δ −0.028095 超出 −0.02），`pellets ↑` 3/3 变差（Δ −0.194444 超出 −0.05）；B vs A：`pred_norm_mse ↓` 3/3 变差（Δ −0.040541 超出 −0.02）。G2 两项均不通过。
- **三臂规划均值仍全部低于 0.75 下限**：A 0.5139、B 0.5833、C 0.3194；A/B 均值高于随机参考 0.375 但 C 均值低于 0.375；B 的 0.75 下限仍未达到。

## 4. 次要诊断与失败机制

| 指标（方向） | `rollout`（A） | `+ pred_action_swap`（B） | `+ pred_action_swap + SADL@residual`（C） |
|---|---:|---:|---:|
| `pred_mse_1step ↓`（原始尺度） | 0.2293 ± 0.0226 | 0.2289 ± 0.0180 | **0.2068 ± 0.0148** |
| `copy_latent_mse_1step ↓`（原始尺度） | 0.2328 ± 0.0276 | 0.2234 ± 0.0242 | **0.2041 ± 0.0199** |
| `predictor_action_swap_true_mse ↓` | 0.2293 ± 0.0226 | 0.2289 ± 0.0180 | **0.2068 ± 0.0148** |
| `predictor_action_swap_other_mse ↓` | 0.2366 ± 0.0233 | 0.2399 ± 0.0174 | **0.2175 ± 0.0129** |
| `value_real_corr ↑` | **0.5870 ± 0.0268** | 0.5480 ± 0.0601 | 0.5663 ± 0.0583 |
| `value_imag1_corr ↑` | 0.4235 ± 0.1077 | 0.4272 ± 0.0988 | **0.4328 ± 0.0763** |
| `h_effective_rank ↑` | 2.3151 ± 0.6250 | 2.4587 ± 0.6385 | **2.5716 ± 0.5304** |
| `z_effective_rank ↑` | 1.7226 ± 0.3398 | 1.8638 ± 0.3075 | **1.9063 ± 0.3036** |
| `pred_z_effective_rank ↑` | 1.8138 ± 0.3690 | 1.9867 ± 0.3419 | **2.0296 ± 0.3420** |
| `pred_h_effective_rank ↑` / `residual_h_effective_rank ↑` | 4.2248 ± 2.4889 | 5.0091 ± 2.9868 | **9.9969 ± 2.1114** |
| `residual_delta_effective_rank ↑` | 4.7239 ± 0.5186 | 5.7300 ± 0.4982 | **7.1161 ± 0.9363** |
| `k ↑`（编码器桥系数） | 0.1437 ± 0.0159 | 0.1490 ± 0.0162 | **0.1566 ± 0.0085** |
| `q ↑`（编码器桥残差） | 0.0576 ± 0.0628 | 0.0704 ± 0.0643 | **0.0861 ± 0.0765** |
| `pred_k ↑`（predictor 桥系数） | 0.2538 ± 0.1053 | 0.2728 ± 0.1039 | **0.4067 ± 0.0464** |
| `pred_q ↑`（predictor 桥残差） | 0.1217 ± 0.1052 | **0.1400 ± 0.1210** | 0.1333 ± 0.1151 |
| `residual_norm_sigreg_loss ↓` | 0.1863 ± 0.0219 | 0.1809 ± 0.0106 | **0.1166 ± 0.0090** |
| `residual_sadl_loss ↓`（评估诊断，非 A/B 训练项） | 1.0982 ± 1.1045 | 0.9687 ± 0.9298 | **0.3178 ± 0.1504** |
| `residual_latent_rms`（尺度诊断，无方向） | 1.5367 ± 0.0667 | 1.5086 ± 0.0547 | 1.4352 ± 0.0101 |
| `residual_rms`（尺度诊断，无方向） | 0.2184 ± 0.0019 | 0.2390 ± 0.0035 | 0.2149 ± 0.0045 |
| `residual_latent_cosine`（诊断，无固定方向） | −0.4480 ± 0.0456 | −0.5028 ± 0.0358 | −0.4631 ± 0.0453 |
| `residual_bridge_active ↑`（评估几何） | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

`action_swap` 训练末步诊断（仅 B/C 臂；来自 `screening.log` 的末步打印；随机基线准确率 0.20、`ln 5 = 1.609`）：

| 臂 / seed | 末步 `action_swap_acc` | 末步 `action_swap` CE |
|---|---:|---:|
| B / 115 | 0.4766 | 1.4216 |
| B / 116 | 0.4922 | 1.4119 |
| B / 117 | 0.4688 | 1.3759 |
| C / 115 | 0.5156 | 1.3775 |
| C / 116 | 0.5234 | 1.4360 |
| C / 117 | 0.5078 | 1.3588 |

C 臂训练 history 汇总：`pred_bridge_active` 均值 0.9800 / 0.9867 / 0.9683（首步 0、末步 1）；`pred_sadl` 首步 → 末步 0 → 0.3988 / 0 → 0.8307 / 0 → 0.6495（均值 0.3885 / 0.8289 / 0.5968）；`pred_sig` 首步 → 末步 1.5577 → 0.1721 / 1.7074 → 0.1443 / 1.8560 → 0.2285（均值 0.4240 / 0.4647 / 0.3637）。评估 `pred_bridge_active` 三臂均为 0、`pred_sadl_loss` 三臂均为 0（沿用既有评估口径：评估未启用 predictor SADL）。

**失败机制（基于实测与代码事实）：**

1. **`pred_action_swap` 把动作信息写进了 predictor 输出，但没有形成足够强的动作条件转移，也没有抬高编码器动作可解释方差。** B 相对 A 的 held-out `gap ↑` 3/3 上升（+50.9% 相对值）、归一化 gap 3.12% → 4.95%、`predictor_action_to_state_variance_ratio ↑` +54%、训练 5 类判别准确率 0.469–0.492（远高于随机 0.20），说明损失与梯度链路按设计工作；但 B 均值 gap 0.010906 未达预声明 `GAP_ABS = 0.02`（54.5%），且 `action_explained_latent_variance_fraction ↑` 仅 0.52% → 0.62%（2/3 正向、均值未达 1%）。即：预测器输出端的动作敏感性增长约 50%，但编码器表示本身仍几乎不携带“给定 z_t 后下一帧动作可解释残差”（<1%），并且预测器对动作的区分仍远弱于对状态的拷贝（原始 `pred_mse_1step ↓` 0.2289 与 `copy_latent_mse_1step ↓` 0.2234 同量级，归一化预测 1.027 甚至略差于纯拷贝）。
2. **动作条件化伴随归一化预测退化，SADL@residual 的几何改善再次没有转为任务收益（G1/G2 失败）。** B 的 `pred_norm_mse ↓` 相对 A 3/3 seeds 变差（Δ −0.040541），虽然原始 `pred_mse_1step ↓` 几乎不变（0.2293 → 0.2289），但 copy 基线降低了 0.0094；说明 action-swap 梯度使编码器/残差的时序变化更平滑，同时没有改善（甚至略降）相对拷贝的增量预测能力。C 相对 B 的 `pred_h_effective_rank ↑` 5.01 → 10.00、`residual_delta_effective_rank ↑` 5.73 → 7.12、`k/pred_k ↑` 0.149/0.273 → 0.157/0.407、`residual_norm_sigreg_loss ↓` 0.181 → 0.117、`residual_sadl_loss ↓` 0.969 → 0.318，原始 `pred_mse_1step ↓` 0.2289 → 0.2068、`copy_latent_mse_1step ↓` 0.2234 → 0.2041；但这些容量/几何与原始尺度变化只换来 `pred_norm_mse ↓` 3/3 小幅改善（Δ +0.012446 < 0.02），同时 `pellets/episode ↑` 3/3 明显变差（0.5833 → 0.3194，Δ −0.263889，低于随机参考 0.375）。C 相对 A 的 `pred_norm_mse ↓` 3/3 变差（Δ −0.028095 超出 −0.02）、`pellets ↑` 变差（Δ −0.194444），G2-a 失败；B 相对 A 的 `pred_norm_mse ↓` 3/3 变差（Δ −0.040541），G2-b 失败。
3. **规划瓶颈仍独立存在：三臂规划均值全部低于 0.75 下限，价值头想象相关性仅 ~0.42–0.43。** `value_imag1_corr ↑` A 0.4235、B 0.4272、C 0.4328，`value_real_corr ↑` 0.5480–0.5870；严格视角 `pellets/episode ↑` A 0.5139、B 0.5833、C 0.3194，均低于 0.75（C 甚至低于随机参考 0.375）。SADL@residual 提高了 `pred_h_effective_rank ↑` 与 `pred_k ↑`，但没有改善 `value_imag1_corr ↑` 或规划，进一步支持“几何正则与任务误差之间缺少因果通道”的判断。

## 5. 成本、完成率与完整性

- 运行：9 个计划 run 全部完成（`completed_runs=9/9`，`completion_rate=1.0`），总 wall time **167.89 s**（上限 900 s，`exceeded=false`）。
- 失败分类：`none=9`，`training_error=0`，`evaluation_error=0`，`budget_exceeded=0`。
- 模型参数总量：三臂每 seed 均为 **219,461**（`pred_action_swap` 不新增模型参数、checkpoint 键或 trainer 头参数）。
- 每 run 均值（秒）：

| 臂 | train | value_head | diagnostics | plan | total |
|---|---:|---:|---:|---:|---:|
| `rollout` | 12.99 | 0.61 | 0.07 | 1.97 | 15.63 |
| `+ pred_action_swap` | 13.18 | 0.55 | 0.06 | 2.06 | 15.85 |
| `+ pred_action_swap + SADL@residual` | 21.78 | 0.56 | 0.07 | 2.07 | 24.48 |

- 每 seed 规划预算：24 episodes × 64 steps = 1536 次决策，每次 `n_samples=64 × n_iters=3 = 192` 个 horizon-4 候选 rollout（沿用既有评估代码，无捷径）。
- 完整性：23 个历史文件 sha256 只读校验全部未变（`screening.json.integrity.historical_hashes` 全部 `unchanged=true`，并已独立复核）；本轮新增校验 v6 的 5 个文件：
  - `experiments/sadl_trial_v6/screening.json` = `4cf8c4a60d930146289fc065264bafee8dc9171d6ca5161fdf4a768ff19bd551`
  - `experiments/sadl_trial_v6/screening_protocol.md` = `37015c71d0660a7dec27cab1e9ac0e7293bef92bd36d5dbebec5f70b4382b5ca`
  - `experiments/sadl_trial_v6/screening.log` = `6d3fccf57301ca8db3c265e8fda1cc25999825c2423d0a7c2b17d45bf6aee7be`
  - `experiments/sadl_trial_v6/report.md` = `49d3db9336cc46cf9e979eb456d2c655dd372b189c6fd80571759650716f23af`
  - `examples/sadl_v6_screen.py` = `2684b7d27b38ab511e270ee44e19e9c9665cb5f0aca469f4798c2863ce2f484f`
- 协议与脚本完整性：`screening.json.screening_protocol_sha256` 与实际文件 sha256 一致（`b985eb8c…983efb`），`script_sha256` 与 `examples/sadl_v7_screen.py` 一致（`70e7881f…99385b`）；协议提交后未再修改。
- **记录项偏差（如实披露）**：协议 §2 要求每个 run 的 `train_history_summary` 含 `action_swap`、`action_swap_acc`，但 `examples/sadl_v2_compare.py` 的 `HISTORY_KEYS` 白名单未包含这两个新键，导致 `screening.json.train_history_summary` 中缺失它们（含首步/均值）；仅 `screening.log` 保留了末步 `swap_acc`/`swap_loss`（上表已列）。该缺口只影响训练过程诊断记录，不影响任何判据计算（G_swap 只用 held-out 的 gap 与 action fraction）；运行后未修改脚本或结果。

## 6. 结论、SADL 失效环节判断与下一项动作

**结论：`NO_GO`。** 本轮 9 个有界 run 全部完成且无错误/超时，但预声明 go 判据未通过：`pred_action_swap` 使 B 的动作反事实 `gap ↑` 3/3 seeds 高于 A（0.007227 → 0.010906，+50.9% 相对）且训练末步判别准确率 0.469–0.492，但 B 均值 gap 0.010906 仅为绝对门槛 `GAP_ABS = 0.02` 的 54.5%，`action_explained_latent_variance_fraction ↑` 仅 0.52% → 0.62%（2/3 正向，Δ +0.096 pp），G_swap 失败；B 相对 A 的 `pred_norm_mse ↓` 3/3 变差（Δ −0.040541）导致 G2-b 失败；SADL@residual 在 B 之上 `pred_norm_mse ↓` 3/3 改善但 Δ +0.012446 < 0.02，且 `pellets/episode ↑` 3/3 变差（Δ −0.263889，C 均值 0.3194 < 0.75），G1-P/Q 失败；C 相对 A 预测与规划均退化，G2-a 失败。**因此不扩批、不运行正式 seeds 0–9，筛选结果不作为正式成绩。**

### 6.1 基于 v1–v7 的证据：SADL 在哪一环失效

| 版本 | 接入位置/改动 | 判定 | 关键证据 |
|---|---|---|---|
| v1（正式 10 seeds 0–9） | SADL 接在编码器/predictor 表示层 | `FAIL` | 两条预注册主指标均未稳定改善；SADL 只改善有效秩/容量 |
| v2（正式 10 seeds 0–9） | 残差 predictor + SADL@residual | `ARCHITECTURE_ONLY` | Gate A 预测改善 10/10 全部来自残差架构（Δ +0.0899）；SADL 增量 Gate B 预测 4/10、Δ −0.0046、p=0.7314，规划 6/10、Δ +0.0500、p=0.2021、均值 0.4875 < 0.75 |
| v3（seeds 103–105，筛选） | 修复 `_rollout_branch` 缩放 + rollout + SADL@residual | `NO_GO` | G1 未通过；SADL 仍未带来稳定增量 |
| v4（seeds 106–108，筛选） | predictor `H_pred → a_t` 动作辅助头 + SADL@residual | `NO_GO` | 头准确率 85%–93% 但编码器动作解释方差仅 0.47% → 0.72%（Δ +0.26 pp < 1 pp）；B 相对 A 预测/规划退化；C 在 B 上预测/规划 2/3 方向改善但均值 0.3889 < 0.75，G1/G2 失败 |
| v5（seeds 109–111，筛选） | 编码器转移逆动力学 `[z_t, z_{t+1}] → a_t`（两侧回传）+ SADL@residual | `NO_GO` | 动作解释方差 0.70% → 0.89%（Δ +0.19 pp < 1 pp；头准确率 41%–48%）；B 相对 A 预测退化 −0.0329；C vs B 预测 1/3 改善（Δ +0.0016）、规划 Δ +0.0556、C 均值 0.4861 < 0.75 |
| v6（seeds 112–114，筛选） | `z_t` 侧 stop-grad 的逆动力学 + SADL@residual | `NO_GO` | 动作解释方差 0.44% → 0.56%（Δ +0.12 pp；2/3 正向）；B 相对 A 预测 +0.02345（G2 通过）；C vs B 预测 3/3 变差（Δ −0.01562）、规划 Δ −0.01389、C 均值 0.3750 < 0.75 |
| v7（seeds 115–117，筛选） | predictor 输出端 5 类动作反事实 InfoNCE（`pred_action_swap`）+ SADL@residual | `NO_GO` | `gap ↑` A 0.007227 → B 0.010906（3/3 上升，+50.9% 相对）但 < `GAP_ABS = 0.02`；`action_frac ↑` 0.52% → 0.62%（2/3 正向，+0.096 pp）；B 相对 A `pred_norm_mse ↓` 3/3 变差（Δ −0.040541）；C vs B 预测 3/3 改善（Δ +0.012446 < 0.02）、规划 3/3 变差（Δ −0.263889，C 均值 0.3194 < 0.75） |

**机制判断（基于以上证据的推断，非本轮新实验的因果证明）：**

1. **动作条件化通道这次被直接训练（`gap ↑` 3/3 上升、判别准确率 ~0.48、`predictor_action_to_state_variance_ratio ↑` +54%），但量级仍不足以跨越任务瓶颈。** `pred_action_swap` 把动作信息写入了 predictor 的 5 个候选输出，但 held-out gap 只有 0.0109（约为 copy MSE 的 4.95% 归一化），且编码器 `action_explained_latent_variance_fraction ↑` 仍在 1% 以下。动作信息主要停留在 predictor 输出端的相对排序，而没有让 `z_t → z_{t+1}` 的转移在表示层面变得强动作条件；同时它对主预测产生副作用：B 相对 A 归一化预测 3/3 变差（−0.0405），原始 MSE 持平而 copy 基线降低。
2. **SADL@residual 依然是“几何起效、任务无效”。** C 相对 B：`pred_h_effective_rank ↑` 5.01 → 10.00、`residual_delta_effective_rank ↑` 5.73 → 7.12、`pred_k ↑` 0.273 → 0.407、`residual_sadl_loss ↓` 0.969 → 0.318、`residual_norm_sigreg_loss ↓` 0.181 → 0.117，`pred_norm_mse ↓` 3/3 改善但 Δ +0.012446 < 0.02；与此同时 `pellets/episode ↑` 3/3 变差（0.5833 → 0.3194，低于随机参考 0.375），`value_imag1_corr ↑` 仅 0.4272 → 0.4328。**表示容量/几何的改善没有传导到规划。**
3. **规划/价值头瓶颈独立于动作条件化。** 三臂 `value_imag1_corr ↑` 0.4235–0.4328、`value_real_corr ↑` 0.5480–0.5870，`pellets/episode ↑` 均值 0.5139 / 0.5833 / 0.3194，全部低于 0.75 下限；即使 B 的 `pred_norm_mse ↓` 最差（1.0274），其 `pellets ↑` 均值仍最高（0.5833，但方差大、seed 115 为 0.5），说明规划表现与预测归一化指标并未稳定对齐，价值头/规划/预测各自都可能构成瓶颈。
4. **按预声明失败分支：G_swap 失败意味着不再继续在 SADL 接入层打转。** v4–v7 连续四次改变动作辅助/反事实目标后，动作信号仍未达到预声明水平（动作解释方差 <1%、gap <0.02），而 SADL@residual 在所有版本中只改变有效秩/桥变量/SIGReg 损失，从未在 Gate B 产生任务增量。继续换 SADL 站点或权重缺乏证据支持；应先定位规划/价值头与预测瓶颈。

### 6.2 下一项动作（按预声明分支：G_swap 失败 → 停止 SADL 接入迭代，定位规划/价值头与预测瓶颈）

**最小诊断方案（仅提出，不在本轮执行；不训练新模型、不运行新 seeds）：** 用已有评估协议在 v7 的 9 个模型（或重训固定 seeds 115–117）上做规划/价值头瓶颈分解：

1. **价值头分解**：在 held-out 真实 latent、1 步 imagined latent、4 步 rollout latent 上分别计算价值头与真实 nearness 的相关系数（`value_real_corr ↑`、`value_imag1_corr ↑` 及多步相关性）、排序质量（如 Spearman/Kendall）与校准误差；判断 `value_imag1_corr ≈ 0.42–0.43` 是价值头泛化瓶颈还是预测 latent 分布漂移导致。
2. **规划器分解**：保持 `plan_latent_cem` 候选采样与预算不变，分别替换评分来源为（i）真实环境 nearness（上限参照）、（ii）真实 next-frame 编码 latent 的 value（排除预测误差）、（iii）当前 predictor 的 latent 预测 + value（现状），对比 `pellets/episode ↑` 与 `mean_distance_px ↓`；直接量化“预测误差 vs 价值头误差 vs CEM 搜索/预算”各自造成的规划损失。
3. **预测瓶颈分解**：报告多种子下 `pred_mse_1step ↓` 与 `copy_latent_mse_1step ↓` 的差（当前 A 比拷贝好 0.0034，B 比拷贝差 0.0056，C 比拷贝差 0.0027；归一化 `pred_norm_mse ↓` 分别为 0.9869、1.0274、1.0150）、不同 horizon 的误差累积曲线与动作条件 gap 随 horizon 的变化，确认预测器是否本质上是拷贝外推、动作条件是否足以支撑 horizon-4 规划。

诊断结果将决定下一项训练动作（例如改 predictor 结构/多步训练目标，或改价值头/规划评分，而非继续 SADL 接入微调）。在诊断结论与新预注册之前，**不运行正式 seeds 0–9，也不提交新的 SADL 接入臂**。

## 7. 复现命令

```bash
# 相关测试（只读验证，不修改结果）
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_v2.py -q
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl.py tests/test_sadl_trial.py tests/test_sadl_v2.py tests/test_model.py tests/test_planning.py tests/test_planning_latent.py tests/test_roam.py tests/test_worldgen.py -q

# 门槛标定（只用 v6 seeds 112–114 与 v6 held-out；会写 gap_calibration_v6.json）
/c/ProgramData/miniforge3/python examples/sadl_v7_calibrate.py

# 本轮 v7 筛选（会重写 screening.json 与 screening.log）
/c/ProgramData/miniforge3/python examples/sadl_v7_screen.py \
  --out experiments/sadl_trial_v7/screening.json \
  2>&1 | tee experiments/sadl_trial_v7/screening.log
```

注：重跑筛选会因 `wall_seconds` 及各阶段耗时字段变化而产生不同的 JSON/日志文件哈希；本轮冻结产物以文首列出的 sha256 为准，不应覆盖原产物后声称复现原哈希。
