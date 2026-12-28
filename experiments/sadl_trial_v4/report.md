# SADL v4 筛选报告：action_aux 与 SADL@residual（seeds 106–108）

- **筛选判定：`NO_GO`**（预声明判据 G_aux、G1、G2 均未通过；不启动正式 seeds 0–9，不扩批）。
- 筛选 seeds：`106,107,108`（与此前筛选 100–102、103–105 及正式 0–9 均不重叠）；**本报告是 3-seed 有界筛选结果，不是正式对照成绩**。
- 代码基线：`feature/sadl`，`27d19c5`（`action_aux` 实现与测试）→ `f70b5e9`（运行前提交的 v4 预声明协议与筛选脚本）；`screening.json` 记录的环境 `git_commit` 为 `f70b5e92b3bd19c7a2c649f451bd67d5950a50de`。
- 原始结果：`experiments/sadl_trial_v4/screening.json`（sha256 `c82666b603da06d6e38b23092f8c91a3f0f45fc6458dff363396464ca84a619e`）
- 原始日志：`experiments/sadl_trial_v4/screening.log`（sha256 `8a69ab80a89e8e4f330acfad0dadabe46c51d2917c330c6ffcdcde2ecf021859`）
- 预声明协议：`experiments/sadl_trial_v4/screening_protocol.md`（sha256 `255b77127a9d95ef98fd9f19906a7c23daf1d12a3f038c22921a0c58b383a768`，写定时间 2026-12-28T10:17:53Z，运行前已提交，运行后未修改；`screening.json` 记录的协议 sha256 与之一致）
- 筛选脚本：`examples/sadl_v4_screen.py`（sha256 `ef5a7189491b3ddfd619abff2eae494f675963dbfb3ad6aa0133b33b0dd55b20`，与 `screening.json` 记录一致）
- 运行环境：Python 3.12.10，NumPy 2.4.6，Windows-10-10.0.19045-SP0。

事实来源约定沿用前轮：**[论文公式]** SADL 目标 `L = L_task + λ_D D(Z) + λ_S S(H, sg(Z))`；**[项目代码事实]** 本仓库实现与脚本行为；**[实验事实]** 以下均为 `screening.json` 中的实测值。

## 1. 本轮改动与验证

### 1.1 `action_aux`：默认关闭的 `H_pred` 动作条件辅助头（commit `27d19c5`）

**[项目代码事实]**（`tiny_jepa/train.py`）：

- 新增 opt-in 参数 `action_aux=False`（默认关闭）与 `action_aux_weight=0.1`（默认权重）；`action_aux_weight < 0` 报错，`action_aux=True` 要求 `action_aux_weight > 0`。
- 启用时 `_Trainer` 自持一个线性辅助头 `Linear(H_pred(64) → n_actions(5))`（固定初始化种子 0 的独立 RNG，不触碰模型/数据采样随机流；头自身 325 个参数）。该头**不在** `model.nets` 中，不新增模型参数或 checkpoint 键；模型参数总量三臂均为 `219,461`；评估/规划阶段不使用该头。
- 损失：交叉熵 `CE(head(H_pred), a_t)`，同时施加在 `step()` 的单步 predictor 站点 `pred_h` 和 `_rollout_branch` 每个 rollout 步的 `H_pred`（对 `fa_seq[:, k]`）；rollout 侧对 `H` 步取均匀平均 `1/H`（不随 MSE 的 `0.9` 衰减）。标量损失加 `action_aux_weight * (loss_action + loss_roll_action)`；对应梯度以同系数进入 `H_pred` 隐藏站点（与 SADL hidden-site 梯度相加），头的梯度跨 rollout 步累加后与单步头梯度相加。训练 stats 仅在启用时新增 `action_aux`（单步 CE + rollout 均值 CE 之和，未乘权重）与 `action_aux_acc`（单步训练准确率）。
- 新增 `_cross_entropy_loss_and_grad`（float64 softmax/log-softmax 的均值 CE，返回 float32 的 logits 梯度与概率）。
- `action_aux` 与 `action_aux_weight` 已透传至 `_run_training`、`train_on_data`、`train_on_env`。

测试命令与结果（本轮重跑）：

```bash
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_v2.py -q
# 16 passed in 1.12s
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_v2.py tests/test_sadl_trial.py tests/test_sadl.py tests/test_planning_latent.py tests/test_model.py tests/test_planning.py -q
# 77 passed, 1 skipped in 3.99s
```

`tests/test_sadl_v2.py` 新增/更新的检查：

- `test_cross_entropy_loss_and_grad_matches_finite_differences`：CE 解析梯度与有限差分一致。
- `test_action_aux_head_gradient_and_validation`：头梯度有限差分一致；`action_aux_weight` 参数校验。
- `test_rollout_branch_action_aux_gradients_match_finite_differences`：对 `gz0`、predictor 权重、头 `W/b` 做有限差分检查，并验证仿真中头梯度在单步 + rollout 之间正确保留与累加。
- `test_action_aux_train_on_data_smoke_and_model_unchanged`：`train_on_data(action_aux=True)` 冒烟，确认模型参数数量、参数键、checkpoint 键不变，权重确实更新；非残差路径也可用。
- `test_rollout_off_paths_bitwise_unchanged`：`action_aux=False` 时四条路径参数 sha256 与改动前 HEAD `beb8f24` 捕获的金哈希逐位一致：
  - 默认路径：`13851156cd7a86ec15d0ed1407b22e5eb50dfd515422fbd605d2b00f08b1f283`
  - `pred_residual + SADL@residual`（`rollout_steps=0`）：`099f05120ad694b656cd2e5cd46415169652d99e2865f420657600da6e379e2f`
  - `rollout`（`rollout_steps=3`）：`3f7baa0fcee5ba4795660b1c1552c28ce19def3ff0b404fe5e1de6f452f36f81`
  - `rollout + SADL@residual`：`31f8057392ab240c627e3ad35a7df012f518175bfc2b73bc4811ba8be96aff66`

（全量 `pytest tests` 中与本轮无关的 7 个既有失败——`test_hjepa.py` 5 个、`test_bench.py` 2 个，均因硬编码 checkpoint 路径不存在——本轮未改动，也未计入上述相关套件结果。）

### 1.2 筛选臂与固定配置（与预声明协议一致，运行前后未改动）

| 臂名 | `train_on_data` 参数 | 说明 |
|---|---|---|
| `rollout`（A） | `{"pred_residual": true, "rollout_steps": 4}` | 同架构对照 |
| `rollout_action_aux`（B） | `{"pred_residual": true, "rollout_steps": 4, "action_aux": true, "action_aux_weight": 0.1}` | 动作辅助臂 |
| `rollout_action_aux_sadl_residual`（C） | `{"pred_residual": true, "rollout_steps": 4, "action_aux": true, "action_aux_weight": 0.1, "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}` | 候选臂：动作辅助 + SADL@residual |

- 训练：`steps=600`，`batch=128`，`lr=3e-4`（Adam），`sigreg_m=128`，`rollout_weight=1.0`；`SADLRegularizer` 内部默认 `ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6`；无早停、无中途调参。
- 数据：训练 `collect_episodes(64,32,seed=12345)`（2048 transitions）；held-out `collect_episodes(16,32,seed=54321)`。
- 评估完全复用既有 verifier/规划协议：预测 1024 transitions、`pred_seed=777`；价值头 `sigma=8.0, n_imagined=4000, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64`；规划 `plan_latent_cem` strict view（仅 `encode` + `nets["pred"]`，`allow_reward=False`，不使用 action head），`horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`，24 episodes × 64 steps，`plan_seed=9000`，决策种子公式不变。
- 运行命令（唯一）：

```bash
/c/ProgramData/miniforge3/python examples/sadl_v4_screen.py \
  --out experiments/sadl_trial_v4/screening.json \
  2>&1 | tee experiments/sadl_trial_v4/screening.log
```

## 2. 预声明 go/no-go 判据核对

记改善量为正 = 前者/候选更好（严格阈值为 `1e-12`）：`imp_action = frac(B) − frac(A)`；`imp_pred = pred_norm_mse(B) − pred_norm_mse(C)`；`imp_plan = pellets(C) − pellets(B)`；`C vs A`、`B vs A` 同理。阈值与 `screening_protocol.md` 完全一致，运行后未改动。

| 判据 | 预声明条件 | 实测（seeds 106,107,108） | 结果 |
|---|---|---|---|
| **G0** 完成与完整性 | 9/9 完成，无错误/超时/预算耗尽，历史哈希不变 | 9/9 完成，0 失败，`exceeded=false`，8 个历史文件 sha256 全部未变 | **通过** |
| **G_aux** 动作信号确实抬高（B vs A） | 3/3 `imp_action > 1e-12`；`Δ_action ≥ 0.01`；B 均值 `≥ 0.01` | 3/3 为正（`+0.0011, +0.0049, +0.0017`）；`Δ_action = +0.00257 < 0.01`；B 均值 `0.00724 < 0.01`（A 均值 `0.00468`） | **未通过** |
| **G1-P** SADL 增量-预测路线（C vs B） | 3/3 `imp_pred > 1e-12`；`Δ_pred ≥ 0.02`；`Δ_plan ≥ −0.05` | 2/3 为正（`+0.0078, −0.0205, +0.1051`，seed 107 变差）；`Δ_pred = +0.03082 ≥ 0.02`；`Δ_plan = +0.15278 ≥ −0.05` | **未通过**（不满足 3/3） |
| **G1-Q** SADL 增量-规划路线（C vs B） | 3/3 `imp_plan > 1e-12`；`Δ_plan ≥ 0.10`；C 均值 `≥ 0.75`；`Δ_pred ≥ −0.02` | 2/3 严格为正、1/3 持平（`+0.2083, +0.2500, 0.0000`）；`Δ_plan = +0.15278 ≥ 0.10`；`Δ_pred = +0.03082 ≥ −0.02`；C 均值 `0.38889 < 0.75` | **未通过**（不满足 3/3 与 0.75 下限） |
| **G2-a** 候选 vs rollout 非劣 | `Δ_pred_CA ≥ −0.02`、`Δ_plan_CA ≥ −0.05`，且至少一项严格 > 0 | `Δ_pred_CA = −0.03675 < −0.02`（改善量 `−0.0255, −0.1125, +0.0277`）；`Δ_plan_CA = +0.04167 ≥ −0.05`（`+0.1667, −0.1667, +0.1250`，1 项严格 > 0） | **未通过**（预测非劣不满足） |
| **G2-b** action_aux 对照保护（B vs A） | `Δ_pred_BA ≥ −0.02`、`Δ_plan_BA ≥ −0.05` | `Δ_pred_BA = −0.06756 < −0.02`（B 3/3 seeds 变差）；`Δ_plan_BA = −0.11111 < −0.05`（B 2/3 变差、1/3 变好） | **未通过** |
| **总判定** | G0 ∧ G_aux ∧ G1 ∧ G2 | G_aux、G1-P、G1-Q、G2-a、G2-b 均不成立 | **`NO_GO`** |

`decision.basis`：`pre-declared go criteria not met: G_aux action signal raised, G1 SADL incremental (Gate B precursor), G2 pipeline/control guard; do not run formal seeds`。**因此没有运行任何正式 seeds 0–9 的 v4 训练，也没有扩批。**

## 3. 主指标结果（3 seeds 均值 ± 样本 std）

| 指标（方向） | `rollout`（A） | `rollout_action_aux`（B） | `rollout_action_aux_sadl_residual`（C） |
|---|---:|---:|---:|
| `pred_norm_mse ↓` | **1.0367 ± 0.0768** | 1.1042 ± 0.0704 | 1.0734 ± 0.0065 |
| `latent_value_cem_pellets_per_episode ↑` | 0.3472 ± 0.1684 | 0.2361 ± 0.1339 | **0.3889 ± 0.1339** |
| `latent_value_cem_mean_distance_px ↓` | **15.6228 ± 0.9114** | 16.2049 ± 0.8670 | 16.5788 ± 0.4682 |
| `action_explained_latent_variance_fraction ↑` | 0.0047 ± 0.0015（0.47%） | **0.0072 ± 0.0027（0.72%）** | 0.0066 ± 0.0043（0.66%） |
| `predictor_action_to_state_variance_ratio ↑` | 0.0031 ± 0.0012 | 0.0079 ± 0.0004 | **0.0087 ± 0.0011** |

分 seed 配对改善量（正 = 改善）：

| seed | B−A `action_frac` 改善 ↑ | C−B `pred_norm_mse` 改善 ↑ | C−B `pellets` 改善 ↑ | C−A `pred_norm_mse` 改善 ↑ | C−A `pellets` 改善 ↑ | B−A `pred_norm_mse` 改善 ↑ | B−A `pellets` 改善 ↑ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 106 | +0.0011 | +0.0078 | +0.2083 | −0.0255 | +0.1667 | −0.0333 | −0.0417 |
| 107 | +0.0049 | −0.0205 | +0.2500 | −0.1125 | −0.1667 | −0.0920 | −0.4167 |
| 108 | +0.0017 | +0.1051 | 0.0000 | +0.0277 | +0.1250 | −0.0773 | +0.1250 |
| **均值** | **+0.0026** | **+0.0308** | **+0.1528** | **−0.0367** | **+0.0417** | **−0.0676** | **−0.1111** |

分 seed 原始值（主指标；完整逐 seed 字段见 `screening.json`）：

| seed | A `pred_norm` ↓ | B `pred_norm` ↓ | C `pred_norm` ↓ | A `pellets` ↑ | B `pellets` ↑ | C `pellets` ↑ | A `action_frac` ↑ | B `action_frac` ↑ | C `action_frac` ↑ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 106 | 1.0517 | 1.0851 | 1.0772 | 0.3750 | 0.3333 | 0.5417 | 0.0032 | 0.0043 | 0.0022 |
| 107 | 0.9534 | 1.0454 | 1.0659 | 0.5000 | 0.0833 | 0.3333 | 0.0046 | 0.0095 | 0.0109 |
| 108 | 1.1048 | 1.1822 | 1.0771 | 0.1667 | 0.2917 | 0.2917 | 0.0062 | 0.0079 | 0.0067 |

要点（均为 3-seed 筛选观察，不作统计显著性结论）：

- **动作信号（B vs A）方向一致但幅度未达预声明门槛**：`action_explained_latent_variance_fraction ↑` 3/3 seeds 为正（0.47% → 0.72%，相对约 1.55×），但绝对提升仅 +0.26 个百分点，低于预声明的 +1 个百分点与 B 均值 ≥1% 两条硬门槛；`predictor_action_to_state_variance_ratio ↑` 3/3 seeds 提升（0.0031 → 0.0079，约 2.5×）。
- **action_aux 对照相对 rollout 退化（G2-b 失败）**：B vs A 的 `pred_norm_mse ↓` 3/3 seeds 变差（均值 1.0367 → 1.1042，改善量 −0.0676，超过 −0.02 非劣容差）；`pellets ↑` 均值下降 0.3472 → 0.2361（改善量 −0.1111，超过 −0.05 容差）。
- **SADL 在 B 之上只有方向性、不满足稳定增量或下限（G1 失败）**：C vs B 的 `pred_norm_mse ↓` 2/3 seeds 改善（均值 +0.0308，seed 107 变差 −0.0205），`pellets ↑` 2/3 改善、seed 108 持平（均值 +0.1528），但 C 的规划均值 0.3889 远低于 0.75 下限，且两条预声明路线都要求 3/3 严格改善。
- **候选 C 相对 rollout A 的预测非劣保护失败（G2-a 失败）**：`Δ_pred_CA = −0.0367 < −0.02`（2/3 seeds 变差）；规划均值 `+0.0417` 为混合（seed 107 −0.1667），不足以构成稳定收益。

## 4. 次要诊断与失败机制

| 指标（方向） | `rollout`（A） | `rollout_action_aux`（B） | `rollout_action_aux_sadl_residual`（C） |
|---|---:|---:|---:|
| `pred_mse_1step ↓`（原始尺度） | 0.2448 ± 0.0194 | 0.2238 ± 0.0169 | 0.2302 ± 0.0182 |
| `copy_latent_mse_1step ↓`（原始尺度） | 0.2375 ± 0.0318 | 0.2038 ± 0.0277 | 0.2144 ± 0.0160 |
| `value_real_corr ↑` | 0.5758 ± 0.0616 | 0.5985 ± 0.0458 | 0.5923 ± 0.0471 |
| `value_imag1_corr ↑` | 0.3964 ± 0.0075 | **0.4417 ± 0.0277** | 0.4098 ± 0.0512 |
| `z_effective_rank ↑` | 1.5793 ± 0.4660 | **2.3064 ± 0.2263** | 2.0546 ± 0.3010 |
| `pred_z_effective_rank ↑` | 1.6823 ± 0.6140 | **2.4272 ± 0.4306** | 2.1506 ± 0.2476 |
| `pred_h_effective_rank ↑` / `residual_h_effective_rank ↑` | 2.4015 ± 0.1512 | 3.8106 ± 0.8048 | **8.0752 ± 1.0502** |
| `residual_delta_effective_rank ↑` | 3.8402 ± 1.3137 | 7.1431 ± 0.7705 | **7.7231 ± 1.9311** |
| `residual_norm_sigreg_loss ↓` | 0.2455 ± 0.0598 | 0.1703 ± 0.0381 | **0.1438 ± 0.0345** |
| `residual_sadl_loss ↓`（评估诊断，非 A/B 训练项） | 1.0482 ± 0.3266 | 1.3084 ± 0.1472 | **0.5883 ± 0.0833** |
| `residual_latent_rms`（尺度诊断，无方向） | 1.6199 ± 0.2697 | 1.6057 ± 0.2490 | 1.6110 ± 0.1180 |
| `residual_rms`（尺度诊断，无方向） | 0.2066 ± 0.0208 | 0.2324 ± 0.0069 | 0.2303 ± 0.0167 |
| `residual_latent_cosine`（诊断，无固定方向） | −0.3393 ± 0.1589 | −0.5031 ± 0.0577 | −0.4236 ± 0.0680 |
| `residual_bridge_active ↑`（评估几何） | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

`action_aux` 头训练诊断（仅 B/C 臂；`action_aux_acc` 为单步训练准确率，`action_aux` 为单步 CE + rollout 均值 CE 之和，未乘权重）：

| 臂 / seed | `action_aux_acc` 首步 → 末步 | `action_aux` CE 首步 → 末步 |
|---|---:|---:|
| B / 106 | 0.2422 → 0.9062 | 5.0508 → 1.6958 |
| B / 107 | 0.1953 → 0.8516 | 3.8304 → 2.0442 |
| B / 108 | 0.1797 → 0.9062 | 4.1566 → 1.5334 |
| C / 106 | 0.2422 → 0.9297 | 5.0508 → 1.6537 |
| C / 107 | 0.1953 → 0.8516 | 3.8304 → 2.0880 |
| C / 108 | 0.1797 → 0.9219 | 4.1566 → 1.5928 |

**失败机制（基于实测与代码事实；因果归因为待下轮消融确认的解释）：**

1. **`action_aux` 只在 `H_pred` 上加了动作分类读出，没有迫使预测输出 `Z_pred` 或编码器 latent 编码动作效应。** 证据：头在单步训练上达到 85.2%–93.0% 的末步准确率（首步约 18%–24%），`predictor_action_to_state_variance_ratio ↑` 从 0.0031 升至 0.0079（3/3 seeds，约 2.5×），但编码器侧 `action_explained_latent_variance_fraction ↑` 仅从 0.47% 升至 0.72%（3/3 seeds，+0.26 个百分点，仍 <1%）。代码上 predictor 输入直接包含动作 one-hot（37 = 32+5），`H_pred` 可以沿分类头可读的方向编码动作而不改变 `Z_pred = z + Δ` 及编码器下一帧 latent；`action_explained_latent_variance_fraction ↑` 度量的是编码器下一帧 latent 残差中动作线性可解释的方差比例（训练数据，`latent_geometry_diagnostics` 既有 OLS 定义），因此几乎不随 `H_pred` 的读出可解码性同步上升。**动作信号门槛 G_aux 未过，本轮“先抬高动作信号再看 SADL 增量”的前提没有建立。**
2. **`action_aux` 在抬升自身可解码性与几何指标的同时，损害了归一化预测与规划。** B 相对 A：`pred_norm_mse ↓` 3/3 seeds 变差（1.0367 → 1.1042），`pellets/episode ↑` 均值 0.3472 → 0.2361；虽然原始 `pred_mse_1step ↓`（0.2448 → 0.2238）与 `copy_latent_mse_1step ↓`（0.2375 → 0.2038）都下降，但 copy 基线降幅更大，导致归一化比值变差。同时 `value_imag1_corr ↑` 0.3964 → 0.4417、`z_effective_rank ↑` 1.5793 → 2.3064、`pred_z_effective_rank ↑` 1.6823 → 2.4272、`pred_h_effective_rank ↑` 2.4015 → 3.8106、`residual_delta_effective_rank ↑` 3.8402 → 7.1431 均上升，但残差 RMS 从 0.2066 升至 0.2324、latent 余弦从 −0.3393 更负到 −0.5031。表示容量/几何与副读出头指标改善的同时任务指标退化，**不能把表示健康或动作读出改善当成任务收益**；G2-b 要求的 action_aux 对照非劣未通过。
3. **SADL@residual 在 B 之上有方向性增量信号，但不满足预声明的稳定增量/下限条件；相对 rollout 管线也未保持预测非劣。** C vs B 的预测均值改善 `+0.0308`（2/3 seeds，seed 107 变差 −0.0205）、规划均值改善 `+0.1528`（2/3 seeds 严格改善、seed 108 持平 0.0），但严格 3/3 路线 P/Q 均未满足，且 C 的规划均值 `0.3889 < 0.75` 有效性下限；C vs A 的 `Δ_pred_CA = −0.0367 < −0.02`，超过非劣容差。SADL 仍然只显著改变残差通道几何：`pred_h_effective_rank ↑` 3.8106 → 8.0752、`residual_delta_effective_rank ↑` 7.1431 → 7.7231、`residual_norm_sigreg_loss ↓` 0.1703 → 0.1438、`residual_sadl_loss ↓` 1.3084 → 0.5883，但 `value_imag1_corr ↑` 0.4417 → 0.4098、`z_effective_rank ↑` 2.3064 → 2.0546、`pred_z_effective_rank ↑` 2.4272 → 2.1506 反而下降。几何/桥激活改善没有转化为稳定任务收益，这与 v2/v3 的结论一致。
4. **筛选本身只有 3 个 seed，且阈值在运行前已写定，不做事后修改。** C vs B 的规划均值 +0.1528 与预测均值 +0.0308 只是方向性观察（seedwise 混合），既未过预声明门槛，也未达到 0.75 规划下限，不能作为 SADL 有效性的证据，也不足以支持扩批正式 10-seed。

## 5. 成本、完成率与完整性

- 运行：9 个计划 run 全部完成（`completed_runs=9/9`，`completion_rate=1.0`），总 wall time **163.71 s**（上限 900 s，`exceeded=false`）。
- 失败分类：`none=9`，`training_error=0`，`evaluation_error=0`，`budget_exceeded=0`。
- 模型参数总量：三臂每 seed 均为 **219,461**（残差 skip 不新增参数）；启用 `action_aux` 时 trainer 额外持有 325 个临时头参数，不进入 checkpoint。
- 每 run 均值（秒）：

| 臂 | train | value_head | diagnostics | plan | total |
|---|---:|---:|---:|---:|---:|
| `rollout` | 12.30 | 0.55 | 0.05 | 2.11 | 15.01 |
| `rollout_action_aux` | 12.20 | 0.59 | 0.05 | 2.17 | 15.01 |
| `rollout_action_aux_sadl_residual` | 21.75 | 0.54 | 0.06 | 2.20 | 24.55 |

- 每 seed 规划预算：24 episodes × 64 steps = 1536 次决策，每次 `n_samples=64 × n_iters=3 = 192` 个 horizon-4 候选 rollout（沿用既有评估代码，无捷径）。
- 完整性：8 个历史文件 sha256 只读校验全部未变（`screening.json.integrity.historical_hashes` 全部 `unchanged=true`，并已独立复核）：
  - `experiments/sadl_compare/results.json` = `342d6273d925f158e62d4b6cc4dfa786f00629c16bb27559535fcc043c34096d`
  - `experiments/latent_planning/results.json` = `915c4b7d7abb5998fc7351bc8462f2067a4f7bafd21535b71409ac1eb74774e1`
  - `experiments/sadl_trial/results.json` = `fc167d39781b9311afc690874389dad7093b39179948588f9dbdb581eb8e0750`
  - `experiments/sadl_trial_v2/results.json` = `b0b1a20e28eb9baf2311cd2fa32538cfb966fb7d88d90bd9e80f305364cbcb05`
  - `experiments/sadl_trial_v3/screening.json` = `f3f28a6acf0325081cda0b6845b126e9fe8b08aa4d33d011e1a216930f905d79`
  - `experiments/sadl_trial_v3/screening_protocol.md` = `047a057f101ce496d18f3e6e4b8ab72adf2b4f2d031519241515c423c835ed0d`
  - `experiments/sadl_trial_v3/screening.log` = `dd28e111bcaa68c50512c3b9557cd7147863936581cb3a24a9a63a3204928fbf`
  - `experiments/sadl_trial_v3/report.md` = `c3d15273d813d327c19907acc76dd074b964e7d6836a541e6797a38d6a90fe02`

## 6. 结论与下一项最小修正

**结论：`NO_GO`。** 本轮 9 个有界 run 全部完成且无错误/超时，但预声明 go 判据未通过：`action_aux` 只把编码器动作解释方差从 0.47% 抬到 0.72%（+0.26 pp，未达 +1 pp 且均值未达 1% 门槛），同时相对 `rollout` 使 `pred_norm_mse ↓` 与 `pellets/episode ↑` 退化（G2-b 失败）；SADL@residual 在 action_aux 之上仅有混合的方向性改善（预测 2/3、规划 2/3，规划均值 0.3889 < 0.75），且组合臂相对 `rollout` 未保持预测非劣（G1、G2-a 失败）。因此不扩批、不运行正式 seeds 0–9，筛选结果不作为正式成绩。

**失败机制归纳：** `H_pred → a_t` 的分类头是一个挂在 predictor 隐藏态上的副读出；在 predictor 输入已含动作 one-hot 的结构下，它可以把动作信息挤进 `H_pred` 的可解码方向（`predictor_action_to_state_variance_ratio ↑` 2.5×、头训练准确率 85%–93%），却没有让预测输出/编码器帧间 latent 的变化真正由动作解释（编码器动作解释方差仍 <1%），并伴随归一化预测与规划退化。SADL 的 supply 写入 `H_pred`、demand 约束 `Δ` 的 batch 几何，依然只能在几何/有效秩上产生变化，无法在动作条件动态尚未建立时转化为任务收益。

**下一项直接动作（最小修正，不修改本轮任何阈值）：**

1. **把动作辅助从 `H_pred` 分类读出改为编码器转移逆动力学头**：在 trainer 侧增加默认关闭的 opt-in 逆动力学头 `Linear([z_t, z_{t+1}] → n_actions(5))`（输入为在线编码器当前帧与下一帧 latent 的拼接，64 维；对 `a_t` 做交叉熵；梯度同时回传到在线编码器的当前帧与下一帧，目标编码器继续只作 JEPA MSE 的 stop-grad；复用 `_cross_entropy_loss_and_grad`；固定初始化种子 0；默认权重仍为 `0.1`；仍是 trainer 自持头，不新增模型参数或 checkpoint 键，评估/规划不使用，默认关闭路径逐位不变）。最小实现方式是新增 `action_aux_site` 选项（默认 `"h_pred"` 保持现有行为；新值 `"encoder_transition"` 启用该头），同时补有限差分梯度测试与 `action_aux=False` 逐位不变回归测试。
2. 先写定并提交 **v5 筛选协议**（新 held-out seeds `109–111`，与 100–105、106–108、正式 0–9 不重叠），三臂仍为 `rollout`、`rollout + 新 action_aux`、`rollout + 新 action_aux + SADL@residual`，沿用 600 steps、batch 128、同一 verifier/规划协议、G_aux（3/3 且 Δ≥0.01 且 B 均值≥0.01）、G1-P/Q、G2 与 0.75 下限全部不放宽；只有达到全部预声明 go 条件，才另行预注册并运行正式 10-seed（0–9）对照，否则立即停止扩批并记录失败机制。
3. 该最小修正直接针对本轮暴露的机制（让编码器帧间 latent 变化必须可线性解码动作），但仍可能只抬高可解码性而不改善任务；因此 G1/G2 保护与 0.75 规划下限必须原样保留，不把 `action_explained_latent_variance_fraction ↑` 或有效秩改善当作任务效果。

## 7. 复现命令

```bash
# 相关测试（只读验证，不修改结果）
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_v2.py -q
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_v2.py tests/test_sadl_trial.py tests/test_sadl.py tests/test_planning_latent.py tests/test_model.py tests/test_planning.py -q

# 本轮 v4 筛选（会重写 screening.json 与 screening.log）
/c/ProgramData/miniforge3/python examples/sadl_v4_screen.py \
  --out experiments/sadl_trial_v4/screening.json \
  2>&1 | tee experiments/sadl_trial_v4/screening.log
```

注：重跑筛选会因 `wall_seconds` 及各阶段耗时字段变化而产生不同的 JSON/日志文件哈希；本轮冻结产物以文首列出的 sha256 为准，不应覆盖原产物后声称复现原哈希。
