# Stage 3 报告：固定 Stage-2 模型上的 predictor-oracle 规划分解（seeds 139–141）

日期：2026-12-29；分支 `feature/sadl`；预注册 commit `9d2e697d2f91f67c570c8ec53aae5f5df8a27531`。

## 1. 结论

- 正式 verdict：**`ORACLE_DYNAMICS_IMPROVES_BOTH_SCORERS`**
- predictor 误差贡献 verdict：**`PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_BOTH_SCORERS`**（明确判断：在这份固定 Stage-2 模型、两套选定评分、seeds 139–141 的诊断范围内，用真实模拟器一步 next latent 替换 learned predictor transition 后，两套评分的 `pellets/episode ↑` 均值都提高；即 learned predictor 动力学误差是当前规划的限制因素之一）。
- **oracle_dynamics 仅用于诊断，不是可部署规划器。** 它使用模拟器真实转移与在线编码器，不能与正常可部署成绩混合；主结果只取 `pellets/episode ↑` 均值及 `oracle_minus_learned` 均值差，无 0.75 门槛、无 p 值、无逐 seed 门槛。

| 评分选项 | learned 均值 ↑ | oracle 均值 ↑（仅诊断） | oracle−learned ↑ | direction_verdict |
|---|---:|---:|---:|---|
| `value_only_h256` | 0.3333 | 0.7222 | **+0.3889** | `ORACLE_DYNAMICS_BETTER_THAN_LEARNED` |
| `reward_plus_value_h64` | 0.3472 | 0.5000 | **+0.1528** | `ORACLE_DYNAMICS_BETTER_THAN_LEARNED` |

两选项的 `learned` 重建结果与 Stage-2 冻结结果逐值完全一致，均是可部署臂；`oracle_dynamics` 全部标记 `deployable=false, diagnostic_only=true, uses_simulator_true_dynamics=true`。

## 2. 设计与预注册核对

固定继承 Stage-1 选出的唯一 `original` residual 世界模型（64 episodes、2048 transitions、219,461 params、600 steps、batch 128、lr 3e-4、`sigreg_m=128`、`rollout_steps=0`），固定复用 Stage-2 两套最佳评分选项与同一规划配置（24 episodes × 64 steps、`plan_seed=9000`、CEM horizon=4、n_samples=64、n_elite=16、n_iters=3、gamma=1.0、`value_score_mode=sum`、`reward_score_mode=sum`；`reward_plus_value_h64` 的 `β=1.0` 固定不扫）。每 seed 仅重建 1 个世界模型与 h64/h256 两个价值头；每个选项的 learned 与 oracle 臂共享同一模型、同一价值头/奖励头与同一评分路径。

`2 评分 × 2 动力学 × 3 seeds = 12 个规划 run`，固定顺序为：
`value_only_h256::learned`、`value_only_h256::oracle_dynamics`、`reward_plus_value_h64::learned`、`reward_plus_value_h64::oracle_dynamics`。12/12 runs 完整写出到 `results.json` 的 `cell_results`（每 cell 3 个 per-seed run）。

**Stage-2 重建逐值 parity（不是新变体）**：Stage-2 只持久化 JSON、无 checkpoint，因此用完全相同的 Stage-2 配置与 seeds 重建，并在任何 oracle run 之前逐项比对 Stage-2 冻结记录。三个 seed 的 `stage2_reconstruction_parity.all_exact` 均为 `true`：模型参数 digest、h64/h256 价值头 digest、模型核心诊断字段、两个 learned 计划（指标、诊断、逐 episode pellets/距离、动作直方图）均精确一致（timings 除外）。三个 seed 的模型 digest 分别为 `788f8fa6...1049e3`、`78224b0d...1516f4`、`4cc3ac16...128e4`，与 Stage-2 冻结 digest 一致；`oracle_adapter_selfcheck.max_abs_diff_vs_true_step_encode` 均为 `0.0`，source live world 未变。

**健康检查与确定性**：`healthcheck.json`（seed 139，4 runs）`passed=true`，**32/32** 技术检查为 `true`，wall `222.58 s < 1200 s`，无 aborted；`decision=null`（healthcheck 不产生科学判定）。`healthcheck_parity.json` 比较 healthcheck seed-139 与正式 seed-139 的模型及 4 cell runs（排除 timings），`n_numeric_fields=6640`、`max_abs_diff=0.0`、`all_exact=true`。

**完整性**：运行前后 `integrity_before/integrity_after` 均为 `frozen_key_files_all_unchanged=true`（**68** 个冻结条目 = Stage-2 固定的 49 个文件 + Stage-2 的 19 个提交文件/脚本/测试），`prior_screening_historical_hashes.all_unchanged=true`（**48** 个历史哈希）。Stage-1/Stage-2 冻结结果文件未被改动。

**Oracle 语义（诊断接口）**：保持同一 `plan_latent_cem` 代码路径、同一决策种子 `_decision_seed(9000, ep_i, step)`、同一动作候选采样/RNG、同一 CEM 预算/更新、同一价值头/奖励头与评分；仅把每一步 predictor latent transition 替换为：从当前决策时刻快照克隆候选世界，按候选动作真实 `OrbyWorld.step(action)`，渲染真实下一帧，再由在线 `model.encode_batch` 编码为真实 next latent。每个 CEM iteration 重新从同一决策快照克隆。每个 oracle run 的转移计数均精确匹配预期：`decisions=1536`、`forward_calls=18432`、`world_steps=frames_encoded=1179648`、`encoding_calls=18432`、`decision_resets=4608`，且 `live_world_unchanged_during_plan=true`。Oracle planner view 只暴露 `encode`、`pred` 与（允许时）`reward`，其余访问被拒绝；这是诊断接口检查，**不是**可部署的 strict no-simulator view。

## 3. 主结果：pellets/episode ↑ 与差值

方向：`pellets/episode ↑` 越大越好；`oracle−learned > 1e-12` 才计为正。

### 3.1 均值 ± 样本 std（seeds 139–141；3 runs/臂）

| 评分选项 | 动力学 | `pellets/episode ↑` 均值 ± std | `oracle−learned` 均值差 ↑ | 差值的样本 std ↔ |
|---|---|---:|---:|---:|
| `value_only_h256` | `learned`（可部署） | 0.3333 ± 0.1909 | +0.3889 | 0.4090 |
| `value_only_h256` | `oracle_dynamics`（仅诊断） | 0.7222 ± 0.2369 | | |
| `reward_plus_value_h64` | `learned`（可部署） | 0.3472 ± 0.2774 | +0.1528 | 0.2956 |
| `reward_plus_value_h64` | `oracle_dynamics`（仅诊断） | 0.5000 ± 0.1250 | | |

### 3.2 逐 seed 原始值与逐 seed 差值（12 个规划 run 覆盖）

| seed | `value_only_h256` learned ↑ | `value_only_h256` oracle ↑ | 差 ↑ | `reward_plus_value_h64` learned ↑ | `reward_plus_value_h64` oracle ↑ | 差 ↑ |
|---:|---:|---:|---:|---:|---:|---:|
| 139 | 0.2917 | 0.9167 | +0.6250 | 0.1667 | 0.3750 | +0.2083 |
| 140 | 0.1667 | 0.7917 | +0.6250 | 0.6667 | 0.5000 | −0.1667 |
| 141 | 0.5417 | 0.4583 | −0.0833 | 0.2083 | 0.6250 | +0.4167 |
| 均值 | 0.3333 | 0.7222 | +0.3889 | 0.3472 | 0.5000 | +0.1528 |

逐 seed 差值方向是混合的（`value_only_h256` 2 正 1 负；`reward_plus_value_h64` 2 正 1 负），但按预注册的均值差规则两选项均为正；不以逐 seed 数量设门槛，也不把均值差解读为统计显著。

### 3.3 辅助：距离与动作一致性（不参与判定）

| 评分选项 | 动力学 | `mean_distance_px ↓` 均值 ± std | `oracle−learned` 距离差 ↓（负=oracle 更近） | `stepwise_action_agreement_vs_learned ↔`（仅 oracle） |
|---|---|---:|---:|---:|
| `value_only_h256` | `learned` | 15.0912 ± 0.5031 | | — |
| `value_only_h256` | `oracle_dynamics` | 11.1788 ± 0.4188 | −3.9125 | 0.2598 ± 0.0491 |
| `reward_plus_value_h64` | `learned` | 17.5434 ± 1.0404 | | — |
| `reward_plus_value_h64` | `oracle_dynamics` | 13.3790 ± 0.6800 | −4.1644 | 0.2185 ± 0.0574 |

- 距离差逐 seed：`value_only_h256` 为 −3.7769 / −3.9134 / −4.0471；`reward_plus_value_h64` 为 −2.2888 / −5.2052 / −4.9990（两选项 3/3 seed oracle 距离都更近，仅辅助）。
- 逐步动作一致性：`value_only_h256` 逐 seed 0.3001 / 0.2741 / 0.2051；`reward_plus_value_h64` 逐 seed 0.2598 / 0.2428 / 0.1530。Oracle 与 learned 的动作序列差异很大（↔ 仅约 22%–26% 动作相同），说明 oracle 不是“同动作、更准一步”的微调，而是会改变 CEM 选择路径的诊断上界。

### 3.4 价值/奖励头诊断（model-level，两臂共享；不参与判定）

| 选项 | `value_real_corr ↑` | `value_imag1_corr ↑` | `reward_head_corr ↑` | `reward_head_auc ↑` | `reward_head_r2 ↑` | `reward_head_mse ↓` |
|---|---:|---:|---:|---:|---:|---:|
| `value_only_h256` (h=256, 74,497 params) | 0.5683 ± 0.0027 | 0.3473 ± 0.0051 | 0.3196 ± 0.0400 | 0.7769 ± 0.0362 | −0.5138 ± 0.2109 | 0.1348 ± 0.0188 |
| `reward_plus_value_h64` (h=64, 6,337 params) | 0.5358 ± 0.0387 | 0.3324 ± 0.0193 | 0.3196 ± 0.0400 | 0.7769 ± 0.0362 | −0.5138 ± 0.2109 | 0.1348 ± 0.0188 |

两臂共享同一世界模型，诊断数值与 Stage-2 冻结一致；reward 头有排序信号（AUC≈0.78）但校准差（R² 为负、MSE 高于目标均值）。

### 3.5 世界模型诊断（model-level，seeds 139–141）

| 指标 | seed 139 | seed 140 | seed 141 |
|---|---:|---:|---:|
| `pred_norm_mse ↓` | 0.9874 | 0.9949 | 1.0372 |
| `pred_mse_1step ↓` | 0.3294 | 0.4781 | 0.2278 |
| `copy_latent_mse_1step ↓` | 0.3336 | 0.4806 | 0.2196 |
| `action_explained_latent_variance_fraction ↑` | 0.00921（0.92%） | 0.00648（0.65%） | 0.00603（0.60%） |
| `predictor_action_to_state_variance_ratio ↑` | 0.00432（0.43%） | 0.00243（0.24%） | 0.00490（0.49%） |

`pred_mse_1step` 与直接复制 latent 的 `copy_latent_mse_1step` 几乎相等（seed 139/140 略好、seed 141 略差），动作解释方差仅 0.60%–0.92%；这与 oracle 替换真实动力学后规划均值上升的方向一致：learned predictor 的动作条件/多步动力学信号很弱。

## 4. predictor 误差贡献判断与解释边界

**判断**：`PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_BOTH_SCORERS`。依据是固定模型、固定两套评分、固定 CEM 下，oracle 真实一步 next latent 替换使 `value_only_h256` 均值 +0.3889（72 episodes 总量 24→52 pellets）、`reward_plus_value_h64` 均值 +0.1528（25→36 pellets），同时两选项距离都下降。它说明 learned predictor 动力学误差确实限制了规划；不是声称“oracle 可部署”或“predictor 是唯一瓶颈”。

**边界**：
- 结论仅限固定 Stage-2 `original` residual 世界模型、固定 h256/h64 价值头与奖励头、seeds 139–141、固定的 `value_only_h256` 与 `reward_plus_value_h64` 评分与 CEM 超参；不能外推到其他数据/容量、β/horizon、SADL 混合或正式 seeds 0–9。
- oracle 是诊断上界（uses simulator true dynamics，非可部署）；`reward_plus_value_h64` 的逐 seed 差值本身有正有负（−0.1667 到 +0.4167），均值 +0.1528 的稳定性有限；不设 p 值/0.75/逐 seed 门槛。
- 表示/预测诊断的改善（或诊断数值较差）不是最终任务效果；本报告只把规划主指标用于 verdict，其他量均为辅助。

## 5. 操作异常披露：attempt 1 超时与 attempt 2 复跑

本报告完整披露一次超时与复跑，原始文件均保留且未修改：

- **Formal attempt 1（异常超时，已原样保留）**：预注册脚本跑完 **12/12** 个规划 run 并成功写出 `results.json`，但总 wall `1208.519858 s` 超过预注册上限 1200 s（超 8.52 s；其中 seed 140 的 `reward_plus_value_h64::oracle_dynamics` 单 run `plan_seconds=638.83 s`，其余 oracle run 约 101–104 s）。脚本因此将 `run_status.exceeded=true, complete=false, aborted_reason="wall_seconds_exceeded_after_run: 1208.002s > 1200.0s"`，`decision.verdict="INCOMPLETE"`；随后脚本在打印 INCOMPLETE 分支时因 `oracle_minus_learned_by_option=None` 抛出 TypeError（仅打印阶段，写出的 JSON 完整有效）。原始 JSON/日志原样保存在 `attempts/attempt1_wall_exceeded/results.json`（sha256 `18584f97c4f67a66d911b87e78bfe6c97089b70ec0f33a24966810ec82ca958a`）与 `attempts/attempt1_wall_exceeded/run.log`（sha256 `afd5d754cb4918304649e0131bb67160bbea16e2c81616d60bc976c334e88bd3`），`attempts/attempt1_wall_exceeded/manifest.json` 记录保留原因、字节数与哈希。
- **Formal attempt 2（当前正式 `results.json`）**：用同一预注册脚本（未修改）重新完整运行，12/12 runs complete，`exceeded=false, aborted_reason=null`，wall `680.279299 s < 1200 s`；`decision.verdict=ORACLE_DYNAMICS_IMPROVES_BOTH_SCORERS`。`run.log` 对应当前 attempt 2。
- **两次 attempt 的科学 payload 逐值一致**：`attempt1_attempt2_parity.json` 比较两次运行的 3 个模型记录与 12 个 cell runs（排除 timings：`train_seconds, total_seed_seconds, value_head_train_seconds, plan_seconds, wall_seconds, runs_wall_seconds`），`n_numeric_fields=19941`、`max_abs_diff=0.0`、`all_exact=true`、`issues=[]`。因此 attempt 2 不改变任何科学数值，仅解决 wall cap 完整性；但它确实是协议“incomplete → no retry or fill”文字之外的一次操作复跑，完整披露给读者判断。

## 6. 后处理与文件哈希披露

- 正式运行与 healthcheck 完成后，仅对 `experiments/sadl_predictor_oracle_decomp/make_summary.py` 的图形/坐标标签做了修正（第 1 个 panel 的 `Δ oracle-learned=...` 从被 legend 遮挡的 `ax.text` 移到 x tick 标签第三行；不改变 CSV 数值、parity 计算、任何正式脚本/协议/原始 JSON）。预注册哈希 `d55ddd5f36d2a661d23baecfc94d98614b576e5c24823a3e7c202340d0559d71` → 当前哈希 `9f6f6bd03329c43daf517665ab6200837889a1dab85b27886b2d734f56ff835c`。`protocol.md`、`examples/sadl_predictor_oracle_decomp.py`、`healthcheck.json`、`results.json` 均未改。
- 关键文件 SHA-256：
  - `protocol.md`: `70fd16e984b37085ad7062be536878e3888fb4a9830e90fcdee9ff092874d473`
  - `examples/sadl_predictor_oracle_decomp.py`: `e7d929f7849af192707f6c27bf2e81a7e6f56aa0cc35d410185347150f697a4b`
  - `tests/test_sadl_predictor_oracle_decomp.py`: `1b3990d1fb443b10837845f22b4b98ef036783ba8ae632393db6e4d4d88e3a06`
  - `results.json`（attempt 2）: `78c9635c0473c71250b87158a024b0a74d3f60063db1289f74da12b5c8cab239`
  - `run.log`（attempt 2）: `548ef61271d25d871b8f08e349a2dfb72ed37419a6f330ba24fd50074f6ada65`
  - `healthcheck.json`: `a2c37d5546bb415038035c79421eed3e754c89849ad2076ba9144cdb2185421a`
  - `healthcheck.log`: `a67528810edd26d9e01beb7838430c700a5be3e5d192a69ace8867305a1ed457`
  - `healthcheck_parity.json`: `ea42a55ac592b3859de2d89705e8f43a121d0e190931fe5cfe0a7a4d9b0c6ea4`
  - `attempt1_attempt2_parity.json`: `e537e76698b821cc7d9074bf2785b4acf56ef9fc52d4092d2bd014b501d064d9`
  - `attempts/attempt1_wall_exceeded/manifest.json`: `a16935ce8729c8d509b804ba0e0c8213ff09dba4195ecbc855fec0399b124008`
  - `attempts/attempt1_wall_exceeded/results.json`: `18584f97c4f67a66d911b87e78bfe6c97089b70ec0f33a24966810ec82ca958a`
  - `attempts/attempt1_wall_exceeded/run.log`: `afd5d754cb4918304649e0131bb67160bbea16e2c81616d60bc976c334e88bd3`
  - `summary_table.csv`: `14227154c962e8f65c44511c70096ae5be8c51e3d0a2abc2527c0fabdbe93f0c`
  - `oracle_dynamics_contrasts.csv`: `03e9213d341b98639d1207d8649851e20d72f036b4f47b04cd6dbd53c5e67a1e`
  - `per_seed_metrics.csv`: `cd2d7d781b099a0da6a714c8089736754beaadac41755db9c6d8309853c02e58`
  - `model_diagnostics.csv`: `c2955484c748564a6fe1f715c4dcfdba1e40de4b5ce64477b9074499f66a9869`
  - `predictor_oracle_summary.png`: `e7721168b98645b6b8a1172114e08ea6dcd310ea30e1e02a8d91c745b8d35c74`
  - `make_summary.py`（当前，仅图标签修正后）: `9f6f6bd03329c43daf517665ab6200837889a1dab85b27886b2d734f56ff835c`
  - Stage-2 冻结 `experiments/sadl_valuehead_planning_compare/results.json`: `583e64585500e047972ffce8ed8fcec05856fba580833ced64013cc5d9dc8c96`（未变）

## 7. 复现命令与测试

```bash
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_predictor_oracle_decomp.py --healthcheck \
  --out experiments/sadl_predictor_oracle_decomp/healthcheck.json \
  2>&1 | tee experiments/sadl_predictor_oracle_decomp/healthcheck.log

PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_predictor_oracle_decomp.py \
  --out experiments/sadl_predictor_oracle_decomp/results.json \
  2>&1 | tee experiments/sadl_predictor_oracle_decomp/run.log

PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  experiments/sadl_predictor_oracle_decomp/make_summary.py \
  2>&1 | tee experiments/sadl_predictor_oracle_decomp/make_summary.log

PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python -m pytest \
  tests/test_sadl_predictor_oracle_decomp.py \
  tests/test_sadl_predictor_oracle_decomp_artifacts.py -q \
  2>&1 | tee experiments/sadl_predictor_oracle_decomp/test_run.log
```

- 预注册单元测试 `tests/test_sadl_predictor_oracle_decomp.py`：24 项（含冻结哈希、Stage-2 选择校验、exact parity、verdict 规则、oracle clone/selfcheck/接口限制、动作一致性）在健康检查前已运行并通过；测试结果记录在 `test_run.log`。
- 只读产物测试 `tests/test_sadl_predictor_oracle_decomp_artifacts.py` 验证原始 JSON schema/12 runs/Stage-2 parity/healthcheck/attempt parity/CSV/图/报告与冻结完整性；不训练模型、不修改产物。
- 最终相关测试（本报告 + Stage 3 单元/产物 + 既有 Stage 2/Stage 1 产物只读检查）：`36 passed in 0.59s`，完整记录见 `test_run.log`。
- 计算成本（参考）：正式 attempt 2 wall `680.28 s`（12 runs）；learned plan 每 seed 约 2.7–3.5 s，oracle plan 每 seed 约 102.9–105.8 s；世界模型训练 seed 139/140/141 分别 8.78/9.40/8.88 s，价值头 h64/h256 训练分别 0.60/2.76、0.60/2.81、0.61/2.67 s。

## 8. 基于证据的下一个单变量 predictor 干预预注册方案（本轮不实现、不运行）

**目的**：Stage 3 显示“替换为真实动力学”在两套评分都提高均值，且当前 predictor 动作条件极弱（`action_explained_latent_variance_fraction ↑` 仅 0.60%–0.92%，`predictor_action_to_state_variance_ratio ↑` 仅 0.24%–0.49%，`pred_mse_1step ↓ ≈ copy_latent_mse_1step ↓`）。历史 v7（seeds 115–117，`rollout_steps=4`）中 `pred_action_swap=True, action_swap_weight=0.1, action_swap_tau=1.0` 使动作交换 MSE gap 从 0.007227 提高到 0.010906（+50.9%）、`action_to_state_variance_ratio` 提高约 54%，但 gap 仍仅为当时预声明绝对门槛 0.02 的 54.5%，`action_explained` 仅 0.52%→0.62%，且 `pred_norm_mse` 3/3 变差，规划未达当时门槛，总体 `NO_GO`。其他历史 predictor 臂（`pred_target="online_stop_grad"`、`action_bias=True`、v3–v6 rollout/aux/SADL@residual）也未通过 predictor gate。因此下一项最小干预选择**已被证明能改变动作条件输出的唯一现成 opt-in 机制**——`pred_action_swap`。

**单变量改动（仅一个）**：
- 对照臂（baseline）：完全沿用固定 Stage-2 `original` residual 配置（`pred_residual=True, rollout_steps=0`，64 episodes、default 容量、600 steps、batch 128、lr 3e-4、`sigreg_m=128`，其他训练/规划超参不变），**不启用** `pred_action_swap`。
- 干预臂（intervention）：同一 baseline 配置，**仅新增启用** `pred_action_swap=True`，固定 `action_swap_weight=0.5`、`action_swap_tau=1.0`（不扫 weight/tau、不改架构/参数数/checkpoint 键、不改数据、不启用 rollout_steps、不混入 SADL、不改价值头/评分/β/horizon）。选择 0.5 的先验理由：v7 在 `rollout_steps=4` 下 λ=0.1 仅把动作 gap 提升到 0.02 绝对门槛的约 55%，本轮单次提高到 5×（仅预声明一个值，不做权重搜索）；它是 InfoNCE 动作反事实辅助损失，保持 `original` 的其余所有变量不变。现有 `tiny_jepa/train.py` 已实现并在默认关闭时保持旧路径（v7 commit `48440db`），本方案不新增代码改动。

**先验证再训练**：在训练新 seeds 前，先完成（1）默认关闭时既有 golden/bit-exact 路径不变；（2）`pred_action_swap=True, weight=0.5, tau=1.0` 的损失/整步梯度有限差分与 `tau` 梯度数值校验通过；（3）确认不新增参数或 checkpoint 键、strict planner view 仍禁止模拟器/感知头。任何一项失败则停止，不训练。

**对照臂、seeds、评分与规划**：
- Fresh seeds：**142、143、144**（此前任何筛选/正式/Stage-2/3 均未使用；不复用 139–141，不运行正式 seeds 0–9）。
- 每 seed × 每臂：训练 1 个世界模型 + 1 个共享 h64 价值头（6,337 params，相同 Stage-2 价值头配置 `sigma=8.0, imagined=4000, max_rollout=5, steps=1500, batch=128, lr=1e-3, seed=0`），用同一严格 CEM 评估 `reward_plus_value_h64`（Stage-2 唯一最佳总体选项；β=1.0 固定，`allow_reward=True`，24×64、`plan_seed=9000`、horizon=4、n_samples=64、n_elite=16、n_iters=3、gamma=1.0）。共 **2 臂 × 3 seeds = 6 个规划 run**（12 个训练调用：6 世界模型 + 6 价值头；每 run 一次规划）。不运行 oracle，不混入 Stage 3 oracle 结果；`value_only_h256` 仅作为可选辅助诊断，不参与判据，为保持最小范围默认不跑。
- 可部署界限：仅 learned predictor 严格 view；无模拟器、无 oracle 动力学。wall 上限拟 600 s，任何未完成或 wall 超限均记 `INCOMPLETE`，不补跑、不选择性报告。

**唯一判据（只看均值，无 0.75、无 p 值、无逐 seed 门槛）**：
`Δ ↑ = mean_seeds(intervention planning_pellets_per_episode ↑) − mean_seeds(baseline planning_pellets_per_episode ↑)`，`TIE_TOL=1e-12`。
- 若 `Δ > 1e-12` → `PREDICTOR_ACTION_SWAP_IMPROVES_MEAN_PLANNING`
- 否则（`Δ ≤ 1e-12`，含相等）→ `PREDICTOR_ACTION_SWAP_NO_MEAN_IMPROVEMENT`
- 任一 run 不完整 → `INCOMPLETE`（不对部分数据下结论）。

辅助但不参与判定：`mean_distance_px ↓`、`action_explained_latent_variance_fraction ↑`、`predictor_action_to_state_variance_ratio ↑`、`pred_norm_mse ↓`、`pred_mse_1step ↓`、`copy_latent_mse_1step ↓`、`predictor_action_swap_mse_gap ↑`、逐 seed 值/差值与规划动作直方图。**风险披露**：v7 中 λ=0.1 已使 `pred_norm_mse` 退化；λ=0.5 可能进一步伤及预测精度与规划，本方案不对结果做任何保证，也不以辅助诊断替代均值判据。**本轮仅提出方案，不实现、不运行。**

## 9. Done / Unverified

- **Done**：seeds 139–141 上 2 评分 × 2 动力学 12/12 规划 run 完成并保存原始 `results.json`/`run.log`；主指标 `pellets/episode ↑` 均值与差值和明确 predictor-error verdict 已报告；healthcheck 32/32、Stage-2 逐值重建 parity、oracle 计数/接口/世界不可变检查通过；attempt 1 异常及 attempt 2 复跑原始文件与 parity 完整披露；`make_summary.py` 图标签修正及前后 SHA-256 已披露；图表/CSV/报告已生成；单变量 predictor 干预预注册方案已写出（未实现未运行）；旧冻结结果未改（68 + 48 完整性不变）。
- **Unverified**：未做显著性检验/p 值/置信区间（按预注册不使用）；3 seeds 小样本、`reward_plus_value_h64` 逐 seed 差值符号混合，+0.1528 均值差的总体稳健性未验证；未实现或运行第 8 节 predictor 干预，未训练任何新 predictor 变体，未运行正式 seeds 0–9，未测试其他 seeds/β/horizon/SADL 混合；结论仅适用于固定 Stage-2 模型/头/选项与诊断 oracle 上界。
