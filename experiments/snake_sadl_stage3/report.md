# Snake Stage 3 报告：多配置下 SADL 的下游效应

## 结论

**元判定：`SNAKE_SADL_NO_DOWNSTREAM_GAIN_IN_MAJORITY_OF_CONFIGS`。** 在预先固定的 18 个 Snake 配置、5 个全新正式种子（411–415）、共 180 次配对运行中，加入标准 SADL（`sadl_weight=0.01`，其余配置与对照完全相同、仅差 SADL）对下游潜空间规划主指标 **`planning_apples_per_episode ↑`** 的分类结果为：

- **`improved`（SADL 稳定优于 control）：1/18**
- **`worsened`（SADL 稳定劣于 control）：0/18**
- **`no_stable_difference`：17/18**
- 即 **`n_no_gain = 17/18`（94.4%）的配置没有稳定下游改善**，支持“在大多数 Snake 设置下 SADL 无助于下游”的判断（不包含任何稳定变差配置）。

唯一稳定改善的配置是 `action_bias_residual_600`：`planning_apples_per_episode ↑` 0.4833 → 0.6917（配对均值差 +0.2083，5/5 种子改善，精确单侧 p = 0.03125，超过随机参考 0.6667）；其余 17 个配置均无稳定差异。该配置是 18 个配置中的单点例外，且 `planning_success_rate ↑` 仍为 0（0/18 配置有稳定改善）。

**重要限定（规划 headroom）**：18 个配置中只有 **3/18** 配置的 control 均值超过确定性随机参考 **`random_apples_per_episode ↑`**（`default_2000` 0.7000 vs 0.6667；`expanded_residual_action_aux_600` 0.6750 vs 0.6667；`env_grid4` 0.8583 vs 0.6250），SADL 均值超过随机参考的仅 **2/18**（`env_grid4` 0.9333；`action_bias_residual_600` 0.6917）。因此在 15/18 配置中连对照模型的规划表现也低于随机参照，**“无稳定下游改善”不等于“已证明 SADL 有害”**：它说明在当前 Snake 潜空间规划协议与这些配置下，SADL 没有把表示层改善转化为下游任务收益；任务的绝对可解性/评测分辨力仍是限制。

## 1. 预注册、执行与校验

- 协议：`experiments/snake_sadl_stage3/protocol.md`（预注册提交 `8dd371d`）。
- 配置集合（18 个，全部从探索性 pilot 原样保留，未按 pilot 方向筛选）：`default_600`、`default_2000`、`residual_600`、`residual_2000`、`action_aux_600`、`action_aux_trans_600`、`expanded_residual_action_aux_600`、`expanded_residual_action_aux_2000`、`action_bias_residual_600`、`rollout2_600`、`online_target_600`、`latent64_600`、`env_grid4`、`env_grid16`、`env_apples3`、`env_apples8`、`env_greedy0p5`、`data_episodes256`。
- 每配置两臂：`control` = `BASE_TRAIN_CONFIG`（Stage 1/2 的 `TRAIN_CONFIG` + `sigreg_weight=0.1`）+ 配置覆盖项；`sadl` = 同配置 + `{sadl_weight: 0.01, sadl_ridge: 1e-3, sadl_snr: 9.0, sadl_demand_alpha: 0.5, sadl_eps: 1e-6}`。两臂唯一差异是 SADL。
- 正式种子：411–415（未用于任何探索；pilot 仅用 seed 201，烟雾检查 seed 401 仅 control 已披露并排除）。总计 18 配置 × 2 臂 × 5 种子 = **180 次运行**；每个种子碎片 `parts/seed41*.json` 含 36 次运行，`parts/*.log` 各 36 行。
- 运行环境：单线程 BLAS（`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`）；本机多线程 OpenBLAS 约 400 步后出现约 100 倍降速，故 Stage 3 统一单线程。该设置与 Stage 1/2 不同，本报告只做 Stage 3 内配对比较，不做跨阶段逐位数值比较。
- 健康检查：seed 411 × 4 配置（`default_600, default_2000, env_grid16, expanded_residual_action_aux_600`）× 2 臂 = 8 次运行。`make_summary.py` 的 22 项校验全部通过（`verification.all_checks_passed=True`，`n_failed_checks=[]`）：180 运行完整无重复、全部数值有限、历史行数等于训练步数、配置装配正确、SADL 训练桥激活（90/90 SADL 运行的 `train_bridge_active_fraction ↑` > 0，均值 0.8467，最小单次 0.2133，最大 0.9983；control 全为 0）、healthcheck 与正式 seed 411 对应运行剔除计时字段后逐位一致（`max_abs_diff = 0.0`，8/8 对比）。
- 环境一致性代码事实：冻结的 `s1.evaluate_all_planners_snake` 调用的 `evaluate_policy_snake` 在函数定义时把 `grid/n_apples` 默认值绑定为 8/5，会在 `env_*` 配置上评估错环境。Stage 3 在 `examples/snake_sadl_stage3.py` 的 `evaluate_planners` 中显式传入配置的 `grid/n_apples` 给 CEM、随机与贪心参考；默认配置与冻结 `s1` 的随机参考、贪心参考和数据统计完全一致（`default_random_reference_matches_s1=True`、`default_greedy_reference_matches_s1=True`、`default_data_stats_match_s1=True`），环境变体使用各自参考（如 `env_grid16`：grid=16，随机 0.4583，贪心 4.2083；`env_grid4`：grid=4，随机 0.6250）。

## 2. 主指标：逐配置配对规划结果

配对门定义为 `paired_gate(control, sadl, higher_is_better=True, min_improved=5)`：5 个种子中 5/5 严格改善、均值差 > 0 且精确单侧符号翻转 p < 0.05 才判 `improved`；`worsened` 为反向配对门同样满足。随机参考为确定性 `random_apples_per_episode ↑`，贪心参考为特权 `greedy_apples_per_episode ↑`。

| 配置 | control `planning_apples_per_episode ↑` 均值 ± std | sadl 均值 ± std | 随机参考 ↑ | 贪心参考 ↑ | 配对均值差 (sadl−control) | 改善种子 | 改善 p | 稳定改善 | 稳定变差 | 分类 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `default_600` | 0.4833 ± 0.1200 | 0.5083 ± 0.1037 | 0.6667 | 5.0000 | +0.0250 | 2/5 | 0.2500 | False | False | `no_stable_difference` |
| `default_2000` | 0.7000 ± 0.1941 | 0.5500 ± 0.0995 | 0.6667 | 5.0000 | -0.1500 | 2/5 | 0.9062 | False | False | `no_stable_difference` |
| `residual_600` | 0.4250 ± 0.1514 | 0.5000 ± 0.1887 | 0.6667 | 5.0000 | +0.0750 | 2/5 | 0.2500 | False | False | `no_stable_difference` |
| `residual_2000` | 0.4833 ± 0.0632 | 0.5750 ± 0.0745 | 0.6667 | 5.0000 | +0.0917 | 4/5 | 0.0625 | False | False | `no_stable_difference` |
| `action_aux_600` | 0.6417 ± 0.0812 | 0.5583 ± 0.1337 | 0.6667 | 5.0000 | -0.0833 | 2/5 | 0.8438 | False | False | `no_stable_difference` |
| `action_aux_trans_600` | 0.5917 ± 0.1079 | 0.6083 ± 0.2096 | 0.6667 | 5.0000 | +0.0167 | 2/5 | 0.5000 | False | False | `no_stable_difference` |
| `expanded_residual_action_aux_600` | 0.6750 ± 0.1941 | 0.6333 ± 0.1542 | 0.6667 | 5.0000 | -0.0417 | 2/5 | 0.6875 | False | False | `no_stable_difference` |
| `expanded_residual_action_aux_2000` | 0.5500 ± 0.1455 | 0.5917 ± 0.1118 | 0.6667 | 5.0000 | +0.0417 | 2/5 | 0.3750 | False | False | `no_stable_difference` |
| `action_bias_residual_600` | 0.4833 ± 0.1491 | 0.6917 ± 0.0632 | 0.6667 | 5.0000 | +0.2083 | 5/5 | 0.0312 | True | False | **`improved`** |
| `rollout2_600` | 0.4667 ± 0.1849 | 0.6000 ± 0.0228 | 0.6667 | 5.0000 | +0.1333 | 3/5 | 0.1250 | False | False | `no_stable_difference` |
| `online_target_600` | 0.4917 ± 0.1651 | 0.5417 ± 0.2041 | 0.6667 | 5.0000 | +0.0500 | 3/5 | 0.3438 | False | False | `no_stable_difference` |
| `latent64_600` | 0.5333 ± 0.1229 | 0.5250 ± 0.1491 | 0.6667 | 5.0000 | -0.0083 | 2/5 | 0.5938 | False | False | `no_stable_difference` |
| `env_grid4` | 0.8583 ± 0.1369 | 0.9333 ± 0.1271 | 0.6250 | 5.0000 | +0.0750 | 2/5 | 0.2500 | False | False | `no_stable_difference` |
| `env_grid16` | 0.3167 ± 0.1401 | 0.2750 ± 0.0697 | 0.4583 | 4.2083 | -0.0417 | 2/5 | 0.8125 | False | False | `no_stable_difference` |
| `env_apples3` | 0.3667 ± 0.1229 | 0.3000 ± 0.0456 | 0.5000 | 3.0000 | -0.0667 | 2/5 | 0.8750 | False | False | `no_stable_difference` |
| `env_apples8` | 0.7750 ± 0.1304 | 0.7833 ± 0.3110 | 1.0000 | 7.8333 | +0.0083 | 2/5 | 0.5000 | False | False | `no_stable_difference` |
| `env_greedy0p5` | 0.6000 ± 0.2157 | 0.5000 ± 0.1976 | 0.6667 | 5.0000 | -0.1000 | 1/5 | 0.8750 | False | False | `no_stable_difference` |
| `data_episodes256` | 0.5333 ± 0.0995 | 0.5833 ± 0.1473 | 0.6667 | 5.0000 | +0.0500 | 3/5 | 0.3438 | False | False | `no_stable_difference` |

补充事实：所有 18 配置、两臂的所有运行 **`planning_success_rate ↑` 均为 0**，`planning_death_rate ↓` 约 99%（全配置均值 0.9917 control → 0.9880 SADL）。`action_bias_residual_600` 的 5 个 SADL 规划值分别为 0.7500、0.5833、0.7083、0.7083、0.7083，control 为 0.6250、0.3750、0.6250、0.5000、0.2917；即便该配置的成功率仍为 0%，且只是 18 个配置中的一个（多重比较下需谨慎解读），不足以改变多数结论。

## 3. 次要指标（描述性，不改变元判定）

下表逐指标汇总 18 个配置各自配对门的结果（`min_improved=5`）。`稳定改善/稳定变差` 是该指标在 18 个配置中达到预注册稳定门限的配置数；“配置均值”是 18 个配置各自 5 种子均值的平均（描述性，不作推断）。

| 类别 | 指标（方向） | 稳定改善配置 | 稳定变差配置 | control 配置均值 → SADL 配置均值 |
|---|---|---:|---:|---:|
| 下游 | `planning_apples_per_episode ↑` | 1/18 | 0/18 | 0.55417 → 0.56991 |
| 下游 | `planning_success_rate ↑` | 0/18 | 0/18 | 0.00000 → 0.00000 |
| 下游 | `planning_death_rate ↓` | 0/18 | 0/18 | 0.99167 → 0.98796 |
| 预测 | `pred_norm_mse ↓` | 0/18 | 0/18 | 1.15493 → 1.15867 |
| 预测 | `pred_mse_1step ↓` | 3/18 | 2/18 | 0.15645 → 0.15677 |
| 预测 | `copy_latent_mse_1step ↓` | 2/18 | 1/18 | 0.13839 → 0.13811 |
| 预测 | `pellet_err_px ↓` | 0/18 | 0/18 | 11.96499 → 11.97925 |
| 预测 | `agent_err_px ↓` | 0/18 | 3/18 | 7.60335 → 7.62766 |
| 预测 | `reward_corr ↑` | 0/18 | 1/18 | 0.16104 → 0.16157 |
| 预测 | `reward_mse ↓` | 0/18 | 0/18 | 0.31760 → 0.31844 |
| 预测 | `action_explained_latent_variance_fraction ↑` | 0/18 | 5/18 | 0.04288 → 0.04262 |
| 预测 | `predictor_action_to_state_variance_ratio ↑` | 3/18 | 0/18 | 0.01306 → 0.01313 |
| 价值 | `value_real_corr ↑` | 0/18 | 0/18 | 0.19315 → 0.19564 |
| 价值 | `value_imag1_corr ↑` | 0/18 | 0/18 | 0.16556 → 0.16777 |
| 表示几何 | `h_effective_rank ↑` | 18/18 | 0/18 | 9.56145 → 10.01902 |
| 表示几何 | `z_effective_rank ↑` | 12/18 | 0/18 | 4.03000 → 4.08596 |
| 表示几何 | `h_top_eigen_share ↓` | 14/18 | 0/18 | 0.43005 → 0.42087 |
| 表示几何 | `h_centered_energy_fraction ↑` | 16/18 | 0/18 | 0.41820 → 0.42700 |
| 表示几何 | `z_centered_energy_fraction ↑` | 2/18 | 0/18 | 0.72515 → 0.72633 |
| 容量/供给 | `q ↑` | 15/18 | 0/18 | 0.45390 → 0.45782 |
| 容量/供给 | `k_exc ↑` | 18/18 | 0/18 | 0.30145 → 0.31036 |
| 容量/供给 | `k_tr ↑` | 15/18 | 0/18 | 0.97390 → 0.97466 |
| SADL 诊断 | `sadl_gap ↓` | 11/18 | 0/18 | 0.40380 → 0.38370 |
| SADL 诊断 | `sadl_loss ↓` | 11/18 | 0/18 | 0.17579 → 0.15659 |
| SADL 桥 | `train_bridge_active_fraction ↑` | 18/18 | 0/18 | 0.00000 → 0.84671 |
| SADL 桥 | `train_sadl_gap_max ↑` | 18/18 | 0/18 | 0.00000 → 0.44572 |
| 探针 | `probe_h_head_row_r2 ↑` | 1/18 | 1/18 | 0.61505 → 0.61694 |
| 探针 | `probe_z_head_row_r2 ↑` | 1/18 | 0/18 | 0.61262 → 0.61406 |
| 探针 | `probe_h_direction_r2 ↑` | 0/18 | 0/18 | 0.02383 → 0.02383 |
| 探针 | `probe_z_direction_r2 ↑` | 0/18 | 0/18 | 0.02647 → 0.02701 |

**分层解读**：

1. **接入与机制成立**：90/90 个 SADL 运行训练期桥激活（`train_bridge_active_fraction ↑` > 0，均值 0.8467；18/18 配置稳定高于 control）；SADL 自身的差分量、容量供给指标在多数配置中稳定变化，与 Stage 1/2 的机制结论一致。
2. **表示层仍然稳定改善**：`h_effective_rank ↑` 18/18 配置稳定改善，`z_effective_rank ↑` 12/18，`h_top_eigen_share ↓` 14/18，`h_centered_energy_fraction ↑` 16/18，`k_exc ↑` 18/18，`q ↑` 15/18，`k_tr ↑` 15/18。这些是 SADL 机制/表示几何指标，不是任务收益。
3. **预测层没有稳定整体改善**：`pred_norm_mse ↓` 0/18 稳定改善（均值反而略升 1.1549 → 1.1587）；`pred_mse_1step ↓` 仅 3/18 改善、2/18 稳定变差；`action_explained_latent_variance_fraction ↑` 0/18 改善、5/18 稳定变差；`value_real_corr ↑`、`value_imag1_corr ↑`、`reward_corr ↑` 均 0/18 稳定改善；14 项线性探针中最多 1/18 配置稳定改善。
4. **下游规划**：只有 `action_bias_residual_600` 1/18 稳定改善，17/18 无稳定差异，0/18 稳定变差。没有证据显示 SADL 在多数配置上损害下游，也没有证据显示它在多数配置上帮助下游。

## 4. 解释边界与限制

- 本阶段结论限定于预注册的 18 个 Snake 配置、给定训练/诊断/规划协议、种子 411–415 和 `sadl_weight=0.01` 的标准 SADL 臂；不外推到其他架构、任务或更强 SADL 剂量。
- **Headroom 限制**：15/18 配置 control 规划均值低于随机参考，所有配置的两臂规划成功率均为 0%。当前 Snake 潜价值 CEM 规划器整体远未解出任务，因此“无稳定下游改善”更应理解为“SADL 的表示层收益未转化为现有下游评测收益”；该评测在多数配置上本身缺乏正向分辨力。
- 18 个配置各自做配对检验，未做多重比较校正；唯一 `improved` 配置 p=0.03125 处于 0.05 边缘，且仅 1/18，不足以支持“SADL 在多数设置下有助于下游”。
- 单线程 BLAS 是执行环境修正，不改变配对设计；不将 Stage 3 绝对数值与 Stage 1/2 多线程运行逐位比较。
- 探索性披露：pilot（seed 201，18 配置 × 2 臂含规划）与 runner 烟雾检查（seed 401，`default_600` 仅 control，排除于正式种子）已在协议第 6 节披露；18 个 pilot 配置原样进入正式实验，未按 pilot 方向筛选；正式种子 411–415 全新。pilot 数据不进入本报告的任何结论统计。

## 5. 产物与复现

- 预注册文件：`experiments/snake_sadl_stage3/protocol.md` 与 `examples/snake_sadl_stage3.py`；冻结文件 SHA-256 在协议第 7 节，测试 `tests/test_snake_stage3_artifacts.py` 校验 7 个注册文件哈希与产物一致性。
- 结果与校验：`experiments/snake_sadl_stage3/results.json`（含 180 个运行、逐配置 summary/contrasts/分类/headroom/22 项校验）、`summary_table.csv`、`config_classification.csv`、`contrasts.csv`、`per_seed_metrics.csv`、`make_summary.py`、`make_summary.log`。
- 健康检查：`healthcheck.json`、`healthcheck.log`（8 次运行）；正式碎片：`parts/seed411.json` … `parts/seed415.json` 与对应 `parts/seed41*.log`（各 36 行）。
- 复现命令（仓库根目录，Bash；单线程 BLAS）：

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/c/ProgramData/miniforge3/python.exe
$PY -m pytest tests/test_snake.py tests/test_snake_stage3_artifacts.py -q
$PY examples/snake_sadl_stage3.py --seeds 411 \
  --configs default_600,default_2000,env_grid16,expanded_residual_action_aux_600 \
  --out experiments/snake_sadl_stage3/healthcheck.json --overwrite \
  > experiments/snake_sadl_stage3/healthcheck.log 2>&1
for s in 411 412 413 414 415; do
  $PY -u examples/snake_sadl_stage3.py --seeds $s \
    --out experiments/snake_sadl_stage3/parts/seed$s.json --overwrite \
    > experiments/snake_sadl_stage3/parts/seed$s.log 2>&1 &
done
wait
$PY experiments/snake_sadl_stage3/make_summary.py \
  --parts experiments/snake_sadl_stage3/parts/seed411.json \
          experiments/snake_sadl_stage3/parts/seed412.json \
          experiments/snake_sadl_stage3/parts/seed413.json \
          experiments/snake_sadl_stage3/parts/seed414.json \
          experiments/snake_sadl_stage3/parts/seed415.json \
  --healthcheck experiments/snake_sadl_stage3/healthcheck.json \
  --out experiments/snake_sadl_stage3/results.json \
  > experiments/snake_sadl_stage3/make_summary.log 2>&1
```
