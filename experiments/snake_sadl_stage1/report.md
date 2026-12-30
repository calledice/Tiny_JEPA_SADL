# Snake Stage 1 报告：固定苹果贪吃蛇主环境上的 SADL 接入与基线对照（seeds 201–210）

## 结论

- **Verdict：`SNAKE_SADL_NO_STABLE_PRED_NORM_IMPROVEMENT`**。SIGReg+SADL 相对 SIGReg，主指标 `pred_norm_mse ↓`（越低越好）在 10 seeds 中 5 改善 / 4 变差 / 1 持平，平均改善 +0.00137（1.1838 → 1.1824，相对 0.12%），精确单侧符号翻转 p = 0.1387，未通过预注册门（要求 ≥8/10 seeds 严格改善且 p < 0.05）。
- **接入通过**：固定苹果 `SnakeWorld` + 变长 episode `valid` mask 已接入 `train_on_data`；30 个世界模型全部完成，健康检查 17 项自校验全过，healthcheck（seed 201）与正式批 seed 201 排除 timing 后字段级 exact（`max_abs_diff = 0.0`）；`tests/test_snake.py` 11 项通过。
- **桥激活预检**：训练期 `sigreg_sadl` 臂有 9/10 seeds 出现 q > k 的梯度（平均 42.08% 训练步桥激活，`sadl_gap` 最大均值 0.2269）；评估期仍有 4/10 seeds（203/205/207/208）桥激活。SADL 并非完全 no-op，但其作用未转化为预测或规划收益。
- **SIGReg 对照（描述性）**：相对 baseline，SIGReg 显著提高表示健康与容量（H 有效秩 6.9047 → 8.0559，↑，10/10；Z 有效秩 3.5143 → 3.9622，↑，9/10；需求 q 0.0489 → 0.2642，↑，10/10；供给 k_exc 0.2487 → 0.2798，↑，10/10），并使原始 `pred_mse_1step ↓` 0.1817 → 0.1617（10/10）。但 `pred_norm_mse ↓` 反而略差（1.1668 → 1.1838，仅 2/10 改善），因为 copy 基线 `copy_latent_mse_1step ↓` 从 0.1557 降到 0.1362 的幅度更大。**表示健康/容量改善不等于归一化预测改善，更不等于任务收益。**
- **SADL 在表示侧的可测差异（描述性）**：相对 SIGReg，SADL 使 H 有效秩 8.0559 → 8.1454（↑，8/10，p = 0.0039，过门）与 k_exc 0.2798 → 0.2818（↑，9/10，p = 0.0020，过门），Z 有效秩 3.9622 → 3.9853（↑，7/10，p = 0.0293，未达 8/10 门）；但原始 `pred_mse_1step ↓` 0.1617 → 0.1619（2/10 改善）与规划读出均无稳定改善。
- **规划（描述性）**：600 步默认 TinyJEPA 的 latent-value CEM 规划在固定 24 episodes 上平均吃 0.54–0.58 个苹果（↑），成功率 0% ↑，死亡率约 100% ↓ 未改善；**低于随机策略参考 0.6667 个/局**，远低于特权 greedy 参考 5.0 个/局（成功率 100%）。当前世界模型/价值头/规划器尚不足以支撑规划任务结论，本阶段规划数字只用于暴露瓶颈。
- **Post-registration 修正披露**：原预注册脚本 `examples/snake_sadl_compare.py` 的 `compute_contrasts` 把 `paired_gate` 的 treatment/reference 参数顺序传反，导致 `results.json` 初次写入的 contrasts 块方向反转。已由 `experiments/snake_sadl_stage1/make_summary.py` 基于原始逐 run 指标重算（不重训、不改 raw runs）：原块保留于 `contrasts_original_swapped_args`，修正后写入 `contrasts` 与 `contrasts_corrected.json`；verdict 用修正后门重新计算仍为 `SNAKE_SADL_NO_STABLE_PRED_NORM_IMPROVEMENT`（5/10 改善不满足 ≥8/10）。预注册代码文件哈希保持不变。

## 1. 环境与接入事实

主环境 `SnakeWorld`（`tiny_jepa/_snake.py`，纯 numpy）：

- 32×32 灰度画布；8×8 棋盘（每格 4px，3×3 内块 + 1px 间隔）；4 个绝对方向动作；反向被忽略。
- 初始蛇长 3，头 (4,4)，朝右；reset 时按种子从空格无放回生成 `n_apples=5` 个苹果，**固定不变、吃掉不重生**；全部吃完 `done_reason="all_apples"` 结束，撞墙/撞自身也结束；结束后 `step` 为空操作。
- `collect_episodes` 输出 Orby 兼容键 + `valid (N,T)` mask + padding（重复末帧、动作 0、奖励 0）+ 状态标签（蛇头/方向/长度/最近苹果/剩余苹果数）。

固定数据统计（`results.json: data_stats`）：

| 数据 | episodes×steps | valid 转移 | padding 转移 | 平均长度 | 成功率 | 平均吃苹果 |
|---|---|---:|---:|---:|---:|---:|
| 训练（seed 12345, greedy_prob 0.8） | 128×32 | 2184 | 1912 | 17.06 | 53.13% | 3.94 |
| held-out（seed 54321, greedy_prob 0.8） | 32×32 | 593 | 431 | 18.53 | 50.00% | 4.00 |

接入验证：

- `tests/test_snake.py`：11 passed（固定苹果/不重生/吃完结束、墙与自身碰撞、反向忽略、shaped 势函数、greedy 全吃、collect 契约与 padding、`_sample`/`_sample_seq` 对 padding 投毒不采样、`train_on_data` + valid + SADL 冒烟、`valid=None` 与原路径逐值一致）。
- 健康检查 `healthcheck.json`：17 项自校验全部 True；`greedy_reference` 在规划 episodes 上 24/24 成功；正式批 `healthcheck_parity.exact_match = True`（`max_abs_diff = 0.0`）。

## 2. 预注册配置与判定

- 臂：`baseline` / `sigreg`（`sigreg_weight=0.03`）/ `sigreg_sadl`（再 `sadl_weight=0.01`，ridge 1e-3，snr 9.0，alpha 0.5，eps 1e-6）。
- 训练：600 steps，batch 128，lr 3e-4，默认 TinyJEPA（`pred_residual=False`，`capacity="default"`，`n_actions=4`），`valid` mask 传入。
- 主判据：`sigreg_sadl` vs `sigreg` 配对 `pred_norm_mse ↓`；≥8/10 seeds 严格改善、平均改善 > 0、精确单侧符号翻转 p < 0.05。
- 规划与所有其它指标：描述性，不参与 verdict。
- 详细协议：`experiments/snake_sadl_stage1/protocol.md`（预注册 commit `3d82059`）。

## 3. 表示健康、SADL 容量与桥激活（10 seeds 均值 ± 样本标准差）

| 指标 | baseline | sigreg | sigreg_sadl | 方向 |
|---|---:|---:|---:|---|
| H 有效秩 | 6.9047 ± 2.3422 | 8.0559 ± 2.2432 | 8.1454 ± 2.2851 | ↑ |
| Z 有效秩 | 3.5143 ± 1.1807 | 3.9622 ± 1.1190 | 3.9853 ± 1.1283 | ↑ |
| H top eigen share | 0.5258 ± 0.1357 | 0.4723 ± 0.1143 | 0.4690 ± 0.1152 | ↓ |
| Z top eigen share | 0.6435 ± 0.1683 | 0.5937 ± 0.1557 | 0.5918 ± 0.1560 | ↓ |
| H centered energy frac | 0.3620 ± 0.0396 | 0.3944 ± 0.0288 | 0.3960 ± 0.0291 | ↑ |
| Z centered energy frac | 0.4619 ± 0.1052 | 0.5667 ± 0.0980 | 0.5669 ± 0.0970 | ↑ |
| 需求 q_reg | 0.0455 ± 0.1278 | 0.2697 ± 0.1689 | 0.2710 ± 0.1674 | ↑ |
| 需求 q_exc | 0.2459 ± 0.0551 | 0.2920 ± 0.0475 | 0.2931 ± 0.0477 | ↑ |
| 需求 q | 0.0489 ± 0.1192 | 0.2642 ± 0.1282 | 0.2656 ± 0.1277 | ↑ |
| 容量 k_exc (F_exc) | 0.2487 ± 0.0382 | 0.2798 ± 0.0291 | 0.2818 ± 0.0302 | ↑ |
| 容量 k_tr (F_tr) | 0.9713 ± 0.0075 | 0.9768 ± 0.0041 | 0.9771 ± 0.0040 | ↑ |
| 供给 k = min | 0.2487 ± 0.0382 | 0.2798 ± 0.0291 | 0.2818 ± 0.0302 | ↑ |
| bridge_active @eval | 0.1000 ± 0.3162 | 0.4000 ± 0.5164 | 0.4000 ± 0.5164 | ↓（评价时仍有缺口） |
| sadl_gap @eval | 0.0215 ± 0.0678 | 0.0885 ± 0.1315 | 0.0848 ± 0.1259 | ↓ |
| sadl_loss @eval | 0.0046 ± 0.0146 | 0.0234 ± 0.0458 | 0.0215 ± 0.0420 | ↓ |
| 训练期桥激活比例（sigreg_sadl） | — | — | 0.4208 ± 0.3022 | — |
| 训练期 sadl_gap 最大值（sigreg_sadl） | — | — | 0.2269 ± 0.1189 | — |

桥激活逐 seed（`sigreg_sadl`）：

- 训练期桥激活比例：seed 201 = 0.000（全程未激活），202–210 为 0.125–0.867；9/10 seeds 出现过 q > k。
- 评估期 `bridge_active == 1` 的 seed：203、205、207、208（4/10）；其余 6 个 seed 评估时 q ≤ k（SADL 梯度为 0）。

要点：baseline 的 Z 明显低秩且多个 seed 的需求 q_reg 为 0（`q_reg` 均值仅 0.0455、std 0.1278），符合“需求侧塌缩”预检；SIGReg 把 q 推高到 0.2642、把 k_exc 从 0.2487 提到 0.2798，但 q 与 k 很接近，导致 SADL 只在部分 seed/训练阶段出现 q > k。

## 4. 预测、读出头与线性探针（10 seeds 均值 ± 样本标准差）

| 指标 | baseline | sigreg | sigreg_sadl | 方向 |
|---|---:|---:|---:|---|
| **pred_norm_mse（主）** | 1.1668 ± 0.0743 | 1.1838 ± 0.0646 | 1.1824 ± 0.0634 | ↓ |
| pred_mse_1step | 0.1817 ± 0.0186 | 0.1617 ± 0.0232 | 0.1619 ± 0.0228 | ↓ |
| copy_latent_mse_1step | 0.1557 ± 0.0120 | 0.1362 ± 0.0148 | 0.1366 ± 0.0147 | ↓ |
| pellet_err_px | 11.7763 ± 0.4994 | 11.7704 ± 0.4806 | 11.8091 ± 0.4935 | ↓ |
| agent_err_px | 7.1525 ± 0.5209 | 7.2820 ± 0.5417 | 7.2665 ± 0.5521 | ↓ |
| reward_mse | 0.2957 ± 0.0274 | 0.2961 ± 0.0245 | 0.2966 ± 0.0242 | ↓ |
| reward_corr | 0.1687 ± 0.0471 | 0.1739 ± 0.0473 | 0.1747 ± 0.0475 | ↑ |
| action_explained_latent_variance_fraction | 0.0500 ± 0.0168 | 0.0434 ± 0.0139 | 0.0432 ± 0.0140 | ↑ |
| predictor_action_to_state_variance_ratio | 0.0106 ± 0.0017 | 0.0127 ± 0.0013 | 0.0127 ± 0.0013 | ↑ |
| value_real_corr | 0.2156 ± 0.0408 | 0.2199 ± 0.0433 | 0.2115 ± 0.0409 | ↑ |
| value_imag1_corr | 0.1603 ± 0.0596 | 0.1729 ± 0.0689 | 0.1555 ± 0.0777 | ↑ |

线性探针（H / Z 的 held-out R²，↑，10 seeds 均值；完整 14 项见 `summary_table.csv`）：

| 目标 | probe_h baseline / sigreg / sadl | probe_z baseline / sigreg / sadl |
|---|---|---|
| 蛇头 row | 0.632 / 0.628 / 0.627 | 0.624 / 0.623 / 0.622 |
| 蛇头 col | 0.618 / 0.622 / 0.624 | 0.613 / 0.611 / 0.615 |
| 方向（4 类） | 0.016 / 0.012 / 0.014 | 0.021 / 0.020 / 0.021 |
| 长度 | 0.296 / 0.292 / 0.285 | 0.234 / 0.235 / 0.228 |
| 最近苹果 row | 0.242 / 0.231 / 0.231 | 0.246 / 0.238 / 0.239 |
| 最近苹果 col | 0.107 / 0.116 / 0.116 | 0.134 / 0.146 / 0.145 |
| 剩余苹果数 | 0.296 / 0.292 / 0.285 | 0.234 / 0.235 / 0.228 |

要点：所有臂 `pred_norm_mse > 1`（预测器输出比 copy 更差），说明 600 步默认配置下世界模型 predictor 是主要瓶颈；H/Z 能线性读出蛇头位置（R²≈0.62）但方向几乎不可读（R²≈0.02），动作解释方差仅约 4–5%。表示健康指标（有效秩、q、k_exc）在 SIGReg/SADL 下显著变化，但探针 R² 几乎不变，进一步说明“表示健康 ≠ 下游可读性/任务效果”。

## 5. 规划（描述性；24 episodes × 最多 32 步，固定 seeds 9000–9023）

| 指标 | baseline | sigreg | sigreg_sadl | random 参考 | greedy 参考（特权） | 方向 |
|---|---:|---:|---:|---:|---:|---|
| apples_per_episode | 0.5417 ± 0.1643 | 0.5750 ± 0.1557 | 0.5417 ± 0.1483 | 0.6667（固定） | 5.0000 | ↑ |
| success_rate | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | ↑ |
| death_rate | 0.9958 ± 0.0132 | 0.9958 ± 0.0132 | 1.0000 | 1.0000 | 0.0000 | ↓ |
| mean_steps | 7.2250 ± 1.0342 | 7.1250 ± 0.9594 | 7.6833 ± 1.3277 | — | — | context |

要点：latent-value CEM 规划（严格 encode+pred 视图，无坐标/感知头捷径）在 10 个 seed 上均未超过随机参考 0.6667 个/局，与 SIGReg 引入前一样受 predictor 质量与 value head 读出（`value_real_corr ≈ 0.22`）限制；greedy 参考证明环境本身可解（5/5 苹果、100% 成功）。本阶段没有任务层面的规划收益可宣称。

## 6. 修正后的配对对比（正差值 = treatment 相对 reference 改善）

`pred_norm_mse ↓`：

| 对比（treatment vs reference） | reference / treatment 均值 | 改善 / 变差 / 持平 seeds | 平均改善 | p（精确单侧） | 稳定改善门（≥8/10 且 p<0.05） |
|---|---|---:|---:|---:|---|
| `sigreg_sadl` vs `sigreg`（主） | 1.1838 / 1.1824 | 5 / 4 / 1 | +0.00137 | 0.1387 | **False** |
| `sigreg` vs `baseline`（描述） | 1.1668 / 1.1838 | 2 / 8 / 0 | −0.01700 | 0.9883 | False |
| `sigreg_sadl` vs `baseline`（描述） | 1.1668 / 1.1824 | 2 / 8 / 0 | −0.01563 | 0.9883 | False |

`planning_apples_per_episode ↑`（描述，不参与 verdict）：

| 对比 | reference / treatment 均值 | 改善 / 变差 / 持平 | 平均改善 | p | 稳定改善 |
|---|---|---:|---:|---:|---|
| `sigreg_sadl` vs `sigreg` | 0.5750 / 0.5417 | 4 / 3 / 3 | −0.03333 | 0.7969 | False |
| `sigreg` vs `baseline` | 0.5417 / 0.5750 | 7 / 3 / 0 | +0.03333 | 0.3369 | False |
| `sigreg_sadl` vs `baseline` | 0.5417 / 0.5417 | 4 / 6 / 0 | 0.00000 | 0.5254 | False |

`h_effective_rank ↑` / `z_effective_rank ↑` / `k_exc ↑`（描述）：

| 对比 | H 有效秩（改善 seeds, 均值差, p） | Z 有效秩 | k_exc |
|---|---|---|---|
| `sigreg` vs `baseline` | 10/10, +1.1512, 0.0010 (stable) | 9/10, +0.4479, 0.0029 (stable) | 10/10, +0.0310, 0.0010 (stable) |
| `sigreg_sadl` vs `sigreg` | 8/10, +0.0895, 0.0039 (stable) | 7/10, +0.0231, 0.0293 (not) | 9/10, +0.0020, 0.0020 (stable) |
| `sigreg_sadl` vs `baseline` | 10/10, +1.2407, 0.0010 (stable) | 10/10, +0.4711, 0.0010 (stable) | 10/10, +0.0331, 0.0010 (stable) |

逐 seed `pred_norm_mse`（baseline / sigreg / sigreg_sadl）：

| seed | baseline | sigreg | sigreg_sadl | sadl − sigreg |
|---:|---:|---:|---:|---:|
| 201 | 1.0803 | 1.0866 | 1.0866 | +0.0000 |
| 202 | 1.0972 | 1.1112 | 1.1124 | +0.0012 |
| 203 | 1.2366 | 1.2431 | 1.2458 | +0.0026 |
| 204 | 1.0899 | 1.1525 | 1.1555 | +0.0030 |
| 205 | 1.2243 | 1.2164 | 1.2177 | +0.0013 |
| 206 | 1.2679 | 1.2602 | 1.2565 | −0.0037 |
| 207 | 1.1612 | 1.1737 | 1.1732 | −0.0005 |
| 208 | 1.2448 | 1.2675 | 1.2597 | −0.0077 |
| 209 | 1.0844 | 1.1217 | 1.1168 | −0.0048 |
| 210 | 1.1812 | 1.2048 | 1.1996 | −0.0052 |

逐 seed `planning_apples_per_episode`（baseline / sigreg / sigreg_sadl）：见 `per_seed_metrics.csv`。

## 7. 证据边界与下一步

- 本阶段只覆盖 Snake `grid=8, n_apples=5, greedy_prob=0.8`、600 steps、batch 128、默认容量/predictor、3 臂各 10 seeds；不外推到其它棋盘/苹果数/更长训练或其它架构。
- 已证实的：环境规则与 `valid` mask 接入口径正确；Snake 上 baseline 确有 Z 低秩/需求塌缩，SIGReg 修复表示与容量；SADL 在训练期 9/10 seeds 出现 q > k 且有可测的 H 有效秩/k_exc 微弱提升，但主指标 `pred_norm_mse ↓` 与规划均无稳定改善；规划在当前 600 步模型下甚至低于随机。
- 下一步（Stage 2）应先解决 predictor 瓶颈（`pred_norm_mse > 1`、动作解释方差约 4–5%、方向探针 R²≈0.02、规划低于随机），例如更长训练预算/容量/预测器目标对照，再重新检验 SADL 桥是否在有效模型上产生任务收益；不能把本阶段的表示健康变化当作任务收益。

## 8. 产物与复现

- 协议：`protocol.md`（预注册 commit `3d82059`）；脚本：`examples/snake_sadl_compare.py`；环境：`tiny_jepa/_snake.py`；接入：`tiny_jepa/train.py`（可选 `valid`，默认 `None` 逐值不变）；测试：`tests/test_snake.py`、`tests/test_snake_stage1_artifacts.py`。
- 原始结果：`results.json`（含 `contrasts_original_swapped_args` 与 `post_registration_changes`）、`healthcheck.json`、`run.log`、`healthcheck.log`、`contrasts_corrected.json`、`summary_table.csv`、`per_seed_metrics.csv`、`make_summary.py`、`make_summary.log`。
- 冻结文件 SHA-256 见 `protocol.md` 第 8 节；预注册后 6 个冻结代码文件均未改动。
- 复现：

```bash
/c/ProgramData/miniforge3/python.exe -m pytest tests/test_snake.py -q
/c/ProgramData/miniforge3/python.exe examples/snake_sadl_compare.py --healthcheck \
  --overwrite --out experiments/snake_sadl_stage1/healthcheck.json
/c/ProgramData/miniforge3/python.exe examples/snake_sadl_compare.py --overwrite \
  --out experiments/snake_sadl_stage1/results.json
/c/ProgramData/miniforge3/python.exe experiments/snake_sadl_stage1/make_summary.py
```
