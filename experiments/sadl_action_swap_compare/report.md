# Stage 4 报告：predictor 动作交换目标的最小单变量干预（seeds 142–144）

## 0. 结论

- **预注册 verdict（唯一主判据）：`PREDICTOR_ACTION_SWAP_IMPROVES_MEAN_PLANNING`。**
- 固定主评分 `reward_plus_value_h64`（β=1.0）的 `planning_pellets_per_episode ↑`：
  - A 臂 `residual`：**0.2917 ± 0.1502**（mean ± sample std, n=3；逐 seed 0.2500 / 0.4583 / 0.1667）
  - B 臂 `residual_action_swap`（`pred_action_swap=True, weight=0.5, tau=1.0`）：**0.4306 ± 0.2295**（0.2083 / 0.4167 / 0.6667）
  - **B − A 均值差 = +0.1389 pellets/episode ↑**（24 episodes 口径下约 +3.33 pellets 总增量/seed 平均；逐 seed 差为 −0.0417 / −0.0417 / **+0.5000**）。
- **答案：按预注册简化均值口径，predictor 动作目标让主评分均值提高了（B > A），但提升完全由 seed 144 驱动，seed 142/143 略降；样本仅 3 seeds，不能称为稳健或逐 seed 一致的提升。**
- 第二读出 `value_only_h256`（仅描述性、不参与判定）：A **0.3750 ± 0.1502**，B **0.2917 ± 0.0417**，**B − A = −0.0833**（`VALUE_ONLY_ACTION_SWAP_MEAN_NOT_BETTER`；逐 seed −0.1667 / −0.1667 / +0.0833）。两套评分结论方向相反，进一步说明均值结果的评分依赖性与 seed 异质性。
- 诊断上，action-swap 明显增强了 predictor 的动作条件性（`predictor_action_swap_mse_gap ↑` 0.00328→0.03890，约 11.9×；`action_explained_latent_variance_fraction ↑` 0.00667→0.00816），但同时使整体下一步潜变量误差 `pred_norm_mse ↓` 变差（1.0164→1.4719，3/3 seeds 变差）且 reward head held-out 指标 3/3 变差；因此**不能把动作条件性/表示健康改善当作最终任务收益**，本报告只按预注册均值规则报告主 verdict，并完整披露混合证据。
- 两臂均为已学习、可部署模型；**未使用 oracle 动力学**，未启用 SADL、未改数据/容量/价值头结构/训练步数。

## 1. 预注册与执行概况

- 预注册 commit `16decb5`；预注册脚本故障修复 commit `66d15ec`、`1d46f1f`（仅校验键名修复，详见 §5）。
- 正式结果 commit：见 git 历史（本报告与产物同 commit 提交）。
- 协议：`experiments/sadl_action_swap_compare/protocol.md`（结果记录 SHA-256 `5457498e5cc2ebef30b78d706338e2b9e32f30c839d1e6d7430d691947d73d4a`）。
- 脚本：`examples/sadl_action_swap_compare.py`（SHA-256 `53caf4c7762d0c0339d03fe87ab25b99b1f404949e58febb0c078aee27a1c5fe`）。
- 设计：固定 Stage-1 `original` 世界模型基础（64 train episodes = 2048 transitions，default 219,461 params，`pred_residual=True`，`rollout_steps=0`，600 steps / batch 128 / lr 3e-4，无 SADL），唯一变量为 `pred_action_swap`；正式 seeds 142–144，2 臂 × 2 评分 = **6 个世界模型训练 + 12 个价值头训练 + 12 个规划读数**，全部 12/12 完成。
- 正式批 wall：**109.836133 s**（含数据收集 0.194 s；上限 1200 s，未超限）；healthcheck wall：**38.481338 s**（31/31 checks passed）。
- 健康检查（seed 142）与正式批 seed 142 排除计时字段后 **613 个数值字段逐字段 exact**（`max_abs_diff = 0.0`, `all_exact = true`），见 `healthcheck_parity.json`。
- 完整性：运行前后 **90 个冻结文件**全部未变（Stage 1/2/3 的 68 项 + Stage 3 已提交 22 项），**48 个历史哈希**全部未变。

## 2. 两套规划评分均值表（seeds 142–144，mean ± sample std）

| 评分 option | 角色 | 价值头 hidden | A: `residual` `pellets/episode ↑` | B: `residual_action_swap` `pellets/episode ↑` | **B − A** `pellets/episode ↑` | 逐 seed B−A（142/143/144） | 判定/标签 |
|---|---|---:|---:|---:|---:|---|---|
| `reward_plus_value_h64`（β=1.0） | **主判据（唯一门槛）** | 64 | 0.2917 ± 0.1502 | **0.4306 ± 0.2295** | **+0.1389** | −0.0417 / −0.0417 / +0.5000 | `PREDICTOR_ACTION_SWAP_IMPROVES_MEAN_PLANNING` |
| `value_only_h256` | 第二读出（仅描述） | 256 | 0.3750 ± 0.1502 | 0.2917 ± 0.0417 | −0.0833 | −0.1667 / −0.1667 / +0.0833 | `VALUE_ONLY_ACTION_SWAP_MEAN_NOT_BETTER` |

- 主判据严格按预注册简化均值口径：只用固定 `reward_plus_value_h64` 的 `pellets/episode ↑` 均值，`B > A`（`diff > 1e-12` 浮点尾差容差）即 improves；**未使用 0.75 下限、p 值或逐 seed 数门槛**。`value_only_h256` 不参与判定。
- 补充均值（主评分 `reward_plus_value_h64`）：`planning_mean_distance_px ↓` A 15.6574 ± 1.4914，B 15.1766 ± 1.3508，B − A = −0.4809（逐 seed +1.2205 / +0.8074 / −3.4705，同样由 seed 144 驱动）；第二读出 `value_only_h256`：A 16.4130 ± 0.0674，B 16.5708 ± 0.4291，B − A = +0.1578（距离仅诊断，不参与判定）。

## 3. 逐 seed 原始规划读数（12 runs）

| Seed | Arm | 评分 option | `pellets/episode ↑` | `mean_distance_px ↓` | `value_real_corr ↑` | `value_imag1_corr ↑` | `plan_seconds ↔` |
|---:|---|---|---:|---:|---:|---:|---:|
| 142 | `residual` | `value_only_h256` | 0.4167 | 16.4647 | 0.5030 | 0.3003 | 3.509 |
| 142 | `residual` | `reward_plus_value_h64` | 0.2500 | 15.3043 | 0.4609 | 0.3416 | 2.769 |
| 142 | `residual_action_swap` | `value_only_h256` | 0.2500 | 16.1057 | 0.4495 | 0.2287 | 3.492 |
| 142 | `residual_action_swap` | `reward_plus_value_h64` | 0.2083 | 16.5248 | 0.4045 | 0.1859 | 2.515 |
| 143 | `residual` | `value_only_h256` | 0.5000 | 16.4375 | 0.5720 | 0.4359 | 3.521 |
| 143 | `residual` | `reward_plus_value_h64` | 0.4583 | 14.3743 | 0.4176 | 0.2823 | 2.647 |
| 143 | `residual_action_swap` | `value_only_h256` | 0.3333 | 16.9513 | 0.5726 | 0.2184 | 3.451 |
| 143 | `residual_action_swap` | `reward_plus_value_h64` | 0.4167 | 15.1817 | 0.5665 | 0.3215 | 2.756 |
| 144 | `residual` | `value_only_h256` | 0.2083 | 16.3368 | 0.5444 | 0.3703 | 3.481 |
| 144 | `residual` | `reward_plus_value_h64` | 0.1667 | 17.2938 | 0.4709 | 0.3273 | 2.705 |
| 144 | `residual_action_swap` | `value_only_h256` | 0.2917 | 16.6554 | 0.5731 | 0.3714 | 3.475 |
| 144 | `residual_action_swap` | `reward_plus_value_h64` | 0.6667 | 13.8232 | 0.4998 | 0.3153 | 2.827 |

说明：每行 `pellets_per_episode` 与 `per_episode_pellets` 的 24 episodes 均值一致（CSV 同时给出逐 seed 总 pellets、digest 与完整诊断）；`value_real_corr`/`value_imag1_corr` 分别对应所用价值头（h256 或 h64）。两评分复用同一个已训练世界模型与 reward head（每模型仅训练一次），世界模型与价值头参数 digest 在规划前后均不变。

## 4. 模型级与评分级诊断（均不参与判定）

### 4.1 模型级诊断（每臂 n=3，mean ± sample std）

| 诊断指标（方向） | A: `residual` | B: `residual_action_swap` | B − A |
|---|---:|---:|---:|
| `pred_norm_mse ↓` | 1.01636 ± 0.02914 | 1.47185 ± 0.03565 | **+0.45550（3/3 变差）** |
| `pred_mse_1step ↓` | 0.28517 ± 0.05155 | 0.39003 ± 0.04348 | +0.10486 |
| `copy_latent_mse_1step ↓` | 0.28168 ± 0.05931 | 0.26524 ± 0.03234 | −0.01643 |
| `action_explained_latent_variance_fraction ↑` | 0.006669 ± 0.002541 | 0.008159 ± 0.003516 | **+0.001490（+22.4%）** |
| `predictor_action_to_state_variance_ratio ↑` | 0.003278 ± 0.000692 | 0.032286 ± 0.003332 | **+0.029008（约 9.85×）** |
| `predictor_action_swap_mse_gap ↑` | 0.003281 ± 0.000434 | 0.038899 ± 0.004101 | **+0.035618（约 11.9×）** |
| `predictor_action_swap_mse_gap_normalized ↑` | 0.011943 ± 0.002674 | 0.146895 ± 0.005974 | +0.134952 |
| `predictor_action_swap_true_mse ↓` | 0.285171 ± 0.051550 | 0.390029 ± 0.043481 | +0.104858（B 更高，差） |
| `predictor_action_swap_other_mse ↓` | 0.288451 ± 0.051567 | 0.428928 ± 0.047128 | +0.140476（B 更高，差） |
| `reward_head_corr ↑` | 0.31856 ± 0.01172 | 0.23738 ± 0.04768 | −0.08118（3/3 变差） |
| `reward_head_auc ↑` | 0.75796 ± 0.02045 | 0.70464 ± 0.05304 | −0.05332（3/3 变差） |
| `reward_head_r2 ↑` | −0.43343 ± 0.13824 | −0.89389 ± 0.36580 | −0.46046（3/3 变差） |
| `reward_head_mse ↓` | 0.12766 ± 0.01231 | 0.16867 ± 0.03258 | +0.04101（3/3 变差） |
| `z_effective_rank ↔` | 2.0567 ± 0.3568 | 2.5437 ± 0.2126 | +0.4870（无单一方向） |
| `h_effective_rank ↔` | 2.9955 ± 0.2246 | 4.1191 ± 0.2844 | +1.1236（无单一方向） |
| `pred_z_effective_rank ↔` | 2.1602 ± 0.3993 | 3.7113 ± 0.3007 | +1.5511（无单一方向） |
| `pred_h_effective_rank ↔` | 2.2952 ± 0.8612 | 4.2176 ± 0.4320 | +1.9223（无单一方向） |
| B 臂训练 `action_swap` loss（last）`↔` | —（A 臂无该统计） | 0.7151 ± 0.1076 | — |
| B 臂训练 `action_swap_acc`（last）`↔` | —（A 臂无该统计） | 0.7682 ± 0.0430 | — |

逐 seed 关键数值（A vs B）：
- `pred_norm_mse ↓`：seed142 0.98500 vs 1.45362；seed143 1.02146 vs 1.51294；seed144 1.04261 vs 1.44901。
- `predictor_action_swap_mse_gap ↑`：seed142 0.003259 vs 0.043327；seed143 0.003725 vs 0.035231；seed144 0.002858 vs 0.038139。
- `action_explained_latent_variance_fraction ↑`：seed142 0.004421 vs 0.005691；seed143 0.009427 vs 0.012184；seed144 0.006159 vs 0.006601。
- `reward_head_auc ↑`：seed142 0.74553 vs 0.73608；seed143 0.78156 vs 0.73444；seed144 0.74679 vs 0.64340。
- `predictor_action_swap_true_mse ↓` / `other_mse ↓`：A 的 gap 很小（true 略低于 other）；B 的 true/other 均升高，但 true 仍低于 other，形成显著正 gap。这说明 action-swap 让预测更依赖真实动作（反事实 gap/归一化 gap/动作到状态方差比大幅上升），同时整体下一步重建误差（`pred_norm_mse`）和 reward head held-out 表现变差。

### 4.2 价值头与 reward head（每模型每评分，mean ± sample std）

| 指标（方向） | A `value_only_h256` | B `value_only_h256` | A `reward_plus_value_h64` | B `reward_plus_value_h64` |
|---|---:|---:|---:|---:|
| `value_real_corr ↑` | 0.5398 ± 0.0348 | 0.5317 ± 0.0712 | 0.4498 ± 0.0283 | 0.4903 ± 0.0814 |
| `value_imag1_corr ↑` | 0.3688 ± 0.0678 | 0.2728 ± 0.0855 | 0.3171 ± 0.0310 | 0.2742 ± 0.0765 |
| `reward_head_corr ↑` | 0.3186 ± 0.0117 | 0.2374 ± 0.0477 | 0.3186 ± 0.0117 | 0.2374 ± 0.0477 |
| `reward_head_auc ↑` | 0.7580 ± 0.0205 | 0.7046 ± 0.0530 | 0.7580 ± 0.0205 | 0.7046 ± 0.0530 |
| `reward_head_r2 ↑` | −0.4334 ± 0.1382 | −0.8939 ± 0.3658 | −0.4334 ± 0.1382 | −0.8939 ± 0.3658 |
| `reward_head_mse ↓` | 0.1277 ± 0.0123 | 0.1687 ± 0.0326 | 0.1277 ± 0.0123 | 0.1687 ± 0.0326 |

价值头由 `build_latent_value` 在每个世界模型上各训练一次（h64 6,337 params；h256 74,497 params；1500 steps / batch 128 / lr 1e-3 / seed 0）；reward head 随世界模型联合训练（2,497 params）。B 臂 reward head held-out corr/auc/r2/mse 在 3/3 seeds 均变差；`value_imag1_corr` 均值下降，但逐 seed 互有高低（见逐 seed 表），应视为混合/诊断信号，不能替代主判据。

## 5. 预注册期间的故障与披露

1. **预注册脚本修复（healthcheck）**：commit `16decb5` 的脚本首次 healthcheck 在 4/4 runs 完成后的后处理 `_cell_aligned` 中抛 `KeyError: 'value_real_corr'`（错误地从 `_model_world_metrics` 取价值头专属键），未写出任何 JSON；日志保留于 `attempts/healthcheck_attempt1_keyerror/healthcheck.log`。
2. **校验键名修复（healthcheck）**：修复后脚本（SHA-256 `8ed013b0...`）完成 4/4 runs 并写出 `healthcheck.json`，但自校验 30/31：`_model_record_ok` 误用归一化键名读取 `reward_head_precheck`（原键为 `corr/auc/r2/mse`）；修正 `examples/sadl_action_swap_compare.py` 与 `make_summary.py` 的同一处键名读取，二次 attempt 原始 `healthcheck.json`/`healthcheck.log` 保留于 `attempts/healthcheck_attempt2_reward_key_check/`。
3. 上述修复仅涉及结果校验/汇总键名读取，**未改变数据、训练、action-swap 超参、价值头、规划或 verdict 规则**；修复后健康检查 31/31 通过（`healthcheck.log`，wall 38.481338 s），正式批一次完成 12/12（`run.log`，wall 109.836133 s）。
4. **图件修正披露（figure-only）**：预注册协议记录的 `make_summary.py` SHA-256 为 `bad79ba28fc6b87e3f80b52e820dc1f2792cbadfd899d28d6223c2c1b686a236`（commit `1d46f1f`）；首次出图后仅调整绘图布局/纵轴标签留白与图例位置（不改任何数值、CSV、JSON 或判据），当前 `make_summary.py` SHA-256 为 `ec6617c0498efe75885d3bae92fd8692ba0923d967cca7ff9ee8dda29d6ace68`，图 `action_swap_planning_summary.png` SHA-256 为 `4f11484fe46c5465692b9197bd2071fc1985cf62a27de57b256d27afce1d10d5`。`protocol.md`、`examples/sadl_action_swap_compare.py`、`tests/test_sadl_action_swap_compare.py`、`results.json`、`healthcheck.json` 未因该图件修正改动（results/healthcheck 记录的 protocol_sha 仍为 `5457498e...`，script_sha 仍为 `53caf4...`）。

## 6. 产物与 SHA-256

- `experiments/sadl_action_swap_compare/results.json`：SHA-256 `32d15cf42c0f1ea0fbc50ba96443fa3934db92984ae6b498541704fc15d7c67d`（原始正式结果，含完整 models、12 runs、diagnostics、analysis、decision）。
- `experiments/sadl_action_swap_compare/healthcheck.json`：SHA-256 `0684adbb1c9baaec5213850ee62b638960a1c4ac02bdd540f33dbb07ae01172c`（最终 31/31 passed healthcheck）。
- `experiments/sadl_action_swap_compare/healthcheck_parity.json`：seed 142 两臂两评分对比，`n_numeric_fields=613`, `max_abs_diff=0.0`, `all_exact=true`。
- 表：`summary_table.csv`（4 cells，均值/样本 std，全部指标/诊断）、`action_swap_contrasts.csv`（2 评分 B−A 与逐 seed 差）、`per_seed_metrics.csv`（12 runs 原始读数+digest）、`model_diagnostics.csv`（6 模型训练/诊断/digest）。
- 图：`action_swap_planning_summary.png`（4 面板：主/第二评分 pellets ↑、distance ↓、action-swap gap ↑、action-explained variance ↑；两臂均标注 deployable）。
- 日志：`healthcheck.log`, `run.log`, `make_summary.log`, `test_run.log`。
- 失败健康检查 attempt 原始文件：`attempts/healthcheck_attempt1_keyerror/healthcheck.log`、`attempts/healthcheck_attempt2_reward_key_check/{healthcheck.json,healthcheck.log}`。
- 逐文件冻结/哈希：见 `tests/test_sadl_action_swap_compare_artifacts.py` 与 `README.md` Stage 4 小节。

## 7. 复现命令与测试

```bash
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_action_swap_compare.py --healthcheck \
  --out experiments/sadl_action_swap_compare/healthcheck.json \
  2>&1 | tee experiments/sadl_action_swap_compare/healthcheck.log
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_action_swap_compare.py \
  --out experiments/sadl_action_swap_compare/results.json \
  2>&1 | tee experiments/sadl_action_swap_compare/run.log
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  experiments/sadl_action_swap_compare/make_summary.py \
  2>&1 | tee experiments/sadl_action_swap_compare/make_summary.log
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python -m pytest \
  tests/test_sadl_action_swap_compare.py \
  tests/test_sadl_action_swap_compare_artifacts.py -q \
  2>&1 | tee experiments/sadl_action_swap_compare/test_run.log
```

测试：13 个单元测试（配置单变量、seeds/arms/option 规格、冻结完整性 90+48、verdict 规则与容差/不完整分支、健康检查拒绝空文档、analysis 工具函数）与产物只读测试（见 `test_run.log`）全部通过。

## 8. 局限与解释边界

- n=3 seeds（142–144），主均值差完全由 seed 144 的一个正向离群驱动（seed 144 主评分 B−A=+0.5；seed 142/143 均为 −0.0417）；第二读出 `value_only_h256` 均值方向相反（B−A=−0.0833）。
- 主 verdict `PREDICTOR_ACTION_SWAP_IMPROVES_MEAN_PLANNING` 严格按预注册的简化均值口径得出，不等于“predictor 动作目标在任意评分/seed 上稳定改善规划”，也不构成 SADL 接入的结论；本阶段未启用 SADL、未改数据/容量/价值头结构/训练步数。
- 诊断与任务效果需分开看：action-swap 大幅提高动作条件性指标，但 `pred_norm_mse`、`reward_head_*` held-out 指标变差，`value_imag1_corr` 均值下降，说明世界模型动力学/奖励头权衡复杂；这些均按预注册仅作诊断，不参与 verdict。
- 两臂均为 learned/deployable；无 oracle，无模拟器真值动力学参与规划。
- 预注册期间的两次 healthcheck 故障与一次 figure-only 修改已在 §5 完整披露并保留原始失败 attempt 文件。

## 9. 状态

- done：预注册（含故障修复披露）、healthcheck 31/31、正式 6 世界模型/12 规划读数 12/12 完整、CSV/图/parity、报告与测试（见 `test_run.log`）、旧 90 冻结文件 + 48 历史哈希复核、结果提交。
- unverified：无额外未验证项；主 verdict 仅限预注册的 3 seeds/两评分口径，不外推到更多 seeds 或其他评分、其他数据/容量或 SADL 场景。
