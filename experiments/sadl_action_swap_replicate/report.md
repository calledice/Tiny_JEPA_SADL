# Stage 5 报告：predictor 动作交换目标的原样扩展复现（seeds 145–149）

## 0. 结论

- **预注册 verdict（唯一主判据）：`PREDICTOR_ACTION_SWAP_REPLICATED_MEAN_PLANNING`。**
- 固定主评分 `reward_plus_value_h64`（β=1.0）的 `planning_pellets_per_episode ↑`（n=5，mean ± sample std）：
  - A 臂 `residual`：**0.3750 ± 0.1350**（逐 seed 0.5417 / 0.2917 / 0.2500 / 0.5000 / 0.2917）
  - B 臂 `residual_action_swap`（`pred_action_swap=True, weight=0.5, tau=1.0`）：**0.3833 ± 0.1941**（0.7083 / 0.4167 / 0.2917 / 0.2500 / 0.2500）
  - **B − A 均值差 = +0.00833 pellets/episode ↑**（24 episodes 口径下平均约 +0.20 pellets 总增量/seed；逐 seed 差为 +0.1667 / +0.1250 / +0.0417 / **−0.2500** / **−0.0417**，3/5 为正、2/5 为负）。
- **直接回答：在 5 个全新 seeds（145–149）上，主评分均值仍略高于 baseline（B > A，+0.00833），严格按简化均值口径判定为“复现”；但幅度远小于 Stage 4（+0.1389，n=3），且 2/5 seeds 为负，不能称为稳健或逐 seed 一致的复现。**
- 第二读出 `value_only_h256`（仅描述性、不参与判定）：A **0.4417 ± 0.1200**，B **0.4333 ± 0.1968**，**B − A = −0.00833**（`VALUE_ONLY_ACTION_SWAP_MEAN_NOT_BETTER`；逐 seed +0.2083 / +0.0417 / +0.0833 / −0.2500 / −0.1250）。两套评分方向相反、差值绝对值相同，不能隐去。
- **代价是否复现（仅诊断，不参与 verdict）**：**部分复现，不是全部复现**。
  - 明确复现的代价/权衡：`pred_norm_mse ↓` 变差 **5/5**（1.0129 → 1.5031，B − A = +0.4902）；`value_imag1_corr ↑` 的 h64 变差 **5/5**（−0.1098）、h256 变差 **4/5**（−0.0913）；`reward_head_r2 ↑` 变差 **4/5**（−0.1940）、`reward_head_mse ↓` 变差 **4/5**（+0.0173）；主评分 `mean_distance_px ↓` 变差 **4/5**（+1.0519；Stage 4 为 −0.4809，距离改善未复现，反而出现距离代价）。
  - 动作条件性收益复现：`predictor_action_swap_mse_gap ↑` 5/5 上升（0.00506 → 0.04383，约 8.67×）；`predictor_action_to_state_variance_ratio ↑` 5/5 上升（0.00399 → 0.04025，约 10.08×）；`action_explained_latent_variance_fraction ↑` 均值 +13.0%（0.00917 → 0.01037），但仅 **3/5** seeds 上升（seed 148/149 下降），较 Stage 4 的 3/3 上升更弱且混合。
  - 未清晰复现的恶化：`reward_head_corr ↑` 均值基本持平（0.3150 → 0.3149，3/5 变差、2/5 变好；Stage 4 为 3/3 变差）；`reward_head_auc ↑` 均值略升（+0.0102，3/5 变好）；`value_real_corr ↑` 为混合下降（h64 4/5 变差、h256 3/5 变差、2/5 变好）。
- 两臂均为已学习、可部署模型；**未使用 oracle 动力学**，未启用 SADL，未改数据/容量/价值头结构/训练步数。

## 1. 预注册与执行概况

- 预注册 commit `b5c9d9c`（运行任何 seed 145–149 训练/评估之前提交）。
- 协议：`experiments/sadl_action_swap_replicate/protocol.md`（结果记录 SHA-256 `74b07bfd4de59d59c7f4fd39a4fa8f37d3d3fd700300974e92fc3da4c499e4c8`）。
- 脚本：`examples/sadl_action_swap_replicate.py`（SHA-256 `0619d608c60140144d7144dd442c6a300ab57ddeee4f679c24ad8297cbbad8ab`）。
- 设计：固定 Stage-1 `original` 世界模型基础（64 train episodes = 2048 transitions，default 219,461 params，`pred_residual=True`，`rollout_steps=0`，600 steps / batch 128 / lr 3e-4，无 SADL），唯一变量为 `pred_action_swap`；全新 seeds 145–149，2 臂 × 2 评分 = **10 个世界模型训练 + 20 个价值头训练 + 20 个规划读数**，全部 20/20 完成。
- 正式批 wall：**184.312629 s**（含数据收集 0.200 s；上限 1200 s，未超限）；healthcheck wall：**37.517679 s**（31/31 checks passed，首次即通过，无失败 attempt）。
- 健康检查（seed 145）与正式批 seed 145 排除计时字段后 **613 个数值字段逐字段 exact**（`max_abs_diff = 0.0`, `all_exact = true`），见 `healthcheck_parity.json`。
- 完整性：运行前后 **111 个冻结文件**全部未变（既有 90 个 Stage 1/2/3 文件 + Stage 4 已提交 21 个文件），**48 个历史哈希**全部未变；旧 Stage 4 结果未改。

## 2. 两套规划评分均值表（seeds 145–149，mean ± sample std, n=5）

| 评分 option | 角色 | 价值头 hidden | A: `residual` `pellets/episode ↑` | B: `residual_action_swap` `pellets/episode ↑` | **B − A** `pellets/episode ↑` | 逐 seed B−A（145/146/147/148/149） | 判定/标签 |
|---|---|---:|---:|---:|---:|---|---|
| `reward_plus_value_h64`（β=1.0） | **主判据（唯一门槛）** | 64 | 0.3750 ± 0.1350 | **0.3833 ± 0.1941** | **+0.00833** | +0.1667 / +0.1250 / +0.0417 / −0.2500 / −0.0417 | `PREDICTOR_ACTION_SWAP_REPLICATED_MEAN_PLANNING` |
| `value_only_h256` | 第二读出（仅描述） | 256 | 0.4417 ± 0.1200 | 0.4333 ± 0.1968 | −0.00833 | +0.2083 / +0.0417 / +0.0833 / −0.2500 / −0.1250 | `VALUE_ONLY_ACTION_SWAP_MEAN_NOT_BETTER` |

- 主判据严格按预注册简化均值口径：只用固定 `reward_plus_value_h64` 的 `pellets/episode ↑` 均值，`B > A`（`diff > 1e-12` 浮点尾差容差）即 `REPLICATED`；**未使用 0.75 下限、p 值或逐 seed 数门槛**，也未合并 Stage 4 的 seeds 142–144。
- 补充均值（主评分 `reward_plus_value_h64`）：`planning_mean_distance_px ↓` A 16.3300 ± 1.3990，B 17.3819 ± 1.6339，B − A = **+1.0519**（逐 seed −2.2125 / +0.3520 / +3.1202 / +0.7685 / +3.2312，距离仅诊断）；第二读出 `value_only_h256`：A 16.0930 ± 1.9117，B 16.1310 ± 1.4063，B − A = +0.0379（逐 seed −3.0785 / +1.2307 / −1.4379 / +2.3133 / +1.1621）。
- 规划计时 `plan_seconds ↔`（均值）：主评分 A 2.7442 s，B 2.6849 s；第二读出 A 3.5313 s，B 3.5387 s。

## 3. 逐 seed 原始规划读数（20 runs）

| Seed | Arm | 评分 option | `pellets/episode ↑` | `mean_distance_px ↓` | `value_real_corr ↑` | `value_imag1_corr ↑` | `plan_seconds ↔` |
|---:|---|---|---:|---:|---:|---:|---:|
| 145 | `residual` | `value_only_h256` | 0.3333 | 19.0743 | 0.5386 | 0.3784 | 3.662 |
| 145 | `residual` | `reward_plus_value_h64` | 0.5417 | 17.3232 | 0.4936 | 0.3593 | 2.808 |
| 145 | `residual_action_swap` | `value_only_h256` | 0.5417 | 15.9958 | 0.3554 | 0.2168 | 3.328 |
| 145 | `residual_action_swap` | `reward_plus_value_h64` | 0.7083 | 15.1106 | 0.5370 | 0.2017 | 2.696 |
| 146 | `residual` | `value_only_h256` | 0.3750 | 13.8203 | 0.6139 | 0.4972 | 3.457 |
| 146 | `residual` | `reward_plus_value_h64` | 0.2917 | 17.7726 | 0.5652 | 0.4843 | 2.725 |
| 146 | `residual_action_swap` | `value_only_h256` | 0.4167 | 15.0510 | 0.6015 | 0.2935 | 3.338 |
| 146 | `residual_action_swap` | `reward_plus_value_h64` | 0.4167 | 18.1247 | 0.5449 | 0.3975 | 2.625 |
| 147 | `residual` | `value_only_h256` | 0.6250 | 15.9414 | 0.5664 | 0.3490 | 3.411 |
| 147 | `residual` | `reward_plus_value_h64` | 0.2500 | 14.1625 | 0.5219 | 0.3680 | 2.668 |
| 147 | `residual_action_swap` | `value_only_h256` | 0.7083 | 14.5035 | 0.5737 | 0.4022 | 3.471 |
| 147 | `residual_action_swap` | `reward_plus_value_h64` | 0.2917 | 17.2826 | 0.4708 | 0.3287 | 2.724 |
| 148 | `residual` | `value_only_h256` | 0.5000 | 15.3748 | 0.6481 | 0.3971 | 3.476 |
| 148 | `residual` | `reward_plus_value_h64` | 0.5000 | 16.0794 | 0.5969 | 0.3939 | 2.891 |
| 148 | `residual_action_swap` | `value_only_h256` | 0.2500 | 17.6882 | 0.5417 | 0.2865 | 3.603 |
| 148 | `residual_action_swap` | `reward_plus_value_h64` | 0.2500 | 16.8480 | 0.4618 | 0.1814 | 2.580 |
| 149 | `residual` | `value_only_h256` | 0.3750 | 16.2544 | 0.5190 | 0.4063 | 3.650 |
| 149 | `residual` | `reward_plus_value_h64` | 0.2917 | 16.3126 | 0.5300 | 0.3964 | 2.629 |
| 149 | `residual_action_swap` | `value_only_h256` | 0.2500 | 17.4165 | 0.6651 | 0.3723 | 3.954 |
| 149 | `residual_action_swap` | `reward_plus_value_h64` | 0.2500 | 19.5438 | 0.4447 | 0.3434 | 2.801 |

说明：每行 `pellets_per_episode` 与 `per_episode_pellets` 的 24 episodes 均值一致（CSV 同时给出逐 seed 总 pellets、digest 与完整诊断）；`value_real_corr`/`value_imag1_corr` 分别对应所用价值头（h256 或 h64）。两评分复用同一个已训练世界模型与 reward head（每模型仅训练一次），世界模型与价值头参数 digest 在规划前后均不变。

## 4. 模型级与评分级诊断（均不参与判定）

### 4.1 模型级诊断（每臂 n=5，mean ± sample std；配对方向为 B 相对 A 的逐 seed 计数）

| 诊断指标（方向） | A: `residual` | B: `residual_action_swap` | B − A | 配对方向（B 变好/变差） |
|---|---:|---:|---:|---|
| `pred_norm_mse ↓` | 1.01293 ± 0.01527 | 1.50310 ± 0.10430 | **+0.49017（约 1.48×）** | **0/5 变好，5/5 变差** |
| `pred_mse_1step ↓` | 0.24736 ± 0.05031 | 0.39115 ± 0.05232 | +0.14378 | 0/5 变好，5/5 变差 |
| `copy_latent_mse_1step ↓` | 0.24409 ± 0.04814 | 0.26315 ± 0.05432 | +0.01906 | 2/5 变好，3/5 变差 |
| `action_explained_latent_variance_fraction ↑` | 0.009172 ± 0.002083 | 0.010366 ± 0.005307 | **+0.001194（+13.0%）** | **3/5 变好，2/5 变差** |
| `predictor_action_to_state_variance_ratio ↑` | 0.003995 ± 0.001037 | 0.040245 ± 0.011256 | **+0.036251（约 10.08×）** | **5/5 变好，0/5 变差** |
| `predictor_action_swap_mse_gap ↑` | 0.005059 ± 0.002970 | 0.043834 ± 0.003265 | **+0.038776（约 8.67×）** | **5/5 变好，0/5 变差** |
| `predictor_action_swap_mse_gap_normalized ↑` | 0.021152 ± 0.013618 | 0.172861 ± 0.039637 | +0.151709 | 5/5 变好，0/5 变差 |
| `predictor_action_swap_true_mse ↓` | 0.247364 ± 0.050307 | 0.391145 ± 0.052321 | +0.143781（B 更高，差） | 0/5 变好，5/5 变差 |
| `predictor_action_swap_other_mse ↓` | 0.252422 ± 0.050291 | 0.434980 ± 0.050981 | +0.182557（B 更高，差） | 0/5 变好，5/5 变差 |
| `reward_head_corr ↑` | 0.314999 ± 0.055227 | 0.314876 ± 0.011560 | −0.000123（基本持平） | 2/5 变好，3/5 变差 |
| `reward_head_auc ↑` | 0.750836 ± 0.050419 | 0.761080 ± 0.015855 | +0.010244（均值略好） | 3/5 变好，2/5 变差 |
| `reward_head_r2 ↑` | −0.410763 ± 0.153536 | −0.604731 ± 0.097485 | −0.193968（B 更差） | 1/5 变好，4/5 变差 |
| `reward_head_mse ↓` | 0.125643 ± 0.013674 | 0.142918 ± 0.008682 | +0.017275（B 更差） | 1/5 变好，4/5 变差 |
| `z_effective_rank ↔` | 2.4338 ± 0.3879 | 2.4180 ± 0.7307 | −0.0158 | 无单一方向（仅记录） |
| `h_effective_rank ↔` | 3.5153 ± 0.7284 | 4.0184 ± 1.2276 | +0.5031 | 无单一方向（仅记录） |
| `pred_z_effective_rank ↔` | 2.5908 ± 0.4554 | 3.6605 ± 1.1778 | +1.0697 | 无单一方向（仅记录） |
| `pred_h_effective_rank ↔` | 3.1571 ± 0.4446 | 5.1752 ± 2.0251 | +2.0181 | 无单一方向（仅记录） |
| B 臂训练 `action_swap` loss（last）`↔` | —（A 臂无该统计） | 0.6792 ± 0.0389 | — | — |
| B 臂训练 `action_swap_acc`（last）`↔` | —（A 臂无该统计） | 0.7797 ± 0.0243 | — | — |

逐 seed 关键数值（A vs B）：
- `pred_norm_mse ↓`：seed145 1.02936 vs 1.43563；seed146 1.02898 vs 1.57549；seed147 1.00272 vs 1.53859；seed148 1.00694 vs 1.60868；seed149 0.99666 vs 1.35711（5/5 B 更差）。
- `predictor_action_swap_mse_gap ↑`：seed145 0.004342 vs 0.040676；seed146 0.001560 vs 0.042612；seed147 0.008432 vs 0.047726；seed148 0.007804 vs 0.046900；seed149 0.003156 vs 0.041257（5/5 B 更高）。
- `action_explained_latent_variance_fraction ↑`：seed145 0.008009 vs 0.008883；seed146 0.007165 vs 0.008651；seed147 0.008670 vs 0.019755；seed148 0.009429 vs 0.006983；seed149 0.012585 vs 0.007556（3 升 2 降）。
- `reward_head_corr ↑`：seed145 0.22065 vs 0.31488；seed146 0.33813 vs 0.30787；seed147 0.31818 vs 0.32076；seed148 0.36384 vs 0.30044；seed149 0.33418 vs 0.33044（2 升 3 降，均值几乎持平）。
- 训练耗时 `train_seconds ↔`：A 8.7371 ± 0.2658 s，B 9.0207 ± 0.4389 s；价值头训练耗时（10 个模型合并）h64 0.5808 ± 0.0332 s、h256 2.5801 ± 0.1351 s。

### 4.2 价值头与 reward head（每模型每评分，mean ± sample std）

| 指标（方向） | A `value_only_h256` | B `value_only_h256` | A `reward_plus_value_h64` | B `reward_plus_value_h64` |
|---|---:|---:|---:|---:|
| `value_real_corr ↑` | 0.5772 ± 0.0533 | 0.5475 ± 0.1166 | 0.5415 ± 0.0401 | 0.4918 ± 0.0459 |
| `value_imag1_corr ↑` | 0.4056 ± 0.0557 | 0.3142 ± 0.0738 | 0.4004 ± 0.0496 | 0.2906 ± 0.0942 |
| `reward_head_corr ↑` | 0.3150 ± 0.0552 | 0.3149 ± 0.0116 | 0.3150 ± 0.0552 | 0.3149 ± 0.0116 |
| `reward_head_auc ↑` | 0.7508 ± 0.0504 | 0.7611 ± 0.0159 | 0.7508 ± 0.0504 | 0.7611 ± 0.0159 |
| `reward_head_r2 ↑` | −0.4108 ± 0.1535 | −0.6047 ± 0.0975 | −0.4108 ± 0.1535 | −0.6047 ± 0.0975 |
| `reward_head_mse ↓` | 0.1256 ± 0.0137 | 0.1429 ± 0.0087 | 0.1256 ± 0.0137 | 0.1429 ± 0.0087 |

按 hidden 配对（逐 seed B − A）：
- h64 `value_real_corr ↑`：−0.0497（1/5 变好、4/5 变差）；h64 `value_imag1_corr ↑`：−0.1098（0/5 变好、5/5 变差）。
- h256 `value_real_corr ↑`：−0.0297（2/5 变好、3/5 变差）；h256 `value_imag1_corr ↑`：−0.0913（1/5 变好、4/5 变差）。
- 价值头由 `build_latent_value` 在每个世界模型上各训练一次（h64 6,337 params；h256 74,497 params；1500 steps / batch 128 / lr 1e-3 / seed 0）；reward head 随世界模型联合训练（2,497 params）。

### 4.3 与 Stage 4 的诊断对照：代价是否复现

| 诊断项（方向） | Stage 4 seeds 142–144（n=3） | Stage 5 seeds 145–149（n=5） | 复现判断（仅诊断） |
|---|---|---|---|
| 主评分 `pellets/episode ↑` B−A | +0.1389（1/3 正） | +0.0083（3/5 正） | 两次均 B > A；幅度大减、逐 seed 混合 |
| 第二评分 `pellets/episode ↑` B−A | −0.0833 | −0.0083 | 方向一致（均略低于 baseline，描述性） |
| `pred_norm_mse ↓` B−A | +0.4555（3/3 变差） | +0.4902（5/5 变差） | **明确复现** |
| `predictor_action_swap_mse_gap ↑` | +0.0356（约 11.9×） | +0.0388（约 8.67×） | **明确复现** |
| `predictor_action_to_state_variance_ratio ↑` | +0.0290（约 9.85×） | +0.0363（约 10.08×） | **明确复现** |
| `action_explained_latent_variance_fraction ↑` B−A | +0.00149（+22.4%，3/3 升） | +0.00119（+13.0%，3/5 升） | 均值方向复现，但幅度更小且逐 seed 混合 |
| `reward_head_corr ↑` B−A | −0.0812（3/3 变差） | −0.0001（3/5 变差、2/5 变好） | **未清晰复现恶化**（均值持平） |
| `reward_head_r2 ↑` / `mse ↓` B−A | −0.4605（3/3 差）/ +0.0410（3/3 差） | −0.1940（4/5 差）/ +0.0173（4/5 差） | 方向复现，幅度较小 |
| `value_imag1_corr ↑` h256 / h64 B−A | 约 −0.096 / 约 −0.043 | −0.0913（4/5 差）/ −0.1098（5/5 差） | **复现**（h64 代价更强） |
| 主评分 `mean_distance_px ↓` B−A | −0.4809（均值略好） | +1.0519（4/5 变差） | **未复现**；反向出现距离代价 |

**结论（诊断层面）**：Stage 4 的“动作条件性大幅增强 + 整体下一步预测误差与价值/奖励部分指标受损”这一权衡在 Stage 5 上**大部分复现**（`pred_norm_mse` 5/5 变差、`swap_gap` 5/5 上升、`value_imag1_corr` 4/5–5/5 变差、reward head r2/mse 4/5 变差）；但并非全部代价都复现：`reward_head_corr` 均值持平、`reward_head_auc` 均值略好，且 Stage 4 的主评分距离小幅改善没有复现（Stage 5 距离反而变差 4/5）。因此不能把“主评分严格均值复现”解读为“Stage 4 全部诊断结论复现”。

## 5. 披露

1. **健康检查**：seed 145 第一次运行即通过 31/31 checks（wall 37.517679 s），本阶段无失败 healthcheck attempt。
2. **图件布局修正披露（figure-only）**：预注册协议记录的 `make_summary.py` SHA-256 为 `2e4e0c9e89f4e57866f08e139d5c9c40de769138a4524bf8b2cc22a37a9293c4`；首次出图后仅调整 `make_summary.py` 中数值标注的纵坐标到 `max(mean+std, 该柱最高散点) + 0.035*top`，避免 5-seed 散点与数值标签重叠。该修改**只影响图件标注位置**，不改变任何 CSV/JSON 数值、判据、脚本、协议或 healthcheck；当前 `make_summary.py` SHA-256 为 `c23f955c595eb5ba16408b5ae1bca6f23c3e8e3ecfb174001ca0e926f0f6f0ad`，图 `action_swap_planning_summary.png` SHA-256 为 `a76a4b23500d73adae68ca1473ea714ce9984d86ef192c1c5d56493c026e4016`。`protocol.md`、`examples/sadl_action_swap_replicate.py`、`results.json`、`healthcheck.json` 未因该图件修正改动（results/healthcheck 记录的 protocol_sha 仍为 `74b07bfd...`，script_sha 仍为 `0619d608...`）。
3. 旧 Stage 4 所有结果文件经 111 冻结条目核验未改；结果提交只新增 Stage 5 目录、脚本/测试及 README Stage 5 小节。

## 6. 产物与 SHA-256

- `experiments/sadl_action_swap_replicate/results.json`：SHA-256 `f4f83412a1798830ef7fc0e49d70211c81621634df3c147e1e3168fe9db13bb4`（原始正式结果，含完整 models、20 runs、diagnostics、analysis、decision）。
- `experiments/sadl_action_swap_replicate/healthcheck.json`：SHA-256 `ee814e64492db52fc605694f2bfc77be4994df5465504090926fc00b95005ebe`（31/31 passed healthcheck，seed 145）。
- `experiments/sadl_action_swap_replicate/healthcheck_parity.json`：SHA-256 `ef3d7233493746086eccd44a83f0740a9b230e18b3c041b1318b257c535463cd`（seed 145 两臂两评分对比，`n_numeric_fields=613`, `max_abs_diff=0.0`, `all_exact=true`）。
- 表：`summary_table.csv`（SHA-256 `35f3ee4ae694ef02d7c0884d05047a9d39fb36b87e20df24e6090358b1877a78`，4 cells）、`action_swap_contrasts.csv`（SHA-256 `4d0b1425f429d82c38840fe1a6bef8dc2b7b655d4590c901c3b3107e3e876781`，2 评分 B−A 与逐 seed 差）、`per_seed_metrics.csv`（SHA-256 `df1498859ad6aa5f6c01323a930ccd7fbe31f03aa3ed3b84e6a6857f50eabf57`，20 runs）、`model_diagnostics.csv`（SHA-256 `c41e5212a760502fa81f1a25e9225d3e41307d3af0b7c427eb2aa01fa5ac3735`，10 模型）。
- 图：`action_swap_planning_summary.png`（SHA-256 `a76a4b23500d73adae68ca1473ea714ce9984d86ef192c1c5d56493c026e4016`）。
- 日志：`healthcheck.log`（SHA-256 `9eb95e941124cb909e51fe47352d05dc223d143005b08aa7effe00a42cc7346c`）、`run.log`（SHA-256 `5d8451f986a6f785652b323a5f0cde0a4c9b4696b2dc3d4251365560a0b5aa00`）、`make_summary.log`（SHA-256 `d282f830f3018a535c8031c8ce8d236460a488150947ab97985719d2ca759d8b`）、`test_run.log`。
- 预注册文件：`examples/sadl_action_swap_replicate.py`（`0619d608...`）、`experiments/sadl_action_swap_replicate/protocol.md`（`74b07bfd...`）、`tests/test_sadl_action_swap_replicate.py`（`d66cbd01...`）。
- 逐文件冻结/哈希：见 `tests/test_sadl_action_swap_replicate_artifacts.py` 与 `README.md` Stage 5 小节。

## 7. 复现命令与测试

```bash
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_action_swap_replicate.py --healthcheck \
  --out experiments/sadl_action_swap_replicate/healthcheck.json \
  2>&1 | tee experiments/sadl_action_swap_replicate/healthcheck.log
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_action_swap_replicate.py \
  --out experiments/sadl_action_swap_replicate/results.json \
  2>&1 | tee experiments/sadl_action_swap_replicate/run.log
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  experiments/sadl_action_swap_replicate/make_summary.py \
  2>&1 | tee experiments/sadl_action_swap_replicate/make_summary.log
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python -m pytest \
  tests/test_sadl_action_swap_replicate.py \
  tests/test_sadl_action_swap_replicate_artifacts.py -q \
  2>&1 | tee experiments/sadl_action_swap_replicate/test_run.log
```

测试：单元测试（配置单变量、seeds/arms/option 规格、冻结完整性 111+48、verdict 规则与容差/不完整分支、健康检查拒绝空文档、analysis 工具函数）与产物只读测试见 `test_run.log`，全部通过。

## 8. 局限与解释边界

- n=5 seeds（145–149），主均值差 +0.00833 仅略大于 0：逐 seed 为 3 正 2 负，负向 seed 148（−0.2500）与 seed 149（−0.0417）抵消了正向 seeds 145–147 的一部分；按简化均值口径严格判为 `REPLICATED`，但幅度远小于 Stage 4 的 +0.1389，不能称为稳健、逐 seed 一致或大效应复现。
- 第二读出 `value_only_h256` 的 B − A = −0.00833，方向与主评分相反；报告保留这一反例，不以主 verdict 覆盖第二读出。
- 主 verdict 仅限预注册的 5 seeds/两评分口径，不外推到更多 seeds、其他评分、其他数据/容量或 SADL 场景；本阶段未启用 SADL。
- 诊断与任务效果分开看：动作条件性指标（`swap_gap`、`action_to_state_variance_ratio`）5/5 上升，但 `pred_norm_mse` 5/5 变差、`value_imag1_corr` 大多变差、reward head r2/mse 4/5 变差、距离 4/5 变差；`reward_head_corr`/`auc` 的 Stage 4 恶化未清晰复现。诊断改善不能替代最终任务收益，代价也不是全部复现。
- 两臂均为 learned/deployable；无 oracle，无模拟器真值动力学参与规划。
- 预注册后的 `make_summary.py` 仅做图件标签位置调整，已在 §5 披露；协议、脚本、原始结果与 healthcheck 均未改。

## 9. 状态

- done：预注册（`b5c9d9c`）、healthcheck 31/31（seed 145，wall 37.517679 s）、正式 10 世界模型/20 规划读数 20/20 完整（wall 184.312629 s）、CSV/图/parity、报告与测试（见 `test_run.log`）、旧 111 冻结文件 + 48 历史哈希复核、结果提交。
- unverified：无额外未验证项；主 verdict 仅限预注册的 5 seeds/两评分口径，不外推到更多 seeds、其他评分、其他数据/容量或 SADL 场景。
