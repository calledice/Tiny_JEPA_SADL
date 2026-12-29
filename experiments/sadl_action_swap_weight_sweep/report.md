# Stage 6 报告：action-swap 权重的有界扫描（seeds 150–152，四臂 weight 0 / 0.1 / 0.25 / 0.5）

## 0. 结论

- **预注册 verdict（唯一主判据）：`NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE`。**
- **最佳权重：`0.0`（`weight_0.0`，即 baseline 本身）；没有任何非零 action-swap 权重在预注册主评分上优于 weight=0。** 若只比较非零权重，`weight 0.1` 的非零臂均值最高（0.4028），但仍低于 baseline（−0.0972），且逐 seed **0/3** 超过 baseline，因此不能选为可用权重。
- 固定主评分 `reward_plus_value_h64` 的 `planning_pellets_per_episode ↑`（n=3，mean ± sample std）：
  - `weight_0.0`（baseline）：**0.5000 ± 0.2732**（逐 seed 0.5417 / 0.7500 / 0.2083）
  - `weight_0.1`：0.4028 ± 0.2774（0.3333 / 0.7083 / 0.1667），相对 baseline **−0.0972**（逐 seed −0.2083 / −0.0417 / −0.0417）
  - `weight_0.25`：0.2917 ± 0.2165（0.4167 / 0.4167 / 0.0417），相对 baseline **−0.2083**（−0.1250 / −0.3333 / −0.1667）
  - `weight_0.5`：0.2778 ± 0.2055（0.4167 / 0.3750 / 0.0417），相对 baseline **−0.2222**（−0.1250 / −0.3750 / −0.1667）
  - 所有非零权重逐 seed 均低于 baseline（每个非零臂均 0/3 seeds 改善；最大值差为 `weight 0.1` 的 −0.0972）。
- 第二读出 `value_only_h256`（仅描述性、不参与判定）：baseline 也是最高（0.5139 ± 0.1273），非零权重依次为 0.4722 ± 0.1463（−0.0417）、0.2778 ± 0.1049（−0.2361）、0.2917 ± 0.1102（−0.2222）；描述性最佳权重同样为 0.0。
- **预测与奖励代价是否改善（相对 weight=0）**：**没有改善，所有非零权重的均值均差于 baseline。**
  - `pred_norm_mse ↓`：baseline **1.0445 ± 0.0300**；w0.1 1.1443 ± 0.0210（+0.0998）、w0.25 1.2611 ± 0.0202（+0.2166）、w0.5 1.5627 ± 0.0852（+0.5182）；每个非零臂均 **0/3 seeds 改善（3/3 变差）**。
  - `value_imag1_corr ↑`（主评分所用 h64）：baseline **0.3898 ± 0.0768**；w0.1 0.3259 ± 0.0457（−0.0639）、w0.25 0.3180 ± 0.0385（−0.0718）、w0.5 0.3455 ± 0.0821（−0.0443）；各非零臂均值均低于 baseline（逐 seed 改善数分别为 0/3、1/3、1/3）。副读出 h256 同样全部非零均值低于 baseline（0.4149 → 0.3527 / 0.3543 / 0.3253）。
  - `reward_head_corr ↑`：baseline **0.3386 ± 0.0529**；w0.1 0.3260、w0.25 0.3234、w0.5 0.2709（均值全部更低）。`reward_head_r2 ↑`：baseline −0.4438；非零权重 −0.5501 / −0.5864 / −0.7301（全部更负、3/3 seeds 变差）。`reward_head_mse ↓`：baseline 0.1286；非零权重 0.1380 / 0.1413 / 0.1541（3/3 seeds 变差）。`reward_head_auc ↑`：baseline 0.7682；非零权重 0.7636 / 0.7490 / 0.7152（均值全部更低）。
  - 相对 **weight=0.5** 而言，较低权重 `0.1` 确实减小了预测与奖励代价（例如 `pred_norm_mse` 增量 +0.5182 → +0.0998，`reward_head_r2` 差 −0.2863 → −0.1063，`reward_head_mse` 差 +0.0255 → +0.00946），但**仍未回到 baseline，更未超过 baseline**；`value_imag1_corr` 的均值差随权重非单调（h64 最接近 baseline 的是 w0.5，h256 是 w0.25），不能表述为“低权重改善价值虚部相关”。
- `planning_mean_distance_px ↓`（主评分 h64）：baseline **15.5834 ± 1.1213**；w0.1 17.0942 ± 1.6486（+1.5108，0/3 改善）、w0.25 14.9580 ± 1.0895（**−0.6253**，2/3 改善、1/3 变差）、w0.5 16.2328 ± 1.0496（+0.6494，1/3 改善）。`weight 0.25` 的均值距离略低，但其主评分 pellets 仅 0.2917（比 baseline 低 0.2083，0/3 seeds 改善），且副读出距离反而最差（17.4276 vs baseline 15.4913，0/3 改善）；该距离现象不构成任务收益。
- 动作诊断均随非零权重增强：`predictor_action_swap_mse_gap ↑` 0.00612 → 0.02087 / 0.03142 / 0.04282（各非零臂 3/3 seeds 高于 baseline，随权重单调增大）；`action_explained_latent_variance_fraction ↑` 0.00983 → 0.01284 / 0.01206 / 0.01563（均值 +30.6% / +22.6% / +58.9%，逐 seed 3/3、2/3、3/3 上升）；`predictor_action_to_state_variance_ratio ↑` 0.00486 → 0.01476 / 0.02462 / 0.05152（约 3.04× / 5.07× / 10.60×，各 3/3 上升）。有效秩也随权重上升（`z_effective_rank ↔` 2.224 → 2.587 / 2.645 / 3.680；`h_effective_rank ↔` 3.502 → 4.074 / 4.192 / 5.955；`pred_h_effective_rank ↔` 3.319 → 4.140 / 4.903 / 9.157），但**表示秩/动作条件性改善没有转化为规划任务收益**；不把表示健康改善冒充最终任务效果。
- `value_real_corr ↑` 为混合方向、如实披露：h64 baseline 0.5177，w0.1 0.5012（−0.0165）、w0.25 0.5456（+0.0280）、w0.5 0.5744（+0.0568）；h256 baseline 0.5621，w0.1 0.5897、w0.25 0.5755、w0.5 0.6038（三个非零均值均略高）。这与 `value_imag1_corr ↑`、预测误差和规划主评分均变差并不矛盾：两分量结局不同，必须分开报告。
- 四臂均为已学习、可部署模型；未使用 oracle 动力学，未启用 SADL，未改数据/容量/价值头结构/训练步数/规划协议。

## 1. 预注册与执行概况

- 预注册 commit `17916fd`（在任何 seeds 150–152 训练/评估之前提交）。
- 协议：`experiments/sadl_action_swap_weight_sweep/protocol.md`（SHA-256 `3214e40541a929715463ed661fe407b9dd8f9891079e2aef5bee6e895af5712e`）。
- 脚本：`examples/sadl_action_swap_weight_sweep.py`（SHA-256 `ad8afb497604b04050e0e95847c54d5fa41e37f69bcddfee5e8f7d907e37b719`）；单元测试 `tests/test_sadl_action_swap_weight_sweep.py`（`eaab179ad62f280aaa9c70534b97a04da54bf664d935b4550897008d94e42d51`）；汇总脚本 `experiments/sadl_action_swap_weight_sweep/make_summary.py`（`c32dc6793f442795f38aa6ded4d72b6894b791fb9ba495cf642ddcc180b43612`）。
- 固定世界模型：`original` residual；64 train episodes / 2048 transitions（33 维 obs 中取 32 维，episode 长度 32）、default 容量 **219,461** params、`pred_residual=True`、`rollout_steps=0`、无 SADL、600 steps / batch 128 / lr 3e-4；reward head 2,497 params 联合训练；价值头 h64 6,337 params / h256 74,497 params（1500 steps / batch 128 / lr 1e-3 / 4000 imagined / σ=8 / seed 0）；规划协议 24 episodes × 64 步、horizon 4、CEM 64 samples / 16 elite / 3 iters、γ=1.0、plan_seed 9000、`reward_value_weight=1.0`。
- 四臂仅改变 `action_swap_weight`：`weight_0.0`（baseline）、`weight_0.1`、`weight_0.25`、`weight_0.5`；`action_swap_tau=1.0` 固定。**代码约束披露**：`tiny_jepa.train` 在 `pred_action_swap=True` 且 `action_swap_weight <= 0` 时抛出 `ValueError`，因此 baseline `weight_0.0` 使用 `pred_action_swap=False` 并携带惰性的 `action_swap_weight=0.0, action_swap_tau=1.0`（等价于 Stage 1/4/5 的 residual baseline）；三个 active 臂使用 `pred_action_swap=True`，彼此 `train_kwargs` 只差 `action_swap_weight`；baseline 与 active 臂只差 `pred_action_swap` 与 `action_swap_weight`。该事实已在协议、脚本 `intervention`、单元测试与运行记录中显式披露。
- 全新 seeds **150–152**；每 seed 4 个世界模型 × 2 套规划读出 = 4×3=**12 个世界模型训练 + 24 个规划读数**，全部完成；reward head 每模型随世界模型训练一次，价值头 h64/h256 每模型各训练一次并在两套规划间复用，规划前后参数 digest 不变。
- 正式批 wall：**219.951694 s**（上限 1200 s，未超限；其中数据准备 0.197 s、runs 219.504 s）；healthcheck wall：**87.989560 s**（seed 150，4 models / 8 runs，**31/31 checks passed**，首次即通过，无失败 attempt）。
- 健康检查（seed 150）与正式批 seed 150 排除计时字段后 **1,241 个数值字段逐字段 exact**（`max_abs_diff = 0.0`，`all_exact = true`，`issues = []`），见 `healthcheck_parity.json`。
- 完整性：运行前后 **129 个冻结文件**全部未变（Stage 1/2/3/4/5 既有关键文件），**48 个历史哈希**全部未变；旧 Stage 1–5 结果未改。
- 预注册后未修改协议/脚本/汇总脚本，也没有 figure-only 修正；无失败 attempts。

## 2. 四臂规划均值表（seeds 150–152，mean ± sample std, n=3）

| 评分 option | 角色 | 价值头 hidden | 臂 | `action_swap_weight ↔` | `planning_pellets_per_episode ↑` | 相对 baseline 差 `↑` | 逐 seed 差（150 / 151 / 152） | 逐 seed 高于 baseline |
|---|---|---:|---|---:|---:|---:|---|---:|
| `reward_plus_value_h64`（β=1.0） | **主判据（唯一门槛）** | 64 | `weight_0.0`（baseline） | 0.0 | **0.5000 ± 0.2732** | 0.0000 | 0.0000 / 0.0000 / 0.0000 | — |
| `reward_plus_value_h64`（β=1.0） | **主判据（唯一门槛）** | 64 | `weight_0.1` | 0.1 | 0.4028 ± 0.2774 | −0.0972 | −0.2083 / −0.0417 / −0.0417 | 0/3 |
| `reward_plus_value_h64`（β=1.0） | **主判据（唯一门槛）** | 64 | `weight_0.25` | 0.25 | 0.2917 ± 0.2165 | −0.2083 | −0.1250 / −0.3333 / −0.1667 | 0/3 |
| `reward_plus_value_h64`（β=1.0） | **主判据（唯一门槛）** | 64 | `weight_0.5` | 0.5 | 0.2778 ± 0.2055 | −0.2222 | −0.1250 / −0.3750 / −0.1667 | 0/3 |
| `value_only_h256` | 副读出（仅描述） | 256 | `weight_0.0`（baseline） | 0.0 | 0.5139 ± 0.1273 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | — |
| `value_only_h256` | 副读出（仅描述） | 256 | `weight_0.1` | 0.1 | 0.4722 ± 0.1463 | −0.0417 | −0.0417 / −0.0833 / 0.0000 | 0/3（1 seed 持平） |
| `value_only_h256` | 副读出（仅描述） | 256 | `weight_0.25` | 0.25 | 0.2778 ± 0.1049 | −0.2361 | −0.2083 / −0.2500 / −0.2500 | 0/3 |
| `value_only_h256` | 副读出（仅描述） | 256 | `weight_0.5` | 0.5 | 0.2917 ± 0.1102 | −0.2222 | −0.1250 / −0.3333 / −0.2083 | 0/3 |

- 主判据严格按 Kong 简化均值口径（预注册）：只看 `reward_plus_value_h64` 的 `planning_pellets_per_episode ↑` 在 seeds 150–152 上的均值；任何非零权重均值超过 weight=0 baseline 均值 `> 1e-12` 才记为 `BEST_ACTION_SWAP_WEIGHT`（最高非零均值；平局取最小权重），否则记为 `NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE`。**未使用 0.75 下限、p 值或逐 seed 数门槛**；本次最高均值就是 baseline 0.0，故 verdict 为 `NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE`，`best_weight=0.0`、`best_arm=weight_0.0`、`best_minus_baseline_mean=0.0`、`max_nonzero_weight_mean=0.4028`、`max_nonzero_minus_baseline_mean=−0.0972`、`any_weight_beats_baseline=false`、`beating_weights=[]`。
- 规划阶段 `plan_seconds ↔`（均值 / std）：主评分 2.651 ± 0.085 / 2.743 ± 0.088 / 2.808 ± 0.172 / 2.797 ± 0.182 s；副读出 3.542 ± 0.102 / 3.647 ± 0.129 / 3.663 ± 0.151 / 3.508 ± 0.038 s（按 weight 0 / 0.1 / 0.25 / 0.5）。
- 主评分 `planning_mean_distance_px ↓`（mean ± std）：w0 15.5834 ± 1.1213；w0.1 17.0942 ± 1.6486（+1.5108）；w0.25 14.9580 ± 1.0895（−0.6253）；w0.5 16.2328 ± 1.0496（+0.6494）。副读出版：w0 15.4913 ± 1.0708；w0.1 16.2665 ± 1.1869（+0.7751）；w0.25 17.4276 ± 0.6095（+1.9363）；w0.5 16.4672 ± 0.5676（+0.9758）。

## 3. 逐 seed 原始规划读数（24 runs）

| Seed | Arm | 评分 option | `pellets/episode ↑` | `mean_distance_px ↓` | `value_real_corr ↑` | `value_imag1_corr ↑` | `plan_seconds ↔` |
|---:|---|---|---:|---:|---:|---:|---:|
| 150 | `weight_0.0` | `value_only_h256` | 0.3750 | 16.6077 | 0.4495 | 0.2970 | 3.433 |
| 150 | `weight_0.0` | `reward_plus_value_h64` | 0.5417 | 15.1945 | 0.4286 | 0.3099 | 2.588 |
| 150 | `weight_0.1` | `value_only_h256` | 0.3333 | 17.6304 | 0.5517 | 0.2715 | 3.502 |
| 150 | `weight_0.1` | `reward_plus_value_h64` | 0.3333 | 15.6477 | 0.5435 | 0.2746 | 2.786 |
| 150 | `weight_0.25` | `value_only_h256` | 0.1667 | 18.1289 | 0.5915 | 0.3159 | 3.805 |
| 150 | `weight_0.25` | `reward_plus_value_h64` | 0.4167 | 14.5914 | 0.6042 | 0.3531 | 2.996 |
| 150 | `weight_0.5` | `value_only_h256` | 0.2500 | 17.1226 | 0.6144 | 0.3086 | 3.535 |
| 150 | `weight_0.5` | `reward_plus_value_h64` | 0.4167 | 16.2772 | 0.6162 | 0.3374 | 3.007 |
| 151 | `weight_0.0` | `value_only_h256` | 0.5417 | 15.3935 | 0.6385 | 0.5094 | 3.636 |
| 151 | `weight_0.0` | `reward_plus_value_h64` | 0.7500 | 14.7083 | 0.5502 | 0.4630 | 2.747 |
| 151 | `weight_0.1` | `value_only_h256` | 0.4583 | 15.7011 | 0.6525 | 0.4652 | 3.749 |
| 151 | `weight_0.1` | `reward_plus_value_h64` | 0.7083 | 16.7458 | 0.4314 | 0.3621 | 2.801 |
| 151 | `weight_0.25` | `value_only_h256` | 0.2917 | 17.0261 | 0.6257 | 0.4592 | 3.505 |
| 151 | `weight_0.25` | `reward_plus_value_h64` | 0.4167 | 16.1836 | 0.4714 | 0.2769 | 2.771 |
| 151 | `weight_0.5` | `value_only_h256` | 0.2083 | 16.1364 | 0.5637 | 0.3235 | 3.525 |
| 151 | `weight_0.5` | `reward_plus_value_h64` | 0.3750 | 17.2594 | 0.5352 | 0.4313 | 2.701 |
| 152 | `weight_0.0` | `value_only_h256` | 0.6250 | 14.4728 | 0.5982 | 0.4382 | 3.557 |
| 152 | `weight_0.0` | `reward_plus_value_h64` | 0.2083 | 16.8474 | 0.5742 | 0.3965 | 2.618 |
| 152 | `weight_0.1` | `value_only_h256` | 0.6250 | 15.4679 | 0.5649 | 0.3213 | 3.689 |
| 152 | `weight_0.1` | `reward_plus_value_h64` | 0.1667 | 18.8891 | 0.5287 | 0.3410 | 2.642 |
| 152 | `weight_0.25` | `value_only_h256` | 0.3750 | 17.1278 | 0.5094 | 0.2879 | 3.678 |
| 152 | `weight_0.25` | `reward_plus_value_h64` | 0.0417 | 14.0992 | 0.5613 | 0.3240 | 2.657 |
| 152 | `weight_0.5` | `value_only_h256` | 0.4167 | 16.1425 | 0.6334 | 0.3437 | 3.465 |
| 152 | `weight_0.5` | `reward_plus_value_h64` | 0.0417 | 15.1616 | 0.5719 | 0.2677 | 2.684 |

说明：每行 `pellets_per_episode` 与原始 24 episodes 均值一致（CSV 另给逐 seed 总 pellets、参数 digest 与完整诊断）；`value_real_corr` / `value_imag1_corr` 对应所用价值头（h64 或 h256）。每 seed 的世界模型、reward head 与两个价值头只训练一次，两个评分复用同一组参数；规划前后参数 digest 均不变。

## 4. 模型级与评分级诊断（均不参与判定）

### 4.1 模型级诊断（每臂 n=3，mean ± sample std；配对方向为相对 weight=0 baseline 的逐 seed 计数）

| 诊断指标（方向） | `weight_0.0`（baseline） | `weight_0.1` | `weight_0.25` | `weight_0.5` |
|---|---:|---:|---:|---:|
| `pred_norm_mse ↓` | 1.04450 ± 0.03002 | 1.14426 ± 0.02096 | 1.26107 ± 0.02025 | 1.56271 ± 0.08520 |
| `pred_mse_1step ↓` | 0.21905 ± 0.01681 | 0.26310 ± 0.02419 | 0.33579 ± 0.03774 | 0.31285 ± 0.01468 |
| `copy_latent_mse_1step ↓` | 0.21013 ± 0.02172 | 0.23014 ± 0.02397 | 0.26655 ± 0.03302 | 0.20090 ± 0.01989 |
| `action_explained_latent_variance_fraction ↑` | 0.009833 ± 0.002036 | 0.012838 ± 0.000973 | 0.012057 ± 0.002661 | 0.015627 ± 0.007117 |
| `predictor_action_to_state_variance_ratio ↑` | 0.004860 ± 0.000825 | 0.014759 ± 0.001064 | 0.024621 ± 0.002947 | 0.051523 ± 0.014160 |
| `predictor_action_swap_mse_gap ↑` | 0.006122 ± 0.003628 | 0.020871 ± 0.002159 | 0.031420 ± 0.003500 | 0.042823 ± 0.008340 |
| `predictor_action_swap_mse_gap_normalized ↑` | 0.028744 ± 0.015067 | 0.090705 ± 0.002262 | 0.118507 ± 0.012682 | 0.213373 ± 0.039379 |
| `predictor_action_swap_true_mse ↓` | 0.219052 ± 0.016810 | 0.263103 ± 0.024185 | 0.335791 ± 0.037739 | 0.312852 ± 0.014685 |
| `predictor_action_swap_other_mse ↓` | 0.225174 ± 0.018680 | 0.283975 ± 0.026216 | 0.367211 ± 0.040008 | 0.355675 ± 0.021179 |
| `reward_head_corr ↑` | 0.338569 ± 0.052921 | 0.325952 ± 0.039466 | 0.323365 ± 0.032257 | 0.270893 ± 0.036184 |
| `reward_head_auc ↑` | 0.768216 ± 0.039851 | 0.763641 ± 0.032647 | 0.748966 ± 0.046450 | 0.715216 ± 0.026085 |
| `reward_head_r2 ↑` | −0.443793 ± 0.132526 | −0.550057 ± 0.128571 | −0.586436 ± 0.138859 | −0.730137 ± 0.162638 |
| `reward_head_mse ↓` | 0.128584 ± 0.011803 | 0.138048 ± 0.011451 | 0.141288 ± 0.012367 | 0.154086 ± 0.014485 |
| `z_effective_rank ↔` | 2.2239 ± 0.3168 | 2.5875 ± 0.2770 | 2.6454 ± 0.1319 | 3.6795 ± 0.5853 |
| `h_effective_rank ↔` | 3.5018 ± 0.7929 | 4.0737 ± 0.2697 | 4.1915 ± 0.4007 | 5.9553 ± 1.0723 |
| `pred_z_effective_rank ↔` | 2.3610 ± 0.3341 | 2.9295 ± 0.3612 | 3.3438 ± 0.1002 | 5.7125 ± 1.2892 |
| `pred_h_effective_rank ↔` | 3.3190 ± 1.0357 | 4.1399 ± 1.0498 | 4.9030 ± 1.4753 | 9.1573 ± 0.4931 |

逐 seed 方向统计（相对 baseline；仅辅助阅读，不另行门控）：
- `pred_norm_mse ↓`：w0.1 / w0.25 / w0.5 均 **0/3 改善（3/3 变差）**。
- `predictor_action_swap_mse_gap ↑`：w0.1 / w0.25 / w0.5 均 **3/3 上升**；`predictor_action_to_state_variance_ratio ↑` 同样各 **3/3 上升**。
- `action_explained_latent_variance_fraction ↑`：w0.1 **3/3 上升**；w0.25 **2/3 上升**（seed 152 略低于 baseline：0.009566 vs 0.010221）；w0.5 **3/3 上升**。
- `predictor_action_swap_true_mse ↓` 与 `predictor_action_swap_other_mse ↓`：每个非零臂均 **0/3 改善（3/3 变差）**；`pred_norm_mse` 与 `true_mse` 的主权重关系随权重整体变差，但 `pred_mse_1step`/`true_mse` 在 w0.5（0.31285）略低于 w0.25（0.33579），不是严格单调。
- `reward_head_corr ↑`：w0.1 2/3 变好、1/3 变差（均值仍低 0.0126）；w0.25 2/3 变好、1/3 变差（均值低 0.0152）；w0.5 0/3 变好、3/3 变差（均值低 0.0677）。`reward_head_auc ↑`：w0.1 2/3 变好、1/3 变差；w0.25 1/3 变好、2/3 变差；w0.5 0/3 变好、3/3 变差。`reward_head_r2 ↑` 与 `reward_head_mse ↓`：三个非零臂均 **0/3 改善（3/3 变差）**。
- `copy_latent_mse_1step ↓`：均值 w0.1 0.23014（差）、w0.25 0.26655（差）、w0.5 0.20090（略好于 baseline 0.21013）；w0.5 的结果进一步说明 `copy` 误差与动作交换误差不是同一量。
- 有效秩（`z/h/pred_z/pred_h ↔`）四个指标的非零臂均值均高于 baseline，且总体随权重增大；w0.5 的 `pred_h_effective_rank` 达 9.1573（baseline 3.3190）。这是表示层几何/容量变化，**不是**规划收益证据；与之同时主评分与预测/奖励代价更差。

训练动态（模型级，n=3，mean ± sample std）：
- `train_seconds ↔`：w0 8.2128 ± 0.4161 s；w0.1 8.7731 ± 0.2274 s；w0.25 8.7988 ± 0.3437 s；w0.5 9.0780 ± 0.1476 s。
- `action_swap` 训练 last loss `↔`：w0 无（baseline `pred_action_swap=False`）；w0.1 1.1621 ± 0.0296；w0.25 0.8805 ± 0.0711；w0.5 0.6828 ± 0.0443。
- `action_swap_acc` last `↔`：w0 无；w0.1 0.6380 ± 0.0197；w0.25 0.7214 ± 0.0197；w0.5 0.7917 ± 0.0393。
- baseline 的 `train_history_summary` 不含 `action_swap`/`action_swap_acc` 键；三个 active 臂包含且与 `action_swap_train_stats` 的 `loss`/`accuracy` 一致。last loss 随权重大而更低、last acc 随权重大而更高，但目标权重不同，不可把该损失数值当作跨臂可比的绝对模型质量。

### 4.2 价值头与 reward head（每模型每评分，mean ± sample std）

| 指标（方向） | w0 `value_only_h256` | w0.1 `value_only_h256` | w0.25 `value_only_h256` | w0.5 `value_only_h256` | w0 `reward_plus_value_h64` | w0.1 `reward_plus_value_h64` | w0.25 `reward_plus_value_h64` | w0.5 `reward_plus_value_h64` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `value_real_corr ↑` | 0.56208 ± 0.09954 | 0.58973 ± 0.05478 | 0.57554 ± 0.05976 | 0.60382 ± 0.03604 | 0.51766 ± 0.07809 | 0.50119 ± 0.06088 | 0.54564 ± 0.06777 | 0.57443 ± 0.04056 |
| `value_imag1_corr ↑` | 0.41487 ± 0.10810 | 0.35267 ± 0.10059 | 0.35434 ± 0.09188 | 0.32525 ± 0.01763 | 0.38977 ± 0.07676 | 0.32590 ± 0.04568 | 0.31798 ± 0.03847 | 0.34550 ± 0.08209 |

- 每个世界模型只训练一次 reward head；两个评分共享同一个 reward head 的诊断（表 4.1 已列）。价值头 h64（6,337 params）与 h256（74,497 params）分别训练一次；正式批训练耗时均值 h64 0.5995 ± 0.0226 s、h256 2.5374 ± 0.1879 s。
- `value_imag1_corr ↑` 配对方向（相对 baseline）：h64 w0.1 **0/3 改善**、w0.25 **1/3 改善**、w0.5 **1/3 改善**（均值全部更低）；h256 w0.1 **0/3 改善**、w0.25 **1/3 改善**、w0.5 **1/3 改善**（均值全部更低）。`value_real_corr ↑` 方向混合（h64 w0.1 均值 −0.0165、w0.25 +0.0280、w0.5 +0.0568；h256 三个非零均值均略高），如实保留，不以 `imag1` 的恶化推断 `real` 也同样恶化。

### 4.3 诊断解读：代价是否改善

- **相对 weight=0 baseline**：没有可用改善。`pred_norm_mse ↓`（+9.55% / +20.73% / +49.61%，各 3/3 变差）、`value_imag1_corr ↑`（主评分 h64 −0.0639 / −0.0718 / −0.0443；副读出 h256 −0.0622 / −0.0605 / −0.0896）、`reward_head_corr ↑`、`reward_head_r2 ↑`、`reward_head_mse ↓`、`reward_head_auc ↑` 的非零臂均值全部劣于 baseline；`mean_distance_px ↓` 只有主评分 w0.25 的均值略低（−0.6253），但该臂主评分 pellets 大幅下降且副读出距离最差，不能作为任务收益。
- **相对 weight=0.5**：把权重降到 `0.1` 确实减轻了预测与奖励代价：`pred_norm_mse` 增量从 +0.5182 降到 +0.0998；`reward_head_r2` 差从 −0.2863 缩小到 −0.1063；`reward_head_mse` 增量从 +0.0255 降到 +0.00946；`swap_gap` 相对增幅从 +599.5% 降到 +240.9%；`action_to_state_variance_ratio` 从 10.60× 降到 3.04×；有效秩也更接近 baseline。**但改善的只是“相对于更大权重更少恶化”，不是“相对于 weight=0 改善”**；`value_imag1_corr` 均值差并非随权重单调（h64 在 w0.5 反而是非零臂中均值最接近 baseline 的；h256 在 w0.25 最接近），所以低权重对价值头的“改善”也不能泛化。
- **表示健康 ≠ 最终任务效果**：有效秩、`swap_gap`、`action_explained_latent_variance_fraction` 与 `action_to_state_variance_ratio` 随非零权重上升，说明 predictor 对动作更敏感、表示秩更高；但同一批模型的 `pred_norm_mse`、`value_imag1_corr`、reward head 与主评分 pellets 均未获益。不能以有效秩或动作条件性增强代替规划任务结论。
- 结果仅支持本预注册设置（固定 `original` residual、3 个全新 seeds、4 个权重、两套评分协议）；不把 `NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE` 外推到未测试权重、其他 seeds、其他容量/数据或 SADL 场景。

## 5. 披露

1. **baseline 代码约束**：`pred_action_swap=True` 且 `action_swap_weight <= 0` 在 `tiny_jepa.train` 中会被 `ValueError` 拒绝；故 `weight_0.0` 使用 `pred_action_swap=False` 加惰性 `action_swap_weight=0.0, action_swap_tau=1.0`，而非 `pred_action_swap=True, weight=0`。该单变量例外在协议与脚本中预先披露；三个 active 臂之间严格只差 `action_swap_weight`，不存在其他训练配置差异。
2. **健康检查**：seed 150 第一次运行即通过 31/31 checks（wall 87.989560 s，8/8 runs，4 models），无失败 healthcheck attempt，也无 `attempts/` 目录。
3. **预注册后状态**：协议、脚本、单元测试与 `make_summary.py` 的 SHA-256 自预注册 commit `17916fd` 后未改；没有 figure-only 修正；结果 JSON/healthcheck/CSV/PNG/parity 均由当前预注册代码生成。
4. **冻结完整性**：运行前后 129 个冻结条目与 48 个历史哈希全部通过（含全部 18 个已提交 Stage-5 文件）；旧 Stage 1–5 结果未改。本次结果提交只新增 Stage-6 结果/报告/产物测试/测试日志并追加 README Stage-6 小节。
5. **每次运行四次复用审计**：每 seed 的世界模型训练次数 1、价值头训练次数各 1（h64 与 h256）、规划 run 次数 2，参数在规划前后 digest 一致；所有四臂模型均 learned/deployable，未使用 oracle 动力学，未启用 SADL。
6. **n=3 的解释边界**：按 Kong 简化均值口径不使用 p 值/逐 seed 门槛，故本报告只给描述性 mean ± sample std 与逐 seed 原始值；`NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE` 是预注册判定，不是对总体差异的显著性检验。

## 6. 产物与 SHA-256

- 原始正式结果：`experiments/sadl_action_swap_weight_sweep/results.json`：SHA-256 `ef3b226ad6d1a63006c037064a0c6e5314e8f82e37ebfc5ae3c5b04abb3ae180`（含 12 models、24 runs、完整 diagnostics/analysis/decision）。
- 健康检查：`experiments/sadl_action_swap_weight_sweep/healthcheck.json`：SHA-256 `34e267b30a0d4ef64e8fe564fd621db4bf6bd130b62049334a17cf29ef66389d`（31/31 passed，seed 150）。
- 健康检查 parity：`experiments/sadl_action_swap_weight_sweep/healthcheck_parity.json`：SHA-256 `69fbe88b94e073b4b83c0aae20b6325879eaa07441b37150ecc0f0ad839e1822`（`n_numeric_fields=1241`, `max_abs_diff=0.0`, `all_exact=true`）。
- 原始日志：`healthcheck.log` SHA-256 `fadf46d93e04b9d2cd989e447ccfbb017bf3a205ca7f38c32c5fbdecd4e28c68`；`run.log` SHA-256 `2583596dde45ec7f66ef4d6c485aaa39e745fa566d99527054d8a5e8d3f65a98`；`make_summary.log` SHA-256 `eb81f23de1dc61b719983c6196ae5c522d9e92a73a40a83292d290390c6c913c`。
- 汇总表：`summary_table.csv`（SHA-256 `fc70187068ad02f71a2accf8c09101b0841f8b4295bf10812a05d96a915e0f07`，8 cells）、`weight_contrasts.csv`（SHA-256 `af4c8d0cafcaae159d41c7172bdae10b6ba67fea5ccdbc013c8ec32b601e745e`，2 评分 × 4 臂）、`per_seed_metrics.csv`（SHA-256 `40bfe9294010bcd1249fc18af0ac92632f75028e298874dd2519254c9b31c2b7`，24 runs）、`model_diagnostics.csv`（SHA-256 `a70d478f0d5c1829eb2dcdddd5368c0c7baee8a7b0755415ea1f01d0b500f0a1`，12 models）。
- 图：`action_swap_weight_sweep.png`（SHA-256 `4e59c32ecf0348c315c0f9e4efe0c506a0ad8be31be20ea492a639472572a400`；3×3 九 panel：主/副 pellets、主评分距离、`pred_norm_mse`、h64/h256 `value_imag1_corr`、reward corr/R²、swap gap、action_explained、action_to_state）。
- 本报告：`experiments/sadl_action_swap_weight_sweep/report.md`；测试日志：`experiments/sadl_action_swap_weight_sweep/test_run.log`（由最终 pytest 命令生成；本报告不 pin 自身与测试日志哈希，产物测试 `tests/test_sadl_action_swap_weight_sweep_artifacts.py` 校验上述全部 SHA 与结构）。
- 预注册文件：`protocol.md`（`3214e40541a929715463ed661fe407b9dd8f9891079e2aef5bee6e895af5712e`）、`examples/sadl_action_swap_weight_sweep.py`（`ad8afb497604b04050e0e95847c54d5fa41e37f69bcddfee5e8f7d907e37b719`）、`tests/test_sadl_action_swap_weight_sweep.py`（`eaab179ad62f280aaa9c70534b97a04da54bf664d935b4550897008d94e42d51`）、`make_summary.py`（`c32dc6793f442795f38aa6ded4d72b6894b791fb9ba495cf642ddcc180b43612`）。

## 7. 复现命令与测试

```bash
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_action_swap_weight_sweep.py --healthcheck \
  --out experiments/sadl_action_swap_weight_sweep/healthcheck.json \
  2>&1 | tee experiments/sadl_action_swap_weight_sweep/healthcheck.log
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_action_swap_weight_sweep.py \
  --out experiments/sadl_action_swap_weight_sweep/results.json \
  2>&1 | tee experiments/sadl_action_swap_weight_sweep/run.log
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  experiments/sadl_action_swap_weight_sweep/make_summary.py \
  2>&1 | tee experiments/sadl_action_swap_weight_sweep/make_summary.log
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python -m pytest \
  tests/test_sadl_action_swap_weight_sweep.py \
  tests/test_sadl_action_swap_weight_sweep_artifacts.py -q \
  2>&1 | tee experiments/sadl_action_swap_weight_sweep/test_run.log
```

测试：单元测试（seeds/arms/weights、单变量约束与代码约束、8 cells、Stage-3 22 / Stage-4 21 / Stage-5 18 / 129+48 冻结完整性、最佳权重/平局/无权重/不完整判定、healthcheck 空文档拒绝、精确比较、汇总解析）与只读产物测试（临时文件哈希、129+48 完整性、12 models/24 runs/8 cells/严格视图/参数计数与复用、analysis/decision 精确复算、31/31 healthcheck、1241 字段 parity、CSV 行数与逐值对齐、PNG/日志/报告/README 检查）见 `test_run.log`，全部通过。

## 8. 局限与解释边界

- 只有 3 个全新 seeds（150–152）；主评分均值差在非零臂均为负（最大非零臂 −0.0972），且每个非零臂的逐 seed 差均为负（0/3 改善），结论在本预注册口径下明确；但 n=3 不用于推断更广总体的显著性，也不排除未测试的中间权重（例如 0.05）或其他 seeds 的偶然不同。
- baseline 因代码约束使用 `pred_action_swap=False` 而 active 臂使用 `pred_action_swap=True`；这是预注册披露的唯二字段差异（另一个是 `action_swap_weight`），但解释时应记住 baseline 的 action-swap loss 并不存在，而非“weight=0 的 loss 值”。
- 所有非零权重均增强动作条件性/有效秩，却未带来规划收益，并伴随 `pred_norm_mse` 与 reward head 指标恶化；`value_real_corr` 方向混合与 w0.25 主评分距离略低均如实保留，不据此改写主判据。
- 结果仅限 `original` residual、default 容量、固定数据/训练/评估协议与这两套规划读出；未启用 SADL，未使用 oracle 动力学，不外推到其他架构、容量、数据或任务设置。

## 9. 状态

- done：预注册（commit `17916fd`）、healthcheck 31/31（seed 150，wall 87.989560 s，8/8 runs，4 models）、正式 12 世界模型/24 规划读数 24/24 完整（wall 219.951694 s < 1200 s）、healthcheck parity 1,241 字段 exact（max diff 0.0）、CSV/图/报告/产物测试（见 `test_run.log`）、旧 129 冻结条目 + 48 历史哈希复核、仅任务文件结果提交。
- unverified：无额外未验证项；主 verdict 仅限预注册的 seeds 150–152 / 4 个权重 / 两套规划读出 / `original` residual 设置，不外推到更多 seeds、未测试权重、其他数据/容量或 SADL 场景。
