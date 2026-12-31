# Snake CNN Action-Conditioned JEPA 探索性预实验报告

> **性质声明（先读）**：本报告是**缩减预算的探索性预实验**（3 个 arm × 3 个 seed，steps=200，batch=32），**不是预注册正式实验**，没有统计功效，不构成显著性结论，也不构成“SADL/表示健康改善导致下游任务提升”的证据。目的是：在 CNN 架构通过接口与数值梯度校验后，验证训练/评估/规划全链路可接入，并给出描述性对照数字。

## 0. 配置与可复现信息

- 生成时间 (UTC): 2026-12-30T07:51:05.980842+00:00
- git HEAD: `fa6da6229163db5d4dd949c58c7dfadb4b4cbed4`（工作区含未提交改动；以下文件 sha256 见 `results.json`）
- 环境: Python 3.12.10, NumPy 2.4.6, Windows-10-10.0.19045-SP0
- 训练配置: `{"action_dim": 32, "architecture": "cnn", "batch": 32, "capacity": "default", "dec_weight": 0.25, "done_weight": 0.5, "encoder_dim": 128, "jepa_loss": "mse", "lr": 0.0003, "n_actions": 4, "pred_hidden": 256, "pred_residual": true, "pred_target": "ema", "reward_weight": 2.0, "rollout_steps": 0, "smooth_l1_beta": 1.0, "steps": 200, "variance_weight": 1.0}`
- 数据/评估配置（沿用 frozen Stage 1）: DATA_CONFIG `{"eval_ep_len": 32, "eval_episodes": 32, "eval_seed": 54321, "greedy_prob": 0.8, "grid": 8, "n_apples": 5, "train_ep_len": 32, "train_episodes": 128, "train_seed": 12345}`；PRED_SAMPLES=1024, PRED_SEED=777；VALUE_CONFIG `{"batch": 128, "hidden": 64, "lr": 0.001, "max_rollout": 5, "n_imagined": 4000, "seed": 0, "sigma": 8.0, "steps": 1500}`；PLAN_CONFIG `{"ep_len": 32, "gamma": 1.0, "horizon": 4, "n_elite": 16, "n_episodes": 24, "n_iters": 3, "n_samples": 64, "plan_seed": 9000}`
- 参数分布（CNN, default, n_actions=4）: enc=120544, pred=140320, reward=17153, done=17153, dec=148608, pellet=16770, agenth=16770, total=477318
- 对照 MLP 默认架构参数（n_actions=4）: 219333
- 数据集统计: `{"heldout": {"death_self_rate": 0.09375, "death_transitions": 16, "death_wall_rate": 0.40625, "eat_transitions": 128, "ep_len": 32, "episodes": 32, "max_length": 30, "mean_apples_eaten": 4.0, "mean_length": 18.53125, "min_length": 9, "padded_transitions": 431, "success_rate": 0.5, "valid_fraction": 0.5791015625, "valid_transitions": 593}, "train": {"death_self_rate": 0.0546875, "death_transitions": 58, "death_wall_rate": 0.3984375, "eat_transitions": 504, "ep_len": 32, "episodes": 128, "max_length": 32, "mean_apples_eaten": 3.9375, "mean_length": 17.0625, "min_length": 4, "padded_transitions": 1912, "success_rate": 0.53125, "valid_fraction": 0.533203125, "valid_transitions": 2184}}`
- 评估编码分块: `eval_encode_chunk=256`（仅评估期的大 batch encode 分块；训练 batch=32 不分块；分块只影响 float32 GEMM 舍入 ~1e-6 量级）

## 1. 结果汇总（均值 ± 样本标准差，n=3 seeds）

方向符号：↑ 越大越好，↓ 越小越好；无符号项仅作描述。方向沿用 Stage 3 预注册指标方向；`done_*`、`probe_z_*` 等 CNN/补充指标方向为直观标注，不参与任何门槛判断。

注：`cnn_baseline` 与 `cnn_sigreg` 不启用 SADL 模块，训练日志中的 `q`/`k`/`bridge_active`/`sadl*` 诊断字段不会被计算，汇总表中按 frozen `history_summary` 约定显示为 0，**不代表几何桥关闭**；评估期 `bridge_active` 等由 frozen 诊断在所有 arm 上单独计算。

### 训练过程（最后一步 / 200 步统计）

| 指标 | cnn_baseline (mean ± std) | cnn_sigreg (mean ± std) | cnn_sigreg_sadl (mean ± std) |
|---|---|---|---|
| 训练总损失 ↓ (`train_loss_final`) | 0.8872 ± 0.1967 | 0.8418 ± 0.1448 | 0.8382 ± 0.1438 |
| JEPA 预测 MSE ↓ (`train_pred_final`) | 0.0446 ± 0.0063 | 0.0406 ± 0.0046 | 0.0389 ± 0.0071 |
| 奖励头损失 ↓ (`train_rew_final`) | 0.1985 ± 0.1050 | 0.1520 ± 0.0678 | 0.1481 ± 0.0688 |
| 解码重建损失 ↓ (`train_dec_final`) | 0.1024 ± 0.0080 | 0.0983 ± 0.0044 | 0.0974 ± 0.0028 |
| SIGReg 损失 ↓ (`train_sig_final`) | 0.0000 ± 0.0000 | 0.9010 ± 0.1560 | 0.9239 ± 0.1165 |
| SADL 供给损失 ↓ (`train_sadl_loss_final`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.1471 ± 0.2549 |
| 训练桥激活比例 ↑ (`train_bridge_active_fraction`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0600 ± 0.0832 |
| 激活时激发供给占比 ↑ (`train_uses_excitation_given_active`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.6667 ± 0.5774 |
| 训练末 q ↑ (`train_q_final`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0964 ± 0.1113 |
| 训练末 k ↑ (`train_k_final`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.1159 ± 0.0050 |
| 训练末 k_exc ↑ (`train_k_exc_final`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.1159 ± 0.0050 |
| 训练末 k_tr ↑ (`train_k_tr_final`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.9707 ± 0.0031 |
| 训练最大 sadl_gap ↓ (`train_sadl_gap_max`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.3005 ± 0.3367 |
| done 头 BCE ↓ (`train_done_final`) | 0.1043 ± 0.0685 | 0.1088 ± 0.0484 | 0.1132 ± 0.0553 |
| done 头训练准确率 ↑ (`train_done_acc_final`) | 0.9688 ± 0.0312 | 0.9688 ± 0.0312 | 0.9688 ± 0.0312 |

### 表示几何（held-out 访问态）与 SADL 评估诊断

| 指标 | cnn_baseline (mean ± std) | cnn_sigreg (mean ± std) | cnn_sigreg_sadl (mean ± std) |
|---|---|---|---|
| H 有效秩 ↑ (`h_effective_rank`) | 5.8476 ± 0.2460 | 5.8257 ± 0.1826 | 5.8592 ± 0.1970 |
| Z 有效秩 ↑ (`z_effective_rank`) | 4.5764 ± 0.2888 | 4.4961 ± 0.2671 | 4.5291 ± 0.2665 |
| H 第一特征值占比 ↓ (`h_top_eigen_share`) | 0.4243 ± 0.0456 | 0.4379 ± 0.0275 | 0.4324 ± 0.0266 |
| Z 第一特征值占比 ↓ (`z_top_eigen_share`) | 0.4992 ± 0.0563 | 0.5257 ± 0.0387 | 0.5187 ± 0.0351 |
| H 中心化能量占比 ↑ (`h_centered_energy_fraction`) | 0.0369 ± 0.0060 | 0.0368 ± 0.0043 | 0.0365 ± 0.0048 |
| Z 中心化能量占比 ↑ (`z_centered_energy_fraction`) | 0.2817 ± 0.0182 | 0.2679 ± 0.0216 | 0.2580 ± 0.0374 |
| H 维度标准差均值 (`h_std_mean`) | 0.1827 ± 0.0140 | 0.1825 ± 0.0100 | 0.1817 ± 0.0112 |
| Z 维度标准差均值 (`z_std_mean`) | 0.5123 ± 0.0136 | 0.4974 ± 0.0183 | 0.4877 ± 0.0339 |
| 评估 q_reg ↑ (`q_reg`) | 0.0335 ± 0.0580 | 0.0408 ± 0.0706 | 0.0210 ± 0.0364 |
| 评估 q_exc ↑ (`q_exc`) | 0.0987 ± 0.0005 | 0.0965 ± 0.0028 | 0.0948 ± 0.0054 |
| 评估 q ↑ (`q`) | 0.0334 ± 0.0572 | 0.0359 ± 0.0617 | 0.0252 ± 0.0430 |
| 评估 k_exc ↑ (`k_exc`) | 0.0436 ± 0.0036 | 0.0437 ± 0.0028 | 0.0436 ± 0.0030 |
| 评估 k_tr ↑ (`k_tr`) | 0.4101 ± 0.0062 | 0.4116 ± 0.0053 | 0.4113 ± 0.0049 |
| 评估 k ↑ (`k`) | 0.0436 ± 0.0036 | 0.0437 ± 0.0028 | 0.0436 ± 0.0030 |
| 评估桥激活(0/1) ↑ (`bridge_active`) | 0.3333 ± 0.5774 | 0.3333 ± 0.5774 | 0.3333 ± 0.5774 |
| 评估 sadl_gap ↓ (`sadl_gap`) | 0.3035 ± 0.5256 | 0.3226 ± 0.5587 | 0.2062 ± 0.3571 |
| 评估 SADL 损失 ↓ (`sadl_loss`) | 0.2763 ± 0.4785 | 0.3121 ± 0.5406 | 0.1275 ± 0.2209 |

### 线性探针 R²（H）

| 指标 | cnn_baseline (mean ± std) | cnn_sigreg (mean ± std) | cnn_sigreg_sadl (mean ± std) |
|---|---|---|---|
| 头行 ↑ (`probe_h_head_row_r2`) | 0.6654 ± 0.0356 | 0.6609 ± 0.0359 | 0.6668 ± 0.0424 |
| 头列 ↑ (`probe_h_head_col_r2`) | 0.6463 ± 0.0116 | 0.6652 ± 0.0089 | 0.6630 ± 0.0090 |
| 方向 ↑ (`probe_h_direction_r2`) | 0.7983 ± 0.0109 | 0.7949 ± 0.0154 | 0.7935 ± 0.0140 |
| 长度 ↑ (`probe_h_length_r2`) | 0.9040 ± 0.0140 | 0.8983 ± 0.0169 | 0.8930 ± 0.0158 |
| 最近苹果行 ↑ (`probe_h_nearest_apple_row_r2`) | 0.4490 ± 0.0070 | 0.4512 ± 0.0033 | 0.4529 ± 0.0049 |
| 最近苹果列 ↑ (`probe_h_nearest_apple_col_r2`) | 0.4468 ± 0.0037 | 0.4438 ± 0.0046 | 0.4483 ± 0.0032 |
| 剩余苹果数 ↑ (`probe_h_apples_left_r2`) | 0.9040 ± 0.0140 | 0.8983 ± 0.0169 | 0.8930 ± 0.0158 |

### 线性探针 R²（Z）

| 指标 | cnn_baseline (mean ± std) | cnn_sigreg (mean ± std) | cnn_sigreg_sadl (mean ± std) |
|---|---|---|---|
| 头行 ↑ (`probe_z_head_row_r2`) | 0.6039 ± 0.0087 | 0.5994 ± 0.0084 | 0.6019 ± 0.0058 |
| 头列 ↑ (`probe_z_head_col_r2`) | 0.5753 ± 0.0312 | 0.5696 ± 0.0371 | 0.5780 ± 0.0384 |
| 方向 ↑ (`probe_z_direction_r2`) | 0.7065 ± 0.0158 | 0.7131 ± 0.0088 | 0.7130 ± 0.0089 |
| 长度 ↑ (`probe_z_length_r2`) | 0.8506 ± 0.0043 | 0.8366 ± 0.0083 | 0.8336 ± 0.0033 |
| 最近苹果行 ↑ (`probe_z_nearest_apple_row_r2`) | 0.4080 ± 0.0212 | 0.4226 ± 0.0090 | 0.4226 ± 0.0089 |
| 最近苹果列 ↑ (`probe_z_nearest_apple_col_r2`) | 0.3910 ± 0.0270 | 0.4067 ± 0.0205 | 0.4093 ± 0.0175 |
| 剩余苹果数 ↑ (`probe_z_apples_left_r2`) | 0.8506 ± 0.0043 | 0.8366 ± 0.0083 | 0.8336 ± 0.0033 |

### 预测与辅助头（held-out）

| 指标 | cnn_baseline (mean ± std) | cnn_sigreg (mean ± std) | cnn_sigreg_sadl (mean ± std) |
|---|---|---|---|
| 归一化预测误差 pred_mse/copy_mse ↓ (`pred_norm_mse`) | 2.6542 ± 0.3625 | 2.7157 ± 0.4158 | 2.6602 ± 0.4240 |
| 1 步预测 MSE ↓ (`pred_mse_1step`) | 0.2332 ± 0.0239 | 0.2222 ± 0.0163 | 0.2094 ± 0.0365 |
| copy 基线 MSE ↓ (`copy_latent_mse_1step`) | 0.0894 ± 0.0186 | 0.0836 ± 0.0183 | 0.0802 ± 0.0211 |
| 苹果位置误差(px) ↓ (`pellet_err_px`) | 11.7572 ± 0.2455 | 12.6016 ± 0.9925 | 12.7810 ± 1.2175 |
| 头位置误差(px) ↓ (`agent_err_px`) | 10.9966 ± 2.2447 | 9.9145 ± 0.7488 | 10.2076 ± 0.6271 |
| 奖励头 MSE ↓ (`reward_mse`) | 0.2353 ± 0.1196 | 0.3273 ± 0.1698 | 0.3597 ± 0.1307 |
| 奖励头相关 ↑ (`reward_corr`) | 0.4133 ± 0.0726 | 0.3707 ± 0.0160 | 0.3787 ± 0.0221 |
| 动作可解释潜变量方差比例 ↑ (`action_explained_latent_variance_fraction`) | 0.1958 ± 0.0206 | 0.1921 ± 0.0236 | 0.1951 ± 0.0227 |
| 预测器动作/状态方差比 ↑ (`predictor_action_to_state_variance_ratio`) | 0.0672 ± 0.0107 | 0.0727 ± 0.0108 | 0.0704 ± 0.0072 |
| done 头 BCE ↓ (`done_bce`) | 0.1496 ± 0.0053 | 0.1500 ± 0.0137 | 0.1484 ± 0.0110 |
| done 头准确率 ↑ (`done_acc`) | 0.9460 ± 0.0000 | 0.9466 ± 0.0010 | 0.9466 ± 0.0010 |
| done 头平衡准确率 ↑ (`done_balanced_acc`) | 0.5000 ± 0.0000 | 0.5052 ± 0.0090 | 0.5052 ± 0.0090 |
| done 头正类召回 ↑ (`done_recall`) | 0.0000 ± 0.0000 | 0.0104 ± 0.0180 | 0.0104 ± 0.0180 |
| done 头负类特异度 ↑ (`done_specificity`) | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| 终局转移占比 (`done_positive_rate`) | 0.0540 ± 0.0000 | 0.0540 ± 0.0000 | 0.0540 ± 0.0000 |

### 价值头与规划（held-out / 24 局固定种子）

| 指标 | cnn_baseline (mean ± std) | cnn_sigreg (mean ± std) | cnn_sigreg_sadl (mean ± std) |
|---|---|---|---|
| LatentValue 末步训练 MSE ↓ (`value_final_mse`) | 0.0686 ± 0.0015 | 0.0698 ± 0.0065 | 0.0688 ± 0.0065 |
| V(z_t) 与真实 nearness 相关 ↑ (`value_real_corr`) | 0.6050 ± 0.0515 | 0.6222 ± 0.0230 | 0.6305 ± 0.0326 |
| V(pred(z_t,a)) 与下一步 nearness 相关 ↑ (`value_imag1_corr`) | 0.4752 ± 0.0310 | 0.4529 ± 0.0375 | 0.4602 ± 0.0065 |
| CEM 规划 每局苹果数 ↑ (`planning_apples_per_episode`) | 0.4028 ± 0.1273 | 0.4306 ± 0.1463 | 0.3611 ± 0.0867 |
| CEM 规划 成功率 ↑ (`planning_success_rate`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| CEM 规划 死亡率 ↓ (`planning_death_rate`) | 1.0000 ± 0.0000 | 0.9861 ± 0.0241 | 1.0000 ± 0.0000 |
| CEM 规划 平均步数 (`planning_mean_steps`) | 6.3472 ± 1.5283 | 6.8056 ± 1.7090 | 6.0139 ± 0.5838 |
| 随机策略 每局苹果数 ↑ (`random_apples_per_episode`) | 0.6667 ± 0.0000 | 0.6667 ± 0.0000 | 0.6667 ± 0.0000 |
| 随机策略 成功率 ↑ (`random_success_rate`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| 随机策略 死亡率 ↓ (`random_death_rate`) | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| 贪心参考 每局苹果数 ↑ (`greedy_apples_per_episode`) | 5.0000 ± 0.0000 | 5.0000 ± 0.0000 | 5.0000 ± 0.0000 |
| 贪心参考 成功率 ↑ (`greedy_success_rate`) | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

## 2. 逐种子数值（关键指标）

### cnn_baseline

| 指标 | seed 501 | seed 502 | seed 503 | 均值 ± std |
|---|---|---|---|---|
| pred_norm_mse ↓ | 2.5127 | 2.3838 | 3.0660 | 2.6542 ± 0.3625 |
| done_bce ↓ | 0.1556 | 0.1459 | 0.1471 | 0.1496 ± 0.0053 |
| done_balanced_acc ↑ | 0.5000 | 0.5000 | 0.5000 | 0.5000 ± 0.0000 |
| planning_apples_per_episode ↑ | 0.2917 | 0.3750 | 0.5417 | 0.4028 ± 0.1273 |
| h_effective_rank ↑ | 5.9950 | 5.5636 | 5.9843 | 5.8476 ± 0.2460 |
| z_effective_rank ↑ | 4.6545 | 4.2566 | 4.8180 | 4.5764 ± 0.2888 |
| bridge_active ↑ | 1.0000 | 0.0000 | 0.0000 | 0.3333 ± 0.5774 |
| train_bridge_active_fraction ↑ | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |

### cnn_sigreg

| 指标 | seed 501 | seed 502 | seed 503 | 均值 ± std |
|---|---|---|---|---|
| pred_norm_mse ↓ | 2.7306 | 2.2927 | 3.1238 | 2.7157 ± 0.4158 |
| done_bce ↓ | 0.1654 | 0.1392 | 0.1453 | 0.1500 ± 0.0137 |
| done_balanced_acc ↑ | 0.5000 | 0.5156 | 0.5000 | 0.5052 ± 0.0090 |
| planning_apples_per_episode ↑ | 0.5833 | 0.2917 | 0.4167 | 0.4306 ± 0.1463 |
| h_effective_rank ↑ | 5.8465 | 5.6336 | 5.9970 | 5.8257 ± 0.1826 |
| z_effective_rank ↑ | 4.4587 | 4.2497 | 4.7800 | 4.4961 ± 0.2671 |
| bridge_active ↑ | 1.0000 | 0.0000 | 0.0000 | 0.3333 ± 0.5774 |
| train_bridge_active_fraction ↑ | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |

### cnn_sigreg_sadl

| 指标 | seed 501 | seed 502 | seed 503 | 均值 ± std |
|---|---|---|---|---|
| pred_norm_mse ↓ | 2.5639 | 2.2927 | 3.1241 | 2.6602 ± 0.4240 |
| done_bce ↓ | 0.1607 | 0.1392 | 0.1453 | 0.1484 ± 0.0110 |
| done_balanced_acc ↑ | 0.5000 | 0.5156 | 0.5000 | 0.5052 ± 0.0090 |
| planning_apples_per_episode ↑ | 0.3333 | 0.2917 | 0.4583 | 0.3611 ± 0.0867 |
| h_effective_rank ↑ | 5.9465 | 5.6336 | 5.9974 | 5.8592 ± 0.1970 |
| z_effective_rank ↑ | 4.5572 | 4.2497 | 4.7804 | 4.5291 ± 0.2665 |
| bridge_active ↑ | 1.0000 | 0.0000 | 0.0000 | 0.3333 ± 0.5774 |
| train_bridge_active_fraction ↑ | 0.1550 | 0.0000 | 0.0250 | 0.0600 ± 0.0832 |

## 3. 描述性配对差（同 seed 配对，a − b；不做显著性检验）

### cnn_baseline_minus_cnn_sigreg（cnn_baseline − cnn_sigreg）

| 指标 | 逐 seed 差值 | 平均差值 | 正/负/总数 |
|---|---|---|---|
| pred_norm_mse | -0.2179, +0.0911, -0.0578 | -0.0615 | 1/2/3 |
| done_bce | -0.0098, +0.0067, +0.0018 | -0.0004 | 2/1/3 |
| done_acc | +0.0000, -0.0017, +0.0000 | -0.0006 | 0/1/3 |
| done_balanced_acc | +0.0000, -0.0156, +0.0000 | -0.0052 | 0/1/3 |
| planning_apples_per_episode | -0.2917, +0.0833, +0.1250 | -0.0278 | 2/1/3 |
| h_effective_rank | +0.1485, -0.0701, -0.0128 | +0.0219 | 1/2/3 |
| z_effective_rank | +0.1958, +0.0069, +0.0380 | +0.0802 | 3/0/3 |
| bridge_active | +0.0000, +0.0000, +0.0000 | +0.0000 | 0/0/3 |
| train_bridge_active_fraction | +0.0000, +0.0000, +0.0000 | +0.0000 | 0/0/3 |
| q | -0.0077, +0.0000, -0.0000 | -0.0026 | 1/2/3 |
| k | -0.0007, -0.0003, +0.0008 | -0.0001 | 1/2/3 |
| sadl_gap | -0.0573, +0.0000, +0.0000 | -0.0191 | 0/1/3 |

### cnn_sigreg_minus_cnn_sigreg_sadl（cnn_sigreg − cnn_sigreg_sadl）

| 指标 | 逐 seed 差值 | 平均差值 | 正/负/总数 |
|---|---|---|---|
| pred_norm_mse | +0.1667, +0.0000, -0.0003 | +0.0555 | 1/1/3 |
| done_bce | +0.0048, +0.0000, -0.0000 | +0.0016 | 1/1/3 |
| done_acc | +0.0000, +0.0000, +0.0000 | +0.0000 | 0/0/3 |
| done_balanced_acc | +0.0000, +0.0000, +0.0000 | +0.0000 | 0/0/3 |
| planning_apples_per_episode | +0.2500, +0.0000, -0.0417 | +0.0694 | 1/1/3 |
| h_effective_rank | -0.1001, +0.0000, -0.0003 | -0.0335 | 0/2/3 |
| z_effective_rank | -0.0986, +0.0000, -0.0004 | -0.0330 | 0/2/3 |
| bridge_active | +0.0000, +0.0000, +0.0000 | +0.0000 | 0/0/3 |
| train_bridge_active_fraction | -0.1550, +0.0000, -0.0250 | -0.0600 | 0/2/3 |
| q | +0.0323, +0.0000, -0.0000 | +0.0108 | 1/1/3 |
| k | +0.0004, +0.0000, -0.0000 | +0.0001 | 1/1/3 |
| sadl_gap | +0.3492, +0.0000, +0.0000 | +0.1164 | 1/0/3 |

### cnn_baseline_minus_cnn_sigreg_sadl（cnn_baseline − cnn_sigreg_sadl）

| 指标 | 逐 seed 差值 | 平均差值 | 正/负/总数 |
|---|---|---|---|
| pred_norm_mse | -0.0513, +0.0911, -0.0581 | -0.0061 | 1/2/3 |
| done_bce | -0.0050, +0.0067, +0.0018 | +0.0012 | 2/1/3 |
| done_acc | +0.0000, -0.0017, +0.0000 | -0.0006 | 0/1/3 |
| done_balanced_acc | +0.0000, -0.0156, +0.0000 | -0.0052 | 0/1/3 |
| planning_apples_per_episode | -0.0417, +0.0833, +0.0833 | +0.0417 | 2/1/3 |
| h_effective_rank | +0.0484, -0.0701, -0.0131 | -0.0116 | 1/2/3 |
| z_effective_rank | +0.0972, +0.0069, +0.0376 | +0.0472 | 3/0/3 |
| bridge_active | +0.0000, +0.0000, +0.0000 | +0.0000 | 0/0/3 |
| train_bridge_active_fraction | -0.1550, +0.0000, -0.0250 | -0.0600 | 0/2/3 |
| q | +0.0246, +0.0000, -0.0000 | +0.0082 | 2/1/3 |
| k | -0.0003, -0.0003, +0.0008 | +0.0001 | 1/2/3 |
| sadl_gap | +0.2918, +0.0000, +0.0000 | +0.0973 | 1/0/3 |

## 4. 阶段解读与局限

- **阶段 1（能否接入）**：9 次运行均完成训练 + held-out 评估 + CEM 规划；非有限数值路径数 = 0（若 >0 见 results.json `nonfinite_paths`）。
- **阶段 2（表示/预测/规划描述性对比）**：见第 1–3 节。CNN 模型参数（n_actions=4）为 477,318（测试里默认 n_actions=5 的构造口径为 477,606），MLP 默认架构（n_actions=4）为 219,333；本预实验仅 200 步 × batch 32，属于欠训练预算，所有运行的 `pred_norm_mse` 仍大于 1（最小 2.293，预测误差高于 copy-z_t 基线）；CEM 规划苹果数明显低于贪心参考（5.0）且接近或低于随机参考，各组差异混杂初始化、随机采样和低预算，不能外推为架构或正则化优劣。
- **SADL 实际激活情况**：`cnn_sigreg_sadl` 训练期桥激活步比例为 seed 501=0.155, seed 502=0.000, seed 503=0.025（n=3，steps=200）。桥未激活时 SADL 不产生损失/梯度，该预实验多数步处于 no-op，因此**不能据此评价 SADL 的效果**，只能确认接口、门控与无梯度退化行为正确。
- **一致性自检（no-op）**：seed 502 训练桥全程未激活，`cnn_sigreg_sadl` 与 `cnn_sigreg` 除训练 q/k 诊断字段外的 77 项指标差异数 = 0
- **阶段 3（结论边界）**：即使某组有效秩/桥激活更高，也不等于预测误差或规划表现更好；请分别看 `pred_norm_mse`、规划 `apples_per_episode` 与随机/贪心参考。本预实验不改变 Stage 1–3 关于 MLP 的既有结论。
- 规划参考：`random` 与 `greedy_reference` 在同一 24 局固定种子上评估；CEM 规划器只看到 `encode` + `pred`（严格视图，无奖励/特权信息）。

