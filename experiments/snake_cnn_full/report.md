# Snake CNN Action-Conditioned JEPA 完整预算实验报告

> **性质说明**：本报告是探索性完整预算对照实验（非预注册），3 个 arm × 3 个 seed，steps=1200，batch=64，lr=0.001，warmup=120，schedule=cosine，rollout_steps=0。

## 0. 配置与可复现信息

- 生成时间 (UTC): 2026-12-30T09:18:21.664353+00:00
- git HEAD: `fa6da6229163db5d4dd949c58c7dfadb4b4cbed4`（工作区含未提交改动；以下文件 sha256 见 `results.json`）
- 环境: Python 3.12.10, NumPy 2.4.6, Windows-10-10.0.19045-SP0
- 训练配置: `{"action_dim": 32, "architecture": "cnn", "batch": 64, "capacity": "default", "dec_weight": 0.25, "done_weight": 0.5, "encoder_dim": 128, "jepa_loss": "mse", "lr": 0.001, "lr_schedule": "cosine", "lr_warmup": 120, "n_actions": 4, "pred_hidden": 256, "pred_residual": true, "pred_target": "ema", "reward_weight": 2.0, "rollout_steps": 0, "rollout_weight": 1.0, "smooth_l1_beta": 1.0, "steps": 1200, "variance_weight": 1.0}`
- 数据配置: `{"eval_ep_len": 32, "eval_episodes": 32, "eval_seed": 54321, "greedy_prob": 0.8, "grid": 8, "n_apples": 5, "train_ep_len": 32, "train_episodes": 128, "train_seed": 12345}`；PRED_SAMPLES=1024, PRED_SEED=777；VALUE_CONFIG `{"batch": 128, "hidden": 64, "lr": 0.001, "max_rollout": 5, "n_imagined": 4000, "seed": 0, "sigma": 8.0, "steps": 1500}`；PLAN_CONFIG `{"ep_len": 32, "gamma": 1.0, "horizon": 4, "n_elite": 16, "n_episodes": 24, "n_iters": 3, "n_samples": 64, "plan_seed": 9000}`
- 参数分布（CNN, n_actions=4）: enc=120544, pred=140320, reward=17153, done=17153, dec=148608, pellet=16770, agenth=16770, total=477318
- 数据集统计: `{"heldout": {"death_self_rate": 0.09375, "death_transitions": 16, "death_wall_rate": 0.40625, "eat_transitions": 128, "ep_len": 32, "episodes": 32, "max_length": 30, "mean_apples_eaten": 4.0, "mean_length": 18.53125, "min_length": 9, "padded_transitions": 431, "success_rate": 0.5, "valid_fraction": 0.5791015625, "valid_transitions": 593}, "train": {"death_self_rate": 0.0546875, "death_transitions": 58, "death_wall_rate": 0.3984375, "eat_transitions": 504, "ep_len": 32, "episodes": 128, "max_length": 32, "mean_apples_eaten": 3.9375, "mean_length": 17.0625, "min_length": 4, "padded_transitions": 1912, "success_rate": 0.53125, "valid_fraction": 0.533203125, "valid_transitions": 2184}}`

## 1. 结果汇总（均值 ± 样本标准差，n=3 seeds）

方向符号：↑ 越大越好，↓ 越小越好；无符号项仅作描述。

注：`cnn_baseline` 与 `cnn_sigreg` 不启用 SADL 模块，训练日志中的 `q`/`k`/`bridge_active`/`sadl*` 诊断字段不会被计算，按 frozen `history_summary` 约定显示为 0；评估期诊断由 frozen 诊断在所有 arm 上单独计算。

### 训练过程（最后一步 / 1200 步统计，batch=64）

| 指标 | cnn_baseline (mean ± std) | cnn_sigreg (mean ± std) | cnn_sigreg_sadl (mean ± std) |
|---|---|---|---|
| 训练总损失 ↓ (`train_loss_final`) | 0.3140 ± 0.0256 | 0.3126 ± 0.0099 | 0.3170 ± 0.0100 |
| JEPA 预测 MSE ↓ (`train_pred_final`) | 0.1098 ± 0.0214 | 0.1049 ± 0.0119 | 0.1058 ± 0.0134 |
| 奖励头损失 ↓ (`train_rew_final`) | 0.0256 ± 0.0079 | 0.0255 ± 0.0086 | 0.0262 ± 0.0053 |
| 解码重建损失 ↓ (`train_dec_final`) | 0.0549 ± 0.0014 | 0.0550 ± 0.0019 | 0.0543 ± 0.0020 |
| SIGReg 损失 ↓ (`train_sig_final`) | 0.0000 ± 0.0000 | 0.2319 ± 0.0227 | 0.2319 ± 0.0272 |
| SADL 供给损失 ↓ (`train_sadl_loss_final`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.8667 ± 0.0954 |
| 训练桥激活比例 ↑ (`train_bridge_active_fraction`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.8850 ± 0.0224 |
| 激活时激发供给占比 ↑ (`train_uses_excitation_given_active`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| 训练末 q ↑ (`train_q_final`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.4409 ± 0.0033 |
| 训练末 k ↑ (`train_k_final`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.1741 ± 0.0075 |
| 训练末 k_exc ↑ (`train_k_exc_final`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.1741 ± 0.0075 |
| 训练末 k_tr ↑ (`train_k_tr_final`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.8340 ± 0.0152 |
| 训练最大 sadl_gap ↓ (`train_sadl_gap_max`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.1322 ± 0.1234 |
| done 头 BCE ↓ (`train_done_final`) | 0.1405 ± 0.0219 | 0.1444 ± 0.0109 | 0.1308 ± 0.0092 |
| done 头训练准确率 ↑ (`train_done_acc_final`) | 0.9583 ± 0.0090 | 0.9635 ± 0.0090 | 0.9635 ± 0.0090 |

### 表示几何（held-out 访问态）与 SADL 评估诊断

| 指标 | cnn_baseline (mean ± std) | cnn_sigreg (mean ± std) | cnn_sigreg_sadl (mean ± std) |
|---|---|---|---|
| H 有效秩 ↑ (`h_effective_rank`) | 5.8053 ± 0.4577 | 6.0305 ± 0.0313 | 6.5289 ± 0.1860 |
| Z 有效秩 ↑ (`z_effective_rank`) | 4.6006 ± 0.4547 | 4.6790 ± 0.3624 | 4.9087 ± 0.2818 |
| H 第一特征值占比 ↓ (`h_top_eigen_share`) | 0.4302 ± 0.0664 | 0.3958 ± 0.0543 | 0.3835 ± 0.0434 |
| Z 第一特征值占比 ↓ (`z_top_eigen_share`) | 0.5114 ± 0.0600 | 0.4940 ± 0.0665 | 0.4915 ± 0.0466 |
| H 中心化能量占比 ↑ (`h_centered_energy_fraction`) | 0.1156 ± 0.0266 | 0.1254 ± 0.0328 | 0.2222 ± 0.0420 |
| Z 中心化能量占比 ↑ (`z_centered_energy_fraction`) | 0.7954 ± 0.0141 | 0.8087 ± 0.0105 | 0.8152 ± 0.0098 |
| H 维度标准差均值 (`h_std_mean`) | 0.3148 ± 0.0435 | 0.3298 ± 0.0501 | 0.4419 ± 0.0476 |
| Z 维度标准差均值 (`z_std_mean`) | 0.9184 ± 0.0046 | 0.9230 ± 0.0030 | 0.9262 ± 0.0023 |
| 评估 q_reg ↑ (`q_reg`) | 0.6296 ± 0.0336 | 0.7588 ± 0.0068 | 0.7613 ± 0.0096 |
| 评估 q_exc ↑ (`q_exc`) | 0.1595 ± 0.0075 | 0.1633 ± 0.0046 | 0.1743 ± 0.0039 |
| 评估 q ↑ (`q`) | 0.3167 ± 0.0119 | 0.3520 ± 0.0037 | 0.3643 ± 0.0035 |
| 评估 k_exc ↑ (`k_exc`) | 0.0791 ± 0.0087 | 0.0830 ± 0.0100 | 0.1146 ± 0.0072 |
| 评估 k_tr ↑ (`k_tr`) | 0.3701 ± 0.0116 | 0.3773 ± 0.0078 | 0.3833 ± 0.0062 |
| 评估 k ↑ (`k`) | 0.0791 ± 0.0087 | 0.0830 ± 0.0100 | 0.1146 ± 0.0072 |
| 评估桥激活(0/1) ↑ (`bridge_active`) | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| 评估 sadl_gap ↓ (`sadl_gap`) | 1.3912 ± 0.0773 | 1.4499 ± 0.1150 | 1.1576 ± 0.0569 |
| 评估 SADL 损失 ↓ (`sadl_loss`) | 1.9395 ± 0.2158 | 2.1111 ± 0.3406 | 1.3421 ± 0.1331 |

### 线性探针 R²（H）

| 指标 | cnn_baseline (mean ± std) | cnn_sigreg (mean ± std) | cnn_sigreg_sadl (mean ± std) |
|---|---|---|---|
| 头行 ↑ (`probe_h_head_row_r2`) | 0.6659 ± 0.0187 | 0.6695 ± 0.0349 | 0.6565 ± 0.0192 |
| 头列 ↑ (`probe_h_head_col_r2`) | 0.6731 ± 0.0156 | 0.6725 ± 0.0123 | 0.6619 ± 0.0183 |
| 方向 ↑ (`probe_h_direction_r2`) | 0.7918 ± 0.0130 | 0.7839 ± 0.0100 | 0.7806 ± 0.0135 |
| 长度 ↑ (`probe_h_length_r2`) | 0.9615 ± 0.0058 | 0.9563 ± 0.0084 | 0.9666 ± 0.0064 |
| 最近苹果行 ↑ (`probe_h_nearest_apple_row_r2`) | 0.4619 ± 0.0047 | 0.4612 ± 0.0113 | 0.4564 ± 0.0143 |
| 最近苹果列 ↑ (`probe_h_nearest_apple_col_r2`) | 0.4652 ± 0.0398 | 0.4683 ± 0.0169 | 0.4602 ± 0.0262 |
| 剩余苹果数 ↑ (`probe_h_apples_left_r2`) | 0.9615 ± 0.0058 | 0.9563 ± 0.0084 | 0.9666 ± 0.0064 |

### 线性探针 R²（Z）

| 指标 | cnn_baseline (mean ± std) | cnn_sigreg (mean ± std) | cnn_sigreg_sadl (mean ± std) |
|---|---|---|---|
| 头行 ↑ (`probe_z_head_row_r2`) | 0.5814 ± 0.0131 | 0.5758 ± 0.0210 | 0.5530 ± 0.0221 |
| 头列 ↑ (`probe_z_head_col_r2`) | 0.5832 ± 0.0052 | 0.5695 ± 0.0130 | 0.5655 ± 0.0520 |
| 方向 ↑ (`probe_z_direction_r2`) | 0.6200 ± 0.0271 | 0.5941 ± 0.0241 | 0.5978 ± 0.0213 |
| 长度 ↑ (`probe_z_length_r2`) | 0.8872 ± 0.0106 | 0.8806 ± 0.0273 | 0.8762 ± 0.0319 |
| 最近苹果行 ↑ (`probe_z_nearest_apple_row_r2`) | 0.3961 ± 0.0422 | 0.3893 ± 0.0221 | 0.3750 ± 0.0189 |
| 最近苹果列 ↑ (`probe_z_nearest_apple_col_r2`) | 0.4099 ± 0.0187 | 0.3878 ± 0.0477 | 0.3841 ± 0.0243 |
| 剩余苹果数 ↑ (`probe_z_apples_left_r2`) | 0.8872 ± 0.0106 | 0.8806 ± 0.0273 | 0.8762 ± 0.0319 |

### 预测与辅助头（held-out）

| 指标 | cnn_baseline (mean ± std) | cnn_sigreg (mean ± std) | cnn_sigreg_sadl (mean ± std) |
|---|---|---|---|
| 归一化预测误差 pred_mse/copy_mse ↓ (`pred_norm_mse`) | 0.5726 ± 0.0160 | 0.5757 ± 0.0182 | 0.5788 ± 0.0222 |
| 1 步预测 MSE ↓ (`pred_mse_1step`) | 0.1779 ± 0.0134 | 0.1671 ± 0.0099 | 0.1729 ± 0.0027 |
| copy 基线 MSE ↓ (`copy_latent_mse_1step`) | 0.3112 ± 0.0319 | 0.2907 ± 0.0246 | 0.2991 ± 0.0164 |
| 苹果位置误差(px) ↓ (`pellet_err_px`) | 9.5920 ± 0.3886 | 9.5667 ± 0.2568 | 9.6264 ± 0.2188 |
| 头位置误差(px) ↓ (`agent_err_px`) | 7.1478 ± 0.2193 | 7.2334 ± 0.2686 | 7.1703 ± 0.1121 |
| 奖励头 MSE ↓ (`reward_mse`) | 0.1149 ± 0.0032 | 0.1172 ± 0.0064 | 0.1165 ± 0.0020 |
| 奖励头相关 ↑ (`reward_corr`) | 0.6366 ± 0.0097 | 0.6300 ± 0.0192 | 0.6304 ± 0.0020 |
| 动作可解释潜变量方差比例 ↑ (`action_explained_latent_variance_fraction`) | 0.1293 ± 0.0085 | 0.1241 ± 0.0127 | 0.1261 ± 0.0112 |
| 预测器动作/状态方差比 ↑ (`predictor_action_to_state_variance_ratio`) | 0.1064 ± 0.0244 | 0.0962 ± 0.0195 | 0.0999 ± 0.0097 |
| done 头 BCE ↓ (`done_bce`) | 0.1314 ± 0.0047 | 0.1268 ± 0.0048 | 0.1257 ± 0.0054 |
| done 头准确率 ↑ (`done_acc`) | 0.9691 ± 0.0035 | 0.9719 ± 0.0010 | 0.9719 ± 0.0035 |
| done 头平衡准确率 ↑ (`done_balanced_acc`) | 0.7430 ± 0.0236 | 0.7641 ± 0.0295 | 0.7641 ± 0.0153 |
| done 头正类召回 ↑ (`done_recall`) | 0.4896 ± 0.0477 | 0.5312 ± 0.0625 | 0.5312 ± 0.0312 |
| done 头负类特异度 ↑ (`done_specificity`) | 0.9964 ± 0.0031 | 0.9970 ± 0.0037 | 0.9970 ± 0.0037 |
| 终局转移占比 (`done_positive_rate`) | 0.0540 ± 0.0000 | 0.0540 ± 0.0000 | 0.0540 ± 0.0000 |

### 价值头与规划（held-out / 24 局固定种子）

| 指标 | cnn_baseline (mean ± std) | cnn_sigreg (mean ± std) | cnn_sigreg_sadl (mean ± std) |
|---|---|---|---|
| LatentValue 末步训练 MSE ↓ (`value_final_mse`) | 0.0488 ± 0.0060 | 0.0454 ± 0.0024 | 0.0463 ± 0.0065 |
| V(z_t) 与真实 nearness 相关 ↑ (`value_real_corr`) | 0.6977 ± 0.0086 | 0.7068 ± 0.0036 | 0.6918 ± 0.0077 |
| V(pred(z_t,a)) 与下一步 nearness 相关 ↑ (`value_imag1_corr`) | 0.4582 ± 0.0780 | 0.5162 ± 0.0059 | 0.4850 ± 0.0124 |
| CEM 规划 每局苹果数 ↑ (`planning_apples_per_episode`) | 0.4028 ± 0.1684 | 0.6111 ± 0.0636 | 0.4306 ± 0.1273 |
| CEM 规划 成功率 ↑ (`planning_success_rate`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| CEM 规划 死亡率 ↓ (`planning_death_rate`) | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9861 ± 0.0241 |
| CEM 规划 平均步数 (`planning_mean_steps`) | 7.2083 ± 0.8780 | 7.9722 ± 0.3758 | 7.3889 ± 1.5048 |
| 随机策略 每局苹果数 ↑ (`random_apples_per_episode`) | 0.6667 ± 0.0000 | 0.6667 ± 0.0000 | 0.6667 ± 0.0000 |
| 随机策略 成功率 ↑ (`random_success_rate`) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| 随机策略 死亡率 ↓ (`random_death_rate`) | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| 贪心参考 每局苹果数 ↑ (`greedy_apples_per_episode`) | 5.0000 ± 0.0000 | 5.0000 ± 0.0000 | 5.0000 ± 0.0000 |
| 贪心参考 成功率 ↑ (`greedy_success_rate`) | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

## 2. 逐种子数值（关键指标）

### cnn_baseline

| 指标 | seed 601 | seed 602 | seed 603 | 均值 ± std |
|---|---|---|---|---|
| pred_norm_mse ↓ | 0.5776 | 0.5547 | 0.5855 | 0.5726 ± 0.0160 |
| pred_mse_1step ↓ | 0.1678 | 0.1930 | 0.1728 | 0.1779 ± 0.0134 |
| copy_latent_mse_1step ↓ | 0.2905 | 0.3480 | 0.2952 | 0.3112 ± 0.0319 |
| done_bce ↓ | 0.1260 | 0.1339 | 0.1345 | 0.1314 ± 0.0047 |
| done_balanced_acc ↑ | 0.7179 | 0.7647 | 0.7464 | 0.7430 ± 0.0236 |
| done_recall ↑ | 0.4375 | 0.5312 | 0.5000 | 0.4896 ± 0.0477 |
| planning_apples_per_episode ↑ | 0.2500 | 0.3750 | 0.5833 | 0.4028 ± 0.1684 |
| planning_success_rate ↑ | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| planning_death_rate ↓ | 1.0000 | 1.0000 | 1.0000 | 1.0000 ± 0.0000 |
| h_effective_rank ↑ | 5.7404 | 5.3834 | 6.2920 | 5.8053 ± 0.4577 |
| z_effective_rank ↑ | 4.1175 | 4.6641 | 5.0202 | 4.6006 ± 0.4547 |
| bridge_active ↑ | 1.0000 | 1.0000 | 1.0000 | 1.0000 ± 0.0000 |
| train_bridge_active_fraction ↑ | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |

### cnn_sigreg

| 指标 | seed 601 | seed 602 | seed 603 | 均值 ± std |
|---|---|---|---|---|
| pred_norm_mse ↓ | 0.5880 | 0.5548 | 0.5843 | 0.5757 ± 0.0182 |
| pred_mse_1step ↓ | 0.1558 | 0.1742 | 0.1712 | 0.1671 ± 0.0099 |
| copy_latent_mse_1step ↓ | 0.2650 | 0.3140 | 0.2930 | 0.2907 ± 0.0246 |
| done_bce ↓ | 0.1214 | 0.1305 | 0.1287 | 0.1268 ± 0.0048 |
| done_balanced_acc ↑ | 0.7344 | 0.7647 | 0.7933 | 0.7641 ± 0.0295 |
| done_recall ↑ | 0.4688 | 0.5312 | 0.5938 | 0.5312 ± 0.0625 |
| planning_apples_per_episode ↑ | 0.6667 | 0.5417 | 0.6250 | 0.6111 ± 0.0636 |
| planning_success_rate ↑ | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| planning_death_rate ↓ | 1.0000 | 1.0000 | 1.0000 | 1.0000 ± 0.0000 |
| h_effective_rank ↑ | 5.9999 | 6.0293 | 6.0624 | 6.0305 ± 0.0313 |
| z_effective_rank ↑ | 4.2936 | 5.0128 | 4.7304 | 4.6790 ± 0.3624 |
| bridge_active ↑ | 1.0000 | 1.0000 | 1.0000 | 1.0000 ± 0.0000 |
| train_bridge_active_fraction ↑ | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |

### cnn_sigreg_sadl

| 指标 | seed 601 | seed 602 | seed 603 | 均值 ± std |
|---|---|---|---|---|
| pred_norm_mse ↓ | 0.5940 | 0.5534 | 0.5891 | 0.5788 ± 0.0222 |
| pred_mse_1step ↓ | 0.1709 | 0.1759 | 0.1718 | 0.1729 ± 0.0027 |
| copy_latent_mse_1step ↓ | 0.2878 | 0.3179 | 0.2917 | 0.2991 ± 0.0164 |
| done_bce ↓ | 0.1204 | 0.1256 | 0.1311 | 0.1257 ± 0.0054 |
| done_balanced_acc ↑ | 0.7500 | 0.7804 | 0.7621 | 0.7641 ± 0.0153 |
| done_recall ↑ | 0.5000 | 0.5625 | 0.5312 | 0.5312 ± 0.0312 |
| planning_apples_per_episode ↑ | 0.5417 | 0.4583 | 0.2917 | 0.4306 ± 0.1273 |
| planning_success_rate ↑ | 0.0000 | 0.0000 | 0.0000 | 0.0000 ± 0.0000 |
| planning_death_rate ↓ | 0.9583 | 1.0000 | 1.0000 | 0.9861 ± 0.0241 |
| h_effective_rank ↑ | 6.7227 | 6.3518 | 6.5122 | 6.5289 ± 0.1860 |
| z_effective_rank ↑ | 4.5889 | 5.1204 | 5.0168 | 4.9087 ± 0.2818 |
| bridge_active ↑ | 1.0000 | 1.0000 | 1.0000 | 1.0000 ± 0.0000 |
| train_bridge_active_fraction ↑ | 0.9092 | 0.8808 | 0.8650 | 0.8850 ± 0.0224 |

## 3. 描述性配对差（同 seed 配对，a − b；不做显著性检验）

### cnn_baseline_minus_cnn_sigreg（cnn_baseline − cnn_sigreg）

| 指标 | 逐 seed 差值 | 平均差值 | 正/负/总数 |
|---|---|---|---|
| pred_norm_mse | -0.0104, -0.0002, +0.0012 | -0.0031 | 1/2/3 |
| pred_mse_1step | +0.0120, +0.0188, +0.0016 | +0.0108 | 3/0/3 |
| copy_latent_mse_1step | +0.0255, +0.0340, +0.0021 | +0.0205 | 3/0/3 |
| done_bce | +0.0046, +0.0034, +0.0058 | +0.0046 | 3/0/3 |
| done_acc | -0.0034, +0.0000, -0.0051 | -0.0028 | 0/2/3 |
| done_balanced_acc | -0.0165, +0.0000, -0.0469 | -0.0211 | 0/2/3 |
| done_recall | -0.0312, +0.0000, -0.0938 | -0.0417 | 0/2/3 |
| planning_apples_per_episode | -0.4167, -0.1667, -0.0417 | -0.2083 | 0/3/3 |
| planning_success_rate | +0.0000, +0.0000, +0.0000 | +0.0000 | 0/0/3 |
| h_effective_rank | -0.2595, -0.6459, +0.2297 | -0.2252 | 1/2/3 |
| z_effective_rank | -0.1762, -0.3488, +0.2897 | -0.0784 | 1/2/3 |
| bridge_active | +0.0000, +0.0000, +0.0000 | +0.0000 | 0/0/3 |
| train_bridge_active_fraction | +0.0000, +0.0000, +0.0000 | +0.0000 | 0/0/3 |
| q | -0.0447, -0.0317, -0.0293 | -0.0352 | 0/3/3 |
| k | -0.0019, -0.0070, -0.0028 | -0.0039 | 0/3/3 |
| sadl_gap | -0.1107, -0.0110, -0.0543 | -0.0587 | 0/3/3 |

### cnn_sigreg_minus_cnn_sigreg_sadl（cnn_sigreg − cnn_sigreg_sadl）

| 指标 | 逐 seed 差值 | 平均差值 | 正/负/总数 |
|---|---|---|---|
| pred_norm_mse | -0.0059, +0.0015, -0.0048 | -0.0031 | 1/2/3 |
| pred_mse_1step | -0.0151, -0.0017, -0.0006 | -0.0058 | 0/3/3 |
| copy_latent_mse_1step | -0.0228, -0.0039, +0.0014 | -0.0084 | 1/2/3 |
| done_bce | +0.0010, +0.0048, -0.0024 | +0.0011 | 2/1/3 |
| done_acc | -0.0017, -0.0017, +0.0034 | -0.0000 | 1/2/3 |
| done_balanced_acc | -0.0156, -0.0156, +0.0312 | +0.0000 | 1/2/3 |
| done_recall | -0.0312, -0.0312, +0.0625 | +0.0000 | 1/2/3 |
| planning_apples_per_episode | +0.1250, +0.0833, +0.3333 | +0.1806 | 3/0/3 |
| planning_success_rate | +0.0000, +0.0000, +0.0000 | +0.0000 | 0/0/3 |
| h_effective_rank | -0.7228, -0.3224, -0.4499 | -0.4984 | 0/3/3 |
| z_effective_rank | -0.2953, -0.1076, -0.2864 | -0.2297 | 0/3/3 |
| bridge_active | +0.0000, +0.0000, +0.0000 | +0.0000 | 0/0/3 |
| train_bridge_active_fraction | -0.9092, -0.8808, -0.8650 | -0.8850 | 0/3/3 |
| q | -0.0148, -0.0070, -0.0150 | -0.0123 | 0/3/3 |
| k | -0.0354, -0.0281, -0.0314 | -0.0316 | 0/3/3 |
| sadl_gap | +0.3605, +0.2579, +0.2587 | +0.2924 | 3/0/3 |

### cnn_baseline_minus_cnn_sigreg_sadl（cnn_baseline − cnn_sigreg_sadl）

| 指标 | 逐 seed 差值 | 平均差值 | 正/负/总数 |
|---|---|---|---|
| pred_norm_mse | -0.0164, +0.0013, -0.0036 | -0.0062 | 1/2/3 |
| pred_mse_1step | -0.0031, +0.0171, +0.0010 | +0.0050 | 2/1/3 |
| copy_latent_mse_1step | +0.0027, +0.0301, +0.0035 | +0.0121 | 3/0/3 |
| done_bce | +0.0056, +0.0083, +0.0034 | +0.0057 | 3/0/3 |
| done_acc | -0.0051, -0.0017, -0.0017 | -0.0028 | 0/3/3 |
| done_balanced_acc | -0.0321, -0.0156, -0.0156 | -0.0211 | 0/3/3 |
| done_recall | -0.0625, -0.0312, -0.0312 | -0.0417 | 0/3/3 |
| planning_apples_per_episode | -0.2917, -0.0833, +0.2917 | -0.0278 | 1/2/3 |
| planning_success_rate | +0.0000, +0.0000, +0.0000 | +0.0000 | 0/0/3 |
| h_effective_rank | -0.9823, -0.9683, -0.2202 | -0.7236 | 0/3/3 |
| z_effective_rank | -0.4714, -0.4563, +0.0033 | -0.3081 | 1/2/3 |
| bridge_active | +0.0000, +0.0000, +0.0000 | +0.0000 | 0/0/3 |
| train_bridge_active_fraction | -0.9092, -0.8808, -0.8650 | -0.8850 | 0/3/3 |
| q | -0.0595, -0.0387, -0.0443 | -0.0475 | 0/3/3 |
| k | -0.0373, -0.0350, -0.0343 | -0.0355 | 0/3/3 |
| sadl_gap | +0.2497, +0.2469, +0.2044 | +0.2337 | 3/0/3 |

## 4. 阶段解读与局限

- **阶段 1（能否接入）**：9 次运行均完成训练 + held-out 评估 + CEM 规划；非有限数值路径数 = 0（若 >0 见 results.json `nonfinite_paths`）。
- **阶段 2（预测/表征/规划）**：`pred_norm_mse`（↓）均值/范围 = 0.5757（min 0.5534, max 0.5940）；9/9 次运行的 `pred_norm_mse < 1`（预测器优于 copy z_t 基线）。
- **规划**：CEM 规划每局苹果数 ↑ 均值 = 0.4815，随机参考 = 0.6667，贪心参考 = 5.0000。
- **结论边界**：表示几何/有效秩/桥激活更高不等于预测误差或规划更好；请分别看 `pred_norm_mse`、`done_balanced_acc`、规划 `apples_per_episode` 与随机/贪心参考。本实验不改变既有 MLP 预注册结论。
- 规划参考：`random` 与 `greedy_reference` 在同一 24 局固定种子上评估；CEM 规划器只看到 `encode` + `pred`（严格视图，无奖励/特权信息）。

## 5. 完整预算收敛诊断（seed 501，不属于正式批）

为确认不是“跑满步数但仍欠训练”，用 seed 501 记录了 held-out 学习曲线
（`diag_b64_1200.json`，同一 `batch=64, steps=1200, lr=1e-3, warmup=120,
cosine` 配方）：

| step | pred_norm_mse ↓ | done_balanced_acc ↑ | H 有效秩 ↑ | Z 有效秩 ↑ | 训练 pred loss ↓ |
|---:|---:|---:|---:|---:|---:|
| 200 | 2.1934 | 0.6406 | 4.86 | 3.51 | 0.0846 |
| 400 | 0.9286 | 0.7473 | 5.32 | 4.29 | 0.1443 |
| 600 | 0.6993 | 0.6406 | 5.92 | 4.67 | 0.1662 |
| 900 | 0.5971 | 0.6094 | 6.31 | 5.04 | 0.1468 |
| 1200 | 0.5506 | 0.7482 | 6.55 | 5.24 | 0.1029 |

该诊断 step 1200 时在线编码器与 EMA 目标的 Z MSE 为 0.0016（step 200 时
0.2366），说明 EMA target 已追上在线编码器，收敛并非仅训练损失下降。
对照：`batch=128, steps=600, lr=3e-4 constant` 的诊断在 step 200 为
`pred_norm_mse=2.3118`（随后停止，明显落后）；`batch=128, steps=600,
lr=1e-3, warmup=60, cosine` 在 step 600 为 `pred_norm_mse=0.6685`、
`done_balanced_acc=0.6875`（`diag_lr1e-3_cos.json`）。正式批选用的
`batch=64, steps=1200` 总样本预算仍为 `64×1200 = 76,800`，与 Stage 1
完整预算 `128×600` 相同，未缩减总样本预算。

关键对比：pilot 缩减预算（200 步 × batch 32）的 `pred_norm_mse` 为
2.29–3.12、done 平衡准确率约 0.50；完整预算后 `pred_norm_mse` 全部为
0.55–0.59、done 平衡准确率 0.74–0.76，预测器已明确优于 copy z_t 基线。
但 **CEM 规划（每局苹果数 ↑）仍低于随机参考**（各臂均值 0.40–0.61 vs
随机 0.667），不能把预测误差改善冒充下游规划收益。

