# 正式实验报告：CNN JEPA-SADL → PPO 配对结果

## 预注册判定

| 问题 | 预注册判定代码 | 说明 |
|---|---|---|
| SADL 是否改善表征 H | `no_stable_improvement` — no_stable_improvement（未见稳定改善） | 要求 h_effective_rank 与 probe_h_mean_r2 均 5/5 同向且 p≤0.05 |
| SADL 是否改善世界模型预测 | `no_stable_improvement` — no_stable_improvement（未见稳定改善） | 要求 pred_norm_mse_ema 在 5/5 seeds 下降且 p≤0.05 |
| SADL 是否改善控制策略（frozen） | `no_stable_difference` — no_stable_difference（未见稳定差异） | 按 success_rate；全零则控制不可判定 |
| SADL 是否改善控制策略（finetune） | `no_stable_difference` — no_stable_difference（未见稳定差异） | 按 success_rate；全零则控制不可判定 |

## SADL 桥触发检查

- `sadl_on` runs：5 个；训练期 `bridge_active_fraction` 均值 = 0.8305；桥为 0 的 runs = 0。
- 预注册门槛（均值 ≥ 0.05 且不超过 2/5 个 seed 为 0）：**通过**。

## 阶段 1：关键 JEPA 指标（SADL on - off，n=5 配对 seeds）

| 指标 | off（mean ± std） | on（mean ± std） | 平均配对差值 | 改善/恶化/持平 | 单侧精确 p |
|---|---:|---:|---:|---:|---:|
| `h_effective_rank` | 5.467 ± 0.4234 | 5.733 ± 0.4209 | 0.2662 ± 0.04181 | 5/0/0 | 0.03125 |
| `h_top_eigen_share` | 0.3921 ± 0.0484 | 0.3841 ± 0.04321 | -0.007971 ± 0.00706 | 4/1/0 | 0.0625 |
| `probe_h_mean_r2` | 0.6857 ± 0.01833 | 0.6883 ± 0.02177 | 0.002635 ± 0.006643 | 4/1/0 | 0.21875 |
| `z_effective_rank` | 4.933 ± 0.3187 | 5.142 ± 0.3458 | 0.2093 ± 0.1066 | 5/0/0 | 0.03125 |
| `probe_z_mean_r2` | 0.5904 ± 0.007647 | 0.5832 ± 0.009546 | -0.007227 ± 0.009873 | 1/4/0 | 0.9375 |
| `pred_norm_mse_ema` | 0.6276 ± 0.02191 | 0.6335 ± 0.01518 | 0.005865 ± 0.01665 | 1/4/0 | 0.8125 |
| `pred_mse_ema_1step` | 0.1772 ± 0.0172 | 0.1821 ± 0.01471 | 0.004836 ± 0.003228 | 0/5/0 | 1 |
| `pred_norm_mse_online` | 0.798 ± 0.04684 | 0.7957 ± 0.04193 | -0.0023 ± 0.01814 | 1/4/0 | 0.5 |
| `online_ema_z_mse` | 0.02364 ± 0.005669 | 0.02146 ± 0.004587 | -0.002178 ± 0.001608 | 5/0/0 | 0.03125 |
| `reward_mse` | 0.1337 ± 0.01171 | 0.1357 ± 0.007571 | 0.002058 ± 0.008396 | 3/2/0 | 0.6875 |
| `done_bce` | 0.1224 ± 0.004544 | 0.1226 ± 0.00518 | 0.0002528 ± 0.003391 | 3/2/0 | 0.5625 |

## 阶段 2：PPO 控制迁移（成功率为 primary）

| Encoder 模式 | SADL | success_rate | apples_eaten | return | n seeds |
|---|---|---:|---:|---:|---:|
| scratch | - | 0.86 ± 0.06412 | 4.707 ± 0.1722 | 4.673 ± 0.1949 | 5 |
| frozen | sadl_off | 0.01333 ± 0.02981 | 1.36 ± 0.3662 | 0.4533 ± 0.4059 | 5 |
| frozen | sadl_on | 0 ± 0 | 1.553 ± 0.2631 | 0.6667 ± 0.2677 | 5 |
| finetune | sadl_off | 0.5933 ± 0.1278 | 3.7 ± 0.4784 | 3.487 ± 0.58 | 5 |
| finetune | sadl_on | 0.4467 ± 0.1924 | 3.347 ± 0.5274 | 2.993 ± 0.7977 | 5 |

### PPO 配对检验：sadl_on - sadl_off（success_rate）

| Encoder 模式 | off（mean ± std） | on（mean ± std） | 差值 | 改善/恶化/持平 | 单侧精确 p |
|---|---:|---:|---:|---:|---:|
| frozen | 0.01333 ± 0.02981 | 0 ± 0 | -0.01333 ± 0.02981 | 0/1/4 | 1 |
| finetune | 0.5933 ± 0.1278 | 0.4467 ± 0.1924 | -0.1467 ± 0.2567 | 2/3/0 | 0.84375 |

## 解释边界

- JEPA 配置：seeds=[701, 702, 703, 704, 705]，steps=400，batch=128，SIGReg=0.3；PPO steps=1000000，n_envs=32，rollout=256。
- 这是 5-seed 配对实验；最小单侧精确 p 为 0.03125。未作多重比较校正，p 值只用于协议中三个问题的有限一级检验。
- PPO 预算为 1,000,000 环境步（约 4.1× 参考 245,760 步）：scratch 与 finetune 已能形成可学习的策略成功率；frozen 若仍接近零，只说明冻结的预训练表示在该预算下不足，不能解释为 SADL 对策略无效。
- 预训练 JEPA 的预算（400 步 × batch 128）小于旧 MLP Stage-1 的600 步 × batch 128 × 10 seeds；结论只适用于本协议和本架构。
- 本报告由 `compute_formal_summary` 按 protocol 规则自动生成；完整逐 run 指标和训练历史见 `REPORT.md` / `results.json`。

---

# 分阶段 CNN-JEPA + SADL + PPO 实验汇总

## 训练边界

- **先独立预训练 JEPA**：在线 CNN Encoder 输出 `H`，Projector 输出 `Z`；Action-Conditioned Predictor 预测未来 latent，目标是 EMA Target Encoder 的 stop-grad 表征。
- **再独立训练 PPO**：策略只读取 Encoder 主干 `H`，不读取 JEPA Projector/Predictor，且不会把 PPO 梯度传回世界模型。
- **世界模型联合损失不含 PPO**：`ppo_in_world_model_loss = False`。
- **SADL 消融**：`sadl_off` 保持 SIGReg 需求项、关闭 SADL 桥；`sadl_on` 只增加 SADL 项，便于把差异归因于 SADL，而不是需求正则。
- **PPO 对照**：`scratch` 为从零训练的新 CNN Encoder；`frozen` 冻结预训练 Encoder 只训练 actor/critic；`finetune` 以独立 `encoder_lr` 同时微调 encoder 和策略头。

## 配置与种子

- seeds：`[701, 702, 703, 704, 705]`（共 5 个）
- JEPA：steps=400，batch=128，loss=mse，EMA target 为默认 0.99
- PPO：steps=1000000，n_envs=32，rollout=256，encoder_lr=0.0001

> 这是描述性汇总。少量种子（尤其是 smoke）只能验证流程和数值是否正常，不能据此声称统计显著或因果结论；正式结论请增加 seeds、数据与训练预算，并同时报告置信区间/配对检验。

## 阶段 1：表征与世界模型预测（独立 JEPA）

| JEPA 指标 | SADL off | SADL on | sadl_on - sadl_off |
|---|---:|---:|---:|
| `h_effective_rank` — H 有效秩（越高越不塌缩） | 5.467 ± 0.4234 | 5.733 ± 0.4209 | 0.2662 ± 0.04181 |
| `h_top_eigen_share` — H 第一特征值占比 | 0.3921 ± 0.0484 | 0.3841 ± 0.04321 | -0.007971 ± 0.00706 |
| `probe_h_mean_r2` — H 线性探针平均 R² | 0.6857 ± 0.01833 | 0.6883 ± 0.02177 | 0.002635 ± 0.006643 |
| `z_effective_rank` — Z 有效秩 | 4.933 ± 0.3187 | 5.142 ± 0.3458 | 0.2093 ± 0.1066 |
| `probe_z_mean_r2` — Z 线性探针平均 R² | 0.5904 ± 0.007647 | 0.5832 ± 0.009546 | -0.007227 ± 0.009873 |
| `pred_norm_mse_ema` — EMA 一步预测归一化 MSE（越低越好） | 0.6276 ± 0.02191 | 0.6335 ± 0.01518 | 0.005865 ± 0.01665 |
| `pred_mse_ema_1step` — EMA 一步预测 MSE | 0.1772 ± 0.0172 | 0.1821 ± 0.01471 | 0.004836 ± 0.003228 |
| `pred_norm_mse_online` — 在线 latent 一步预测归一化 MSE | 0.798 ± 0.04684 | 0.7957 ± 0.04193 | -0.0023 ± 0.01814 |
| `online_ema_z_mse` — 在线 Z 与 EMA Z 的 MSE | 0.02364 ± 0.005669 | 0.02146 ± 0.004587 | -0.002178 ± 0.001608 |
| `reward_mse` — reward 辅助头 MSE | 0.1337 ± 0.01171 | 0.1357 ± 0.007571 | 0.002058 ± 0.008396 |
| `done_bce` — done 辅助头 BCE | 0.1224 ± 0.004544 | 0.1226 ± 0.00518 | 0.0002528 ± 0.003391 |

- 训练期 `bridge_active_fraction`：sadl_off -，sadl_on 0.8305 ± 0.01857。

### JEPA 配对符号检验（单侧精确 p）

| 指标 | 期望方向 | 平均配对差值 | 改善/恶化/持平（seeds） | 单侧精确 p |
|---|---|---:|---:|---:|
| `h_effective_rank` | 越高越好 | 0.2662 ± 0.04181 | 5/0/0 | 0.03125 |
| `probe_h_mean_r2` | 越高越好 | 0.002635 ± 0.006643 | 4/1/0 | 0.21875 |
| `pred_norm_mse_ema` | 越低越好 | 0.005865 ± 0.01665 | 1/4/0 | 0.8125 |
| `pred_mse_ema_1step` | 越低越好 | 0.004836 ± 0.003228 | 0/5/0 | 1 |
| `online_ema_z_mse` | 越低越好 | -0.002178 ± 0.001608 | 5/0/0 | 0.03125 |
| `reward_mse` | 越低越好 | 0.002058 ± 0.008396 | 3/2/0 | 0.6875 |
| `done_bce` | 越低越好 | 0.0002528 ± 0.003391 | 3/2/0 | 0.5625 |

解读提示：`h_effective_rank`/`h_top_eigen_share` 与 `probe_h_mean_r2` 回答“表征是否更有用”；`pred_norm_mse_ema` 与辅助头回答“世界模型预测是否更好”。两者分开报告，避免用下游 PPO 结果反推表征原因。

## 阶段 2：最终控制策略（独立 PPO）

| Encoder 模式 | SADL | success_rate | apples_eaten | return | length | seeds |
|---|---|---:|---:|---:|---:|---:|
| scratch | - | 0.86 ± 0.06412 | 4.707 ± 0.1722 | 4.673 ± 0.1949 | 46.03 ± 7.952 | 5 |
| frozen | sadl_off | 0.01333 ± 0.02981 | 1.36 ± 0.3662 | 0.4533 ± 0.4059 | 21.23 ± 4.264 | 5 |
| frozen | sadl_on | 0 ± 0 | 1.553 ± 0.2631 | 0.6667 ± 0.2677 | 26.8 ± 2.571 | 5 |
| finetune | sadl_off | 0.5933 ± 0.1278 | 3.7 ± 0.4784 | 3.487 ± 0.58 | 54.59 ± 10.36 | 5 |
| finetune | sadl_on | 0.4467 ± 0.1924 | 3.347 ± 0.5274 | 2.993 ± 0.7977 | 49.26 ± 13.04 | 5 |

### PPO 配对差值：`sadl_on - sadl_off`

| Encoder 模式 | success_rate | apples_eaten | return |
|---|---:|---:|---:|
| frozen | -0.01333 ± 0.02981 | 0.1933 ± 0.2891 | 0.2133 ± 0.3371 |
| finetune | -0.1467 ± 0.2567 | -0.3533 ± 0.7418 | -0.4933 ± 1.087 |

### PPO 配对符号检验（单侧精确 p）

| Encoder 模式 | 指标 | 平均配对差值 | 改善/恶化/持平（seeds） | 单侧精确 p |
|---|---|---:|---:|---:|
| frozen | `success_rate` | -0.01333 ± 0.02981 | 0/1/4 | 1 |
| frozen | `apples_eaten` | 0.1933 ± 0.2891 | 4/1/0 | 0.125 |
| frozen | `return` | 0.2133 ± 0.3371 | 4/1/0 | 0.125 |
| finetune | `success_rate` | -0.1467 ± 0.2567 | 2/3/0 | 0.84375 |
| finetune | `apples_eaten` | -0.3533 ± 0.7418 | 2/3/0 | 0.84375 |
| finetune | `return` | -0.4933 ± 1.087 | 2/3/0 | 0.8125 |

## 如何回答研究问题

1. **SADL 改善表征？** 看阶段 1 的 H 有效秩、第一特征值占比与 H 线性探针是否在配对种子上改善。
2. **SADL 改善世界模型预测？** 看阶段 1 的 `pred_norm_mse_ema` / `pred_mse_ema_1step` 和 reward/done 辅助指标；与表征指标相互独立。
3. **SADL 改善最终控制策略？** 看阶段 2 `frozen` 与 `finetune` 的配对差值及 scratch 对照。若只有 `finetune` 改善，说明策略训练能够利用该表征；若 `frozen` 也改善，则更接近“更好的现成表征直接迁移”。

## 产物

- `results.json`：完整机器可读结果（JEPA 指标、PPO 指标、配置与协议边界）。
- `jepa/<arm>/seed_<seed>/model.npz`：在线 JEPA 模型 checkpoint。
- `ppo/<mode>/<arm>/seed_<seed>/run.json`：PPO 训练/评估历史。
- `REPORT.md`：本报告。
