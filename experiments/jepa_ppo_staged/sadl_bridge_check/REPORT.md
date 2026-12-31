# 分阶段 CNN-JEPA + SADL + PPO 实验汇总

## 训练边界

- **先独立预训练 JEPA**：在线 CNN Encoder 输出 `H`，Projector 输出 `Z`；Action-Conditioned Predictor 预测未来 latent，目标是 EMA Target Encoder 的 stop-grad 表征。
- **再独立训练 PPO**：策略只读取 Encoder 主干 `H`，不读取 JEPA Projector/Predictor，且不会把 PPO 梯度传回世界模型。
- **世界模型联合损失不含 PPO**：`ppo_in_world_model_loss = False`。
- **SADL 消融**：`sadl_off` 保持 SIGReg 需求项、关闭 SADL 桥；`sadl_on` 只增加 SADL 项，便于把差异归因于 SADL，而不是需求正则。
- **PPO 对照**：`scratch` 为从零训练的新 CNN Encoder；`frozen` 冻结预训练 Encoder 只训练 actor/critic；`finetune` 以独立 `encoder_lr` 同时微调 encoder 和策略头。

## 配置与种子

- seeds：`[0]`（共 1 个）
- JEPA：steps=96，batch=16，loss=mse，EMA target 为默认 0.99
- PPO：steps=64，n_envs=4，rollout=8，encoder_lr=0.0001

> 这是描述性汇总。少量种子（尤其是 smoke）只能验证流程和数值是否正常，不能据此声称统计显著或因果结论；正式结论请增加 seeds、数据与训练预算，并同时报告置信区间/配对检验。

## 阶段 1：表征与世界模型预测（独立 JEPA）

| JEPA 指标 | SADL off | SADL on | sadl_on - sadl_off |
|---|---:|---:|---:|
| `h_effective_rank` — H 有效秩（越高越不塌缩） | 2.006 | 2.123 | 0.1165 |
| `h_top_eigen_share` — H 第一特征值占比 | 0.8229 | 0.8001 | -0.02275 |
| `probe_h_mean_r2` — H 线性探针平均 R² | 0.3551 | 0.373 | 0.01793 |
| `z_effective_rank` — Z 有效秩 | 1.978 | 2.072 | 0.09348 |
| `probe_z_mean_r2` — Z 线性探针平均 R² | 0.2731 | 0.2805 | 0.007347 |
| `pred_norm_mse_ema` — EMA 一步预测归一化 MSE（越低越好） | 0.2411 | 0.2366 | -0.004477 |
| `pred_mse_ema_1step` — EMA 一步预测 MSE | 0.1647 | 0.1588 | -0.005883 |
| `pred_norm_mse_online` — 在线 latent 一步预测归一化 MSE | 6.745 | 6.693 | -0.05155 |
| `online_ema_z_mse` — 在线 Z 与 EMA Z 的 MSE | 0.7939 | 0.7793 | -0.01461 |
| `reward_mse` — reward 辅助头 MSE | 0.7931 | 0.7736 | -0.01951 |
| `done_bce` — done 辅助头 BCE | 0.1377 | 0.1298 | -0.0079 |

- 训练期 `bridge_active_fraction`：sadl_off -，sadl_on 0.7812。

解读提示：`h_effective_rank`/`h_top_eigen_share` 与 `probe_h_mean_r2` 回答“表征是否更有用”；`pred_norm_mse_ema` 与辅助头回答“世界模型预测是否更好”。两者分开报告，避免用下游 PPO 结果反推表征原因。

## 阶段 2：最终控制策略（独立 PPO）

| Encoder 模式 | SADL | success_rate | apples_eaten | return | length | seeds |
|---|---|---:|---:|---:|---:|---:|
| frozen | sadl_off | - | - | - | - | 0 |
| frozen | sadl_on | - | - | - | - | 0 |
| finetune | sadl_off | - | - | - | - | 0 |
| finetune | sadl_on | - | - | - | - | 0 |
| （尚未运行 PPO 阶段） | - | - | - | - | - | - |

### PPO 配对差值：`sadl_on - sadl_off`

| Encoder 模式 | success_rate | apples_eaten | return |
|---|---:|---:|---:|
| frozen | - | - | - |
| finetune | - | - | - |
| （无预训练 Encoder 结果） | - | - | - |

## 如何回答研究问题

1. **SADL 改善表征？** 看阶段 1 的 H 有效秩、第一特征值占比与 H 线性探针是否在配对种子上改善。
2. **SADL 改善世界模型预测？** 看阶段 1 的 `pred_norm_mse_ema` / `pred_mse_ema_1step` 和 reward/done 辅助指标；与表征指标相互独立。
3. **SADL 改善最终控制策略？** 看阶段 2 `frozen` 与 `finetune` 的配对差值及 scratch 对照。若只有 `finetune` 改善，说明策略训练能够利用该表征；若 `frozen` 也改善，则更接近“更好的现成表征直接迁移”。

## 产物

- `results.json`：完整机器可读结果（JEPA 指标、PPO 指标、配置与协议边界）。
- `jepa/<arm>/seed_<seed>/model.npz`：在线 JEPA 模型 checkpoint。
- `ppo/<mode>/<arm>/seed_<seed>/run.json`：PPO 训练/评估历史。
- `REPORT.md`：本报告。
