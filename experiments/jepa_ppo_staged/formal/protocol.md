# 正式配对实验协议：CNN JEPA-SADL → PPO

日期：2026-12-30（运行前写入）
分支：`jepa-sadl-staged`
目录：`experiments/jepa_ppo_staged/formal/`

## 1. 目的与问题

在分开的 JEPA 预训练阶段与 PPO 迁移阶段中，估计 SADL 供给侧桥对以下三层的
影响，而不是把三层混在一个损失里：

1. **表征（H）**：SADL 是否提高 Encoder 表示 `H` 的有效秩/线性可读性；
2. **世界模型预测**：SADL 是否降低对 EMA Target Encoder 的归一化一步预测
   误差；
3. **最终控制策略**：把预训练 `H` 接入 PPO 后，冻结与微调 Encoder 的训练
   结果是否不同。

PPO 不进入世界模型损失；PPO 只读取 checkpoint 的 CNN Encoder 主干 `H`，
不读取 Projector、Predictor 或 Target Encoder。

## 2. 设计

### 2.1 配对 seeds

- JEPA seeds：`[701, 702, 703, 704, 705]`（5 个，全部使用；不使用 0/501–503
  或桥激活诊断 seed 601）。
- 每个 seed 两个 SADL arm：`sadl_off`、`sadl_on`。两臂数据、初始化 seed、
  优化器、学习率日程、batch、训练步数全部相同，仅 `sadl_weight` 不同。
- PPO 使用同一组 seeds（5 个），每个 `(seed, arm)` 的 pretrained Encoder 与
  `scratch` 使用相同 policy seed 初始化 actor/critic，保证配对。

### 2.2 离线数据

- SnakeWorld：8×8 board、32×32 观测、5 apples、4 actions、max 120 steps。
- 训练轨迹：128 episodes × 32 transitions，`seed=12345`，
  `greedy_prob=0.8`。
- Held-out 轨迹：32 episodes × 32 transitions，`seed=54321`，
  `greedy_prob=0.8`。
- 评估只使用 held-out 轨迹；训练只使用训练轨迹（含 valid mask，排除 padding）。

### 2.3 阶段 1：独立 CNN JEPA

| 配置 | 值 |
|---|---:|
| steps / batch / lr | 400 / 128 / 0.001 |
| lr schedule | warmup 60（linear），之后 cosine 到 5% |
| Encoder H / Projector Z | 128 / 128（CNN，GroupNorm 卷积 + LayerNorm 输出） |
| Action embedding / Predictor hidden | 32 / 256（residual + LayerNorm） |
| JEPA loss | MSE（`pred_target="ema"`，EMA=0.99，stop-grad） |
| reward / decoder / variance / done 权重 | 2.0 / 0.25 / 1.0 / 0.5 |
| rollout_steps | 0 |
| SIGReg（两臂相同） | 0.3 |
| SADL | `sadl_off`: 0.0；`sadl_on`: 0.01 |
| SADL 参数 | ridge=1e-3, snr=9.0, demand_alpha=0.5, eps=1e-6 |
| EMA / 预测评估样本 | 默认 EMA 0.99；held-out 最多 1024 个 valid transition |

**为什么用 `sigreg_weight=0.3` 而不是默认 0.03：** 本分支的桥激活诊断与
先前 Stage-2 MLP 结果都显示 0.03 在可负担步数下桥经常不触发；0.3 是已有
Stage-2 协议中打开桥的预设档位。两臂都保留 0.3，从而配对差值只归因于
SADL 桥项。若 `sadl_on` 的训练期 `bridge_active_fraction` 均值仍接近 0，
本次结果标记为“SADL 未充分触发”，不能当作 SADL 效应检验。

正式实验预算说明：这是 5-seed 配对正式实验，但 JEPA 用 400 步 × batch
128（已有 MLP Stage-1 是 600 × 128 × 10 seeds）；主要限制是这台机器上
纯 NumPy CNN 的训练成本。所有超参数在运行前固定，不按结果调参。

### 2.4 阶段 2：独立 PPO 迁移

| 配置 | 值 |
|---|---:|
| PPO seeds | 701–705（与 JEPA 配对） |
| encoder 模式 | `scratch`、`frozen`、`finetune` |
| PPO 配置 | 8 envs × rollout 128，共 16,384 env steps（16 updates） |
| epochs / minibatch | 2 / 128 |
| head lr / encoder_lr | 5e-4 / 1e-4（scratch 的 encoder 随 head 使用 5e-4） |
| gamma / GAE lambda / clip | 0.995 / 0.95 / 0.2 |
| vf_coef / ent_coef / max_grad | 0.5 / 0.003 / 0.5 |
| reward shaping / max_steps | 0.2 / 120 |
| curriculum / random layouts | 固定进度 curriculum=True / True |
| 策略头 hidden | 128 |
| 评估 | 每 2 updates，固定 60 个 held-out 5-apple episodes × 2 次 |

PPO 预算说明：这是固定的**低预算控制迁移 assay**，不是原
snake_world_model 的 245,760-step 最终配方。本地校准表明 32,768 步在
默认 5-apple 任务上仍可能没有成功 episode；因此若所有模式的成功率均为 0，
本实验对“SADL 是否改善最终控制策略”的回答是**不可判定**，不能把全零
当作“无效果”。只有至少一个模式出现非零成功或策略训练信号，才进一步
解释 PPO 差异。

## 3. 指标与预注册解释规则

### 3.1 指标

- **表征（H）**：`h_effective_rank`（容量/不塌缩）、
  `probe_h_mean_r2`（held-out 线性探针：head row/col、direction、length、
  nearest apple row/col、apples left 的平均 R²）；辅助看
  `h_top_eigen_share`、`z_effective_rank`、`online_ema_z_mse`。
- **世界模型预测**：`pred_norm_mse_ema = pred_mse_ema_1step /
  copy_latent_mse_ema_1step`（主指标，越低越好），辅助看
  `pred_mse_ema_1step`、`pred_norm_mse_online`、`reward_mse`、`done_bce`。
- **SADL 触发**：`history_summary.bridge_active_fraction`（`sadl_on` 训练
  期）、评估期 `bridge_active`、`sadl` 损失、`q`/`k`。
- **控制策略**：PPO 的 `success_rate`（主）、`apples_eaten`、`return`、
  `length`；`scratch` 为参照，`frozen` 与 `finetune` 分别与同 seed 的
  `sadl_off` 配对。

### 3.2 配对统计

每个指标报告两臂 per-seed 配对差值 `sadl_on - sadl_off`：均值 ± 样本
标准差、正向/负向/持平 seed 数。使用精确配对符号翻转随机化检验
（2^5 个符号组合），对每个一级问题报告单侧 p（方向：预测误差下降、探针
R² 上升、有效秩上升、成功率上升）；辅助指标仅作描述性报告。n=5 的最小
单侧 p 为 0.03125，因此“全部 5/5 同向且 p≤0.05”才称为稳定方向证据，
否则称为未观察到稳定证据。p 值不重复校正，只用于按问题分组的有限
一级检验；不作因果过度声明。

### 3.3 预注册的判定

- **H1 表征**：若 `sadl_on - sadl_off` 在 `h_effective_rank` 与
  `probe_h_mean_r2` 上都为正向且 5/5 seeds 一致（单侧 p=0.03125），
  则记录“SADL 改善了表征容量/可读性”；否则记录“未观察到稳定表征改善”。
- **H2 预测**：若 `pred_norm_mse_ema` 在 5/5 seeds 上都下降且单侧
  p=0.03125，则记录“SADL 改善了 EMA 预测误差”；否则“未观察到稳定预测
  改善”。`pred_mse_ema` 与 `pred_norm_mse_ema` 分别报告，避免把 copy
  baseline 变化混入结论。
- **H3 控制**：若 PPO 特定模式两臂 `success_rate` 有非零值且 5/5 seeds
  都同向，才可记录控制差异；若所有模式 `success_rate` 均为 0，则按
  2.4 记为“控制不可判定（预算不足）”。`frozen` 与 `finetune` 的结果
  分别报告，不合并。
- **桥触发门槛**：`sadl_on` 的训练期 `bridge_active_fraction` 均值
  < 0.05 或超过 2/5 个 seed 为 0，则所有 H1/H2 结论降级为
  “SADL 未充分触发”。

这是一次按预注册协议运行的描述性/有限推断实验，不宣称外部有效性。

## 4. 运行命令（从 `jepa-sadl-staged` worktree 根目录）

环境变量：单线程 BLAS（`OPENBLAS_NUM_THREADS=1` 等），`--jobs 10` 由
runner 启动 10 个独立 Python worker；JEPA 10 个 run 与 PPO 25 个 run
都写各自目录，父进程最后合并 `results.json`。

```bash
python examples/jepa_ppo_staged.py \
  --out-dir experiments/jepa_ppo_staged/formal \
  --stages all --seeds 701,702,703,704,705 \
  --train-episodes 128 --train-ep-len 32 \
  --eval-episodes 32 --eval-ep-len 32 \
  --jepa-steps 400 --jepa-batch 128 --jepa-lr 0.001 \
  --lr-warmup 60 --lr-schedule cosine \
  --sigreg-weight 0.3 --sadl-weight 0.01 \
  --jepa-loss mse --eval-pred-samples 1024 \
  --ppo-steps 16384 --ppo-envs 8 --ppo-rollout 128 \
  --ppo-epochs 2 --ppo-minibatch 128 \
  --ppo-lr 0.0005 --ppo-encoder-lr 0.0001 \
  --ppo-eval-every 2 --ppo-eval-episodes 60 \
  --jobs 10 --overwrite
```

阶段产物：

- `experiments/jepa_ppo_staged/formal/results.json`
- 每个 JEPA `(arm, seed)` 的 `model.npz`、`history.json`、`metrics.json`
- 每个 PPO `(mode, arm, seed)` 的 `run.json`
- 运行后追加 `REPORT.md` 与本协议对照的分析结论。
