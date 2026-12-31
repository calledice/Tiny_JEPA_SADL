# 分阶段 CNN Action-Conditioned JEPA 与 PPO 迁移

本文档对应开发分支 `jepa-sadl-staged`。目标是把三件事拆开验证：

1. SADL 是否改善 **表征**（`H` 的容量与线性可读性）；
2. SADL 是否改善 **世界模型预测**（latent 一步预测与辅助头）；
3. SADL 是否改善 **最终控制策略**（PPO 成功率/回报）。

因此本实现**不把 PPO 损失加入世界模型联合训练**。PPO 只在 JEPA 预训练结束
后读取预训练 Encoder，分别跑冻结与微调。

## 1. 两阶段数据流

### 阶段 1：独立 JEPA 预训练

```
frame x_t (32×32×1, NCHW after unflatten)
  └─ CNN Encoder trunk → H (128)
       └─ Projector: 128 → 128 (GELU, LayerNorm) → Z (128)
frame x_{t+1}
  └─ EMA Target Encoder (same CNN+projector, stop-grad) → Z_target

[Z, one_hot(a_t)] → ActionEmbedding(32) → MLP(hidden=256) → residual Δ
                   → LayerNorm(Z + Δ) → 预测的未来 latent

L_JEPA = JEPA(pred, sg(Z_target))          # MSE 或 Smooth L1
       + λ_SIGReg · SIGReg(Z)
       + λ_SADL  · SADL(H, sg(Z))          # SADL 桥可关闭
       + λ_aux   · (reward + done + 既有重建/感知辅助项)
```

主要实现位置：

- `tiny_jepa/cnn.py`：`CNNEncoderNet`（H + projector）、
  `ActionConditionedResidualPredictor`、`CNNEncoderBackbone`（只输出 H 的
  PPO 接口）。
- `tiny_jepa/model.py`：`TinyJEPA(architecture="cnn")`，默认
  `encoder_dim=latent_dim=128`、`action_dim=32`、`pred_hidden=256`。
- `tiny_jepa/train.py`：单步/rollout 预测目标默认来自 `enc_tgt` EMA
  Target Encoder（`ema=0.99`，stop-grad），支持 `jepa_loss="mse"` 或
  `"smooth_l1"`；SADL 用 `sadl_weight` 独立开关。
- `tiny_jepa/sadl.py`、`tiny_jepa/sigreg.py`：SADL 供给侧与需求侧正则。

说明：

- 卷积层内部使用 GroupNorm（无 BatchNorm）；Encoder 尾部、Projector 输出与
  Predictor 输出使用 LayerNorm。
- SADL 的梯度只写入 `H`，不通过 SADL 项更新 `Z`/Projector。
- 默认的 EMA Target Encoder 在 trainer 中持有，不进入优化器；预测目标
  stop-grad。训练期评估使用该 target 计算 EMA 预测误差，checkpoint 只保存
  在线模型（训练结束后的评估指标已写入 `results.json`）。
- 这里的 `lam_aux` 是 reward/done/既有重建与感知项的权重集合；不是 PPO
  损失。`tests/test_jepa_ppo_staged.py` 用源码级回归测试确认
  `tiny_jepa/train.py` 不引用 PPO 损失/训练入口。

### 阶段 2：PPO 读取预训练 Encoder

```
loaded JEPA checkpoint
  └─ copy ONLY CNN encoder trunk → CNNEncoderBackbone
       └─ H → actor MLP → action logits
       └─ H → critic MLP → value

scratch  : 新初始化同宽度 CNN Encoder，再训练 actor/critic/encoder
frozen   : 固定预训练 Encoder；只训练 actor/critic
finetune : actor/critic 用 head lr；Encoder 用单独 encoder_lr 微调
```

关键实现：

- `tiny_jepa/cnn.py:CNNEncoderBackbone` 只包含卷积主干、pooling、`fc` 与
  `ln_h`，不包含 Projector。PPO 消费的是 `H`（SADL 的实际作用点），而
  不是 `Z`；微调也不会更新 Projector。
- `tiny_jepa/ppo.py:encoder_from_world_model` 对 CNN checkpoint 返回
  `CNNEncoderBackbone` 的独立副本。
- `train_ppo(..., freeze_encoder=True)` 将 Encoder 从优化器参数中移除，
  `ActorCritic` 标记 `encoder_trainable=False`，并在 PPO 反传时跳过
  Encoder 的 backward；冻结权重逐位不变（测试覆盖）。
- PPO 训练不读取 JEPA Predictor、Target Encoder、reward/done 头，也没有
  任何 PPO 梯度回写 JEPA 参数。JEPA 与 PPO 之间只通过 checkpoint 中的
  Encoder 权重发生一次单向拷贝。

## 2. 两阶段实验 runner

`tiny_jepa/staged.py` 提供：

- `JEPA_ARM_NAMES = ("sadl_off", "sadl_on")`
- `PPO_ENCODER_MODES = ("scratch", "frozen", "finetune")`
- `collect_staged_datasets(cfg)`：确定性的 SnakeWorld 离线训练/留出轨迹；
- `evaluate_jepa(model, train_data, heldout, target_encoder=...)`：独立的
  表征、预测、辅助头与 SADL 诊断，不与 PPO 共用 loss；
- `run_staged_experiment(config, out_dir, stages=..., overwrite=...)`：
  执行/续跑 JEPA 阶段、保存 checkpoint、再执行/续跑 PPO 阶段。

默认消融：

| arm | SIGReg | SADL | 目的 |
|---|---:|---:|---|
| `sadl_off` | 0.03 | 0.0 | 打开需求正则，关闭 SADL 桥 |
| `sadl_on` | 0.03 | 0.01 | 只增加 SADL 桥 |

这样 `sadl_on - sadl_off` 的差异归因于 SADL 桥，而不是“有没有任何几何
正则”。要单独研究 SIGReg，可把 `--sigreg-weight 0` 并通过配置 API 自定义
arm；命令行默认保持这两个 arm。

### 指标与问题对应

| 问题 | 阶段 | 主要指标 |
|---|---|---|
| 表征是否改善 | JEPA | `h_effective_rank`、`h_top_eigen_share`、`probe_h_mean_r2`、`z_effective_rank`、`probe_z_mean_r2` |
| 世界模型预测是否改善 | JEPA | `pred_norm_mse_ema`、`pred_mse_ema_1step`、`pred_mse_online_1step`、`online_ema_z_mse`、`reward_mse`、`done_bce` |
| 控制策略是否改善 | PPO | `success_rate`、`apples_eaten`、`return`、`length` |
| 是表征迁移还是训练可塑性 | PPO | `frozen` 与 `finetune` 的配对差值，`scratch` 为从零训练参照 |

`pred_norm_mse_ema = pred_mse_ema_1step / copy_latent_mse_ema_1step`；在线
latent 版本另列为 `pred_norm_mse_online`，以避免把表征漂移混入“预测变
好”。`REPORT.md` 会同时显示训练期 SADL 桥激活比例；若为 0，会明确提示
此次运行没有实际触发 SADL 梯度，不能拿它推断 SADL 效应。

## 3. 运行方式

### 环境

项目运行只需要 NumPy；测试需要 pytest（本机使用预装 pytest 的 Python
3.12，例如 `C:\ProgramData\miniforge3\python.exe`）。

```bash
python -m pip install -e ".[dev]"
```

### Smoke：验证两阶段流程

```bash
python examples/jepa_ppo_staged.py --preset smoke \
    --out-dir experiments/jepa_ppo_staged/smoke --overwrite
```

该预算很小（1 seed、JEPA 8 步/批 8、PPO 64 步），**只用于检查流程和产物
格式**。当前 smoke 已跑通，但 `sadl_on` 桥激活比例为 0，因此两个 SADL arm
数值相同；这已在报告中显式警告。不要将其当作 SADL 有效性结果。

#### 为什么 smoke 里两个 SADL arm 完全相同？

检查 `jepa/sadl_on/seed_0/history.json` 可看到每一步都有
`bridge_active = 0`、`sadl = 0`、`sadl_gap = 0`，而
`q ≈ 2.5e-4`、`k ≈ 7.5e-2`。原因是 `sadl_off` 已在训练过程中满足需求的
约束，而 smoke 的预算太短、`sigreg_weight=0.03` 太弱、batch 太小，导致
SADL 的需求容量 `q` 始终小于供给容量 `k`（`q_reg` 为 0，因为
`D(Z) > D(0)`）。SADL 的单边损失为
`[log(q+ε) - log(k+ε)]_+²`；当 q≤k 时其值和梯度均为 0。于是 `sadl_on`
与 `sadl_off` 走过完全相同的训练轨迹，两个 checkpoint 的每个参数逐位相同，
PPO 的配对差值自然也是 0。这不是配对计算或 PPO 接入的错误。

本地诊断确认 SADL 并非永远不触发。下面是一个故意把需求侧拉强、只跑 JEPA
阶段的桥激活检查（1 seed、96 步、batch 16；它不代表默认训练配方，也不用于
性能结论）：

```bash
python examples/jepa_ppo_staged.py --preset smoke --stages jepa \
    --out-dir experiments/jepa_ppo_staged/sadl_bridge_check \
    --jepa-steps 96 --jepa-batch 16 --jepa-lr 0.001 \
    --sigreg-weight 2.0 --reward-weight 0 --dec-weight 0 \
    --variance-weight 0 --overwrite
```

在该诊断设置下，SADL 桥约在第 20 多步开始激活，96 步中约 75 步处于激活
状态，`sadl` 项变为非零。正式实验应同时增加训练预算/数据，并检查
`bridge_active_fraction` 不为 0 后再解读 `sadl_on - sadl_off`。
该次只跑 JEPA 阶段的诊断产物已保存在
`experiments/jepa_ppo_staged/sadl_bridge_check/`：SADL 桥激活比例为
0.7812，H 有效秩为 2.006（off）→ 2.123（on），EMA 归一化预测 MSE 为
0.2411 → 0.2366。它只验证“SADL 确实能触发并改变训练”，1 个 seed
仍不足以形成统计结论，也没有对应的 PPO 对照。

另外，之前的报告里 JEPA 配对差值列总显示 `-` 是一个独立的报告 bug
（按 `(arm, seed)` 取交集导致永远没有共享 key）；已改为按 seed 配对。
现在当两臂完全相同时会正确显示 `0`。

### 单独重跑/续跑某一阶段

```bash
# 只跑 JEPA 预训练与评估
python examples/jepa_ppo_staged.py --stages jepa \
    --out-dir experiments/jepa_ppo_staged/smoke

# 从已有 JEPA checkpoint 续跑 PPO（读取已有 config.json）
python examples/jepa_ppo_staged.py --stages ppo \
    --out-dir experiments/jepa_ppo_staged/smoke
```

不加 `--overwrite` 时会复用已有对应 run 的产物；加 `--overwrite` 强制重跑
匹配的 run。

`--jobs N` 会把独立的 JEPA/PPO run 放进 N 个 worker 进程并行执行，产物
路径与串行完全一致；例如 `--jobs 10` 可同时跑 10 个 JEPA run。JEPA 的
学习率日程也暴露在 CLI：

```bash
python examples/jepa_ppo_staged.py --stages jepa \
    --jepa-lr 0.001 --lr-warmup 60 --lr-schedule cosine \
    --out-dir experiments/jepa_ppo_staged/my_run --overwrite
```

正式预注册协议见
[`experiments/jepa_ppo_staged/formal/protocol.md`](../experiments/jepa_ppo_staged/formal/protocol.md)；
协议分析脚本为 `examples/jepa_ppo_staged_analysis.py`。

### 较大但仍属探索性的配置示例

```bash
python examples/jepa_ppo_staged.py \
    --out-dir experiments/jepa_ppo_staged/pilot \
    --seeds 0,1,2 \
    --train-episodes 64 --train-ep-len 32 \
    --eval-episodes 16 --eval-ep-len 32 \
    --jepa-steps 100 --jepa-batch 32 --jepa-loss smooth_l1 \
    --sigreg-weight 0.03 --sadl-weight 0.01 \
    --ppo-steps 24576 --ppo-envs 8 --ppo-rollout 128 \
    --ppo-epochs 2 --ppo-minibatch 128 \
    --ppo-lr 5e-4 --ppo-encoder-lr 1e-4 \
    --ppo-eval-every 2 --ppo-eval-episodes 8 \
    --overwrite
```

正式结论需要更多 seeds、足够训练步数使 SADL 桥实际触发，并预先固定所有
超参数（避免根据结果挑配置）。特别是当前纯 NumPy CNN 较慢，建议先用小
预算确认桥激活与数值健全，再扩到正式多种子。

## 4. 产物格式

```
<out-dir>/
  config.json
  results.json                    # schema_version=1，机器可读
  jepa/<arm>/seed_<seed>/
    model.npz                     # 在线 JEPA checkpoint
    history.json
    metrics.json
    run.json
  ppo/<mode>/<arm>/seed_<seed>/run.json
  ppo/scratch/seed_<seed>/run.json
```

`results.json` 含：

- `protocol`：阶段顺序、`encoder_site_for_ppo="h"`、
  `ppo_in_world_model_loss=false` 等边界；
- `config` 与 `data_stats`；
- `jepa`：每个 `(arm, seed)` 的 `metrics`、`history_summary`、
  `sadl_enabled`、checkpoint 路径与耗时；
- `policy`：每个 `(mode, arm, seed)` 的 `final_eval`、`history`、
  `encoder_trainable`、`final_eval` 与配置。

## 5. 验证

```bash
python -m pytest tests/test_jepa_ppo_staged.py -q
python -m pytest tests/test_cnn_architecture.py tests/test_ppo.py \
    tests/test_jepa_ppo_staged.py tests/test_model.py tests/test_sadl.py \
    tests/test_planning_latent.py tests/test_snake.py -q
```

已验证的关键契约：

- CNN 主干 `CNNEncoderBackbone` 的输出/反向与完整 `CNNEncoderNet` 的
  `H` 路径一致，参数不含 Projector；
- PPO 冻结模式下 Encoder 参数逐位不变，且跳过 Encoder 梯度；微调模式
  Encoder 参数改变；
- JEPA 训练源码不含 PPO 损失或训练入口；
- 两阶段 runner 能生成 `sadl_off/sadl_on` 两臂 JEPA 与
  `scratch/frozen/finetune` 的 PPO 结果，checkpoint 可加载并转为 H-only
  Encoder；
- CLI 的显式参数覆盖、`--preset smoke`、报告渲染与配对差值表。

本机全量 `pytest` 的对照：干净的 `HEAD`（进入本分支前）已有 92 个失败，
主要来自旧实验产物缺失、硬编码历史路径和早期预注册文件哈希；本分支为
94 个失败，新增的 2 个是历史 Stage-1/Stage-3 哈希测试锁定了
`tiny_jepa/train.py`，而本架构有意扩展了该文件（这些旧实验的其余哈希
断言在干净 `HEAD` 上本来就失败）。除这两个历史哈希断言外，差异中没有
新增失败；与本次架构直接相关的 CNN/PPO/JEPA 测试全部通过。不要把历史
artifact 哈希测试的红色误读为当前功能回归，也不应通过改写旧协议哈希来
制造绿色。

## 6. 当前边界与后续

- smoke 的 SADL 桥激活为 0，PPO 训练步数也很少，只证明流程可运行。
- 默认 runner 的离线数据为 SnakeWorld；`evaluate_jepa` 依赖 SnakeWorld 的
  探针标签（头位置、方向、最近苹果等）。其他环境需提供同构标签与数据。
- `train_on_data` 暴露的 EMA 固定为 trainer 默认 0.99；若要系统扫描
  `ema` 值，应另行暴露/验证参数，而不是在 CLI 里静默忽略。
- `TinyJEPA` 的 checkpoint 只保存在线模型，不保存 EMA Target Encoder；
  训练后即时评估使用 target 计算 EMA 指标，重新从 checkpoint 独立评估时
  不会恢复该 target。正式实验如需离线复算 EMA 指标，应先扩展保存格式。

## 7. 正式配对实验结果（2026-12-30/31）

按 [protocol.md](../experiments/jepa_ppo_staged/formal/protocol.md) 完成了
5 对 seeds（701–705）：

- JEPA：400 步 × batch 128，`lr=1e-3` + 60 步 warmup + cosine，
  `sigreg_weight=0.3`；`sadl_off: 0.0`，`sadl_on: 0.01`。10 个 run 完成。
- PPO：16,384 steps、8 envs × rollout 128；5 seeds ×
  (`scratch`, `frozen × 2 arms`, `finetune × 2 arms`) = 25 个 run 完成。

### 关键结果

- **桥触发通过**：`sadl_on` 训练期 `bridge_active_fraction` =
  `0.8305 ± 0.01857`，5/5 seeds 均激活；不存在 smoke 那种两臂相同问题。
- **表征容量提高，但线性可读性未同步**：
  - `h_effective_rank`：5.467 → 5.733，配对差值 `+0.2662 ± 0.0418`，
    5/5 seeds 提高（单侧精确 p = 0.03125）；`z_effective_rank` 也 5/5 提高
    （+0.2093，p = 0.03125）。
  - 但 `probe_h_mean_r2`：0.6857 → 0.6883，仅 4/5 提高（p = 0.21875）；
    `probe_z_mean_r2` 反而 4/5 降低。按协议 H1（要求有效秩与 H 探针都
    5/5 同向）判定为 `no_stable_improvement`。
- **世界模型预测没有改善，且原始 EMA 预测误差稳定变差**：
  - 主指标 `pred_norm_mse_ema`：0.6276 → 0.6335，4/5 seeds 变差，
    配对差值 `+0.0059 ± 0.0167`（方向为下降时单侧 p = 0.8125）。
  - `pred_mse_ema_1step`：0.1772 → 0.1821，5/5 seeds 都变差
    （均值差 +0.0048；双向精确 p = 0.0625，样本量 5 的极限）。
  - 在线/EMA 对齐 `online_ema_z_mse` 是 5/5 改善（0.0236 → 0.0215，
    p = 0.03125），但这只是对齐指标，不等于预测更准。
  - reward/done 辅助头均无稳定变化（3/2 分裂）。
- **最终控制策略不可判定**：25 个 PPO run 的 held-out `success_rate` 全部
  为 0（`apples_eaten` 均值：scratch 0.193、frozen off/on 0.207/0.260、
  finetune off/on 0.267/0.307）。训练期 win rate 均值约 2.5%、最高 18%，
  held-out 未出现成功 episode。16,384 步远低于原协议的 245,760 步，因此
  这不是“SADL 对控制无影响”的证据，而是预算不足以区分。

### 结论

在这次预注册的 5-seed 配对实验中，已确认 SADL 桥真实触发；SADL 让 H/Z
有效秩稳定提高，但没有把这种容量增长转化为线性探针可读性或 EMA 预测
改善，原始预测 MSE 反而在 5/5 seeds 上变差。PPO 控制结论仍不可判定。
这些结论只适用于本架构、数据与预算。

完整报告：[`experiments/jepa_ppo_staged/formal/FORMAL_REPORT.md`](../experiments/jepa_ppo_staged/formal/FORMAL_REPORT.md)；
原始数据：[`results.json`](../experiments/jepa_ppo_staged/formal/results.json)。
分析脚本：`examples/jepa_ppo_staged_analysis.py`。复算方式：

```bash
python examples/jepa_ppo_staged_analysis.py \
  --out-dir experiments/jepa_ppo_staged/formal
```

## 8. 长预算 PPO 控制实验（Torch/GPU 可选后端）

16,384-step PPO assay 的 held-out 成功率为 0，只说明控制预算不足。为在
GTX/RTX 级别 GPU 上完成参考预算的多 seeds 对照，新增可选
`tiny_jepa/ppo_torch.py`：

- 与纯 NumPy `tiny_jepa.ppo` 使用同一 `VecSnake` 环境、同一 H Encoder
  权重、同 seed 正交初始化、同一 PPO clipped objective/GAE/Adam/裁剪/
  评估布局；frozen 模式会缓存 rollout 的 H 特征并在训练头时跳过 encoder
  backward。
- `tests/test_ppo_torch.py` 验证 Encoder 前向、actor/critic 初始化、
  PPO loss/gradients 与 NumPy 一致。seed 701、16,384-step frozen 对照中，
  Torch 后端的最终评估及每个 update 的 `train_win_rate` 与正式目录里的
  NumPy PPO 结果完全一致；耗时约 5 秒 vs 628 秒。
- 长预算协议见
  [`experiments/jepa_ppo_staged/ppo_full/protocol.md`](../experiments/jepa_ppo_staged/ppo_full/protocol.md)：
  同一正式 JEPA checkpoints（seeds 701–705）上运行 1,000,000 环境步
  （n_envs=32, rollout=256, epochs=4, minibatch=256），25 个 run 覆盖
  scratch/frozen/finetune × SADL 两臂。
- 校准显示 245,760 步只有 finetune 开始出现少量成功 episode；1M 步让
  scratch/finetune 学到明显控制性能（seed 700 单次校准 success
  0.767/0.600），frozen 在 1M 仍接近 0、2M 才出现 0.033。因此若正式
  1M 中 frozen 仍接近零，只应报告“该预算下冻结表征不足以支撑控制”，
  不能解释为 SADL 对策略无效。

运行方式（需安装可选 `torch` 额外依赖；`--jobs 3` 使用 3 个 GPU worker）：

```bash
python examples/ppo_torch_formal.py \
  --jepa-dir experiments/jepa_ppo_staged/formal \
  --out-dir experiments/jepa_ppo_staged/ppo_full \
  --seeds 701,702,703,704,705 \
  --steps 1000000 --n-envs 32 --rollout 256 \
  --epochs 4 --minibatch 256 --lr 0.0005 --encoder-lr 0.0001 \
  --eval-every-updates 8 --eval-episodes 60 \
  --jobs 3 --device cuda --overwrite
```

结果写入 `ppo_full/results.json`，并可由同一分析脚本生成
`FORMAL_REPORT.md` / `formal_summary.json`。

## 9. 长预算 PPO 结果（2026-12-31，1,000,000 环境步）

按 `ppo_full/protocol.md` 完成 25 个 PPO run（5 seeds × scratch/frozen/
finetune × SADL 两臂）；实际为 122 updates = 999,424 环境步。JEPA
checkpoints 与阶段 1 结果完全沿用正式实验，没有重新训练或挑 seed。

| Encoder 模式 | SADL | success_rate（mean ± std, n=5） | apples_eaten | return |
|---|---|---:|---:|---:|
| scratch | - | 0.860 ± 0.064 | 4.71 | 4.67 |
| frozen | sadl_off | 0.013 ± 0.030 | 1.36 | 0.45 |
| frozen | sadl_on | 0.000 ± 0.000 | 1.55 | 0.67 |
| finetune | sadl_off | 0.593 ± 0.128 | 3.70 | 3.49 |
| finetune | sadl_on | 0.447 ± 0.192 | 3.35 | 2.99 |

- **预算已足够让可训练 Encoder 学起来**：scratch 0.86、finetune 0.45–0.59，
  而非上一轮的 0。因此这次控制差异不再是全体成功率下限。
- **冻结 400 步 JEPA Encoder 仍几乎不能支撑控制**：frozen off 只有 1/5
  seeds 出现 0.067 的成功率，其余为 0；frozen on 为 0。该预算下不能比较
  SADL 对 frozen 的作用（两臂都处于下限；校准中 1M 也为 0，2M 只有 0.033）。
- **微调能恢复控制能力，但 SADL 没有带来稳定增益**：finetune 的配对差值
  `sadl_on - sadl_off = -0.147 ± 0.257`，仅 2/5 seeds 改善，3/5 变差，
  单侧精确 p = 0.84375；预注册判定为 `no_stable_difference`。点估计反而
  偏负，不能声称 SADL 改善策略。
- **微调明显优于冻结**（描述性）：同一 SADL 臂下，finetune 对 frozen
  5/5 seeds 更高，平均提升约 0.58（off）和 0.447（on）。scratch 又高于
  finetune，但 scratch 的 Encoder 使用 5e-4 学习率、finetune 使用 1e-4，
  两者不是完全匹配预算的因果对照。

结论：在“足够 PPO 预算 + 固定 JEPA H Encoder”的条件下，仍**没有观察到
SADL 对最终控制策略的稳定改善**；冻结 Encoder 需要微调才能恢复可学习性，
而 SADL 的容量提升没有转化为这种可学习性增益。完整报告：
[`experiments/jepa_ppo_staged/ppo_full/FORMAL_REPORT.md`](../experiments/jepa_ppo_staged/ppo_full/FORMAL_REPORT.md)；
原始结果：[`results.json`](../experiments/jepa_ppo_staged/ppo_full/results.json)。
