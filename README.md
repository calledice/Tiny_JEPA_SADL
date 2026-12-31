# Tiny-JEPA-SADL

### 分阶段 CNN Action-Conditioned JEPA → PPO：SADL 对表征、预测与控制策略的消融实验

> 展示分支：`experiment/staged-jepa-sadl-ppo`
>
> 本分支聚焦一件事：**把 SADL 对“表征 / 世界模型预测 / 最终控制策略”的影响拆开验证**。
> PPO 不进入世界模型损失；JEPA 先独立预训练，PPO 再读取预训练 CNN Encoder 的 `H`，
> 分别测试冻结 Encoder 与微调 Encoder。

本项目基于 [OpenSourceRulesz/tiny-jepa](https://github.com/OpenSourceRulesz/tiny-jepa)
的纯 NumPy 核心，新增可选的 CNN Action-Conditioned JEPA、显式 H/Z 站点、EMA
Target Encoder、动作嵌入残差 Predictor、可开关 SADL、独立评估流程、PPO 迁移接口，
以及一个可选的 Torch/GPU PPO 后端（用于跑够预算的控制实验）。

---

## 0. 核心结论

**SADL 提高了表征容量，但没有把这部分容量转化为可读性、预测精度或控制收益。**

1. **SADL 桥确实触发**：正式 5-seed 实验中，`sadl_on` 训练期
   `bridge_active_fraction = 0.8305 ± 0.01857`，5/5 seeds 均激活。
2. **表征：有效秩稳定提高，线性可读性未同步提高**：
   - `H effective rank`：`5.467 → 5.733`，配对差值 `+0.2662 ± 0.0418`，
     5/5 seeds 提高（单侧精确 p = 0.03125）；`Z effective rank` 同样 5/5
     提高（`4.933 → 5.142`，p = 0.03125）。
   - 但 `H linear-probe mean R²` 只有 4/5 seeds 提高
     （`0.6857 → 0.6883`，p = 0.21875），没有达到预注册的稳定改善标准；
     Z 探针反而 4/5 变差。**不能把有效秩提高直接等同于“表征更有用”。**
3. **世界模型预测：没有改善，原始 EMA 预测误差反而稳定变差**：
   - 主指标 `pred_norm_mse_ema`：`0.6276 → 0.6335`，4/5 seeds 变差
     （配对差值 `+0.0059 ± 0.0167`，方向为下降时单侧 p = 0.8125）。
   - `pred_mse_ema_1step`：`0.1772 → 0.1821`，5/5 seeds 都变差
     （双向精确 p = 0.0625，已是 n=5 的极限）。
   - 只有在线/EMA 对齐指标 `online_ema_z_mse` 是 5/5 改善
     （`0.0236 → 0.0215`，p = 0.03125），但这不是预测误差。
4. **控制策略：给足预算后仍然没有 SADL 的稳定收益**：
   - 1,000,000 环境步（122 updates）后，held-out `success_rate`（n=5）：
     **scratch 0.860 ± 0.064**；**frozen off/on 0.013/0.000**；
     **finetune off/on 0.593/0.447**。
   - finetune 中 `sadl_on - sadl_off = -0.147 ± 0.257`，仅 2/5 seeds
     改善、3/5 变差，单侧精确 p = 0.84375；预注册判定
     `no_stable_difference`，点估计甚至偏负。
   - 冻结的 400-step JEPA Encoder 在该预算下几乎不能支撑控制；微调能恢复
     控制能力，并且两个 SADL 臂中 finetune 都 5/5 seeds 高于 frozen。

---

## 1. 架构

```mermaid
flowchart LR
    X["观测 x_t<br/>32×32×C"] --> E["CNN Encoder<br/>H = 128"]
    E --> S["SADL 供给侧桥<br/>可选 λ_SADL · SADL(H, sg Z)"]
    E --> P["Projector<br/>128 → 128 · GELU · LayerNorm<br/>Z = 128"]
    P --> PR["Action-Conditioned Predictor<br/>e = ActionEmbedding(a_t)<br/>[z_t | e] → MLP → δ<br/>ẑ = LayerNorm(z_t + δ)"]
    A["动作 a_t"] --> PR
    XN["下一帧 x_{t+1}"] --> ET["EMA Target Encoder<br/>(same CNN+Projector, stop-grad)"]
    ET --> ZT["目标 Z_target"]
    PR --> J["JEPA loss<br/>MSE / Smooth-L1"]
    ZT --> J
    E -. "只拷贝主干 H<br/>PPO 不进入 JEPA 联合损失" .-> PPO["阶段 2：PPO<br/>scratch / frozen / finetune"]
```

- **Encoder / Projector**：卷积 Encoder 输出 `H=128`，LayerNorm Projector 输出
  `Z=128`；卷积内部使用 GroupNorm，输出与 Predictor 使用 LayerNorm。
- **EMA Target Encoder**：在线 Encoder+Projector 的同结构副本，`ema=0.99`，
  stop-grad，只作为预测目标，不接收梯度。
- **辅助头**：reward、done、reconstruction、pellet/agent 位置头；JEPA loss 为
  MSE 或 Smooth-L1，联合损失里**没有 PPO**。
- **阶段 2 PPO**：只读取 checkpoint 的 **CNN Encoder 主干 H**，不读取
  Projector、Predictor 或 Target Encoder。`frozen` 跳过 encoder 优化器与
  backward；`finetune` 使用单独 `encoder_lr`；`scratch` 为同宽新初始化 Encoder。

---

## 2. 实验设计

### 阶段 1：独立 JEPA 预训练与评估

| 项目 | 设置 |
|---|---|
| 数据 | SnakeWorld 8×8 棋盘、32×32 观测、5 apples、4 actions；训练 128×32 episodes，held-out 32×32 |
| seeds | 701–705（5 个配对 seed） |
| 预算 | 400 steps × batch 128 |
| 优化 | lr 1e-3，warmup 60 + cosine；EMA target 0.99；MSE |
| 两臂 | `sadl_off`：SIGReg 0.3 + SADL 0；`sadl_on`：SIGReg 0.3 + SADL 0.01 |
| 评估 | H/Z effective rank、线性探针 R²、held-out EMA/online 预测误差、reward/done 辅助头、SADL 容量 |

### 阶段 2：足够预算的 PPO

| 项目 | 设置 |
|---|---|
| seeds / 模式 | 701–705 × {scratch, frozen, finetune} × {sadl_off, sadl_on} = **25 runs** |
| 预算 | **1,000,000 env steps ≈ 4.1× 原参考 245,760 步**（122 updates，实际 999,424 步） |
| PPO | 32 envs × rollout 256；epochs 4；minibatch 256；lr 5e-4 / encoder_lr 1e-4 |
| PPO 超参 | γ=0.995，GAE λ=0.95，clip=0.2，vf=0.5，ent=0.003，global grad clip=0.5 |
| 任务 | 5-apple curriculum；固定 30 个 held-out 布局 × 2 = 60 episodes；每 8 updates 评估 |
| 数据与权重 | 直接使用阶段 1 的正式 JEPA checkpoints；不重新训练、不挑 seed |

**预算校准**（单 seed，policy seed 700，不参与正式 5-seed 统计）：

| PPO 预算 | scratch success | frozen success | finetune success |
|---:|---:|---:|---:|
| 245,760 | 0.000 | ~0.000 | 0.033 |
| 1,000,000 | 0.767 | 0.000 | 0.600 |
| 2,000,000 | — | 0.033 | — |

短预算时所有模式都接近 0；1M 才能让 scratch/finetune 形成可比较的控制性能。
长预算 PPO 使用可选的 Torch/GPU 后端；它和原 NumPy PPO 在 seed 701、
16,384-step frozen 对照中，最终评估与每个 update 的 train win rate 完全一致，
详见 [`tiny_jepa/ppo_torch.py`](tiny_jepa/ppo_torch.py) 与
[`tests/test_ppo_torch.py`](tests/test_ppo_torch.py)。

---

## 3. 阶段 1 结果：表征与预测

![SADL 对 H 有效秩、EMA 归一化预测 MSE 与原始预测 MSE 的配对影响](docs/images/jepa_staged_effects.png)

> 图中每一对点是同一个 seed 的 `sadl_off` 与 `sadl_on`（n=5 配对）；p 为方向
> 预注册的单侧精确符号翻转检验。平均值 ± SD 与完整表格见
> [`experiments/jepa_ppo_staged/formal/FORMAL_REPORT.md`](experiments/jepa_ppo_staged/formal/FORMAL_REPORT.md)。

### 3.1 表征指标

| 指标（方向） | `sadl_off` | `sadl_on` | 配对差值（on − off） | 改善/恶化/持平 | 单侧精确 p |
|---|---:|---:|---:|---:|---:|
| H effective rank ↑ | 5.467 ± 0.4234 | 5.733 ± 0.4209 | **+0.2662 ± 0.04181** | 5/0/0 | 0.03125 |
| H top eigenvalue share ↓ | 0.3921 ± 0.0484 | 0.3841 ± 0.04321 | -0.007971 ± 0.00706 | 4/1/0 | 0.0625 |
| H linear-probe mean R² ↑ | 0.6857 ± 0.01833 | 0.6883 ± 0.02177 | +0.002635 ± 0.006643 | 4/1/0 | 0.21875 |
| Z effective rank ↑ | 4.933 ± 0.3187 | 5.142 ± 0.3458 | **+0.2093 ± 0.1066** | 5/0/0 | 0.03125 |
| Z linear-probe mean R² ↑ | 0.5904 ± 0.007647 | 0.5832 ± 0.009546 | -0.007227 ± 0.009873 | 1/4/0 | 0.9375 |

**解读**：SADL 明确改变了容量几何（H/Z 有效秩都 5/5 提高），但没有稳定提高
线性探针可读性（H 仅 4/5，Z 反而 4/5 变差）。预注册协议要求 H 有效秩与 H
探针都达到 5/5 同向，因此 H1 判定为 `no_stable_improvement`；但“有效秩提高”
这一机制结果本身是稳定的，应当保留而不是抹掉。

### 3.2 世界模型预测指标

| 指标（方向） | `sadl_off` | `sadl_on` | 配对差值（on − off） | 改善/恶化/持平 | 单侧精确 p |
|---|---:|---:|---:|---:|---:|
| EMA normalized prediction MSE ↓ | 0.6276 ± 0.02191 | 0.6335 ± 0.01518 | +0.005865 ± 0.01665 | 1/4/0 | 0.8125 |
| EMA raw prediction MSE ↓ | 0.1772 ± 0.0172 | 0.1821 ± 0.01471 | +0.004836 ± 0.003228 | **0/5/0** | 1.0 |
| online latent normalized prediction MSE ↓ | 0.7980 ± 0.04684 | 0.7957 ± 0.04193 | -0.0023 ± 0.01814 | 1/4/0 | 0.5000 |
| online Z ↔ EMA Z MSE ↓ | 0.02364 ± 0.005669 | 0.02146 ± 0.004587 | **-0.002178 ± 0.001608** | 5/0/0 | 0.03125 |
| reward MSE ↓ | 0.1337 ± 0.01171 | 0.1357 ± 0.007571 | +0.002058 ± 0.008396 | 3/2/0 | 0.6875 |
| done BCE ↓ | 0.1224 ± 0.004544 | 0.1226 ± 0.00518 | +0.0002528 ± 0.003391 | 3/2/0 | 0.5625 |

**解读**：预注册 H2 判定 `no_stable_improvement`。归一化预测误差在 4/5 seeds
变差；原始预测 MSE 甚至在 5/5 seeds 变差（双向精确 p = 0.0625）。在线/EMA
对齐变好是唯一稳定改善的几何量，但它不代表对真值目标的预测更准确。

---

## 4. 阶段 2 结果：长预算 PPO 控制策略

![1M 步 PPO 的 held-out 成功率与 finetune SADL 配对效应](docs/images/ppo_long_budget.png)

> 左图菱形为均值 ± 样本 SD（n=5），空心点为每个配对 seed；右图连线为同一 seed
> 的 finetune SADL off/on 成功率。完整结果见
> [`experiments/jepa_ppo_staged/ppo_full/FORMAL_REPORT.md`](experiments/jepa_ppo_staged/ppo_full/FORMAL_REPORT.md)。

| Encoder 模式 | SADL | success_rate ↑（mean ± SD, n=5） | apples_eaten ↑ | return ↑ |
|---|---|---:|---:|---:|
| scratch | — | **0.860 ± 0.064** | 4.71 | 4.67 |
| frozen | off | 0.013 ± 0.030 | 1.36 | 0.45 |
| frozen | on | 0.000 ± 0.000 | 1.55 | 0.67 |
| finetune | off | **0.593 ± 0.128** | 3.70 | 3.49 |
| finetune | on | 0.447 ± 0.192 | 3.35 | 2.99 |

### 4.1 SADL 配对对比

| 模式 | 主指标 | 配对差值（on − off） | 改善/恶化/持平 | 单侧精确 p | 预注册判定 |
|---|---|---:|---:|---:|---|
| frozen | success_rate | -0.0133 ± 0.0298 | 0/1/4 | 1.0 | `no_stable_difference`（接近地板） |
| finetune | success_rate | **-0.1467 ± 0.2567** | 2/3/0 | 0.84375 | `no_stable_difference`（点估计偏负） |

### 4.2 三种 Encoder 策略对比

- **scratch**（0.860）明显高于 pretrained finetune（0.593 / 0.447）和 frozen；
  注意 scratch 的 Encoder 使用 5e-4 学习率，而 finetune 使用 1e-4，二者并非
  完全匹配预算的因果对照，只作参照。
- **finetune 明显优于 frozen**：在 off 和 on 两个 SADL 臂中，finetune 都
  5/5 seeds 高于 frozen，平均分别提高约 0.58 与 0.447。冻结的 400-step JEPA
  表示在该控制任务上可迁移性很弱；微调可以显著恢复可学习性。
- **SADL 对控制没有稳定增益**：在 finetune 上 3/5 seeds 变差，均值差 -0.147；
  frozen 上两臂都接近下限，无法支持 SADL 对冻结表示有效。不能把全零/地板
  解读成“SADL 对策略无效”，但在可学习的 finetune 条件下也没有看到正向收益。

---

## 5. 汇总：SADL 究竟改善了哪一层？

| 层级 | SADL 的可观察影响 | 结论 |
|---|---|---|
| **表征容量** | H/Z effective rank 5/5 提高（p=0.03125）；H top eigenvalue share 4/5 降低 | 有稳定的几何容量效应 |
| **表征可用性** | H 线性探针仅 4/5 提高（p=0.21875）；Z 探针 4/5 变差 | 未稳定转化为可读性 |
| **世界模型预测** | normalized MSE 4/5 变差（p=0.8125）；raw MSE 5/5 变差 | 未改善，原始误差稳定变差 |
| **在线/EMA 对齐** | online↔EMA Z MSE 5/5 降低（p=0.03125） | 有对齐效应，但不是预测收益 |
| **最终控制（frozen）** | 两臂接近 0 成功率；1M/2M 预算下仍基本不可学习 | 冻结表示是瓶颈，无法比较 |
| **最终控制（finetune）** | SADL on−off = -0.147（2/5 改善，p=0.84375） | 没有稳定收益，点估计偏负 |

**一句话**：SADL 是一个清楚可测的**表征容量调节器**；在这套 CNN JEPA 与
Snake 控制任务里，它没有稳定改善线性可读性、预测误差或最终策略。
“表示更不塌缩”不等于“预测更好”，更不等于“控制更好”。

---

## 6. 复现

### 6.1 环境与测试

```bash
pip install -e ".[dev]"          # NumPy + pytest 即可运行 JEPA/NumPy PPO
pip install -e ".[torch]"        # 可选：长预算 GPU PPO 需要 PyTorch + CUDA
pytest tests/test_cnn_architecture.py tests/test_ppo.py \
  tests/test_jepa_ppo_staged.py tests/test_ppo_torch.py -q
```

本展示分支的实际测试结果：`112 passed, 1 skipped`。

关键测试覆盖：

- CNN Encoder H、Projector Z、动作嵌入 Predictor 的前向/数值梯度；
- EMA Target Encoder stop-grad、Smooth-L1/MSE、reward/done 辅助头；
- PPO 冻结参数不变、微调更新 Encoder、JEPA 训练文件不引用 PPO 损失；
- 分阶段 runner、SADL 配对差值/符号检验、Torch 与 NumPy PPO 等价性。

### 6.2 快速 smoke

```bash
python examples/jepa_ppo_staged.py --preset smoke \
  --out-dir experiments/jepa_ppo_staged/smoke --overwrite
```

smoke 只检查流程和产物格式，不是有效对照；该小预算下 SADL 桥未触发，详见
[`docs/STAGED_JEPA_PPO.md`](docs/STAGED_JEPA_PPO.md)。

### 6.3 独立 JEPA 正式实验

协议与完整命令见
[`experiments/jepa_ppo_staged/formal/protocol.md`](experiments/jepa_ppo_staged/formal/protocol.md)；
核心入口：

```bash
python examples/jepa_ppo_staged.py \
  --out-dir experiments/jepa_ppo_staged/formal \
  --stages all --seeds 701,702,703,704,705 \
  --train-episodes 128 --train-ep-len 32 \
  --eval-episodes 32 --eval-ep-len 32 \
  --jepa-steps 400 --jepa-batch 128 --jepa-lr 0.001 \
  --lr-warmup 60 --lr-schedule cosine \
  --sigreg-weight 0.3 --sadl-weight 0.01 --eval-pred-samples 1024 \
  --ppo-steps 16384 --ppo-envs 8 --ppo-rollout 128 \
  --ppo-epochs 2 --ppo-minibatch 128 \
  --ppo-lr 0.0005 --ppo-encoder-lr 0.0001 \
  --ppo-eval-every 2 --ppo-eval-episodes 60 \
  --jobs 3 --overwrite
```

仅重跑长预算 PPO（使用已提交的正式 JEPA checkpoints）：

```bash
python examples/ppo_torch_formal.py \
  --jepa-dir experiments/jepa_ppo_staged/formal \
  --out-dir experiments/jepa_ppo_staged/ppo_full \
  --seeds 701,702,703,704,705 \
  --steps 1000000 --n-envs 32 --rollout 256 \
  --epochs 4 --minibatch 256 --lr 0.0005 --encoder-lr 0.0001 \
  --eval-every-updates 8 --eval-episodes 60 \
  --jobs 3 --device cuda --overwrite

python examples/jepa_ppo_staged_analysis.py \
  --out-dir experiments/jepa_ppo_staged/ppo_full
```

---

## 7. 目录

```text
tiny_jepa/
  cnn.py            CNN Encoder H + Projector Z + Action-Conditioned Predictor
  model.py          TinyJEPA(architecture="cnn")
  train.py          JEPA 训练：EMA target、SADL/SIGReg、reward/done、MSE/Smooth-L1
  sadl.py           SADL 供给侧正则（one-sided，只写 H 梯度）
  sigreg.py         SIGReg 需求正则
  ppo.py            纯 NumPy PPO（H-only encoder 接口，支持 frozen）
  ppo_torch.py      可选 Torch/GPU PPO（与 NumPy PPO 等价，用于长预算）
  staged.py         独立 JEPA → PPO 分阶段 runner、指标、并行 worker
examples/
  jepa_ppo_staged.py           分阶段 CLI（JEPA/PPO/续跑/并行）
  ppo_torch_formal.py          长预算 GPU PPO 对照
  jepa_ppo_staged_analysis.py  预注册判定、符号检验、报告
docs/STAGED_JEPA_PPO.md        方法、指标、运行与边界说明
docs/figures/make_readme_figures.py  本文两张图的生成脚本
experiments/jepa_ppo_staged/
  smoke/            流程验证
  sadl_bridge_check/ SADL 桥激活诊断（sadl_on 0.78 激活）
  formal/            5-seed 配对正式 JEPA 结果与 16k PPO 控制 assay
  ppo_full/          1M-step PPO 控制对照与正式报告
tests/               CNN/JEPA/PPO/Torch 数值与接口测试
```

### 关键交付物

- 完整方法与实现说明：[`docs/STAGED_JEPA_PPO.md`](docs/STAGED_JEPA_PPO.md)
- JEPA 预注册协议：[`formal/protocol.md`](experiments/jepa_ppo_staged/formal/protocol.md)
- JEPA 正式报告：[`formal/FORMAL_REPORT.md`](experiments/jepa_ppo_staged/formal/FORMAL_REPORT.md)
- 长预算 PPO 协议：[`ppo_full/protocol.md`](experiments/jepa_ppo_staged/ppo_full/protocol.md)
- 长预算 PPO 正式报告：[`ppo_full/FORMAL_REPORT.md`](experiments/jepa_ppo_staged/ppo_full/FORMAL_REPORT.md)
- 机器可读结果：[`formal/results.json`](experiments/jepa_ppo_staged/formal/results.json)、
  [`ppo_full/results.json`](experiments/jepa_ppo_staged/ppo_full/results.json)

---

## 8. 边界与限制

- 结论只适用于本架构、SnakeWorld 5-apple 任务与这里的预算；n=5 的最小
  单侧精确 p 为 0.03125，未作多重比较校正，不宣称外部有效性或因果性。
- JEPA 预算为 400×128，小于旧 MLP Stage-1 的 600×128×10；但 SADL 桥在本实验
  中 5/5 激活，不是 smoke 的“桥未触发”情形。
- 长预算 PPO 的 1M 步让 scratch/finetune 学起来；frozen 仍接近地板。对 frozen
  的 SADL 效应应视为**未判定**，而不是“无效应”。
- torch PPO 只是可选加速后端；原 NumPy PPO 保留为参考实现，两者在短预算
  frozen 对照中结果一致。
- 本展示分支是精简快照：保留本次分阶段实验所需的核心代码、测试、结果与
  JEPA checkpoints；旧仓库中与本次实验无关的历史实验、额外模块与旧 checkpoint
  未纳入（仅保留测试兼容所需的 `tiny_jepa/checkpoints/orby_v1.npz`）。
  完整上游见 [OpenSourceRulesz/tiny-jepa](https://github.com/OpenSourceRulesz/tiny-jepa)。

## License

MIT；源自 tiny-jepa，保留原 LICENSE。
