# Tiny-JEPA-SADL

### 小规模 JEPA 世界模型 + SADL：从 Encoder 容量到 PPO 控制的消融实验

> 展示分支：`zero2xlab_nano`
>
> **科学模型训练与评测在之江实验室 `zero2xlab` 平台完成。**
>
> 本分支在 10×10 固定苹果贪吃蛇上训练一个 Torch CNN JEPA 世界模型，并把 Encoder 接入 PPO。它重点回答：**SADL 对 Encoder 容量、世界模型预测、冻结特征控制和微调控制分别有什么影响？**

本项目是 [Tiny-JEPA-SADL](https://github.com/calledice/Tiny_JEPA_SADL) 的一条独立 Snake 实验线，SADL 机制对照 [zju3dv/SADL](https://github.com/zju3dv/SADL)。本分支使用 **10×10 棋盘、4 个固定苹果、5 个 seed、PyTorch CNN**，与仓库内 8×8 / 5 苹果的 NumPy CNN 分支属于不同实验口径，绝对数值不可直接混用。

---

## 0. 核心结论

**SADL 的供给—需求机制在表征层面确实生效，但下游收益是条件性的：它修复坍缩区间的 Encoder，却不能无条件提升健康区间的预测与控制。**

1. **实现一致**：关闭 SIGReg 的小 batch 尺度校准后，本地 SADL 与上游 `reference_excitation_free_energy` 在 active-bridge 输入上的 loss、SIGReg、input capacity、min-cut、target、bridge 绝对差为 0；canonical capacity 差约 `6×10⁻⁶`，在测试容差内。
2. **表征容量明显提高**：stress 协议下，SADL 把 input capacity 从 **0.008 提到 0.167（约 21×）**，Encoder 有效秩从 **6.5 提到 9.9**；standard 协议下 input capacity 从 **0.030 提到 0.373（约 12×）**。
3. **预测没有同步获益**：两个协议下，SADL 的 latent prediction MSE 与 10 步 rollout MSE 都变差。更高容量不是免费的预测增益。
4. **冻结特征不足以支撑控制**：所有 frozen 变体的留出集成功率只有 **0.0%–1.3%**；Encoder 不坍缩并不等于它对控制充分。
5. **微调时 SADL 呈现明显区间依赖**：健康 standard 区间从 **76.7% 降到 57.3%**（配对 **−19.3 ± 19.2 pp**）；坍缩 stress 区间从 **13.3% 升到 27.3%**（配对 **+14.0 ± 16.4 pp**）。
6. **本实验最佳方案**：standard / 无 SADL / PPO 微调 Encoder，留出集成功率 **76.7 ± 10.5%**；达到 50% 训练胜率平均 **93.4k 步**，少于 scratch PPO 的 **142.0k 步**（最终成功率相对 scratch 的 68.0% 仅有提示性优势）。

> 结论口径：5 个配对 seed、每 seed 60 局留出评测；报告的是 mean ± SD，不做强显著性声明。

---

## 1. 架构

```mermaid
flowchart LR
    X["观测 x_t<br/>7×10×10"] --> E["CNN Encoder<br/>H = 128"]
    E -->|"h_t"| P["Projector<br/>→ Z = 128"]
    E -. "可选 SADL：供给侧约束" .-> S["SADL(H, sg Z)"]
    P -->|"z_t"| S
    P -->|"z_t"| PR["动作条件 Predictor<br/>z_t, a_t → ẑ_{t+1}"]
    A["动作 a_t"] --> PR
    ZT["目标编码 z_{t+1}<br/>stop-grad"] --> L["JEPA 预测损失<br/>+ reward / done heads"]
    PR --> L
    E -. "阶段 2 只读取 Encoder H" .-> PPO["PPO Actor-Critic<br/>frozen / fine-tune"]
    A --> PPO
```

- **Encoder（H）**：3 层 CNN（32/64/96 通道）+ LayerNorm，输出 **128 维** `h`。
- **Projector（Z）**：`Linear → GELU → Linear → BatchNorm`，输出 **128 维** `z`；BatchNorm 是 SADL 针对的关键结构。
- **Predictor**：动作 embedding + 2 层 MLP + residual，输入 `(z_t, a_t)`，输出 `ẑ_{t+1}`。
- **辅助头**：reward 与 done 预测，均从 `z` 读取。
- **PPO**：只读取预训练 Encoder 主干 `h`；`frozen` 冻结 Encoder，`fine-tune` 以 `encoder_lr=1e-4` 微调，`scratch` 重新初始化。

训练目标（窗口长度 8）：

```text
L_pred = || P(z_t, a_t) - sg(z_{t+1}) ||²
L = L_pred + 0.5 L_reward + 0.5 L_done + λ_SIG SIGReg(z) + λ_SADL L_SADL
```

SADL 使用上游 `reference_excitation_free_energy` 形式：

```text
D0    = SIGReg(0)
q     = clip(1 - SIGReg(z)/D0, 0, 1)
c_z   = relative excitation capacity(z)
c_h   = relative excitation capacity(h)
c_hz  = finite-SNR canonical capacity(h → z)
k     = min(c_h, c_hz)
q_tgt = sqrt(q * c_z)
L_SADL = [log(q_tgt + eps) - log(k + eps)]_+²
```

默认参数沿用上游：`λ_SIG=0.015`、`λ_SADL=0.01`、`ridge=1e-3`、`snr=9`、`demand_alpha=0.5`。由于上游 SIGReg 以 256 为全局 batch 设计，本项目对小 batch 乘以 `256/B` 做等效应力适配；一致性测试关闭该缩放后与上游逐项比较。

---

## 2. 实验设计

### 2.1 任务与数据

- **环境**：10×10 棋盘；蛇初始位于 `(5,5)`，朝右，身体占 `(5,4),(5,3)`。
- **苹果规则**：每局生成 4 个苹果，位置局内固定、不重生；吃完 4 个即成功，撞墙或撞身体失败；最多 120 步。
- **观测 / 动作**：7 个 10×10 二值通道（身体、头、苹果、4 个朝向 one-hot）；上/下/左/右 4 个离散动作；反向动作视为无效转向。
- **训练数据**：220,003 条 transition、5,437 个 episode，随机固定苹果布局；采集策略为 25% ε-random + 15% 全随机 episode 与最短路径启发式混合，训练数据胜率 86.3%。
- **留出评测**：30 个完全留出的固定布局（索引 90–119）。随机基线 **13.7%**（600 局）；最短路径启发式 **100%**（600 局，平均 21.2 步）。

### 2.2 World model 协议

| 协议 | batch windows | lr | warmup | steps | 目的 |
|---|---:|---:|---:|---:|---|
| standard | 64 | 1e-3 | 100 | 1200 | 健康训练区间 |
| stress | 16 | 3e-3 | 0 | 800 | 诱发 Encoder 坍缩 |

每个协议运行 SADL on/off × 5 个 seed（0–4）；数据、网络、优化器、SIGReg 与 seed 保持一致，只切换 `--use-sadl`。

### 2.3 PPO 协议

- 9 个变体 × 5 seeds：scratch；2 个协议 × SADL on/off 的 frozen Encoder；2 个协议 × SADL on/off 的 fine-tune Encoder。
- PPO 训练 **245,760 环境步**，32 envs × rollout 256；`lr=5e-4`、`encoder_lr=1e-4`、`γ=0.995`、`GAE λ=0.95`、`clip=0.2`、`ent_coef=0.003`。
- 训练使用距离势函数 shaping（0.2）和苹果数量课程（1→4）；评测始终为 4 苹果且不使用 shaping。
- 训练日志里的 `eval` 使用布局 8、9（属于训练布局），只作监控。**最终结论使用 post-hoc 评测**：30 个留出布局循环 2 次，共 60 局/seed，报告 deterministic argmax 成功率。

---

## 3. 结果：表征与预测

![SADL 对世界模型训练的影响](figures/fig_wm_training.png)

均值 ± 样本标准差（n=5）；↓ 越小越好，↑ 越大越好：

| 条件 | 预测 MSE ↓ | Latent cos ↑ | h 有效秩 ↑ | Input capacity ↑ | SADL bridge | 10 步 rollout MSE ↓ | h 动作探针 acc ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| standard / 无 SADL | **0.0757 ± 0.0041** | **0.967 ± 0.002** | 25.1 ± 0.7 | 0.030 ± 0.006 | 8.59 ± 1.30 | **0.292 ± 0.015** | 0.738 ± 0.042 |
| standard / SADL | 0.0952 ± 0.0043 | 0.953 ± 0.003 | 26.7 ± 0.8 | **0.373 ± 0.012** | 0.27 ± 0.03 | 0.407 ± 0.020 | 0.810 ± 0.038 |
| stress / 无 SADL | **0.1095 ± 0.0454** | **0.962 ± 0.017** | 6.5 ± 0.8 | 0.008 ± 0.002 | 13.09 ± 1.92 | **0.335 ± 0.089** | 0.971 ± 0.014 |
| stress / SADL | 0.1248 ± 0.0061 | 0.938 ± 0.008 | **9.9 ± 1.2** | **0.167 ± 0.008** | 0.87 ± 0.08 | 0.472 ± 0.032 | 0.950 ± 0.028 |

> 表中 bridge 对无 SADL 组是诊断量，不进入其优化目标。

**读表要点：**

- stress 区间出现明显低秩化；SADL 把 h 有效秩从 6.5 提到 9.9（约 +53%），input capacity 提高约 21 倍，机制上符合“补足 Encoder 供给”。
- standard 区间本来较健康，SADL 仍将 input capacity 提高约 12 倍，但有效秩只从 25.1 提到 26.7，容量提升并未转化为更准确的 latent dynamics。
- 两个区间下，SADL 的预测 MSE 与 10 步 rollout MSE 都变差，说明这里存在明确的**容量—预测精度权衡**。

![Encoder 有效秩](figures/fig_wm_rank.png)

![10 步 latent rollout 误差](figures/fig_wm_rollout.png)

---

## 4. 结果：PPO 控制

| 策略 | Seeds | 成功率 ↑ | 平均吃到苹果 ↑ | 训练到 50% 训练胜率所需步数 |
|---|---:|---:|---:|---:|
| PPO scratch | 5 | 68.0 ± 11.0% | 3.25 ± 0.31 | 142.0k |
| Frozen WM standard / 无 SADL | 5 | 0.0 ± 0.0% | 0.36 ± 0.05 | — |
| Frozen WM standard / SADL | 5 | 0.7 ± 1.5% | 0.61 ± 0.24 | — |
| Frozen WM stress / 无 SADL | 5 | 0.0 ± 0.0% | 0.25 ± 0.11 | — |
| Frozen WM stress / SADL | 5 | 1.3 ± 1.8% | 0.49 ± 0.22 | — |
| **Fine-tune WM standard / 无 SADL** | 5 | **76.7 ± 10.5%** | **3.45 ± 0.22** | **93.4k** |
| Fine-tune WM standard / SADL | 5 | 57.3 ± 18.8% | 2.80 ± 0.56 | 96.3k |
| Fine-tune WM stress / 无 SADL | 5 | 13.3 ± 15.5% | 1.59 ± 0.60 | — |
| Fine-tune WM stress / SADL | 5 | **27.3 ± 8.0%** | 1.99 ± 0.24 | — |

### 4.1 同 seed 配对：SADL − 无 SADL（fine-tune）

| 区间 | 配对差值（pp） | 逐 seed 差值（pp） | 方向 |
|---|---:|---|---|
| standard | **−19.3 ± 19.2** | −23.3, −20.0, +13.3, −33.3, −33.3 | 4/5 为负 |
| stress | **+14.0 ± 16.4** | +6.7, +20.0, +20.0, −10.0, +33.3 | 4/5 为正 |

- standard 区间中，SADL 的默认权重伤害了最终控制；模型容量更高，但预测更差、最终成功率更低，符合“过度修正”的解释。
- stress 区间中，SADL 对坍缩 Encoder 有修复作用，使成功率约翻倍；但绝对水平（27.3%）仍远低于健康区间无 SADL 的最佳结果（76.7%）。

![PPO 学习曲线](figures/fig_ppo_curves.png)

![最终留出成功率](figures/fig_final_bars.png)

---

## 5. 汇总：SADL 究竟改善了哪一层？

| 层级 | 可观察结果 | 结论 |
|---|---|---|
| **表征容量** | stress：capacity 0.008→0.167、有效秩 6.5→9.9；standard：capacity 0.030→0.373 | 机制明确生效 |
| **世界模型预测** | 两个协议下 prediction MSE、10 步 rollout MSE 均变差 | 未改善，有代价 |
| **冻结特征控制** | 所有 frozen 变体成功率 0.0%–1.3% | 不足以支撑控制 |
| **微调控制 / standard** | 76.7%→57.3%，配对 −19.3 pp，4/5 seeds 为负 | 健康区间有害 |
| **微调控制 / stress** | 13.3%→27.3%，配对 +14.0 pp，4/5 seeds 为正 | 坍缩区间修复 |

**一句话**：本实验支持 SADL 是有效的 **Encoder 容量/有效秩调节器与坍缩修复器**，但不支持“任何设置下都提升预测或控制”的通用增益；`sadl_weight` 应作为需要验证的超参数，而不是直接照搬默认值。

---

## 6. 复现

### 6.1 环境与测试

```bash
python -m pip install -r requirements.txt
python tests/test_invariants.py
# 预期输出：all invariants passed
```

训练和评测脚本使用 Python 3.12 + PyTorch CPU；原实验在无 GPU 的 32 核 CPU 节点完成。`einops` 是上游参考实现做数值一致性测试所需的依赖，已列入 `requirements.txt`。

测试覆盖：

- 苹果不重生、吃完最后一个立即胜利、观测通道契约；
- 本地 `SADLRegularizer` 与上游 `CanonicalCapacityMatching(mode="reference_excitation_free_energy")` 的数值一致性，且测试主动触发 active bridge。

### 6.2 生成数据

```bash
python src/collect_data.py \
  --out data/train_rand.npz --transitions 220000 --seed 4 \
  --layout-ids 0 --max-steps 120 --epsilon 0.25 \
  --random-episode-prob 0.15 --random-layouts

python src/collect_data.py \
  --out data/eval.npz --transitions 30000 --seed 3 \
  --layout-ids 90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119 \
  --max-steps 120 --epsilon 0.25 --random-episode-prob 0.15
```

### 6.3 训练与评测

```bash
# 20 个 world model：2 协议 × SADL on/off × 5 seeds
SEEDS="0 1 2 3 4" bash run_final_wm.sh

# 45 个 PPO：9 变体 × 5 seeds
SEEDS="0 1 2 3 4" bash run_final_ppo.sh

# 留出布局 post-hoc 评测
for d in runs/final/ppo_*_s*; do
  python src/evaluate_policy.py --checkpoint "$d/final.pt" \
    --out "$d/posthoc_eval.json" --episodes 60 --seed 123
done

# 从逐 seed JSON 重算表格与图
python src/summarize.py
python src/plot_results.py
```

复现 demo 还需要训练得到的 checkpoint：

```bash
python src/make_demo.py \
  --checkpoint runs/final/ppo_ft_std_nosadl_s0/final.pt \
  --out figures/snake_demo.gif
```

---

## 7. 目录与证据

```text
src/
  snake_env.py            10×10 固定苹果贪吃蛇环境
  collect_data.py         离线随机 + 启发式轨迹采集
  models.py               Encoder / Projector / Predictor / SIGReg / SADL
  train_world_model.py    standard / stress × SADL on/off
  analyze_wm.py           rollout、误差、有效秩与线性探针
  ppo.py                  PPO，frozen / fine-tune Encoder
  evaluate_policy.py      deterministic / stochastic 留出评测
  summarize.py            汇总最终运行
  plot_results.py         生成图表
  make_demo.py            生成贪吃蛇演示 GIF
tests/test_invariants.py  环境契约 + SADL 数值一致性测试
third_party/sadl_reference/  上游 MIT 许可参考实现
data/                     数据生成说明与元数据
figures/                  结果图与 demo
runs/final/
  results_summary.json    汇总结果（mean ± SD、配对差值）
  results_tables.md       可直接引用的 Markdown 结果表
  wm_*_s{0..4}/           逐 seed：metrics.json、analysis.json、history.json
  ppo_*_s{0..4}/          逐 seed：metrics.json、posthoc_eval.json、history.json
REPORT.md                 完整中文实验报告
```

最终运行共 **65 个**（20 个 world model + 45 个 PPO），其轻量逐 seed 结果文件已随分支提交，可重新生成汇总表和主要图表。详见 [`runs/final/README.md`](runs/final/README.md)。

**关键入口：**

- 完整报告与讨论：[`REPORT.md`](REPORT.md)
- 机器可读汇总：[`runs/final/results_summary.json`](runs/final/results_summary.json)
- 结果表：[`runs/final/results_tables.md`](runs/final/results_tables.md)
- 原始运行证据说明：[`runs/final/README.md`](runs/final/README.md)

> 为控制仓库体积，原始 `.npz` 数据、`*.pt` checkpoint 与完整日志保留在实验环境，不纳入 Git；复现 demo 需要对应 checkpoint。仓库内已提交的逐 seed 指标、分析、评测与训练历史可重算报告表格和主要分析图。

---

## 8. 边界与限制

- 这是 **10×10、128 维、小型 CPU CNN** 的机制验证，不是 SADL 论文在 ViT / LeWM / INTACT 上的大规模复现；不能直接外推其效应量。
- 只有 **5 个 seed、每 seed 60 局留出评测**；成功率 SD 较大，配对结果仅作描述性统计，不做强显著性结论。
- SIGReg 的 `256/B` 小 batch 校准是工程适配；虽然 SADL 的容量/桥接项与上游逐项一致，但整体训练动力学不等同于论文设置。
- 训练时的 shaping 与苹果数量课程影响绝对成功率；所有 PPO 变体共享同一套训练设置，最终评测不使用 shaping。
- Frozen Encoder 接近 0% 只说明“该预训练表示直接冻结后不足以支撑本任务控制”，不等价于“world-model 预训练无用”；允许微调时，standard 无 SADL 体现了初始化和样本效率优势。
- 本分支与仓库内 8×8 / 5 苹果的 NumPy CNN 分支在环境、数据规模、网络框架和预算上均不同，只适合分别阅读、机制互证，不能直接合并绝对数值。
- 本分支结果全部来自 `zero2xlab` 平台保存的最终运行汇总与逐 seed 证据；原始实验目录保留完整数据、checkpoint 和日志。

---

## 9. 参考

- SADL 官方代码：[zju3dv/SADL](https://github.com/zju3dv/SADL)，commit `193a50621ddfc47a5a5f07c5a93c700b2b22fefc`（MIT License；参考实现副本见 [`third_party/sadl_reference/`](third_party/sadl_reference/)）。
- J. Sun et al., *SADL: On the Demand-Supply Geometry of Representation Collapse*, arXiv:2611.21596, 2026. <https://arxiv.org/abs/2611.21596>。
- 本仓库其他展示分支：[`feature/cnn-action-jepa`](https://github.com/calledice/Tiny_JEPA_SADL/tree/feature/cnn-action-jepa)、[`experiment/staged-jepa-sadl-ppo`](https://github.com/calledice/Tiny_JEPA_SADL/tree/experiment/staged-jepa-sadl-ppo)。

## Demo

![Snake demo](figures/snake_demo.gif)
