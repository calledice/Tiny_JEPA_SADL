# Tiny-JEPA-SADL

### 从表征容量到任务收益：小型 JEPA 世界模型中的 SADL 机制验证

> 当前分支：`main`（项目总览）
>
> 本分支只负责介绍项目的目的、意义、三条研究线与阅读入口；可运行代码、实验配置和原始结果位于以下三条研究分支。

本项目围绕一个具体问题展开：**当 JEPA 世界模型的 Encoder 出现供给不足或表征坍缩时，SADL 能否修复表征，并把这种修复转化为可读性、预测、规划或控制收益？**

仓库以固定苹果贪吃蛇为最小可控测试环境，分别从架构与规划、分阶段表征到 PPO 控制、健康/坍缩区间对照三个角度开展独立验证。三条研究线共享同一个判断原则：

> **表征不坍缩，不等于预测更准确；预测更准确，不等于能规划；能规划，也不等于控制策略能获益。**

---

## 0. 项目目的

JEPA（Joint Embedding Predictive Architecture）在潜空间学习预测性表征，而不是重建像素。SADL（Supply–Demand Loss）指出：Projector 端受 SIGReg 约束，看起来正常，并不意味着 Encoder 的供给容量足以支撑下游需求。为此，本项目希望在可完全复现的小型任务中回答四个层层递进的问题：

1. **机制是否成立？** SADL 是否能提高 Encoder 的 excitation/canonical capacity 与有效秩，并降低供给—需求缺口？
2. **表征是否更好用？** 容量提升是否转化为线性探针可读性和更准确的世界模型预测？
3. **预测是否可用于决策？** 更好的预测能否支撑 CEM 潜空间规划或 PPO 控制？
4. **收益是否有边界？** 在健康训练与坍缩训练区间，SADL 是否表现出不同的、可预测的收益或代价？

为此，仓库把完整问题拆成三条互补的研究线，而不是只报告一个单一的“成功率”或“有效秩”。

---

## 1. 研究意义

### 1.1 方法层面：把“机制证据”和“任务收益”分开

SADL 的容量/有效秩指标是**机制指标**，不是任务指标。项目同时报告表征几何、世界模型预测、潜空间规划和策略成功率，避免把“有效秩提高”直接等同于“模型更有用”，也避免用单一负结果抹掉稳定的机制效应。

### 1.2 工程层面：给出可实践的边界

三条研究线反复验证了以下工程事实：

- **SADL 是有作用条件的正则项**：它在坍缩区间能修复 Encoder，但在健康区间可能过度约束预测子空间，应把 `sadl_weight` 当作需要验证的超参数。
- **冻结特征与微调特征要分开评估**：冻结的预训练 Encoder 可能几乎不能支撑控制，而允许微调后又可能体现出初始化与样本效率价值。
- **表示、预测、规划和控制是四个不同层级**：某一个层级的改善不会自动传导到下一层，瓶颈必须逐层定位。

### 1.3 实验层面：小型、可留出、可追溯的测试台

固定苹果、不重生、固定留出布局的贪吃蛇环境足够小，可以完成多种子配对、冻结/微调对照与完整统计，同时保留真实决策的困难。项目中同时保留负结果、零结果与条件收益，并公开逐 seed 结果与复现入口，为后续更大的 LeWM/ViT/视觉控制实验提供可对照的假设。

---

## 2. 三条研究分支

```mermaid
flowchart TB
    Q["核心问题：SADL 的容量修复能否转化为任务收益？"]
    Q --> A["feature/cnn-action-jepa<br/>标准 CNN JEPA：架构 · 预测 · 规划"]
    Q --> B["experiment/staged-jepa-sadl-ppo<br/>分阶段验证：JEPA → PPO"]
    Q --> C["zero2xlab_nano<br/>条件收益：健康 vs 坍缩"]
    A --> S["共同结论：表征容量 ≠ 可读性 ≠ 预测 ≠ 控制"]
    B --> S
    C --> S
```

### 2.1 `feature/cnn-action-jepa`：架构、预测与规划的主实验线

- **研究目标**：在固定苹果贪吃蛇上建立 Action-Conditioned CNN JEPA，并系统检验 SADL 对表征几何、世界模型预测和 CEM 潜空间规划的影响。
- **核心实现**：纯 NumPy 实现的 CNN Encoder（H）与 Projector（Z）显式分离，配合 EMA Target Encoder、动作嵌入残差 Predictor、reward/done 等辅助头，以及可选 SIGReg / SADL 正则。
- **实验规模**：8×8 棋盘、5 苹果、32×32 观测；完整预算 CNN 对照为 3 arms × 3 seeds（9/9 个模型完成），另有 Snake Stage 1–3 的多种子、剂量—响应和多配置预注册实验。
- **关键结果**：完整预算后 9/9 个 CNN 模型的 held-out 预测误差均低于 copy 基线，预测器明显收敛；但 CEM 规划每局平均只吃到 0.40–0.61 个苹果，仍低于随机策略的 0.667，成功率 0%。SADL 提高了 H/Z 有效秩与桥激活，但预测误差和规划指标没有稳定改善。
- **分支结论**：预测器可以训好，但规划仍是瓶颈；SADL 是明确的表征几何调节器，而不是稳定的任务性能提升器。

**入口**：[分支代码](https://github.com/calledice/Tiny_JEPA_SADL/tree/feature/cnn-action-jepa) · [完整 README](https://github.com/calledice/Tiny_JEPA_SADL/blob/feature/cnn-action-jepa/README.md)

### 2.2 `experiment/staged-jepa-sadl-ppo`：把观测、预测与控制拆开验证

- **研究目标**：固定“JEPA 先独立预训练，PPO 再读取 Encoder H”的两阶段协议，避免 PPO 梯度污染世界模型损失，并单独比较 frozen、fine-tune 与 scratch 三种控制路径。
- **核心实现**：在前述 CNN JEPA 基础上加入可选的 Torch/GPU PPO 后端，支持 1,000,000 环境步预算；Encoder 冻结与微调严格分离，JEPA 训练文件不包含 PPO 损失。
- **实验规模**：8×8 棋盘、5 苹果、5 个配对 seed（701–705）；JEPA 为 400 steps × batch 128，PPO 为 1M 环境步，共 25 个正式 PPO runs。
- **关键结果**：SADL 使 H/Z 有效秩 5/5 提高，但原始 EMA 预测 MSE 在 5/5 seed 上反而变差。留出成功率：scratch **0.860 ± 0.064**；frozen off/on 为 0.013/0.000；fine-tune off/on 为 0.593/0.447。fine-tune 的 SADL 配对差为 **−0.147 ± 0.257**（2/5 改善），没有稳定收益。
- **分支结论**：给足 PPO 预算后，scratch 仍然最强；冻结表示是控制瓶颈，微调能恢复可学习性，但 SADL 的容量提升没有稳定传导到控制。冻结臂接近地板时，其 SADL 效应应视为“未判定”，而不是“无效应”。

**入口**：[分支代码](https://github.com/calledice/Tiny_JEPA_SADL/tree/experiment/staged-jepa-sadl-ppo) · [完整 README](https://github.com/calledice/Tiny_JEPA_SADL/blob/experiment/staged-jepa-sadl-ppo/README.md)

### 2.3 `zero2xlab_nano`：健康区间与坍缩区间的条件收益

- **研究目标**：在同一小型 JEPA 中同时设置健康训练协议（standard）与诱发坍缩协议（stress），检查 SADL 的收益是否依赖训练区间，并区分预测改善与下游控制改善。
- **核心实现**：独立 PyTorch CNN JEPA + PPO；Encoder 输出 128 维 `h`，Projector 使用 BatchNorm 输出 `z`；比较 frozen 与 PPO fine-tune Encoder。科学模型训练与评测在之江实验室 `zero2xlab` 平台完成。
- **实验规模**：10×10 棋盘、4 个固定苹果、不重生；5 seeds × SADL on/off × standard/stress；最终评测为 30 个留出布局 × 60 局/seed。
- **关键结果**：
  - stress 区间：SADL 把 input capacity 从 **0.008 提到 0.167**（约 21×），有效秩从 **6.5 提到 9.9**；PPO 微调后成功率从 **13.3% 提高到 27.3%**。
  - standard 区间：SADL 虽提高容量，但使预测 MSE 与 10 步 rollout MSE 变差，微调成功率从 **76.7% 降到 57.3%**（配对 −19.3 ± 19.2 pp）。
  - 所有 frozen 变体成功率仅 0.0%–1.3%；最佳结果为 standard / 无 SADL / PPO 微调，**76.7 ± 10.5%**。
- **分支结论**：SADL 更像“坍缩修复器”而不是通用增益；它存在明确的容量—预测精度权衡，健康区间应谨慎设置 `sadl_weight`。

**入口**：[分支代码](https://github.com/calledice/Tiny_JEPA_SADL/tree/zero2xlab_nano) · [完整 README](https://github.com/calledice/Tiny_JEPA_SADL/blob/zero2xlab_nano/README.md) · [结果与证据](https://github.com/calledice/Tiny_JEPA_SADL/tree/zero2xlab_nano/runs/final)

---

## 3. 综合结论

| 问题 | 三条分支给出的共同回答 |
|---|---|
| SADL 是否影响表征几何？ | 是。有效秩、容量与桥激活在多个设置下稳定提高。 |
| 表征变好是否带来预测收益？ | 不稳定。部分设置下预测反而变差，存在容量—预测权衡。 |
| 预测改善是否能自动改善规划？ | 不能。预测器收敛时 CEM 规划仍可能低于随机策略。 |
| 容量提升是否能自动改善控制？ | 不能。冻结特征接近地板；微调有帮助，但 SADL 的净收益依赖区间。 |
| SADL 何时有价值？ | 在 Encoder 坍缩、供给不足时有修复价值；在健康表示上可能过度约束。 |
| 最稳妥的使用方式？ | 把 SADL 当作可诊断、可调权的表征正则；分别评估表征、预测、规划和控制，不能只看单一指标。 |

**项目总体判断**：SADL 的核心机制主张得到了表征层面的支持；但“更好的表征几何”不会自动变成“更好的预测、规划或控制”。本项目最重要的贡献之一，是把这个边界用可复现的对照实验清楚地展示出来。

---

## 4. 如何阅读

- **先看总体思路**：从本页第 0、1、3 节开始。
- **关心 CNN 架构、完整预算预测与 CEM 规划**：阅读 [`feature/cnn-action-jepa`](https://github.com/calledice/Tiny_JEPA_SADL/blob/feature/cnn-action-jepa/README.md)。
- **关心 JEPA 与 PPO 解耦、frozen vs fine-tune**：阅读 [`experiment/staged-jepa-sadl-ppo`](https://github.com/calledice/Tiny_JEPA_SADL/blob/experiment/staged-jepa-sadl-ppo/README.md)。
- **关心坍缩修复、健康区间代价、5-seed 逐 seed 证据**：阅读 [`zero2xlab_nano`](https://github.com/calledice/Tiny_JEPA_SADL/blob/zero2xlab_nano/README.md)。
- **只想看最直接的结论**：先读本页第 3 节，再进入对应分支核对结果表与限制。

> **口径提醒**：前两条分支基于 [OpenSourceRulesz/tiny-jepa](https://github.com/OpenSourceRulesz/tiny-jepa) 的 NumPy 核心，使用 8×8 / 5 苹果；`zero2xlab_nano` 是独立的 10×10 / 4 苹果 PyTorch 实验线。三条分支的环境、预算和统计口径不同，适合机制互证，不宜直接比较绝对数值或合并显著性结论。

---

## 5. 参考与许可

- **SADL 论文**：J. Sun et al., *SADL: On the Demand-Supply Geometry of Representation Collapse*, arXiv:2611.21596, 2026. <https://arxiv.org/abs/2611.21596>
- **SADL 官方代码**：[zju3dv/SADL](https://github.com/zju3dv/SADL)
- **上游基线**：[OpenSourceRulesz/tiny-jepa](https://github.com/OpenSourceRulesz/tiny-jepa)
- **零平台实验**：`zero2xlab_nano` 分支的科学模型训练与评测在之江实验室 `zero2xlab` 平台完成。
- **许可**：本项目采用 [MIT License](LICENSE)；前两条分支保留上游 tiny-jepa 的许可与归属，`zero2xlab_nano` 分支中的 SADL 参考代码遵循其上游 MIT License。
