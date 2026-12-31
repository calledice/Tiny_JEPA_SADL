# 基于贪吃蛇的 JEPA World Model 与 SADL 作用验证

- **日期**：2026-12-30
- **代码**：本分支根目录（原实验目录：`snake_world_model/`）
- **SADL 参考**：https://github.com/zju3dv/SADL（本实验使用 commit `193a50621ddfc47a5a5f07c5a93c700b2b22fefc`）

## 摘要

本项目在一个 10×10 的贪吃蛇环境中训练小型 JEPA 风格 world model，再把 world model 的 encoder 接到 PPO 上做控制。环境严格按“固定苹果、不重生、吃完即结束”实现：每局开始时生成 4 个苹果，局内位置不变，吃掉一个少一个，吃完最后一个即胜利，不再生成新苹果。

在此设置上，我做了 SADL 的 on/off 对照。为避免只在一个“健康训练”区间得出结论，我设置了两套 world model 训练协议：

- **standard**：batch 64、lr 1e-3、100 步 warmup；
- **stress**：batch 16、lr 3e-3、无 warmup，用于诱发表征坍缩。

主要发现：

1. 本地 SADL 实现与上游 `reference_excitation_free_energy` 在相同输入上数值一致（loss 与 bridge 的差为 0；见测试）。
2. 在 stress 协议下，无 SADL 的 encoder 出现明显低秩化；SADL 把 input capacity 从 0.008 提到 0.167（约 21 倍），有效秩从 6.5 提到 9.9。
3. 把 encoder 冻结后接 PPO，所有变体在留出布局上都接近 0%——SADL 提升了表征容量，但没有让冻结特征变成足够的控制表征。
4. 允许 PPO 微调 encoder 时，standard no SADL 为 76.7%，standard SADL 为 57.3%；而 stress 区间 SADL 把成功率从 13.3% 提到 27.3%。SADL 的收益集中在坍缩区间，在健康区间反而明显有害。

因此，本实验支持 SADL 的核心机制主张——**在 JEPA 中，projector 端看起来正常并不代表 encoder 供给充足；SADL 能提高 encoder 的 excitation/canonical capacity**——但它不是免费的性能提升：在本玩具任务中，SADL 改善了坍缩区间的下游微调控制，却没有改善健康区间的最终性能，也没有让冻结表征变得可用。

## 1. 环境与任务

### 1.1 规则

- 网格 10×10；蛇初始位于 `(5,5)`，身体为 `(5,4),(5,3)`，朝右。
- 每局 `reset` 时固定生成 4 个苹果；苹果不移动、不重生。
- 吃到苹果：蛇增长一格，奖励 +1；吃完全部 4 个苹果：奖励 +2，回合成功结束。
- 撞墙或撞身体：奖励 -1，回合失败结束。
- 每步 -0.01；最大 120 步。
- 反向动作视为无效转向（保持原方向），不直接判死。

### 1.2 观测与动作

观测是 7 个 10×10 二值通道：身体、头、苹果、上下左右 4 个朝向 one-hot。动作为上/下/左/右 4 个离散动作。

### 1.3 数据与布局划分

- 训练时每局随机抽 4 个苹果位置，局内固定；训练数据 220,003 条 transition、5,437 个 episode。
- 数据由 25% ε-random + 15% 全随机 episode 与最短路径启发式混合采集，训练数据胜率 86.3%。
- 评测使用 30 个完全留出的固定布局（索引 90–119）。
- 留出布局上的基线：随机策略成功率 13.7%（600 局），最短路径启发式 100%（600 局，平均 21.2 步）。

## 2. World model

### 2.1 结构

- Encoder：3 层 CNN（32/64/96 通道）+ LayerNorm，输出 128 维 `h`。
- Projector：`Linear-GELU-Linear-BatchNorm`，输出 128 维 `z`。BatchNorm 是 SADL 论文所针对的关键结构：它可以让 `z` 看起来被约束，而 `h` 的共享分量仍然坍缩。
- Predictor：动作 embedding + 2 层 MLP + residual，输入 `(z_t, a_t)`，输出 `ẑ_{t+1}`。
- Reward / done heads：从 `z` 预测即时奖励与终止概率。

### 2.2 训练目标

在长度为 8 的窗口上：

```
L_pred = || P(z_t, a_t) - sg(z_{t+1}) ||^2
L = L_pred + 0.5 L_reward + 0.5 L_done + λ_SIG SIGReg(z) + λ_SADL L_SADL
```

其中 `sg` 为 stop-gradient。SIGReg 为上游的 sketch isotropic Gaussian regularizer；SADL 为下述 supply-demand bridge。

### 2.3 SADL

对 `h,z ∈ R^{B×T×D}`，按上游 `reference_excitation_free_energy` 模式：

```
D0    = SIGReg(0)
q     = clip(1 - SIGReg(z)/D0, 0, 1)
c_z   = relative excitation capacity(z)
c_h   = relative excitation capacity(h)
c_hz  = finite-SNR canonical capacity(h -> z)
k     = min(c_h, c_hz)
q_tgt = sqrt(q * c_z)
L_SADL = [log(q_tgt + eps) - log(k + eps)]_+^2
```

参数使用上游默认：`λ_SIG=0.015`、`λ_SADL=0.01`、`ridge=1e-3`、`snr=9`、`demand_alpha=0.5`。由于上游 SIGReg 随窗口 batch 缩放并以 256 为全局 batch，本项目在小 batch 下把 SIGReg 乘以 `256/B` 以保持等效应力；参考一致性测试关闭该缩放后与上游逐项相等。

## 3. 实验设计

### 3.1 World model 协议

| 协议 | batch windows | lr | warmup | steps | 目的 |
|---|---:|---:|---:|---:|---|
| standard | 64 | 1e-3 | 100 | 1200 | 健康训练区间 |
| stress | 16 | 3e-3 | 0 | 800 | 诱发 encoder 坍缩 |

每个协议跑 SADL on/off × 5 seeds（0/1/2/3/4）。数据、网络、优化器、SIGReg 与种子完全相同，只切换 `--use-sadl`。

### 3.2 评测指标

- 单步/10 步 latent rollout MSE、latent cosine、reward MAE、done accuracy。
- Encoder / projector 的有效秩（Shannon effective rank）与 participation ratio。
- SADL 诊断：input capacity、canonical capacity、min-cut、target health、bridge。
- 线性探针：从冻结的 `h`/`z` 用 ridge regression 预测蛇头坐标、最近苹果相对向量、占用图；用线性分类器预测动作。

### 3.3 PPO

- 观测直接输入 encoder；actor/critic 为 2 层 MLP。
- 训练时每局随机固定苹果布局，使用距离势函数 shaping（系数 0.2）与苹果数量课程（1→2→3→4）。
- 训练日志中的 `eval` 使用较早的默认布局 8、9（属于训练布局），只作为监控，不进入最终结论。
- 最终结论使用 post-hoc 评测：30 个留出固定布局（90–119）循环 2 次，共 60 局；报告 deterministic argmax 成功率。
- 9 个变体 × 5 seeds（0–4）：
  - scratch PPO；
  - frozen encoder：standard/stress × SADL on/off；
  - PPO 微调 encoder（encoder lr 1e-4）：standard/stress × SADL on/off。

## 4. 结果

### 4.1 实现一致性

`tests/test_invariants.py` 在 `B=8,T=9,D=64` 的随机张量上，把本地 `SADLRegularizer` 与上游 `CanonicalCapacityMatching(mode='reference_excitation_free_energy')` 逐项比较。关闭 batch 尺度校准后，`loss`、SIGReg、input capacity、min-cut、target、bridge 的差均为 0（在 active-bridge 例子上 bridge=37.99，双方完全一致）；canonical capacity 的差约为 `6×10⁻⁶`，在测试容差内。这说明本项目的 SADL 容量项与桥接项不是“近似实现”。

### 4.2 World model（留出布局，5 seeds）

| 条件 | Pred MSE | Latent cos | h 有效秩 | Input capacity | SADL bridge | 10 步 rollout MSE | h 动作探针 |
|---|---:|---:|---:|---:|---:|---:|---:|
| standard / no SADL | 0.0757 ± 0.0041 | 0.967 ± 0.002 | 25.1 ± 0.7 | 0.030 ± 0.006 | 8.59 ± 1.30 | 0.292 ± 0.015 | 0.738 ± 0.042 |
| standard / SADL | 0.0952 ± 0.0043 | 0.953 ± 0.003 | 26.7 ± 0.8 | 0.373 ± 0.012 | 0.27 ± 0.03 | 0.407 ± 0.020 | 0.810 ± 0.038 |
| stress / no SADL | 0.1095 ± 0.0454 | 0.962 ± 0.017 | 6.5 ± 0.8 | 0.008 ± 0.002 | 13.09 ± 1.92 | 0.335 ± 0.089 | 0.971 ± 0.014 |
| stress / SADL | 0.1248 ± 0.0061 | 0.938 ± 0.008 | 9.9 ± 1.2 | 0.167 ± 0.008 | 0.87 ± 0.08 | 0.472 ± 0.032 | 0.950 ± 0.028 |

（表中 bridge 对 no SADL 组是诊断量，不进入优化。）

![World-model training curves](figures/fig_wm_training.png)

![Encoder rank](figures/fig_wm_rank.png)

![Latent rollout error](figures/fig_wm_rollout.png)

### 4.3 PPO（留出固定布局 90–119，5 seeds，每 seed 60 局）

| 策略 | 成功率 (%) | 平均吃到苹果 | 训练到 50% 胜率所需步数 |
|---|---:|---:|---:|
| PPO scratch | 68.0 ± 11.0 | 3.25 ± 0.31 | 142.0k |
| Frozen WM standard, no SADL | 0.0 ± 0.0 | 0.36 ± 0.05 | — |
| Frozen WM standard, SADL | 0.7 ± 1.5 | 0.61 ± 0.24 | — |
| Frozen WM stress, no SADL | 0.0 ± 0.0 | 0.25 ± 0.11 | — |
| Frozen WM stress, SADL | 1.3 ± 1.8 | 0.49 ± 0.22 | — |
| Fine-tune WM standard, no SADL | **76.7 ± 10.5** | 3.45 ± 0.22 | **93.4k** |
| Fine-tune WM standard, SADL | 57.3 ± 18.8 | 2.80 ± 0.56 | 96.3k |
| Fine-tune WM stress, no SADL | 13.3 ± 15.5 | 1.59 ± 0.60 | — |
| Fine-tune WM stress, SADL | **27.3 ± 8.0** | 1.99 ± 0.24 | — |

基线：随机策略 13.7%（600 局）；最短路径启发式 100%（600 局，平均 21.2 步）。

同 seed 配对比较（SADL − no SADL，微调 PPO）：

- standard：**−19.3 ± 19.2 个百分点**（5 个 seed 的差值：−23.3, −20.0, +13.3, −33.3, −33.3）
- stress：**+14.0 ± 16.4 个百分点**（5 个 seed 的差值：+6.7, +20.0, +20.0, −10.0, +33.3）

stress 的配对效应方向更一致（4/5 为正），standard 的配对效应方向更一致地负（4/5 为负）。

![PPO learning curves](figures/fig_ppo_curves.png)

![Final success](figures/fig_final_bars.png)

![Snake demo](figures/snake_demo.png)

### 4.4 主要观察

1. **SADL 确实在表征层面起作用。** stress 协议下，SADL 把 encoder 的 input capacity 从 0.008 提到 0.167（约 21 倍），有效秩从 6.5 提到 9.9（约 +52%）；standard 协议下 input capacity 从 0.030 提到 0.373（约 12 倍）。这与 SADL“补足 encoder 供给”的机制一致。
2. **SADL 不是没有代价。** 两个协议下，SADL 的 latent prediction MSE 和 10 步 rollout MSE 都变差（standard：0.076→0.095、0.292→0.407；stress：0.110→0.125、0.335→0.472）。在本玩具任务里，更高的 excitation/capacity 没有转化为更准确的 latent dynamics。
3. **冻结 encoder 不足以控制。** 所有 frozen 变体在留出布局上接近 0%。即使 SADL 提升了秩与容量，冻结的 `h` 仍不足以让一个小 PPO actor 学会吃苹果。这说明“表征不坍缩”不等于“表征对控制充分”。
4. **允许微调时，world model 预训练有提示性收益。** Fine-tune standard no SADL 的均值成功率为 76.7%，高于 scratch 的 68.0%；训练到 50% 训练胜率的平均步数为 93.4k vs 142.0k。由于只有 5 个 seed 且成功率 SD 较大（10.5 vs 11.0），最终成功率差异只能作为提示性证据；样本效率差异相对更清楚。总体看，world model 预训练主要提供的是更好的初始化，而不是必须冻结使用的特征。
5. **SADL 的收益集中在坍缩区间。** stress + fine-tune 时，SADL 把成功率从 13.3% 提到 27.3%（约 2.1 倍）；但在健康的 standard 区间，SADL 反而从 76.7% 降到 57.3%。因此，在本实验里 SADL 更像“坍缩修复器”，而不是“任何设置下都提升最终控制的通用增益”。

## 5. 讨论

SADL 的核心主张是：projector 端看起来被 SIGReg 约束住，并不代表 encoder 的供给足够；如果 encoder 的 excitation/canonical capacity 低于 endpoint demand，就应该直接对 encoder 加一侧惩罚。本项目在贪吃蛇 JEPA 上复现了这一机制：stress 训练下 encoder 明显低秩，SADL 把 input capacity 提升了一个数量级，并提高了有效秩。

但“修复表征”与“提升控制”之间还有两步：(i) 世界模型的预测是否仍然准确；(ii) 控制算法是否能利用这些特征。本实验里这两步都没有自动成立。SADL 提高了容量，却让 latent prediction 变差；冻结特征对所有变体都不足以支撑 PPO；只有允许 PPO 微调 encoder 时，world model 预训练才显示出提示性收益。这说明在本任务中，**world model 的主要价值是预训练初始化，而不是提供一个可直接冻结的控制表征**；SADL 的主要价值是**在坍缩发生时保住 encoder 的供给**，而不是无条件提高最终成功率。

一个合理的解释是：SADL 的默认权重（0.01）与容量目标是为较大模型/较大 batch 的 JEPA 设定的；在这个 128 维、10×10 的小模型上，强行把 input capacity 从 0.008 拉到 0.167 可能过度约束了预测子空间。标准区间里 SADL 的成功率从 76.7% 降到 57.3%，也符合“过度修正”的解释。若要把它用于这类小任务，应该把 `sadl_weight` 作为需要验证的超参数，而不是直接照搬默认值。

因此，本项目对 SADL 的验证结论是**有条件的肯定**：SADL 的供给-需求机制在表征层面确实生效，并且能在坍缩区间改善下游微调控制；但它不是免费的性能提升，在健康训练区间可能伤害预测与最终控制。这个结论比“SADL 有效/无效”的二元判断更符合数据。

## 6. 局限

- 这是 10×10 的小型 CPU 实验，不是 SADL 论文的 ViT/LeWM/INTACT 大规模复现；不能据此推断在 ImageNet 或高维控制任务上的效应量。
- 只有 5 个训练 seed；成功率还有 60 局/seed 的采样噪声，因此报告的是描述性 mean ± SD，不做强显著性声明。
- world model 的 encoder 是小型 CNN，SADL 的 batch/尺度校准是为小 batch 做的工程适配；虽然容量项与上游逐项一致，但整体训练动力学不等同于论文设置。
- PPO 的 shaping 与课程是训练技巧，评测本身不使用 shaping；它们会影响绝对成功率，但所有 PPO 变体共享同一套技巧。
- “冻结 encoder”实验测的是表征本身是否足以支撑控制；它不等价于“world model 没有用”，因为允许微调时预训练表征仍可提供初始化。

## 7. 复现

从仓库根目录运行；先按 README 的 6.2 节重建 `data/*.npz`。

```bash
python -m pip install -r requirements.txt
python tests/test_invariants.py
SEEDS="0 1 2 3 4" bash run_final_wm.sh
SEEDS="0 1 2 3 4" bash run_final_ppo.sh

for d in runs/final/ppo_*_s*; do
  python src/evaluate_policy.py --checkpoint "$d/final.pt" \
    --out "$d/posthoc_eval.json" --episodes 60 --seed 123
done
python src/summarize.py
python src/plot_results.py
python src/make_demo.py \
  --checkpoint runs/final/ppo_ft_std_nosadl_s0/final.pt \
  --out figures/snake_demo.gif
```

环境：Python 3.12，PyTorch 2.16 CPU，32 核 CPU，无 GPU。所有随机种子在脚本中显式设置；最终结果为 5 seeds。

本分支已提交 20 个 world model 与 45 个 PPO 的逐 seed `metrics.json`、`analysis.json` / `posthoc_eval.json` 与 `history.json`，可直接重算汇总表和主要图表；证据说明与不纳入 Git 的原始产物见 [`runs/final/README.md`](runs/final/README.md)。

## 8. 参考

- Junhan Sun, Yigui Feng, Mingzhe Liu, Haoyan Xu, Lei Ye, Ziqi Han, Hanru Bai, Yanzhao Zhang, Hao Zhao, Guofeng Zhang. *SADL: On the Demand-Supply Geometry of Representation Collapse*. arXiv:2611.21596, 2026. https://arxiv.org/abs/2611.21596
- 官方代码：https://github.com/zju3dv/SADL （MIT License；参考实现副本见 `third_party/sadl_reference/`）
- SIGReg / LeWM 背景实现来自 SADL 仓库所引用的 stable-worldmodel / LeWM 生态；本项目只复制了 SADL 的 MIT 许可参考文件用于一致性测试。
