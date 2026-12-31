# 长预算 PPO 控制实验协议（在正式 JEPA checkpoints 上）

日期：2026-12-31（运行前写入）
分支：`jepa-sadl-staged`
目录：`experiments/jepa_ppo_staged/ppo_full/`
输入 JEPA：`experiments/jepa_ppo_staged/formal/jepa/<arm>/seed_<seed>/model.npz`

## 1. 目的

之前的 16,384-step PPO 太低预算（所有模式 held-out success=0），控制问题
`inconclusive_zero_success`。本实验在不改动 JEPA 表征/预测结果的前提下，
给 PPO 足够预算，重新回答：

> 在固定预训练 H Encoder 上，冻结/微调和 scratch 相比，以及 SADL on/off
> 对最终控制策略有没有可观察的差异？

## 2. 后端与等价性

纯 NumPy PPO 在 245,760 步下 25 个 run 需要数小时，无法在可接受时间内
完成多种子 × 多对抗实验。新增可选 `tiny_jepa/ppo_torch.py` 后端，只在
Torch/GPU 上执行相同：

- 环境：同一个 `VecSnake`、动作/奖励/curriculum、固定评估布局；
- Encoder：从正式 JEPA checkpoint 复制 CNN 主干到 `H`（不含 Projector）；
- Actor/Critic：与 NumPy 同 seed 正交初始化；
- PPO 目标、GAE、minibatch 顺序、Adam eps=1e-5、全局梯度裁剪、学习率；
- 策略采样 RNG 与 NumPy 同 seed 的 `default_rng([seed,0])`。

在正式实验前做了 16,384-step、seed 701、`frozen sadl_off` 的对照：Torch
后端与已提交的 NumPy PPO 的最终评估（success=0, apples_eaten=0.3667,
return=-0.6333, length=4.5）以及每个 update 的 `train_win_rate` 逐项完全
一致。因此本实验的控制预算差异归因于预算和后端加速，而不是 PPO 目标变化。
`tests/test_ppo_torch.py` 另验证了 Encoder 前向、actor/critic logits/
values、PPO loss/梯度和冻结/微调行为。

## 3. 固定预算与设置

### 3.1 PPO 配置（参考 recipe）

| 配置 | 值 |
|---|---:|
| 环境步数 | 1,000,000 |
| n_envs / rollout | 32 / 256 |
| updates（整数下取） | 122（实际 999,424 环境步） |
| epochs / minibatch | 4 / 256 |
| head lr / encoder_lr | 5e-4 / 1e-4（scratch encoder 随 head 5e-4） |
| gamma / GAE lambda / clip | 0.995 / 0.95 / 0.2 |
| vf_coef / ent_coef / max_grad | 0.5 / 0.003 / 0.5 |
| shaping / max_steps | 0.2 / 120 |
| curriculum / random layouts | True / True |
| actor/critic hidden | 128 |
| 评估 | 每 8 updates，30 个 held-out 5-apple 布局 × 2 = 60 episodes |
| seeds | 701–705（与 JEPA 配对） |
| encoder 模式 | scratch、frozen、finetune |
| SADL arms | sadl_off、sadl_on（每个 seed 的正式 JEPA checkpoints） |

选择 1,000,000 步而不是参考 245,760 步的依据（校准均使用不在正式配对
seeds 中的 policy seed 700）：

- frozen、sadl_on seed_703 的 245,760 步：held-out success=0；
- scratch 的 245,760 步：success=0（apples_eaten 2.13）；
- finetune 的 245,760 步：success=0.033（2/60 episodes，apples_eaten 1.70）；
- 1,000,000 步：scratch success=0.767，finetune success=0.600，
  frozen success=0；
- 2,000,000 步：frozen success=0.033（2/60 episodes，apples_eaten 1.67），
  说明冻结 Encoder 的样本效率明显更低，但并非严格为零。

因此 1M 是让 scratch/finetune 形成可比较控制性能的最低已校准预算；
frozen 若在正式 5 seeds 上仍接近零，只能记作“该预算下 frozen 控制不可
判定”，不能当作 SADL 无效。所有校准只用 seed 700（JEPA 权重 seed 703），
不参与正式 701–705 的配对统计。

### 3.2 实验矩阵

5 seeds × {scratch} ∪ {frozen, finetune} × {sadl_off, sadl_on}
= 25 个 PPO run。JEPA 权重不更新；frozen 模式不创建 encoder optimizer 且
跳过 encoder backward；finetune 用 encoder_lr=1e-4；scratch 使用同宽
CNN Encoder 新初始化（seed = policy_seed + 100003）。

## 4. 指标与预注册判定

- **控制主指标**：held-out `success_rate`（60 个固定 held-out episodes）。
- 辅助：`apples_eaten`、`return`、`length`。
- 对 frozen 与 finetune 分别做配对（同 seed 的 `sadl_on - sadl_off`）：
  均值 ± 样本标准差、改善/恶化/持平 seeds（n=5）、单侧精确符号翻转
  p 值（方向：success_rate 越高越好）。n=5 的最小单侧 p 为 0.03125。
- **稳定改善**：5/5 seeds 都提高且单侧 p≤0.05；若某模式两臂的 held-out
  success_rate 全部为 0，则该模式记 `inconclusive_zero_success`（不把
  0 当“无影响”）；若至少一侧有非零成功率但 5/5 不一致，则记
  `no_stable_difference`（按方向检查恶化则记录稳定变差）。
- frozen 与 finetune 分开报，不合并。scratch 只作描述性参照。
- 不重新检验 JEPA 的表征/预测结论；它们来自正式的 5-seed 结果，输入
  checkpoint 完全不变。

## 5. 运行命令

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

产物与正式目录相同：`config.json`、`results.json`、`REPORT.md`、
`FORMAL_REPORT.md`、`formal_summary.json`，以及
`ppo/<mode>/<arm>/seed_<seed>/run.json` 和 scratch 对应目录。
