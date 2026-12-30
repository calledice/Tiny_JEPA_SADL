# Snake Stage 2 预注册协议：固定苹果贪吃蛇主环境上的 SADL 剂量-响应与桥激活探索（seeds 301–310）

状态：**预注册，先于任何 seeds 301–310 的训练或评估**（2026-12-30，分支 `feature/sadl`）。本文件、脚本与单测在首次运行 seeds 301–310 之前提交；旧冻结结果与代码（Stage 1、Orby 各阶段）不追溯修改。

## 0. 探索性背景披露（预注册之前）

Stage 1（`experiments/snake_sadl_stage1/`，seeds 201–210）结论为 `SNAKE_SADL_NO_STABLE_PRED_NORM_IMPROVEMENT`：在 `sigreg_weight=0.03` + `sadl_weight=0.01` 下，SADL 训练期桥激活比例均值仅 0.4208（seed 201 全程未激活），评估期仅 4/10 seeds 激活；相对 SIGReg 仅有 H 有效秩与 `k_exc` 的微弱稳定提升，主指标 `pred_norm_mse ↓` 与规划无稳定改善。驱动本阶段的观察是：桥梯度只在 `q > k` 时存在，而 Stage 1 的 SIGReg 强度使 `q` 与 `k_exc` 很接近（均值 0.2642 vs 0.2798），桥仅在部分 seed/阶段打开。

在预注册前，使用**未预注册的探索性屏幕**（不作为正式结论，正式 seeds 301–310 均为首次使用）选择了本阶段的剂量水平：

- `examples/snake_predictor_screen.py`（seed 201，无规划/部分含规划）：训练预算 600→2000/4000、`capacity="expanded"`、`pred_residual=True`、`action_aux=True`、`action_bias=True`、`pred_target="online_stop_grad"`、`rollout_steps=2`、`latent_dim=64` 等组合下，600 步均未稳定低于 copy（`pred_norm_mse ≈ 1.00–1.34`）；`default_2000` 在 seed 201 为 0.9870，但规划 0.583 < 随机参考 0.6667；`expanded_residual_action_aux_2000` 为 0.9581，但规划仅 0.292、方向探针 R² 为 −0.070。即更长预算/扩容默认配置并未改善 Snake 规划，故本阶段保持与 Stage 1 完全相同的 600 步、默认容量与默认预测器，只操纵正则强度这一变量。
- `examples/snake_sadl_arm_screen.py`（seed 201 全臂；seeds 202–204 取 `sigreg 0.03 / 0.1 / 0.3` × 有无 SADL 子集）：seed 201 上 `sigreg 0.03` 训练期桥激活 0.000，`sigreg 0.1` 为 0.287，`sigreg 0.3` 为 0.832；seeds 202–204 上 `sigreg 0.1` 为 0.735–0.860，`sigreg 0.3` 为 0.843–0.883；而 `sigreg_weight=0`（仅 SADL）桥激活恒为 0（需求侧塌缩，无梯度可施）。据此本阶段把 SIGReg 强度设为 0.03 / 0.1 / 0.3 三档，并在 0.1 档加入 SADL 强剂量 0.1 以观察 SADL 剂量效应。
- 脚本实现层另用丢弃 seed 299 做过一次 2 臂（baseline、sigreg_0p1_sadl）通路冒烟，不进入任何正式统计。

## 1. 研究问题

在 Snake 主环境上，**打开 SADL 桥（`q > k`）后，引入 SADL 给 JEPA 带来什么影响？**

1. 主问题：在桥打开的区间（`sigreg_weight=0.1`），`sigreg_0p1_sadl` 相对 `sigreg_0p1` 是否稳定改善单步归一化预测 `pred_norm_mse ↓`？
2. 描述性问题：SADL 对表示几何（H/Z 有效秩、top-eigen 份额、中心化能量份额）、容量（`k_exc`、`k_tr`）、探针可读性（头位置、方向、最近苹果）、价值头读出与潜空间规划（`planning_apples_per_episode ↑` 等）的影响如何随 SIGReg 强度（桥激活程度）和 SADL 权重变化？
3. 描述性问题：SADL 权重 0.01 → 0.1 在 `sigreg_weight=0.1` 下是否有剂量效应？

本阶段不把表示健康改善冒充最终任务效果；规划只作描述性报告。

## 2. 环境与数据（与 Stage 1 完全一致，代码事实）

- 主环境 `SnakeWorld`（`tiny_jepa/_snake.py`）：32×32 灰度画布；8×8 棋盘（每格 4px）；4 个绝对方向动作（反向忽略）；初始长度 3、头 (4,4)、朝右；`n_apples=5` 个苹果 reset 时按种子固定生成、吃掉不重生；全部吃完 `done_reason="all_apples"` 结束；撞墙/撞自己结束；结束后 `step` 为空操作。
- 数据（`collect_episodes`，与 Stage 1 相同的固定数据）：训练 128 episodes × 32 steps，`seed=12345`，`greedy_prob=0.8`；held-out 32 episodes × 32 steps，`seed=54321`，同策略；`valid (N,T)` mask 传入 `train_on_data`（padding 转移不采样）。
- 训练配置（与 Stage 1 相同，只改臂）：`steps=600`，`batch=128`，`lr=3e-4`，`reward_weight=2.0`，`dec_weight=0.25`，`variance_weight=1.0`，`rollout_steps=0`，`pred_residual=False`，`pred_target="ema"`，`capacity="default"`，`n_actions=4`；辅助头 `pellet_xy/agent_xy` 固定启用。
- 每臂每 seed 仅训练一次世界模型；评估、value head 与规划都在同一固定训练数据/held-out 上。

## 3. 臂（固定顺序；SADL 参数与 Stage 1 相同，仅剂量不同）

SADL 公共参数：`sadl_ridge=1e-3`，`sadl_snr=9.0`，`sadl_demand_alpha=0.5`，`sadl_eps=1e-6`；`lambda` 为 `sadl_weight`。

| 臂 | 训练参数 |
|---|---|
| `baseline` | 无额外正则（`train_on_data` 默认） |
| `sigreg_0p03` | `sigreg_weight=0.03` |
| `sigreg_0p03_sadl` | `sigreg_weight=0.03`，SADL `lambda=0.01`（Stage 1 `sigreg_sadl` 等价配置） |
| `sigreg_0p1` | `sigreg_weight=0.1` |
| `sigreg_0p1_sadl` | `sigreg_weight=0.1`，SADL `lambda=0.01`（**主对比处理臂**） |
| `sigreg_0p1_sadl_strong` | `sigreg_weight=0.1`，SADL `lambda=0.1`（SADL 强剂量，描述） |
| `sigreg_0p3` | `sigreg_weight=0.3` |
| `sigreg_0p3_sadl` | `sigreg_weight=0.3`，SADL `lambda=0.01` |

## 4. Seeds、健康检查与正式批

- 正式 seeds：`301–310`（10 个，全新）；健康检查 seed：`301`。
- 健康检查（`--healthcheck --out experiments/snake_sadl_stage2/healthcheck.json`）必须先通过全部自校验：
  - 8 臂齐全、每臂 1 run、history 行数 = 600、所有指标有限；
  - 非 SADL 臂（`baseline, sigreg_0p03, sigreg_0p1, sigreg_0p3`）历史无 `sadl` 字段；SADL 臂（含 `sadl` 的 4 臂）有 `sadl`/`q`/`k`；
  - 训练集存在 padding 且 `valid` mask 形状等于 `actions` 形状、held-out `valid` 形状正确；
  - 各臂 `sigreg_weight` 与上表一致（baseline 缺省 = 0.0）；
  - `greedy_reference` 在 24 个规划 episode 上全胜（`success_rate == 1.0`）；random / greedy 参考均跑满 24 episodes；动作直方图归一且长度 = 4。
- 正式批：seeds 301–310 × 8 臂 = 80 个世界模型；按 seed 外层、arm 内层顺序；正式结果需与健康检查 seed 301 在排除 timing 字段后字段级 exact（`max_abs_diff == 0.0`）。若代码哈希自健康检查后发生变化，必须重跑健康检查（脚本强制检查）。

## 5. 评估指标（与 Stage 1 诊断函数完全相同，均来自冻结的 `examples/snake_sadl_compare.py`）

### 5.1 表示 / SADL 桥诊断（held-out visited states）

`h_effective_rank ↑`、`z_effective_rank ↑`、`h_top_eigen_share ↓`、`z_top_eigen_share ↓`、`h_centered_energy_fraction ↑`、`z_centered_energy_fraction ↑`、`q_reg ↑`、`q_exc ↑`、`q ↑`、`k_exc ↑`、`k_tr ↑`、`k ↑`、`bridge_active`（评价时是否存在 q > k 缺口，方向中性）、`sadl_gap`（q−k 的正部平方相关量，方向中性/越小缺口越小）、`sadl_loss`、`sadl_uses_excitation`。评估正则器固定 `SADLRegularizer(SIGReg(latent_dim=32, m=128, seed=0))`。

### 5.2 预测与读出头（固定 held-out valid 转移样本）

`pred_seed=777` 有放回抽 `1024` 个 held-out valid 转移：`pred_mse_1step ↓`、`copy_latent_mse_1step ↓`、**`pred_norm_mse = pred_mse_1step / copy_latent_mse_1step ↓`（主指标）**；`pellet_err_px ↓`、`agent_err_px ↓`、`reward_mse ↓`、`reward_corr ↑`、`action_explained_latent_variance_fraction ↑`、`predictor_action_to_state_variance_ratio ↑`；线性探针（ridge `1e-2`，H/Z 各 7 目标，held-out R² ↑）。

### 5.3 规划（描述性，不参与主判定）

与 Stage 1 完全相同：`LatentValue`（`sigma=8.0`，`n_imagined=4000`，`max_rollout=5`，`steps=1500`，`batch=128`，`lr=1e-3`，`seed=0`，`hidden=64`，仅训练数据）；`latent_value_cem` 严格视图（仅 `encode` + `nets["pred"]`），`horizon=4`，`n_samples=64`，`n_elite=16`，`n_iters=3`，`gamma=1.0`，24 个固定 episode（`seed=9000..9023`，最多 32 步）；附 `random` 与特权 `greedy_reference` 参考。指标：`planning_apples_per_episode ↑`、`planning_success_rate ↑`、`planning_death_rate ↓`、`planning_mean_steps`（context）。

### 5.4 训练期统计

`train_bridge_active_fraction`（训练期 `bridge_active` 比例，方向中性）、`train_sadl_gap_max`（训练期 `sadl_gap` 最大值，方向中性）、`train_q_final`、`train_k_final`、`train_k_exc_final`、`train_uses_excitation_given_active`。

## 6. 主判据与判定规则（预注册，逐字执行）

主指标与主对比：`pred_norm_mse ↓`，配对比较 **`sigreg_0p1_sadl`（treatment）vs `sigreg_0p1`（reference）**，seeds 301–310；改善定义为 `reference − treatment > 1e-12`。

1. 若 10 seeds × 8 臂不完整、存在缺失/非有限指标或健康检查未通过 → verdict = `INCOMPLETE`，不给科学结论。
2. 桥激活预检（针对全部 4 个 SADL 臂）：若所有 SADL 臂所有 seed 的训练期 `bridge_active` 比例均为 0 **且** 评估期 `bridge_active == 0`（即从未出现 q > k 的梯度）→ verdict = `SNAKE_SADL_BRIDGE_INACTIVE`。
3. 否则，若主对比配对门通过：严格改善 seeds ≥ 8/10、平均改善 > 0、精确单侧符号翻转 p < 0.05 → verdict = `SNAKE_SADL_BRIDGE_OPEN_PRED_NORM_IMPROVES`。
4. 否则 → verdict = `SNAKE_SADL_BRIDGE_OPEN_NO_STABLE_PRED_NORM_IMPROVEMENT`。

其余全部对比（`sigreg_0p03_sadl` vs `sigreg_0p03`、`sigreg_0p3_sadl` vs `sigreg_0p3`、`sigreg_0p1_sadl_strong` vs `sigreg_0p1` 与 vs `sigreg_0p1_sadl`、各 SIGReg 臂 vs `baseline`、`sigreg_0p3_sadl` vs `sigreg_0p1_sadl`）与全部非主指标均只作描述性报告，使用同一 `paired_gate` 规则（≥8/10 严格改善、均值改善 > 0、精确单侧 p < 0.05），**不改变 verdict**；`planning_apples_per_episode ↑` 同理。

## 7. 诊断与剂量-响应报告（完整报告，不作门控）

- 逐臂 10 seeds 均值 ± 样本标准差与逐 seed 值：5.1–5.4 全部指标、规划与参考、数据统计。
- 桥激活剂量表：各臂 `n_seeds_train_bridge_active` / 平均 `train_bridge_active_fraction` / `n_seeds_eval_bridge_active` / 评估期 `q`、`k_exc`、`q − k`。
- SADL 效应随桥激活程度变化的描述性对照表（每个 SIGReg 档位的 SADL vs 无 SADL 的配对差值）。
- SADL 剂量对照（`sigreg_0p1_sadl_strong` vs `sigreg_0p1_sadl`）。
- 逐 seed `pred_norm_mse`、`h_effective_rank`、`k_exc`、`train_bridge_active_fraction`。

## 8. 冻结文件与 SHA-256（预注册时，首次运行 seeds 301–310 前）

- `tiny_jepa/_snake.py`: `8a7777a060711d7cb278557cc9b5cfc414570f09a8f2aeb9193a7cdbd60f4427`
- `tiny_jepa/train.py`: `b1f83e9b50c98a8e27e5fa2008c4bf9ea9213b1b3f779bd9faf3648e68991b31`
- `tiny_jepa/envs.py`: `35dc1689f4d946add9bfbbc300a7d96fcfa320f7a0ce27f76f053b8ecffba1b7`
- `tiny_jepa/__init__.py`: `2728900e300180d868bdbc998f44ca47f28698c4ea6583a0d880e533e1bdc6bd`
- `examples/snake_sadl_compare.py`: `843ec5315adb689af898d676e3e7aafea831af0193345f05d90446709fbdc0e5`
- `examples/snake_sadl_stage2.py`: `d4aafb2aff16f182bd37a3bb083e140b66a269aa5932756e5eb5534293921595`
- `tests/test_snake.py`: `0f2fc775503ff39ac95c6b1c526227399b6011f5ef91ae3b499df953bbe5168c`

说明：`examples/snake_sadl_compare.py` 为 Stage 1 冻结脚本，本阶段直接导入其诊断函数（未修改）；`tiny_jepa/train.py` 的哈希变化属 Stage 1 已披露的 `valid` mask 变更，本阶段未再修改任何 `tiny_jepa/` 文件。预注册后修改上述任一文件必须在报告中披露为 post-registration 变更并重新记录哈希。

## 9. 输出产物

目录 `experiments/snake_sadl_stage2/`：`protocol.md`、`healthcheck.json`、`healthcheck.log`、`results.json`、`run.log`、`summary_table.csv`、`per_seed_metrics.csv`、`bridge_dose_table.csv`、`report.md`、`make_summary.py`、`make_summary.log`。

探索性屏幕（未预注册）保留于：`examples/snake_predictor_screen.py`、`examples/snake_sadl_arm_screen.py`、`experiments/snake_sadl_explore/`。

## 10. 复现命令

```bash
# 环境与 Stage 1 单测
/c/ProgramData/miniforge3/python.exe -m pytest tests/test_snake.py -q

# 健康检查（seed 301，8 臂）
/c/ProgramData/miniforge3/python.exe examples/snake_sadl_stage2.py \
  --healthcheck --overwrite \
  --out experiments/snake_sadl_stage2/healthcheck.json \
  2>&1 | tee experiments/snake_sadl_stage2/healthcheck.log

# 正式批（seeds 301–310，80 个模型）
/c/ProgramData/miniforge3/python.exe examples/snake_sadl_stage2.py \
  --overwrite \
  --out experiments/snake_sadl_stage2/results.json \
  2>&1 | tee experiments/snake_sadl_stage2/run.log
```
