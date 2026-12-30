# Snake Stage 1 预注册协议：固定苹果贪吃蛇主环境上的 SADL 接入与基线对照（seeds 201–210）

状态：**预注册，先于任何 seeds 201–210 的训练或评估**（2026-12-30，分支 `feature/sadl`）。本文件、脚本与单测在首次运行 seeds 201–210 之前提交；旧冻结结果与代码不追溯修改。

工程披露：协议撰写前曾用 seed 200 做过一次未预注册的实现层 dry-run（`--healthcheck` 通路自检，结果未入库、不进入正式批）；正式 seeds 201–210 均为首次使用，健康检查 seed 201 不在 dry-run 中出现。

## 1. 研究问题与背景

项目主环境切换为 `SnakeWorld`（`tiny_jepa/_snake.py`）：**苹果在 episode 开始时固定生成，吃一个少一个，吃完全部生成苹果即结束（`all_apples`），不再重新生成**；撞墙/撞自己（`wall`/`self`）也结束。本阶段验证三件事：

1. 蛇环境 + 变长 episode `valid` mask 能否正确接入 `train_on_data`（单步/奖励/rollout 采样不得采到 padding）；
2. 在 Snake 主环境上，baseline 是否出现 SADL 所针对的表示/需求缺口（q 与 k 的桥激活预检）；
3. 在论文 Table 7 几何配置下，SIGReg+SADL 相对 SIGReg 对预测误差、表示健康与规划读出的影响。

本阶段不把表示健康改善冒充最终任务效果；规划只作描述性报告。

## 2. 环境定义（代码事实）

- 画布 32×32 float32 灰度；棋盘 `grid=8`（每格 4px，内块 3×3 + 1px 间隔）；背景 0.0，身体 0.5，苹果 0.8，蛇头 1.0。
- 动作 4 个：0=上、1=下、2=左、3=右（绝对方向）；反向动作被忽略（保持原方向前进）。
- 初始蛇长 3，头在 (4,4)，身体 (4,3),(4,2)，朝右；`n_apples=5` 个苹果在 reset 时从空格中按种子无放回抽取，整个 episode 固定不变、吃掉后不重生。
- 步进：吃到苹果 reward=+1、`shaped=+1`；撞墙或撞自身（尾巴格会腾出，不计碰撞）reward=-1、`shaped=-1`；其余 `shaped=clip(0.2*(d_before-d_after), -0.2, 0.2)`，d 为蛇头到最近剩余苹果的曼哈顿格距。全部苹果吃完 `done_reason="all_apples"`；结束后 `step` 为空操作（reward 0、画面不变）。
- `collect_episodes` 返回 Orby 兼容键 `frames, actions, rewards, shaped, pellet, agentxy`（`pellet_xy`/`agent_xy` 为别名），外加 `valid (N,T) bool`（仅真实转移为 True）、padding（重复末帧、动作 0、奖励 0）与状态标签（`head_rc, dir_rc, length, nearest_apple_rc, apples_left`）。

## 3. 固定数据与训练配置（所有臂相同）

- 数据（`tiny_jepa._snake.collect_episodes`）：
  - 训练：`128` episodes × `32` steps，`seed=12345`，`greedy_prob=0.8` 贪婪/随机混合策略，`grid=8`，`n_apples=5`；
  - held-out：`32` episodes × `32` steps，`seed=54321`，同策略同棋盘。
- 训练（`tiny_jepa.train.train_on_data`）：`steps=600`，`batch=128`，`lr=3e-4`，`reward_weight=2.0`，`dec_weight=0.25`，`variance_weight=1.0`，`rollout_steps=0`，`pred_residual=False`，`pred_target="ema"`，`capacity="default"`，`n_actions=4`；输入 `pellet_xy/agent_xy` 辅助头，`valid` mask 传入。
- 臂（固定顺序 `baseline, sigreg, sigreg_sadl`；论文 Table 7 几何配置）：

| 臂 | 训练参数 |
|---|---|
| `baseline` | 无额外正则（`train_on_data` 默认） |
| `sigreg` | `sigreg_weight=0.03` |
| `sigreg_sadl` | `sigreg_weight=0.03`，`sadl_weight=0.01`，`sadl_ridge=1e-3`，`sadl_snr=9.0`，`sadl_demand_alpha=0.5`，`sadl_eps=1e-6` |

- 每臂每 seed 仅训练一次世界模型；评估、value head 与规划都在同一固定训练数据/held-out 上，不读取 held-out 做训练。

## 4. Seeds、健康检查与正式批

- 正式 seeds：`201–210`（10 个）；健康检查 seed：`201`。
- 健康检查（`--healthcheck --out experiments/snake_sadl_stage1/healthcheck.json`）必须先通过全部自校验：
  - 3 臂齐全、history 行数 = 600、所有指标有限；
  - `baseline`/`sigreg` 历史无 `sadl` 字段，`sigreg_sadl` 有 `sadl`/`q`/`k`；
  - 训练集存在 padding 且 `valid` mask 形状等于 `actions` 形状；
  - `greedy_reference` 在 24 个规划 episode 上全胜（`success_rate == 1.0`）、random 与 greedy 参考均跑满 24 episodes；
  - 各臂动作直方图归一且长度 = 4。
- 正式批：seeds 201–210 × 3 臂 = 30 个世界模型；按 seed 外层、arm 内层顺序；正式结果需与健康检查 seed 201 在排除 timing 字段后字段级 exact（`max_abs_diff == 0.0`）。若代码哈希自健康检查后发生变化，必须重跑健康检查。

## 5. 评估指标

### 5.1 表示 / SADL 桥诊断（held-out visited states：每个 episode k=0..L 各状态一次，不含 padding）

编码器 `H`（内部隐藏表示）与 `Z`（输出）：
- 有效秩 `h_effective_rank ↑`、`z_effective_rank ↑`；`h_top_eigen_share ↓`、`z_top_eigen_share ↓`；`h_centered_energy_fraction ↑`、`z_centered_energy_fraction ↑`；
- SADL 需求/供给容量与桥：`q_reg ↑`、`q_exc ↑`、`q ↑`、`k_exc ↑`、`k_tr ↑`、`k ↑`、`bridge_active ↓`（评价时是否仍有缺口）、`sadl_gap ↓`、`sadl_loss ↓`；
- 评估正则器固定为 `SADLRegularizer(SIGReg(latent_dim=32, m=128, seed=0))`（默认 ridge/snr/alpha/eps）。

### 5.2 预测与读出头（固定 held-out valid 转移样本）

- 从 held-out 的 `valid` 转移中按 `pred_seed=777` 有放回抽 `1024` 个（实际总数见 `pred_sample_valid_transitions`）；
- `pred_mse_1step ↓`、`copy_latent_mse_1step ↓`、**`pred_norm_mse = pred_mse_1step / copy_latent_mse_1step ↓`（主指标）**；
- 辅助头：`pellet_err_px ↓`、`agent_err_px ↓`（最近剩余苹果坐标 / 蛇头坐标，像素）；`reward_mse ↓`、`reward_corr ↑`；
- 动作信息：`action_explained_latent_variance_fraction ↑`（训练 valid 转移上的 OLS 增量解释方差）、`predictor_action_to_state_variance_ratio ↑`；
- 线性探针（ridge，`lambda=1e-2`，截距不惩罚；训练集 valid 起点状态拟合，held-out valid 起点状态评估；对 H 与 Z 分别报告）：`probe_{h,z}_head_row_r2 ↑`、`head_col ↑`、`direction ↑`（4 类 one-hot 平均 R²）、`length ↑`、`nearest_apple_row ↑`、`nearest_apple_col ↑`、`apples_left ↑`。

### 5.3 规划（描述性，不参与主判定）

- Value head：`build_snake_latent_value`，仅在训练数据上拟合；标签 `nearness = exp(-d²/(2σ²))`，`σ=8.0` px；真实 latent 用全部 visited 训练状态；想象 latent 从 valid 起点按 `max_rollout=5` 仅沿连续 valid 转移滚动（最多尝试 `n_imagined=4000` 次）；`LatentValue(hidden=64)`，`steps=1500`，`batch=128`，`lr=1e-3`，`seed=0`。
- 规划评估：`24` 个固定 Snake episode（`seed=9000..9023`，`grid=8`，`n_apples=5`，最多 `32` 步，结束即停）；
  - `latent_value_cem`：严格视图仅可访问 `encode` 与 `nets["pred"]`；`horizon=4`，`n_samples=64`，`n_elite=16`，`n_iters=3`，`value_score_mode="sum"`，`gamma=1.0`；决策种子 `(9000*100003 + episode*1009 + step) % (2**31-1)`；
  - `random`：均匀随机动作，per-episode 种子 `9000*100000+i`；
  - `greedy_reference`：使用真实环境状态的 BFS 最短路径，仅作特权参考。
- 指标：`planning_apples_per_episode ↑`（0–5）、`planning_success_rate ↑`、`planning_death_rate ↓`、`planning_mean_steps`（context），以及 random / greedy 参考同名字段。

## 6. 主判据与判定规则（预注册，逐字执行）

主指标：`pred_norm_mse ↓`，配对比较 `sigreg_sadl` vs `sigreg`（seeds 201–210）：

1. 若 10 seeds × 3 臂不完整、存在超时/缺失/非有限指标或健康检查未通过 → verdict = `INCOMPLETE`，不给科学结论。
2. 桥激活预检（针对 `sigreg_sadl` 臂）：若所有 seed 的训练期 `bridge_active` 比例均为 0 **且** 评估期所有 seed 的 `bridge_active == 0`（即从未出现 q > k 的梯度）→ verdict = `SNAKE_SADL_BRIDGE_INACTIVE`。
3. 否则，若配对门通过：严格改善 seeds ≥ 8/10（`sigreg - sigreg_sadl > 1e-12`）、平均改善 > 0、精确单侧符号翻转 p < 0.05 → verdict = `SNAKE_SADL_PRED_NORM_IMPROVES`。
4. 否则 → verdict = `SNAKE_SADL_NO_STABLE_PRED_NORM_IMPROVEMENT`。

`planning_apples_per_episode ↑` 的配对门（同规则，`sigreg_sadl - sigreg > 1e-12` 为改善）只作描述性报告，**不改变 verdict**；`baseline` vs `sigreg` 及 `sigreg_sadl` vs `baseline` 对比同样只作描述。

## 7. 诊断指标（完整报告，不作门控）

逐臂报告 10 seeds 的均值 ± 样本标准差与逐 seed 值：5.1 全部表示/SADL 桥指标、5.2 全部预测与探针指标、5.3 全部规划与参考指标、训练历史末值与训练期桥激活比例 / `sadl_gap` 最大值。另报告数据统计（valid 数、padding 数、成功率）。

## 8. 冻结文件与 SHA-256（预注册时，首次运行 seeds 201–210 前）

- `tiny_jepa/_snake.py`: `8a7777a060711d7cb278557cc9b5cfc414570f09a8f2aeb9193a7cdbd60f4427`
- `tiny_jepa/train.py`: `b1f83e9b50c98a8e27e5fa2008c4bf9ea9213b1b3f779bd9faf3648e68991b31`
- `tiny_jepa/envs.py`: `35dc1689f4d946add9bfbbc300a7d96fcfa320f7a0ce27f76f053b8ecffba1b7`
- `tiny_jepa/__init__.py`: `2728900e300180d868bdbc998f44ca47f28698c4ea6583a0d880e533e1bdc6bd`
- `examples/snake_sadl_compare.py`: `843ec5315adb689af898d676e3e7aafea831af0193345f05d90446709fbdc0e5`
- `tests/test_snake.py`: `0f2fc775503ff39ac95c6b1c526227399b6011f5ef91ae3b499df953bbe5168c`

说明：`tiny_jepa/train.py` 因加入可选 `valid` mask（默认 `None` 路径不变）而修改；此前 Orby 阶段协议中冻结的 `train.py` 哈希因此变化，属于已披露的主环境切换变更；旧结果文件不改。预注册后修改上述任一文件必须在报告中披露为 post-registration 变更并重新记录哈希。

## 9. 输出产物

目录 `experiments/snake_sadl_stage1/`：

- `protocol.md`（本文件）
- `healthcheck.json`, `healthcheck.log`
- `results.json`, `run.log`
- `report.md`
- 如失败尝试存在则保留于 `attempts/`

脚本位于 `examples/snake_sadl_compare.py`；环境与单测位于 `tiny_jepa/_snake.py`、`tests/test_snake.py`。

## 10. 复现命令

```bash
# 环境单测
/c/ProgramData/miniforge3/python.exe -m pytest tests/test_snake.py -q

# 健康检查（seed 201，3 臂）
/c/ProgramData/miniforge3/python.exe examples/snake_sadl_compare.py \
  --healthcheck --overwrite \
  --out experiments/snake_sadl_stage1/healthcheck.json \
  2>&1 | tee experiments/snake_sadl_stage1/healthcheck.log

# 正式批（seeds 201–210，30 个模型）
/c/ProgramData/miniforge3/python.exe examples/snake_sadl_compare.py \
  --overwrite \
  --out experiments/snake_sadl_stage1/results.json \
  2>&1 | tee experiments/snake_sadl_stage1/run.log
```
