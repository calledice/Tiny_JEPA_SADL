# Stage 6 预注册协议：固定 predictor setup 上的 action-swap 权重平衡（seeds 150–152）

状态：**预注册，先于任何 seeds 150–152 的训练或评估**（2026-12-29，分支 `feature/sadl`，基于已提交的 Stage 5 `52888f2`）。本文件、脚本、单测与汇总脚本在首次运行 seeds 150–152 之前提交；旧冻结结果不改。

## 1. 研究问题与唯一改动

在固定世界模型（Stage-1 选中的 `original` residual）上做一次有界 `action_swap_weight` 扫描：

- `0.0`（baseline，无 action-swap 目标）
- `0.1`
- `0.25`
- `0.5`

`action_swap_tau=1.0` 固定；其余数据、容量、训练步数、学习率、评估协议、规划读出与诊断协议全部不变。不引入 SADL，不使用 oracle dynamics，不引入完整率 0.75、p 值或逐 seed 数门槛。

## 2. 固定世界模型与实验设置（所有臂相同）

- 世界模型：Stage-1 selected config `original` residual；64 训练 episodes / 2048 transitions；default 容量 219,461 params；`pred_residual=True`；`rollout_steps=0`；`sadl_enabled=False`。
- 训练：600 steps，batch 128，lr 3e-4，原 `latent_planning_eval` / Stage-2 固定配置（`vp.FIXED_CONFIG`，仅 `value_hiddens=[64,256]` 与 `max_seconds=1200.0` 与 Stage-2 原配置不同）。
- 数据：`train_seed=12345`，`eval_seed=54321`，原 collect_episodes 设置与 held-out 诊断一致；训练集与 held-out 跨臂共享，仅模型 seed 变化。
- 评估：每个世界模型训练 2 个 value head（hidden 64 与 256，各只训练一次），两个规划读数复用同一世界模型/reward head/value head：
  - `reward_plus_value_h64`（beta=1.0；**主判据**）
  - `value_only_h256`（无 reward head；**副读出，仅描述**）
- 严格视图权限检查、reward head precheck、held-out action-swap gap、表示有效秩、value head 诊断、planning 协议与 Stage 5 完全一致。

## 3. 四臂与代码约束事实

四臂只改 `action_swap_weight`（以及因代码约束所需的 `pred_action_swap` 开关）：

| 臂 | `action_swap_weight` | `action_swap_tau` | `pred_action_swap` | 说明 |
|---|---:|---:|---|---|
| `weight_0.0` | 0.0 | 1.0 | `False` | baseline；weight/tau 惰性 |
| `weight_0.1` | 0.1 | 1.0 | `True` | active action-swap |
| `weight_0.25` | 0.25 | 1.0 | `True` | active action-swap |
| `weight_0.5` | 0.5 | 1.0 | `True` | active action-swap |

**代码事实（`tiny_jepa/train.py`）**：`TinyJEPA` 在 `pred_action_swap=True` 且 `action_swap_weight <= 0` 时抛出 `ValueError("pred_action_swap=True requires action_swap_weight > 0")`；只有 `pred_action_swap=True` 时才会把 `action_swap_weight * loss_action_swap` 加入总损失并记录 `action_swap` / `action_swap_acc` 历史。因此：

- weight=0.0 baseline 必须使用 `pred_action_swap=False`、`action_swap_weight=0.0`、`action_swap_tau=1.0`；weight/tau 不参与 loss，行为与 Stage 1/4/5 的 `residual` baseline 相同。
- weight>0 臂使用 `pred_action_swap=True`，并各自设置 0.1/0.25/0.5。
- 三个 active 臂的 `train_kwargs` 彼此只差 `action_swap_weight`；baseline 与 active 臂只差 `pred_action_swap` 与 `action_swap_weight`；`pred_residual=True`、`capacity="default"`、`rollout_steps=0`、`action_swap_tau=1.0` 全部相同，且无 SADL 字段。
- baseline 臂的训练历史不得出现 `action_swap` / `action_swap_acc`；active 臂必须记录二者。

## 4. Seeds、健康检查与正式批

- 全新 seeds：`150, 151, 152`（3 seeds）；此前任何阶段未用于训练或评估。
- **最小健康检查**：仅 seed 150，四臂 × 两读数 = 4 个世界模型、8 个规划 run；写入 `experiments/sadl_action_swap_weight_sweep/healthcheck.json` 与 `healthcheck.log`。健康检查必须先通过（自校验全过、4 模型/8 run、完整性、analysis 精确复算、wall ≤ 1200s）再跑正式批。
- **正式批**：seeds 150–152 × 四臂 = 12 个世界模型、24 个规划 run；wall 上限 1200 秒；按 seed 外层、arm 内层顺序执行。任一失败/超时保留已完成原始 JSON 与日志，并将失败 attempts 移入 `attempts/` 保留，不覆盖历史。
- **健康检查一致性**：healthcheck seed 150 与 formal seed 150 在排除 timing 字段（`train_seconds`, `total_seed_seconds`, `value_head_train_seconds`, `plan_seconds`, `wall_seconds`, `runs_wall_seconds`, `data_seconds`）后必须字段级 exact（`max_abs_diff == 0.0`）。这是技术一致性检查，不是科学判据。
- 所有 4 臂均为可部署学习模型，无 oracle dynamics；每模型仅训练一次世界模型、两个 value head 各一次，规划前后参数 digest 不变。

## 5. 主判据与判定规则（Kong 简化均值口径）

主指标：`planning_pellets_per_episode ↑`（来自 `reward_plus_value_h64` 主读数），对 seeds 150–152 取算术均值。

判定（预注册，逐字执行）：

1. 计算四臂主评分均值：`mean(weight_0.0)`, `mean(weight_0.1)`, `mean(weight_0.25)`, `mean(weight_0.5)`。
2. 若存在至少一个非零权重臂满足 `mean(weight) > mean(weight_0.0) + 1e-12`，则 verdict 为 **`BEST_ACTION_SWAP_WEIGHT`**：取非零权重中均值最高者为最佳权重；若非零最高均值之间差值 ≤ `1e-12`，按最小权重打破平局。`best_weight` 为该臂权重，`best_arm` 为该臂。
3. 否则（所有非零权重臂均未超过 baseline + 1e-12，包括与 baseline 持平或更低），verdict 为 **`NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE`**：`best_weight=0.0`，`best_arm=weight_0.0`，`best_minus_baseline_mean=0.0`；同时仍报告最大非零权重均值及其相对 baseline 的差。
4. 不完整/未对齐/超 wall/缺失字段 -> `INCOMPLETE`，不给出科学结论。
5. 不使用 0.75 阈值、p 值或逐 seed 数门槛；`value_only_h256` 与所有诊断只作描述性报告，不参与判定。

## 6. 诊断指标（完整报告，不作门控）

逐臂报告 seeds 150–152 的均值±样本标准差及逐 seed 值，并与 weight=0.0 比较：

- planning：`planning_pellets_per_episode ↑`、`planning_mean_distance_px ↓`（主/副读数均报告）
- 预测/动作：`pred_norm_mse ↓`、`pred_mse_1step ↓`、`copy_latent_mse_1step ↓`、`predictor_action_swap_mse_gap ↑`、`predictor_action_swap_mse_gap_normalized ↑`、`predictor_action_swap_true_mse ↓`、`predictor_action_swap_other_mse ↓`、`action_explained_latent_variance_fraction ↑`、`predictor_action_to_state_variance_ratio ↑`
- value head：`value_real_corr ↑`、`value_imag1_corr ↑`（h64/h256）
- reward head：`reward_head_corr ↑`、`reward_head_auc ↑`、`reward_head_r2 ↑`、`reward_head_mse ↓`
- 表示健康：`z_effective_rank ↔`、`h_effective_rank ↔`、`pred_z_effective_rank ↔`、`pred_h_effective_rank ↔`
- 训练行为：active 臂 `action_swap` loss 与 `action_swap_acc` 的最后值；baseline 臂对应字段为空。

目标问题：更低权重是否减少 `pred_norm_mse ↓`/reward head 代价并保留动作条件诊断与主评分；不把表示健康改善冒充最终任务效果。

## 7. 冻结与完整性

运行前后校验 129 个冻结文件全部 SHA-256 不变，以及历史 screening 的 48 个哈希全部不变：

- Stage-1/2/3：90 个（基线 `s3.FROZEN_HASHES` 68 + Stage-3 22）
- Stage-4：21 个
- Stage-5：18 个已提交非 README 文件（脚本、单测、产物测试、协议、汇总脚本、结果 JSON/日志/CSV/PNG/报告等；`README.md` 因后续阶段持续更新不冻结）
- 旧 Stage 1–5 正式结果保持只读；不重跑旧 seeds 0–9 / 142–149。

## 8. 预注册文件与 SHA-256

预注册时（首次运行前）文件的 SHA-256：

- `examples/sadl_action_swap_weight_sweep.py`: `ad8afb497604b04050e0e95847c54d5fa41e37f69bcddfee5e8f7d907e37b719`
- `tests/test_sadl_action_swap_weight_sweep.py`: `eaab179ad62f280aaa9c70534b97a04da54bf664d935b4550897008d94e42d51`
- `experiments/sadl_action_swap_weight_sweep/make_summary.py`: `c32dc6793f442795f38aa6ded4d72b6894b791fb9ba495cf642ddcc180b43612`

（本协议自身 SHA-256 在首次运行前由 harness 计算并记录于协议哈希/commit 记录；任何运行后修改必须披露为 post-registration 变更并重新记录。）

## 9. 输出产物

目录 `experiments/sadl_action_swap_weight_sweep/`：

- `protocol.md`（本文件）
- `healthcheck.json`, `healthcheck.log`
- `results.json`, `run.log`
- `summary_table.csv`（8 cells mean±std）
- `weight_contrasts.csv`（2 读数 × 4 臂相对 weight=0.0 的差值与诊断）
- `per_seed_metrics.csv`（24 runs）
- `model_diagnostics.csv`（12 models）
- `action_swap_weight_sweep.png`
- `healthcheck_parity.json`, `make_summary.log`
- `report.md`, `test_run.log`；若有失败 attempts，保留于 `attempts/`

脚本/测试位于 `examples/sadl_action_swap_weight_sweep.py`、`tests/test_sadl_action_swap_weight_sweep.py`、`tests/test_sadl_action_swap_weight_sweep_artifacts.py`。`README.md` 在结果后追加 Stage 6 小节（不冻结）。

## 10. 复现命令

```bash
# 健康检查（seed 150，4 模型 / 8 runs）
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_action_swap_weight_sweep.py --healthcheck --overwrite \
  --out experiments/sadl_action_swap_weight_sweep/healthcheck.json \
  2>&1 | tee experiments/sadl_action_swap_weight_sweep/healthcheck.log

# 正式批（seeds 150-152，12 模型 / 24 runs，wall cap 1200s）
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_action_swap_weight_sweep.py \
  --out experiments/sadl_action_swap_weight_sweep/results.json \
  2>&1 | tee experiments/sadl_action_swap_weight_sweep/run.log

# 汇总 CSV / 图 / 健康检查 parity
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  experiments/sadl_action_swap_weight_sweep/make_summary.py \
  2>&1 | tee experiments/sadl_action_swap_weight_sweep/make_summary.log

# 单测与产物测试
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python -m pytest \
  tests/test_sadl_action_swap_weight_sweep.py \
  tests/test_sadl_action_swap_weight_sweep_artifacts.py -q \
  2>&1 | tee experiments/sadl_action_swap_weight_sweep/test_run.log
```
