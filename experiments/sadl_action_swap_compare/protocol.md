# Stage 4 预注册协议：predictor 动作目标的单变量干预（seeds 142–144）

- 日期：2026-12-29
- 分支：`feature/sadl`，基线 commit `7742e33`（Stage 3 结果已提交）
- 依据：Stage 3 报告 `experiments/sadl_predictor_oracle_decomp/report.md` §8 提出的最小单变量 predictor 干预；Kong 已确认继续优化 predictor。
- 本文件在运行任何 seed 142–144 训练/评估前写入并提交。

## 1. 研究问题与范围

问题：在固定世界模型基础、数据、容量、价值头结构与评估协议的前提下，仅给 residual predictor 增加动作交换（action-swap）目标，是否能提高最终规划任务 `reward_plus_value_h64` 的 `pellets/episode ↑` 均值？

严格限定为单变量 `pred_action_swap`：
- 不改数据量/数据种子/步数/批次/学习率；
- 不改模型容量（default，期望 219,461 params）；
- 不改价值头结构或训练配置；
- 不启用任何 SADL 损失/正则/桥接；
- 不启用 rollout（`rollout_steps=0`）；
- 不使用 oracle 动力学；两臂均为可部署的已学习模型。

## 2. 两臂定义（固定顺序）

| 顺序 | arm | `pred_action_swap` | `action_swap_weight` | `action_swap_tau` | 说明 |
|---|---|---|---|---|---|
| 0 | `residual` | `False` | 0.5（惰性，不生效） | 1.0（惰性，不生效） | A：Stage 1 选出的 `original` residual 世界模型；无 action-swap 目标 |
| 1 | `residual_action_swap` | `True` | 0.5 | 1.0 | B：同一世界模型 + predictor action-swap InfoNCE 目标 |

两臂调用 `train_on_data` 时显式传入的 kwargs 如下，除 `pred_action_swap` 外逐键相同：

```python
# A residual
{"pred_residual": True, "capacity": "default", "rollout_steps": 0,
 "pred_action_swap": False, "action_swap_weight": 0.5,
 "action_swap_tau": 1.0}
# B residual_action_swap
{"pred_residual": True, "capacity": "default", "rollout_steps": 0,
 "pred_action_swap": True, "action_swap_weight": 0.5,
 "action_swap_tau": 1.0}
```

A 臂虽然也传入 weight=0.5 与 tau=1.0，但 `tiny_jepa/train.py` 仅在 `pred_action_swap=True` 时计算 action-swap 损失与统计，因此 A 臂等价于原版无 action-swap 基线；两臂训练配置差异经脚本与单元测试逐键核验只有 `pred_action_swap`。两臂均不传任何 SADL 相关参数。

## 3. Seeds 与运行分解

- 正式 seeds：`142, 143, 144`（全新 seeds，与历史 seeds 0–141 无重叠）。
- 健康检查 seed：`142`（单独文件 `healthcheck.json`，正式批仍包含 seed 142）。
- 每个 (arm, seed)：训练 1 个世界模型（内含编码器、predictor、reward head 等）+ 训练 2 个价值头（hidden=64 与 256，各训练恰好一次）+ 2 个规划读数。
- Healthcheck：seed 142，2 臂 × 2 评分 = **2 个世界模型 + 4 个价值头训练 + 4 个规划读数**。
- 正式批：3 seeds × 2 臂 × 2 评分 = **6 个世界模型训练 + 12 个价值头训练 + 12 个规划读数**。

## 4. 固定世界模型与数据协议

- 数据：`tiny_jepa._orby.collect_episodes`，训练 `collect_episodes(64, 32, seed=12345)`（64 episodes × 32 = 2048 transitions）；评估 `collect_episodes(16, 32, seed=54321)`。
- 训练：`steps=600, batch=128, lr=3e-4, sigreg_m=128, log_every=0`，其他 train 默认未列参数保持原版默认（无 SADL）。
- 期望参数量：世界模型合计 219,461；reward head 2,497。
- 世界模型配置标签：`selected_config_id="original"`、`capacity="default"`、`pred_residual=True`、`rollout_steps=0`、`sadl_enabled=False`。
- 轨迹/参数摘要：训练后记录模型参数 digest；规划前后 digest 必须相同，价值头训练后与规划前后 digest 必须相同（证明读数阶段不更新参数）。

## 5. 两套规划评分（同一世界模型/价值头/奖励头复用）

对每条已训练世界模型，用同一批规划设置读出两种评分：

| 评分 option_id | scorer | 价值头 hidden | 价值头参数量 | 奖励头 | 规划评分定义 | 角色 |
|---|---|---|---|---|---|---|
| `value_only_h256` | `value_only` | 256 | 74,497 | 不使用 | `sum_{t=1..H} gamma^(t-1) V_h256(z_t)`，`allow_reward=False` | 第二读出（仅描述性） |
| `reward_plus_value_h64` | `reward_plus_value` | 64 | 6,337 | 使用，β=1.0 | `sum_t gamma^t R(z_t, a_t) + 1.0 * sum_{t=1..H} gamma^(t-1) V_h64(z_t)`，`allow_reward=True` | **主判据（唯一门槛）** |

价值头训练配置（两臂、两种 hidden 相同）：`lpe.build_latent_value(model, train_data, sigma=8.0, n_imagined=4000, max_rollout=5, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64/256)`。每个 hidden 在每个世界模型上只训练一次：h256 只供 `value_only_h256`，h64 只供 `reward_plus_value_h64`；两种评分共享同一套已训练 world model 与 reward head，不重新训练世界模型或价值头。

固定规划设置（继承 Stage 2/3）：`plan_episodes=24, plan_ep_len=64, plan_seed=9000, plan_horizon=4, plan_n_samples=64, plan_n_elite=16, plan_n_iters=3, plan_gamma=1.0, value_score_mode="sum", reward_score_mode="sum"`。规划通过既有严格视图 `_PlanningModelView` 执行（禁止访问 pellet/agenth/dec/enc head、simulator world/state、`model.plan` 等），并由 `strict_view_permission_check` 做运行时权限自检；评分调用复用 `examples/sadl_valuehead_planning_compare.py` 的 `_evaluate_option` 与 `latent_planning_eval.evaluate_policy`。

## 6. 主判据（唯一 verdict 门槛）

按任务给定的简化均值口径，不使用 0.75 绝对阈值、不计算 p 值、不使用逐 seed 数门槛：

- 指标：固定主评分 `reward_plus_value_h64` 的 `planning_pellets_per_episode ↑`。
- 臂均值：`mean_A = mean_{seed∈{142,143,144}} pellets(A, seed)`，`mean_B = mean_{seed∈{142,143,144}} pellets(B, seed)`。
- 差值：`diff = mean_B − mean_A`。
- 判定：
  - 若 12/12 runs 完整、对齐、未超 wall 上限、完整性通过，且 `diff > 1e-12`（浮点尾差容差，等价于 `B > A`）：
    **`PREDICTOR_ACTION_SWAP_IMPROVES_MEAN_PLANNING`**
  - 若 12/12 完整有效且 `diff <= 1e-12`（即 `B <= A`）：
    **`PREDICTOR_ACTION_SWAP_NO_MEAN_IMPROVEMENT`**
  - 若未完成、未对齐、超 wall 上限或完整性失败：**`INCOMPLETE`**。
- `value_only_h256` 作为第二读出同时报告：给出同口径均值与 `B − A` 差值，并使用描述性标签 `VALUE_ONLY_ACTION_SWAP_MEAN_BETTER`（diff > 1e-12）或 `VALUE_ONLY_ACTION_SWAP_MEAN_NOT_BETTER`；它**不参与、不覆盖、不否决**主 verdict。
- 所有报告中的 `B − A` 均为 `residual_action_swap − residual`。

## 7. 辅助诊断（不参与判定）

以下仅诊断，不参与 verdict，也不能替代主判据：

- 规划辅助：`planning_mean_distance_px ↓`（越低越好）。
- 价值头质量：`value_real_corr ↑`、`value_imag1_corr ↑`；价值头训练 `initial_mse/final_mse` 记录。
- reward head held-out precheck：`reward_head_corr ↑`、`reward_head_auc ↑`、`reward_head_r2 ↑`、`reward_head_mse ↓`。
- predictor 动力学：`pred_norm_mse ↓`（`pred_mse_1step / copy_latent_mse_1step`）、`pred_mse_1step ↓`、`copy_latent_mse_1step ↓`、`action_explained_latent_variance_fraction ↑`、`predictor_action_to_state_variance_ratio ↑`。
- 动作交换反事实（与历史 v7 同一定义，`pred_samples=1024, pred_seed=777`）：`predictor_action_swap_mse_gap ↑`、`predictor_action_swap_mse_gap_normalized ↑`、`predictor_action_swap_true_mse ↓`、`predictor_action_swap_other_mse ↓`。
- 表示诊断：`z_effective_rank ↔`、`h_effective_rank ↔`、`pred_z_effective_rank ↔`、`pred_h_effective_rank ↔`（无单一方向，仅记录）。
- 训练统计：B 臂记录 history 中 `action_swap`（损失）与 `action_swap_acc`（准确率）；A 臂不得出现这两个 history key（检查惰性）。
- 计时/成本：`train_seconds ↔`、`value_head_train_seconds ↔`、`plan_seconds ↔`、`total_seed_seconds ↔`。

## 8. 健康检查与一致性

- 先运行 healthcheck（seed 142，两臂 × 两评分 = 4 runs），再运行正式批。
- 健康检查自校验要求：模式 healthcheck、seeds 仅 142、arm/scorer/cell 顺序固定、4/4 runs、wall ≤ 1200s、模型/运行记录字段与参数数（219,461 / 2,497 / 6,337 / 74,497）、arm 配置单变量、严格视图权限检查通过、reward/value/action-swap 诊断有限、价值头与世界模型 digest 规划前后不变、复用审计成立、冻结完整性 90+48、analysis 可由原始记录精确重算、healthcheck 模式 decision 必须为 null。
- 健康检查不通过则不运行正式批。
- 正式批 seed 142 的 2 个模型与 4 个规划 runs，必须与 healthcheck 在排除计时字段（`train_seconds, total_seed_seconds, value_head_train_seconds, plan_seconds, wall_seconds, runs_wall_seconds, data_seconds`）后逐字段 exact 一致（`max_abs_diff = 0.0`），写入 `healthcheck_parity.json`。此为技术一致性检查，不是科学判据。

## 9. 时间上限、失败与原始记录

- Wall 上限：**1200 秒**（`wall_seconds` 从脚本开始计时，包含数据收集与全部评估；`exceeded = wall_seconds > 1200`）。
- 若正式批 wall 超过 1200 秒或 runs 不完整：`run_status.complete=false`、decision 为 `INCOMPLETE`，不补跑、不选择性报告；若需重跑，必须保留原 attempt 原始 `results.json`/`run.log` 到 `attempts/` 并披露。脚本默认拒绝覆盖已有输出，需显式 `--overwrite`（仅用于健康检查重跑或完整重试）。
- 单个 invalid 规划输出/非有限诊断/参数 digest 变化会立即抛出异常使 attempt 失败，不静默修正。

## 10. 冻结完整性与文件哈希

- 运行前与运行后快照检查 **90 个冻结条目**：Stage 1/2/3 的 68 个既有冻结文件 + Stage 3 已提交的 22 个文件（脚本、测试、protocol、make_summary、report、results、run.log、healthcheck.json/log/parity、CSV、PNG、make_summary.log、test_run.log、attempt1 manifest/results/run.log、attempt1_attempt2_parity.json），逐文件 SHA-256 不变。
- 另检查 `experiments/action_bias_screen/screening.json` 中 `historical_hashes_before` 的 **48 个历史哈希**不变。
- 本阶段新文件（`examples/sadl_action_swap_compare.py`、`tests/test_sadl_action_swap_compare.py`、`experiments/sadl_action_swap_compare/make_summary.py`、本协议、原始 JSON/日志/CSV/图/报告/测试日志）在结果提交后冻结，供后续阶段核验。
- 预注册文件 SHA-256（写入本协议时）：
  - `examples/sadl_action_swap_compare.py`: `53caf4c7762d0c0339d03fe87ab25b99b1f404949e58febb0c078aee27a1c5fe`
  - `tests/test_sadl_action_swap_compare.py`: `b1d7ff2c6380f89850884d8ff82e71ab31c0c451fb5c0108ce567c7cb901c697`
  - `experiments/sadl_action_swap_compare/make_summary.py`: `bad79ba28fc6b87e3f80b52e820dc1f2792cbadfd899d28d6223c2c1b686a236`
- `results.json` 与 `healthcheck.json` 内记录本协议文件当时的 SHA-256（`protocol_sha256`）与脚本 SHA-256（`script_sha256`）；正式批 `make_summary.py` 校验两者与磁盘文件一致。

## 11. 输出与可复现命令

环境：Windows 10 / Git Bash，纯 NumPy CPU，`PYTHONIOENCODING=utf-8`，Python `/c/ProgramData/miniforge3/python`。

```bash
# 1) 健康检查（seed 142，2 臂 × 2 评分）
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_action_swap_compare.py --healthcheck \
  --out experiments/sadl_action_swap_compare/healthcheck.json \
  2>&1 | tee experiments/sadl_action_swap_compare/healthcheck.log

# 2) 正式批（seeds 142–144，6 世界模型 / 12 规划读数）
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_action_swap_compare.py \
  --out experiments/sadl_action_swap_compare/results.json \
  2>&1 | tee experiments/sadl_action_swap_compare/run.log

# 3) CSV / 图 / healthcheck parity
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  experiments/sadl_action_swap_compare/make_summary.py \
  2>&1 | tee experiments/sadl_action_swap_compare/make_summary.log

# 4) 单元测试 + 产物只读测试
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python -m pytest \
  tests/test_sadl_action_swap_compare.py \
  tests/test_sadl_action_swap_compare_artifacts.py -q \
  2>&1 | tee experiments/sadl_action_swap_compare/test_run.log
```

产物：
- `healthcheck.json`, `healthcheck.log`, `results.json`, `run.log`
- `summary_table.csv`, `action_swap_contrasts.csv`, `per_seed_metrics.csv`, `model_diagnostics.csv`
- `action_swap_planning_summary.png`
- `healthcheck_parity.json`
- `report.md`, `test_run.log`, `make_summary.log`

报告中所有指标名标注方向：`↑` 越大越好，`↓` 越小越好，`↔` 无单一方向（仅记录/诊断）。

## 12. 预注册脚本故障修复披露（健康检查 attempt 1）

- 预注册 commit `16decb5` 的脚本 SHA-256 为 `6dc7d11c9af42497e5960f78f52567f8ac8050f54e16eefacb56c4fd71f2466e`。
- 首次运行 healthcheck（seed 142）时，4 个训练/规划读数均已完成（日志可见两臂两评分数值），但在写 `healthcheck.json` 前的后处理自检 `_cell_aligned` 中因 `KeyError: 'value_real_corr'` 崩溃：该函数误从 `_model_world_metrics` 取价值头专属诊断，而 `value_real_corr`/`value_imag1_corr` 存于 `value_heads[h].diagnostics`。因此 **未写出任何 `healthcheck.json` 或 `results.json`**，未产生正式结果。
- 修复仅改动 `_cell_aligned` 中这两项诊断的取值来源（从 `value_heads[h].diagnostics` 取并与 run 记录比对），不改变数据、训练、action-swap 配置、价值头、规划评估或 verdict 规则；修复后脚本 SHA-256 为 `8ed013b0989fff2f250985e91064df6b96ad42a26ee439d41194efe49791b49f`，单元测试 13 passed。
- 失败 attempt 的原始日志原样保留在 `attempts/healthcheck_attempt1_keyerror/healthcheck.log`，健康检查随后以修复后脚本完整重跑。本披露不改变任何预注册科学判据。
- 第二次 healthcheck（seed 142，脚本 SHA-256 `8ed013b0989fff2f250985e91064df6b96ad42a26ee439d41194efe49791b49f`）实际完成 4/4 runs 并写出 `healthcheck.json`，但自校验 `result_complete` 为 false（30/31）：`_model_record_ok` 错误地用归一化键名 `reward_head_corr/auc/r2/mse` 读取原始 `reward_head_precheck`，而该字典使用 `corr/auc/r2/mse`。修复仅改此键名读取，并同步修正 `make_summary.py` 中同一处键名读取（`f27d3971...` → `bad79ba2...`）；训练、规划、数据与判据逻辑未变。第二次 attempt 的原始 `healthcheck.json` 与 `healthcheck.log` 原样保留在 `attempts/healthcheck_attempt2_reward_key_check/`。修复后脚本 SHA-256 为 `53caf4c7762d0c0339d03fe87ab25b99b1f404949e58febb0c078aee27a1c5fe`，随后完整重跑健康检查。
