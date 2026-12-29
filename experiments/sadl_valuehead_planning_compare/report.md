# Stage 2 报告：固定最佳世界模型后的价值头容量与规划评分对照（seeds 139–141）

日期：2026-12-29；分支 `feature/sadl`；预注册基线提交 `4cd1afcea761ce44dc2d2720dc5fcfa0ecb1e2fc`。
所有运行均为纯 NumPy CPU、`residual` 臂（`pred_residual=True`，无 SADL）。

## 1. 结论（先给结果）

- **阶段 1（seeds 136–138）结论保持不变**：数据 4× 与容量约 2× 的 2×2 解耦主效应均为负（data main effect `-0.145833`，capacity main effect `-0.090278`），`verdict = NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE`；按预注册均值规则选出的最佳 world model 是 **`original`**（64 episodes / 2048 transitions，`capacity="default"`，219,461 params，`residual`，600 steps，唯一最高均值 `0.5833 ↑`）。
- **阶段 2 在固定的 `original` 世界模型、全新 seeds 139–141 上完成 21/21 个规划 run**（每 seed 只训练 1 个世界模型 + 3 个价值头，7 个规划选项复用同一模型/同一 hidden 价值头），wall `98.74 s < 1800 s`；health check 7/7、13/13 技术检查通过，seed 139 与正式结果逐值一致（585 个数值字段，`overall_max_abs_diff = 0.0`）。
- **阶段 2 预注册 verdict**：`BOTH_VALUE_HEAD_CAPACITY_AND_SCORING_IMPROVE_PLANNING`
  - 价值头容量：`VALUE_HEAD_CAPACITY_IMPROVES_ONE_SCORER`。仅在 `value_only` 路径上有效：`value_only_h64 0.1250 ↑ → h128 0.2639 ↑ → h256 0.3333 ↑`（`max(h128,h256)-h64 = +0.2083 ↑`）；在 `reward_plus_value` 路径上无效甚至略降：`h64 0.3472 ↑` 为最佳，`max(h128,h256)-h64 = -0.0139 ↓`。
  - 规划评分：`NON_VALUE_SCORING_BEATS_BEST_VALUE_ONLY`。最佳 `reward_plus_value_h64` 的 `0.3472 ± 0.2774 ↑` 比最佳 `value_only_h256` 的 `0.3333 ± 0.1909 ↑` 高 `+0.0139`，即 3 seeds × 24 episodes = 72 个规划 episode 中**总共只多 1 个 pellet**；`reward_only` 为 `0.2917 ± 0.1909 ↑`，比最佳 `value_only` 低 `-0.0417 ↓`。
- **瓶颈解读（不把预注册标签冒充稳健结论）**：按预注册规则（任意 `> 1e-12` 即触发）verdict 为 BOTH；但实际证据是**分裂且脆弱的**——价值头加宽只在 `value_only` 单调有益，与 reward 结合后最优 hidden 反转为 `h64`；非 value 评分仅靠 `reward_plus_value_h64` 对 `value_only_h256` 的 +1 pellet / 72 episodes 微弱胜出，且 seed 140 的 `+12` pellets 被 seed 139 `-3` 与 seed 141 `-8` 大部分抵消；`reward_only` 单独不如最佳 `value_only`。**二者都不是跨评分器一致的强瓶颈，也不是当前低绝对表现（最佳均值仅 0.3472 ↑）的主因**。世界模型侧仍有明显上游限制：`pred_norm_mse ↓ = 1.0065`，`pred_mse_1step ↓ ≈ copy_latent_mse_1step ↓`（0.3451 vs 0.3446），`action_explained_latent_variance_fraction ↑ = 0.0072`（0.72%），`predictor_action_to_state_variance_ratio ↑ = 0.0039`（0.39%），即 predictor 对动作的响应很弱。
- **下一项最小动作**：不扩大数据/模型、不调 β/horizon、不再加宽价值头；在固定 `original` 已训练模型（seeds 139–141，**零新训练**）上做一次只读 **predictor-oracle 规划分解**：保持 24×64 严格 CEM 与同一套已训练 value/reward 头，仅把 predictor 的一步 latent 转移替换为环境真实一步转移，比较 `value_only_h256` 与 `reward_plus_value_h64`，量化 predictor 误差对剩余规划差距的贡献；若复现此前 v7 诊断中“真实动力学带来 4.28× 提升”的方向，再预注册一个只改 predictor 动力学/动作条件目标的单变量干预（仍固定 64 episodes / default 容量）。

## 2. 预注册、固定配置与复用审计

- Stage 1 结果文件 `experiments/sadl_decouple_compare/results.json`（SHA-256 `a19745fb6596483792468600d4e574943067749a0cfc9e3e751c599dd723acc0`）在运行前被脚本校验：`selected_config_id = "original"`、`64 episodes / 2048 transitions / default 219,461 params / residual`、`selection_reason = unique_highest_mean_pellets_per_episode`，否则中止。阶段 1 文件未被修改。
- 训练固定配置：600 steps，batch 128，lr 3e-4，`sigreg_m=128`，`rollout_steps=0`；64 episodes × 32 steps，`train_seed=12345`；held-out 诊断 16 × 32，`eval_seed=54321`；pred 采样 1024，`pred_seed=777`。
- 每个 seed（139、140、141）只训练 **1 个世界模型**（`train_on_data` 一次，参数 219,461；其中 reward 头 2,497）和 **3 个价值头**（`hidden=64/128/256`：6,337 / 20,865 / 74,497 params，`build_latent_value` 一次/ hidden，`sigma=8.0`、请求 4000 个 imagined 样本、实际接受 `n_imagined_latents=3742`、真实 latent `2112`、`max_rollout=5`、1500 steps、batch 128、lr 1e-3、`seed=0`）。`value_only_h{h}` 与 `reward_plus_value_h{h}` 共用同一价值头对象与参数；7 个规划选项共用同一世界模型参数。
- 复用审计（每个 seed 的 `reuse_audit`）：`world_models_trained=1`，`value_heads_trained=3`，`planning_runs=7`，`value_heads_trained_by_hidden={"64":1,"128":1,"256":1}`，`value_only_and_reward_plus_value_share_head={"64":true,"128":true,"256":true}`，规划前后世界模型与全部价值头参数 digest 完全一致（`world_model_params_unchanged_after_planning=true`，`all_value_head_params_unchanged_after_planning=true`）。
- 规划固定配置：24 episodes × 64 steps，`plan_seed=9000`，horizon=4，n_samples=64，n_elite=16，n_iters=3，gamma=1.0，`value_score_mode="sum"`，`reward_score_mode="sum"`；`reward_plus_value` 使用 **β=1.0**；reward 为 pre-action `R(z_t,a_t)`（`t=0..H-1`），value 为后动作 `V(z_t)`（`t=1..H`）。严格 `_PlanningModelView` 自检 18 项全通过：`value_only` 视图 `allow_reward=False`，reward 臂 `allow_reward=True`，禁止访问 pellet/agent/decoder/encoder 头与模型 simulator 方法。
- 唯一主判据：`planning_pellets_per_episode ↑` 的选项均值；**无 0.75 下限、无 p 值门槛（no p-value）、无逐 seed 计数门槛**；其余指标均为 diagnostic only。

## 3. 主结果表（7 个规划选项，各 n=3 seeds；mean ± sample std）

| 选项 | hidden (params) | `planning_pellets_per_episode ↑`（主判据） | 总 pellets / 72 ep ↔ | `planning_mean_distance_px ↓`（诊断） | `value_real_corr ↑`（诊断） | `value_imag1_corr ↑`（诊断） |
|---|---:|---:|---:|---:|---:|---:|
| `value_only_h64` | 64 (6,337) | 0.1250 ± 0.0833 | 9 | 16.0428 | 0.5358 | 0.3324 |
| `value_only_h128` | 128 (20,865) | 0.2639 ± 0.1049 | 19 | 16.2912 | 0.5566 | 0.3539 |
| `value_only_h256` | 256 (74,497) | **0.3333 ± 0.1909**（value_only 最佳） | 24 | **15.0912** | **0.5683** | 0.3473 |
| `reward_only` | — (—) | 0.2917 ± 0.1909 | 21 | 18.0877 | — | — |
| `reward_plus_value_h64` | 64 (6,337) | **0.3472 ± 0.2774**（全体最佳） | **25** | 17.5434 | 0.5358 | 0.3324 |
| `reward_plus_value_h128` | 128 (20,865) | 0.3333 ± 0.2205 | 24 | 17.1118 | 0.5566 | 0.3539 |
| `reward_plus_value_h256` | 256 (74,497) | 0.2639 ± 0.1735 | 19 | 17.2612 | 0.5683 | 0.3473 |

逐 seed 主指标 `planning_pellets_per_episode ↑`（同时见 `per_seed_metrics.csv`）：

| 选项 | seed 139 | seed 140 | seed 141 | 均值 ± std |
|---|---:|---:|---:|---:|
| `value_only_h64` | 0.1250 | 0.2083 | 0.0417 | 0.1250 ± 0.0833 |
| `value_only_h128` | 0.3750 | 0.1667 | 0.2500 | 0.2639 ± 0.1049 |
| `value_only_h256` | 0.2917 | 0.1667 | 0.5417 | 0.3333 ± 0.1909 |
| `reward_only` | 0.1250 | 0.5000 | 0.2500 | 0.2917 ± 0.1909 |
| `reward_plus_value_h64` | 0.1667 | 0.6667 | 0.2083 | 0.3472 ± 0.2774 |
| `reward_plus_value_h128` | 0.1667 | 0.5833 | 0.2500 | 0.3333 ± 0.2205 |
| `reward_plus_value_h256` | 0.1250 | 0.4583 | 0.2083 | 0.2639 ± 0.1735 |

预注册 verdict 的数字依据：

| 量 | 数值 | 判定 |
|---|---:|---|
| `value_only_h128 - h64 ↑` | +0.1389 | 正 |
| `value_only_h256 - h64 ↑` | +0.2083 | 正 |
| `value_head_capacity_effect_value_only ↑ = max(h128,h256)-h64` | +0.2083 | 正 |
| `reward_plus_value_h128 - h64 ↑` | -0.0139 | 负 |
| `reward_plus_value_h256 - h64 ↑` | -0.0833 | 负 |
| `value_head_capacity_effect_reward_plus_value ↑` | -0.0139 | 非正 |
| `reward_only - best value_only ↑` | -0.0417 | 非正 |
| `best reward_plus_value - best value_only ↑` | +0.0139 | 正（+1 pellet / 72 ep） |
| 最佳 value_only | `value_only_h256` | 唯一最高（`unique_highest_mean_pellets_per_episode`） |
| 最佳 reward_plus_value | `reward_plus_value_h64` | 唯一最高 |
| 最佳全体 | `reward_plus_value_h64` | 唯一最高 |

## 4. 诊断表（diagnostic only，不参与选择/verdict）

### 4.1 价值头与模型级诊断（均值 ± std；reward/pred 为模型级，逐 seed 见 CSV）

| 诊断指标 | 均值 ± std（seeds 139–141） |
|---|---:|
| `reward_head_corr ↑` (model-level) | 0.3196 ± 0.0400 |
| `reward_head_auc ↑` (model-level) | 0.7769 ± 0.0362 |
| `reward_head_r2 ↑` (model-level) | -0.5138 ± 0.2109 |
| `reward_head_mse ↓` (model-level) | 0.1348 ± 0.0188 |
| `pred_norm_mse ↓` (model-level) | 1.0065 ± 0.0268 |
| `pred_mse_1step ↓` (model-level) | 0.3451 ± 0.1259 |
| `copy_latent_mse_1step ↓` (model-level) | 0.3446 ± 0.1308 |
| `action_explained_latent_variance_fraction ↑` | 0.0072 ± 0.0017（0.72%） |
| `predictor_action_to_state_variance_ratio ↑` | 0.0039 ± 0.0013（0.39%） |
| `z_effective_rank ↔` | 1.7991 ± 0.7253 |
| `h_effective_rank ↔` | 2.5965 ± 1.0323 |
| `pred_z_effective_rank ↔` | 1.8916 ± 0.7657 |
| `pred_h_effective_rank ↔` | 2.9075 ± 1.7853 |

价值头 readout（3 seeds 平均；`value_head_diagnostics.csv`）：

| hidden | params ↔ | final train MSE ↓（均值 ± std） | `value_real_corr ↑` | `value_imag1_corr ↑` | 复用给 |
|---:|---:|---:|---:|---:|---|
| 64 | 6,337 | 0.0406 ± 0.0054 | 0.5358 ± 0.0387 | 0.3324 ± 0.0193 | `value_only_h64`; `reward_plus_value_h64` |
| 128 | 20,865 | 0.0297 ± 0.0040 | 0.5566 ± 0.0432 | 0.3539 ± 0.0336 | `value_only_h128`; `reward_plus_value_h128` |
| 256 | 74,497 | 0.0398 ± 0.0105 | 0.5683 ± 0.0027 | 0.3473 ± 0.0051 | `value_only_h256`; `reward_plus_value_h256` |

- value head readout corr 随 hidden 仅小幅上升（real 0.536→0.557→0.568；imag 0.332→0.354→0.347），与 `value_only` 规划提升不成比例；`value_imag1_corr` 低于 real corr，且 h256 的 imag1 并不优于 h128。
- reward head held-out pre-action（1024 transitions，seed 777；`reward_head_diagnostics.csv`）：逐 seed `corr ↑` 0.2925 / 0.3007 / 0.3656，`AUC ↑` 0.7352 / 0.7996 / 0.7961，`R² ↑` -0.7182 / -0.5263 / -0.2970，`MSE ↓` 0.1530 / 0.1359 / 0.1155（目标均值 0.2281，预测均值 0.3134）。reward 头有一定排序信号（AUC 0.74–0.80）但**数值校准差（R² 全为负、整体高估）**，作为规划评分时也解释了 `reward_only` 未超过最佳 `value_only`。
- world model 逐 seed 诊断（`model_diagnostics.csv`）：`pred_norm_mse ↓` 0.9874 / 0.9949 / 1.0372；`action_explained_latent_variance_fraction ↑` 0.92% / 0.65% / 0.60%；`predictor_action_to_state_variance_ratio ↑` 0.00432 / 0.00243 / 0.00490；`pred_mse_1step ↓` 与 `copy_latent_mse_1step ↓` 几乎相等（139: 0.3294 vs 0.3336；140: 0.4781 vs 0.4806；141: 0.2278 vs 0.2196），说明 predictor 相比直接复制 latent 没有稳定优势，动作条件信号很弱。

## 5. 解释与边界

- **数据/容量解耦（阶段 1）**：4× 数据或约 2× 容量单独或同时扩大都未提高 `pellets/episode ↑`，且低于 `original`；因此固定 `original` 是符合预注册规则的唯一选择，不是事后挑选。容量单独略优于数据单独（`CAPACITY_ONLY_BETTER_THAN_DATA_ONLY`），但两者都不如原始配置。
- **价值头 / 评分（阶段 2）**：预注册规则给出 BOTH 标签，但拆开看：
  - 加宽价值头只在 `value_only` 评分下带来均值提升（+0.2083，即 72 episodes 多 15 pellets），且波动很大（per-seed 0.042–0.542）；`reward_plus_value` 下反而 `h64` 最好，说明收益与评分器耦合、不可外推为“价值头容量是通用瓶颈”。
  - 非 value 评分仅由 `reward_plus_value_h64` 比 `value_only_h256` 多 1 pellet / 72 episodes 触发 `> 1e-12` 阈值；`reward_only` 低于最佳 `value_only`。该 +1 pellet 差距远小于 seed 间标准差（0.19–0.28），不应解读为可靠的评分优越性。
  - 最佳绝对值仍很低（0.3472 ↑，约每 3 个 episode 1 个 pellet；距离 `17.5 ↓` 也高于部分其他臂），与先前 v7 瓶颈诊断一致：**predictor 动力学/动作条件与目标错配仍是主导限制，价值头/评分不是唯一或充分瓶颈**。
- 本阶段只使用 seeds 139–141、3 个种子、单一固定超参（600 steps、gamma=1.0、horizon=4、β=1.0），不声称总体显著性；未调 β/horizon、未扩数据或模型、未混入 SADL；未运行正式 seeds 0–9。representation/value/reward 诊断改善或差异不等于最终规划效果。

## 6. 下一项最小动作（具体、限定范围）

1. **单次只读 oracle 分解（零训练，最小动作）**：在固定 `original`、seeds 139–141 已训练模型上，复用同一 24×64 严格 CEM 设置和已训练价值头/奖励头，仅在 rollout 中把 predictor 的 `z_{t+1}=pred(z_t,a_t)` 替换为环境真实一步转移的 latent（不改变观察/动作接口，不训练新模型），比较 `value_only_h256` 与 `reward_plus_value_h64` 的 `pellets/episode ↑`、`mean_distance_px ↓`。这能直接量化当前固定配置下 predictor 误差的剩余上限；此前 v7 诊断（seeds 115–117）显示真实动力学替换带来约 4.28× 规划提升，而本阶段 predictor 诊断仍显示 `pred_mse≈copy_mse`、动作解释方差约 0.7%。
2. 仅当上述分解确认 predictor 是主要限制时，再预注册**一个**只改 predictor 动力学/动作条件训练目标的单变量变体（保持 64 episodes、default 容量、600 steps、同一规划评分与 β/horizon 不变），用全新 seeds 验证；不回到数据/容量扩展或价值头加宽。

## 7. 复现、完整性、测试与后处理披露

- 复现命令（与 `protocol.md` 一致）：

```bash
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_valuehead_planning_compare.py --healthcheck \
  --out experiments/sadl_valuehead_planning_compare/healthcheck.json \
  2>&1 | tee experiments/sadl_valuehead_planning_compare/healthcheck.log

PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_valuehead_planning_compare.py \
  --out experiments/sadl_valuehead_planning_compare/results.json \
  2>&1 | tee experiments/sadl_valuehead_planning_compare/run.log

PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  experiments/sadl_valuehead_planning_compare/make_summary.py \
  2>&1 | tee experiments/sadl_valuehead_planning_compare/make_summary.log
```

- Health check：`healthcheck.json`，mode=healthcheck，seed 139，7/7 runs，`passed=true`，13/13 检查全通过，wall `33.06 s < 1800 s`；正式结果 21/21 complete，`aborted_reason=null`，`exceeded=false`，wall `98.74 s < 1800 s`。
- 确定性 parity：`healthcheck_parity.json` 比较 seed 139 的模型记录（104 数值字段）与 7 个选项记录（64–70 数值字段/项），共 `585` 个数值字段，`overall_max_abs_diff = 0.0`，`all_exact = true`；timing 字段不参与比较；parity 仅技术一致性，不是科学判据。
- 冻结完整性：`integrity_before` 与 `integrity_after` 均为 `frozen_key_files_all_unchanged=true`（49 个冻结文件：Stage 1 的 31 个历史冻结文件 + 16 个 Stage 1 文件/脚本/测试 + `tiny_jepa/planning_latent.py` + `examples/latent_planning_eval.py`），`prior_screening_historical_hashes.all_unchanged=true` 且计数 `48`；Stage 1 所有文件未改动。
- 关键哈希：
  - `protocol.md`: `088d3cc598581a0bef76a207f1084652f5255df2284f53a5311ea481b50e3b71`
  - `examples/sadl_valuehead_planning_compare.py`: `617e5522605962ed30dcb9b792e175e241f6d4dfdad8f067d77795e0436cb587`
  - `results.json`: `583e64585500e047972ffce8ed8fcec05856fba580833ced64013cc5d9dc8c96`
  - `healthcheck.json`: `98a06890a5eb612b4af2ce2ef9bc6555f29a5af9c8cc379d9c6e65747a3e6381`
  - `healthcheck_parity.json`: `5097cd94e1ce9dffa99074641b25af62ea9aee0f6b60fcbc1144d0842567e20f`
  - `summary_table.csv`: `0abab2804be41d46ae9b2996d9630f8fce2d71ceb3f95ee84ba01da1a405b759`
  - `per_seed_metrics.csv`: `130644b443196c136c1ba69b9c645efd8e80cc28210b95232e8ea0a6a9cfec8b`
  - `value_head_diagnostics.csv`: `e8332271eeb38a189f43b7ecc9ad8c827337f0bc9a06f08bb379cd95c8cd85b0`
  - `reward_head_diagnostics.csv`: `f4f9048d81c1489581239bf9cbf39901a47fca6fb84a551aa0274d7f85833d31`
  - `model_diagnostics.csv`: `e5f142dbae070773cd739fea32fe156284ed0837b86410d12b98db36273ad51f`
  - `valuehead_planning_summary.png`: `9fd50daf393f08107ae686af1b49d5d8bbbe3a2f1bab1f51b96043e58b209e1c`
- **后处理披露**：正式 21 runs 与 healthcheck 完成后，仅对 `make_summary.py` 的图形排版做了修正（避免总标题左右被裁切、把数值标签放到误差棒/散点之上；不改变 CSV 数值、parity 计算或任何正式脚本/协议/原始 JSON）。`make_summary.py` 预注册哈希 `ac9a798069c5f53507fecfd17fb8881f7d0f9682e22721ba2af048671018fe75` → 修正后 `2f5a114d2719e74fb7a1eee9d6dab5fc6af0cc31857bce8922458a9d9ddecafa`；`protocol.md`、`examples/sadl_valuehead_planning_compare.py`、`healthcheck.json`、`results.json` 未改。
- 测试：`tests/test_sadl_valuehead_planning_compare.py`（预注册单测 7 passed）、`tests/test_sadl_valuehead_planning_compare_artifacts.py`（正式产物只读检查）、以及既有 Stage 1 产物检查均将在 `test_run.log` 记录；所有测试不训练模型、不改冻结文件。

## 8. Done / Unverified

- **Done**：
  1. 阶段 1 seeds 136–138 的 4 组世界模型 2×2 解耦（12 runs）与图/表/报告已提交，最佳世界模型按规则唯一选为 `original`；阶段 1 旧冻结结果未变。
  2. 阶段 2 在固定 `original`、全新 seeds 139–141 上完成每 seed 1 世界模型 + 3 价值头 + 7 规划选项（21 个规划 run），预注册 verdict、诊断表/逐 seed 表/图/报告、健康检查 13/13、seed 139 逐值 parity `0.0`（585 字段）、冻结完整性（49 + 48）与提交均已完成。
  3. 已明确回答：数据 4× 与容量 2× 均不有效（`NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE`，容量单独略优于数据单独）；最佳世界模型为 `original`；价值头容量仅对 `value_only` 有效（`VALUE_HEAD_CAPACITY_IMPROVES_ONE_SCORER`），非 value 评分仅以 +1 pellet / 72 episodes 触发 `NON_VALUE_SCORING_BEATS_BEST_VALUE_ONLY`，`reward_only` 更差，整体证据分裂且脆弱，不能称为稳健共同瓶颈；下一项最小动作为固定 `original` 上的零训练 predictor-oracle 只读规划分解。
- **Unverified**：
  - 未做显著性检验/置信区间（按任务预注册不使用 p 值或逐 seed 门槛）；3 seeds 小样本、方差较大，+1 pellet 的评分差异不能外推为总体优势。
  - 未验证 predictor-oracle 分解（下一项最小动作，尚未运行）；未训练任何 predictor 新变体；未运行正式 seeds 0–9；未测试其他 seeds、β/horizon 或 SADL 混合配置。
  - 本阶段结论仅适用于固定 `original` + residual + 600 steps + seeds 139–141 + 既定 CEM 配置；表示/诊断指标不代表最终任务效果。
