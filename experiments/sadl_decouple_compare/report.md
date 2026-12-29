# 阶段 1 结果报告：seeds 136–138 数据 4× 与容量约 2× 的 2×2 解耦

## 结论（先看）

- **唯一主判据**（3 seeds 均值）：`latent_value_cem_pellets_per_episode ↑`。
- **预注册因子判定：`NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE`**——数据 4× 的主效应为 **`-0.145833`**，容量约 2× 的主效应为 **`-0.090278`**，两者都不为正；单独因子对比 `single_factor_verdict = CAPACITY_ONLY_BETTER_THAN_DATA_ONLY`（`capacity_only − data_only = +0.055556`），但两者均值都低于 `original`。
- **未发现“仅数据 4×”或“仅容量 2×”有效**：`original`（64 episodes + 默认容量）均值 `0.5833 ± 0.1102` 最高；`data_only` 为 `0.2917 ± 0.0417`（较 `original` `-0.291667`）；`capacity_only` 为 `0.3472 ± 0.0241`（较 `original` `-0.236111`）；`both` 为 `0.3472 ± 0.1339`（较 `original` `-0.236111`）。
- **按预注册最佳世界模型选择规则选出的配置：`original`**（64 episodes / 2048 transitions，`capacity=default`，219,461 参数，`arm=residual`，`pred_residual=True`）。选择理由：`unique_highest_mean_pellets_per_episode`；未触发 `pred_norm_mse ↓` 或参数量并列裁决。该选择在运行前已写死规则，未看结果改规则。
- 诊断指标显示扩容/增数据确实改善了部分表示健康度（如 `both` 的 `pred_norm_mse ↓ = 1.0101`、`value_real_corr ↑ = 0.7319`、`z_effective_rank ↔ = 2.99` 均优于 `original` 的 `1.0466 / 0.5755 / 1.85`），但**未转化为规划 `pellets ↑` 提升**；不把表示健康改善冒充任务效果。
- 旧冻结结果及哈希未改动：运行前后 31 个固定文件 + 48 个历史哈希全部一致。

## 固定协议与运行

- 预注册协议：`experiments/sadl_decouple_compare/protocol.md`（sha256 `ef155dcce7626e899a4825e33b29e490baa0ad58823b0e61458ec8f7fd3191d0`，预注册提交 `d898067`）。
- 正式脚本：`examples/sadl_decouple_compare.py`（sha256 `4cb6b545e91478c846c1538bd01b6fdc73ecab37b02c1461a54795fc1a27e353`，运行后未改）。
- 正式结果：`experiments/sadl_decouple_compare/results.json`（sha256 `a19745fb6596483792468600d4e574943067749a0cfc9e3e751c599dd723acc0`），`mode=formal`，`complete=true`，12/12 runs，`aborted_reason=null`，`exceeded=false`，`wall_seconds=224.300657 s` < 2400 s；数据收集 64×32 与 256×32（seed 12345），held-out 16×32（seed 54321）。
- 四组配置均只用 `residual`（`pred_residual=True`，无 SADL）；固定 600 steps、batch 128、lr 3e-4、`sigreg_m=128`、`rollout_steps=0`、`train_ep_len=32`；value head `hidden=64`（6,337 参数）、`sigma=8.0`、imagined 4000、steps 1500、lr 1e-3、seed 0；严格 `value_only` latent-value CEM：24 episodes × 64 steps、`plan_seed=9000`、horizon=4、n_samples=64、n_elite=16、n_iters=3、gamma=1.0、`value_score_mode="sum"`、`allow_reward=False`（encode + predictor only）。

### 2×2 解耦表（3 seeds 均值 ± 样本标准差）

所有指标名后标注方向：`↑` 越大越好，`↓` 越小越好，`↔` 为无单一好坏方向的参考量。

| 配置 (`config_id`) | 数据 / 容量 | 参数量 ↔ | `pellets/episode ↑` 主判据 | `mean_distance_px ↓` 诊断 | `pred_norm_mse ↓` 诊断 | `action_explained_latent_variance_fraction ↑` 诊断 | `value_real_corr ↑` 诊断 | `value_imag1_corr ↑` 诊断 | 单 run 耗时 s ↔ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `original` | 64 ep / default | 219,461 | **`0.5833 ± 0.1102`** | 14.8951 ± 0.9616 | 1.0466 ± 0.0520 | 0.0075 ± 0.0034 | 0.5755 ± 0.0938 | 0.4096 ± 0.0190 | 11.50 |
| `data_only` | 256 ep / default | 219,461 | `0.2917 ± 0.0417` | 15.9434 ± 1.1778 | 1.0250 ± 0.0119 | 0.0112 ± 0.0030 | 0.7003 ± 0.0490 | 0.4695 ± 0.0663 | 10.81 |
| `capacity_only` | 64 ep / expanded | 451,973 | `0.3472 ± 0.0241` | 16.1295 ± 0.7779 | 1.0617 ± 0.0190 | 0.0115 ± 0.0071 | 0.6021 ± 0.0213 | 0.4360 ± 0.0356 | 25.84 |
| `both` | 256 ep / expanded | 451,973 | `0.3472 ± 0.1339` | 15.5791 ± 0.8109 | 1.0101 ± 0.0096 | 0.0155 ± 0.0011 | 0.7319 ± 0.0257 | 0.5355 ± 0.0379 | 26.27 |

补充参考量（↔）：`z_effective_rank` 均值依次 `1.85 / 2.18 / 2.63 / 2.99`，`h_effective_rank` 依次 `2.60 / 3.17 / 5.50 / 5.91`，`pred_mse_1step ↓` 依次 `0.2914 / 0.2277 / 0.1983 / 0.1763`，`copy_latent_mse_1step ↓` 依次 `0.2784 / 0.2222 / 0.1864 / 0.1746`。各配置 `pred_norm_mse` 均值均 `> 1`（`data_only` 1/3 seeds `< 1`；`both` 1/3 seeds `< 1`；`original` 与 `capacity_only` 0/3 seeds `< 1`），`predictor_beats_copy_by_config_diagnostic_only` 四组均为 `false`（仅诊断，不参与任何判定）。

### 预注册均值效应与选择

| 效应（第二项 − 第一项，`pellets/episode ↑`） | 数值 | 方向 |
|---|---:|---|
| `data_only − original`（默认容量下数据 4×） | -0.291667 | 负 |
| `both − capacity_only`（扩容量下数据 4×） | +0.000000（`1.11e-16`，容差内为 0） | 0 |
| **数据主效应** = 上两项均值 | **-0.145833** | 不为正 |
| `capacity_only − original`（64 episodes 下容量约 2×） | -0.236111 | 负 |
| `both − data_only`（256 episodes 下容量约 2×） | +0.055556 | 正 |
| **容量主效应** = 上两项均值 | **-0.090278** | 不为正 |
| 交互（描述性） = 扩容下数据效应 − 默认下数据效应 | +0.291667 | 仅描述 |
| `both − original`（两者合计） | -0.236111 | 负 |
| `data_only − capacity_only`（单因子互比） | -0.055556 | `capacity_only` 较高 |

- 预注册因子判定规则：数据主效应与容量主效应均 `> 1e-12` 才为正；两者均不为正 → `NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE`。
- 单因子互比：`data_only − capacity_only = -0.055556 < -1e-12` → `CAPACITY_ONLY_BETTER_THAN_DATA_ONLY`；但 `capacity_only` 相对 `original` 仍为 `-0.236111`。
- 最佳世界模型选择规则（预注册）：4 组配置 3 seeds 的均值中取 `pellets/episode ↑` 最高者；并列（`1e-12`）取 `pred_norm_mse ↓` 均值更低；仍并列取参数量更少；仍并列按固定顺序 `original, data_only, capacity_only, both`。本次 `original` 均值唯一最高（`0.583333`），其余三组差异均远超容差，未使用诊断指标裁决；`best_world_model.selected_config_id = original`，`selection_reason = unique_highest_mean_pellets_per_episode`。
- 未启用 `0.75` 下限，未用 p 值或逐 seed 数作通过门槛；`pred_norm_mse ↓` 与其余诊断仅用于解释，不改变判定。

### 逐 seed 主指标（`pellets/episode ↑`）

| 配置 | seed 136 | seed 137 | seed 138 | 均值 |
|---|---:|---:|---:|---:|
| `original` | 0.666667 | 0.625000 | 0.458333 | 0.583333 |
| `data_only` | 0.250000 | 0.291667 | 0.333333 | 0.291667 |
| `capacity_only` | 0.333333 | 0.375000 | 0.333333 | 0.347222 |
| `both` | 0.291667 | 0.500000 | 0.250000 | 0.347222 |

## 健康检查与冻结完整性

- 独立健康检查（`--healthcheck`）：seed 136 的 `original` 与 `both` 两 run，`experiments/sadl_decouple_compare/healthcheck.json`（sha256 `9a8d36f8a803bfc55b3d8c9989bb826b2de5e1a5926cdaeef6d192757819ede2`），10/10 技术检查通过（complete、无 aborted、未超时、wall `35.32 s` < 2400 s、expected runs、records valid、param_count 219,461/451,973、value_head 64/6,337、pred_norm 恒等式、24 个整数 pellets 与均值一致、24 个有限 distance、运行前后完整性）；不计入正式 12 runs。
- 正式批重跑全部 12 runs 后，seed 136 两坐标与健康检查逐值一致：`healthcheck_parity.json`（sha256 `e17daa5eb8e0409d7c774ba05c7925865e3ff110ec3872ab7b28462849d344ce`）每坐标 102 个数值字段，`overall_max_abs_diff = 0.0`，`all_exact = true`。
- 冻结完整性：运行前后 31 个固定文件（7 个基线关键产物 + 7 个 budget 产物 + 12 个 capacity 产物 + capacity 脚本/测试 + `tiny_jepa/model.py`、`tiny_jepa/train.py`）与 48 个历史哈希均 `all_unchanged = true`。

## 产物与测试、后处理披露

- 表：`summary_table.csv`（4 行；所有指标名称带 ↑/↓ 或 ↔）、`per_seed_metrics.csv`（12 行）。
- 图：`decouple_planning_summary.png`（A 主指标 2×2 交互图；B `pred_norm_mse ↓` 诊断及 copy=1.0 线；C 表示/价值相关诊断；D 耗时与参数量）。
- 日志：`healthcheck.log`、`run.log`、`make_summary.log`。
- 复现命令见 `protocol.md` 第 5 节；纯 NumPy 运行，`PYTHONIOENCODING=utf-8`。
- 测试：`tests/test_sadl_decouple_compare.py` 单测与 `tests/test_sadl_decouple_compare_artifacts.py` 产物只读检查；连同既有容量/模型测试通过（`25 passed, 1 skipped`；见 `test_run.log` 与最终提交）。
- **后处理披露（仅汇总脚本修复，协议/正式脚本/原始 results.json 均未改）**：预注册 `make_summary.py` sha256 `3ac8bbf62980586920807852dc1feb4901ea962e5791da41dc42428dc4889196`；运行后修复两处仅影响图/文本生成的问题——(1) 图中读取 `best_world_model_selection.selection.selection_reason`（首次为 `1780e3d4b7ddcaf3ac393ec6d0309c0b969ca880aa6fecf061fef60fac95770b`）；(2) 调整面板 A 注释位置与面板 B copy 基线图例、A 数值标签位置（最终 `70238dc7140fae494baea040fa99c7ed63da0c3fe777f6aee8e1a077cfdc1de3`）。`summary_table.csv` / `per_seed_metrics.csv` / `decouple_planning_summary.png` / `healthcheck_parity.json` 由最终版生成；`results.json` 的 `script_sha256 = 4cb6b545...` 与正式脚本一致。相应地，单测 `tests/test_sadl_decouple_compare.py` 中原本要求“当前 `make_summary.py` 哈希等于预注册哈希”的检查在运行后改为保留预注册哈希字面量检查（仅测试断言调整，协议/正式脚本/原始结果/预注册哈希记录均未改；当前单测 sha 与协议中预注册 sha 的差异仅来自该断言调整与 `test_run.log` 记录）。

## 边界与下一步

- 本阶段是单次 3 seeds 小样本描述性对照，方差较大（如 `original` 与 `both` 的 seed 标准差约 0.11–0.13），不对总体显著性作声称；只按预注册均值规则给出结论。
- 本阶段固定 600 steps 与固定 value head `hidden=64`；因此“价值头容量/规划评分是否是瓶颈”不能由本阶段回答。
- 阶段 2 将只使用本阶段选出的 **`original`** residual 世界模型配置（64 episodes、`capacity=default`、`pred_residual=True`、600 steps 等同固定超参），在全新 seeds 139–141 上每个 seed 只训练一次世界模型，复用同一模型检查价值头 `hidden=64/128/256` 与规划评分 `value_only` / `reward_only` / `reward_plus_value (β=1.0)`，另行预注册后运行。

## Done / Unverified

- **Done**：seeds 136–138 的 4 组配置（均 residual）12/12 runs 完成，2×2 解耦表与图、预注册最佳配置选择（`original`）、健康检查及逐值一致性、冻结完整性、测试与提交。
- **Unverified**：未做显著性/置信区间推断（按任务要求不设 p 值门槛）；未在其它 seeds 或更长训练上重复本阶段；阶段 2 价值头/规划评分瓶颈尚未运行（将在下一阶段协议预注册后验证）。
