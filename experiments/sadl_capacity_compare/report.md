# Seeds 133–135 训练数据 4× + 模型容量约 2× 对照报告

- 状态：**已完成**（formal 12/12 runs，wall `309.83 s` < 2400 s，无异常/超时）
- 预注册协议：`protocol.md`（sha256 `7545b20a2ee6106993b8f133ef6375e89178be37242b4b878f64f1add3dfa8b9`）
- 正式脚本：`examples/sadl_capacity_compare.py`（sha256 `7f5cefea7048b2eb6efc56ff01d8b1a4caddce220b2d39d800a840d2e9fe5a2e`）
- 结果运行基线 commit：`c4049cbe65faa14f959f1c2e2be988b9c8ea5839`（可选容量实现 commit `dccd1eb`）
- 原始结果：`results.json`（sha256 `2713e461c0debf560629b9484323756e26836d34aa073f1fdfd2148108560710`）
- 汇总脚本 `make_summary.py` 未改动：sha256 仍为预注册值 `9375789aa906c19f1f9e22318ac1197664fe332d8824a627728f1bc64067074f`

## 1. 结论速览（先看这里）

**规划扩容判据（唯一主指标均值 `latent_value_cem_pellets_per_episode ↑`，3 seeds 均值，tie tolerance 1e-12）：**

- `verdict` / `planning_expansion_verdict` = **`EXPANSION_IMPROVES_PLANNING_ONE_ARM`**
- 仅 `residual` 臂均值小幅上升：`0.3333 → 0.3611`，Δ = **`+0.027778`**
- `sadl_residual` 臂均值下降：`0.2639 → 0.2500`，Δ = **`-0.013889`**
- 因此**不能称为 4× 数据 + 约 2× 容量带来了两臂一致的规划改善**；改善只出现在一个臂，幅度很小，且逐 seed 不一致（见下表，仅作背景，不作门槛）。

**SADL 优势判据：**

- `sadl_advantage_verdict` = **`SADL_ADVANTAGE_NOT_MAINTAINED_BOTH_CONFIGS`**
- 原配置：`sadl_residual − residual` = `0.2639 − 0.3333` = **`-0.069444`**
- 扩容配置：`sadl_residual − residual` = `0.2500 − 0.3611` = **`-0.111111`**
- 扩容后 SADL 相对 residual 的优势不但没有保持，差值还再下降 **`-0.041667`**。本轮 3 个全新 seeds 上，两配置均是 residual 均值更高。

**预测器是否超过 copy（`pred_norm_mse ↓ < 1` 仅作诊断，不门控）：**

- 均值意义上：`original_residual` 为 `1.0133`（未超过）；`original_sadl_residual` 为 `0.9982`（边际低于 1）；`expanded_residual` 为 `0.9828`（低于 1，且 3/3 seeds <1）；`expanded_sadl_residual` 为 `0.9984`（边际低于 1，仅 1/3 seeds <1）。
- 按协议诊断口径（各配置均值 `< 1 − 1e-12`）：`predictor_beats_copy_expanded_both_arms_diagnostic_only = true`（扩容后两臂均值均低于 copy），但这是 **1-step latent MSE 的归一化诊断**；`expanded_sadl_residual` 仅低 `0.000700`，远不是稳健超过，更不等于多步规划或最终任务已解决。

## 2. 设计事实与可复现口径

本轮是 Kong 要求的全新 seeds `133–135`、4 配置 × 3 seeds = 12 runs 的有界 2×2 检查，不是对旧冻结 v2 结论的重写；旧冻结结果只读未改动。未启用 `0.75` 下限、p 值或逐 seed 数门槛；`pred_norm_mse ↓`、copy baseline 等仅作诊断。没有运行正式 seeds `0–9`。

| config id | 数据档 | 训练 episodes（transitions） | 容量 | 臂 | 参数量 |
|---|---|---:|---|---|---:|
| `original_residual` | original | 64（2,048） | default | residual | 219,461 |
| `original_sadl_residual` | original | 64（2,048） | default | sadl_residual | 219,461 |
| `expanded_residual` | expanded | 256（8,192，4×） | expanded | residual | 451,973 |
| `expanded_sadl_residual` | expanded | 256（8,192，4×） | expanded | sadl_residual | 451,973 |

- 其余沿用 v2 固定配置：600 training steps，batch 128，lr `3e-4`，`train_seed=12345`，held-out 16×32（`eval_seed=54321`），same `plan_seed=9000`，strict latent-value CEM planning 24 episodes × 64 steps，`value_hidden=64`、`value_steps=1500`、`value_imagined=4000` 不变。未扫训练步数，未改单局 64 步。
- 数据事实：256-episode 集合同一 `collect_episodes(..., seed=12345)` RNG 流的前 64 episodes 与 64-episode 集合相同，另加 192 个新 episodes。held-out 对所有配置完全相同。
- 容量事实（`tiny_jepa/model.py`，`capacity="expanded"` opt-in）：输入层 1024、`latent_dim=32` 不变；encoder `1024→256→128→32`（默认 `1024→128→64→32`），predictor `37→128→32`（默认 `37→64→32`），reward `37→128→1`、decoder `32→128→1024` 随隐层宽度统一缩放；pellet/agenth `32→32→2` 不变；价值头 `LatentValue` 固定 `hidden=64`（64-64-1 MLP，6,337 参数）。总参数 `451,973 / 219,461 = 2.059468`（+232,512）。
- 默认路径逐位不变：默认训练金哈希保持 `13851156...`（default）与 `099f0512...`（residual+residual-site SADL）；默认 checkpoint 序列化不写 `capacity` key，expanded 才写 `"capacity": "expanded"`，旧 checkpoint 仍按 `default` 读取。

## 3. 主指标均值、差值与诊断

### 3.1 各配置汇总（3 seeds 均值 ± 标准差）

| Config | `pellets/episode ↑` | `mean_distance_px ↓` | `pred_norm_mse ↓` | `pred_mse_1step ↓` | `copy_latent_mse_1step ↓` | `action_explained_latent_variance_fraction ↑` | `predictor_action_to_state_variance_ratio ↑` | `value_real_corr ↑` | `value_imag1_corr ↑` | 平均总耗时 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `original_residual` | 0.3333 ± 0.1667 | 16.4302 ± 1.8636 | 1.0133 ± 0.0213 | 0.2437 ± 0.0519 | 0.2413 ± 0.0558 | 0.0071 ± 0.0012 | 0.0032 ± 0.0005 | 0.5222 ± 0.0449 | 0.4031 ± 0.0168 | 11.31 |
| `original_sadl_residual` | 0.2639 ± 0.1049 | 16.5570 ± 0.9301 | 0.9982 ± 0.0087 | 0.2111 ± 0.0502 | 0.2117 ± 0.0517 | 0.0071 ± 0.0018 | 0.0040 ± 0.0004 | 0.5511 ± 0.0501 | 0.3798 ± 0.0399 | 12.97 |
| `expanded_residual` | 0.3611 ± 0.0867 | 16.5885 ± 1.6510 | 0.9828 ± 0.0116 | 0.2216 ± 0.0261 | 0.2256 ± 0.0286 | 0.0130 ± 0.0078 | 0.0057 ± 0.0008 | 0.7582 ± 0.0363 | 0.5102 ± 0.0135 | 28.22 |
| `expanded_sadl_residual` | 0.2500 ± 0.0417 | 17.0732 ± 0.5694 | 0.9984 ± 0.0229 | 0.1972 ± 0.0211 | 0.1979 ± 0.0257 | 0.0133 ± 0.0086 | 0.0076 ± 0.0007 | 0.7562 ± 0.0335 | 0.5272 ± 0.0129 | 50.42 |

完整字段（含 `pred_h/z_effective_rank`、桥激活等）见 `summary_table.csv`；逐 seed 数值见 `per_seed_metrics.csv` 与 `results.json`。

### 3.2 预注册配对比较（主指标 `pellets/episode ↑`，second − first）

| 比较 | first 均值 | second 均值 | 均值差（↑ 为正表示改善） | 逐 seed 差（仅背景） | 预注册判定含义 |
|---|---:|---:|---:|---|---|
| `expansion_residual` | 0.3333 | 0.3611 | **`+0.027778`** | `+0.125000, 0, -0.041667` | 仅 residual 臂均值小幅上升 |
| `expansion_sadl_residual` | 0.2639 | 0.2500 | **`-0.013889`** | `+0.041667, +0.041667, -0.125000` | sadl 臂均值下降 |
| `sadl_original` | 0.3333 | 0.2639 | **`-0.069444`** | `0, -0.083333, -0.125000` | 原配置 SADL 未占优 |
| `sadl_expanded` | 0.3611 | 0.2500 | **`-0.111111`** | `-0.083333, -0.041667, -0.208333` | 扩容配置 SADL 未占优 |

（逐 seed 符号计数与 exact sign-flip p 只写入原始 JSON 作为背景元数据，按协议不用于任何结论或门槛；未启用 0.75 下限。）

### 3.3 预测器 vs copy（仅诊断）

`pred_norm_mse ↓ = pred_mse_1step ↓ / copy_latent_mse_1step ↓`；`< 1` 表示 1-step predictor MSE 低于 copy-last-latent baseline。

| Config | `pred_norm_mse ↓` 均值 | 逐 seed 值 | seed < 1 数 | `pred_mse_1step ↓ − copy ↓` | 均值口径是否低于 copy |
|---|---:|---|---:|---:|---|
| `original_residual` | 1.0133 | `0.9973, 1.0053, 1.0374` | 1/3 | +0.002440 | 否 |
| `original_sadl_residual` | 0.9982 | `0.9883, 1.0044, 1.0020` | 1/3 | -0.000591 | 是（边际） |
| `expanded_residual` | 0.9828 | `0.9826, 0.9945, 0.9714` | 3/3 | -0.004056 | 是 |
| `expanded_sadl_residual` | 0.9984 | `0.9747, 1.0203, 1.0003` | 1/3 | -0.000700 | 是（边际） |

扩容后 `expanded_residual` 是唯一同时满足 3/3 seeds `<1`、且均值较明显低于 copy 的配置；`expanded_sadl_residual` 的均值优势仅 `-0.000700`，不能称为稳健。按协议诊断标记：`predictor_beats_copy_by_config_diagnostic_only = {original_residual: false, original_sadl_residual: true, expanded_residual: true, expanded_sadl_residual: true}`；`predictor_beats_copy_expanded_both_arms_diagnostic_only = true`。

### 3.4 表示诊断、有效秩与 q/k 桥（均为诊断/参考量，不作门槛）

有效秩为参考量（`↔`，无单一越大越好方向，按均值 ± std 报告）：

| Config | `h_effective_rank ↔` | `pred_h_effective_rank ↔` | `z_effective_rank ↔` | `pred_z_effective_rank ↔` |
|---|---:|---:|---:|---:|
| `original_residual` | 3.3352 ± 0.0893 | 3.4375 ± 1.4524 | 2.1201 ± 0.1190 | 2.2565 ± 0.1225 |
| `original_sadl_residual` | 3.6830 ± 0.1955 | 16.6504 ± 3.2737 | 2.2867 ± 0.2034 | 2.4027 ± 0.2331 |
| `expanded_residual` | 3.8746 ± 0.7972 | 2.6614 ± 0.9384 | 2.0877 ± 0.4038 | 2.2013 ± 0.4865 |
| `expanded_sadl_residual` | 4.7498 ± 1.0097 | 7.6532 ± 1.2795 | 2.4405 ± 0.5388 | 2.5951 ± 0.6062 |

- **动作可解释方差**：扩容把 `action_explained_latent_variance_fraction ↑` 从约 `0.0071` 翻倍到 `0.0130`（residual）与 `0.0133`（sadl），`predictor_action_to_state_variance_ratio ↑` 从 `0.0032→0.0057`（residual）与 `0.0040→0.0076`（sadl）。方向一致，但绝对水平仍低（约 1.3%），只说明预测器对动作的敏感度上升，不能冒充规划效果。
- **价值预测相关**：`value_real_corr ↑` 从 `0.5222→0.7582`（residual）、`0.5511→0.7562`（sadl）；`value_imag1_corr ↑` 从 `0.4031→0.5102`（residual）、`0.3798→0.5272`（sadl）。扩容后价值头与真实/想象潜变量的相关性明显提高，但同一数据档也改变了价值头的 real-latent pool（2,112→8,448），这是预先写明的边界，不能把相关提升单独归因于容量。
- **q/k 桥诊断**（现有探针输出，参考量 `↔`；`bridge_active` 是探针阈值标记，不是 SADL 训练收益）：
  - `bridge_active` / `pred_bridge_active` 为 1 的 seed 数：original 两配置 `0/3`；expanded 两配置均 `1/3`（seed 134）。
  - `residual_bridge_active`：所有 4 配置均 `3/3`。
  - 均值参考：`q ↔` 分别为 `0.000430 / 0.057357 / 0.073219 / 0.167053`，`k ↔` 分别为 `0.178102 / 0.190476 / 0.155448 / 0.173673`，`pred_q ↔` 为 `0.043233 / 0.065806 / 0.092052 / 0.197789`，`pred_k ↔` 为 `0.205422 / 0.509598 / 0.118465 / 0.234609`，`residual_q ↔` 为 `0.661174 / 0.797003 / 0.804524 / 0.849813`，`residual_k ↔` 为 `0.205422 / 0.509598 / 0.118465 / 0.234609`（顺序：`original_residual / original_sadl_residual / expanded_residual / expanded_sadl_residual`）。
  - 注意 `expanded_residual` 也出现 1/3 `bridge_active`，说明这是统一评估探针的输出，不应解释为“扩容 residual 臂启用了 SADL”。本轮没有证据表明 q/k 桥以可规划收益的方式被 SADL 利用；SADL 在两配置均未带来规划均值优势。

### 3.5 参数量与耗时

| Config | 参数量 | train 均值 (s) | value head 均值 (s) | diagnostics 均值 (s) | planning 均值 (s) | 单 run 总均值 (s) | 3 runs 合计 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `original_residual` | 219,461 | 8.52 | 0.58 | 0.05 | 2.15 | 11.31 | 33.92 |
| `original_sadl_residual` | 219,461 | 10.13 | 0.59 | 0.05 | 2.20 | 12.97 | 38.92 |
| `expanded_residual` | 451,973 | 24.93 | 0.63 | 0.33 | 2.33 | 28.22 | 84.65 |
| `expanded_sadl_residual` | 451,973 | 46.98 | 0.62 | 0.31 | 2.50 | 50.42 | 151.26 |

正式批次脚本内 `wall_seconds = 309.8304 s`（`runs_wall_seconds = 308.7824 s`），低于 2400 s 上限；`exceeded=false`，`complete=true`，`aborted_reason=null`。扩容后单 run 训练耗时约 2.9–4.1×（sadl 臂额外开销更大），与参数/数据规模增幅同量级。

## 4. 健康检查与冻结完整性

- 健康检查（独立 `--healthcheck`，seed 133：`original_residual`、`expanded_sadl_residual`，不计入正式 12 runs）：`passed=true`，10/10 技术检查为真，`completed_runs=2/2`，`wall_seconds=50.42 s`，sha256 `8a69f0f23e1dd084260726d9861a344f04d054e26e9534c95d39d05857a88ce4`。
- 确定性核验：健康检查的 seed 133 两条记录与正式批次对应坐标在全部 49 个数值 metric 上**逐值相等（最大绝对差 `0.0`）**，`per_episode_pellets` 完全一致（两个坐标均如此）。
- 正式 `results.json` 完整性：`integrity_before` 与 `integrity_after` 均为 `frozen_key_files_all_unchanged=true`（14 个受保护文件：既有 7 个 key 文件 + `experiments/sadl_budget_compare/` 7 个已冻结产物）且 `prior_screening_historical_hashes.all_unchanged=true`（48 条历史哈希）。旧冻结结果与代码未被改动。
- 协议与脚本运行后哈希与预注册一致；`make_summary.py` 运行后哈希与预注册一致（无需 post-run 修复）。

## 5. 直接回答 Kong 的四个问题

1. **4× 数据 + 约 2× 容量是否提升规划均值？**
   - 仅 `residual` 臂均值小幅提升 `+0.027778`（`0.3333 → 0.3611`），`sadl_residual` 臂均值下降 `-0.013889`（`0.2639 → 0.2500`）。判据为 `EXPANSION_IMPROVES_PLANNING_ONE_ARM`，**没有达到两臂一致改善**。`mean_distance_px ↓` 两臂扩容后反而略差（residual `16.43→16.59`，sadl `16.56→17.07`）。因此本轮数据与容量尺度只带来很小且方向不一致的规划均值变化，不能证明“增加数据 + 适当增加容量”普遍提升规划。

2. **预测器是否超过 copy？**
   - 按均值诊断口径，扩容后两臂 `pred_norm_mse ↓` 均 `<1`：`expanded_residual 0.9828`（3/3 seeds）、`expanded_sadl_residual 0.9984`（1/3 seeds）；原配置 `original_residual 1.0133` 未超过、`original_sadl_residual 0.9982` 边际。协议布尔标记为 `predictor_beats_copy_expanded_both_arms_diagnostic_only=true`，但只有 `expanded_residual` 较稳健，`expanded_sadl_residual` 仅边际；且该指标是 1-step latent MSE 诊断，不等于多步预测或规划任务层级的效果。

3. **SADL 相对 residual 的优势是否保持？**
   - **没有保持**：原配置 `-0.069444`，扩容配置 `-0.111111`；`SADL_ADVANTAGE_NOT_MAINTAINED_BOTH_CONFIGS`。扩容后 SADL 效应还下降 `-0.041667`。本轮全新 seeds `133–135` 两配置均为 residual 规划均值更高。（此前 seeds `130–132` 预算对比的 SADL 正优势属于不同 seeds 的历史结果；本轮未复现，不应混用。）

4. **如果没有改善，需要更换哪些数据/容量尺度或模型因素？**
   - 先承认本轮 2×2 将 **数据 4×、世界模型容量约 2×、价值头 real-latent pool 4×** 捆绑在一起，且训练步数固定 600、`latent_dim=32`、价值头 `hidden=64`（6,337 参数）固定；因此不能分离各因素。若继续，优先做以下受控单因素/解耦实验（均为下一步假设，不是本轮已验证结论）：
     - **数据与步数解耦**：分别跑“仅数据 4×（default 容量）”与“仅容量 2×（64 episodes）”，并设置与数据量匹配的步数/epoch 控制（当前 600 steps × batch 128 = 76,800 次采样，约等于在 8,192 条 unique transitions 上过 9.4 遍；数据量是否仍是瓶颈需用算力匹配的步数检验）。同时考虑更换数据来源/多样性，而不是只延长同一生成器流。
     - **容量尺度/表示瓶颈**：扩容后 `h_effective_rank`/`z_effective_rank` 仅小幅上升（约 3.3–4.7 / 2.1–2.4 ↔），`action_explained_latent_variance_fraction ↑` 仅约 1.3%，`pred_norm_mse ↓` 仅 `0.983–0.998`；固定 `latent_dim=32` 和输入 1024 可能限制了容量兑现。下一轮应考虑增大 `latent_dim`（或改变预测器结构/目标，而不仅是加宽 MLP），并单独检验世界模型预测误差能否稳定低于 copy。
     - **价值头与评估头**：`value_real_corr ↑`/`value_imag1_corr ↑` 在扩容后明显提高（约 `0.52→0.76`、`0.40→0.51` 等），但价值头容量仍为 `hidden=64`（6,337 参数），且其 real-latent pool 被数据档同时放大。规划提升有限时，应单独扫描价值头容量及其 real/imagined 混合（解耦数据档），检验规划瓶颈是否在价值头而非世界模型宽度。
     - **SADL 自身**：SADL 在本轮两配置均未占优且扩容后更差；下一步应优先检查 SADL 的注入位置（residual 站点）、正则/桥梁权重与目标设计（例如与预测器的多步误差/表示健康如何耦合），而不是继续单纯放大数据或宽度。q/k 桥探针在 original 两配置 `0/3`、expanded 两配置 `1/3`（且 residual 臂也出现 `1/3`），不足以证明 SADL 桥已有效参与规划。

## 6. 测试、复现与产物清单

测试（纯 NumPy，`PYTHONIOENCODING=utf-8`）：

- 本轮运行结果：`tests/test_capacity.py`、`tests/test_sadl_capacity_compare.py`、`tests/test_sadl_capacity_compare_artifacts.py`、`tests/test_model.py`、`tests/test_sadl_v2.py`、`tests/test_sadl.py` 共 **88 passed, 1 skipped in 6.09s**（`test_run.log` 留存）。
- 实现与协议测试：`tests/test_capacity.py`、`tests/test_sadl_capacity_compare.py`（含默认路径金哈希、参数量、checkpoint 兼容性、决策规则、健康检查 validator）。
- 产物只读测试：`tests/test_sadl_capacity_compare_artifacts.py`（校验 12 runs、协议/脚本/汇总脚本哈希、健康检查逐位一致、CSV/PNG 与结论 token）。

复现命令：

```bash
set -o pipefail
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python -m pytest \
  tests/test_capacity.py tests/test_sadl_capacity_compare.py \
  tests/test_sadl_capacity_compare_artifacts.py \
  tests/test_model.py tests/test_sadl_v2.py tests/test_sadl.py -q

PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python examples/sadl_capacity_compare.py \
  --healthcheck --out experiments/sadl_capacity_compare/healthcheck.json \
  2>&1 | tee experiments/sadl_capacity_compare/healthcheck.log

PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python examples/sadl_capacity_compare.py \
  --out experiments/sadl_capacity_compare/results.json \
  2>&1 | tee experiments/sadl_capacity_compare/run.log

PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  experiments/sadl_capacity_compare/make_summary.py
```

产物（均在 `experiments/sadl_capacity_compare/`）：

- `protocol.md`、`healthcheck.json/.log`、`results.json`、`run.log`
- `summary_table.csv`（4 配置，所有指标带 ↑/↓/↔ 标注）、`per_seed_metrics.csv`（12 runs）
- `capacity_planning_summary.png`（主指标、pred_norm_mse/copy 诊断、动作可解释方差、耗时/参数量）
- `make_summary.py`（sha256 `9375...` 未变）、`make_summary.log`
- 代码：`tiny_jepa/model.py`、`tiny_jepa/train.py`、`examples/sadl_capacity_compare.py`；测试：`tests/test_capacity.py`、`tests/test_sadl_capacity_compare.py`、`tests/test_sadl_capacity_compare_artifacts.py`

## 7. 边界与未验证事项（Done / Unverified）

**Done（已验证）**

- 可选容量实现、默认路径逐位不变与金哈希、checkpoint 兼容性、参数量核验（default 219,461 / expanded 451,973，ratio 2.0595）。
- seeds 133–135 的 4 配置 × 3 = 12 个正式 run 全部完成，健康检查 10/10、seed 133 两坐标 metric 逐值一致（最大差 0.0），协议/脚本/汇总脚本哈希一致。
- 冻结文件 14 个 + 历史哈希 48 个运行前后均 intact；旧冻结结果未改动。
- 主结论、诊断数字、参数量、耗时与图已保存并可由上述命令复现。

**Unverified / 边界**

- 只有 3 个新 seeds、每个配置 3 runs，均值判据不是统计显著性检验；未用 p 值、逐 seed 门槛或 0.75 下限。
- 诊断指标（`pred_norm_mse ↓`、动作可解释方差、有效秩、q/k 桥、价值相关等）只作分阶段诊断，未被当作规划/最终任务成功的替代指标。
- 数据档与价值头 real-latent pool 同时变化（协议预先披露）；本轮未分离数据、容量、步数、价值头容量、`latent_dim` 或 SADL 设计因素，因此第 5 节第 4 问的后续方向是待验证假设，不是已完成实验。
- 未运行正式 seeds `0–9`，未修改 `experiments/sadl_budget_compare/` 或其他旧冻结实验产物；`make_summary.py` 未发生 post-run 修复。
