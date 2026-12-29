# 用户指定简化口径追加分析：SADL 加入后相对 baseline 的主指标均值比较（事后分析，非原预注册判定）

> **定位：事后（post-hoc）、用户指定简化口径的只读追加分析，不是原预注册判定，不修改任何冻结历史结果、预注册文件、JSON、日志或原 verdict。**
> 本轮不重新训练、不重新评估、不重新计算 per-seed 原始指标；仅从已冻结的正式 10-seed v1/v2 `results.json` 读取每臂每 seed 的 `metrics` 并汇总。按 Kong 新要求，本报告**不启用 `0.75` 规划有效性下限、不要求 SADL 相对 `residual` 有 Gate B 增量、不以 p 值或 10/10 seeds 作为通过阈值**；只看：加入 SADL 的项目臂其两项主指标的**均值**是否优于 `baseline`。

- 日期：2026-12-29（Asia/Shanghai）
- 原始来源（冻结正式 10-seed 结果，未改动）：
  - v1 `experiments/sadl_trial/results.json`：sha256 `fc167d39781b9311afc690874389dad7093b39179948588f9dbdb581eb8e0750`
  - v1 报告 `experiments/sadl_trial/report.md`：sha256 `4d111e2892d23cfa8a2a6058a6e14defe1d5ddee5ab7a51e595265af07de5e0c`
  - v2 `experiments/sadl_trial_v2/results.json`：sha256 `b0b1a20e28eb9baf2311cd2fa32538cfb966fb7d88d90bd9e80f305364cbcb05`
  - v2 报告 `experiments/sadl_trial_v2/report.md`：sha256 `308d6cb6189d7ce049f7f258ee817b85cc2c7ba352cb5383827593dad1d9a211`
- 原冻结判定（保持原样，不追溯改写）：
  - v1：`verdict = FAIL`（`prediction_primary_pass=false, planning_primary_pass=false, overall_pass=false`）
  - v2：`verdict = ARCHITECTURE_ONLY`（`gate_A_pipeline_pass=true, gate_B_sadl_incremental_pass=false`；原判定明确说明收益归因于残差架构而非 SADL 增量）
- 一致性：v2 `consistency_check.baseline_matches_sadl_trial` 显示 v2 `baseline` 与 v1 `baseline` 在 10/10 seeds 上逐指标一致（`max_abs_metric_diff=0.0`、`max_abs_per_episode_pellets_diff=0.0`）；两处 `baseline` 是同一冻结基线，不是两次独立基线。

事实来源约定：**[论文公式]** SADL 目标 `L = L_task + λ_D D(Z) + λ_S S(H, sg(Z))`；**[项目代码事实]** 本仓库与冻结脚本行为；**[实验事实]** 以下数字均直接读取自上述冻结 `results.json`（或由其中每 seed 原始 `metrics` 重新求均值复核）。

## 0. 结论（先给结果）

**按用户指定的简化口径（只看均值、无 `0.75` 下限、无 Gate B 要求、p 值与逐 seed 数仅背景）：**

- **v2 `sadl_residual` 相对 `baseline`：两项主指标均值均更好。** `pred_norm_mse ↓` 均值从 `1.1119` 降到 `1.0266`（均值改善 `0.0853`，10/10 seeds 改善）；`latent_value_cem_pellets_per_episode ↑` 均值从 `0.3958` 升到 `0.4875`（均值差 `+0.0917`，7/10 seeds 改善）。**按“仅比较均值”的简化口径，`sadl_residual` 是“比 baseline 提高”的。**
- **v1 `sadl` 相对 `baseline`：仅规划主指标均值更好，预测主指标均值变差。** `latent_value_cem_pellets_per_episode ↑` 从 `0.3958` 升到 `0.4333`（`+0.0375`，6/10 seeds 改善）；但 `pred_norm_mse ↓` 从 `1.1119` 升到 `1.1635`（改善方向 `-0.0517`，0/10 seeds 改善，即 10/10 变差）。**按两项主指标分别看，v1 是“规划↑：是；预测↓：否”的一升一降，不能称为两项均优于 baseline。**
- **边界（必须同时说明）：v2 相对 baseline 的整体改善不能单独归因于 SADL。** v2 的 `residual` 臂（无 SADL、仅残差 predictor）本身已把 `pred_norm_mse ↓` 从 `1.1119` 降到 `1.0220`（改善 `0.0899`，10/10 seeds 改善），甚至略好于 `sadl_residual` 的 `1.0266`；`sadl_residual` 相对 `residual` 的预测增量实际为 `-0.0046`（4/10 seeds 改善，背景），规划增量 `+0.0500`（6/10 seeds 改善，背景）。因此“`sadl_residual` 相对 baseline 提高”是**残差架构 + SADL 整体管线相对 baseline**的结果，不能作为 SADL 单独贡献的证据；原 v2 Gate B 未通过、原判定仍为 `ARCHITECTURE_ONLY`。
- **后续 screening 不能拼接比较：** v3–v7 及后续筛选（seeds 103 起）没有同 seed 的 `baseline` 臂，不能拿 v1/v2 的 seeds 0–9 `baseline` 与它们跨 seed 拼接比较；本报告只限 v1/v2 同 seed 正式 10-seed 数据。

## 1. 口径与计算定义

- 两项主指标（方向已标注）：
  - `pred_norm_mse ↓`（越低越好）
  - `latent_value_cem_pellets_per_episode ↑`（越高越好）
- **相对 baseline 的均值差（改善方向，正数=更好）**：
  - `pred_norm_mse ↓`：`mean(baseline) − mean(arm)`
  - `latent_value_cem_pellets_per_episode ↑`：`mean(arm) − mean(baseline)`
- **按新口径是否提高**：仅检查上述改善方向均值差是否 `> 0`；不施加 `0.75` 下限、不要求 Gate B 增量、不以 p 值或 seeds 改善数量作为通过门槛。
- **逐 seed 改善数 / p 值（仅背景，不决定是否提高）**：逐 seed 改善数 = 配对改善方向差 `> 0` 的 seed 个数（10 seeds，无并列）；p 值为原冻结结果中的 exact one-sided sign-flip p，仅作背景展示。
- 均值 ± 样本标准差（ddof=1）取自冻结 `results.json` 的 `arms.*.summary`，并用每 seed `runs[*].metrics` 重新计算复核一致。

## 2. 最终结论表：每臂两项主指标均值、相对 baseline 均值差、按新口径是否提高、原始来源

| 实验 / 臂 | 主指标（方向） | 该臂均值 ± std（10 seeds） | 相对 baseline 均值差（改善方向，正=更好） | 逐 seed 改善数（背景） | 按新口径是否提高（只看均值） | 原始来源 |
|---|---|---:|---:|---:|---|---|
| v1 `baseline` | `pred_norm_mse ↓` | `1.1119 ± 0.0473` | `0.0000`（基线） | — | 基线 | `experiments/sadl_trial/results.json` |
| v1 `sadl` | `pred_norm_mse ↓` | `1.1635 ± 0.0417` | **`-0.0517`**（变差） | `0/10` | **否** | `experiments/sadl_trial/results.json` |
| v1 `baseline` | `latent_value_cem_pellets_per_episode ↑` | `0.3958 ± 0.1062` | `0.0000`（基线） | — | 基线 | `experiments/sadl_trial/results.json` |
| v1 `sadl` | `latent_value_cem_pellets_per_episode ↑` | `0.4333 ± 0.1834` | **`+0.0375`**（更高） | `6/10` | **是** | `experiments/sadl_trial/results.json` |
| v2 `baseline` | `pred_norm_mse ↓` | `1.1119 ± 0.0473` | `0.0000`（基线） | — | 基线 | `experiments/sadl_trial_v2/results.json` |
| v2 `residual`（无 SADL 对照） | `pred_norm_mse ↓` | `1.0220 ± 0.0250` | **`+0.0899`**（更低） | `10/10` | **是**（仅作对照） | `experiments/sadl_trial_v2/results.json` |
| v2 `sadl_residual` | `pred_norm_mse ↓` | `1.0266 ± 0.0266` | **`+0.0853`**（更低） | `10/10` | **是** | `experiments/sadl_trial_v2/results.json` |
| v2 `baseline` | `latent_value_cem_pellets_per_episode ↑` | `0.3958 ± 0.1062` | `0.0000`（基线） | — | 基线 | `experiments/sadl_trial_v2/results.json` |
| v2 `residual`（无 SADL 对照） | `latent_value_cem_pellets_per_episode ↑` | `0.4375 ± 0.2267` | **`+0.0417`**（更高） | `6/10` | **是**（仅作对照） | `experiments/sadl_trial_v2/results.json` |
| v2 `sadl_residual` | `latent_value_cem_pellets_per_episode ↑` | `0.4875 ± 0.1390` | **`+0.0917`**（更高） | `7/10` | **是** | `experiments/sadl_trial_v2/results.json` |

注：`residual` 行没有 SADL，仅用于揭示 v2 整体收益的架构来源；其“是否提高”不是 SADL 效果判定。两项主指标的“改善方向均值差”与冻结 `paired_tests` 中的 `mean_difference_improvement` 对应（v1 `sadl`、v2 `gate_A_pipeline`、v2 `descriptive_baseline_vs_residual`）。

### 2.1 背景对照：SADL 增量与冻结 p 值（不决定新口径结论）

| 比较（方向） | 均值差（改善方向） | 逐 seed 改善/变差（背景） | 原冻结 p（单侧符号翻转，仅背景） | 原冻结判定（保持有效） |
|---|---:|---:|---:|---|
| v1 `baseline → sadl`：`pred_norm_mse ↓` | `-0.0517` | `0/10` 改善，`10/10` 变差 | `1.0000` | v1 预注册稳定改善判据未通过 |
| v1 `baseline → sadl`：`pellets ↑` | `+0.0375` | `6/10` 改善，`4/10` 变差 | `0.334961` | v1 规划有效性下限 `0.75` 未过；总体 `FAIL` |
| v2 `baseline → residual`：`pred_norm_mse ↓` | `+0.0899` | `10/10` 改善 | `0.0009765625` | 描述性对照（非 SADL 归因） |
| v2 `baseline → residual`：`pellets ↑` | `+0.0417` | `6/10` 改善，`4/10` 变差 | `0.299805` | 描述性对照（非 SADL 归因） |
| v2 `baseline → sadl_residual`：`pred_norm_mse ↓` | `+0.0853` | `10/10` 改善 | `0.0009765625` | 原 Gate A 预测通过 |
| v2 `baseline → sadl_residual`：`pellets ↑` | `+0.0917` | `7/10` 改善，`3/10` 变差 | `0.075195` | 原 Gate A 规划未过 `0.75` 下限 |
| v2 `residual → sadl_residual`（SADL 增量）：`pred_norm_mse ↓` | `-0.004627` | `4/10` 改善，`6/10` 变差 | `0.731445` | 原 Gate B 未通过 |
| v2 `residual → sadl_residual`（SADL 增量）：`pellets ↑` | `+0.0500` | `6/10` 改善，`4/10` 变差 | `0.202148` | 原 Gate B 未通过；均值 `0.4875 < 0.75` |

**读法：** 按新口径，表 2 中的“是否提高”只看对应臂两项主指标均值；p 值与逐 seed 数仅说明离散度/方向一致性，不用来改变“是否提高”的均值判断。原预注册的 `0.75` 下限、Gate B 和稳定改善门槛仍原样保留在冻结原结果/报告中，本报告不覆盖它们。

## 3. 分实验结果与逐 seed 证据

### 3.1 v1：`baseline` vs `sadl`（正式 seeds 0–9）

| 主指标（方向） | `baseline` 均值 ± std | `sadl` 均值 ± std | 相对 baseline 均值差（改善方向） | 逐 seed 改善数（背景） | 按新口径是否提高 |
|---|---:|---:|---:|---:|---|
| `pred_norm_mse ↓` | `1.1119 ± 0.0473` | `1.1635 ± 0.0417` | `-0.0517`（B 变差） | `0/10` | **否** |
| `latent_value_cem_pellets_per_episode ↑` | `0.3958 ± 0.1062` | `0.4333 ± 0.1834` | `+0.0375` | `6/10` | **是** |

逐 seed 改善方向差（`pred_norm_mse ↓`：`baseline − sadl`，正=改善；`pellets ↑`：`sadl − baseline`，正=改善）：

| seed | `pred_norm_mse ↓` 差值（改善方向） | 改善? | `pellets/episode ↑` 差值（改善方向） | 改善? |
|---:|---:|---|---:|---|
| 0 | `-0.056856` | 否 | `+0.083333` | 是 |
| 1 | `-0.042247` | 否 | `-0.375000` | 否 |
| 2 | `-0.061844` | 否 | `-0.083333` | 否 |
| 3 | `-0.064562` | 否 | `+0.125000` | 是 |
| 4 | `-0.080291` | 否 | `+0.291667` | 是 |
| 5 | `-0.044596` | 否 | `+0.125000` | 是 |
| 6 | `-0.045334` | 否 | `+0.041667` | 是 |
| 7 | `-0.040070` | 否 | `-0.125000` | 否 |
| 8 | `-0.021297` | 否 | `+0.458333` | 是 |
| 9 | `-0.059667` | 否 | `-0.166667` | 否 |
| **计数** | **改善 `0/10`，变差 `10/10`** | | **改善 `6/10`，变差 `4/10`** | | |

**v1 结论（按新简化口径）：** `sadl` 只在规划主指标均值上高于 `baseline`（`+0.0375`），在预测主指标均值上差于 `baseline`（`-0.0517`）；不是“两项主指标均值都提高”。原冻结判定仍为 `FAIL`。

### 3.2 v2：`baseline` vs `residual` vs `sadl_residual`（正式 seeds 0–9）

| 主指标（方向） | `baseline` 均值 ± std | `residual` 均值 ± std | `sadl_residual` 均值 ± std | `residual` 相对 baseline 均值差（改善方向） | `sadl_residual` 相对 baseline 均值差（改善方向） | `sadl_residual` 按新口径是否提高 |
|---|---:|---:|---:|---:|---:|---|
| `pred_norm_mse ↓` | `1.1119 ± 0.0473` | `1.0220 ± 0.0250` | `1.0266 ± 0.0266` | `+0.0899`（10/10 改善） | `+0.0853`（10/10 改善） | **是** |
| `latent_value_cem_pellets_per_episode ↑` | `0.3958 ± 0.1062` | `0.4375 ± 0.2267` | `0.4875 ± 0.1390` | `+0.0417`（6/10 改善） | `+0.0917`（7/10 改善） | **是** |

逐 seed 改善方向差：
- `pred_norm_mse ↓` 改善方向差 = `baseline − arm`（正=优于 baseline）；
- `pellets ↑` 改善方向差 = `arm − baseline`（正=优于 baseline）。

| seed | `pred` residual vs baseline 改善差 | `pred` sadl_residual vs baseline 改善差 | `pellets` residual vs baseline 差 | `pellets` sadl_residual vs baseline 差 |
|---:|---:|---:|---:|---:|
| 0 | `+0.113336` | `+0.072965` | `+0.041667` | `+0.250000` |
| 1 | `+0.120423` | `+0.098883` | `+0.208333` | `+0.041667` |
| 2 | `+0.046437` | `+0.044377` | `+0.416667` | `+0.208333` |
| 3 | `+0.026928` | `+0.011862` | `-0.125000` | `-0.041667` |
| 4 | `+0.094855` | `+0.076403` | `+0.208333` | `+0.458333` |
| 5 | `+0.137161` | `+0.137927` | `+0.083333` | `+0.041667` |
| 6 | `+0.120967` | `+0.110356` | `+0.208333` | `+0.083333` |
| 7 | `+0.060015` | `+0.103285` | `-0.208333` | `-0.083333` |
| 8 | `+0.100164` | `+0.101305` | `-0.250000` | `-0.083333` |
| 9 | `+0.078661` | `+0.095311` | `-0.166667` | `+0.041667` |
| **计数** | **改善 `10/10`** | **改善 `10/10`** | **改善 `6/10`** | **改善 `7/10`** |

**SADL 增量对照（`residual` → `sadl_residual`，仅背景）：** `pred_norm_mse ↓` 均值差（改善方向）`-0.004627`（`1.0220 → 1.0266`，4/10 seeds 改善，6/10 变差）；`pellets/episode ↑` 均值差 `+0.0500`（`0.4375 → 0.4875`，6/10 seeds 改善，4/10 变差）。即 v2 相对 baseline 的绝大部分预测改善在无 SADL 的 `residual` 臂已经出现，`sadl_residual` 相对 `residual` 没有一致预测增量（原 Gate B 失败）。

**v2 结论（按新简化口径）：** `sadl_residual` 相对 `baseline` 两项主指标均值均更好（`pred_norm_mse ↓` 低 `0.0853`、`pellets/episode ↑` 高 `0.0917`），因此在“仅看均值”的新口径下**“是，`sadl_residual` 比 baseline 提高”**；但这是**相对 baseline 的整体收益，不能单独归因 SADL**——`residual` 架构本身也两项均优于 baseline（预测 `+0.0899` 甚至略高于 `sadl_residual` 的 `+0.0853`），原预注册归因判定 `ARCHITECTURE_ONLY` 与 Gate B 失败保持有效。

## 4. 边界说明（不得省略）

1. **事后简化口径，非原预注册判定：** 本报告按 Kong 明确的新口径（只看加入 SADL 的项目臂两项主指标均值是否比 baseline 更好；取消 `0.75` 下限、取消 SADL 相对 `residual` 的 Gate B 要求、不以 p 值或 10/10 seeds 作为阈值）重新陈述冻结结果。它不改变 v1 `FAIL`、v2 `ARCHITECTURE_ONLY` 的原预注册 verdict，也不修改任何冻结 JSON/报告/预注册文件。
2. **总体收益 ≠ SADL 单独贡献：** v2 `sadl_residual` 是“残差 predictor + SADL@residual”整体相对 baseline 的收益；v2 `residual`（无 SADL）相对 baseline 的预测改善 `+0.0899` 已与 `sadl_residual` 的 `+0.0853` 相当且均值略好，说明预测提升主要来自残差架构。规划均值 `sadl_residual`（`0.4875`）高于 `residual`（`0.4375`）与 `baseline`（`0.3958`），但 SADL 增量 6/10 改善、p=0.202（背景），原 Gate B 未通过；因此不能将 v2 整体收益单独归因于 SADL。
3. **不启用规划有效性下限：** 本报告不检查 `latent_value_cem_pellets_per_episode ↑` 均值是否达到 `0.75`；`0.4875` 与 `0.4333` 均低于该旧下限，但按新口径该下限不参与判断（旧下限和其失败记录仍保留在原冻结结果中）。
4. **不可跨 seed 拼接：** v3–v7 及后续 screening（seeds 103 起）没有与旧 `baseline` 同 seed 的 baseline 臂；不得把 v1/v2 的 seeds 0–9 baseline 与它们或其他 seeds 拼接比较。本报告只使用 v1/v2 自有 seeds 0–9 的冻结正式结果，不重新训练、不重新评估。
5. **统计背景不决定新口径结论：** 逐 seed 改善数与 p 值仅作背景展示，用于说明离散度与方向一致性；按新口径是否提高仅由两项主指标均值比较决定。

## 5. 已做 / 未验证（Done / Unverified）

**Done：**
- 只读提取并复核 v1/v2 冻结正式 10-seed 结果中每臂每 seed 两项主指标；手工重算均值/std 与冻结 summary 一致。
- 生成本独立报告 `experiments/simple_baseline_reanalysis/report.md`，列明两项主指标每臂均值、相对 baseline 均值差（改善方向）、逐 seed 改善数、按新口径是否提高、原始来源与边界说明。
- 更新 README 增加“事后简化分析、非原预注册判定”小节；未改动任何冻结历史结果、报告或 verdict。

**Unverified / 未做：**
- 未重新训练、未重新推理、未改动评估协议/阈值/模型；未检验原始 per-episode 中间数据是否可进一步重算（本报告只使用冻结 `results.json` 的 per-seed `metrics` 与 summary）。
- 未对 SADL 单独因果贡献做新的实验对照；v1/v2 原预注册判定保持有效，本报告不提供新的显著性检验或置信区间。
- 未将后续 screening（无同 seed baseline）纳入基线对比；跨 seed 比较不可做。
