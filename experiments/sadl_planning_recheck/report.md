# 用户指定简化口径两臂复验报告：seeds 127–129 `residual` vs `sadl_residual`

> **定位：这是按 Kong 指定的“事后简化口径”做的两臂复验，不是 v2 原预注册判定的复现或改写。** 唯一主判据只看 `latent_value_cem_pellets_per_episode ↑` 的两臂均值；不启用 `0.75` 下限，不以 p 值或逐 seed 改善数作为门槛，不设第三臂（不跑 `baseline`），不调 SADL 权重/接入位置/损失，不调训练或评估超参，不拼接旧 seeds 0–9 的 baseline。冻结历史结果与原 verdict（v1 `FAIL`、v2 `ARCHITECTURE_ONLY`）保持原样。

- 日期（UTC）：2026-12-29
- 协议（运行前提交）：`experiments/sadl_planning_recheck/protocol.md`
  - sha256：`f1f1049ba36570cedc4a656c3bb76e08b93fd007404f24a10e094a25840cf484`（与 `results.json` 记录的 `protocol_sha256` 一致）
- 运行前协议/脚本/测试提交 commit：`6f6f216`（`Pre-register seeds 127-129 simplified two-arm planning recheck`）
- 代码基线：`feature/sadl`，提交前 HEAD `d8cffa4`；运行时 `git_commit` 记录为 `6f6f216cee0ad48c098aac9e3f76500e8642df5c`
- 复验脚本：`examples/sadl_planning_recheck.py`
  - 本报告对应 sha256：`40d892bcd4ba1aedcc61104edd684ce87fbe53d23c25bc48af52db38e1300533`（与 `results.json` 记录的 `script_sha256` 一致）
- 测试：`tests/test_sadl_planning_recheck.py`
  - sha256：`3ce598fe58fb4e1b656e85b4c4cd6f90e8ef10b026e2a30bf32b7941955779c7`；`8 passed`
- 原始结果：`experiments/sadl_planning_recheck/results.json`
  - sha256：`b9d37bf878af6f818dcc97d4258636601e1c4c3aaa1d81a730ef602052b0c1d9`
- 原始日志：`experiments/sadl_planning_recheck/run.log`
  - sha256：`1c1ad5c79b456a1d46f0cb6d708e4985f4b7acebd3906eaa2460b970764fd8c4`
- 运行环境：Python 3.12.10 / NumPy 2.4.6 / Windows-10-10.0.19045-SP0（纯 NumPy CPU）
- 预算与完成度：`max_seconds=2400`，实际 `wall_seconds = 71.2563 s`，`exceeded=false`；`6/6` runs 完成（`residual` 3 seeds + `sadl_residual` 3 seeds），`complete=true`，无错误、无 NaN。

事实来源约定：**[论文公式]** SADL 目标 `L = L_task + λ_D D(Z) + λ_S S(H, sg(Z))` 沿用仓库既有实现，本轮未改；**[项目代码事实]** 本轮新增脚本只组合调用现有训练/评估/诊断函数，两臂训练 kwargs 与 v2 冻结 `TRIAL_ARMS` 逐项一致，严格规划视图 `allow_reward=False`；**[实验事实]** 以下数字均直接取自 `experiments/sadl_planning_recheck/results.json`。

## 0. 结论（先给判定）

**按用户指定的简化口径：是（YES），SADL 对规划有效。**

- 唯一主判据 `latent_value_cem_pellets_per_episode ↑`：
  - `residual` 均值 `0.2500 ± 0.1443`；
  - `sadl_residual` 均值 `0.4722 ± 0.1049`；
  - 均值差 `sadl_residual − residual = +0.222222`（改善方向，`+0.222222 > 0`）。
- 判定字段：`verdict = "SADL_PLANNING_EFFECTIVE"`，`sadl_planning_effective = true`。
- 因此按 Kong 指示直接判定 **SADL 对规划有效**（仅基于本轮 seeds 127–129、固定配置与简化均值判据）。
- 背景信息（不参与判定）：逐 seed `pellets/episode ↑` 3/3 seeds 严格改善，exact one-sided sign-flip p = `0.125`（仅背景记录，p 值不是门槛）；两臂均值都低于旧的 `0.75` 下限，但本轮按用户要求不启用该下限。
- 诊断信息（不参与判定）：`pred_norm_mse ↓` 均值 `1.0416 → 1.0327`，改善方向差 `+0.008910`（2/3 seeds 改善，仅诊断）；`latent_value_cem_mean_distance_px ↓` `16.5012 → 15.9765`，改善方向差 `+0.524653`（2/3 seeds 改善，仅诊断）。
- 旧冻结结果和原 verdict 不改：v1 仍为 `FAIL`，v2 仍为 `ARCHITECTURE_ONLY`（seeds 0–9）；本轮是新增独立 seeds 的事后简化复验，不替换原预注册判定，也不跨 seed 拼接旧 baseline。

## 1. 唯一主判据与最终结果

| 臂 | `latent_value_cem_pellets_per_episode ↑` 均值 ± std（3 seeds） | 相对 `residual` 均值差（改善方向，正=更高） | 逐 seed 改善数（仅背景） | 按用户简化口径判定 |
|---|---:|---:|---:|---|
| `residual` | `0.2500 ± 0.1443` | `0.0000`（对照） | — | 对照 |
| `sadl_residual` | `0.4722 ± 0.1049` | **`+0.222222`** | `3/3`（背景，不设门槛） | **是：SADL 对规划有效** |

- 判定规则（协议 §1/§4，运行前写定）：`sadl_planning_effective = mean(sadl_residual pellets/episode ↑) − mean(residual pellets/episode ↑) > 1e-12`；并列/等于算“没有超过”。
- 背景 p 值：`exact_one_sided_sign_flip_p_background_only = 0.125`（3 个配对差的单侧精确符号翻转检验：8 种符号组合中 1 种均值不低于观测值，`1/8 = 0.125`；仅记录，不参与通过与否）。
- 未启用：`0.75` 下限（两臂均值均低于 0.75，但该下限本轮不使用）、p 阈值、逐 seed 改善数阈值。

### 1.1 逐 seed 原始 `pellets/episode ↑` 与配对差

| seed | `residual` `pellets/episode ↑` | `sadl_residual` `pellets/episode ↑` | 差值（`sadl_residual − residual`，改善方向） | 是否更高（背景） |
|---:|---:|---:|---:|---|
| 127 | `0.166667` | `0.583333` | `+0.416667` | 是 |
| 128 | `0.166667` | `0.375000` | `+0.208333` | 是 |
| 129 | `0.416667` | `0.458333` | `+0.041667` | 是 |
| **均值** | **`0.250000`** | **`0.472222`** | **`+0.222222`** | **3/3** |

## 2. 诊断指标（不参与判定；每项均标方向）

改善方向差定义：`pred_mse_1step ↓`、`copy_latent_mse_1step ↓`、`pred_norm_mse ↓`、`latent_value_cem_mean_distance_px ↓` 为 `residual_mean − sadl_residual_mean`（正=更低/更好）；其余 `↑` 为 `sadl_residual_mean − residual_mean`（正=更高/更好）。

| 诊断指标（方向） | `residual` 均值 ± std | `sadl_residual` 均值 ± std | 改善方向均值差 |
|---|---:|---:|---:|
| `pred_norm_mse ↓`（诊断主指标） | `1.0416 ± 0.0423` | `1.0327 ± 0.0357` | `+0.008910`（2/3 seeds 改善） |
| `pred_mse_1step ↓`（尺度相关，诊断） | `0.2378 ± 0.0135` | `0.2151 ± 0.0068` | `+0.022763` |
| `copy_latent_mse_1step ↓`（尺度相关，诊断） | `0.2289 ± 0.0225` | `0.2083 ± 0.0018` | `+0.020661` |
| `latent_value_cem_mean_distance_px ↓` | `16.5012 ± 1.7157` | `15.9765 ± 1.0494` | `+0.524653`（2/3 seeds 改善） |
| `action_explained_latent_variance_fraction ↑` | `0.008135 ± 0.006262` | `0.008100 ± 0.005394` | `-0.000035` |
| `predictor_action_to_state_variance_ratio ↑` | `0.004419 ± 0.001551` | `0.004712 ± 0.001808` | `+0.000292` |
| `value_real_corr ↑` | `0.5192 ± 0.1045` | `0.5334 ± 0.1281` | `+0.014267` |
| `value_imag1_corr ↑` | `0.3830 ± 0.0965` | `0.3880 ± 0.1582` | `+0.005025` |
| `z_effective_rank ↑`（表示健康，非任务效果） | `2.3798 ± 0.5203` | `2.5024 ± 0.2842` | `+0.122531` |
| `pred_z_effective_rank ↑`（表示健康，非任务效果） | `2.5297 ± 0.6220` | `2.6065 ± 0.3869` | `+0.076837` |

### 2.1 逐 seed 诊断原始值

| seed | `pred_norm_mse ↓` residual | `pred_norm_mse ↓` sadl_residual | 改善方向差（`residual − sadl_residual`） | `mean_distance_px ↓` residual | `mean_distance_px ↓` sadl_residual | 改善方向差（`residual − sadl_residual`） |
|---:|---:|---:|---:|---:|---:|---:|
| 127 | `1.048879` | `1.032250` | `+0.016629` | `15.1155` | `14.8340` | `+0.281530` |
| 128 | `1.079802` | `1.068582` | `+0.011220` | `18.4203` | `16.8974` | `+1.522887` |
| 129 | `0.996128` | `0.997246` | `-0.001118` | `15.9677` | `16.1981` | `-0.230459` |
| **均值** | **`1.041603`** | **`1.032693`** | **`+0.008910`** | **`16.5012`** | **`15.9765`** | **`+0.524653`** |

### 2.2 成本与参数（参考）

- 参数量（两臂相同，无新增模型参数）：`residual` `219461`，`sadl_residual` `219461`。
- 平均耗时（每 run，秒，↔ 参考量无单一好坏方向）：`residual` train `8.50` / value `0.60` / plan `2.12` / total `11.27`；`sadl_residual` train `9.79` / value `0.55` / plan `2.10` / total `12.48`；总 wall `71.2563 s`。
- 规划配置（两臂相同）：strict view 仅 `encode` + `nets["pred"]`，`latent_value_cem`，`horizon=4, n_samples=64, n_elite=16, n_iters=3`，`24` episodes × `64` steps，`plan_seed=9000`；价值头 `sigma=8.0, n_imagined=4000, steps=1500, hidden=64, lr=1e-3, seed=0`。

## 3. 固定配置与代码事实（[项目代码事实]）

- 仅两臂，固定顺序与固定 kwargs（与 v2 冻结 `TRIAL_ARMS` 逐项一致，测试校验）：
  - `residual`: `{"pred_residual": true}`；
  - `sadl_residual`: `{"pred_residual": true, "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}`。
- 训练/评估配置完全沿用 v2：`steps=600, batch=128, lr=3e-4`（Adam）、`sigreg_m=128, rollout_steps=0`；训练数据 `collect_episodes(64,32,seed=12345)`，held-out `collect_episodes(16,32,seed=54321)`，预测诊断 `1024` transitions `pred_seed=777`；价值头与规划协议同上，复用 `examples/latent_planning_eval.py` 与 `examples/sadl_v2_compare.py` 的既有函数，不修改评测实现。
- seeds 为全新 `127, 128, 129`，与正式 0–9 及此前 screening 100–126 不重叠；本轮未运行 `baseline` 臂，未跨 seed 拼接旧 baseline。
- 脚本 `decide()` 只读取两臂 `pellets/episode ↑` 均值，不读取 p 值、逐 seed 改善数或 `pred_norm_mse` 判定；测试 `tests/test_sadl_planning_recheck.py` 以合成结果覆盖“低于 0.75 且仅 1/3 seeds 改善仍判是（因均值更高）”“均值不变/并列判否”“预测诊断更好但均值未超过仍判否”“不完整判 INCOMPLETE”等分支，`8 passed`。

## 4. 完整性核验

- 运行前后冻结关键文件 sha256 一致（`frozen_key_files_all_unchanged = true`）：v1 `results.json` / `report.md`，v2 `preregistration.md` / `screening.json` / `results.json` / `report.md`，`experiments/simple_baseline_reanalysis/report.md`（7/7）。
- 运行前后 `experiments/action_bias_screen/screening.json` 记录的 48 项历史冻结文件 sha256 全部一致（`48/48`，`all_unchanged=true`），无冻结历史文件被改写。
- `results.json` 记录的 `protocol_sha256`、`script_sha256` 与实际文件 sha256 一致；运行日志 `run.log` 与 `results.json` 对应同一次运行（`complete=true`, `completed_runs=6`, `planned_runs=6`）。

## 5. 边界与未验证（Unverified）

- **这是用户指定的简化事后判据，不是原预注册统计检验：** 判定“SADL 对规划有效”仅表示在本轮 fresh seeds `127–129`、固定 600 步配置与 `sadl_residual` 接入方案下，`pellets/episode ↑` 的臂均值（`0.4722`）高于 `residual`（`0.2500`），均值差 `+0.222222`；它不改变 v1 `FAIL` / v2 `ARCHITECTURE_ONLY` 的原冻结判定，也不应被解读为通过了原预注册的 `0.75` 下限、p 阈值或逐 seed 稳定性门槛（这些门槛本轮按用户要求未启用）。
- **样本量：** 只有 3 个新 seeds；p = `0.125`、3/3 seeds 改善仅作背景，不用于宣称统计显著性；不把本轮结果外推到其他 seeds、超参、数据规模或 SADL 配置。
- **诊断不等于主判据：** `pred_norm_mse ↓` 均值改善很小（`+0.008910`，2/3 seeds 改善），`value_*`、有效秩等仅为诊断；本轮未做新的因果分离或显著性检验，因此不把这些诊断当作独立任务收益证据。
- **未运行扩展实验：** 本轮按任务要求只运行 seeds 127–129 两臂六个 run，未扩大训练数据、步数、模型容量，未调 SADL 损失/接入位置，未混跑任何扩展或新臂；因简化口径结果为“是”，不需要进入“否”分支的下一阶段扩规模方案。
- 未重新复核或修改其他历史实验的原始 per-episode 文件；本报告仅基于本轮 `results.json` 与运行前后完整性快照。

## 6. 复现命令

```bash
# 运行前测试（不训练 seeds 127-129，不触碰冻结正式结果）
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_planning_recheck.py -q

# 本轮唯一正式运行命令（输出已存在时默认拒绝覆盖）
/c/ProgramData/miniforge3/python examples/sadl_planning_recheck.py \
  --out experiments/sadl_planning_recheck/results.json \
  2>&1 | tee experiments/sadl_planning_recheck/run.log
```
