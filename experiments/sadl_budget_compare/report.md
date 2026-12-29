# 训练预算验证报告：seeds 130–132 两臂 × 600/1200/2400 步（事后追加，非旧预注册）

> **定位：这是按 Kong 指定 brief 做的新 seeds 事后训练预算检查，不是 v2 原预注册判定的复现或改写。** 主结论只看 `latent_value_cem_pellets_per_episode ↑` 的臂均值与训练步数趋势；不启用 `0.75` 下限，不以 p 值或逐 seed 改善数作门槛；`pred_norm_mse ↓` 及 copy baseline 仅作诊断；不调 SADL 权重/接入位置/损失，不调其他超参，不新增第三臂，不改单局步数（规划仍 24 episodes × 64 steps）。冻结历史结果与原 verdict（v1 `FAIL`、v2 `ARCHITECTURE_ONLY`）保持原样。

- 日期（UTC）：2026-12-29
- 协议（运行前提交）：`experiments/sadl_budget_compare/protocol.md`
  - sha256：`4e23446430770cf5d1983301e51a2dd54ca6ba19b2d596be30fa555f330a96dc`（与 `results.json` 和 `healthcheck.json` 记录的 `protocol_sha256` 一致）
- 运行前协议/脚本/测试提交 commit：`b04a2521bec415c956bc08d8e7ee35479030e784`（`Pre-register seeds 130-132 training-budget comparison`）；运行时 `results.json` 的 `environment.git_commit` 记录为该 commit
- 正式脚本：`examples/sadl_budget_compare.py`
  - sha256：`b85bc0612654d063a472cf2c5ec99ef39f163c8b140c45c426950cbce89cdf2b`（与 `results.json` / `healthcheck.json` 记录一致；运行后未改动）
- 测试：`tests/test_sadl_budget_compare.py`
  - sha256：`37345df5f1df24b481321eebcb333ef61b51fb6b15ba50dba04596e2d13feb6c`；`7 passed`（运行前提交，运行后未改动）
- 汇总表/图脚本：`experiments/sadl_budget_compare/make_summary.py`
  - 协议提交时 sha256：`cefedd2d413793c81af243f46ae64384a7f9cd7ad8c01d61162049b1dcb28d56`
  - 当前（修复后）sha256：`8a28d7c74425c6a059dcbfa9a2df399235f8a9658fe19182c80922dc4a3845dc`
  - **运行后修复说明：** 正式 18 runs 完成后，首次运行该汇总脚本因读取 `analysis.arm_means` 中不存在的 `value_real_corr` 键而报 `KeyError`；随后仅修改此汇总/绘图脚本（改为从 `budget_results.*.summary` 读取完整指标，并调整汇总图标签布局），**未改** `examples/sadl_budget_compare.py`、`protocol.md`、`results.json`、`healthcheck.json` 或任何判据/配置，CSV 与图由未变的 `results.json` 重新生成。详见 §5。
- 原始结果：`experiments/sadl_budget_compare/results.json`
  - sha256：`22c128c8d0689d3b13a3048ae328956cdba5ef7dd84ff5b2471f8591631451bb`
- 原始日志：`experiments/sadl_budget_compare/run.log`
  - sha256：`37c866b7e751b19f937f9ddb620418b6ee837c46561ebfc2d3ddfc30d1c7565f`
- 运行前最小健康检查：`experiments/sadl_budget_compare/healthcheck.json`（sha256 `2612bfcf2aae0d7c9036cd1bc9fc721324117ed88a031263d63dbbef04c04558`）、`healthcheck.log`（sha256 `731ed1aea3af61e411f10918c12c71bb067b972f5d8101ca33a79063102e873f`）
- 汇总表/图：`summary_table.csv`（sha256 `a632efdc048a9af08641bd1df8889c07c1af9dc422a3f71acd67238950410a65`）、`per_seed_metrics.csv`（sha256 `4498262c8f586f105c1984608f797a963ab8d13c5636cfee7cab9982e7ebcc89`）、`budget_planning_summary.png`（sha256 `c58dc0fd2e363168c2bb1a0977e2efda10b3e66d6a9d62181811b31552573e70`，2500×979）
- 运行环境：Python 3.12.10 / NumPy 2.4.6 / Windows-10-10.0.19045-SP0（纯 NumPy CPU）
- 预算与完成度：正式 `max_seconds=2400`，实际 `wall_seconds = 470.9099 s`（`runs_wall_seconds = 470.4868 s`），`exceeded=false`、`aborted_reason=null`；`18/18` runs 完成，`complete=true`；健康检查 `2/2` runs 完成，`wall_seconds = 74.6957 s`，`healthcheck.passed=true`。

事实来源约定：**[论文公式]** SADL 目标 `L = L_task + λ_D D(Z) + λ_S S(H, sg(Z))` 沿用仓库既有实现，本轮未改；**[项目代码事实]** 本轮新增脚本只组合调用现有训练/评估/诊断函数，两臂训练 kwargs 与冻结 v2 `TRIAL_ARMS` 逐项一致，固定配置除 `steps` 外与 v2 逐项一致，严格规划视图 `allow_reward=False`；**[实验事实]** 以下主指标/均值数字均直接取自 `experiments/sadl_budget_compare/results.json`；**[诊断事实]** `pred_norm_mse ↓` 与 copy baseline 相关数字只是诊断，不参与主结论。

## 0. 结论（先回答 Kong 的四个问题）

1. **更长训练是否提升规划？——否（在 600→1200→2400 步网格与固定其他配置下，两臂均未见均值提升）。**
   - `residual` 的 `pellets/episode ↑` 均值：`0.3611 → 0.2917 → 0.3056`，`delta(2400−600) = −0.055556`，非单调，方向 `decreasing`。
   - `sadl_residual` 的 `pellets/episode ↑` 均值：`0.5694 → 0.3194 → 0.4583`，`delta(2400−600) = −0.111111`，非单调，方向 `decreasing`。
   - 两臂都是 `600→1200` 下降、`1200→2400` 部分回升，但 2400 步均值仍低于 600 步；`longer_training_improves_planning_600_to_2400_by_arm = {residual: false, sadl_residual: false}`，`longer_training_monotonic_by_arm = {residual: false, sadl_residual: false}`。
2. **预测器（单步）是否超过 copy？——否（两臂在三个预算的均值均未低于 copy baseline；`pred_norm_mse ↓` 越小越好，<1 才算低于 copy）。**
   - `residual` 的 `pred_norm_mse ↓` 均值：`1.0167 → 1.0230 → 1.2641`；`sadl_residual`：`1.0212 → 1.0134 → 1.3638`；**所有臂×预算均值都 > 1**。
   - 逐 run 看 `pred_norm_mse < 1` 的 run 数：600 和 1200 步各只有 `1/3`（每臂），2400 步为 `0/3`（每臂）；2400 步 `pred_norm_mse ↓` 反而比 600/1200 更差。`predictor_beats_copy_by_budget_diagnostic_only` 全为 `false`。
3. **SADL 相对 residual 的均值优势是否保持？——是，三个训练预算的均值差都为正（`SADL_ADVANTAGE_MAINTAINED_ALL_BUDGETS`），但幅度非单调且 1200 步明显缩小。**
   - `sadl_residual − residual` 的 `pellets/episode ↑` 均值差：600 步 **`+0.208333`**，1200 步 **`+0.027778`**，2400 步 **`+0.152778`**；`sadl_mean_advantage_positive_by_budget = {600: true, 1200: true, 2400: true}`。
   - 逐 seed 改善数（仅背景，不设门槛）：600 步 `3/3`，1200 步 `2/3`（seed 132 变差），2400 步 `2/3`（seed 131 变差）。两臂/预算均值都低于旧的 `0.75` 下限，但本轮按 brief **不启用**该下限。
4. **步数少是否是主要瓶颈？——在本轮结果中不支持“步数少是主要瓶颈”；仅靠把步数从 600 增到 1200/2400 没有改善规划，反而两臂 2400 步均值低于 600 步，同时 predictor 相对 copy 的诊断在 2400 步变差。**
   - 因此对于“步数少是否是主要瓶颈”：**否**（至少不是仅靠加训练步数就能突破的瓶颈；本次网格内更长训练没有带来收益）。
   - 边界：只有 3 个 seeds、固定 2048 transitions 训练数据、固定模型/价值头/规划器；不能据此证明步数在任何设置下都“不是瓶颈”，也不能定位真正瓶颈（例如数据多样性/容量、优化/过拟合、价值头或规划器限制等均未做独立检验）；见 §5。

## 1. 唯一主指标：逐预算两臂均值差与训练步数趋势

### 1.1 逐训练预算两臂均值（`latent_value_cem_pellets_per_episode ↑`，mean ± std，n=3 seeds）

| training steps | 臂 | `pellets/episode ↑` mean ± std | 相对 `residual` 均值差 `sadl_residual − residual`（↑ 越大越好） | 逐 seed 改善数（仅背景，不设门槛） | background p（不设门槛） |
|---:|---|---:|---:|---:|---:|
| 600 | `residual` | `0.3611 ± 0.0481` | `0`（对照） | — | — |
| 600 | `sadl_residual` | `0.5694 ± 0.1577` | **`+0.208333`** | `3/3` | `0.125` |
| 1200 | `residual` | `0.2917 ± 0.0833` | `0`（对照） | — | — |
| 1200 | `sadl_residual` | `0.3194 ± 0.0636` | **`+0.027778`** | `2/3`（seed 132 变差） | `0.5` |
| 2400 | `residual` | `0.3056 ± 0.1684` | `0`（对照） | — | — |
| 2400 | `sadl_residual` | `0.4583 ± 0.2732` | **`+0.152778`** | `2/3`（seed 131 变差） | `0.25` |

- 唯一主指标判定字段：`decision.verdict = "SADL_ADVANTAGE_MAINTAINED_ALL_BUDGETS"`，`sadl_mean_advantage_maintained_all_budgets = true`，`sadl_minus_residual_mean_by_budget = {"600": +0.208333..., "1200": +0.027778..., "2400": +0.152778...}`。
- 判定只读 `pellets/episode ↑` 两臂均值差（容差 `1e-12`）；p 值与逐 seed 改善数仅是 `background_only` 背景记录。未启用 `0.75` 下限（且两臂所有预算均值均 `< 0.75`）。
- 注意不确定性：2400 步两臂 std 明显更大（`residual 0.1684`、`sadl_residual 0.2732`），3 个 seeds 下单臂 2400 步一个 seed 的取值变化即可大幅改变均值；本报告不据此做显著性宣称。

### 1.2 训练步数趋势（`pellets/episode ↑` 均值，↑ 越大越好）

| 臂 | 600 | 1200 | 2400 | Δ(1200−600) | Δ(2400−1200) | Δ(2400−600) | 是否单调递增 | 600→2400 方向 | 是否提升（2400>600） |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `residual` | `0.3611` | `0.2917` | `0.3056` | `-0.069444` | `+0.013889` | **`-0.055556`** | 否 | `decreasing` | **否** |
| `sadl_residual` | `0.5694` | `0.3194` | `0.4583` | `-0.250000` | `+0.138889` | **`-0.111111`** | 否 | `decreasing` | **否** |

### 1.3 逐 seed 原始 `pellets/episode ↑` 与配对差（背景）

| seed | 预算 600 residual | 600 sadl | 600 差（↑） | 预算 1200 residual | 1200 sadl | 1200 差（↑） | 预算 2400 residual | 2400 sadl | 2400 差（↑） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 130 | `0.416667` | `0.458333` | `+0.041667` | `0.291667` | `0.375000` | `+0.083333` | `0.333333` | `0.750000` | `+0.416667` |
| 131 | `0.333333` | `0.750000` | `+0.416667` | `0.208333` | `0.333333` | `+0.125000` | `0.458333` | `0.416667` | `-0.041667` |
| 132 | `0.333333` | `0.500000` | `+0.166667` | `0.375000` | `0.250000` | `-0.125000` | `0.125000` | `0.208333` | `+0.083333` |
| **均值** | **`0.361111`** | **`0.569444`** | **`+0.208333`** | **`0.291667`** | **`0.319444`** | **`+0.027778`** | **`0.305556`** | **`0.458333`** | **`+0.152778`** |

## 2. 诊断指标（全部不参与判定、不设门槛；每项标方向）

### 2.1 `pred_norm_mse ↓` 与 copy baseline（诊断核心）

`pred_norm_mse ↓ = pred_mse_1step ↓ / copy_latent_mse_1step ↓`（越低越好；`< 1` 表示 predictor 单步 MSE 低于 copy-last-latent baseline，即“超过 copy”）。固定 held-out 1024 transitions，`pred_seed=777`。

| steps | 臂 | `pred_norm_mse ↓` mean ± std | `pred_norm_mse < 1` 的 run 数（/3） | 均值是否 `<1`（诊断） | `pred_mse_1step ↓` mean | `copy_latent_mse_1step ↓` mean | 平均 `pred − copy`（↓ 越小越好） |
|---:|---|---:|---:|---|---:|---:|---:|
| 600 | `residual` | `1.0167 ± 0.0242` | `1/3`（seed 131: `0.989439`） | 否 | `0.225651` | `0.222085` | `+0.003566` |
| 600 | `sadl_residual` | `1.0212 ± 0.0244` | `1/3`（seed 131: `0.998496`） | 否 | `0.200185` | `0.196193` | `+0.003992` |
| 1200 | `residual` | `1.0230 ± 0.0413` | `1/3`（seed 132: `0.977585`） | 否 | `0.218723` | `0.213831` | `+0.004892` |
| 1200 | `sadl_residual` | `1.0134 ± 0.0524` | `1/3`（seed 132: `0.957992`） | 否 | `0.204853` | `0.201743` | `+0.003110` |
| 2400 | `residual` | `1.2641 ± 0.1186` | `0/3` | 否 | `0.271333` | `0.214346` | `+0.056987` |
| 2400 | `sadl_residual` | `1.3638 ± 0.2435` | `0/3` | 否 | `0.308244` | `0.224921` | `+0.083323` |

- 两臂在三个预算的 `pred_norm_mse ↓` 均值都大于 1，即**平均而言 predictor 单步误差仍高于 copy baseline，没有“超过 copy”**；600/1200 步各 `1/3` seeds 略低于 1（最小 `0.957992`），2400 步 `0/3`。
- 原始 `pred_mse_1step ↓` 与 `copy_latent_mse_1step ↓` 的量级随 encoder 表示尺度变化，跨臂不可直接只比 raw MSE；`pred_norm_mse ↓` 是固定 held-out 样本上的归一化诊断。两臂 2400 步的 `pred_norm_mse ↓` 都比各自 600/1200 步更差。

### 2.2 其他诊断均值（全部仅诊断；n=3 seeds）

| steps | 臂 | `mean_distance_px ↓` mean ± std | `action_explained_latent_variance_fraction ↑` mean | `predictor_action_to_state_variance_ratio ↑` mean | `value_real_corr ↑` mean | `value_imag1_corr ↑` mean | `z_effective_rank ↑` mean | `pred_z_effective_rank ↑` mean |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 600 | `residual` | `16.3936 ± 0.5233` | `0.007201` | `0.004695` | `0.560075` | `0.373625` | `2.5436` | `2.6878` |
| 600 | `sadl_residual` | `15.2281 ± 0.9732` | `0.006940` | `0.005702` | `0.565523` | `0.396183` | `2.7066` | `2.8549` |
| 1200 | `residual` | `16.3262 ± 0.7212` | `0.007493` | `0.004264` | `0.568792` | `0.348461` | `2.6181` | `2.6954` |
| 1200 | `sadl_residual` | `15.6576 ± 0.8606` | `0.007321` | `0.004406` | `0.544777` | `0.412261` | `2.6596` | `2.7318` |
| 2400 | `residual` | `15.1827 ± 0.3732` | `0.010984` | `0.006261` | `0.526068` | `0.295706` | `2.6783` | `2.7087` |
| 2400 | `sadl_residual` | `15.7151 ± 1.0084` | `0.011371` | `0.007457` | `0.520599` | `0.301359` | `2.6896` | `2.6414` |

- 动作条件诊断：`action_explained_latent_variance_fraction ↑` 与 `predictor_action_to_state_variance_ratio ↑` 从 600 到 2400 步在两臂都有小幅上升（约 `0.7% → 1.1%` 与 `0.0047→0.0063` / `0.0057→0.0075`），说明有微弱动作条件信号增加；但绝对量仍很小，且同期 `pred_norm_mse ↓` 变差、规划均值未提升，因此不能把它当作“动作条件动力学已学起来并转化为收益”的证据。
- 价值头诊断：`value_imag1_corr ↑` 在 2400 步两臂均下降（`residual 0.3736→0.2957`、`sadl_residual 0.3962→0.3014`），`value_real_corr ↑` 也略降；仅作诊断，不参与主判定。
- 有效秩 `z_effective_rank ↑` / `pred_z_effective_rank ↑` 随预算变化很小（均在约 `2.5–2.9`），仅表示健康诊断，不代表任务效果。
- 注意 2400 步 `mean_distance_px ↓` 均值 `residual 15.1827` 低于 `sadl_residual 15.7151`，而主指标 `pellets/episode ↑` 均值 `sadl_residual 0.4583` 高于 `residual 0.3056`；两个诊断/主指标并不总同向，本报告不以 `mean_distance_px ↓` 判定，仅如实列出。

### 2.3 成本、参数量（↔ 参考量，无单一好坏方向）

- 参数量：两臂各预算所有 runs 均为 `219461`（`residual` 与 `sadl_residual` 相同，无新增模型参数）。
- 平均每 run 耗时（秒，↔）：`residual` 训练 `8.895 / 19.823 / 35.319`（600/1200/2400），总耗时 `11.757 / 22.981 / 38.293`；`sadl_residual` 训练 `10.606 / 21.768 / 42.657`，总耗时 `13.609 / 24.642 / 45.531`。
- 正式批次总 wall：`470.9099 s`（run 阶段 `470.4868 s`），远低于 `max_seconds=2400`；健康检查总 wall `74.6957 s`。

## 3. 运行前健康检查与技术一致性

- 健康检查范围：`seed=130`、`arm=sadl_residual`、`steps=[1200, 2400]`（2 runs，独立输出，不计入正式 18 runs）；所有 10 项技术检查均为 `true`（`passed=true`）：`mode_is_healthcheck`、`run_status_complete`、`no_aborted_reason`、`not_exceeded`、`wall_within_cap`、`expected_runs_present`、`completed_runs_match`、`all_records_valid`、`integrity_before_ok`、`integrity_after_ok`。
- 健康检查输出：1200 步 `pred_norm=1.0201`、`pellets=0.375`，2400 步 `pred_norm=1.2222`、`pellets=0.750`；与正式批次中 `seed=130 / sadl_residual` 对应 run 比对，**所有 metrics 最大绝对差 `0.0`，`per_episode_pellets` 列表完全相同**（训练耗时因计时波动略有差异，不影响数值）；证明同 seed/同配置可复现，健康检查不是挑选结果。
- 协议/脚本 sha256：`results.json` 与 `healthcheck.json` 记录的 `protocol_sha256=4e234464...` 与协议实际 sha 一致，`script_sha256=b85bc061...` 与脚本实际 sha 一致；`environment.git_commit = b04a2521bec415c956bc08d8e7ee35479030e784`。

## 4. 固定配置与代码事实（[项目代码事实]）

- 两臂（与冻结 v2 `TRIAL_ARMS` 逐项一致）：
  - `residual`: `{"pred_residual": true}`；
  - `sadl_residual`: `{"pred_residual": true, "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}`。
- 全新 seeds `130, 131, 132`；训练预算 `600, 1200, 2400` steps；正式 `2 臂 × 3 seeds × 3 预算 = 18` runs；固定顺序预算 → 臂 → seed。
- 除 `steps` 外全部沿用冻结 v2 / `examples/sadl_planning_recheck.py`：`batch=128`、`lr=3e-4`（Adam 默认）、`sigreg_m=128`、`rollout_steps=0`；训练 `collect_episodes(64,32,seed=12345)`（2048 transitions）、held-out `collect_episodes(16,32,seed=54321)`、预测诊断 `1024` transitions `pred_seed=777`；价值头 `sigma=8.0, n_imagined=4000, steps=1500, hidden=64, lr=1e-3, seed=0`；严格规划 `_PlanningModelView(model, allow_reward=False)`（仅 `encode` + `nets["pred"]`）、`plan_latent_cem` `horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`、`24 episodes × 64 steps`、`plan_seed=9000`；**单局规划长度仍为 64 步**，训练步数只传给 `train_on_data(steps=...)`。
- 复用 `examples/latent_planning_eval.py` 与 `examples/sadl_v2_compare.py` 既有训练/评估/诊断函数，未修改评测实现；未新增第三臂、未调 SADL 权重/站点/损失。
- 测试 `tests/test_sadl_budget_compare.py`：7 passed，覆盖常量与 v2/recheck 一致性、协议关键 token、冻结完整性、合成结果的主指标方向/趋势/copy 诊断、仅按均值符号判定（含 tie/变差/不完整分支）以及健康检查校验器（健康/NaN/metrics 不一致/episode 数不符/超时/缺 run/完整性失败）。

## 5. 汇总脚本运行后修复与可复现性（如实披露）

- `make_summary.py` 在运行前协议中记录的 sha256 为 `cefedd2d...`。正式批次完成并写出 `results.json` 后，首次调用该脚本时在生成 `summary_table.csv` 阶段失败：`KeyError: 'value_real_corr'`，原因是脚本想从 `training_budget_analysis.by_budget.*.arm_means` 取 `value_real_corr`，而 `arm_means` 只包含主指标/预测/动作/距离诊断键，完整键在 `budget_results.*.arms.*.summary`。
- 修复只限于 `experiments/sadl_budget_compare/make_summary.py`：改为从 `budget_results.*.arms.*.summary` 读取均值/std，同时调整汇总图标签布局；未改动正式脚本、协议、原始 `results.json`、`healthcheck.json`、任何结果数字或判据；最终脚本 sha `8a28d7c7...`。修复后脚本由同一份未变的 `results.json` 生成 `summary_table.csv`、`per_seed_metrics.csv` 与 `budget_planning_summary.png`，并校验结果必须为完整 18-run 且冻结完整性通过。
- 结果 JSON 本身记录的 `script_sha256` 仍是运行时的正式脚本 `b85bc0...`，不受汇总脚本修复影响；本报告中的均值数字已与 `results.json` 原始逐 run 数据及 CSV 交叉核对一致。

## 6. 完整性核验

- 运行前后冻结关键文件 sha256 7/7 全部一致（`frozen_key_files_all_unchanged=true`）：v1 `results.json`/`report.md`、v2 `preregistration.md`/`screening.json`/`results.json`/`report.md`、`experiments/simple_baseline_reanalysis/report.md`。
- 运行前后 `experiments/action_bias_screen/screening.json` 记录的历史 48 项冻结文件 sha256 全部一致（`all_unchanged=true`, `count=48`），无冻结历史文件被改写；`experiments/sadl_planning_recheck/` 与可视化目录既有冻结结果未改动。
- 健康检查与正式批次均为 `complete=true`、无 error run、无 NaN、无 wall-clock 超限；正式 `run.log` 与 `results.json` 对应同一次运行（`completed_runs=18`, `planned_runs=18`，wall `470.9099 s`）。

## 7. 边界与未验证（Unverified）

- **样本量小：** 每个预算×臂仅 3 个 seeds；不把 `p` 值（背景 `0.125/0.5/0.25`）或逐 seed 改善数当显著性/门槛；2400 步两臂 std 较大，3 seeds 的均值差容易受单个 seed 影响，不能外推到其他 seeds。
- **“步数少是否是主要瓶颈”的边界：** 本轮只能回答“在 600/1200/2400 步与固定数据/模型/价值头/规划器下，增加步数没有提升两臂平均规划，因此不支持把步数少当作主要瓶颈”。不能证明步数在任何配置下都无关，也没有识别真正瓶颈；数据规模/多样性、模型容量、优化/过拟合、价值头与规划器等因素本轮均未分别做对照检验。
- **诊断不等于任务收益：** `pred_norm_mse ↓` 均值全 >1，说明平均未超过 copy；“动作条件方差解释率”小幅上升但绝对量很小，不能据此声称动作条件动力学已经有效学起来或解释规划差异；`mean_distance_px ↓` 与主指标在 2400 步方向不一致，再次说明只按 brief 看 `pellets/episode ↑` 均值。
- **旧 verdict 不变：** 本轮是事后追加预算检查，不改变 v1 `FAIL` / v2 `ARCHITECTURE_ONLY` 冻结判定，也未重跑旧 seeds；不把本轮均值与旧 seeds 0–9 或 127–129 拼接比较。
- **汇总脚本披露：** `make_summary.py` 在运行后修复了只影响汇总表/图的 `KeyError` 与布局（见 §5）；正式运行脚本/协议/原始结果未改动，汇总图与 CSV 可由此修复后的脚本从 `results.json` 复现。

## 8. 复现命令

```bash
# 运行前测试（不训练 seeds 130-132，不触碰冻结结果）
/c/ProgramData/miniforge3/python -m pytest tests/test_sadl_budget_compare.py -q

# 1) 运行前独立最小健康检查（seed 130, sadl_residual, 1200/2400）
/c/ProgramData/miniforge3/python examples/sadl_budget_compare.py \
  --healthcheck \
  --out experiments/sadl_budget_compare/healthcheck.json \
  2>&1 | tee experiments/sadl_budget_compare/healthcheck.log

# 2) 正式 18-run 批次（仅健康检查 passed=true 后执行；已存在输出时默认拒绝覆盖）
/c/ProgramData/miniforge3/python examples/sadl_budget_compare.py \
  --out experiments/sadl_budget_compare/results.json \
  2>&1 | tee experiments/sadl_budget_compare/run.log

# 3) 汇总表与图（修复后的 make_summary.py；若目标 CSV/PNG 已存在需加 --overwrite）
/c/ProgramData/miniforge3/python experiments/sadl_budget_compare/make_summary.py --overwrite
```

- 完成状态（done）：协议/脚本/测试预注册、健康检查（2/2）、正式 18 runs（18/18，18 个 complete）、原始 JSON、两份日志、汇总表/逐 seed CSV、趋势图、完整性核验与报告均已完成。
- 未验证（unverified）：更多 seeds 的统计稳健性、训练数据/容量/优化等其他瓶颈因素、旧冻结判定之外的新预注册结论；以及汇总脚本在协议提交时的初版 sha（`cefedd2d...`）已被运行后修复版 `8a28d7c7...` 取代（仅影响汇总表/图生成，不影响原始结果与主结论）。
