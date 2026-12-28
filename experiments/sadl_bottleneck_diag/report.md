# 规划/价值头/预测器瓶颈分解诊断报告

> **定位：诊断专用，非正式成绩，不进入 PASS/FAIL 判定，不改写 v7 `NO_GO`。**
> 本报告是对 v7 已冻结配置在既有 seeds `115–117` 上的确定性重放与只读分解：不引入新训练变体、不占用新 seed、不运行正式 seeds `0–9`、不修改 v7 冻结文件。所有使用模拟器状态/真实下一帧的 oracle/greedy 对照均明确标为**诊断上限**，不是可部署的 latent 规划器。

- 日期（UTC）：2026-12-28
- 协议：`experiments/sadl_bottleneck_diag/protocol.md`（运行前写定并提交，sha256 `0dd7e78b507b8c3bbfa6cf185615f0c03e09fdd0bbe42ab211b7235183218d1d`）
- 脚本：`examples/sadl_bottleneck_diag.py`（sha256 `10075261d6f9b69f6aed12b01d35f211749c4ceca398a2095bc25425690b91a5`）
- 原始结果：`experiments/sadl_bottleneck_diag/diagnostics.json`（sha256 `fe22332f1a896970ec1f06d98c82ed7b38bfcb2be4cb03bb1cfa149b3f8a8a6e`，`diagnostic_only: true`）
- 原始日志：`experiments/sadl_bottleneck_diag/diagnostics.log`（sha256 `a351d18edfddaf7ff816a24b4aa2208aeda05b7579ae84481315fb78a5ab1b14`，22 行）
- 测试：`tests/test_sadl_bottleneck_diag.py`（sha256 `7f397475ac7f10054b9bb9b066064dcecc3d8dc3e7508b3d0bb48b43a9bdc4a3`）
- 运行环境：Python 3.12.10 / NumPy 2.4.6 / Windows 10（10.0.19045）；运行脚本时 git commit `34f44ce65301f89ac1e3670a1d836650c6d265a3`
- 运行预算：`max_seconds=1800`，实际 wall `424.4519 s`；`9/9` run 完成、无错误/超时，`failure_counts={"none":9}`，`complete=true`

## 0. 结论（先给判断）

**低规划分数的主因是双主因：预测器失效 + 评分目标错位（nearness 目标不等于吃 pellet 奖励）。价值头本身容量/拟合不是主因；CEM 搜索是次要/放大因素；任务本身不是主因。** 严格 latent 规划器在 9 个重放 run 上 `pellets/episode ↑` 的合并均值为 `0.4722±0.1804`（A `0.5139±0.2295`、B `0.5833±0.1102`、C `0.3194±0.0962`），而仅把预测器换成真动力学、保留同一学习价值头（`true_dyn_learned_value_cem`，oracle）就升至 `2.0185±0.4478`（4.275 倍；9/9 配对 seed 均上升，三臂配对均值差分别为 A `+1.3889`、B `+1.3750`、C `+1.8750`）。

1. **主因一：预测器失效（已证实，强证据）。**
   - 严格规划器 `pellets/episode ↑`：合并 `0.4722±0.1804`；真动力学 + 同一学习价值头 `true_dyn_learned_value_cem`：`2.0185±0.4478`（9/9 配对 seed 上升）。
   - 1 步预测 `pred_norm_mse ↓`（`pred_mse / copy_mse`）为 `1.0349–1.0720`（>1，比 copy 基线更差）；`action_swap_gap_h ↑` 在 h1 仅 `0.0074–0.0108`，相对 copy MSE（约 `0.20–0.23`）只有约 3%–5% 的动作区分度；`delta_cosine ↑` 仅 `0.0239–0.0429`。
   - 实际规划状态分布上 `pred_next_norm_mse_env ↓` 为 `1.6310–2.3455`（合并 `1.9582`），预测器比 copy 差 63%–135%。
   - 预测 latent 上的价值排序几乎不保留真实 next latent 的排序：`argmax_agreement_vpred_vs_vtrue ↑` 仅 `0.1554–0.1675`（5 动作随机为 `0.20`，低于随机）。
   - 价值头在真实未来 latent 上仍保持排序（`value_real_future_corr ↑` 在 k=1/2/4/8 为 `0.552–0.581`，几乎不随 horizon 衰减），但在 rollout latent 上 `value_rollout_corr ↑` 从 h1 `0.410–0.432` 衰减到 h4 `0.130–0.160`、h8 `-0.066–-0.029`；`value_imag1_corr ↑`（`0.424–0.433`）低于 copy 基线 `value_copy_corr ↑`（`0.444–0.480`）。
   - h8 `pred_norm_mse ↓` 升至 `1.3420–1.6496`，`action_swap_gap_h ↑` 为噪声（`-0.036–-0.139`）；价值头对真实未来 latent 的相关性仍是 `0.552–0.581`，说明衰减来自 predictor，不是价值头随 distance 漂移。

2. **主因二：评分目标错位——nearness 目标遗漏吃 pellet 奖励（已证实，强证据）。**
   - 真动力学 + 真 nearness 的 CEM（`true_dyn_true_nearness_cem`，oracle）只有 `0.2917` pellets/episode，`mean_distance_px ↓` 虽低至 `5.4704`（贴近 pellet 盘旋，mean distance 很低），但 24 回合只吃到 7 个；真动力学 + 真 1 步 nearness greedy（`true_1step_nearness_greedy`）更低至 `0.0417` pellets/episode（`mean_distance_px ↓ 5.3793`）。
   - 同一真动力学换成真实吃 pellet 奖励：`true_dyn_true_reward_cem` 为 `1.4583` pellets/episode（`mean_distance_px ↓ 18.8577`）；`true_1step_reward_greedy` 为 `11.0000` pellets/episode（`mean_distance_px ↓ 10.0770`）。
   - 严格规划器 `planner_reward_rate ↑` 仅 `0.0050–0.0091`（合并 `0.0074`），5 动作中存在吃中机会的 `oracle_any_reward_rate ↑` 为 `0.0330–0.0632`（合并 `0.0523`）；有机会时选中吃中动作的 `chosen_reward_when_any_rate ↑` 仅 `0.1386–0.1670`（合并 `0.1558`），**低于随机选动作的 0.20**。
   - 严格规划器 `nearness_regret_1step ↓` 为 `0.0768–0.0771`，与随机选动作的期望 regret `nearness_regret_random_expectation ↓`（`0.0766–0.0804`）几乎相同；`nearness_gain_chosen ↑` 为 `-0.0017–-0.0013`（平均 nearness 没有增加）。
   - 动作直方图合并 `stay` 占 `43.4%`（随机 20%），A/B/C 分别为 `42.2% / 46.4% / 41.7%`；规划器大量原地停留，而不是主动完成“吃到—重采样—再接近”。
   - 即使真动力学 + 学习价值头（`true_dyn_learned_value_cem`，`2.0185`）也远低于真 1 步奖励 greedy（`11.0`，约 5.45 倍差距）：去掉 predictor 后仍有明显目标错位与 CEM/价值排序误差。注意 `true_dyn_learned_value_cem`（2.02）高于 `true_dyn_true_reward_cem`（1.46），并不表示 nearness 目标正确——它是学习 V 的非线性误差使策略偶尔越过“盘旋”局部最优；它仍远低于奖励 greedy（11.0），且 nearness 目标的 pure oracle 只有 `0.29`（CEM）/`0.04`（greedy）。

3. **价值头容量/拟合不是主因（由探针证据排除其主要责任，但排序误差仍是次要成分）。**
   - 部署价值头在真实 next latent 上 `value_real_next_corr ↑` 为 `0.5440–0.5734`，与线性探针 `probe_linear_real_next_corr ↑`（`0.5571–0.5780`）相当，接近强探针 `probe_mlp_strong_real_real_next_corr ↑`（`0.5966–0.6182`）和 `probe_mlp_strong_mixed_real_next_corr ↑`（`0.6009–0.6336`）；把隐藏宽度翻倍、训练步数增至 4000 只提高约 `0.03–0.07` corr。
   - `value_real_next_calib_slope` 为 `0.8254–0.8956`（接近 1；参考量），`value_real_next_pred_mean`（`0.4463–0.4548`）接近 `value_real_next_target_mean`（`0.4347`；参考量），价值头 5 动作 value 极差（参考量 `0.1493–0.1570`）与真实 nearness 极差（参考量 `0.1540–0.1618`）同量级，未坍塌。
   - 但在 predicted latent 上 `value_imag1_corr ↑` 掉到 `0.4235–0.4328`，低于 copy 基线 `value_copy_corr ↑`（`0.4438–0.4797`）；强混合探针的 imag1 corr `0.4404–0.4486` 也只比部署价值头高约 `0.01–0.02`，且其 imag1 R²（`0.0858–0.1324`）并不高于部署价值头（`0.1434–0.1526`）。这指向**输入 latent 已被 predictor 破坏**，而非价值头容量不足。
   - `argmax_agreement_vtrue_vs_star ↑`（价值头在真实 next latent 上是否排到 nearness 最优动作）为 `0.3023–0.3290`（高于随机 0.20，但仅约 31%），说明价值头自身也有排序误差（且 nearness 目标本身错位）；但这不是主因，因为主差距在 predictor（0.47→2.02）与奖励目标（nearness 0.29 vs reward greedy 11.0）。

4. **CEM 搜索是次要/放大因素，不是根因。**
   - 在稠密 nearness 目标下，CEM `true_dyn_true_nearness_cem`（`0.2917`）高于同目标 1 步 greedy `true_1step_nearness_greedy`（`0.0417`），说明 CEM 本身可以在有稠密信号时工作，并非完全失效。
   - 在稀疏 0/1 奖励下，同预算 CEM `true_dyn_true_reward_cem`（`1.4583`）远低于 `true_1step_reward_greedy`（`11.0`），说明 0/1 稀疏奖励 + 固定 `horizon=4 / n_samples=64 / n_iters=3` 预算使 CEM 难以找到吃 pellet 序列；这是放大因素。
   - 严格规划器 `argmax_agreement_chosen_vs_vpred ↑` 为 `0.5232–0.5406`（CEM 选中的动作约 53% 跟随当前评分最优首动作；由于 horizon-4 序列和反复采样并非严格单步 argmax，此值仅作参考）；首轮候选分数标准差（参考量 `planner_first_iter_score_std`）为 `0.2250–0.2608`，并非零信号，但相对于预测噪声偏弱。
   - `h4_first_action_oracle_agreement ↑` 仅 `0.0990–0.1122`（约 10.4%），`h4_first_action_regret ↓` 为 `0.2850–0.3067`（相对 best nearness 和 `1.3402–1.3610` 约 22% 损失），且 `h4_predicted_minus_true_nearness_sum ↓` 为 `1.2397–1.4243`（`best_score` 均值 `2.3010–2.4786` 相对真实 nearness 和 `1.0543–1.0613`，参考量），说明 CEM 优化的预测分数与实际回报偏离严重，但源头是评分信号/预测误差，不是 CEM 算法本身。

5. **任务本身不是主因（已排除）。**
   - 真 1 步奖励 greedy 达到 `11.0000` pellets/episode；`oracle_any_reward_rate ↑` 为 `3.3%–6.3%`（合并 `5.23%`），任务每 64 步有多次可吃机会；冻结 baseline `legacy_greedy` 为 `6.32` pellets/episode（来自 `experiments/latent_planning/results.json`，使用 env 状态捷径，仅参考任务可解性，本诊断未重跑）。任务在信息充分时可解，失败在模型/评分/搜索链路。

**综合判断：** 预测器瓶颈和评分目标错位是双主因，且二者相互叠加——predictor 把 latent 预测坏导致 V(z_pred) 与 V(z_true_next) 排序几乎无关（`0.161`），nearness 目标又让即使完美的真动力学也只得到 `0.29` pellets/episode。价值头容量非主因；CEM 固定预算会放大稀疏奖励和评分噪声，但换成稠密信号时 CEM 优于 greedy，不是根因；任务可解性充分。

## 1. 交付、完整性与历史缺口修复

### 1.1 历史 `HISTORY_KEYS` 记录缺口（已修复，不追溯改写旧结果）

- 缺口：v7 的 `train_history_summary` 白名单缺少 `action_swap`、`action_swap_acc`，导致 v7 `screening.json` 未落盘这两项的历史汇总（仅日志保留末步值）。
- 修复 commit `a049e57`（`Fix HISTORY_KEYS whitelist to record action_swap summary stats`）：在 `examples/sadl_v2_compare.py` 与 `examples/sadl_trial_compare.py` 的 `HISTORY_KEYS` 加入 `action_swap`、`action_swap_acc`，并在 `tests/test_sadl_v2.py` 增加 `test_history_summary_whitelists_include_action_swap_keys`。后续训练会记录这两项。
- **已冻结的旧 v7 结果不追溯改写**：`experiments/sadl_trial_v7/screening.json` 保持原 sha256 `458e66552cef7c2292d5d2c8b17ed7d5257e5d3d023c0252d1815c358e5c2c9f`，运行前后均校验一致；旧 v7 `screening.json` 中这两项的历史汇总仍缺失，**不重算、不回填**，v7 `NO_GO` 结论不变。协议与报告均如实记录。

### 1.2 诊断运行完整性

| 检查项 | 结果 |
|---|---|
| 完成 run | `9/9`（A/B/C × seeds 115/116/117），无错误、无 NaN、无超时 |
| wall 时间 | `424.4519 s`（上限 1800 s，`exceeded=false`） |
| 历史文件 sha256 校验 | `30/30` 全部 unchanged（运行前后各一次；含 v7 `screening.json` 等 7 项 v7 产物/脚本 + 23 项历史文件） |
| 训练末步 loss 绝对差 `max |hist_last - v7_last|` | `0.0`（9/9） |
| 6 项 held-out 几何/价值指标绝对差 | `0.0`（9/9，全部 6 项） |
| 严格规划 `pellets/episode ↑` 与 v7 绝对差 | `0.0`（9/9） |
| 24 维逐 episode pellets 完全一致 | `true`（9/9） |
| 分解重跑与规划对照 `pellets/episode ↑` 绝对差 | `0.0`（9/9） |

重放校验全部精确相等，证明本诊断使用的模型、价值头和规划结果与 v7 冻结结果一致；但诊断结果仍**不是正式成绩**。

## 2. 证据

### 2.1 固定配置与重放基准

三臂与 v7 逐项相同（均以 v7 冻结定义重训）：

| 臂 | 配置 |
|---|---|
| A `rollout` | `{"pred_residual": true, "rollout_steps": 4}` |
| B `rollout_action_swap` | 同 A + `{"pred_action_swap": true, "action_swap_weight": 0.1, "action_swap_tau": 1.0}` |
| C `rollout_action_swap_sadl_residual` | 同 B + `{"pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}` |

训练：`steps=600, batch=128, lr=3e-4, sigreg_m=128`；训练数据 `collect_episodes(64, 32, seed=12345)`；held-out `collect_episodes(16, 32, seed=54321)`；seeds `115, 116, 117`。价值头：`build_latent_value(model, train_data, sigma=8.0, n_imagined=4000, max_rollout=5, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`（实际混合 imagined latent 3742 条 + real 2112 条）。严格规划：`plan_latent_cem` + strict view（仅 `encode` + `nets["pred"]`，`allow_reward=False`），`horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`；24 episodes × 64 steps，`plan_seed=9000`。

严格规划器逐 seed `pellets/episode ↑`：A `[0.75, 0.5, 0.2917]`（均值 `0.5139±0.2295`，`mean_distance_px ↓ 14.7008±0.5408`）；B `[0.5, 0.7083, 0.5417]`（`0.5833±0.1102`，`14.9019±1.2655`）；C `[0.375, 0.375, 0.2083]`（`0.3194±0.0962`，`14.9494±0.8758`）；合并 `0.4722±0.1804`（`mean_distance_px ↓ 14.8507±0.8236`）。参考：固定随机策略 `0.375` pellets/episode；冻结 `legacy_greedy` `6.32` pellets/episode（仅参考，不在本诊断重跑）。

### 2.2 规划对照与 CEM 上限（同一预算/决策种子）

下表为 3 seeds 均值 ± 样本标准差（ddof=1）。标 `oracle` 的行使用模拟器真实状态/真实下一帧，**不是可部署 latent 规划器**，仅作诊断上限。

| 规划器 / 指标 | A `rollout` | B `rollout_action_swap` | C `rollout_action_swap_sadl_residual` |
|---|---|---|---|
| `learned_value_cem`：`pellets/episode ↑` | `0.5139±0.2295` | `0.5833±0.1102` | `0.3194±0.0962` |
| `learned_value_cem`：`mean_distance_px ↓` | `14.7008±0.5408` | `14.9019±1.2655` | `14.9494±0.8758` |
| `true_dyn_true_nearness_cem`（oracle）：`pellets/episode ↑` | `0.2917±0.0000` | `0.2917±0.0000` | `0.2917±0.0000` |
| `true_dyn_true_nearness_cem`（oracle）：`mean_distance_px ↓` | `5.4704±0.0000` | `5.4704±0.0000` | `5.4704±0.0000` |
| `true_dyn_true_reward_cem`（oracle）：`pellets/episode ↑` | `1.4583±0.0000` | `1.4583±0.0000` | `1.4583±0.0000` |
| `true_dyn_true_reward_cem`（oracle）：`mean_distance_px ↓` | `18.8577±0.0000` | `18.8577±0.0000` | `18.8577±0.0000` |
| `true_dyn_learned_value_cem`（oracle）：`pellets/episode ↑` | `1.9028±0.6185` | `1.9583±0.3333` | `2.1944±0.4865` |
| `true_dyn_learned_value_cem`（oracle）：`mean_distance_px ↓` | `14.9633±0.6446` | `15.3167±0.8690` | `15.4677±0.4351` |
| `true_1step_nearness_greedy`（oracle）：`pellets/episode ↑` | `0.0417±0.0000` | `0.0417±0.0000` | `0.0417±0.0000` |
| `true_1step_nearness_greedy`（oracle）：`mean_distance_px ↓` | `5.3793±0.0000` | `5.3793±0.0000` | `5.3793±0.0000` |
| `true_1step_reward_greedy`（oracle）：`pellets/episode ↑` | `11.0000±0.0000` | `11.0000±0.0000` | `11.0000±0.0000` |
| `true_1step_reward_greedy`（oracle）：`mean_distance_px ↓` | `10.0770±0.0000` | `10.0770±0.0000` | `10.0770±0.0000` |

注：纯 oracle 规划器不依赖学习权重，因此在三臂上数值相同（std=0 表示确定性）。`true_dyn_learned_value_cem` 使用在线编码器 + 学习价值头，随模型 seed 变化；合并均值为 `2.0185±0.4478`。

**配对差值（同 seed/同臂，`true_dyn_learned_value_cem − learned_value_cem`，`pellets/episode ↑`）：**

| 臂 | 逐 seed 差值（115 / 116 / 117） | 均值差 ↑ |
|---|---|---|
| A | `+0.6250 / +2.0833 / +1.4583` | `+1.3889` |
| B | `+1.1250 / +1.2500 / +1.7500` | `+1.3750` |
| C | `+1.9167 / +2.2500 / +1.4583` | `+1.8750` |
| 合并（9 对） | 9/9 为正 | `+1.5463`（`2.0185 / 0.4722 = 4.275×`） |

**对照读法：** 去掉 predictor 后 `pellets/episode ↑` 在所有臂、所有 seed 上均大幅提高；真 nearness 目标本身分数很低（`0.2917`），而真奖励 greedy 达到 `11.0`；真奖励 CEM 只有 `1.4583`，显示稀疏 0/1 奖励对 CEM 的困难。`true_dyn_learned_value_cem`（`2.0185`）高于 `true_dyn_true_nearness_cem`（`0.2917`）但远低于真奖励 greedy（`11.0`），符合“预测器破坏 + nearness 目标错位 + CEM/排序放大”的叠加解释，不支持“价值头容量是唯一/主要瓶颈”。

### 2.3 价值头质量与探针（held-out 1024 条转移）

每格为 A / B / C 的均值±样本标准差。`copy` 基线为 `V(z_t)` 对 `y_{t+1}`；探针仅用于诊断，不参与规划或训练。

| 指标 | A | B | C |
|---|---|---|---|
| `V(z_t) vs y_t corr ↑`（`value_real_current_corr`） | `0.5870±0.0268` | `0.5480±0.0601` | `0.5663±0.0583` |
| `V(z_{t+1}) vs y_{t+1} corr ↑`（`value_real_next_corr`） | `0.5734±0.0316` | `0.5440±0.0551` | `0.5603±0.0513` |
| `V(z_pred) vs y_{t+1} corr ↑`（`value_imag1_corr`） | `0.4235±0.1077` | `0.4272±0.0988` | `0.4328±0.0763` |
| `V(z_t) vs y_{t+1} corr ↑`（`value_copy_corr`，copy 基线） | `0.4797±0.0306` | `0.4438±0.0621` | `0.4727±0.0423` |
| `value_real_next_spearman ↑` | `0.5655±0.0386` | `0.5229±0.0537` | `0.5491±0.0711` |
| `value_imag1_spearman ↑` | `0.4079±0.1000` | `0.4187±0.0810` | `0.4182±0.0697` |
| `value_copy_spearman ↑` | `0.4672±0.0303` | `0.4314±0.0573` | `0.4619±0.0501` |
| `value_real_next_r2 ↑` | `0.2967±0.0643` | `0.2741±0.0894` | `0.2764±0.0846` |
| `value_imag1_r2 ↑` | `0.1519±0.1033` | `0.1526±0.1310` | `0.1434±0.0953` |
| `value_copy_r2 ↑` | `0.1766±0.0464` | `0.1473±0.1026` | `0.1561±0.0864` |
| `value_real_next_pairwise_acc ↑`（`y` 差 >0.1 样本对） | `0.7449±0.0189` | `0.7239±0.0263` | `0.7351±0.0336` |
| `value_imag1_pairwise_acc ↑`（`y` 差 >0.1 样本对） | `0.6712±0.0469` | `0.6752±0.0378` | `0.6741±0.0324` |
| `value_real_next_top1of5_random_groups_acc ↑`（随机 0.2；随机分组的 5 条不同转移，非同一状态 5 动作） | `0.3987±0.0198` | `0.3693±0.0453` | `0.3856±0.0393` |
| `value_imag1_top1of5_random_groups_acc ↑`（随机 0.2；同上） | `0.3203±0.0242` | `0.3317±0.0102` | `0.3464±0.0221` |
| `probe_linear_real_next_corr ↑` | `0.5676±0.0499` | `0.5780±0.0407` | `0.5571±0.0478` |
| `probe_linear_imag1_corr ↑` | `0.2399±0.0559` | `0.2367±0.0405` | `0.2781±0.0586` |
| `probe_mlp_strong_real_real_next_corr ↑`（仅真实 latent 训练） | `0.6182±0.0540` | `0.6104±0.0429` | `0.5966±0.0940` |
| `probe_mlp_strong_real_imag1_corr ↑`（仅真实 latent 训练） | `0.3510±0.1085` | `0.3952±0.0626` | `0.3915±0.1035` |
| `probe_mlp_strong_mixed_real_next_corr ↑`（真实 + imagined 混合训练） | `0.6028±0.0399` | `0.6009±0.0385` | `0.6336±0.0321` |
| `probe_mlp_strong_mixed_imag1_corr ↑` | `0.4486±0.0535` | `0.4426±0.0508` | `0.4404±0.1282` |
| `probe_strong_real_train_mse_last ↓`（参考，末 minibatch） | `0.0057±0.0006` | `0.0055±0.0016` | `0.0048±0.0012` |
| `probe_strong_mixed_train_mse_last ↓`（参考，末 minibatch） | `0.0143±0.0032` | `0.0150±0.0023` | `0.0132±0.0019` |
| `value_head_train_mse_last ↓`（参考，末 minibatch） | `0.0398±0.0030` | `0.0381±0.0015` | `0.0393±0.0040` |

补充参考量（无单一高低方向）：真实 next 的校准斜率 `0.8254–0.8956`、校准截距 `0.0390–0.0632`，预测均值 `0.4463–0.4548` vs 目标均值 `0.4347`；imag1 的校准斜率 `0.7147–0.7512`、截距 `0.1022–0.1181`，预测均值 `0.4377–0.4464` vs 目标均值 `0.4347`（imag1 预测略向均值压缩）；混合训练 imagined 条数 `3742`（三臂 9/9 相同）。

**结论：** 价值头在真实 next latent 上的拟合接近线性/强探针上限（约 `0.54–0.57` vs 探针 `0.56–0.63`），容量不是主要限制；imag1 下降到 `0.42–0.43` 且略低于 copy 基线，说明 predictor 生成的 latent 信息质量差于真实下一帧，强探针也无法把 imag1 相关性显著抬高（`0.44–0.45`）。这同时说明编码器 latent 中 nearness 的可读信息上限本身约在 `0.6` 左右（真实 next 上强探针也仅 `0.60–0.63`），属于后续 encoder/representation 的剩余不确定项。

### 2.4 预测器相对 copy 基线的误差累积（held-out 全量有效转移）

每格为 A / B / C 的均值±样本标准差；`pred_norm_mse = pred_mse / copy_mse`；`action_swap_gap_h ↑` 是保留后续动作、仅替换首步动作时预测误差的平均增量（正值表示首步动作有区分度）。

| 臂 / horizon | `pred_norm_mse ↓` | `action_swap_gap_h ↑` | `delta_cosine ↑` | `V(z_roll) corr ↑`（`value_rollout_corr`） | `V(z_true_future) corr ↑`（`value_real_future_corr`） | `V(z_t) corr ↑`（`value_copy_corr`） |
|---|---|---|---|---|---|---|
| A / h1 | `1.0349±0.0253` | `0.0074±0.0009` | `0.0292±0.0215` | `0.4322±0.0887` | `0.5725±0.0116` | `0.4727±0.0239` |
| B / h1 | `1.0720±0.0382` | `0.0108±0.0008` | `0.0239±0.0157` | `0.4101±0.1041` | `0.5534±0.0533` | `0.4446±0.0716` |
| C / h1 | `1.0560±0.0342` | `0.0108±0.0011` | `0.0429±0.0168` | `0.4284±0.0876` | `0.5682±0.0393` | `0.4752±0.0304` |
| A / h2 | `0.9797±0.0538` | `0.0060±0.0026` | `0.0850±0.0232` | `0.3241±0.1327` | `0.5765±0.0214` | `0.3722±0.0429` |
| B / h2 | `1.0049±0.0601` | `0.0089±0.0012` | `0.0799±0.0004` | `0.2768±0.1138` | `0.5565±0.0554` | `0.3469±0.0932` |
| C / h2 | `0.9948±0.0607` | `0.0095±0.0014` | `0.0957±0.0079` | `0.3040±0.1051` | `0.5679±0.0437` | `0.3873±0.0568` |
| A / h4 | `0.8624±0.0766` | `0.0063±0.0087` | `0.1837±0.0217` | `0.1383±0.1016` | `0.5778±0.0395` | `0.1919±0.0750` |
| B / h4 | `0.8809±0.0825` | `0.0137±0.0056` | `0.1719±0.0275` | `0.1295±0.1181` | `0.5525±0.0623` | `0.1732±0.0880` |
| C / h4 | `0.8820±0.0887` | `0.0119±0.0063` | `0.1882±0.0252` | `0.1596±0.0701` | `0.5634±0.0545` | `0.1921±0.0678` |
| A / h8 | `1.3724±0.6024` | `-0.0356±0.1554` | `0.2488±0.0567` | `-0.0285±0.1196` | `0.5806±0.0563` | `0.0741±0.0075` |
| B / h8 | `1.6496±0.8115` | `-0.1061±0.4527` | `0.2324±0.0866` | `-0.0660±0.0861` | `0.5523±0.0615` | `0.0007±0.0347` |
| C / h8 | `1.3420±0.5634` | `-0.1394±0.1798` | `0.2515±0.0586` | `-0.0419±0.0854` | `0.5544±0.0702` | `0.0346±0.0273` |

补充：h1 `pred_mse ↓` 为 `0.2070–0.2332` vs `copy_mse ↓` `0.1964–0.2222`（三臂预测器在 h1 均略差于 copy）；h4 `pred_mse ↓` `0.8339–0.9340` vs `copy_mse ↓` `0.9518–1.0805`（MSE 数值略低，但 `action_swap_gap_h ↑` 仅 `0.0063–0.0137`，动作区分度很弱）；h8 `pred_mse ↓` `2.6259–3.6196` vs `copy_mse ↓` `1.9847–2.2375`（预测器明显差于 copy）。h1 `delta_rms_true`（参考量）`0.4428–0.4705` vs `delta_rms_pred`（参考量）`0.2137–0.2380`，说明 predictor 预测的残差幅度只有真实残差约一半且方向余弦低（`delta_cosine ↑ 0.024–0.043`）。

价值头在真实未来 latent 上 `value_real_future_corr ↑` 在 h1→h8 保持 `0.552–0.581`，而同一价值头在 rollout latent 上 `value_rollout_corr ↑` 从 `0.41–0.43` 衰减到 h8 约 `-0.03`；在 h4/h8 连 copy 基线的 `value_copy_corr ↑` 也只剩 `0.17–0.19` / `0.00–0.07`（真实未来本身因动作/时间变得难从当前 latent 读取），但 rollout 仍低于 copy。h8 `value_rollout_r2 ↑` 为 `-29.71–-4.12`（参考量），`value_real_future_r2 ↑` 仍 `0.26–0.31`。这正是“预测器失效”的直接证据。

### 2.5 规划失败分解（严格规划器逐决策，9 runs × 1536 决策）

#### 2.5.1 奖励机会与 nearness

| 指标 | A | B | C |
|---|---|---|---|
| `planner_reward_rate ↑`（选中动作真实吃中率） | `0.0080±0.0036` | `0.0091±0.0017` | `0.0050±0.0015` |
| `oracle_any_reward_rate ↑`（5 动作存在吃中机会的比例） | `0.0632±0.0169` | `0.0608±0.0241` | `0.0330±0.0094` |
| `chosen_reward_when_any_rate ↑`（有机会时选中吃中动作；随机 0.20） | `0.1386±0.0752` | `0.1618±0.0489` | `0.1670±0.0905` |
| `nearness_gain_chosen ↑` | `-0.0013±0.0006` | `-0.0017±0.0008` | `-0.0015±0.0007` |
| `nearness_gain_best_action ↑` | `0.0758±0.0073` | `0.0751±0.0093` | `0.0754±0.0078` |
| `nearness_regret_1step ↓` | `0.0771±0.0067` | `0.0768±0.0086` | `0.0769±0.0076` |
| `nearness_regret_random_expectation ↓`（随机选动作的期望 regret） | `0.0804±0.0059` | `0.0797±0.0103` | `0.0766±0.0076` |

合并（9 runs）：`planner_reward_rate ↑ 0.0074±0.0028`，`oracle_any_reward_rate ↑ 0.0523±0.0212`，`chosen_reward_when_any_rate ↑ 0.1558±0.0650`，`nearness_gain_chosen ↑ -0.0015`，`nearness_gain_best_action ↑ 0.0754`，`nearness_regret_1step ↓ 0.0769`，`nearness_regret_random_expectation ↓ 0.0789`。`nearness_regret_1step ↓` 几乎等于随机期望（差约 0.002），严格规划器在 1 步 nearness 上不优于随机；有机会吃时选吃概率低于随机；`nearness_gain_chosen ↑` 为负（平均把 agent 推离/没有推进 nearness）。

#### 2.5.2 排序归因与预测误差（同一决策分布）

| 指标 | A | B | C |
|---|---|---|---|
| `argmax_agreement_chosen_vs_star ↑`（规划动作 vs 真实 nearness 最优动作） | `0.1224±0.0336` | `0.1094±0.0284` | `0.1009±0.0181` |
| `argmax_agreement_vtrue_vs_star ↑`（V 在真实 next latent 上 vs 真实最优动作） | `0.3290±0.0259` | `0.3023±0.0223` | `0.3023±0.0337` |
| `argmax_agreement_vpred_vs_vtrue ↑`（V 在预测 latent vs V 在真实 next latent） | `0.1554±0.0090` | `0.1604±0.0150` | `0.1675±0.0157` |
| `argmax_agreement_vpred_vs_star ↑`（V 在预测 latent vs 真实最优动作） | `0.1523±0.0335` | `0.1233±0.0282` | `0.1155±0.0240` |
| `argmax_agreement_chosen_vs_vpred ↑`（规划动作 vs V_pred argmax） | `0.5323±0.0539` | `0.5406±0.0352` | `0.5232±0.0627` |
| `pred_next_mse_env ↓`（环境状态分布上的预测 MSE） | `0.0807±0.0110` | `0.0955±0.0209` | `0.0699±0.0111` |
| `copy_next_mse_env ↓`（同分布 copy MSE） | `0.0494±0.0056` | `0.0534±0.0232` | `0.0305±0.0068` |
| `pred_next_norm_mse_env ↓`（`pred / copy`） | `1.6310±0.1089` | `1.8982±0.4263` | `2.3455±0.4647` |

合并（9 runs）：`argmax_agreement_chosen_vs_star ↑ 0.1109±0.0256`，`argmax_agreement_vtrue_vs_star ↑ 0.3112±0.0275`，`argmax_agreement_vpred_vs_vtrue ↑ 0.1611±0.0129`（**低于随机 0.20**），`argmax_agreement_vpred_vs_star ↑ 0.1304±0.0301`，`argmax_agreement_chosen_vs_vpred ↑ 0.5320±0.0455`，`pred_next_norm_mse_env ↓ 1.9582±0.4473`。参考量：`true_nearness_range_5actions` 均值 `0.1540–0.1618`、`value_true_range_5actions` `0.1493–0.1570`、`value_pred_range_5actions` `0.1404–0.1759`、`planner_first_iter_score_std` `0.2250±0.0052 / 0.2564±0.0190 / 0.2608±0.0138`（无方向）。价值头在真实 next latent 上的 argmax 与真实 nearness-best 只有约 31% 一致（高于随机 20%），在预测 latent 上与真实 latent 的 argmax 一致率仅 16%（低于随机）——预测器首先破坏了用于打分的 latent 排序；同时 5 动作 nearness 极差本来就不大（约 0.16），进一步放大了排序误差。

#### 2.5.3 Horizon-4 后缀首步反事实（固定 `best_seq[1:]`，替换首步动作）

| 指标 | A | B | C |
|---|---|---|---|
| `h4_chosen_true_nearness_sum ↑`（选中序列的 4 步真实 nearness 和） | `1.0613±0.0457` | `1.0543±0.1605` | `1.0551±0.1017` |
| `h4_best_first_action_nearness_sum ↑`（5 种首步中真实和最大，参考上限） | `1.3563±0.0653` | `1.3610±0.1817` | `1.3402±0.1267` |
| `h4_first_action_regret ↓`（best − chosen） | `0.2951±0.0218` | `0.3067±0.0213` | `0.2850±0.0253` |
| `h4_first_action_oracle_agreement ↑`（chosen 是否等于 best 首步） | `0.1122±0.0348` | `0.1013±0.0291` | `0.0990±0.0185` |
| `h4_predicted_minus_true_nearness_sum ↓`（预测 `best_score` − 选中序列真实 nearness 和，决策均值） | `1.2397±0.0909` | `1.4243±0.1832` | `1.3776±0.1215` |
| `h4_chosen_true_reward_sum ↑` | `0.0460±0.0159` | `0.0705±0.0210` | `0.0286±0.0047` |

合并（9 runs）：`h4_first_action_regret ↓ 0.2956±0.0219`，`h4_first_action_oracle_agreement ↑ 0.1042±0.0253`，`h4_chosen_true_nearness_sum ↑ 1.0569`，`h4_best_first_action_nearness_sum ↑ 1.3525`，`h4_predicted_minus_true_nearness_sum ↓ 1.3472`，`h4_chosen_true_reward_sum ↑ 0.0484`。参考量：`h4_predicted_score_mean`（`best_score` 的决策均值）为 `2.3010±0.0874 / 2.4786±0.0849 / 2.4328±0.0480`（无方向），相对选中序列真实 nearness 和均值 `1.0569` 高估约 2.3 倍。规划器的首步选择仅约 10% 命中真实 4 步 nearness 最优首步；选中序列的真实奖励和仅约 `0.048`（与 `planner_reward_rate ≈ 0.007` 一致：每 64 步约 0.5 次吃中）。

### 2.6 严格规划器动作分布（9 runs 合并；参考量，无方向）

| 动作 | A | B | C | 合并 |
|---|---|---|---|---|
| 0 stay | `0.4217±0.1725` | `0.4642±0.0750` | `0.4167±0.1439` | `0.4342` |
| 1 up | `0.1246±0.1002` | `0.0935±0.0597` | `0.1000±0.0975` | `0.1060` |
| 2 down | `0.1699±0.0446` | `0.2086±0.0811` | `0.1382±0.0444` | `0.1722` |
| 3 left | `0.1178±0.0371` | `0.0920±0.0563` | `0.1298±0.0987` | `0.1132` |
| 4 right | `0.1660±0.0209` | `0.1417±0.0229` | `0.2153±0.0855` | `0.1743` |

随机策略每个动作约 0.20；严格规划器 `stay` 占 `43.4%`，体现近似“原地不动/靠近后停住”的退化行为，与 nearness 目标缺少吃 pellet 奖励的机制一致。

### 2.7 按预声明归因规则逐条判定

| 预声明规则 | 判定 | 依据 |
|---|---|---|
| §4.1 预测器瓶颈 | **成立**（强） | `true_dyn_learned_value_cem` `2.0185` vs strict `0.4722`（9/9 配对上升）；h1 `pred_norm_mse ↓ 1.03–1.07`、`action_swap_gap_h ↑ 0.007–0.011`、规划分布 `pred_next_norm_mse_env ↓ 1.63–2.35`、`argmax_agreement_vpred_vs_vtrue ↑ 0.161`（<0.2）、`value_rollout_corr ↑` 随 horizon 崩溃而 `value_real_future_corr ↑` 稳定。注：`true_dyn_true_nearness_cem`（0.2917）不高于 strict（0.4722），因此不是“所有 oracle 都高于 strict”，而是去掉 predictor 后同一学习 V 明显改善，同时 nearness 目标本身也差（见 §4.2）。 |
| §4.2 价值头/评分目标瓶颈 | **评分目标错位成立（强）；价值头容量不成立；价值头排序误差为次要成分** | 真动力学 + 真 nearness 仅 `0.2917`（CEM）/`0.0417`（greedy），远低于真奖励 greedy `11.0` 与真奖励 CEM `1.4583`；`chosen_reward_when_any_rate ↑ 0.156` < 0.2；`planner_reward_rate ↑ 0.0074` vs 机会率 `0.0523`；价值头在真实 next latent 上 corr `0.54–0.57` 接近强探针上限 `0.60–0.63`，容量并非限制；`argmax_agreement_vtrue_vs_star ↑ 0.311` 显示排序误差存在但不是主因（去 predictor 后同一 V 已达 `2.02`，仍因 nearness 目标/奖励错位远低于 `11.0`）。 |
| §4.3 CEM/搜索瓶颈 | **次要/放大因素，非根因** | 稠密真 nearness 下 CEM `0.2917` > greedy `0.0417`；稀疏真奖励下 CEM `1.4583` << reward greedy `11.0`（固定 budget 对稀疏信号不足）；`chosen_vs_vpred ↑ 0.532`，首轮 score std `0.225–0.261` 非零但弱；预测分数高估 nearness 和 `1.347`。 |
| §4.4 任务本身/不可达 | **不成立（排除为主因）** | 真 1 步 reward greedy `11.0`；机会率合并 `5.23%`；冻结 `legacy_greedy` `6.32`（参考）；任务可解。 |

## 3. 剩余不确定项与限制

1. **Oracle 不可部署/带状态捷径：** `true_dyn_*` 与 `true_1step_*` 使用模拟器真实 agent/pellet/球状态、真实下一帧渲染与独立重采样 RNG 流（`+424242`/`+999983`），仅用于诊断上限；其绝对 `pellets/episode ↑` 不代表任何 latent 规划器可达到的成绩，也不进入正式判定。
2. **样本量有限、非正式统计：** 仅 3 个已有筛选 seeds（115–117）× 24 episodes，seed 间波动大（如严格规划 A 逐 seed `0.75/0.5/0.2917`）；报告给出均值±样本标准差与配对差，不做正式显著性/p 值结论，不将本诊断当正式成绩。纯 oracle 对照在所有模型上确定性取值相同（单次确定性评估，无 seed 方差）。
3. **价值头探针仅为诊断：** 探针超参（岭 λ=1e-2；MLP hidden=128、4000 步）与原价值头（hidden=64、1500 步）不同，样本仅训练集真实/混合 latent；探针不参与规划，不能直接外推到端到端规划增益；强探针在真实 next 上也只到 `0.60–0.63`，提示编码器 latent 的 nearness 信息上限/目标噪声可能是进一步瓶颈，但本诊断未区分“编码器容量/训练”与“nearness 标签噪声”。
4. **奖励头本身未在本轮直接评估：** 本轮未测量 `nets["reward"]` 在真实/想象 latent 上的质量；代码事实是训练时 reward 分支输入为 `[enc(frame_t), one_hot(a_t)]`（当前帧 pre-action latent + 动作）拟合 `shaped` 奖励（吃到为 1，否则 clipped progress ±0.2，`eat_frac=0.5` 平衡采样），而现有 `plan_latent_cem(use_reward_head=True)` 调用 `_reward_batch(model, traj[:,t], seqs[:,t])` 时 `traj[:,t]` 是执行动作后的 latent（post-action），与训练输入存在一步索引错位；且旧 `orby_v1` 奖励头路径曾在 imagined latent 上得 0.0（README 记录）。因此下一动作必须先修正索引并做前置校验，不能假设现有 reward 路径可直接工作。
5. **固定规划预算/目标：** `horizon=4, n_samples=64, n_elite=16, n_iters=3, gamma=1.0, value_score_mode="sum", sigma=8.0` 均未做敏感性扫描；CEM 在稀疏奖励上的失败可能部分由预算/稀疏性造成，不能据此断言所有搜索方法失效。
6. **分解与环境模拟：** `_simulate_candidates` 独立实现真动力学与 20 次拒采样逻辑（测试与 `OrbyWorld` 对齐、`_clone_world` 精确校验），但重采样随机流独立于 `OrbyWorld.rng`，只影响吃后 pellet 位置分布，不影响动作移动/吃中判定/reward 计数；分解中的 `argmax_agreement_chosen_vs_vpred ↑ 0.532` 受 horizon-4 序列评分影响，不等同单步 CEM argmax。
7. **历史缺口只向前修复：** v7 旧 `screening.json` 的 `action_swap`/`action_swap_acc` 历史汇总仍缺失且不追溯重写；旧结果 hash/结论均保持不变。未来新实验会落盘这两项，但旧 v7 结果无法通过旧 JSON 复核这两项，只能参考旧日志末步值。
8. **未测量项：** 未测量奖励头质量、未做 predictor 重训练/更大容量或不同训练步数、未做 encoder 表示改进行动；本诊断不给出诊断后超参挑选，也不使用新 seeds。

## 4. 提出的唯一最小动作（本轮不运行）

> 以下仅提出并预注册判据；**本轮没有实现、没有运行、没有占用新 seeds `118–120` / 正式 seeds `0–9`**。未来运行前另写协议并记录协议/脚本 sha256。

### 4.1 动作：将已训练的 reward head 以正确 pre-action 索引接入严格 CEM 评分，与既有 V 头组合（单处架构/接口动作）

- **对应证据：** §0 主因二（评分目标错位）与 §2.5 奖励机会分解。诊断显示 nearness 目标的真 oracle 仅 `0.2917`（CEM）/`0.0417`（greedy），而真奖励 greedy 为 `11.0`；严格规划器 `chosen_reward_when_any_rate ↑ 0.156` < 随机 0.20、`planner_reward_rate ↑ 0.0074`、`h4_chosen_true_reward_sum ↑ 0.048`。模型本身已训练 `nets["reward"]` 拟合 shaped 奖励（吃 +1，否则 progress ±0.2），但 strict view 目前禁止访问它且既有 reward-only 路径存在 post-action 索引错位。
- **改动范围（最小、不新增参数/checkpoint/SADL）：**
  1. 在 `plan_latent_cem` 增加可选 eat-aware 组合评分（或在同函数扩展 objective）：对候选动作序列 `a_0..a_{H-1}`，令 `z_0 = enc(frame)`，`z_{t+1} = pred(z_t, one_hot(a_t))`，
     `score = Σ_{t=0}^{H-1} R(z_t, a_t) + β · Σ_{t=1}^{H} V(z_t)`，固定 `β=1.0`、`γ=1.0`（与现有 V sum 的 `z_1..z_H` 对齐；不做 β 扫描）。
  2. `R(z_t, a_t)` 由现有 `model.nets["reward"]` 计算，但**输入 latent 必须是与训练一致的 pre-action latent `z_t`**（t=0 为 `enc(frame)`；t≥1 为上一动作预测出的 `z_t`），修正现有 `use_reward_head=True` 分支使用 `traj[:,t]`（post-action `z_{t+1}`）与 `seqs[:,t]` 搭配的索引错位；reward-only 对照 `B` 与候选 `C` 共用同一修正后的索引实现。
  3. 扩展 strict view 仅允许访问 `encode`、`nets["pred"]`、`nets["reward"]`；仍禁止 pellet/agenth/decoder heads、`model.plan`、模拟器状态与任何 perceptor；用测试锁定禁止列表。
  4. 不修改模型结构/权重/checkpoint 键，不新增 SADL 臂/权重/站点，不修改预测器；本轮不实现该改动。
- **为什么这是最小且数据支持的动作：** 诊断已排除“价值头容量不足”作为主因（§2.3），而评分目标错位是可直接通过复用已有 reward head 修复的单处接口问题；无需新训练目标或新 head 即可检验“奖励信号接入是否能抬高规划分数”。预测器瓶颈仍是另一半主因，本动作不声称修复预测器；若本动作失败，下一项应另行预注册预测器/表示目标动作。

### 4.2 对照臂（同模型、配对评估，不新增 SADL 臂）

未来筛选使用**未使用过的新训练 seeds `118, 119, 120`**（避免把 115–117 诊断结果直接当正式成绩；正式 seeds `0–9` 继续保留）按 v7 `rollout` 配置训练 3 个配对基础模型（配置与 v7 `rollout` 逐项相同：`pred_residual=true, rollout_steps=4`；无 action_swap/SADL；数据/价值头/预算与 §2.1 完全相同）。在同一个模型/seed 上配对评估：

| 臂 | 规划评分 | 作用 |
|---|---|---|
| A `value_only` | `Σ_{t=1}^{H} V(z_t)`（现有 strict `V`-only CEM，`value_score_mode="sum"`） | 同架构 baseline（v7 `rollout` 规划口径） |
| B `reward_only` | `Σ_{t=0}^{H-1} R(z_t, a_t)`（修正 pre-action 索引；`β=0`） | 对照：仅奖励头是否足够 |
| C `value_plus_reward`（候选） | `Σ_{t=0}^{H-1} R(z_t, a_t) + 1.0 · Σ_{t=1}^{H} V(z_t)` | 候选动作（固定 `β=1.0`） |

固定配置：训练 `steps=600, batch=128, lr=3e-4, sigreg_m=128`；`collect_episodes(64, 32, seed=12345)`；held-out `collect_episodes(16, 32, seed=54321)`；价值头 `build_latent_value(... sigma=8.0, n_imagined=4000, max_rollout=5, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`；规划 24 episodes × 64 steps，`plan_seed=9000`，`horizon=4, n_samples=64, n_elite=16, n_iters=3, gamma=1.0`，决策种子 `_decision_seed(9000, ep, step)`；总预算 `max_seconds=900`（预计 3 模型训练 + 9 次规划 < 120 s），超时记录失败并跳过，不挑选子集。

### 4.3 预注册判据（未来协议写定后执行；阈值/方向不在运行后修改）

**前置门（G0 完整性与接口）：**
- 3/3 模型训练和 9/9 规划 run 完成，无错误/NaN/超时；
- 运行前后所有历史文件 sha256 不变（沿用 v7/诊断 30 项历史哈希；本轮新协议/脚本 sha256 在运行前记录在 JSON）；
- strict-view 权限测试通过：只可访问 `encode`、`nets["pred"]`、`nets["reward"]`，访问 pellet/agenth/decoder/`model.plan`/模拟器状态必须抛出 `PermissionError`；
- `reward head` 前置信号检查（在 held-out 1024 条真实转移上，用 pre-action `[enc(frame_t), one_hot(a_t)]` 对真实 `shaped` 奖励）：`corr(R_hat, shaped_reward) ↑ > 0` 且吃/未吃二分类 `AUC ↑ > 0.5`（仅此低门槛确认奖励头有正向信息；若失败直接 `NO_GO`，不运行后续规划对照）。

**主门（G_main，C vs A，同模型/同 seed 配对，主指标 `pellets/episode ↑`）：**
- 3/3 seeds `pellets(C) > pellets(A)`（每个 seed 候选严格高于 baseline）；
- 配对均值差 `mean_seed[pellets(C) − pellets(A)] ≥ 0.25` pellets/episode；
- 候选均值 `mean_seed pellets(C) ≥ 0.75`（沿用既有正式任务下限，不放宽）；
- 候选相对 reward-only 对照 B：`mean_seed pellets(C) ≥ mean_seed pellets(B)`（要求 V 分量相对纯 reward head 不降低主指标；不预判 B 一定弱）。

**GO / NO_GO 规则：**
- 仅当 G0、G_pre、G_main 全部通过，才可进入正式 10-seed 协议（seeds `0–9`）；正式判据保持既有标准：候选在 `≥8/10` 个 seed 上严格优于 baseline、配对符号翻转检验 `p < 0.05`、均值差 `> 0`、均值 `≥ 0.75`，且正式运行前冻结新协议/脚本哈希。
- 任一门槛失败即 `NO_GO`：不扩 seed、不调 `β`/horizon/阈值、不追加 SADL 臂，回到瓶颈定位；若主门失败而预测器指标仍差，则下一项另立预注册的 predictor/representation 动作（不混入本动作）。
- 次要报告项（不改变门槛）：`mean_distance_px ↓`、动作直方图、`planner_reward_rate ↑`、`chosen_reward_when_any_rate ↑`、`h4_first_action_regret ↓`、奖励头质量；用于解释机制但不作为事后改判依据。

> 再次强调：以上 §4 全部内容为**待未来另立协议的提案**；本轮只交付诊断，不运行该新动作，不更新任何正式常驻判据或 0.75 阈值。

## 5. 复现命令与测试

诊断生成命令（运行前已提交协议与脚本；本报告对应的原始文件为上述 sha256）：

```bash
/c/ProgramData/miniforge3/python examples/sadl_bottleneck_diag.py \
  --out experiments/sadl_bottleneck_diag/diagnostics.json \
  --overwrite --seeds 115,116,117 \
  2>&1 | tee experiments/sadl_bottleneck_diag/diagnostics.log
```

测试（本轮实测）：`tests/test_sadl.py tests/test_sadl_trial.py tests/test_sadl_v2.py tests/test_sadl_bottleneck_diag.py tests/test_model.py tests/test_planning.py tests/test_planning_latent.py tests/test_roam.py tests/test_worldgen.py` 共 **119 passed, 1 skipped**（其中诊断专项 `tests/test_sadl_bottleneck_diag.py` **9 passed**）。测试覆盖排名/校准辅助、`_render_batch` 与 `OrbyWorld.render` 对齐（<1e-4）、`_clone_world` 与 deepcopy/respawn 一致性、`_simulate_candidates` 动力学/吃中/重采样确定性、oracle greedy 差异、oracle CEM 确定性/边界、oracle 学习价值对照与既有评估口径一致、混合探针/冻结 v7 哈希守卫与协议存在性。
