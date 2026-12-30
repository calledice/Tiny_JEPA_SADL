# Snake Stage 3 预注册协议：SADL 下游效应的多配置复现

状态：预注册（2026-12-30），在任何正式种子运行前冻结本协议与脚本哈希。

## 1. 背景与问题

- 主环境：固定苹果贪吃蛇（`tiny_jepa/_snake.py`，32×32 画布，`grid=8`、`n_apples=5`，苹果一次生成、吃完即止、不重生）。
- Stage 1（seeds 201–210，`sigreg_weight=0.03`）与 Stage 2（seeds 301–310，SIGReg 0.03/0.1/0.3 × SADL 剂量）在 600 步默认配置下得到同一结论：SADL 桥打开后稳定提升表示几何/容量（H/Z 有效秩、`k_exc ↑`、`q ↑`），但预测（`pred_norm_mse ↓`、`pred_mse_1step ↓`）与下游规划（`planning_apples_per_episode ↑`，0.43–0.55 个/局，低于随机参考 0.6667）均无稳定改善。
- 本阶段问题（用户指令“多一些 Snake 配置，看看结果能不能支撑 SADL 在大多数设置下都无助于下游”）：**在更广的 Snake 训练/预测器/预算/容量/潜维/数据/环境配置集合上，SADL 是否在大多数配置下仍对下游规划任务没有稳定帮助？**
- 解释边界：本阶段只检验“给定这些配置与协议，SADL 相对同级无 SADL 对照的下游配对效应”；不把表示健康改善当作任务收益，也不外推到未列出的架构或任务。

## 2. 配置集合（预先固定，共 18 个）

每个配置在基础训练配置之上给出覆盖项：

- 基础训练配置 `BASE_TRAIN_CONFIG = TRAIN_CONFIG + {sigreg_weight: 0.1}`（`TRAIN_CONFIG` 与 Stage 1/2 相同：`steps=600, batch=128, lr=3e-4, reward_weight=2.0, dec_weight=0.25, variance_weight=1.0, rollout_steps=0, pred_residual=False, pred_target="ema", capacity="default", n_actions=4, sigreg_weight=0.1`）。
  - 选 `sigreg_weight=0.1` 的依据：Stage 2 证实 0.1 下 SADL 桥训练期激活步比例均值 0.823、评估期 10/10 种子激活；对照臂与 SADL 臂用同一 SIGReg 强度，只差 SADL。
- 基础数据配置 `DATA_CONFIG` 与 Stage 1/2 相同（grid=8, n_apples=5, greedy_prob=0.8, train_episodes=128, train_ep_len=32, train_seed=12345, eval_episodes=32, eval_ep_len=32, eval_seed=54321）；`env_*` 配置覆盖其中 grid / n_apples / greedy_prob。

| # | 配置名 | 类别 | 训练覆盖项（相对 BASE_TRAIN_CONFIG） | 数据覆盖项（相对 DATA_CONFIG） |
|---:|---|---|---|---|
| 1 | `default_600` | 锚点（复现 Stage 2 主对比配置） | 无 | 无 |
| 2 | `default_2000` | 训练预算 | `steps=2000` | 无 |
| 3 | `residual_600` | 预测器残差 | `pred_residual=True` | 无 |
| 4 | `residual_2000` | 残差 + 预算 | `pred_residual=True, steps=2000` | 无 |
| 5 | `action_aux_600` | 动作辅助头 | `action_aux=True` | 无 |
| 6 | `action_aux_trans_600` | 动作辅助头（编码器转移位点） | `action_aux=True, action_aux_site="encoder_transition"` | 无 |
| 7 | `expanded_residual_action_aux_600` | 扩容 + 残差 + 动作辅助头 | `capacity="expanded", pred_residual=True, action_aux=True` | 无 |
| 8 | `expanded_residual_action_aux_2000` | 同上 + 预算 | `capacity="expanded", pred_residual=True, action_aux=True, steps=2000` | 无 |
| 9 | `action_bias_residual_600` | 残差 + 动作偏置表 | `pred_residual=True, action_bias=True` | 无 |
| 10 | `rollout2_600` | 2 步 rollout 训练 | `rollout_steps=2` | 无 |
| 11 | `online_target_600` | 在线 stop-grad 目标 | `pred_target="online_stop_grad"` | 无 |
| 12 | `latent64_600` | 更宽潜空间 | `latent_dim=64` | 无 |
| 13 | `env_grid4` | 小棋盘 | 无 | `grid=4` |
| 14 | `env_grid16` | 大棋盘（更难） | 无 | `grid=16` |
| 15 | `env_apples3` | 少苹果 | 无 | `n_apples=3` |
| 16 | `env_apples8` | 多苹果 | 无 | `n_apples=8` |
| 17 | `env_greedy0p5` | 更低质量演示数据 | 无 | `greedy_prob=0.5` |
| 18 | `data_episodes256` | 2 倍训练数据 | 无 | `train_episodes=256` |

每个配置配对两个臂，唯一差异为 SADL：

- `control`：`BASE_TRAIN_CONFIG` + 该配置训练覆盖项（无任何 `sadl_*` 参数）。
- `sadl`：同一配置 + 标准 SADL 配置
  `{sadl_weight: 0.01, sadl_ridge: 1e-3, sadl_snr: 9.0, sadl_demand_alpha: 0.5, sadl_eps: 1e-6}`。

## 3. 种子、健康检查与运行方式

- 正式种子：**411, 412, 413, 414, 415**（5 个全新种子；不使用 Stage 1 的 201–210、Stage 2 的 301–310）。
- 每个种子 × 18 配置 × 2 臂 = 36 次训练评估；正式共 180 次运行。每次运行训练一次并在同一次运行内完成表示诊断、预测诊断、线性探针、价值头拟合与规划评估（与 Stage 1/2 相同诊断函数）。
- 健康检查：种子 411、配置 `default_600, default_2000, env_grid16, expanded_residual_action_aux_600` × 2 臂（8 次运行），检查有限值、历史行数等于步数、配置装配正确、桥激活，并验证健康检查与正式种子 411 对应运行逐位一致（剔除计时字段后 `max_abs_diff == 0.0`）。健康检查种子 411 同时包含在正式种子里，与 Stage 2 做法一致。
- 运行环境：单线程 BLAS（`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`）。本机多线程 OpenBLAS 在约 400 步后出现约 100 倍降速，单线程 600 步约 6–16 s 且结果可复现；该环境设置对全部正式运行一致，计时字段不参与任何比较。
- 正式运行按种子拆分为 5 个独立进程并行写出 `parts/seed411.json` … `parts/seed415.json`，再由 `make_summary.py` 合并并校验完整性与健康检查一致性。

## 4. 指标与规划评估

- 复用 `examples/snake_sadl_compare.py` 的冻结诊断：编码器表示/容量诊断（H/Z 有效秩、top-eigen share、centered-energy fraction、`q`、`k_exc`、`k_tr`、`sadl_gap`、`sadl_loss` 等）、预测诊断（1024 个 held-out valid 转移，`pred_seed=777`：`pred_mse_1step ↓`、`copy_latent_mse_1step ↓`、`pred_norm_mse = 两者比值 ↓`、`pellet_err_px ↓`、`agent_err_px ↓`、`reward_mse ↓`、`reward_corr ↑`、`action_explained_latent_variance_fraction ↑`、`predictor_action_to_state_variance_ratio ↑`、`value_real_corr ↑`、`value_imag1_corr ↑`）、线性探针（ridge `1e-2`，H/Z 各 7 目标，held-out R² ↑）、价值头（sigma=8, 4000 imagined, 1500 steps, batch 128, lr 1e-3, hidden 64, seed 0）。
- 规划评估（下游任务主指标）：`PLAN_CONFIG` 与 Stage 1/2 相同——24 个规划回合（`plan_seed=9000..9023`）、`ep_len=32`、CEM 视界 4、`n_samples=64`、`n_elite=16`、`n_iters=3`、`gamma=1.0`、`value_score_mode="sum"`、严格模型视图 `allow_reward=False`（规划器只看到 encode + pred，价值头评估 latent 的 nearness）。
  - 环境一致性代码事实：冻结的 `s1.evaluate_all_planners_snake` 调用的 `evaluate_policy_snake` 在函数定义时绑定了默认 `grid/n_apples`，对 `env_*` 配置会错误地在默认 grid=8/n_apples=5 上评估 CEM/随机规划器。Stage 3 在自己的 `evaluate_planners` 中把配置的 `grid` 与 `n_apples` 显式传给 CEM、随机规划器与特权 greedy 参考；对默认环境与 `s1` 完全一致。健康检查与测试会核对默认配置的随机/贪心参考与数据统计。
  - `env_*` 配置的规划回合使用该配置的 grid / n_apples（例如 `env_grid16` 在 16×16 棋盘上评估 24 回合），因此随机/贪心参考也随环境变化并在协议与结果中逐配置报告。
- 主指标：**`planning_apples_per_episode ↑`**（每回合吃到的苹果数均值，下游规划任务表现）。
- 次要指标（全部描述性，不改变判定）：`planning_success_rate ↑`、`planning_death_rate ↓`、`pred_mse_1step ↓`、`pred_norm_mse ↓`、`copy_latent_mse_1step ↓`、`action_explained_latent_variance_fraction ↑`、`value_real_corr ↑`、`value_imag1_corr ↑`、`h_effective_rank ↑`、`z_effective_rank ↑`、`k_exc ↑`、`q ↑`、`probe_h_direction_r2 ↑`、`probe_h_head_row_r2 ↑`、探针全部 14 项、`train_bridge_active_fraction ↑`、`train_sadl_gap_max ↑`、`random_apples_per_episode ↑`、`greedy_apples_per_episode ↑`。

## 5. 配对门、判定规则与“大多数设置”定义

- 配对单位为种子；同一配置、同一种子下 `control` 与 `sadl` 成对比较。使用冻结 `s1.paired_gate(reference, treatment, higher_is_better=..., min_improved=5)`：对越高越好的指标，改善差 `d = treatment − reference`；对越低越好的指标，`d = reference − treatment`。严格改善种子数 `improved = #{d > 1e-12}`，严格变差 `worsened = #{d < −1e-12}`。5 个种子下 `min_improved=5`；稳定判定条件：`improved >= 5 且 mean(d) > 0 且 精确单侧符号翻转 p < 0.05`（5/5 全同向时 `p = 1/32 = 0.03125`）。
- 每个配置的主指标分类：
  - `improved`：`paired_gate(control, sadl, higher_is_better=True, min_improved=5)` 的 `stable_improvement == True`（SADL 稳定优于 control 的下游规划）；
  - `worsened`：`paired_gate(control, sadl, higher_is_better=False, min_improved=5)` 的 `stable_improvement == True`（SADL 稳定劣于 control 的下游规划）；
  - `no_stable_difference`：以上两者皆非。
- 元判定（18 个配置，主指标分类计数 `n_improved / n_worsened / n_neutral`；`n_no_gain = n_worsened + n_neutral = 18 − n_improved`）：
  1. 健康检查未通过、运行不完整、存在非有限值或健康检查/正式一致性不成立 → `INCOMPLETE`；
  2. `n_improved >= 10`（SADL 在超过半数配置上稳定改善下游规划）→ `SNAKE_SADL_DOWNSTREAM_GAIN_IN_MAJORITY_OF_CONFIGS`；
  3. `n_improved <= 8`（即至少 10/18 配置无稳定下游改善，其中可能包含稳定变差）→ `SNAKE_SADL_NO_DOWNSTREAM_GAIN_IN_MAJORITY_OF_CONFIGS`（**支持“SADL 在大多数设置下无助于下游”**）；
  4. `n_improved == 9` → `SNAKE_SADL_SPLIT_NO_MAJORITY`（无多数结论）。
- 全部次要指标同样对每个配置计算 `paired_gate(control, sadl, higher_is_better=..., min_improved=5)` 并报告，但不改变元判定。
- 描述性“规划 headroom”检查：逐配置比较 `control` 规划均值与确定性随机参考（`random_apples_per_episode`，与种子无关）和特权 greedy 参考；统计 `control_mean > random_mean` 的配置数，用于说明下游任务本身是否高于随机。此检查不改变元判定，但必须写入报告以免把“评测无分辨力”误读成“SADL 有害/无害”。
- 不做事后追加种子、不剔除任何运行（包括异常计时运行）；所有 180 次正式运行全部纳入。

## 6. 探索性披露

- 本阶段之前/期间的未预注册探索：
  1. Stage 1（seeds 201–210）与 Stage 2（seeds 301–310）已提交结果；Stage 2 的探索性屏幕在 seeds 201–204。
  2. 新探索脚本 `examples/snake_config_screen.py`（未预注册）在 seed 201 上跑了本协议全部 18 个配置 × `control/sadl` 两臂并含规划评估，结果在 `experiments/snake_sadl_explore/config_screen_seed201.json`（日志 `config_screen_seed201.log`）；另有两个单次烟雾检查：`experiments/snake_sadl_explore/_pilot_check.json`（seed 201，default_600 两臂）与 `_s3_check.json`（seed 401，default_600 仅 control，用于验证 Stage 3 runner，seed 401 不进入正式种子）。
  3. 选择 18 个配置的依据：覆盖预测器结构、预算、容量、潜维、数据量、数据质量与环境难度；**全部 18 个 pilot 配置原样进入正式实验，未根据 pilot 的 SADL 方向增删配置**。正式种子 411–415 全新，未用于任何探索。
- 由于正式种子与试点种子独立，pilot 仅用于确认配置可运行与估计耗时，不作为正式证据。

## 7. 产物、报告与复现

- 预注册文件：本协议 + 脚本 `examples/snake_sadl_stage3.py`；冻结文件 SHA-256（测试校验当前文件哈希一致）：

| 文件 | SHA-256 |
|---|---|
| `tiny_jepa/_snake.py` | `8a7777a060711d7cb278557cc9b5cfc414570f09a8f2aeb9193a7cdbd60f4427` |
| `tiny_jepa/train.py` | `b1f83e9b50c98a8e27e5fa2008c4bf9ea9213b1b3f779bd9faf3648e68991b31` |
| `tiny_jepa/envs.py` | `35dc1689f4d946add9bfbbc300a7d96fcfa320f7a0ce27f76f053b8ecffba1b7` |
| `tiny_jepa/__init__.py` | `2728900e300180d868bdbc998f44ca47f28698c4ea6583a0d880e533e1bdc6bd` |
| `examples/snake_sadl_compare.py` | `843ec5315adb689af898d676e3e7aafea831af0193345f05d90446709fbdc0e5` |
| `examples/snake_sadl_stage3.py` | `12d7d862769440cff4532933f605cf176736d8757bb4736461e800acef72537f` |
| `tests/test_snake.py` | `0f2fc775503ff39ac95c6b1c526227399b6011f5ef91ae3b499df953bbe5168c` |

- 产物：`healthcheck.json`、`healthcheck.log`、`parts/seed41{1..5}.json`、`parts/*.log`、`results.json`、`summary_table.csv`、`per_seed_metrics.csv`、`contrasts.csv`、`config_classification.csv`、`make_summary.py`、`make_summary.log`、`report.md`；测试 `tests/test_snake_stage3_artifacts.py`。
- 复现命令（Bash，仓库根目录）：

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/c/ProgramData/miniforge3/python.exe
$PY -m pytest tests/test_snake.py tests/test_snake_stage3_artifacts.py -q
$PY examples/snake_sadl_stage3.py --seeds 411 \
  --configs default_600,default_2000,env_grid16,expanded_residual_action_aux_600 \
  --out experiments/snake_sadl_stage3/healthcheck.json --overwrite \
  > experiments/snake_sadl_stage3/healthcheck.log 2>&1
for s in 411 412 413 414 415; do
  $PY -u examples/snake_sadl_stage3.py --seeds $s \
    --out experiments/snake_sadl_stage3/parts/seed$s.json --overwrite \
    > experiments/snake_sadl_stage3/parts/seed$s.log 2>&1 &
done
wait
$PY experiments/snake_sadl_stage3/make_summary.py \
  --parts experiments/snake_sadl_stage3/parts/seed411.json \
          experiments/snake_sadl_stage3/parts/seed412.json \
          experiments/snake_sadl_stage3/parts/seed413.json \
          experiments/snake_sadl_stage3/parts/seed414.json \
          experiments/snake_sadl_stage3/parts/seed415.json \
  --healthcheck experiments/snake_sadl_stage3/healthcheck.json \
  --out experiments/snake_sadl_stage3/results.json
```
