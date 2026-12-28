# 潜空间规划器与对照评测报告

日期：2026-12-28  分支：`feature/sadl`（未提交、未推送）

## 1. 结论

- 已交付可运行的、动作选择阶段不使用任何手写运动学/坐标捷径的潜空间规划器
  `tiny_jepa/planning_latent.py`（CEM + predictor 想象推演 + 学习到的 latent value
  或模型自身 reward head），以及固定 seeds/预算的 3 训练方案 × 10 seeds 对照评测
  `examples/latent_planning_eval.py`。
- **诚实结论：在现有 600-step TinyJEPA 模型上，纯潜空间规划没有取得有意义的导航效果。**
  - 30 个模型-种子运行汇总（pellets/episode，均值 ± 种子间标准差）：
    - `legacy_greedy`（使用 `ACTION_DELTAS` + `perceive_pellet` + 本体坐标，仅作对照，**不是**潜空间规划）：`6.188 ± 0.366`
    - `latent_value_cem`：`0.426 ± 0.118`
    - `latent_reward_cem`：`0.424 ± 0.185`
    - 固定随机策略：`0.375`（200 条独立随机动作流分布为 `0.388 ± 0.122`，`P(stream >= 0.426) = 0.335`）
  - 潜空间规划结果落在随机策略的自然波动范围内，与随机不可区分；greedy 约为其 15 倍。
- **失败原因有直接证据：当前学习到的 predictor 几乎与动作无关（action-blind）**。
  - 动作只能解释 next-latent 残差方差的 `0.86%–0.98%`（三方案）；
  - predictor 输出中动作引起方差 / 状态引起方差之比仅 `0.63%–0.79%`；
  - 1-step predictor MSE 在三个方案中都**劣于**直接复制当前 latent（`0.2617 vs 0.2363`、`0.2203 vs 0.1924`、`0.2210 vs 0.1915`）；
  - value head 在真实 held-out latent 上 proximity 相关系数 `0.52–0.53`，但在 predictor 想象的 1-step latent 上降到 `0.26–0.27`。
  - 因此候选动作序列经 predictor 推演后几乎没有差异，CEM 无法从想象未来中获得可靠的动作后果。
- **是否依赖潜空间几何**：消融表明规划器确实会响应所给潜空间几何（动作通道置零后退化为随机 `0.376`；
  动作通道置换后降到 `0.222`、V 输入维度置换后 `0.212`、未训练 V `0.244`，均低于随机且平均距离更大），
  但这只说明规划器会忠实追随（当前质量不足/错误的）潜空间梯度，**不能当作潜空间规划成功**。
  合成潜空间动力学单元测试证明：当 latent geometry 确实包含动作后果时，同一规划器能恢复最优动作/序列。

## 2. 改动文件

| 文件 | 说明 |
|---|---|
| `tiny_jepa/planning_latent.py` | 新增：`LatentValue`、`imagine_batch`、`plan_latent_cem`；不包含 `ACTION_DELTAS`、perceive 头或坐标访问 |
| `tests/test_planning_latent.py` | 新增 8 个测试：形状/动作校验、与 `model.imagine` 一致性、目标距离/进度/value/reward 打分、预测调用预算、确定性、LatentValue 训练与保存加载、守卫视图禁止捷径调用、源码禁用 token 检查 |
| `examples/latent_planning_eval.py` | 新增：固定协议对照评测（greedy/random/latent value/latent reward/5 个消融）、latent 几何诊断、与 `experiments/sadl_compare/results.json` 的一致性检查 |
| `experiments/latent_planning/results.json` | 30 个运行的完整结果（每 episode pellets、平均距离、动作直方图、诊断、计时） |
| `experiments/latent_planning/random_stream_check.py` / `random_stream_check.json` | 补充：200 条随机动作流分布检查 |
| `experiments/latent_planning/report.md` | 本报告 |

未改动 `experiments/sadl_compare/` 的配置或结果，未改动既有源码文件，未提交、未推送。

## 3. 评测协议（固定 seeds / 预算）

沿用 `examples/sadl_compare.py` 的训练与 eval 协议：

- 训练数据：`collect_episodes(64, 32, seed=12345)`（2048 transitions）；评测集 held-out `(16, 32, seed=54321)` 仅用于诊断。
- 三个训练方案：`baseline {}`、`sigreg {sigreg_weight: 0.03}`、`sigreg_sadl {sigreg_weight: 0.03, sadl_weight: 0.01, sadl_ridge: 1e-3, sadl_snr: 9.0, sadl_demand_alpha: 0.5, sadl_eps: 1e-6}`。
- 训练：`train_on_data(steps=600, batch=128, seed=seed, log_every=0, sigreg_m=128)`，seeds `0..9`。
- 规划评测：24 episodes × 64 steps，seeds `9000..9023`；决策种子由 `(plan_seed, episode, step)` 确定性生成。
- 潜空间规划器候选预算：horizon=4，每轮 64 个候选序列、16 个 elite、3 轮 CEM → 每决策 192 条候选推演（每条 4 步），共 1536 次动作决策。
  - `latent_value_cem`：V(z) 沿 horizon 求和（γ=1.0）。
  - `latent_reward_cem`：模型自带 reward head `r(z,a)` 沿 horizon 求和（γ=0.97），预算相同。
  - 规划时 `_PlanningModelView` 只暴露 `encode` 和 predictor（reward 规划额外允许 reward head），`plan`、`perceive_pellet`、`perceive_agent`、pellet 头等访问直接 `PermissionError`。
  - `LatentValue` 仅在离线阶段用**训练集**的标签训练（proximity = `exp(-d^2/(2*8^2))`，2112 个真实训练 latent + 3742 个训练动作想象的 latent，1500 步 Adam，初始 MSE 1.58–1.89 → 最终 0.041–0.047），规划动作选择时只接收 latent。
- 消融：
  - `ablation_action_blind`：predictor 动作通道输入置零（所有候选未来相同）；
  - `ablation_action_permuted`：动作通道循环置换 `[1,2,3,4,0]`；
  - `ablation_untrained_value`：未训练的随机初始化 V；
  - `ablation_value_input_permuted`：对 V 的 32 维输入做固定种子置换；
  - `ablation_horizon_1`：horizon=1，采样/迭代预算不变。

## 4. 主结果（pellets / episode，10 seeds 均值 ± 标准差）

| 训练方案 | legacy_greedy | random | latent_value_cem | latent_reward_cem | action_blind | action_permuted | untrained_value | value_input_permuted | horizon_1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 6.321 ± 0.378 | 0.375 | 0.396 ± 0.106 | 0.496 ± 0.142 | 0.400 ± 0.063 | 0.200 ± 0.109 | 0.258 ± 0.159 | 0.187 ± 0.093 | 0.383 ± 0.168 |
| sigreg | 5.971 ± 0.179 | 0.375 | 0.438 ± 0.125 | 0.404 ± 0.217 | 0.325 ± 0.109 | 0.212 ± 0.138 | 0.221 ± 0.206 | 0.229 ± 0.118 | 0.333 ± 0.098 |
| sigreg_sadl | 6.271 ± 0.420 | 0.375 | 0.446 ± 0.127 | 0.371 ± 0.184 | 0.404 ± 0.123 | 0.254 ± 0.145 | 0.254 ± 0.173 | 0.221 ± 0.111 | 0.362 ± 0.127 |

平均距离（px，30 运行汇总）：greedy `10.05`；random `14.99`；latent_value `15.81`；latent_reward `16.19`；
action_blind `15.53`；action_permuted `18.70`；untrained_value `18.56`；value_input_permuted `17.56`；horizon_1 `15.75`。

与 random 的配对差（30 个运行均值）：latent_value `+0.051`（分 arm：`+0.021 / +0.062 / +0.071`，随机流检查显示 33.5% 的随机流也能达到 ≥0.426；该差距处于随机抽样噪声内）、latent_reward `+0.049`；
action_blind `+0.001`；action_permuted `-0.153`；untrained_value `-0.131`；value_input_permuted `-0.163`；horizon_1 `-0.015`。

## 5. 潜空间几何诊断（每方案 10 seeds 均值 ± 标准差）

| 诊断 | baseline | sigreg | sigreg_sadl |
|---|---:|---:|---:|
| 动作解释的 next-latent 残差方差比例 | 0.98% ± 0.43% | 0.90% ± 0.34% | 0.86% ± 0.32% |
| predictor 动作/状态方差比 | 0.63% ± 0.21% | 0.79% ± 0.24% | 0.79% ± 0.24% |
| 1-step predictor MSE | 0.2617 ± 0.0274 | 0.2203 ± 0.0203 | 0.2210 ± 0.0201 |
| 1-step copy-latent MSE | 0.2363 ± 0.0318 | 0.1924 ± 0.0206 | 0.1915 ± 0.0204 |
| V 对真实 held-out latent 的 proximity 相关 | 0.520 ± 0.070 | 0.527 ± 0.076 | 0.534 ± 0.069 |
| V 对想象 1-step latent 的下一帧 proximity 相关 | 0.259 ± 0.103 | 0.256 ± 0.122 | 0.268 ± 0.114 |

## 6. 可复现命令

```bash
# 完整 30-model 对照评测（约 11–12 分钟；miniforge Python 3.12.10 + numpy 2.4.6）
/c/ProgramData/miniforge3/python examples/latent_planning_eval.py --out experiments/latent_planning/results.json

# 随机动作流分布补充检查
/c/ProgramData/miniforge3/python experiments/latent_planning/random_stream_check.py

# 新增与相关测试
/c/ProgramData/miniforge3/python -m pytest tests/test_planning_latent.py tests/test_planning.py tests/test_model.py -q
# 结果：22 passed, 1 skipped（含新增 8 个测试全过）

# 全量测试
/c/ProgramData/miniforge3/python -m pytest tests -q --tb=no
# 结果：70 passed, 7 failed, 1 skipped
```

全量测试的 7 个失败均为**既有环境路径问题**，与本次改动无关：
`tests/test_bench.py`（2 个）与 `tests/test_hjepa.py`（5 个）硬编码了 Linux 绝对路径
`/home/hatch/workspace/tinyjepa/tiny_jepa/checkpoints/orby_v1.npz` / `orby_hier_v1_slow.npz`，在 Windows 工作区不存在；未修改这些测试。

## 7. 隔离与一致性验证

- `consistency_with_sadl_compare`：30 个匹配的 arm-seed 运行中，`legacy_greedy` 逐 episode pellets 与
  `experiments/sadl_compare/results.json` 完全一致（`max_abs_per_episode_diff = 0.0`，`all_equal = true`）；
  greedy 均值 `6.3208 / 5.9708 / 6.2708` 与 sadl_compare 既有 10-seed 结果一致。
- `experiments/sadl_compare/` 的配置、结果、报告文件未被本任务修改。
- 未创建 commit，未推送。

## 8. 边界

- 结论仅适用于默认架构、600 训练步的 TinyJEPA 与上述 3 个训练方案；不排除更长训练/更强动作条件化后 latent 规划有效。
- `latent_value_cem` 的 V 离线训练使用了训练集 proximity 标签（仅训练数据）；规划决策阶段只输入 latent，不接触坐标/标签/perception head/`ACTION_DELTAS`。`latent_reward_cem` 使用模型自身 reward head，不额外使用标签。
- `legacy_greedy` 被明确标注为 `uses_forbidden_shortcuts: true`，只用于量化旧基线的作弊优势，不能算作潜空间规划基线。
- 当前失败定位在学习到的表示/predictor 动力学缺少动作可辨识性；规划器实现本身在合成可辨识潜空间上通过了单元测试。若要让潜空间规划成立，下一步应优先让 predictor 对动作敏感（例如增加动作条件化/前向-逆向预测目标、增加探索数据或延长训练），再用同一评测脚本复测。
