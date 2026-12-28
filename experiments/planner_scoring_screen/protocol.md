# 预注册筛选协议：seeds 118–120 三臂 strict-CEM 评分筛选（仅筛选，非正式 10-seed）

- 协议写入时间（UTC）：2026-12-28T11:26:04Z
- 阶段：筛选（screening only），**不运行正式 seeds 0–9**
- 代码基线 commit：`f24394725a7743baaff3bf601093a2cb79525096`
  （`Add reward/value strict-CEM scoring arms and fix pre-action reward indexing`）
- 筛选脚本：`examples/planner_scoring_screen.py`
  - 写入本协议时的 sha256：`d44513e9b43328caf5302adbc9f3ea85a7046ca3d407f836c8b7ba1321fa846a`
- 测试文件：`tests/test_planner_scoring_screen.py`
  - 写入本协议时的 sha256：`c692965da3ba39fdb9e5b1c0c6b7fa4a89270d00621c37732b1447060e318608`
- 依据：`experiments/sadl_bottleneck_diag/report.md` §4（诊断已核验主因为预测器失效 + nearness 评分目标错位；本轮只修复评分/规划链路，不新增 SADL 臂/权重/位点）。

> 本协议在运行 seeds 118–120 之前写入并提交；看结果后不得修改本文件的判据、阈值、臂定义、β、horizon、评估口径或预算上限。结果 JSON 会记录运行时本协议文件和脚本的 sha256。

## 1. 范围与非目标

- **范围**：在全新的 held-out seeds `118,119,120` 上，配对训练 3 个相同基线模型，比较 3 个 strict-CEM 潜空间评分臂：
  - A `value_only`：沿用已有 strict V-only 目标；
  - B `reward_only`：修正 pre-action 索引后的 reward head 目标；
  - C `reward_plus_value`：reward pre-action 目标 + 固定 β=1.0 × value 目标（不扫 β）。
- **非目标**：
  - 不引入任何 SADL 臂、SADL 权重、action_swap、新训练变体或新架构；
  - 不训练新数据，不改训练/评估预算口径；
  - 不运行正式 seeds 0–9（本轮只停在筛选；若筛选 GO，只给出供 @小秘 核验的正式 10-seed 预注册方案与预算）；
  - 不修改任何冻结历史结果/脚本/报告文件（36 项 sha256 在运行前后逐一核验）。

## 2. 代码事实与评分口径（固定）

### 2.1 基础模型（与 v7 rollout 配置一致，不新增训练项）

- `tiny_jepa.train.train_on_data`，训练参数：
  - `pred_residual=True`, `rollout_steps=4`（仅此两项非默认训练改造）；
  - `steps=600`, `batch=128`, `lr=3e-4`（Adam 默认），`sigreg_m=128`；
  - 不启用 `sadl_weight` / `pred_sadl_weight` / `pred_sigreg_weight` / `action_aux` / `pred_action_swap`（均保持默认 0/False）。
- 数据（固定）：训练 `collect_episodes(64, 32, seed=12345)`；held-out 评估 `collect_episodes(16, 32, seed=54321)`。
- 每个 seed 独立训练一个基础模型（seed 118、119、120），并缓存同一个模型供 A/B/C 三臂配对使用。

### 2.2 严格规划视图与权限

- 所有评分臂均通过 `latent_planning_eval._PlanningModelView(model, allow_reward=True)`：
  - 只允许访问 `encode`、`nets["pred"]`、`nets["reward"]`；
  - 访问 `nets["pellet"]`、`nets["agenth"]`、`nets["dec"]`、`nets["enc"]` 等其他 head、模型属性（`plan`、`perceive_pellet`、`perceive_agent`、`encode_batch`、`encode_with_hidden_batch`、`agent`、`pellet`、`world`、`simulator` 等）均必须抛出 `PermissionError`；
  - `allow_reward=False` 时访问 `nets["reward"]` 也必须抛出 `PermissionError`。
- 每个模型训练后运行脚本内运行时权限自检 `_strict_view_permission_check`，3/3 通过才进入 G0。

### 2.3 预动作索引的 reward head 口径（代码事实 + 诊断结论）

- 训练代码事实（`tiny_jepa/train.py`）：reward head 输入为 `[enc.forward(to_patches(frame_t)), one_hot(a_t)]`（即 **pre-action** 潜变量 `z_t` + 动作 `a_t`），目标为 `collect_episodes` 的 shaped reward（吃 pellet=1.0，否则为裁剪后的 `0.2*(dist_before-dist_after)`，范围 ±0.2），`eat_frac=0.5`，`reward_weight=2.0`。
- 因此 strict-CEM 评分中的 reward 必须用 pre-action 索引：
  - `z_0 = encode(frame)`，`z_{t+1} = pred(z_t, a_t)`；
  - reward 项为 `R(z_t, a_t)` 对规划动作 `a_t` 逐步调用，**不得**使用旧实现错位的 `traj[:, t] = z_{t+1}`（post-action）作为 `R` 输入。
- A/B/C 评分公式（`gamma = 1.0`；`horizon = 4`；`metric="l2"`、默认 goal 参数不参与；没有 goal 距离捷径）：
  - A `value_only`：`score_A = Σ_{t=1}^{H} V(z_t)`（`value_score_mode="sum"`，与既有 strict V-only 等价）；
  - B `reward_only`：`score_B = Σ_{t=0}^{H-1} R(z_t, a_t)`（`reward_score_mode="sum"`，修正 pre-action 索引后）；
  - C `reward_plus_value`：`score_C = Σ_{t=0}^{H-1} R(z_t, a_t) + β · Σ_{t=1}^{H} V(z_t)`，固定 `β = 1.0`（`reward_value_weight=1.0`、`value_score_mode="sum"`、`reward_score_mode="sum"`）。
- 先验实现与单元测试（commit `f243947`）：`tests/test_planning_latent.py` 已覆盖 pre-action 索引、分数累加、β=0 等价 reward-only、确定性、默认旧 value/goal golden 输出不变、strict-view 权限与三臂可运行。

### 2.4 价值头与规划器（固定，不扫参）

- 每个基础模型用同一训练数据训练一个 `LatentValue`：
  - `build_latent_value(model, train_data, sigma=8.0, n_imagined=4000, max_rollout=5, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`。
- 严格 CEM（`plan_latent_cem`）：
  - `horizon=4`, `n_samples=64`, `n_elite=16`, `n_iters=3`;
  - A 臂：`value_head=value_head, value_score_mode="sum"`；
  - B 臂：`use_reward_head=True, reward_score_mode="sum"`；
  - C 臂：`value_head=value_head, use_reward_head=True, reward_value_weight=1.0, value_score_mode="sum", reward_score_mode="sum"`；
  - 每步决策 seed 固定为 `(9000 * 100003 + ep * 1009 + step) % (2**31 - 1)`（`latent_planning_eval._decision_seed(9000, ep, step)`）。
- 规划评估：`evaluate_policy`，`24` episodes × `64` steps，`plan_seed=9000`（每臂每 seed 24×64=1536 次决策；每次决策 64×3=192 个候选 rollout）。
- 指标及方向：
  - 主指标 `pellets_per_episode ↑`（每 episode 吃 pellet 数，越大越好）；
  - 次指标 `mean_distance_px ↓`（平均到 pellet 距离，px，越小越好）；
  - 记录每 episode pellets、每 episode 平均距离和 action histogram 作为原始明细。

## 3. 前置门 G_pre：reward head 在 held-out 真实转移上的信号（规划前）

在**运行任何规划对照之前**，对每个训练完成的模型在 held-out 集上检查 reward head：

- 数据：`heldout = collect_episodes(16, 32, seed=54321)`；
- 转移抽样（固定，沿用诊断/v7 的 `pred_seed=777`）：
  - `rng = np.random.default_rng(777)`；
  - `ep_idx = rng.integers(16, size=1024)`，`t_idx = rng.integers(32, size=1024)`；
  - 取 `frame_t = heldout["frames"][ep_idx, t_idx]`、`a_t = heldout["actions"][ep_idx, t_idx]`、真实目标 `y = heldout["shaped"][ep_idx, t_idx]`（n=1024 转移）。
- 预测：`z_t = model.encode_batch(frame_t)`（pre-action）；`x = [z_t, one_hot(a_t)]`；`r_hat = model.nets["reward"].forward(x)`。
- 指标及方向：
  - `corr(R_hat, shaped_reward) ↑`：Pearson 相关系数（要求 **有限且 > 0**）；
  - `AUC ↑`：以 `shaped > 0.5`（吃 pellet vs 非吃）为正类标签的秩和 ROC AUC（ties 计 0.5；要求 **有限且 > 0.5**）；
  - 同时记录 `MSE ↓`、`R² ↑`、正/负类预测均值仅作解释，不作为门条件。
- **G_pre 判据（3/3 模型都必须满足）**：
  - 3 个模型均训练完成且均有有效 precheck；
  - 每个模型 `corr` 有限且 `> 0`；
  - 每个模型 `AUC` 有限且 `> 0.5`。
- **硬规则**：若 G_pre 任一模型不通过，立即判定 `NO_GO`，**不构建价值头、不运行任何规划臂**；不得调 β/horizon/阈值或扩到正式 seeds。

## 4. 主门 G_main：配对三臂筛选判据

仅当 G0 与 G_pre 通过且 9/9 规划 run 完整完成时计算；A/B/C 在同一 seed 的同一个基础模型上配对：

- 记每个 seed `s∈{118,119,120}` 的主指标 `p_A(s), p_B(s), p_C(s)`（`pellets_per_episode ↑`）。
- **G_main（全部满足才通过）**：
  1. **逐 seed 严格改进**：3/3 seeds 满足 `p_C(s) > p_A(s)`（严格差 `> 1e-12`，防浮点噪声）；
  2. **配对均值差**：`mean_s [p_C(s) − p_A(s)] ≥ 0.25`（含 `1e-12` 数值容差）；
  3. **候选绝对下限**：`mean_s p_C(s) ≥ 0.75`（含 `1e-12` 数值容差）；
  4. **不劣于 reward-only**：`mean_s p_C(s) ≥ mean_s p_B(s)`（含 `1e-12` 数值容差）。
- B 臂逐 seed 结果与 `mean_distance_px ↓` 必须如实报告，但不替代上述主判据；不做事后择优臂或调参。

## 5. 门 G0：完成度、权限、完整性与预算

- 训练/运行：
  - 3/3 基础模型完成且 seed 顺序为 `[118, 119, 120]`；
  - 3/3 价值头完成；
  - 3 个臂 × 3 seeds = 9/9 规划 run 完成；
  - 无异常/错误、无非有限值（模型训练历史摘要、precheck、规划主/次指标与每 episode 明细均为有限值）；
  - 未触发超时/预算超限。
- 权限：每个模型的 `_strict_view_permission_check` 均通过（3/3）。
- 完整性：运行前后核对下列 36 项冻结历史文件 sha256 全部不变；协议文件与脚本 sha256 写入结果 JSON（且协议在运行前已提交）。
- 预算：
  - 预注册墙钟上限 `max_seconds = 900` 秒（覆盖数据收集、训练、precheck、价值头、9 次规划）；预期 < 120 秒；
  - 若超过上限，停止添加新 run 并标记 `budget.exceeded=true`，不挑选已完成子集；G0 失败。
- 结果 JSON 必须记录：最终 seed、协议/脚本 sha256、commit、完整 config、每模型训练/价值头/precheck/权限结果、三臂原始 run 结果与汇总、`per_episode_pellets`/`mean_distance_per_episode`/`action_histogram`、预算/成本计数、历史哈希前后与决策。

## 6. 判定与失败分支（严格按预声明，不从事后调参）

- **筛选 `GO`**：当且仅当 `G0 ∧ G_pre ∧ G_main` 全部通过。
  - 本轮仍只停在筛选 `GO`；**不运行正式 seeds 0–9**；
  - 按 §7 给出正式 10-seed 预注册方案与预算，由 @小秘 核验后再执行。
- **筛选 `NO_GO`**：任一前置/主门失败即 `NO_GO`：
  - **不扩到正式 seeds 0–9**；
  - **不调 β、horizon、阈值、采样数、臂定义**；
  - 若 G_pre 失败：不运行规划对照；在报告中给出 reward head 前置信号失败机制与下一项**独立**预注册动作（不直接改装当前筛选）；
  - 若 G_main 失败：报告 3 个 seed 的配对数值与哪条判据失败，区分候选用 reward/value 评分组合机制；下一项动作必须独立预注册、重新冻结协议，不在本轮修改。
  - 若 G0/权限/完整性/预算失败：报告失败类别与原始日志；不补跑、不挑选子集、不修改冻结文件。

## 7. 条件式正式 10-seed 预注册方案（仅当筛选 GO 后由 @小秘 核验，不在本轮执行）

- 正式 seeds：`0,1,2,3,4,5,6,7,8,9`（10 个全新未用于筛选的种子；**本轮不运行**）。
- 完整流程：10 个基础模型（同一 v7 rollout 配置，无 SADL/action_swap）+ 10 个价值头 + 30 次规划 run（A/B/C × 10 seeds 配对），每 run 24 episodes × 64 steps，同一评估口径与 strict view。
- 正式主判据（C `reward_plus_value` vs A `value_only`，同 seed 配对，主指标 `pellets_per_episode ↑`）：
  - 至少 **8/10** 个 seeds 严格满足 `p_C(s) > p_A(s)`；
  - 精确单侧配对符号翻转检验 `p < 0.05`（`exact_sign_flip_pvalue`，2^10=1024 枚举）；
  - 配对均值差 `mean_s [p_C(s) − p_A(s)] > 0`；
  - 候选均值 `mean_s p_C(s) ≥ 0.75`。
- 正式协议/脚本在运行前单独提交并冻结 sha256；本筛选的结果不能代替正式结果。
- 预算估算规则：取本次筛选实测总墙钟秒数（含数据/训练/价值头/9 次规划），按 `10/3` 比例外推 10 seeds 并乘以 2 安全系数，向上取整到 300 秒的倍数且不低于 900 秒，写入正式协议 `max_seconds`；并发/串行口径在正式协议中固定。**本轮不执行正式 seeds 0–9。**

## 8. 本轮不修改的 36 项冻结历史文件 sha256

下列哈希在运行前后均由脚本校验，必须全部保持不变：

- `examples/sadl_bottleneck_diag.py`: `10075261d6f9b69f6aed12b01d35f211749c4ceca398a2095bc25425690b91a5`
- `examples/sadl_v4_screen.py`: `ef5a7189491b3ddfd619abff2eae494f675963dbfb3ad6aa0133b33b0dd55b20`
- `examples/sadl_v5_screen.py`: `941fc77cb1dc293b881b998af23efbb7baac8a10822d2dbc29cb2b63d1bc3387`
- `examples/sadl_v6_screen.py`: `2684b7d27b38ab511e270ee44e19e9c9665cb5f0aca469f4798c2863ce2f484f`
- `examples/sadl_v7_calibrate.py`: `17922985e58c948939c2c8cfb7fa391478823633e8acb2ac66eabfa25fa5425b`
- `examples/sadl_v7_screen.py`: `70e7881ff159b16fc094fe6ba30a77ab3e6aa75159888e056ff21651c599385b`
- `experiments/latent_planning/results.json`: `915c4b7d7abb5998fc7351bc8462f2067a4f7bafd21535b71409ac1eb74774e1`
- `experiments/sadl_bottleneck_diag/diagnostics.json`: `fe22332f1a896970ec1f06d98c82ed7b38bfcb2be4cb03bb1cfa149b3f8a8a6e`
- `experiments/sadl_bottleneck_diag/diagnostics.log`: `a351d18edfddaf7ff816a24b4aa2208aeda05b7579ae84481315fb78a5ab1b14`
- `experiments/sadl_bottleneck_diag/protocol.md`: `0dd7e78b507b8c3bbfa6cf185615f0c03e09fdd0bbe42ab211b7235183218d1d`
- `experiments/sadl_bottleneck_diag/report.md`: `5608bace4699a520d438475828971440bc7e24c438a684aefdb909c286383f4d`
- `experiments/sadl_compare/results.json`: `342d6273d925f158e62d4b6cc4dfa786f00629c16bb27559535fcc043c34096d`
- `experiments/sadl_trial/results.json`: `fc167d39781b9311afc690874389dad7093b39179948588f9dbdb581eb8e0750`
- `experiments/sadl_trial_v2/results.json`: `b0b1a20e28eb9baf2311cd2fa32538cfb966fb7d88d90bd9e80f305364cbcb05`
- `experiments/sadl_trial_v3/report.md`: `c3d15273d813d327c19907acc76dd074b964e7d6836a541e6797a38d6a90fe02`
- `experiments/sadl_trial_v3/screening.json`: `f3f28a6acf0325081cda0b6845b126e9fe8b08aa4d33d011e1a216930f905d79`
- `experiments/sadl_trial_v3/screening.log`: `dd28e111bcaa68c50512c3b9557cd7147863936581cb3a24a9a63a3204928fbf`
- `experiments/sadl_trial_v3/screening_protocol.md`: `047a057f101ce496d18f3e6e4b8ab72adf2b4f2d031519241515c423c835ed0d`
- `experiments/sadl_trial_v4/report.md`: `483133754a15e22d6d31c9c7da8b89bc784766b65cfe514f70608eb9a5158437`
- `experiments/sadl_trial_v4/screening.json`: `c82666b603da06d6e38b23092f8c91a3f0f45fc6458dff363396464ca84a619e`
- `experiments/sadl_trial_v4/screening.log`: `8a69ab80a89e8e4f330acfad0dadabe46c51d2917c330c6ffcdcde2ecf021859`
- `experiments/sadl_trial_v4/screening_protocol.md`: `255b77127a9d95ef98fd9f19906a7c23daf1d12a3f038c22921a0c58b383a768`
- `experiments/sadl_trial_v5/report.md`: `094a1a74634e01f2ac9097bfb8542cb4d1f075f309cacd8ad8f57df6a67df8b8`
- `experiments/sadl_trial_v5/screening.json`: `84ee3d7e04bc6bc02534d4d1629bda442190dc3f6129ad566c956197bd2f27f4`
- `experiments/sadl_trial_v5/screening.log`: `56636d9480ec8fdbadc2008b986c727d71e7c447d955bb4f67042e8b66ac0120`
- `experiments/sadl_trial_v5/screening_protocol.md`: `ae1acf9da9c7c72063a69609dca5e6ea4f73ef514225bad6276061419569a7e6`
- `experiments/sadl_trial_v6/report.md`: `49d3db9336cc46cf9e979eb456d2c655dd372b189c6fd80571759650716f23af`
- `experiments/sadl_trial_v6/screening.json`: `4cf8c4a60d930146289fc065264bafee8dc9171d6ca5161fdf4a768ff19bd551`
- `experiments/sadl_trial_v6/screening.log`: `6d3fccf57301ca8db3c265e8fda1cc25999825c2423d0a7c2b17d45bf6aee7be`
- `experiments/sadl_trial_v6/screening_protocol.md`: `37015c71d0660a7dec27cab1e9ac0e7293bef92bd36d5dbebec5f70b4382b5ca`
- `experiments/sadl_trial_v7/gap_calibration_v6.json`: `04f2b7372e4ab298bfb2ae8f83400dcdedd552f56188bd4774ebe81218c7beae`
- `experiments/sadl_trial_v7/report.md`: `ebdef8be01adfc7951047bda9c198e874acf8941e368ebb78dd9d19df10d5d37`
- `experiments/sadl_trial_v7/screening.json`: `458e66552cef7c2292d5d2c8b17ed7d5257e5d3d023c0252d1815c358e5c2c9f`
- `experiments/sadl_trial_v7/screening.log`: `ed7248847bdde1cfac95b428f0c69fa11104f9df610793589626aa3526b92b15`
- `experiments/sadl_trial_v7/screening_protocol.md`: `b985eb8c2e509d07f3395816c1999c6823900cffe8852fe3a1996d94eb983efb`
- `tests/test_sadl_bottleneck_diag.py`: `7f397475ac7f10054b9bb9b066064dcecc3d8dc3e7508b3d0bb48b43a9bdc4a3`
