# 预注册筛选协议：seeds 124–126 动作偏置残差筛选（仅筛选，非正式 10-seed）

- 协议写入时间（UTC）：2026-12-28T11:51:08Z
- 阶段：筛选（screening only），**不运行正式 seeds 0–9**
- 代码基线 commit：`d77d6647cda7f45460b8789aeee1101cd6f18d90`
  （`Add opt-in action-bias residual predictor and gradient/regression tests`）
- 筛选脚本：`examples/action_bias_screen.py`
  - 本协议提交时脚本 sha256：`bcc9f3a195d280d9c76b49d335d00f90e15fd2138aef64c361372fd67f292e65`
- 测试文件：`tests/test_action_bias_screen.py`
  - 本协议提交时测试文件 sha256：`d353658c19a9330e485e6bbad1f668156dc45a944ca0a50c78cc3fe4aa000671`
- 依据：`experiments/pred_target_screen/report.md`（seeds 121–123 的 `online_stop_grad` 预测器目标筛选已核验 `NO_GO (predictor_gate_failed)`）；本轮不再微调预测目标、权重或损失函数，只验证一个结构性假设：现有 residual predictor 虽把 action one-hot 拼入 MLP，但没有显式、可低方差学习的动作残差通道 `E[a]`，导致动作效应可能被状态变化淹没。
- 本轮**只做动作偏置残差结构这一项结构改动**：唯一比较同架构 `action_bias=False`（A `no_action_bias` 基线路径）与 `action_bias=True`（B 显式动作偏置残差路径）；**不混入** SADL、action_swap、action_aux、后验目标或评分改动。

> 本协议在运行 seeds 124–126 之前写入并提交；看结果后不得修改本文件的判据、阈值、臂定义、训练/评估配置或预算上限。结果 JSON 会记录运行时本协议文件和脚本的 sha256。

## 1. 范围与非目标

- **范围**：在全新的 seeds `124,125,126` 上，两臂分别独立训练（每臂每 seed 一个模型，共 6 个基础模型；同 seed 配对）：
  - A `no_action_bias`（基线，`action_bias=False`）：保留现有 residual predictor 路径，`pred_residual=True, rollout_steps=4, pred_target="ema"`，与默认路径逐位一致；
  - B `action_bias`（候选，`action_bias=True`）：同一架构和训练配置，仅启用显式加性动作偏置表 `E`（shape `(5, latent_dim)`，本配置 `(5,32)`），预测器计算 `Δ(z,a) = MLP(z,a) + E[a]`，`z_next = z + Δ`。
- **非目标**：
  - 不微调 `online_stop_grad` 或其他预测目标、权重、损失函数；两臂均固定 `pred_target="ema"`；
  - 不引入任何 SADL 臂/权重/位点、action_swap、action_aux、reward 评分、后验目标或其他训练/评估改动；
  - 不训练新数据，不改训练/评估预算口径，不改变评分/规划协议；
  - 不运行正式 seeds 0–9（本轮只停在筛选；若筛选 GO，只给出供 @小秘 核验的正式 10-seed 预注册方案与预算）；
  - 不修改任何冻结历史结果/脚本/报告文件（**48 项** sha256 在运行前后逐一核验；其中 42 项沿用上一轮预测器目标筛选的冻结清单，再加该轮筛选自身的 6 个文件）。

## 2. 代码事实与固定口径

### 2.1 `action_bias` 语义与代码事实（commit `d77d664`）

- `tiny_jepa/nn.py::ActionBiasResidualMLP` 继承 `ResidualMLP`，在残差 MLP 的加性输出上增加可学习动作偏置表 `E`：
  - 输入宽度 `skip_dim + n_actions`；`a = x[:, skip_dim:skip_dim+n_actions]`；
  - `forward`: `MLP(x) + x[:, :skip_dim] + a @ E`；
  - `forward_residual`: 返回 `(hidden, delta = MLP_delta + a @ E, z_pred = delta + x[:, :skip_dim])`；
  - `E` 形状 `(n_actions, skip_dim)`，本配置为 `(5, 32)`，**零初始化**（`np.zeros`）；因此同 seed 初始 forward/rollout/planner 预测与 `action_bias=False` 基线逐位一致；
  - 直接动作效应明确保留：对固定 `z`，改变动作 `a` 会在输出上直接加上 `E[a]`，`Δ(z,a) = MLP(z,a) + E[a]`。
- 梯度与数值校验（`tests/test_action_bias.py`）：
  - `backward` / `backward_from_sites` 对 `E` 的梯度为 `one_hot(a)^T @ grad_delta`（覆盖式累加语义与现有层一致）；只依赖输出 `grad_delta`，不依赖 `grad_h`；
  - 单步 + rollout BPTT 合并梯度与 `pred_action_swap` 梯度合并均通过有限差分测试（本筛选不启用 action_swap）；
  - 默认 `action_bias=False` 路径与现有 `ResidualMLP` 完全一致，旧 checkpoint 兼容；`train_on_data` 默认/显式 `action_bias=False` 金哈希仍为 `3f7baa0fcee5ba4795660b1c1552c28ce19def3ff0b404fe5e1de6f452f36f81`。
- 参数与 checkpoint 键变化（精确可复现）：
  - `latent_dim=32, n_actions=5` 时，A（`pred_residual=True, action_bias=False`）参数总数 `219461`；B（同架构 `action_bias=True`）参数总数 `219621`，恰好增加 `5 × 32 = 160` 个参数；
  - A 的 predictor checkpoint 键仍为 `0.W, 0.b, 1.W, 1.b`（无 `pred.action_bias`，config 无 `action_bias` 键）；
  - B 仅多出 `pred.action_bias` 键，且 checkpoint config 增加 `"action_bias": true`；save/load 往返精确；
  - 结果 JSON 记录每模型 `param_count`、`param_count_expected` 与 `action_bias_info`（`shape`、`row_l2_norms`、`total_l2`、`max_abs`、`nonzero_rows`、`checkpoint_key_present`）；这些是参数成本/直接通道诊断记录，不另设事后阈值门。
- 该结构**不混入** SADL、action_swap、action_aux、后验目标或评分改动；两臂 `pred_target` 均为 `"ema"`，不改变原有 EMA target 机制。

### 2.2 两臂共同的固定训练配置

- `tiny_jepa.train.train_on_data`，两臂均固定：
  - `pred_residual=True`, `rollout_steps=4`, `pred_target="ema"`（两臂完全相同）；
  - `action_bias`: A=`False`，B=`True`（唯一差异）；
  - `steps=600`, `batch=128`, `lr=3e-4`（Adam 默认），`sigreg_m=128`；
  - 不启用 `sadl_weight` / `pred_sadl_weight` / `pred_sigreg_weight` / `action_aux` / `pred_action_swap` / 其他变体（均保持默认 0/False）。
- 数据（固定）：
  - 训练：`collect_episodes(64, 32, seed=12345)`；
  - held-out 诊断与规划评估：`collect_episodes(16, 32, seed=54321)`。
- 每个 seed `s∈{124,125,126}` 分别训练 A/B 两个独立模型；每个模型各训练一个价值头（见 §2.4）；同 seed 的 A/B 结果配对比较。

### 2.3 严格规划视图与权限

- 规划阶段使用 `latent_planning_eval._PlanningModelView(model, allow_reward=False)`（strict value-only）：
  - 只允许访问 `encode` 与 `nets["pred"]`；
  - 访问 `nets["reward"]`、`nets["pellet"]`、`nets["agenth"]`、`nets["dec"]`、`nets["enc"]` 等其他 head，以及模型属性 `plan`、`perceive_pellet`、`perceive_agent`、`encode_batch`、`encode_with_hidden_batch`、`agent`、`pellet`、`world`、`simulator` 均必须抛出 `PermissionError`。
- 每个训练完成的模型（含 B 的 `ActionBiasResidualMLP` 预测器包装）运行脚本内 `_strict_view_permission_check(model)`（`allow_reward=False`）自检；6/6 通过才满足 G0。

### 2.4 价值头与规划器（固定，不扫参；两臂完全一致）

- 每个基础模型用同一训练数据独立训练 `LatentValue`：
  - `build_latent_value(model, train_data, sigma=8.0, n_imagined=4000, max_rollout=5, steps=1500, batch=128, lr=1e-3, seed=0, hidden=64)`。
- 严格 CEM（`plan_latent_cem`）：
  - `value_head=value_head`, `value_score_mode="sum"`, `horizon=4`, `n_samples=64`, `n_elite=16`, `n_iters=3`, `gamma=1.0`；
  - **不使用** reward head、goal latent、pellet head 或任何环境坐标；
  - 每步决策 seed 固定为 `latent_planning_eval._decision_seed(9000, ep, step)` = `(9000 * 100003 + ep * 1009 + step) % (2**31 - 1)`。
- 规划评估：`evaluate_policy`，`24` episodes × `64` steps，`plan_seed=9000`（每 run 24×64=1536 次决策；每次决策 64×3=192 个候选 rollout）。
- 指标及方向：
  - 主指标 `pellets_per_episode ↑`（每 episode 吃 pellet 数，越大越好）；
  - 次指标 `mean_distance_px ↓`（平均到 pellet 距离，px，越小越好）；
  - 记录 `per_episode_pellets`、`mean_distance_per_episode`、`action_histogram` 原始明细。

### 2.5 诊断指标（held-out；两臂同一次评估口径）

数据：`heldout = collect_episodes(16, 32, seed=54321)`。

- **horizon 预测与动作条件诊断**（`examples/sadl_bottleneck_diag.py::horizon_diagnostics`，对 `k∈{1,2,4,8}` 全部有效 held-out 转移计算；本协议门只用 `horizon1` 与 `horizon4`）：
  - `pred_norm_mse_h ↓` = `pred_mse / (copy_mse + 1e-12)`，其中 `pred_mse` 为用真实动作 rollout k 步的预测潜变量与**在线编码器**真实未来潜变量之间的 MSE，`copy_mse` 为直接把 `z_t` 当未来潜变量的 MSE；
  - `action_swap_gap_h ↑`：保持真实后缀动作，把第一个动作替换为其余 4 个动作的 rollout MSE 与真实动作 rollout MSE 之差的平均（越大表示预测器对动作条件越敏感）；
  - `value_rollout_corr ↑`：`value_head(z_roll_k)` 与真实未来状态 nearness `exp(-d²/(2σ²))`（`σ=8.0`）的 Pearson 相关；
  - 同时记录 `pred_mse`、`copy_mse`、`value_real_future_corr ↑`、`value_copy_corr ↑`、`delta_rms_true/pred`、`delta_cosine ↑` 仅作解释。
- **在线/EMA latent 几何与塌缩诊断**（`tiny_jepa.train.latent_geometry_diagnostics`，对 held-out 全部帧 `16×33=528` 帧计算；`effective_rank` 定义同 `tiny_jepa.sadl.effective_rank`）：
  - 在线编码器内部表示 `H` 与最终输出 `Z`：`online_h_effective_rank ↑`、`online_h_top_eigen_share ↓`、`online_h_centered_energy_fraction ↑`、`online_h_rms`、`online_z_effective_rank ↑`、`online_z_top_eigen_share ↓`、`online_z_centered_energy_fraction ↑`、`online_z_rms`；
  - EMA 目标编码器 `enc_tgt` 输出 Z：`ema_z_effective_rank ↑`、`ema_z_top_eigen_share ↓`、`ema_z_centered_energy_fraction ↑`、`ema_z_rms`，以及在线-EMA 差异 `online_ema_z_mse ↓`、`online_ema_z_cosine ↑`、`online_ema_z_rms_ratio`（两臂使用各自 EMA target encoder，字段名保持不变）；
  - 预测器输出几何：在固定 1024 转移抽样（`rng=default_rng(777)`：先抽 1024 个 episode 索引、再抽 1024 个 step 索引；输入 `[enc(frame_t), one_hot(a_t)]`）上计算 `pred_z_effective_rank ↑`、`pred_z_top_eigen_share ↓`、`pred_z_centered_energy_fraction ↑`、`pred_z_rms`，同抽样真实下一步 `true_next_z_effective_rank ↑` 等；**记录但不作为门条件**（只要有限）；B 的预测器 forward 自动包含 `E[a]`。
  - `latent_geometry_diagnostics`（`examples/latent_planning_eval.py`）额外字段（`action_explained_latent_variance_fraction ↑`、`predictor_action_to_state_variance_ratio ↑`、`pred_mse_1step ↓`、`copy_latent_mse_1step`、`value_real_corr ↑`、`value_imag1_corr ↑`）记录作解释。
- 训练历史：记录每个模型的 `{step,loss,pred,rew,dec,var,pel,agt,sig,roll}` 摘要（首/末/最小等，由 `sadl_v2_compare._summarize_history` 生成），仅作诊断与有限性检查，不作额外调参依据。
- 动作偏置表诊断：记录 B 的 `action_bias_info`（`row_l2_norms`、`total_l2`、`max_abs`、`nonzero_rows`）以及两臂 `param_count`（预期 A=`219461`、B=`219621`），用于核实直接通道确实被训练并计算参数成本；**不作为 G_pred 的额外判据**。

## 3. 前置门 G0：完成度、权限、完整性与预算

- 训练/运行：
  - 每个臂各 3 个基础模型，共 **6/6** 完成，seed 顺序为 `[124,125,126]`；
  - **6/6** 价值头完成；
  - 无异常/错误、无非有限值（训练历史摘要、几何诊断、horizon 诊断、价值头 info、`action_bias_info`、以及若触发的规划主/次指标与每 episode 明细均为有限值）；
  - 若 G_pred 通过（即按协议触发规划）：**6/6** 规划 run 完成且无错误/非有限值；若 G_pred 失败：规划被协议跳过，跳过本身不导致 G0 失败，G_plan 不被评估。
- 权限：每个模型的 `_strict_view_permission_check` 均通过（6/6，A/B 均检查）。
- 完整性：运行前后核对 **48 项**冻结历史文件 sha256 全部不变；协议文件与脚本 sha256 写入结果 JSON。
- 预算：
  - 预注册墙钟上限 `max_seconds = 900` 秒（覆盖数据收集、6 个模型训练、6 个价值头、全部诊断、以及若触发的 6 次规划）；
  - 若超过上限，停止添加新 run 并标记 `budget.exceeded=true`，不挑选已完成子集；G0 失败。
- 结果 JSON 必须记录：最终 seeds、协议/脚本 sha256、git commit、完整 config、每模型参数量与 `action_bias_info`、训练/诊断/权限/价值头结果、两臂原始 run 结果与汇总、`per_episode_pellets`/`mean_distance_per_episode`/`action_histogram`、预算/成本计数、48 项历史哈希前后与决策。

## 4. 预测器前置门 G_pred（规划前；配对 A vs B）

只有 6/6 模型完成且每个 seed 的 A/B 诊断字段齐全且有限时才能通过。记每个 seed `s∈{124,125,126}` 的 A/B 值，严格比较使用数值容差 `1e-12`；下表共 20 条判据必须全部满足。

**G_pred 全部满足才通过**：

1. **完成与有限性**：6/6 模型均完成，所需 horizon/geometry 字段全部存在且有限。
2. **h1 预测误差严格下降**：3/3 seeds 满足 `pred_norm_mse_h1(B) < pred_norm_mse_h1(A) − 1e-12`，且配对均值改善 `mean_s [pred_norm_mse_h1(A) − pred_norm_mse_h1(B)] ≥ 0.05`（含 `1e-12` 容差）。
3. **h4 预测误差严格下降**：3/3 seeds 满足 `pred_norm_mse_h4(B) < pred_norm_mse_h4(A) − 1e-12`，且 `mean_s [pred_norm_mse_h4(A) − pred_norm_mse_h4(B)] ≥ 0.05`（含 `1e-12` 容差）。
4. **h1 动作条件差异**：3/3 seeds 满足 `action_swap_gap_h1(B) > action_swap_gap_h1(A) + 1e-12`，且 `mean_s action_swap_gap_h1(B) ≥ 0.02`（含 `1e-12` 容差）。
5. **h4 动作条件差异**：3/3 seeds 满足 `action_swap_gap_h4(B) > action_swap_gap_h4(A) + 1e-12`（无绝对下限）。
6. **h1 value-on-rollout 相关**：3/3 seeds 满足 `value_rollout_corr_h1(B) > value_rollout_corr_h1(A) + 1e-12`，且 `mean_s value_rollout_corr_h1(B) ≥ 0.45`（含 `1e-12` 容差）。
7. **h4 value-on-rollout 相关**：3/3 seeds 满足 `value_rollout_corr_h4(B) > value_rollout_corr_h4(A) + 1e-12`，且 `mean_s value_rollout_corr_h4(B) ≥ 0.20`（含 `1e-12` 容差）。
8. **防塌缩几何下限（两臂各自 3/3）**：
   - 每个模型的 `online_z_effective_rank ≥ 1.0`、`online_h_effective_rank ≥ 1.0`、`ema_z_effective_rank ≥ 1.0`（含 `-1e-12` 容差）；
   - 每个模型的 `online_z_centered_energy_fraction ≥ 0.25`、`ema_z_centered_energy_fraction ≥ 0.25`（含 `-1e-12` 容差）。
9. **相对基线 A 的在线几何保留（逐 seed 3/3）**：对每个 seed 同时满足
   - `online_z_effective_rank(B) ≥ 0.75 × online_z_effective_rank(A)`；
   - `online_z_centered_energy_fraction(B) ≥ 0.75 × online_z_centered_energy_fraction(A)`；
   - `online_z_rms(B) ≥ 0.75 × online_z_rms(A)`（各含 `1e-12` 容差）。
   （用于防止 B 以表示塌缩/尺度崩塌换取低 MSE；此处 A 是 `action_bias=False, pred_target="ema"` 基线臂，不是另一个 target 臂。`top_eigen_share` 与 `pred_z` 有效秩记录报告但不作门。）

**硬规则**：若 G_pred 任一判据失败，**立即判定 `NO_GO`（status=`predictor_gate_failed`），不运行任何规划对照**；不调阈值、不换目标、不改权重/损失、不扩到正式 seeds 0–9。

## 5. 规划门 G_plan 与总体判定

仅当 G0 与 G_pred 通过、且 6/6 严格 value-only 规划 run 完整完成时计算；同 seed 配对：

- 记每个 seed `s∈{124,125,126}` 的 `p_A(s), p_B(s)`（`pellets_per_episode ↑`，strict value-only、同 verifier/规划配置）。
- **G_plan（全部满足才通过）**：
  1. 6/6 规划 run 完成（A/B × 3 seeds）；
  2. **逐 seed 严格改进**：3/3 seeds 满足 `p_B(s) > p_A(s) + 1e-12`；
  3. **配对均值差**：`mean_s [p_B(s) − p_A(s)] ≥ 0.25`（含 `1e-12` 容差）；
  4. **候选绝对下限**：`mean_s p_B(s) ≥ 0.75`（含 `1e-12` 容差）。
- 次指标 `mean_distance_px ↓` 与每 episode 明细、action histogram 如实报告，但不替代主判据；不做事后择优/调参。

**判定分支（严格按预声明）**：

- **筛选 `GO`**：当且仅当 `G0 ∧ G_pred ∧ G_plan` 全部通过。本轮仍只停在筛选 `GO`；**不运行正式 seeds 0–9**；按 §7 给出正式 10-seed 预注册方案与预算供 @小秘 核验。
- **筛选 `NO_GO`**：任一前置/规划门失败即 `NO_GO`：
  - **G_pred 失败**：不运行规划对照；不扩到正式 seeds 0–9；不调阈值/目标/超参；报告 3 个 seed 的配对数值与失败判据及机制，下一项动作必须独立预注册。**若本轮仍失败，停止对同一动作偏置结构的超参微调**，并基于 v1–v9 历史实验与诊断报告给出高层收口汇总，供 Kong/@小秘 决定是否收口为“接入完成但未观察到 SADL 任务收益”。
  - **G_pred 通过但 G_plan 失败**：明确报告**瓶颈已从预测器前置条件转移到规划/价值头/评分链路**（附 h1/h4 与几何通过证据、规划 pellets/distance 数值）；不扩到正式 seeds 0–9；不微调同一结构、不调规划参数或阈值；下一项动作必须独立预注册。
  - **G0/权限/完整性/预算失败**：报告失败类别与原始日志；不补跑、不挑选子集、不修改冻结文件。

## 6. 本轮不修改的 48 项冻结历史文件 sha256

- 其中 42 项为上一轮 `experiments/pred_target_screen/protocol.md` §6 所载冻结清单（36 项来自 `experiments/planner_scoring_screen/protocol.md` §8，加 `planner_scoring_screen` 自身 6 项；`HISTORICAL_HASHES` 由 `pred_target_screen.HISTORICAL_HASHES` 继承）。
- 另加上一轮预测器目标筛选自身 6 个文件（运行前后同样逐一校验）：
  - `experiments/pred_target_screen/protocol.md`: `e03332c38ac4bc375ea0fe61816133910c4db39e2e8a889c273f18c54838ac6c`
  - `examples/pred_target_screen.py`: `4cc41405c6102e2ffa5febc864f72525fc12d9243ba68e163184ea279c870fcb`
  - `experiments/pred_target_screen/screening.json`: `baeb73342387ab1fde4bec284ab4f258f09c0de25b6cc2081412bba2b1870b86`
  - `experiments/pred_target_screen/screening.log`: `a3fffc11af182493dbe73b16d799889151e448ebfb2bb4f1df3fa0f47726b27b`
  - `experiments/pred_target_screen/report.md`: `d03bedb760ef775aea8ea470846fa81b29bf7dc264a570066828f1833df3b195`
  - `tests/test_pred_target_screen.py`: `caca4b3f23b0881313c21b9853890e19c16ae41c749a2ce8fad3a3da453c9a38`

## 7. 条件式正式 10-seed 预注册方案（仅当筛选 GO 后由 @小秘 核验，不在本轮执行）

- 正式 seeds：`0,1,2,3,4,5,6,7,8,9`（10 个未用于筛选的种子；**本轮不运行**）。
- 完整流程：两臂 A `no_action_bias`（`action_bias=False`）与 B `action_bias`（`action_bias=True`）各 10 个独立基础模型（共 20 个；同 §2.2 的 600 steps、batch 128、lr 3e-4、`pred_residual=True`、`rollout_steps=4`、`pred_target="ema"`）+ 20 个价值头 + 20 次严格 value-only 规划 run（每 run 24 episodes × 64 steps，同 §2.4 配置和 strict view）。
- 正式前置条件：在正式 seeds 上同样先通过 §4 的 G_pred 全部预测器/几何判据，才允许运行正式规划。
- 正式主判据（B vs A，同 seed 配对，主指标 `pellets_per_episode ↑`）：
  - 至少 **8/10** 个 seeds 严格满足 `p_B(s) > p_A(s) + 1e-12`；
  - 精确单侧配对符号翻转检验 `p < 0.05`（2^10=1024 枚举）；
  - 配对均值差 `mean_s [p_B(s) − p_A(s)] > 0`；
  - 候选均值 `mean_s p_B(s) ≥ 0.75`。
- 正式协议/脚本在运行前单独提交并冻结 sha256；本筛选结果不能代替正式结果。
- 预算估算规则：取本次筛选实测总墙钟秒数（含数据/6 模型训练/6 价值头/全部诊断/规划），按 `10/3` 外推 10 seeds 并乘以 2 安全系数，向上取整到 300 秒的倍数且不低于 900 秒，写入正式协议 `max_seconds`；并发/串行口径在正式协议中固定。**本轮不执行正式 seeds 0–9。**

## 8. 预注册哈希（运行前最终提交）

- 协议本文件在运行前的最终 sha256 由脚本运行时写入结果 JSON 的 `protocol_sha256`。
- 筛选脚本 `examples/action_bias_screen.py` 在运行前的最终 sha256：
  `bcc9f3a195d280d9c76b49d335d00f90e15fd2138aef64c361372fd67f292e65`
  （运行时脚本再次自检并写入 `script_sha256`；运行后不得修改）。
- 测试文件 `tests/test_action_bias_screen.py` 在运行前的最终 sha256：
  `d353658c19a9330e485e6bbad1f668156dc45a944ca0a50c78cc3fe4aa000671`
  （用于校验阈值/哈希/判定分支等实现一致性；不参与实验运行）。
