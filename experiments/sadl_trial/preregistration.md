# SADL 试用条件核对与最小对照预注册

预注册时间：2026-12-28（在运行任何 600-step OrbyWorld trial seed 之前写入）。
基线冻结目录：`experiments/sadl_trial/baseline_freeze/`（含 `manifest.json`、`tracked.patch`、`workspace_snapshot.tar.gz`、`RESTORE.md`；未提交）。

## 1. 冻结基线

- Git HEAD：`612b2afa28bc1e05c95ec078f7a4f30fb5fad303`（分支 `feature/sadl`，工作树改动未提交）。
- 冻结快照为改造前的全部 95 个非 `__pycache__` 文件；历史结果只读：
  - `experiments/sadl_compare/results.json` sha256 `342d6273d925f158e62d4b6cc4dfa786f00629c16bb27559535fcc043c34096d`
  - `experiments/latent_planning/results.json` sha256 `915c4b7d7abb5998fc7351bc8462f2067a4f7bafd21535b71409ac1eb74774e1`
- 本轮改造后的默认路径须与冻结基线逐位一致（toy 数据 6 步 baseline / encoder-SADL / rollout 三种配置历史与参数均为 `max_param_diff = 0.0`）。

## 2. 本轮改造范围（不新增可训练参数，不改默认路径）

1. `TinyJEPA.predict_batch(z, actions)`：批量一步预测接口。
2. `TinyJEPA.predict_with_hidden_batch(z, actions)`：显式返回 predictor 的
   `H_pred`（最后一层隐藏 ReLU 激活，64 维）与 `Z_pred`（32 维输出），前向与
   `predict_batch` 完全一致。
3. `TinyJEPA.imagine_batch(z0, action_seqs, return_hidden=False)`：批量潜空间 rollout
   接口（支持 `(D,)`/`(K,D)` 初始状态，可同时返回每步 `H_pred`）；与现有
   `TinyJEPA.imagine` 和 `tiny_jepa.planning_latent.imagine_batch` 数值一致。
4. `train_on_data` / `train_on_env` / `_Trainer` 新增可选参数
   `pred_sigreg_weight=0.0`、`pred_sadl_weight=0.0`：将现有 SIGReg / SADL
   几何梯度接到 predictor 的 `H_pred -> Z_pred` 通道（`rollout_steps > 0` 时也作用到
   每个 imagined step）。复用同一 `SIGReg` 与 SADL 超参，不增加任何参数；
   默认 `0.0` 时仍走原 `pred.forward` / `pred.backward`，stats 键顺序不变。
5. `tiny_jepa/planning_latent.py` 的无捷径 CEM 规划器接口保持不变（只接收编码帧与
   latent predictor/value head；无 `ACTION_DELTAS`、`perceive_pellet`、
   `perceive_agent`、坐标或真实运动学捷径）。几何梯度通过 predictor 训练位置
   进入规划器使用的动力学，不给规划器增加参数。

## 3. 审计结论：SADL 最小必要组成

| 条件 | 接入前状态 | 是否必要 | 本轮处理 |
|---|---|---|---|
| 编码器 H/Z 拆分 | 已有 | 必要条件 | 保留 |
| 需求正则器 SIGReg on encoder Z | 已有 | SADL 必要 demand regularizer（论文 Eq.10 `λ_D D(Z)`） | SADL arm 固定 `sigreg_weight=0.03`（λ_D=0.03） |
| SADL 单侧梯度 H←sg(Z) | 已有（仅 encoder） | 必要条件 | 保留 encoder 侧 |
| predictor 动作条件化 | 架构已有（`[z,a]` 输入），但无 H/Z 站点接口与几何梯度 | 是（下游预测/规划必经通道） | 新增 H/Z 批量接口与可选 SIGReg/SADL 几何梯度（无新参数、默认关闭） |
| `imagine` / rollout | 已有单样本 `imagine` 与评估侧 `imagine_batch`；训练 rollout 为 opt-in，缺 H 站点与几何梯度 | 是（规划依赖 imagined futures） | 新增模型级 `imagine_batch`；rollout 分支接入可选几何梯度；trial 两组都保持 `rollout_steps=0`，避免引入非 SADL 混淆 |
| 潜空间规划接口与几何梯度 | `plan_latent_cem`/严格视图/离线 `LatentValue` 已有；规划器本身梯度无关 | 接口必要；几何梯度只能经训练注入 | 复用无捷径协议；不新增参数；几何梯度经 encoder+predictor 训练位置注入 |
| 评测协议 | 已有独立脚本（10-seed sadl_compare 与 latent_planning），但缺少统一预注册 trial | 是（需无捷径潜空间规划+一步预测配对检验） | 本预注册 + `examples/sadl_trial_compare.py` + `experiments/sadl_trial/` 独立输出 |

## 4. 最小对照配置（仅一组，两组 arm）

固定 seeds `0,1,2,3,4,5,6,7,8,9`，共 10 seeds，不追加。

- `baseline`：`{}`（train_on_data 原版默认配置）。
- `sadl`（原版 + SADL 最小必要组成）：
  ```python
  {
    "sigreg_weight": 0.03,        # λ_D encoder
    "sadl_weight": 0.01,          # λ_S encoder H<-sg(Z)
    "sadl_ridge": 1e-3,
    "sadl_snr": 9.0,
    "sadl_demand_alpha": 0.5,
    "sadl_eps": 1e-6,
    "pred_sigreg_weight": 0.03,   # λ_D predictor Z_pred
    "pred_sadl_weight": 0.01,     # λ_S predictor H_pred<-sg(Z_pred)
  }
  ```
  说明：这是预注册的唯一 SADL arm；SIGReg 是 SADL 的必要 demand regularizer，
  不另设 SIGReg-only arm。predictor 几何梯度复用同一组 `sadl_ridge/snr/alpha/eps`
  和同一 SIGReg 投影（`m=128, seed=0`）。`rollout_steps=0`（两组相同）；
  `lr=3e-4, batch=128, steps=600, log_every=0`。
- 数据：`collect_episodes(64, 32, seed=12345)` 训练；
  `collect_episodes(16, 32, seed=54321)` held-out（与既有协议完全一致）。

## 5. 预注册评测协议与指标

沿用 `examples/latent_planning_eval.py` 的已建无捷径协议，复用其
`build_latent_value`、`latent_geometry_diagnostics`、`evaluate_policy`、
`_PlanningModelView` 与 `_decision_seed`，预算与随机种子固定：

- 规划：`latent_value_cem`，严格视图只暴露 `encode` + `nets["pred"]`；
  `plan_latent_cem(value_head=V, horizon=4, n_samples=64, n_elite=16,
  n_iters=3, value_score_mode="sum", gamma=1.0)`；决策种子
  `(9000*100003 + ep*1009 + step) % (2^31-1)`；评估 24 episodes × 64 steps
  （`OrbyWorld(seed=9000+i)`，动作预算 1536 步，每次决策 64×3 候选序列）。
- `V`：`LatentValue(hidden=64)` 在**仅训练数据**的 2112 个真实 latent 与 4000 次
  采样 imagined latent（rollout 1..5，seed=5）上拟合 1500 步、batch=128、
  lr=1e-3、seed=0；标签仅来自训练数据的 `exp(-||pellet-agent||²/(2*8²))`。
  规划动作选择阶段只接收当前帧、`V` 与 predictor，不得访问坐标/感知头/环境状态。
- 一步预测：held-out 固定 1024 个 transition（`pred_seed=777`）。
  - **主指标** `pred_norm_mse = pred_mse_1step / copy_latent_mse_1step`（越小越好；
    尺度无关，分母是“直接复制当前 latent”的 MSE；`pred_mse` 与 `copy_mse` 随
    encoder 尺度变化，因此原始 `pred_mse` 仅作诊断，不作通过指标）。
  - 诊断：`pred_mse_1step`、`copy_latent_mse_1step`、value 相关、
    action variance ratio 等。
- 规划**主指标**：`latent_value_cem` 的 `pellets_per_episode`（越大越好）。
  `mean_distance_px` 作诊断；无捷径规划器在同一轨迹上同时记录。

## 6. 预注册通过标准（不得事后改指标）

对每个主指标，定义逐 seed 定向改进量：

- 预测：`δ_s = baseline_s − sadl_s`（正值 = SADL 改善，`pred_norm_mse` 更低）。
- 规划：`δ_s = sadl_s − baseline_s`（正值 = SADL 改善，`pellets_per_episode` 更高）。

“在 10 个 seed 上稳定改善”定义为同时满足：

1. 严格改善 seed 数 `count(δ_s > 0) >= 8`（10 seeds 中至多 2 个反向/持平）；
2. 配对均值 `mean(δ) > 0`；
3. 精确单侧配对 sign-flip 置换检验 `p < 0.05`（枚举全部 2^10 个符号翻转，
   `p = #{mean(s⊙δ) >= mean(δ)} / 1024`）。

规划指标另加预注册有效性下限：SADL arm 的 `latent_value_cem` 均值必须
`>= 0.75 pellets/episode`（即已建协议固定随机参考 0.375 的 2 倍），否则即使
统计上略优于 baseline，也不判为“真正的潜空间规划成功率”通过；此下限在运行前
写死，不作为事后追加条件。

**总判定**：`一步预测主指标` **或** `真正的潜空间规划主指标` 通过 → PASS；
两者均不通过 → FAIL。若 FAIL 且只有有效秩/容量等表示指标改善，禁止追加 seed，
结论必须明确写成“当前 Tiny-JEPA 不适合 SADL”或“需调整 SADL 接入位置”，并列出
依据。所有表示指标（H/Z effective rank、SADL q/k/bridge 活动、value corr 等）
只作诊断，不作为通过标准。

## 7. 结果完整性检查（运行前固定）

- 记录每组每个 seed 的原始 per-episode pellets 与预测诊断。
- 对 baseline arm 与历史 `experiments/latent_planning/results.json` 的 baseline
  runs 做只读一致性核对（同 seed 的 `pred_mse_1step`、`copy_latent_mse_1step`、
  `latent_value_cem` pellets 应一致），验证默认路径未变且未污染历史目录。
- 结果输出只写 `experiments/sadl_trial/`，不修改 `experiments/sadl_compare/`
  或 `experiments/latent_planning/` 的任何文件；不 commit、不 push。
