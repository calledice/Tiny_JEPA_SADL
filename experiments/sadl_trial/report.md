# SADL 试用条件核对与最小 10-seed 对照报告

## 1. 结论（先给判定）

**预注册标准：FAIL（未通过）。结论：需调整 SADL 接入位置；当前 Tiny-JEPA 在“编码器 + predictor 表示层”这一接入位置下不适合继续用补 seed 的方式验证 SADL 下游效果。**

判定依据（10 个固定 seed，0–9）：

1. **一步预测主指标 `pred_norm_mse = pred_mse / copy_latent_mse`（越低越好）**：
   baseline `1.1119 ± 0.0473`，SADL `1.1635 ± 0.0417`；逐 seed 配对
   **0/10 改善、10/10 变差**，平均改进量（baseline − SADL）`-0.0517`，
   精确单侧 sign-flip 检验 `p = 1.0`；不满足预注册稳定改善标准。
   原始 `pred_mse` 虽从 `0.2617 ± 0.0274` 降到 `0.2187 ± 0.0206`
   （10/10 下降），但同时 `copy_latent_mse` 从 `0.2363 ± 0.0318` 降到
   `0.1884 ± 0.0205`，归一化后 predictor 相对“复制当前 latent”反而更差
   （基线/ SADL 均 > 1，即 predictor 未优于复制基线）；原始 MSE 受 SIGReg
   尺度效应影响，按预注册仅作诊断、不作为通过指标。
2. **真正的潜空间规划主指标 `latent_value_cem` pellets/episode（越高越好）**：
   baseline `0.3958 ± 0.1062`，SADL `0.4333 ± 0.1834`；逐 seed 配对
   **6/10 改善、4/10 变差**，平均改进量 `+0.0375`，精确单侧 sign-flip
   检验 `p = 0.33496`；不满足稳定改善标准（要求 ≥8/10 改善、均值 >0、
   p<0.05）。并且 SADL 均值 `0.4333` 低于预注册有效性下限 `0.75`
   （固定随机参考 0.375 的 2 倍），规划仍接近随机水平。
3. **表示/容量诊断确有改善，但不构成通过**：encoder Z 有效秩
   `2.4021 → 2.7547`，predictor Z 有效秩 `2.3513 → 2.7254`，H 有效秩
   `3.5463 → 4.3296`，H_pred 有效秩 `2.8809 → 4.0342`；SADL bridge 在评测时
   激活比例 encoder/predictor 均为 80%，训练中 encoder bridge 激活均值
   94.8%、predictor bridge 100%。然而下一 latent 残差方差中动作可解释比例
   仅 `0.98% → 0.87%`（未改善），predictor 动作/状态方差比仍仅
   `0.63% → 0.88%`（仍 <1%）。这符合“只有有效秩/容量提升”的停止条件；
   按任务约束不再追加 seed。

## 2. 冻结的接入基线（未提交）

- 冻结时间：2026-12-28，位于任何本轮代码改动之前。
- 位置：`experiments/sadl_trial/baseline_freeze/`
  - `manifest.json`：Git HEAD `612b2afa28bc1e05c95ec078f7a4f30fb5fad303`、95 个非
    `__pycache__` 文件 sha256/字节数；
  - `tracked.patch`：接入基线工作树相对 HEAD 的 21,968 字节 diff；
  - `workspace_snapshot.tar.gz`：95 个 tracked+untracked 文件完整快照（含历史实验产物）；
  - `git_status.txt`、`RESTORE.md`：恢复说明与历史结果哈希。
- 历史结果只读保护：
  - `experiments/sadl_compare/results.json` sha256
    `342d6273d925f158e62d4b6cc4dfa786f00629c16bb27559535fcc043c34096d`（运行前后一致）
  - `experiments/latent_planning/results.json` sha256
    `915c4b7d7abb5998fc7351bc8462f2067a4f7bafd21535b71409ac1eb74774e1`（运行前后一致）
- 未 commit、未 push；当前分支 `feature/sadl`。

## 3. SADL 试用条件逐项核对表

区分：论文公式（SADL paper v2 Eq.10/Table 7）、项目代码事实、本轮实验事实。

| 条件 | 接入前状态（代码事实） | 是否 SADL 产生下游效果的必要条件 | 本轮处理与证据 |
|---|---|---|---|
| 编码器 H/Z 拆分 | **已有**：`TinyJEPA.encode_with_hidden[_batch]` 显式返回 H（post-ReLU 64 维）与 Z（32 维）；`MLP.forward_with_hidden`/`backward_from_sites`；默认 `encode` 与 legacy 位一致 | 是（SADL 定义在 H→Z 串行通道上） | 保留；`tests/test_sadl.py` 校验 H/Z 位一致、checkpoint 无新增状态 |
| 需求正则器 SIGReg | **已有**：`SIGReg` 定义于 `tiny_jepa/sigreg.py`；训练中作为 `sigreg_weight * D(Z)` 写入 encoder；SADL 内部 `q_reg` 使用同一 SIGReg 投影 | 是（论文 Eq.10 `λ_D D(Z)`；SADL 的必要 demand regularizer） | 预注册固定 SADL arm `sigreg_weight=0.03`（λ_D=0.03），不另设 SIGReg-only arm；所有 arm 共用 `m=128, seed=0` |
| SADL 单侧梯度 H←sg(Z) | **已有**：`SADLRegularizer.loss_and_grad(h,z)` 只返回 `grad_h`，Z detach；`backward_from_sites(grad_z, grad_h)` 把 H 梯度写入低层、不污染输出投影梯度；有限差分测试通过 | 是（论文 Eq.10 `λ_S S(H, sg(Z))`） | 保留 encoder 侧并接入 predictor 侧；`tests/test_sadl.py` 已有单侧梯度与有限差分校验 |
| predictor 动作条件化 | 架构**已有** `[z(32)+one_hot(a)(5)]→64→32` 输入；但**缺失** H_pred/Z_pred 显式站点接口与几何梯度；历史 10-seed 证据：动作仅解释 ~0.86–0.98% 下一 latent 残差方差 | 是（一步预测与 imagined rollout 的必经通道） | 新增 `predict_batch`/`predict_with_hidden_batch` 接口与可选 SIGReg/SADL 几何梯度（`pred_sigreg_weight`/`pred_sadl_weight`，默认 0、无新参数）；本 trial 两组都开启/关闭对比，SADL arm 使用与 encoder 相同超参 |
| `imagine` / rollout | 单样本 `TinyJEPA.imagine` 已有；评估侧 `planning_latent.imagine_batch` 已有；训练 rollout 是已有 opt-in（`rollout_steps=0` 默认），但**缺** H/几何梯度接口 | 是（规划依赖多步 imagined futures） | 新增模型级 `TinyJEPA.imagine_batch`（支持 `(D,)`/`(K,D)` 与返回 H 轨迹）；`_rollout_branch` 接入可选同款几何梯度；trial 两组保持 `rollout_steps=0` 避免引入非 SADL 混淆；位一致与接口测试通过 |
| 潜空间规划接口与几何梯度 | **接口已有**：`planning_latent.plan_latent_cem`、严格视图只暴露 encode+predictor（规划动作选择禁用 `ACTION_DELTAS`/感知头/坐标/真实运动学）、`LatentValue`；**几何梯度缺失**：规划器本身梯度无关，几何梯度只能经训练注入 | 接口是必要条件；梯度必须经训练位置进入 | 不改规划器接口（避免新增捷径/参数）；新增 predictor 几何梯度使梯度进入规划器使用的动力学；`tests/test_planning_latent.py` 的捷径源码扫描与 guard 测试保持通过 |
| 评测协议 | **已有**两套独立协议：`sadl_compare` 表示健康+原始 pred MSE+greedy；`latent_planning` 无捷径计划成功率但未与 SADL 做预注册配对判定 | 是（需要无捷径规划+一步预测配对检验） | 新建独立 `examples/sadl_trial_compare.py`，复用 `latent_planning_eval.py` 的 `build_latent_value`/`latent_geometry_diagnostics`/`evaluate_policy`/`_PlanningModelView`/`_decision_seed`，输出仅写 `experiments/sadl_trial/` |

## 4. 本轮改动（仅接口/几何梯度；无新增可训练参数；默认路径不变）

改动文件：

1. `tiny_jepa/model.py`
   - 新增 `TinyJEPA.predict_batch(z, actions)`（支持单样本/批量，校验维度与动作范围）。
   - 新增 `TinyJEPA.predict_with_hidden_batch(z, actions)`，返回 `(H_pred, Z_pred)`；前向与
     `nets["pred"].forward` 完全相同。
   - 新增 `TinyJEPA.imagine_batch(z0, action_seqs, return_hidden=False)`；与
     `TinyJEPA.imagine`、`planning_latent.imagine_batch` 数值一致。
   - 未修改 `encode`/`imagine`/`plan` 与 checkpoint 存取逻辑。
2. `tiny_jepa/train.py`
   - `_Trainer.__init__`、`_run_training`、`train_on_env`、`train_on_data` 新增可选参数
     `pred_sigreg_weight=0.0`、`pred_sadl_weight=0.0`。
   - `step` 在 predictor 分支可选走 `forward_with_hidden` + `backward_from_sites`，将
     `pred_sigreg_weight * SIGReg(Z_pred)` 与
     `pred_sadl_weight * SADL_supply(H_pred, sg(Z_pred))` 的梯度写入 predictor 的
     H/Z 站点；`SADLRegularizer` 与 `SIGReg` 复用同一套参数，不新增任何 MLP/Adam 参数；
     `rollout_steps > 0` 时 `_rollout_branch` 对每个 imagined step 应用同款可选几何梯度。
   - 默认 `0.0` 时仍走原 `pred.forward`/`pred.backward`，stats 键顺序保持
     `["step","loss","pred","rew","dec","var","pel","agt","sig","roll"]`。
   - 新增诊断日志键仅在启用 predictor 几何时追加（`pred_sig`、`pred_sadl`、
     `pred_bridge_active` 等）；encoder SADL 原有日志不变。
3. `tests/test_sadl_trial.py`（新增，9 个测试）：
   - `predict_batch`/`predict_with_hidden_batch` 与 `pred.forward` 位一致及 H 定义校验；
   - `imagine_batch` 与 `TinyJEPA.imagine`、规划器 `imagine_batch` 对齐及输入校验；
   - checkpoint 键集合与参数总数不变（等于冻结 checkpoint 参数总数）；
   - 默认训练 stats 键顺序、确定性、显式 0 权重路径一致；encoder-SADL 关闭 pred 几何时无 `pred_*` 键；
   - predictor 几何梯度运行有限、改变 predictor 权重但不增参数；rollout 几何分支同样有限。
4. `examples/sadl_trial_compare.py`（新增）：唯一一组 baseline vs SADL 10-seed 预注册对照。
5. `experiments/sadl_trial/preregistration.md`、`results.json`、`report.md`（新增）与
   `baseline_freeze/`（冻结基线）。

默认路径位一致性验证（运行前用冻结快照解包到临时目录、同数据同种子各跑 6 步，完成后删除临时目录）：

- `baseline`：history 相等 `True`，参数逐位相等 `True`，`max_param_diff = 0.0`；
- `encoder_sadl`（仅 encoder SIGReg+SADL）：history 相等 `True`，参数逐位相等 `True`，`max_param_diff = 0.0`；
- `rollout`（rollout_steps=2 + encoder SIGReg+SADL）：history 相等 `True`，参数逐位相等 `True`，`max_param_diff = 0.0`。

## 5. 预注册配置与协议（运行前写入）

见 `experiments/sadl_trial/preregistration.md`。摘要：

- seeds：`0,1,2,3,4,5,6,7,8,9`（固定 10 个，未追加）。
- 数据：`collect_episodes(64,32,seed=12345)` 训练；
  `collect_episodes(16,32,seed=54321)` held-out。
- 训练：`train_on_data`，`steps=600, batch=128, lr=3e-4, log_every=0, sigreg_m=128`；
  两组均 `rollout_steps=0`。
- `baseline`：`{}`（原版默认）。
- `sadl`（唯一 SADL arm，SIGReg 为其必要 demand regularizer，不设第三 arm）：
  ```python
  {
    "sigreg_weight": 0.03, "sadl_weight": 0.01,
    "sadl_ridge": 1e-3, "sadl_snr": 9.0,
    "sadl_demand_alpha": 0.5, "sadl_eps": 1e-6,
    "pred_sigreg_weight": 0.03, "pred_sadl_weight": 0.01
  }
  ```
- 规划：`latent_value_cem`，严格视图仅 `encode + nets["pred"]`，
  `horizon=4, n_samples=64, n_elite=16, n_iters=3, value_score_mode="sum", gamma=1.0`；
  `LatentValue(hidden=64)` 仅用训练数据 2112 真实 latent + 4000 imagined latent（rollout 1..5）
  拟合 1500 步；评估 24 episodes × 64 steps，`plan_seed=9000`，
  种子公式 `(9000*100003 + ep*1009 + step) % (2^31-1)`；无 `ACTION_DELTAS`、
  `perceive_pellet`、`perceive_agent`、坐标或真实运动学捷径。
- 一步预测：held-out 固定 1024 transitions（`pred_seed=777`）；
  主指标 `pred_norm_mse = pred_mse_1step / copy_latent_mse_1step`。
- 预定通过标准：主指标稳定改善 = 严格改善 seed ≥8/10、配对均值正向、精确单侧
  sign-flip 置换 p<0.05；规划主指标另需 SADL 均值 ≥0.75 pellets/ep（随机参考 0.375 的 2 倍）；
  两个主指标任一通过即总 PASS，否则 FAIL。表示健康指标仅诊断，不作通过标准。

## 6. 10-seed 配对结果

汇总（均值 ± 样本标准差，n=10）：

| 指标 | Baseline | SADL | 配对判定 |
|---|---:|---:|---|
| **一步预测主指标 `pred_norm_mse`（↓）** | 1.1119 ± 0.0473 | 1.1635 ± 0.0417 | 0/10 改善，10/10 变差；均值改进 −0.0517；p=1.0；**不通过** |
| **潜空间规划主指标 `latent_value_cem` pellets/ep（↑）** | 0.3958 ± 0.1062 | 0.4333 ± 0.1834 | 6/10 改善，4/10 变差；均值改进 +0.0375；p=0.33496；均值 0.4333 < 0.75 下限；**不通过** |
| 诊断：原始 `pred_mse_1step` | 0.2617 ± 0.0274 | 0.2187 ± 0.0206 | 原始值下降（10/10），但受尺度影响，非门控 |
| 诊断：`copy_latent_mse_1step` | 0.2363 ± 0.0318 | 0.1884 ± 0.0205 | 同步下降，解释原始 MSE 下降 |
| 诊断：规划平均距离 px（↓） | 15.9001 ± 1.1228 | 15.7580 ± 1.1903 | 噪声级差异 |
| 诊断：action-explained 下一 latent 残差方差 | 0.0098 ± 0.0043 | 0.0087 ± 0.0034 | 动作信息仍 <1% |
| 诊断：predictor action/state 方差比 | 0.0063 ± 0.0021 | 0.0088 ± 0.0023 | 仍 <1% |
| 诊断：value real corr | 0.5200 ± 0.0702 | 0.5179 ± 0.0758 | 基本不变 |
| 诊断：value imag1 corr | 0.2590 ± 0.1027 | 0.2753 ± 0.1030 | 噪声级 |

逐 seed 配对（`Δpred = baseline − SADL`，正值表示 SADL 改善；`Δplan = SADL − baseline`，正值表示 SADL 改善）：

| seed | pred_norm baseline | pred_norm SADL | Δpred | pellets baseline | pellets SADL | Δplan | raw MSE b→s | copy MSE b→s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.1464 | 1.2032 | −0.0569 | 0.333 | 0.417 | +0.083 | 0.2234→0.1923 | 0.1949→0.1598 |
| 1 | 1.1737 | 1.2159 | −0.0422 | 0.542 | 0.167 | −0.375 | 0.2475→0.2232 | 0.2108→0.1836 |
| 2 | 1.0381 | 1.1000 | −0.0618 | 0.458 | 0.375 | −0.083 | 0.2766→0.2268 | 0.2665→0.2062 |
| 3 | 1.0266 | 1.0912 | −0.0646 | 0.417 | 0.542 | +0.125 | 0.2850→0.2142 | 0.2776→0.1963 |
| 4 | 1.0970 | 1.1772 | −0.0803 | 0.208 | 0.500 | +0.292 | 0.2694→0.2112 | 0.2456→0.1794 |
| 5 | 1.1551 | 1.1997 | −0.0446 | 0.417 | 0.542 | +0.125 | 0.2093→0.1818 | 0.1812→0.1515 |
| 6 | 1.1165 | 1.1618 | −0.0453 | 0.250 | 0.292 | +0.042 | 0.2954→0.2477 | 0.2646→0.2132 |
| 7 | 1.1229 | 1.1629 | −0.0401 | 0.458 | 0.333 | −0.125 | 0.2801→0.2443 | 0.2495→0.2100 |
| 8 | 1.1238 | 1.1451 | −0.0213 | 0.375 | 0.833 | +0.458 | 0.2646→0.2180 | 0.2355→0.1904 |
| 9 | 1.1185 | 1.1782 | −0.0597 | 0.500 | 0.333 | −0.167 | 0.2655→0.2280 | 0.2373→0.1935 |

表示/几何诊断（10-seed 均值）：

| 诊断 | Baseline | SADL |
|---|---:|---:|
| encoder H effective rank | 3.5463 | 4.3296 |
| encoder Z effective rank | 2.4021 | 2.7547 |
| predictor H effective rank | 2.8809 | 4.0342 |
| predictor Z effective rank | 2.3513 | 2.7254 |
| encoder Z top eigen share | 0.7124 | 0.6549 |
| encoder Z centered energy fraction | 0.6045 | 0.7243 |
| encoder bridge active（held-out 评测） | 0.1000 | 0.8000 |
| predictor bridge active（held-out 评测） | 0.2000 | 0.8000 |
| encoder q / k | 0.0406 / 0.1746 | 0.2684 / 0.2071 |
| predictor q / k | 0.0686 / 0.1482 | 0.2822 / 0.2037 |
| 训练历史 encoder bridge active 均值（seed 0） | — | 0.9483 |
| 训练历史 predictor bridge active 均值（seed 0） | — | 1.0000 |

诊断解读（严格区分公式/代码/实验）：

- 代码事实：SADL 在 encoder 与 predictor 都能激活（`active_supply` 均为 excitation；
  评测桥激活 80%），说明单侧几何梯度已真正进入两个 H→Z 通道。
- 实验事实：有效秩/容量确实提升；但 predictor 的动作条件信息没有增加——动作解释的
  下一 latent 残差方差从 0.98% 降到 0.87%，action/state 方差比虽从 0.63% 升到 0.88%
  仍 <1%；这是一步预测归一化变差与规划仍在随机附近（随机固定参考 0.375）的直接原因。
- 结论依据：按预注册，只有有效秩/容量改善、两个下游主指标都未稳定改善，属于任务
  预先写明的停止条件；不应继续追加 seed，应判定“需调整 SADL 接入位置”（当前
  Tiny-JEPA 在本接入位置下不适合 SADL 下游效果验证）。

## 7. 结果完整性与证据边界

- **预注册一致性**：`preregistration.md` 在任何 600-step trial seed 运行前写入；
  两个主指标、改善方向、≥8/10 + 均值 >0 + sign-flip p<0.05 判据、规划 0.75 下限均未在
  看到结果后修改；未追加 seed；未新增第二 SADL arm 或 SIGReg-only arm。
- **历史文件只读校验**：`experiments/sadl_compare/results.json` 与
  `experiments/latent_planning/results.json` sha256 运行前后与冻结值完全一致；
  `results.json` 内 `consistency_check.file_hashes` 均为 `unchanged: true`。
- **Baseline 复现校验**：本次 trial 的 baseline 10 个 seed 与历史
  `experiments/latent_planning/results.json` 的 baseline arm 逐 seed 对齐：
  `matched_seeds=10`，`max_abs_pred_mse_diff=0.0`，
  `max_abs_copy_mse_diff=0.0`，`max_abs_pellets_mean_diff=0.0`，
  `max_abs_per_episode_pellets_diff=0.0`，`exact_match=true`。
- **测试**：新增 `tests/test_sadl_trial.py` 9 项通过；目标相关测试
  `tests/test_sadl_trial.py tests/test_sadl.py tests/test_planning_latent.py
  tests/test_model.py tests/test_planning.py` 共 61 passed、1 skipped；
  全量 pytest 79 passed、1 skipped、7 failed，7 个失败均为改动前已存在的
  `tests/test_bench.py` 与 `tests/test_hjepa.py` 硬编码 Linux checkpoint 路径
  `/home/hatch/workspace/tinyjepa/...`（本地不存在），非本轮代码引入。
- **证据边界**：结论限定在默认纯 numpy TinyJEPA（enc 1024-128-64-32，pred 37-64-32）、
  600 步/batch 128/固定 OrbyWorld 32×32 数据与规划预算、10 seeds 的预注册设置；
  不证明 SADL 在其他架构、规模、接入位置或训练预算下无效；未验证其他 SADL 超参；
  `pred_norm_mse` 只衡量 predictor 相对 copy-latent 的误差，不等于像素级世界模型质量。
- **工作树状态**：未 commit、未 push；仅新增/修改本轮文件，历史实验结果未改。

## 8. 可复现命令

```bash
# 相关测试
/c/ProgramData/miniforge3/python -m pytest \
  tests/test_sadl_trial.py tests/test_sadl.py \
  tests/test_planning_latent.py tests/test_model.py tests/test_planning.py -q

# 唯一一组预注册 10-seed 对照
/c/ProgramData/miniforge3/python examples/sadl_trial_compare.py \
  --out experiments/sadl_trial/results.json
```

产物：`experiments/sadl_trial/preregistration.md`、`results.json`、`report.md`、
`baseline_freeze/`；新增代码：`tiny_jepa/model.py`（接口）、`tiny_jepa/train.py`
（可选 predictor/rollout 几何梯度）、`tests/test_sadl_trial.py`、
`examples/sadl_trial_compare.py`。
