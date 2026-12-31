# Snake CNN Action-Conditioned JEPA 完整预算实验协议（探索性）

状态：2026-12-30 撰写。**非预注册**探索性完整预算实验；目的：替代 200 步 ×
batch 32 的缩减预算预实验，确认 CNN 架构在完整样本预算下真正训练收敛，并给出
3 臂 × 3 种子的描述性对照。

## 1. 固定配置

- 数据：沿用 frozen Stage 1 数据配置
  （`train_episodes=128, train_ep_len=32, seed=12345, greedy_prob=0.8,
  grid=8, n_apples=5`；held-out 32 episodes × 32 steps，`seed=54321`）。
- 每条训练样本总预算：与 Stage 1 的 `600 steps × batch 128 = 76,800`
  样本相同。为改善优化步数，采用 `batch=64, steps=1200`（总样本仍 76,800，
  优化步数 2 倍）；实测同一 seed 下收敛优于 `batch=128, steps=600`。
- 优化与损失：`lr=1e-3`，线性 warmup `120` 步，随后 cosine 衰减到 5%；
  `reward_weight=2.0, dec_weight=0.25, variance_weight=1.0,
  rollout_steps=0, pred_residual=True, pred_target="ema",
  architecture="cnn", encoder_dim=128, action_dim=32, pred_hidden=256,
  jepa_loss="mse", done_weight=0.5`。单线程 BLAS。
- 臂（3 个，均为 CNN 架构）：
  - `cnn_baseline`：CNN 默认损失（JEPA MSE + reward/dec/pellet/agenth + done BCE）
  - `cnn_sigreg`：+ `sigreg_weight=0.03`
  - `cnn_sigreg_sadl`：+ `sigreg_weight=0.03` + SADL（`sadl_weight=0.01,
    sadl_ridge=1e-3, sadl_snr=9.0, sadl_demand_alpha=0.5, sadl_eps=1e-6`）
- 种子：`601, 602, 603`（3 个全新 seed；预算/学习率诊断仅使用 seed 501，
  不进入本批结果）。

## 2. 评估口径（沿用 frozen Stage 1 / pilot）

- 表示几何与 SADL 桥诊断：held-out 访问态上的 H/Z 有效秩、top eigen share、
  centered energy、q/k/q_exc/k_exc/k_tr/bridge_active/sadl_gap/sadl_loss。
- 预测：held-out valid 转移按 `pred_seed=777` 抽 1024 个；
  `pred_mse_1step ↓`、`copy_latent_mse_1step ↓`、`pred_norm_mse ↓`；
  辅助头 `pellet_err_px ↓`、`agent_err_px ↓`、`reward_mse ↓`、`reward_corr ↑`；
  done 头 `done_bce ↓`、`done_balanced_acc ↑`、`done_recall ↑`。
- 探针：ridge `lambda=1e-2`，H/Z 分别报告 7 个目标 R² ↑。
- 规划（描述性）：LatentValue + CEM（horizon=4, samples=64, elite=16,
  iters=3），24 局固定种子 9000..9023，对照 random 与特权 greedy。
- 训练过程：损失、预测损失、桥激活比例、q/k 等。

## 3. 阶段报告与判定边界

1. **接入**：9 次运行均完成，非有限数值为 0。
2. **是否训好（CNN 收敛证据）**：报告 held-out `pred_norm_mse` 是否 < 1
   （预测器优于 copy z_t 基线）、done 平衡准确率、探针 R²、规划相对 random
   参考；同时给出训练历史与诊断学习曲线。
3. **对照（描述性）**：同 seed 配对差值（arm a − arm b），不做显著性判定，
   不把表示健康改善冒充下游任务收益。

## 4. 诊断披露

正式批之前用 seed 501 做过完整预算学习率诊断（不属于本批）：
`batch=128, steps=600, lr=3e-4 constant` 欠佳；`lr=1e-3, warmup=60,
cosine` 在 step 600 达到 `pred_norm_mse=0.6685`、`done_balanced_acc=0.6875`；
`batch=64, steps=1200, lr=1e-3, warmup=120, cosine` 在 step 1200 达到
`pred_norm_mse=0.5506`、`done_balanced_acc=0.7482`、EMA 在线差 MSE 0.0016。
因此正式批采用 `batch=64, steps=1200` 配方；诊断结果保存在
`diag_lr1e-3_cos.json`、`diag_b64_1200.json`（seed 501）。

## 5. 复现命令

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
C:/ProgramData/miniforge3/python.exe examples/snake_cnn_full.py \
  --steps 1200 --batch 64 --lr 0.001 --lr-warmup 120 --lr-schedule cosine \
  --seeds 601,602,603 --jobs 9 --overwrite
```
