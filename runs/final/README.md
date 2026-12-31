# 最终运行证据

本目录保存 5-seed 最终实验的轻量逐 seed 结果，供报告表格、主要图表和结论回溯。

## 已提交内容

| 运行类型 | 数量 | 每 run 文件 | 用途 |
|---|---:|---|---|
| World model | 20 | `metrics.json`、`analysis.json`、`history.json` | 训练指标、留出布局评估与线性探针、训练历史 |
| PPO | 45 | `metrics.json`、`posthoc_eval.json`、`history.json` | 配置与训练终值、留出布局 post-hoc 评测、训练历史 |

共 65 个最终运行、195 个 JSON 文件。目录名与 [README](../../README.md) 中的变体口径一致：

- World model：`wm_{std,stress}_{nosadl,sadl}_s{0..4}`
- PPO：`ppo_{scratch,frozen_std_nosadl,frozen_std_sadl,frozen_stress_nosadl,frozen_stress_sadl,ft_std_nosadl,ft_std_sadl,ft_stress_nosadl,ft_stress_sadl}_s{0..4}`

## 汇总文件

- `results_summary.json`：脚本生成的 mean ± SD、样本量与同 seed 配对差值。
- `results_tables.md`：表格版结果，供报告引用。

## 不纳入 Git 的原始产物

原始离线数据 `data/*.npz`、模型 checkpoint `*.pt`、完整训练日志与其余 pilot / 调参运行保留在原始实验目录。它们体积较大，不随分支提交；本目录的逐 seed JSON 足以重算汇总表、主要分析图和训练曲线，但重新生成 demo 仍需要对应 PPO checkpoint。

## 重算方法

```bash
python src/summarize.py
python src/plot_results.py
```

`summarize.py` 会读取本目录的逐 seed 文件并重建 `results_summary.json` 和 `results_tables.md`。
