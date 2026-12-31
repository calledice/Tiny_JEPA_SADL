### World model (held-out layouts, mean ± SD over 5 seeds)

| Condition | Pred MSE | Latent cos | Eff. rank h | Input cap. | SADL bridge | Rollout MSE H=10 | h action acc |
|---|---|---|---|---|---|---|---|
| standard / no SADL | 0.0757 ± 0.0041 | 0.967 ± 0.002 | 25.1 ± 0.7 | 0.030 ± 0.006 | 8.59 ± 1.30 | 0.292 ± 0.015 | 0.738 ± 0.042 |
| standard / SADL | 0.0952 ± 0.0043 | 0.953 ± 0.003 | 26.7 ± 0.8 | 0.373 ± 0.012 | 0.27 ± 0.03 | 0.407 ± 0.020 | 0.810 ± 0.038 |
| stress / no SADL | 0.1095 ± 0.0454 | 0.962 ± 0.017 | 6.5 ± 0.8 | 0.008 ± 0.002 | 13.09 ± 1.92 | 0.335 ± 0.089 | 0.971 ± 0.014 |
| stress / SADL | 0.1248 ± 0.0061 | 0.938 ± 0.008 | 9.9 ± 1.2 | 0.167 ± 0.008 | 0.87 ± 0.08 | 0.472 ± 0.032 | 0.950 ± 0.028 |

### PPO on held-out layouts (mean ± SD over 5 seeds)

| Policy | Seeds | Success (%) | Apples eaten | Steps to 50% train win |
|---|---|---|---|---|
| PPO scratch | 5 | 68.0 ± 11.0 | 3.25 ± 0.31 | 142.0k |
| Frozen WM std, no SADL | 5 | 0.0 ± 0.0 | 0.36 ± 0.05 | - |
| Frozen WM std, SADL | 5 | 0.7 ± 1.5 | 0.61 ± 0.24 | - |
| Frozen WM stress, no SADL | 5 | 0.0 ± 0.0 | 0.25 ± 0.11 | - |
| Frozen WM stress, SADL | 5 | 1.3 ± 1.8 | 0.49 ± 0.22 | - |
| Fine-tune WM std, no SADL | 5 | 76.7 ± 10.5 | 3.45 ± 0.22 | 93.4k |
| Fine-tune WM std, SADL | 5 | 57.3 ± 18.8 | 2.80 ± 0.56 | 96.3k |
| Fine-tune WM stress, no SADL | 5 | 13.3 ± 15.5 | 1.59 ± 0.60 | - |
| Fine-tune WM stress, SADL | 5 | 27.3 ± 8.0 | 1.99 ± 0.24 | - |

### Paired SADL effect on fine-tuned PPO (same seed)

- `fine_tune_standard_sadl_minus_nosadl`: -19.3 ± 19.2 percentage points (n=5; per-seed [-23.3, -20.0, 13.3, -33.3, -33.3])
- `fine_tune_stress_sadl_minus_nosadl`: +14.0 ± 16.4 percentage points (n=5; per-seed [6.7, 20.0, 20.0, -10.0, 33.3])

