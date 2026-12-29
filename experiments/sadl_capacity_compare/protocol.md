# Pre-registered protocol: seeds 133–135 data + capacity comparison

- Status: **pre-registered before any seed-133–135 training run**.
- Written (UTC): `2026-12-29T03:13:37Z`.
- Baseline code commit (opt-in capacity implementation + tests): `dccd1eb01225ff59ac30d89ad9f35069766820a7`.
- Pre-registered file sha256:
  - `examples/sadl_capacity_compare.py`: `7f5cefea7048b2eb6efc56ff01d8b1a4caddce220b2d39d800a840d2e9fe5a2e`
  - `tests/test_sadl_capacity_compare.py`: `cadfb6e2caadcd474414b15700569606ebcf07267c78759e739fccd39727d384`
  - `experiments/sadl_capacity_compare/make_summary.py`: `9375789aa906c19f1f9e22318ac1197664fe332d8824a627728f1bc64067074f`
- This is a post-hoc, user-specified bounded 2×2 check, **not** the frozen v2
  pre-registered verdict. There is no 0.75 floor, no p-value gate and no
  per-seed-count gate. Old frozen results and hashes are unchanged.

## 1. Scope and fixed design

Kong asked to increase training data (more episodes) and moderately increase
model capacity, with a bounded comparison. Fresh seeds are **133, 134, 135**
(disjoint from formal seeds 0–9, screening 100–126, recheck 127–129 and budget
seeds 130–132). Four configs, fixed order, 3 seeds each = **12 formal runs**
in `experiments/sadl_capacity_compare/results.json`.

| config id | data tier | train episodes (transitions) | capacity | arm |
|---|---|---:|---|---|
| `original_residual` | original | 64 episodes (2048 transitions) | default | residual |
| `original_sadl_residual` | original | 64 episodes (2048 transitions) | default | sadl_residual (residual-site) |
| `expanded_residual` | expanded | 256 episodes (8192 transitions, 4×) | expanded (~2.06× params) | residual |
| `expanded_sadl_residual` | expanded | 256 episodes (8192 transitions, 4×) | expanded (~2.06× params) | sadl_residual (residual-site) |

Training kwargs (only the listed differences from v2):

- `residual`: `{"pred_residual": true}` (plus `capacity` set by data tier).
- `sadl_residual`: `{"pred_residual": true, "pred_sigreg_weight": 0.03,
  "pred_sadl_weight": 0.01, "pred_sadl_site": "residual"}` (plus
  `capacity` set by data tier). SADL weights/site are unchanged from v2.

Everything else is held fixed: **600 training steps**, batch=128, lr=3e-4
(Adam default), `sigreg_m=128`, `rollout_steps=0`, `train_ep_len=32`,
`train_seed=12345`, `eval_episodes=16 × 32` with `eval_seed=54321`,
`pred_samples=1024`, `pred_seed=777`, `value_sigma=8.0`,
`value_imagined=4000`, `value_steps=1500`, `value_hidden=64`,
`value_lr=1e-3`, `value_seed=0`, the same strict latent-value CEM planning
protocol: **24 episodes × 64 steps**, `plan_seed=9000`, horizon=4,
n_samples=64, n_elite=16, n_iters=3, `allow_reward=False`, encode+pred only.
No training-step sweep; single-game episode length stays 64.

### Data increase

Both tiers use the same `tiny_jepa._orby.collect_episodes(n, 32,
seed=12345)` generator. The expanded 256-episode dataset contains the same
first 64 episodes as the 64-episode dataset plus 192 additional episodes
(same RNG stream). Held-out evaluation data (16 × 32, seed 54321) is
identical for all configs. Value-head fitting follows the established
pipeline `build_latent_value(model, train_data, ...)`: architecture and
hyper-parameters are fixed (`hidden=64`, 64-64-1 MLP, 6,337 parameters;
sigma/steps/batch/lr/seed unchanged), and the real-latent pool comes from the
run's own training tier (2,112 vs 8,448 real latents), with imagined latents
fixed at 4,000. This is stated as a boundary: data increase affects both the
world-model training set and the value head's real-latent pool.

### Opt-in capacity expansion (default path bitwise unchanged)

`capacity="default"` is the untouched original path; `capacity="expanded"`
is opt-in in `TinyJEPA`, `train_on_data` and `train_on_env`. The 1024 input
layer and `latent_dim=32` are unchanged. Reward and decoder are uniformly
scaled with the world-model hidden width; auxiliary perception heads stay
default; the evaluation value head stays `hidden=64`.

| net | default widths | expanded widths |
|---|---|---|
| encoder | 1024→128→64→32 | 1024→256→128→32 |
| predictor | 37→64→32 | 37→128→32 |
| reward | 37→64→1 | 37→128→1 |
| decoder | 32→64→1024 | 32→128→1024 |
| pellet / agenth | 32→32→2 | 32→32→2 (unchanged) |

Verified parameter counts: default **219,461**; expanded **451,973**
(ratio 2.0595; +232,512 parameters). Default checkpoint serialization omits
the new config key; expanded checkpoints record `"capacity": "expanded"`.
Pre-run implementation tests (`tests/test_capacity.py` plus existing model/
SADL suites): 78 passed, 1 skipped; default training golden hashes remain
`13851156...` (default) and `099f0512...` (residual+residual-site SADL).

## 2. Primary criterion and pre-registered decision rules

**Sole primary metric**: mean `latent_value_cem_pellets_per_episode ↑`
(higher is better) over the 3 seeds for each config. Tie tolerance `1e-12`.
All comparisons use **means only**; per-seed counts and exact sign-flip
p-values are background metadata and never gate any conclusion.

Pre-registered comparisons of primary means (second − first):

1. `expansion_residual`: `expanded_residual − original_residual`.
2. `expansion_sadl_residual`: `expanded_sadl_residual − original_sadl_residual`.
3. `sadl_original`: `original_sadl_residual − original_residual`.
4. `sadl_expanded`: `expanded_sadl_residual − expanded_residual`.

Planning-expansion verdict (`verdict` / `planning_expansion_verdict`):

- `EXPANSION_IMPROVES_PLANNING_BOTH_ARMS` if both expansion differences
  are `> 1e-12`;
- `EXPANSION_IMPROVES_PLANNING_ONE_ARM` if exactly one is `> 1e-12`;
- `NO_EXPANSION_PLANNING_IMPROVEMENT` if neither is `> 1e-12`.

SADL advantage verdict (`sadl_advantage_verdict`):

- `SADL_ADVANTAGE_MAINTAINED_BOTH_CONFIGS` if both `sadl_original` and
  `sadl_expanded` are `> 1e-12`;
- `SADL_ADVANTAGE_NOT_MAINTAINED_BOTH_CONFIGS` otherwise.

If the batch is incomplete/errored/timed out, decision is `INCOMPLETE` and no
planning or SADL verdict is issued from partial results.

## 3. Diagnostics (never gating)

Diagnostic-only metrics: `pred_norm_mse ↓`
(`= pred_mse_1step / copy_latent_mse_1step`; `< 1` means the one-step
predictor MSE is below the copy-last-latent baseline), raw
`pred_mse_1step ↓`, `copy_latent_mse_1step ↓`,
`action_explained_latent_variance_fraction ↑`,
`predictor_action_to_state_variance_ratio ↑`, `value_real_corr ↑`,
`value_imag1_corr ↑`, `latent_value_cem_mean_distance_px ↓`, encoder/
predictor effective ranks, parameter counts, and train/value/diagnostic/
plan/total wall times. "Predictor beats copy" is reported separately per
config as diagnostic only iff its mean `pred_norm_mse < 1 - 1e-12`. No new
gating metric is introduced.

## 4. Health check before expansion

`--healthcheck` runs two separate technical runs at seed 133:
`original_residual` and `expanded_sadl_residual`, 600 steps, written to
`experiments/sadl_capacity_compare/healthcheck.json` (not merged into the
formal 12 runs). Technical pass requires all 10 checks true: healthcheck
mode, run_status complete, no aborted reason, not exceeded, wall within
2400 s, expected two runs present, completed_runs=2, all records valid
(finite required metrics; param_count 219,461 / 451,973 as specified;
value_head_hidden=64 and value_head_param_count=6,337; `pred_norm_mse`
identity; 24 episode pellets integers in 0..64 with matching mean; 24 finite
mean distances), and frozen integrity before/after intact. If the health check
fails or any run errors/times out, stop and do not run the formal batch. The
formal batch reruns all 12 runs including the two health-check coordinates;
seed-133 determinism is checked by comparing metrics (expected max diff 0.0).

## 5. Formal run, wall cap, integrity and outputs

Formal run order: `original_residual`, `original_sadl_residual`,
`expanded_residual`, `expanded_sadl_residual`; seeds 133, 134, 135 within
each config. Wall-clock cap for the formal batch: **2400 seconds** including
data collection. Any exception or wall excess stops the batch immediately;
no retry, fill or selection is performed, and the result is marked
INCOMPLETE honestly.

Read-only frozen integrity: the 7 key artifacts pinned by
`examples/sadl_planning_recheck.py`, the 48 historical hashes listed in
`experiments/action_bias_screen/screening.json`, plus the 7 committed
`experiments/sadl_budget_compare/` artifacts (`protocol.md`, `results.json`,
`healthcheck.json`, `report.md`, `summary_table.csv`, `per_seed_metrics.csv`,
`budget_planning_summary.png`) are sha256-checked before and after the run;
any mismatch aborts before running / is recorded after.

Outputs:

- `experiments/sadl_capacity_compare/protocol.md` (this file, unchanged
  after pre-registration),
- `experiments/sadl_capacity_compare/healthcheck.json` and `.log`,
- `experiments/sadl_capacity_compare/results.json` and `run.log`,
- `summary_table.csv` (4 configs; every metric name carries ↑/↓; reference
  effective rank/cost marked ↔), `per_seed_metrics.csv` (12 runs),
- `capacity_planning_summary.png` (planning primary, pred_norm_mse
  diagnostic with copy=1 line, action-variance diagnostic, runtime/params),
- `report.md`, and README update.

Commands (pure NumPy; `PYTHONIOENCODING=utf-8`):

```bash
/c/ProgramData/miniforge3/python -m pytest \
  tests/test_capacity.py tests/test_sadl_capacity_compare.py \
  tests/test_model.py tests/test_sadl_v2.py -q

/c/ProgramData/miniforge3/python examples/sadl_capacity_compare.py \
  --healthcheck \
  --out experiments/sadl_capacity_compare/healthcheck.json \
  2>&1 | tee experiments/sadl_capacity_compare/healthcheck.log

/c/ProgramData/miniforge3/python examples/sadl_capacity_compare.py \
  --out experiments/sadl_capacity_compare/results.json \
  2>&1 | tee experiments/sadl_capacity_compare/run.log

/c/ProgramData/miniforge3/python \
  experiments/sadl_capacity_compare/make_summary.py
```

Post-run summary-script bug fixes (if any) are limited to summary CSV/figure
generation, disclosed in `report.md`/README with before/after sha256; the
pre-registered protocol, formal script and raw `results.json` are never
edited after the run.
