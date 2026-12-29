# Pre-registered protocol (Stage 1): seeds 136–138 2×2 data/capacity decoupling

- Status: **pre-registered before any seed-136–138 training run**.
- Written (UTC): `2026-12-29T03:33:30Z`.
- Baseline code commit (HEAD at pre-registration, includes opt-in capacity):
  `f6bdbbd` (branch `feature/sadl`).
- Pre-registered file sha256:
  - `examples/sadl_decouple_compare.py`:
    `4cb6b545e91478c846c1538bd01b6fdc73ecab37b02c1461a54795fc1a27e353`
  - `tests/test_sadl_decouple_compare.py`:
    `76d93b840699c82a8f9435278a4220220fa82316334fe49b38d7a50c8afae4de`
  - `experiments/sadl_decouple_compare/make_summary.py`:
    `3ac8bbf62980586920807852dc1feb4901ea962e5791da41dc42428dc4889196`
- This is a post-hoc, user-specified bounded 2×2 decoupling check (Kong,
  2026-12-29), **not** the frozen v2 pre-registered verdict. There is no 0.75 floor, no p-value gate and no per-seed-count gate. Old frozen results
  and hashes are unchanged.

## 1. Scope and fixed design

Kong asked to first decouple “仅数据 4×” and “仅容量 2×” to identify which
factor is actually effective, before fixing the better world model and
checking the value-head/planning-score bottleneck separately. This stage
answers only the first question. Fresh seeds are **136, 137, 138** (disjoint
from formal seeds 0–9, screening 100–126, recheck 127–129, budget seeds
130–132, and capacity seeds 133–135). All four configs use **residual only**
(`pred_residual=True`, no SADL). Four configs, fixed order, 3 seeds each =
**12 formal runs** in `experiments/sadl_decouple_compare/results.json`.

| config id | factor setting | train episodes (transitions) | capacity (params) | arm |
|---|---|---:|---|---|
| `original` | original | 64 episodes (2048 transitions) | default (219,461) | residual |
| `data_only` | data 4× only | 256 episodes (8192 transitions) | default (219,461) | residual |
| `capacity_only` | capacity ~2× only | 64 episodes (2048 transitions) | expanded (451,973) | residual |
| `both` | both expanded | 256 episodes (8192 transitions) | expanded (451,973) | residual |

Training kwargs (all configs share `pred_residual=True`; only the listed
`capacity` changes): `{"pred_residual": true, "capacity": "default"}` for
`original`/`data_only`; `{"pred_residual": true, "capacity": "expanded"}` for
`capacity_only`/`both`. No SADL weights or sites are used in this stage.

Everything else is held fixed (identical to the capacity comparison except
seeds): **600 training steps**, batch=128, lr=3e-4 (Adam default),
`sigreg_m=128`, `rollout_steps=0`, `train_ep_len=32`, `train_seed=12345`,
`eval_episodes=16 × 32` with `eval_seed=54321`, `pred_samples=1024`,
`pred_seed=777`, `value_sigma=8.0`, `value_imagined=4000`, `value_steps=1500`,
`value_hidden=64`, `value_lr=1e-3`, `value_seed=0`, and the same strict
value-only latent-value CEM planning protocol: **24 episodes × 64 steps**,
`plan_seed=9000`, horizon=4, n_samples=64, n_elite=16, n_iters=3, gamma=1.0,
`value_score_mode="sum"`, `allow_reward=False` (encode + predictor only;
strict `_PlanningModelView` forbids reward head and other shortcut heads).
No training-step sweep; single-game episode length stays 64.

### Data increase and capacity expansion

Both data tiers use the same `tiny_jepa._orby.collect_episodes(n, 32,
seed=12345)` generator; the 256-episode set is 4× the transitions of the
64-episode set (8192 vs 2048), with held-out evaluation data (16 × 32,
seed 54321) identical for all configs. Value-head fitting follows the
established `build_latent_value(model, train_data, ...)` pipeline: hidden=64
(64-64-1 MLP, 6,337 parameters), sigma/steps/batch/lr/seed fixed, real-latent
pool from the run’s own training tier, imagined latents fixed at 4,000.
As in the prior protocol, data increase therefore affects both world-model
training and the value head’s real-latent pool.

`capacity="default"` is the untouched original path; `capacity="expanded"`
is the opt-in implementation already verified in commit `dccd1eb`.
Architecture widths:

| net | default widths | expanded widths |
|---|---|---|
| encoder | 1024→128→64→32 | 1024→256→128→32 |
| predictor | 37→64→32 | 37→128→32 |
| reward | 37→64→1 | 37→128→1 |
| decoder | 32→64→1024 | 32→128→1024 |
| pellet / agenth | 32→32→2 | 32→32→2 (unchanged) |

Verified parameter counts: default **219,461**; expanded **451,973**
(ratio 2.0595; +232,512 parameters). The evaluation value head stays
`hidden=64` (6,337 parameters).

## 2. Primary criterion, factor verdict and pre-registered best-world-model selection

**Sole primary metric**: mean `latent_value_cem_pellets_per_episode ↑`
(higher is better) over the 3 seeds for each config. Tie tolerance `1e-12`.
All comparisons use **means only**; no p-value and no per-seed-count
threshold is used for any verdict. `pred_norm_mse ↓`, action/value
diagnostics, effective ranks, parameter counts and timings are diagnostic
only (except parameter counts as the third pre-registered tie-break for
selecting the best world model, below).

Pre-registered primary *mean* comparisons (second − first):

1. `data_only_vs_original`: `data_only − original` (data 4× at default
   capacity).
2. `both_vs_capacity_only`: `both − capacity_only` (data 4× at expanded
   capacity).
3. `capacity_only_vs_original`: `capacity_only − original` (capacity ~2× at
   64 episodes).
4. `both_vs_data_only`: `both − data_only` (capacity ~2× at 256 episodes).
5. `both_vs_original`: `both − original` (both factors together).
6. `data_only_vs_capacity_only`: `data_only − capacity_only` (the two single
   factors against each other).

Factor effects (all in mean `pellets/episode ↑`, descriptive):

- `data_effect_default_capacity = data_only_vs_original`
- `data_effect_expanded_capacity = both_vs_capacity_only`
- `data_main_effect = mean(data_effect_default_capacity,
  data_effect_expanded_capacity)`
- `capacity_effect_64_episodes = capacity_only_vs_original`
- `capacity_effect_256_episodes = both_vs_data_only`
- `capacity_main_effect = mean(capacity_effect_64_episodes,
  capacity_effect_256_episodes)`
- `interaction_primary_descriptive = data_effect_expanded_capacity −
  data_effect_default_capacity` (diagnostic description only).

Pre-registered factor verdict (`verdict` / `factor_verdict`), using
tolerance `1e-12` (`positive` iff effect `> 1e-12`):

- `DATA_ONLY_EFFECTIVE_DESCRIPTIVE` if `data_main_effect > 1e-12` and
  `capacity_main_effect <= 1e-12`;
- `CAPACITY_ONLY_EFFECTIVE_DESCRIPTIVE` if `capacity_main_effect > 1e-12`
  and `data_main_effect <= 1e-12`;
- `BOTH_DATA_AND_CAPACITY_EFFECTIVE_DESCRIPTIVE` if both are `> 1e-12`;
- `NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE` if neither is `> 1e-12`.

Single-factor descriptive verdict (`single_factor_verdict`):
`DATA_ONLY_BETTER_THAN_CAPACITY_ONLY` if `data_only_vs_capacity_only >
1e-12`; `CAPACITY_ONLY_BETTER_THAN_DATA_ONLY` if `< -1e-12`; otherwise
`DATA_ONLY_TIED_WITH_CAPACITY_ONLY`.

**Pre-registered best-world-model selection rule** (written before running;
`select_best`): across all 4 configs (3 seeds each), select the config with
the **highest mean `latent_value_cem_pellets_per_episode ↑`** (mean over
seeds). Ties (within `1e-12`) are broken by the **lower mean
`pred_norm_mse ↓`**; if still tied (within `1e-12`), by **fewer world-model
parameters**; if still tied, by the fixed config order `original`,
`data_only`, `capacity_only`, `both`. No other metric may be used in
selection, and the rule may not be changed after seeing results. The selected
config is recorded in `results.json` under `best_world_model` and
`decision.best_world_model_selection`, and is frozen as the Stage 2 world
model configuration.

If the batch is incomplete/errored/timed out, all verdicts and best-world-
model selection are `INCOMPLETE`, and no selection is made from partial
results.

## 3. Diagnostics (never gating)

Diagnostic-only metrics: `pred_norm_mse ↓`
(`= pred_mse_1step / copy_latent_mse_1step`; `< 1` means the one-step
predictor MSE is below the copy-last-latent baseline), raw
`pred_mse_1step ↓`, `copy_latent_mse_1step ↓`,
`latent_value_cem_mean_distance_px ↓`,
`action_explained_latent_variance_fraction ↑`,
`predictor_action_to_state_variance_ratio ↑`, `value_real_corr ↑`,
`value_imag1_corr ↑`, encoder/predictor effective ranks ↔, parameter counts,
and train/value/diagnostic/plan/total wall times. “Predictor beats copy” is
reported separately per config as diagnostic only iff its mean
`pred_norm_mse < 1 - 1e-12`. No diagnostic gates planning conclusions.

## 4. Health check before expansion

`--healthcheck` runs two separate technical runs at seed 136: `original` and
`both` (the two diagonal extremes; both capacities and both data sizes),
600 steps, written to
`experiments/sadl_decouple_compare/healthcheck.json` (not merged into the
formal 12 runs). Technical pass requires all 10 checks true: healthcheck
mode, run_status complete, no aborted reason, not exceeded, wall within
2400 s, expected two runs present, completed_runs=2, all records valid
(finite required metrics; param_count 219,461 / 451,973 as specified;
value_head_hidden=64 and value_head_param_count=6,337; `pred_norm_mse`
identity; 24 episode pellets integers in 0..64 with matching mean; 24 finite
mean distances), and frozen integrity before/after intact. If the health
check fails or any run errors/times out, stop and do not run the formal
batch. The formal batch reruns all 12 runs including the two health-check
coordinates; seed-136 determinism is checked by comparing numeric metrics
and per-episode planning outputs (expected max diff 0.0) and recorded in
`healthcheck_parity.json`.

## 5. Formal run, wall cap, integrity and outputs

Formal run order: `original`, `data_only`, `capacity_only`, `both`; seeds
136, 137, 138 within each config. Wall-clock cap for the formal batch:
**2400 seconds** including data collection. Any exception or wall excess
stops the batch immediately; no retry, fill or selection is performed, and
the result is marked INCOMPLETE honestly.

Read-only frozen integrity: the 7 key artifacts pinned by
`examples/sadl_planning_recheck.py`, the 7 committed
`experiments/sadl_budget_compare/` artifacts, all 12 committed
`experiments/sadl_capacity_compare/` files, the capacity implementation
(`tiny_jepa/model.py`, `tiny_jepa/train.py`), the capacity comparison script
and tests (31 pinned files total), plus the 48 historical hashes listed in
`experiments/action_bias_screen/screening.json`, are sha256-checked before
and after the run; any mismatch aborts before running / is recorded after.

Outputs (directory `experiments/sadl_decouple_compare/`):

- `protocol.md` (this file, unchanged after pre-registration),
- `healthcheck.json` and `healthcheck.log`,
- `results.json` and `run.log`,
- `healthcheck_parity.json`,
- `summary_table.csv` (4 configs; every metric name carries ↑/↓; reference
  effective ranks marked ↔), `per_seed_metrics.csv` (12 runs),
- `decouple_planning_summary.png` (2×2 decoupling figure: primary interaction
  plot, pred_norm_mse diagnostic with copy=1 line, action/value diagnostics,
  runtime/params),
- `report.md` and README update.

Commands (pure NumPy; `PYTHONIOENCODING=utf-8`):

```bash
/c/ProgramData/miniforge3/python -m py_compile \
  examples/sadl_decouple_compare.py \
  experiments/sadl_decouple_compare/make_summary.py

/c/ProgramData/miniforge3/python -m pytest \
  tests/test_sadl_decouple_compare.py tests/test_capacity.py -q

/c/ProgramData/miniforge3/python examples/sadl_decouple_compare.py \
  --healthcheck \
  --out experiments/sadl_decouple_compare/healthcheck.json \
  2>&1 | tee experiments/sadl_decouple_compare/healthcheck.log

/c/ProgramData/miniforge3/python examples/sadl_decouple_compare.py \
  --out experiments/sadl_decouple_compare/results.json \
  2>&1 | tee experiments/sadl_decouple_compare/run.log

/c/ProgramData/miniforge3/python \
  experiments/sadl_decouple_compare/make_summary.py \
  2>&1 | tee experiments/sadl_decouple_compare/make_summary.log
```

Post-run summary-script bug fixes (if any) are limited to summary CSV/figure
generation, disclosed in `report.md`/README with before/after sha256; the
pre-registered protocol, formal script and raw `results.json` are never
edited after the run.
