# Stage 2 pre-registration: value-head capacity and planning scoring on the fixed Stage-1 best world model

Date: 2026-12-29
Branch: `feature/sadl` (baseline commit `cbc00b4e30e328c36c5c379768ed4943976f367a`)

## Purpose and frozen Stage-1 selection

Kong's request: first decouple `data 4×` and `capacity 2×`; then fix the
better world model and separately inspect whether the value head / planning
scoring is the bottleneck.

Stage 1 (`experiments/sadl_decouple_compare/results.json`, seeds 136–138,
SHA-256 `a19745fb6596483792468600d4e574943067749a0cfc9e3e751c599dd723acc0`)
uniquely selected the best world model under its pre-registered mean rule:
`selected_config_id = "original"`, `selection_reason =
unique_highest_mean_pellets_per_episode`, 64 training episodes = 2048 transitions,
`capacity="default"` (219,461 parameters), `arm="residual"`
(`pred_residual=True`), 600 training steps (64 training episodes = 2048 transitions). Stage 1 protocol SHA-256
`ef155dcce7626e899a4825e33b29e490baa0ad58823b0e61458ec8f7fd3191d0`.

This stage does **not** re-select the world model and does **not** mix SADL.
The script reads the Stage-1 `results.json`, verifies the exact SHA-256 and
frozen `original` selection fields before any data/model work, and aborts
otherwise. Stage-1 files are read-only and never modified.

## Design: 21 planning runs on fresh seeds 139–141

Fresh seeds `139, 140, 141` (no overlap with historical seeds 0–138). For
each seed, on the single fixed `original` residual world model:

1. Train **one** world model with `train_on_data` (600 steps, batch 128,
   lr 3e-4, `sigreg_m=128`, `rollout_steps=0`, `pred_residual=True`,
   `capacity="default"`; data 64 episodes × 32 steps, train_seed=12345;
   held-out diagnostics 16 episodes × 32 steps, seed=54321; param count
   219,461; world-model parameter check `enc+pred+reward+dec+pellet+agenth`,
   reward head 2,497 params).
2. Train **three** value heads once each via `build_latent_value` with
   `hidden ∈ {64, 128, 256}` — that is, hidden=64, hidden=128, and
   hidden=256 (parameter counts 6,337 / 20,865 / 74,497;
   `sigma=8.0`, 4000 imagined latents, `max_rollout=5`, 1500 steps,
   batch 128, lr 1e-3, seed 0; real latents from the same trained model).
   Each value head is trained once per seed and reused.
3. Evaluate **7 planning options** in this fixed order, reusing the same
   world model and the same value head object per hidden:
   - `value_only_h64`
   - `value_only_h128`
   - `value_only_h256`
   - `reward_only`
   - `reward_plus_value_h64`
   - `reward_plus_value_h128`
   - `reward_plus_value_h256`

Reuse invariant: for a fixed seed, `value_only_h{h}` and
`reward_plus_value_h{h}` share the exact same trained value-head object and
parameters; all 7 options share the same world-model parameters. One world
model + 3 value heads + 7 planning runs per seed → 3 seeds × 7 options = **21
planning runs**. Parameter digests before and after planning must be
identical; the reuse audit is recorded in every model record and checked.

## Fixed planning protocol

- Planning episodes: 24 episodes × 64 steps, `plan_seed=9000`, strict
  `_PlanningModelView` (no simulator access, no pellet/agent/decode heads,
  no `model.plan`).
- CEM: horizon=4, n_samples=64, n_elite=16, n_iters=3, gamma=1.0,
  `value_score_mode="sum"`, `reward_score_mode="sum"`, decision seeds from
  `latent_planning_eval._decision_seed(9000, ep_i, step)`.
- Latent indexing: `z_0 = encode(frame)`, `z_{t+1} = pred(z_t, a_t)`;
  pre-action reward is `R(z_t, a_t)` for `t = 0..H-1`; value scores are
  `V(z_t)` for post-action latents `z_1..z_H`.
- Scoring:
  - `value_only`: `sum_{t=1..H} gamma^(t-1) V_h(z_t)`, view
    `allow_reward=False`.
  - `reward_only`: `sum_{t=0..H-1} gamma^t R(z_t, a_t)`, view
    `allow_reward=True`.
  - `reward_plus_value`: `reward_scores + β * value_scores` with **β=1.0**
    (also written β = 1.0), view `allow_reward=True`.
- `reward_only` uses the existing pre-action reward head once; it does not
  add a value head or rescan hidden sizes.

## Sole primary criterion and diagnostics

**Sole primary criterion**: option mean `planning_pellets_per_episode ↑`
over seeds 139–141. Selection/verdicts use only this mean and fixed option
order; there is **no 0.75 floor**, **no p-value**, and **no per-seed-count
threshold**. Any other metric is **diagnostic only** and never gates or
selects:

- `planning_mean_distance_px ↓`
- `value_real_corr ↑`, `value_imag1_corr ↑` (held-out value readout, per
  hidden; empty for `reward_only`)
- reward-head held-out pre-action diagnostics `reward_head_corr ↑`,
  `reward_head_auc ↑`, `reward_head_r2 ↑`, `reward_head_mse ↓` (1024
  held-out transitions, seed=777, model-level)
- world-model `pred_norm_mse ↓`, raw prediction/copy MSEs, action/state
  diagnostics, effective ranks, parameter counts and timings (reference
  values).

No β tuning, horizon tuning, larger data, or larger models in this stage.

## Pre-registered descriptive verdict rules

Tie tolerance `TIE_TOL = 1e-12`. Fixed option order for all ties:
`value_only_h64, value_only_h128, value_only_h256, reward_only,
reward_plus_value_h64, reward_plus_value_h128, reward_plus_value_h256`.
Best option in a group = highest mean; ties within tolerance are broken by
first occurrence in the fixed order (`unique_highest_mean_pellets_per_episode`
or `tie_broken_by_fixed_option_order`).

Value-head capacity verdict (separately for `value_only` and
`reward_plus_value`):
`effect = max(mean(h128), mean(h256)) - mean(h64)`, positive iff
`effect > 1e-12`.

- Both scorers positive → `VALUE_HEAD_CAPACITY_IMPROVES_BOTH_SCORERS`
- Exactly one positive → `VALUE_HEAD_CAPACITY_IMPROVES_ONE_SCORER`
- Neither positive → `NO_VALUE_HEAD_CAPACITY_IMPROVEMENT`

Scoring verdict: `best_value_only_mean = max over value_only h64/h128/h256`;
compute `reward_only_minus_best_value_only` and
`best_reward_plus_value_minus_best_value_only`. If either difference
`> 1e-12` → `NON_VALUE_SCORING_BEATS_BEST_VALUE_ONLY`; otherwise
`BEST_SCORER_IS_VALUE_ONLY_OR_TIED`.

Combined bottleneck verdict:

- Capacity improves (either scorer) and non-value scoring beats best
  value-only → `BOTH_VALUE_HEAD_CAPACITY_AND_SCORING_IMPROVE_PLANNING`
- Capacity only → `VALUE_HEAD_CAPACITY_IMPROVES_PLANNING_ONLY`
- Scoring only → `SCORING_IMPROVES_PLANNING_ONLY`
- Neither → `NEITHER_VALUE_HEAD_CAPACITY_NOR_SCORING_IMPROVES_PLANNING`
- Incomplete runs → `INCOMPLETE` (no statement from partial data)

## Health check and determinism

Technical health check (not a scientific gate): run seed 139 with all 7
options (7 planning runs) into a separate `healthcheck.json` and
`healthcheck.log`. The validator checks 13 conditions: mode is healthcheck,
run complete, no aborted reason, not exceeded, wall within cap, expected
runs present, completed runs match, all records valid, reuse audit ok,
reward precheck finite, strict-view permission ok, integrity before ok,
integrity after ok. A failed health check stops expansion; no formal batch
is run from partial checks.

The formal batch reruns all 21 runs including seed 139. `healthcheck_parity.json`
compares the healthcheck seed-139 records against formal seed-139 records
field-by-field (numeric max absolute difference, expected 0.0 exactly;
timings excluded); parity is technical only and never a scientific
criterion.

## Integrity, wall-clock cap, and outputs

Wall-clock cap: **1800 s** for the formal batch including data collection,
and 1800 s for the healthcheck; exceeding the cap aborts further expansion.
Planned formal runs: 21; completed must be 21. All 31 files pinned by
Stage 1 plus all 16 committed Stage-1 artifacts/scripts/tests plus
`tiny_jepa/planning_latent.py` and `examples/latent_planning_eval.py` are
frozen (49 entries), and the 48 historical hashes must remain unchanged.
`tiny_jepa/model.py` and `tiny_jepa/train.py` are also pinned in the frozen
set. `make_summary.py` post-processing may only fix figure/text/labels and
must be disclosed with before/after SHA-256; protocol, formal script, and
raw `results.json`/`healthcheck.json` are never edited after registration.

Required outputs in `experiments/sadl_valuehead_planning_compare/`:
`protocol.md`, `results.json`, `run.log`, `healthcheck.json`,
`healthcheck.log`, `healthcheck_parity.json`, `summary_table.csv`,
`per_seed_metrics.csv`, `value_head_diagnostics.csv`,
`reward_head_diagnostics.csv`, `model_diagnostics.csv`,
`valuehead_planning_summary.png`, `report.md`, `make_summary.log`,
`test_run.log`, `make_summary.py`; script
`examples/sadl_valuehead_planning_compare.py`; tests
`tests/test_sadl_valuehead_planning_compare.py` and
`tests/test_sadl_valuehead_planning_compare_artifacts.py`; README update.
CSV metric columns carry direction symbols `↑`/`↓`; reference/neutral
quantities carry `↔` and are noted.

## Commands

```bash
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_valuehead_planning_compare.py --healthcheck \
  --out experiments/sadl_valuehead_planning_compare/healthcheck.json \
  2>&1 | tee experiments/sadl_valuehead_planning_compare/healthcheck.log

PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_valuehead_planning_compare.py \
  --out experiments/sadl_valuehead_planning_compare/results.json \
  2>&1 | tee experiments/sadl_valuehead_planning_compare/run.log

PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  experiments/sadl_valuehead_planning_compare/make_summary.py \
  2>&1 | tee experiments/sadl_valuehead_planning_compare/make_summary.log
```

## Pre-registration hashes

- `examples/sadl_valuehead_planning_compare.py`:
  `617e5522605962ed30dcb9b792e175e241f6d4dfdad8f067d77795e0436cb587`
- `tests/test_sadl_valuehead_planning_compare.py`:
  `52ddeb2cf174360c1a0701cfacc8090c86aa802c0a684a2f4b80fcdeb20622f5`
- `experiments/sadl_valuehead_planning_compare/make_summary.py`:
  `ac9a798069c5f53507fecfd17fb8881f7d0f9682e22721ba2af048671018fe75`

(Stage-1 results SHA is pinned above and inside the formal script; the
protocol file's own SHA is pinned by the committed artifact test after this
pre-registration commit.)
