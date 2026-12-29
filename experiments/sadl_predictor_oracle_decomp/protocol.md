# Stage 3 pre-registration: predictor-oracle planning decomposition on frozen Stage-2 models

Date: 2026-12-29
Branch: `feature/sadl` (baseline commit `3726b6f967c88d724e983589654b953a28c5d9d9`)
Kong assignment: “完成并提交 predictor-oracle 规划分解报告：seeds 139–141 上两种评分 × learned/oracle 动力学的 12 个规划结果、原始 JSON/日志、pellets/episode ↑ 均值与差值、明确判断 predictor 误差贡献、图表，以及一个基于证据的单变量 predictor 干预预注册方案（本轮不运行）。不得改冻结结果。”

## Purpose and frozen inputs

Fix the Stage-2 selected world model and both selected Stage-2 planning
options; decompose whether replacing the learned predictor latent transition
with the simulator's true one-step transition (re-encoded online) changes
planning performance. This is a bounded post-hoc diagnostic requested by the
user; it does **not** re-select models/options, does **not** mix SADL, and
does **not** introduce a new model variant.

Frozen Stage-2 results: `experiments/sadl_valuehead_planning_compare/results.json`,
SHA-256 `583e64585500e047972ffce8ed8fcec05856fba580833ced64013cc5d9dc8c96`
(protocol SHA-256 `088d3cc598581a0bef76a207f1084652f5255df2284f53a5311ea481b50e3b71`;
formal script SHA-256 `617e5522605962ed30dcb9b792e175e241f6d4dfdad8f067d77795e0436cb587`).

The script verifies the Stage-2 SHA-256 and frozen selection fields before
any reconstruction/model/oracle work and aborts otherwise:

- World model (`original`, unique Stage-1 highest mean): 64 training
  episodes = 2048 transitions, `capacity="default"`, `arm="residual"`
  (`pred_residual=True`), 219,461 parameters, reward head 2,497 parameters,
  600 steps, batch 128, lr 3e-4, `sigreg_m=128`, `rollout_steps=0`,
  train_seed=12345; held-out diagnostics 16 × 32, seed=54321.
- Selected scoring options (Stage-2 decision, not reselected):
  - `value_only_h256`: best value-only option, Stage-2 mean
    `planning_pellets_per_episode ↑ = 0.3333333333333333`, value head hidden
    256 / 74,497 params, `use_value_head=True`, `use_reward_head=False`,
    `allow_reward=False`; scorer `value_only`.
  - `reward_plus_value_h64`: best reward-plus-value option and best overall
    option, Stage-2 mean `planning_pellets_per_episode ↑ =
    0.34722222222222215`, value head hidden 64 / 6,337 params,
    `use_value_head=True`, `use_reward_head=True`, `reward_value_weight=1.0`,
    `allow_reward=True`; scorer `reward_plus_value`.

Stage 2 persisted JSON results only (no model checkpoint). Therefore each
seed's world model and the two needed value heads (`hidden=64,256`) are
reconstructed with the **exact** Stage-2 configuration and seed, and must be
verified value-by-value against the frozen Stage-2 results **before any
oracle-dynamics run**:

- model param digest before planning equals the Stage-2 frozen digest and
  expected seed digest;
- h64/h256 value-head param digests equal Stage-2 frozen digests and
  expected seed digests;
- all Stage-2 model-core payload fields (world model spec, steps, param
  counts, train history summary, world-model diagnostics, representation
  diagnostics, reward precheck, strict-view permission check, value-head
  train info/diagnostics) are exact (`max_abs_diff = 0.0`; timings excluded);
- both learned planning runs for the seed (metrics, diagnostics, per-episode
  pellets, per-episode distances, action histogram, world/value-head
  digests) are exact against the frozen Stage-2 runs.

Any mismatch aborts the whole batch before oracle runs. This reconstruction
is not a new variant and the reconstructed learned numbers are only a parity
check of frozen Stage-2 results; no new hyperparameter or seed is introduced.
Per seed: 1 world-model training call + 2 value-head training calls (one per
hidden), each reused across both dynamics arms for its option; no additional
training for oracle.

## Design: 12 formal planning runs, seeds 139–141

Fresh seeds `139, 140, 141` (same frozen Stage-2 seeds; no overlap with
historical seeds 0–138). For each seed × each of the two selected options,
run two dynamics arms (2 options × 2 dynamics × 3 seeds = **12 planning
runs**, fixed cell order:
`value_only_h256::learned`, `value_only_h256::oracle_dynamics`,
`reward_plus_value_h64::learned`, `reward_plus_value_h64::oracle_dynamics`):

1. `learned` (deployable): existing Stage-2 predictor transitions. Exact
   Stage-2 strict `_PlanningModelView` (no simulator, no pellet/agent/decode
   heads, no `model.plan`) and unchanged `plan_latent_cem`; identical to
   Stage-2 evaluation loop.
2. `oracle_dynamics` (**diagnostic only, NOT deployable**): identical
   `plan_latent_cem` code path, identical decision seeds
   `latent_planning_eval._decision_seed(9000, ep_i, step)`, identical
   candidate-action sampling/RNG, identical CEM budget/update, identical
   value head/reward head and value/reward scoring; **only** each predictor
   latent transition is replaced by the simulator's true one-step transition:
   - at each planning decision, capture a deep snapshot of the live
     `OrbyWorld` state (`agent, balls, bvel, pellet, rng.bit_generator.state`);
   - at the start of each CEM iteration (every `n_iters=3` iteration), clone
     `n_samples=64` candidate worlds from that decision-time snapshot; each
     candidate world persists across horizon steps `t=0..H-1` within the
     iteration, stepping only that candidate's sampled action via real
     `OrbyWorld.step(action)`, rendering the true next frame, and encoding it
     with the online `model.encode_batch` to produce the true next latent;
   - next CEM iteration resets all candidate worlds from the same
     decision-time snapshot;
   - the live evaluation world is never modified by the oracle planner;
     after each decision it must equal the snapshot exactly (verified);
   - planner-facing oracle view exposes only `encode`, predictor-transition
     adapter (`nets['pred']`), and optional `nets['reward']`; the adapter
     internally uses cloned simulator + online encoder. This is a diagnostic
     interface check only, **not** the deployable strict no-simulator view.
   Oracle transition counts per run are verified: decisions = 24×64 = 1536;
   forward calls = 1536×3×4 = 18,432; world steps = frames encoded =
   18,432×64 = 1,179,648; encoding calls = 18,432; decision resets =
   1536×3 = 4,608. Oracle self-check verifies bit-exact equality of adapter
   next latents to true `OrbyWorld.step` + `model.encode_batch` at batch 1
   (`max_abs_diff = 0.0`), source world unchanged.

Oracle-dynamics results are an oracle diagnostic upper bound under the fixed
model/heads/scorers and must never be mixed into deployable planning scores.

## Fixed planning and scoring protocol (identical to Stage 2 for both arms)

- Planning episodes: 24 episodes × 64 steps, `plan_seed=9000`.
- CEM: horizon=4, n_samples=64, n_elite=16, n_iters=3, gamma=1.0,
  `value_score_mode="sum"`, `reward_score_mode="sum"`, decision seeds
  `_decision_seed(9000, ep_i, step) = (9000*100003 + ep_i*1009 + step) %
  (2**31-1)`.
- Latent indexing: `z_0 = encode(frame)`, `z_{t+1} = pred(z_t, a_t)`;
  pre-action reward is `R(z_t, a_t)` for `t=0..H-1`; value is post-action
  `V(z_t)` for `z_1..z_H`.
- `value_only_h256` (scorer `value_only`, allow_reward=False):
  `sum_{t=1..H} gamma^(t-1) V_h256(z_t)`.
- `reward_plus_value_h64` (scorer `reward_plus_value`, allow_reward=True):
  `reward_scores + beta * value_scores`, **beta = 1.0** fixed (not swept).
- Value heads: `build_latent_value` with sigma=8.0, 4000 imagined latents,
  max_rollout=5, 1500 steps, batch=128, lr=1e-3, seed=0, hidden ∈ {64,256};
  trained once per hidden per seed; learned and oracle arms for an option
  share the exact same trained head object/parameters and shared world
  model. Parameter digests before/after planning must be identical.
- No beta tuning, horizon tuning, larger data, larger models, SADL changes or
  new training for oracle dynamics in this stage.

## Sole primary criterion and auxiliary diagnostics

**Sole primary criterion**: per fixed scoring option, mean
`planning_pellets_per_episode ↑` over seeds 139–141, and the
`oracle_minus_learned` mean difference:

`diff(option) = mean(oracle_dynamics pellets/episode ↑)
                - mean(learned pellets/episode ↑)`.

Positive diff favors oracle dynamics (`↑` direction; positive indicates
learned predictor dynamics error limits planning under that scorer).
There is **no 0.75 floor**, **no p-value**, and **no per-seed-count
threshold**. Any other quantity is auxiliary/diagnostic only and never gates
or selects:

- `planning_mean_distance_px ↓` mean and oracle−learned difference
  (negative means oracle closer);
- value-head held-out diagnostics `value_real_corr ↑`,
  `value_imag1_corr ↑` and reward-head held-out pre-action diagnostics
  `reward_head_corr ↑`, `reward_head_auc ↑`, `reward_head_r2 ↑`,
  `reward_head_mse ↓` (1024 held-out transitions, seed=777; model-level,
  shared by both arms);
- stepwise oracle-vs-learned action agreement ↔ (fraction of 1536 actions
  identical; auxiliary, no gate);
- oracle transition counts, live-world immutability, clone/reset checks,
  adapter self-check and interface check;
- world-model diagnostics (`pred_norm_mse ↓`, raw prediction/copy MSE,
  action-explained variance fraction, action-to-state variance ratio),
  effective ranks, parameter counts and timings (reference only).

## Pre-registered descriptive verdict rules

Tie tolerance `TIE_TOL = 1e-12`. For each selected option, diff positive iff
`diff > 1e-12` (ties/non-positive count as not positive):

- Both options positive → `ORACLE_DYNAMICS_IMPROVES_BOTH_SCORERS`
- Exactly one positive → `ORACLE_DYNAMICS_IMPROVES_ONE_SCORER`
- Neither positive → `ORACLE_DYNAMICS_IMPROVES_NEITHER_SCORER`
- Incomplete runs → `INCOMPLETE` (no statement from partial data; no retry
  or fill).

Predictor-error contribution verdict (descriptive, diagnostic-only scope):

- both positive → `PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_BOTH_SCORERS`
- exactly one positive → `PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_ONE_SCORER`
- neither positive → `PREDICTOR_DYNAMICS_ERROR_NOT_LIMITING_PLANNING_UNDER_SELECTED_SCORERS`

Interpretation is strictly limited to the fixed Stage-2 world models/heads,
seeds 139–141 and the two selected scoring options. Oracle dynamics is
diagnostic only and not deployable; no claim is made about a deployable
predictor-free planner. The report will also propose one minimal
single-variable predictor dynamics/action-conditioning intervention
pre-registration based on the evidence; **this stage does not implement or
run that intervention**.

## Health check and determinism

Technical health check (not a scientific gate): `--healthcheck` runs seed
139 with both options × both dynamics (4 planning runs) into separate
`healthcheck.json` and `healthcheck.log`. The validator checks mode,
protocol/script SHA-256 against current files, seed=139, expected 4 cells,
run status complete/planned=4/completed=4/no abort/not exceeded/wall within
cap, model record valid and Stage-2 reconstruction parity exact, all cell/run
records valid, Stage-2 selection verified, strict view permission check,
oracle view interface check, oracle adapter self-check, oracle transition
counts expected, oracle flags diagnostic-only/non-deployable, learned flags
deployable, stepwise action agreement valid, reuse audit, integrity before
and after, 68 frozen hashes, decision is None for healthcheck, and analysis
present/aligned. A failed health check stops expansion; the formal batch is
not run from partial checks.

The formal batch reruns all 12 runs including seed 139. `healthcheck_parity.json`
compares the healthcheck seed-139 model and all four cell runs against formal
seed-139 records field-by-field with timings excluded (`train_seconds`,
`value_head_train_seconds`, `plan_seconds`, `total_seed_seconds`,
`wall_seconds`, `runs_wall_seconds`); expected numeric max absolute
difference `0.0` exactly. Parity is technical only and never a scientific
criterion.

## Integrity, wall-clock cap, and outputs

Wall-clock cap: **1200 s** for the formal batch including data collection
(and 1200 s for the healthcheck); exceeding the cap aborts further expansion.
Planned formal runs: 12; completed must be 12. All 49 files pinned by
Stage 2 plus all 19 committed Stage-2 artifacts/scripts/tests are frozen
(**68 entries**), and the 48 historical hashes must remain unchanged; Stage-1
and Stage-2 results files remain untouched. `__pycache__` files are not part
of version control. `make_summary.py` post-processing may only fix
figure/text/labels and must be disclosed with before/after SHA-256; protocol,
formal script and raw `results.json`/`healthcheck.json` are never edited
after registration.

Required outputs in `experiments/sadl_predictor_oracle_decomp/`:
`protocol.md`, `results.json`, `run.log`, `healthcheck.json`,
`healthcheck.log`, `healthcheck_parity.json`, `summary_table.csv`,
`oracle_dynamics_contrasts.csv`, `per_seed_metrics.csv`,
`model_diagnostics.csv`, `predictor_oracle_summary.png`, `report.md`,
`make_summary.log`, `test_run.log`, `make_summary.py`; script
`examples/sadl_predictor_oracle_decomp.py`; tests
`tests/test_sadl_predictor_oracle_decomp.py` and
`tests/test_sadl_predictor_oracle_decomp_artifacts.py`; README update.
CSV metric columns carry direction symbols `↑`/`↓`; neutral/auxiliary
quantities carry `↔` and are noted.

## Commands

```bash
PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_predictor_oracle_decomp.py --healthcheck \
  --out experiments/sadl_predictor_oracle_decomp/healthcheck.json \
  2>&1 | tee experiments/sadl_predictor_oracle_decomp/healthcheck.log

PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  examples/sadl_predictor_oracle_decomp.py \
  --out experiments/sadl_predictor_oracle_decomp/results.json \
  2>&1 | tee experiments/sadl_predictor_oracle_decomp/run.log

PYTHONIOENCODING=utf-8 /c/ProgramData/miniforge3/python \
  experiments/sadl_predictor_oracle_decomp/make_summary.py \
  2>&1 | tee experiments/sadl_predictor_oracle_decomp/make_summary.log
```

## Pre-registration hashes

- `examples/sadl_predictor_oracle_decomp.py`:
  `e7d929f7849af192707f6c27bf2e81a7e6f56aa0cc35d410185347150f697a4b`
- `tests/test_sadl_predictor_oracle_decomp.py`:
  `1b3990d1fb443b10837845f22b4b98ef036783ba8ae632393db6e4d4d88e3a06`
- `experiments/sadl_predictor_oracle_decomp/make_summary.py`:
  `d55ddd5f36d2a661d23baecfc94d98614b576e5c24823a3e7c202340d0559d71`

(The Stage-2 results SHA is pinned above and inside the formal script; this
protocol file's own SHA-256 is pinned by the committed artifact test and the
formal results after this pre-registration commit.)
