# tiny-jepa

**World Labs for your laptop.** A tiny, hackable, action-conditioned JEPA
(Joint Embedding Predictive Architecture) world model — in pure numpy, zero
required dependencies. The whole thing is ~1,500 lines you can read in an
afternoon. Inspired by Yann LeCun's predictive world-model program and the
spatial-intelligence spirit of Fei-Fei Li's World Labs.

Four pieces, cleanly separated:
- **tiny-jepa** (this core) — the brain: predicts, imagines, plans.
- **tiny-world** — the 2D dreamer: diffusion dreams tile maps, agents play.
- **tiny-inspatio** — a *mode* of tiny-world: roam with persistent memory.
- **[tiny-marble](https://github.com/OpenSourceRulesz/tiny-marble)** — prompt → walkable 3D world (separate package).

![tiny-jepa hunting pellets](hero.gif)

*The shipped checkpoint, hunting pellets with learned vision — no hand-coded
game AI, just a world model that imagines, perceives, and plans.*

## Install

```bash
pip install tiny-jepa
# extras: pip install "tiny-jepa[onnx]"  (ONNX export)
#         pip install "tiny-jepa[gym]"   (Gymnasium wrapper)
```

## 5-line quickstart

```python
from tiny_jepa import TinyJEPA, OrbyWorld
model = TinyJEPA.load("tiny_jepa/checkpoints/orby_v1.npz")  # pretrained
env = OrbyWorld(seed=0)
for _ in range(64):
    env.step(model.plan(env.render(), env.agent))  # see, imagine, act
```

That's it — a world model hunting pellets from raw pixels. Now go crazy:
`model.imagine(z, actions)` rolls out latent futures, `model.dream(frame,
actions)` decodes them to images, `train_on_env` / `train_on_data` train
your own worlds.

Try it with zero installs: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OpenSourceRulesz/tiny-jepa/blob/main/examples/quickstart_colab.ipynb)
— or drive it yourself in the [playable web demo](https://github.com/OpenSourceRulesz/tiny-jepa#playable-demo).

## What's inside

| Module | What it does |
|---|---|
| `TinyJEPA` | `encode` / `imagine` / `decode` / `dream` / `perceive_pellet` / `predict_reward` / `plan` / `save` / `load` |
| `train` | `train_on_env` (built-in world), `train_on_data` (your own trajectories) |
| `export_onnx` | Bit-accurate ONNX export for any runtime |
| `envs` | `SnakeWorld` (main: fixed apples, 8x8/32x32, 4 actions) + `OrbyWorld` (legacy 2D world) + `GymWrapper` |
| `checkpoints/orby_v1.npz` | Pretrained: ~8.6 pellets/episode vs ~0.2 random |
| `challenges/` | Quests. Start here if you want to make your mark |
| `tiny_jepa/bench` | **tiny-spatial**: 5-probe spatial-intelligence benchmark (SPEC.md) |

## tiny-spatial — does your world model understand space?

```python
from tiny_jepa.bench import run_benchmark
run_benchmark("tiny_jepa/checkpoints/orby_v1.npz").print()
```

Five probes — object permanence under occlusion, hallucination (does it
collapse to the dataset prior when blind?), surprise at expectation
violations, spatial memory across rooms, memory updates. The shipped
checkpoint scores **spatial_iq 0.501**: it notices surprises and limps
along under occlusion, but half-hallucinates when blind and can't do
rooms. Beat it.

## Hierarchical JEPA — two timescales

`tiny_jepa/hjepa.py` adds a slow level on top of the frozen fast model:
every 8 steps it picks a subgoal (pellet when visible, novel territory
or last-seen position when not) using a learned command-conditioned
forward model, then steers to it greedily with event-driven replans.

```python
from tiny_jepa import HierarchicalJEPA
hier = HierarchicalJEPA.load("tiny_jepa/checkpoints/orby_v1.npz",
                             "tiny_jepa/checkpoints/orby_hier_v1_slow.npz")
hier.plan(frame, agent_xy)   # drop-in for TinyJEPA
```

| | flat orby_v1 | hierarchical |
|---|---|---|
| clean pellets/ep | 8.85 | 6.55 |
| tiny-spatial IQ | 0.501 | **0.577** |
| P4 rooms | 0.20 ❌ | **0.30 ✅** |
| P5 memory update | 0.35 | **0.55** |

The tradeoff is principled: hierarchy costs a little reactive hunting
skill and buys spatial reasoning — rooms, exploration, last-seen
memory. Same story as H-JEPA vs flat JEPA in the literature.

## CEM planning — the Mode-2 primitive (and its honest failure)

`tiny_jepa/planning.py` ships `cem_plan()`: cross-entropy-method MPC that
optimizes a distribution over action sequences against the model's own
imagined futures — no ground-truth kinematics, the pure JEPA planning loop.

```python
from tiny_jepa import cem_plan
action = cem_plan(model, frame)   # ~35ms/step on CPU, pure numpy
```

The optimizer is proven correct (it finds the optimum against a known
reward landscape in `tests/test_planning.py`). Against orby_v1's learned
reward head it scores **0.0 pellets/episode** vs 8.8 for the greedy
controller — and that measurement is the point. Diagnosis: the reward head
separates eat/non-eat on real latents (0.86 vs 0.31) but collapses on
imagined latents, and imagined-score ranking carries no signal about true
outcomes (rank correlation +0.05). The planner is exonerated; the value
head is the suspect. Closing that gap is
[challenges/06-no-pellet-head.md](challenges/06-no-pellet-head.md) — the
most important open problem in the repo, and the leaderboard is empty.

## tiny-world — a generative world model (2D dreamer)

`tiny_jepa/worldgen/` dreams up brand-new playable worlds. A tiny
diffusion prior (~70k params, pure numpy) learns a distribution over
16×16 tile maps from procedural data — rooms, mazes, open arenas —
conditioned on style. The trick: it generates the *world description*,
not pixels, and a deterministic renderer draws it, so every dreamed
view is consistent by construction. No internet scraping: the toy
domain synthesizes infinite training data with a Python script.

```python
from tiny_jepa.worldgen import dream_world, WorldPrior

world = dream_world(style=1)   # a dreamed maze, playable, never existed
world.render()                 # 32x32 frame, same vocabulary as OrbyWorld
```

The planners play zero-shot in dreamed worlds — no retraining, the
world is new to everyone: **12 pellets/64 steps** in a dreamed
rooms-world (vs 8.85 in OrbyWorld). Perception is physics-grounded
(`detect_pellet`: the pellet is the only 1.0 blob besides the agent,
whose position is known) because the learned head never saw walls in
training and collapses on wall textures (2.7px → 47px error) — another
entry in the honest-limits ledger. Dreamed mazes remain unsolved
(0.0/ep): greedy can't path-find, which is exactly the next challenge.

Run it: `.venv/bin/python examples/dream_world.py` → `dream_play.gif`.

## tiny-inspatio — a *mode* of tiny-world: roam with memory

`tiny_jepa/worldgen/roam.py` is an original tiny implementation of the
InSpatio architecture ([WorldFM](https://arxiv.org/abs/2603.11911),
[INSPATIO-WORLD](https://arxiv.org/abs/2604.07209), Apache-2.0) —
explicit geometric anchors + persistent world memory +
frame-independent novel-view generation, miniaturized to 2D tile worlds.
Same tiny-world maps, experienced through a roaming 32×32 viewport
instead of a fixed top-down view.

The translation: their 6-DoF camera roaming becomes a 32×32 viewport
roaming over a dreamed 64×64 world; their implicit spatiotemporal
cache becomes `WorldMemory`, a persistent observed-tile map written as
the agent explores; their warped-guidance + validity mask becomes
`anchored_view()`, reprojecting known tiles into any novel camera
frame; their diffusion DiT becomes `ViewCompletion`, a tiny generative
model that hallucinates unseen tiles conditioned on the anchors. The
32×32 viewport is drop-in for the existing encoder — the world got
bigger, the agent's eyes stayed the same.

```python
from tiny_jepa.worldgen import dream_big_world, WorldMemory, ViewCompletion

world = dream_big_world(style=0)   # 64px roamable world, never existed
mem = WorldMemory()
frame, (x0, y0), _ = world.viewport()
mem.observe(world.map, x0, y0)     # the cache fills as you explore
partial, mask = mem.anchored_view(x0 + 16, y0)  # novel camera...
completed = vc.predict(partial, mask)           # ...hallucinated view
```

`.venv/bin/python examples/roam_demo.py` → `roam_belief.gif`: left is
what the camera sees, right is what the model *believes* — solid walls
are remembered geometry, lighter ones are anchored hallucinations.
Novel-view tile accuracy 95%, anchor fidelity 99%.

![roam demo: actual view vs. model's belief](examples/roam_belief.gif)

## tiny-marble — prompt-to-world 3D (separate package)

The 3D voxel world, prompt-to-world, and Taichi renderer now live in
**[tiny-marble](https://github.com/OpenSourceRulesz/tiny-marble)**
(`pip install tiny-marble`): "a dark cavern with lava" → walkable 3D world,
256×256 at 60-100 FPS with soft shadows and water reflections. tiny-jepa
stays pure-numpy, zero required dependencies.

## Challenges — make your mark

`challenges/` has concrete quests with success metrics, from "beat the
greedy planner" to "teach it object permanence." The leaderboard is empty.
Your move.

## SADL bridge — explicit H/Z sites and one-sided supply regularization

The encoder is split explicitly into **H** (post-ReLU final hidden activation,
`hidden_dim=64`) and **Z** (final linear projection, `latent_dim=32`):

```python
h, z = model.encode_with_hidden_batch(frames)   # same forward pass as encode_batch
# training: one-sided gradient at H never touches the output projection's
# ordinary gradients; no new parameters, checkpoint format unchanged
```

`tiny_jepa/sadl.py` implements the SADL supply bridge (`SADLRegularizer`,
`canonical_capacity`, `relative_excitation_capacity`, `effective_rank`) in pure
NumPy. Defaults follow paper v2 (arXiv:2611.21596v2), Eq. 3/5 mode counts
(`min(d, N-1)`) and Alg. 1 demand smoothing; `capacity_normalization="official_code"`
and `demand_smoothing="official_code"` reproduce the two differences in the
released `zju3dv/SADL` code. Enable it with both weights (Table 7):

```python
model = train_on_data(frames, actions, shaped, pellet_xy, agent_xy,
                      sigreg_weight=0.03, sadl_weight=0.01)
```

Minimal reproducible comparison + self-contained HTML/SVG report:

```bash
python examples/sadl_compare.py --out experiments/sadl_compare/results.json \
    --seeds 0,1,2,3,4,5,6,7,8,9
python examples/sadl_report.py experiments/sadl_compare/results.json \
    --out experiments/sadl_compare/report.html \
    --json-out experiments/sadl_compare/summary.json
```

Current 10-seed, 600-step, batch-128 OrbyWorld run (see the report for the
evidence boundary): SIGReg → SIGReg+SADL raises H effective rank
3.930 → 4.095 (↑, 10/10 seeds better), Z effective rank 2.607 → 2.644
(↑, 9/10), and supply k 0.193 → 0.200 (↑, 10/10). Task-side differences stay
within seed noise: one-step latent prediction MSE 0.2203 → 0.2210 (↓ desired,
3/10 better), pellet error 5.51 → 5.53 px (↓ desired, 4/10 better), and greedy
planning 5.97 → 6.27 pellets/episode (↑ desired, 6/10 better; baseline 6.32) —
representation-health changes are not passed off as task gains.

### v2 insertion site: predictor action-residual channel

A pre-registered 10-seed trial (`experiments/sadl_trial_v2/`) first showed the
previous encoder + predictor-latent insertion point failed (`pred_norm_mse`
1.1119 → 1.1635, 0/10 seeds better↑ desired for improvement↓; planning
0.3958 → 0.4333, 6/10, below the 0.75 validity floor). The minimal correction:
an opt-in residual predictor `z_next = z + delta` (`pred_residual=True`, same
parameters and checkpoint keys) and SADL at the new site `(H_pred, delta)`
with a scale-invariant `NormalizedSIGReg` demand (`pred_sadl_site="residual"`,
`lambda_D=0.03`, `lambda_S=0.01`):

```python
model = train_on_data(frames, actions, shaped, pellet_xy, agent_xy,
                      pred_residual=True, pred_sigreg_weight=0.03,
                      pred_sadl_weight=0.01, pred_sadl_site="residual")
```

Result: `ARCHITECTURE_ONLY` (see `experiments/sadl_trial_v2/report.md`). The
residual architecture reduces `pred_norm_mse` 1.1119 → 1.0220 (↓ desired,
10/10 seeds, p=0.00098), but adding SADL at the new site gives no stable
increment over the same-architecture control (`residual` 1.0220 vs
`sadl_residual` 1.0266 ↓ desired; 4/10 better, p=0.73). Planning stays below
its 0.75 floor (0.4375 → 0.4875 ↑ desired, 6/10, p=0.20). Residual-channel
effective rank rises 8.72 → 12.22 (↑) and the bridge is active, but this
representation-health change is not passed off as a task gain.

### v3 screening: rollout scaling fix and action-signal bottleneck

`_rollout_branch` now scales all rollout gradients consistently with the
returned H-averaged loss (`1/H`, and `rollout_weight` on the MSE term on both
encoder and predictor sides); `rollout_steps=0` and default paths are bitwise
unchanged. A pre-declared 3-seed screening (`experiments/sadl_trial_v3/`,
seeds 103–105) compared `residual`, `rollout` (`rollout_steps=4`), and
`rollout_sadl_residual`. Result: **`NO_GO`** — SADL on top of rollout worsens
`pred_norm_mse` on 3/3 seeds (0.9996 → 1.0164 ↓ desired) and lowers planning
(0.5278 → 0.4306 ↑ desired, below the 0.75 floor), even though residual-channel
effective ranks and SADL geometry losses improve. Rollout itself improves
`pred_norm_mse` directionally (1.0271 → 0.9996 ↓ desired, 3/3 seeds), but
action-explained latent variance stays below 1% (0.35% → 0.44%), so the next
step is an opt-in action-conditioned auxiliary objective on `H_pred` before
re-testing SADL. No formal seeds 0–9 were run for v3.

### v4 action-conditioned auxiliary head (`action_aux`)

`train_on_data(..., action_aux=True, action_aux_weight=0.1)` adds an opt-in
linear 5-class action head on the predictor's final hidden activation
`H_pred` (the same site SADL's supply term writes to; the default
`action_aux_site="h_pred"`), trained with cross-entropy on both the
single-step predictor branch and every unrolled rollout step
(`action_aux_weight` default `0.1`, `action_aux=False` default).
The head lives on the trainer, not on the model: no model parameters or
checkpoint keys change, it is never used at evaluation/planning time, and
`action_aux=False` keeps the default, residual+SADL, rollout and
rollout+SADL paths bitwise identical (golden parameter hashes in
`tests/test_sadl_v2.py`).

Pre-declared 3-seed screening (`experiments/sadl_trial_v4/`, seeds 106–108)
compared `rollout`, `rollout_action_aux`, and
`rollout_action_aux_sadl_residual`. Result: **`NO_GO`** — `action_aux` raises
`predictor_action_to_state_variance_ratio ↑` (0.0031 → 0.0079, 3/3 seeds) and
`action_explained_latent_variance_fraction ↑` (0.47% → 0.72%, 3/3 seeds) but
misses the pre-declared +1 percentage point delta and 1% mean bars, while
worsening `pred_norm_mse ↓` (1.0367 → 1.1042) and `pellets/episode ↑`
(0.3472 → 0.2361) against `rollout`. Adding SADL at the residual site recovers
directionally on `pred_norm_mse ↓` (1.1042 → 1.0734, 2/3 seeds) and
`pellets/episode ↑` (0.2361 → 0.3889, 2/3 seeds) but stays below the 0.75
floor and fails the pre-declared 3/3 route and non-inferiority gates. No
formal seeds 0–9 were run for v4.

### v5 inverse-dynamics action_aux site (`encoder_transition`)

`train_on_data(..., action_aux=True, action_aux_site="encoder_transition")`
(or `train_on_env`) selects a second opt-in site for the same trainer-owned
linear action head: an inverse-dynamics head `Linear([z_t, z_{t+1}] → a_t)`
(64 → 5 at the default `latent_dim=32`, initialized with seed 0) trained
with cross-entropy on the sampled single-step transition `(ft, fa, fn)`.
`z_t` and `z_{t+1}` come from the online encoder; gradients enter **both**
sides through that encoder (no stop-grad on either side), while the EMA
target encoder is still used only for the JEPA MSE target. It is applied
once per step and is not applied to unrolled rollout `H_pred` steps.
`action_aux_site` defaults to `"h_pred"`; `action_aux=False` keeps all
existing paths bitwise identical and the `"h_pred"` path is bitwise
unchanged from v4 (golden parameter hashes in `tests/test_sadl_v2.py`).
The head adds no model parameters or checkpoint keys and is unused at
evaluation/planning time. `action_aux_stop_grad_z_t=True` (opt-in, v6,
requires the `"encoder_transition"` site) keeps `[z_t, z_{t+1}]` as the head
input but detaches the `z_t` half: action-auxiliary gradients then enter the
online encoder only through `z_{t+1}` (frame `t+1`). The default
`action_aux_stop_grad_z_t=False` keeps the v5 both-sides path and every
earlier path bitwise unchanged (golden parameter hashes in
`tests/test_sadl_v2.py`).

Pre-declared 3-seed screening (`experiments/sadl_trial_v5/`, seeds 109–111)
compared `rollout`, `rollout_action_aux_encoder_transition`, and
`rollout_action_aux_encoder_transition_sadl_residual`. Result: **`NO_GO`** —
the encoder-transition head raises `action_explained_latent_variance_fraction ↑`
on 3/3 seeds (0.70% → 0.89%) but misses the pre-declared +1 percentage point
delta and 1% mean bars (head accuracy ends at 41%–48%, CE 1.34–1.40), while
`pred_norm_mse ↓` degrades against `rollout` (1.0233 → 1.0561, Δ −0.0329
beyond the −0.02 non-inferiority tolerance) and `pellets/episode ↑` drops
(0.4722 → 0.4306). Adding SADL at the residual site improves `pred_norm_mse ↓`
on only 1/3 seeds (1.0561 → 1.0545, mean Δ +0.0016) and `pellets/episode ↑`
to 0.4861 (2/3 strictly up, 1/3 flat; still below the 0.75 floor), so neither
route gate nor the candidate-vs-rollout non-inferiority gate passes. No
formal seeds 0–9 were run for v5.

Pre-declared 3-seed screening (`experiments/sadl_trial_v6/`, seeds 112–114)
compared `rollout`, `rollout_action_aux_encoder_transition_stop_gt_z_t`, and
`rollout_action_aux_encoder_transition_stop_gt_z_t_sadl_residual`. Result:
**`NO_GO`** — the `z_t`-side stop-grad removes the v5 prediction regression
(`rollout_action_aux_encoder_transition_stop_gt_z_t` beats `rollout` on
`pred_norm_mse ↓`, 1.0210 → 0.9975, 3/3 seeds, Δ +0.0235; `pellets/episode ↑`
0.3611 → 0.3889; both G2 guards pass), but `action_explained_latent_variance_fraction ↑`
only moves 0.44% → 0.56% (2/3 seeds up, head accuracy 38%–45%) so G_aux fails,
and SADL@residual on top worsens `pred_norm_mse ↓` on 3/3 seeds (0.9975 →
1.0131, Δ −0.0156) with `pellets/episode ↑` 0.3889 → 0.3750 (G1-P/Q fail).
No formal seeds 0–9 were run for v6; the v6 report gives the v1–v6 failure
mechanism judgment and the next-direction minimal proposal (action-swap
counterfactual predictor loss).

### v7 action-swap counterfactual predictor loss (`pred_action_swap`)

`train_on_data(..., pred_action_swap=True, action_swap_weight=0.1,
action_swap_tau=1.0)` (or `train_on_env`) adds an opt-in 5-class InfoNCE loss
on the residual predictor, applied once per step to the sampled single-step
transition `(ft, fa, fn)`. From the online latent `z_t = enc(ft)`, all 5
candidate actions are fed through the residual predictor
`pred(z_t, one_hot(a))`, giving 5 predicted next latents; the positive is the
true next EMA target-encoder latent `z*_next = enc_tgt(fn)` (stop-grad), and
the 4 other candidate actions are negatives. Logits are
`-||pred(z_t, a) - z*_next||^2 / tau` (squared error summed over latent
dimensions), the loss is the batch-mean cross-entropy, weighted by
`action_swap_weight`. Gradients flow through the predictor (all layers, all 5
candidate forwards) and the online encoder `z_t` only; the EMA target encoder
is never differentiated, and the loss is not applied to the unrolled rollout
branch. It requires `pred_residual=True`, adds no model parameters or
checkpoint keys, and is unused at evaluation/planning time. Default
`pred_action_swap=False` keeps every existing path bitwise unchanged (golden
parameter hashes in `tests/test_sadl_v2.py`; analytic gradients checked
against finite differences for the loss, the sampled transition, and the full
step).

Pre-declared 3-seed screening (`experiments/sadl_trial_v7/`, seeds 115–117)
compared `rollout`, `rollout_action_swap`, and
`rollout_action_swap_sadl_residual`, with the G_swap absolute threshold
`GAP_ABS = 0.02` calibrated on v6 held-out data only (v6 seeds 112–114
retrained, reproduced with loss diff 0.0). Result: **`NO_GO`** —
`pred_action_swap` raises `predictor_action_swap_mse_gap ↑` on 3/3 seeds
(0.0072 → 0.0109, +50.9% relative; normalized gap 3.12% → 4.95%) and ends
training at 47%–49% 5-class accuracy, but the gap mean misses `GAP_ABS = 0.02`
(54.5% of the bar) and `action_explained_latent_variance_fraction ↑` only
moves 0.52% → 0.62% (2/3 seeds), so G_swap fails; B also worsens
`pred_norm_mse ↓` 3/3 seeds vs `rollout` (0.9869 → 1.0274, G2-b fails), and
SADL@residual on top improves `pred_norm_mse ↓` 3/3 seeds but only by
+0.0124 < 0.02 while `pellets/episode ↑` drops 0.5833 → 0.3194 (C mean 0.3194
< 0.75, G1-P/Q fail); C vs `rollout` also worsens `pred_norm_mse ↓`
(Δ −0.0281 beyond −0.02) and `pellets/episode ↑` (Δ −0.1944), so G2-a fails.
Per the pre-declared branch, SADL integration
iterations stop here and the next step is diagnosing the planning/value-head
and prediction bottlenecks. No formal seeds 0–9 were run for v7.

### Bottleneck decomposition diagnostic (v7 replay, seeds 115–117; NOT formal results)

After the v7 `NO_GO`, `examples/sadl_bottleneck_diag.py` replayed the
three frozen v7 arms on seeds 115–117 (deterministic: train-loss diff 0.0,
6 latent-geometry metric diffs 0.0, planning pellets diff 0.0, per-episode
pellets exact on 9/9 runs; all 30 historical sha256 hashes unchanged) and
decomposed the planning failure without training any new variant or using
new seeds. Protocol (written before running):
`experiments/sadl_bottleneck_diag/protocol.md` (sha256
`0dd7e78b507b8c3bbfa6cf185615f0c03e09fdd0bbe42ab211b7235183218d1d`);
raw results: `experiments/sadl_bottleneck_diag/diagnostics.json`
(`diagnostic_only: true`, sha256
`fe22332f1a896970ec1f06d98c82ed7b38bfcb2be4cb03bb1cfa149b3f8a8a6e`);
log: `diagnostics.log`; report: `experiments/sadl_bottleneck_diag/report.md`.

Result: **dual primary bottlenecks — predictor failure + objective misalignment**
(strict pooled `pellets/episode ↑` 0.4722±0.1804). Replacing only the predictor
with true dynamics while keeping the same learned value head
(`true_dyn_learned_value_cem`, oracle, not deployable) raises it to
2.0185±0.4478 (4.28×; 9/9 paired seeds). Predictor evidence: h1
`pred_norm_mse ↓` 1.0349–1.0720, `action_swap_gap_h ↑` 0.0074–0.0108 on h1,
planning-state `pred_next_norm_mse_env ↓` 1.63–2.35,
`argmax_agreement_vpred_vs_vtrue ↑` 0.155–0.168 (<0.20 chance), and
`value_rollout_corr ↑` decay 0.43→~0 by h8 while `value_real_future_corr ↑`
stays 0.55–0.58. Objective evidence: true-dynamics+true-nearness CEM only
0.2917 pellets/episode vs true-reward CEM 1.4583 and true 1-step reward
greedy 11.0000; `chosen_reward_when_any_rate ↑` 0.1558 (<0.20 random),
`planner_reward_rate ↑` 0.0074 vs `oracle_any_reward_rate ↑` 0.0523.
Value-head capacity/probes are not the main limit (real-next corr 0.54–0.57 vs
strong probes 0.60–0.63; imag1 corr 0.42–0.43 below copy 0.44–0.48); CEM is a
secondary amplifier (dense-nearness CEM 0.2917 > nearness greedy 0.0417, but
sparse-reward CEM 1.4583 << reward greedy 11.0); the task is solvable.

Historical gap: commit `a049e57` adds `action_swap`/`action_swap_acc` to
`HISTORY_KEYS` in `examples/sadl_v2_compare.py` and
`examples/sadl_trial_compare.py` with a test in `tests/test_sadl_v2.py`.
The frozen v7 `experiments/sadl_trial_v7/screening.json` is not rewritten
(sha256 remains
`458e66552cef7c2292d5d2c8b17ed7d5257e5d3d023c0252d1815c358e5c2c9f`);
old results are not backfilled.

The report proposes **one** minimal next action, not implemented or run this
round: expose the existing pre-action-trained `nets["reward"]` to the strict
planner with corrected pre-action indexing and score
`Σ R(z_t,a_t) + 1.0·Σ V(z_t)` (control arms `value_only`, `reward_only`,
candidate `value_plus_reward`; fresh seeds 118–120; pre-registered gates in
`report.md`). No formal seeds 0–9 were run; v7 `NO_GO` stands. That action
was subsequently implemented and screened in the next section (result:
`NO_GO`).

Reproduce diagnostic (takes ~425 s):

```bash
/c/ProgramData/miniforge3/python examples/sadl_bottleneck_diag.py \
  --out experiments/sadl_bottleneck_diag/diagnostics.json \
  --overwrite --seeds 115,116,117 \
  2>&1 | tee experiments/sadl_bottleneck_diag/diagnostics.log
```

Tests: `tests/test_sadl_bottleneck_diag.py` (9 tests) plus the related SADL/
model/planning suites: 119 passed, 1 skipped.

### Planner scoring screen (seeds 118–120; screening **`NO_GO`**, NOT formal results)

Commit `f243947` added the strict-CEM scoring arms requested by the
diagnostic report: `value_only` (`Σ_{t=1..H} V(z_t)`), corrected pre-action
`reward_only` (`Σ_{t=0..H-1} R(z_t,a_t)`, fixing the old post-action
`z_{t+1}` indexing), and `reward_plus_value` (fixed `β=1.0`, `γ=1.0`);
`_PlanningModelView` now exposes `nets["reward"]` only when
`allow_reward=True` and keeps all other heads/attributes forbidden with
`PermissionError`. Old `value`/`goal` default paths are golden-tested
unchanged.

Pre-registered protocol (`experiments/planner_scoring_screen/protocol.md`,
sha256 `cc97aa54a3596aa4d6ae65bb209717bee0450f27725b76fb77e04c5eb3c4e5de`)
and script (`examples/planner_scoring_screen.py`, sha256
`d44513e9b43328caf5302adbc9f3ea85a7046ca3d407f836c8b7ba1321fa846a`) were
committed before running seeds 118–120 (commit `85fb5c7`). Raw results:
`experiments/planner_scoring_screen/screening.json` (sha256
`e1b26157c0d681470e8a6bc66b8e9a4c586be40d4b846c9ab9c3af799630fd3d`,
`screening_only: true`, `formal_results: false`) and `screening.log`; report:
`experiments/planner_scoring_screen/report.md`.

Result: **`NO_GO` (`main_gate_failed`)** — G0 and G_pre pass, G_main fails.
G0: 3/3 models, 3/3 value heads, 9/9 planning runs completed, no
errors/NaN/timeout, wall `58.2564 s ≤ 900 s`, 36/36 historical hashes
unchanged before/after, strict-view permission 3/3 passed. G_pre (held-out
1024 real transitions, pre-action input): 3/3 `corr ↑`
(`0.3663/0.4110/0.2360 > 0`) and `AUC ↑` (`0.8149/0.8309/0.7292 > 0.5`)
pass, but `R² ↑` is negative (`-0.400/-0.372/-0.745`, poor calibration).

G_main, paired seeds 118/119/120, `pellets_per_episode ↑`:
A `value_only` `[0.2917, 0.3750, 0.4583]` (mean `0.3750 ± 0.0833`);
B `reward_only` `[0.1667, 0.1667, 0.2500]` (mean `0.1944 ± 0.0481`);
C `reward_plus_value` `[0.2083, 0.4167, 0.3750]` (mean `0.3333 ± 0.1102`).
C is above A on only 1/3 seeds (requires 3/3), mean paired diff `-0.0417`
(requires `≥ 0.25`), candidate mean `0.3333` (requires `≥ 0.75`); C ≥ B passes
(3/3). `mean_distance_px ↓`: A `15.4458 ± 0.7591` < C `17.6252 ± 1.0462` <
B `17.9336 ± 2.0451` (smaller better). Reward arms shift actions toward
left/right (B 73.1%, C 62.4% vs A 31.5% reference shares) and degrade
distance, while C recovers `+0.1389 ↑` mean pellets over B but not over A.
No β/horizon/threshold tuning, no expansion, and **formal seeds 0–9 were
not run**; v7/frozen history hashes remain unchanged.

Next independent pre-registered action (proposed in
`experiments/planner_scoring_screen/report.md` §5, **not implemented or run
this round**): align predictor training targets to a stop-gradient online
encoder (`pred_target="online_stop_grad"` vs default EMA target) with strict
`value_only` scoring on fresh seeds 121–123, predictor gates before planning,
and a separate frozen protocol.

Reproduce screening (deterministic; pure numpy; ~58 s):

```bash
/c/ProgramData/miniforge3/python examples/planner_scoring_screen.py \
  --out experiments/planner_scoring_screen/screening.json \
  2>&1 | tee experiments/planner_scoring_screen/screening.log
```

Tests: `tests/test_planner_scoring_screen.py` (15 tests),
`tests/test_planning_latent.py` (17 tests), plus existing SADL/model/planning
suites.

### Predictor-target screen (seeds 121–123; screening **`NO_GO`**, NOT formal results)

Commit `d901bf7` added opt-in `pred_target="online_stop_grad"` alongside the
default `pred_target="ema"` (default path bitwise unchanged, golden-tested;
target forward is stop-grad, no new parameters/checkpoint keys) plus
`tiny_jepa.train.latent_geometry_diagnostics` for online H/Z and EMA-target Z
effective rank, top-eigen share, centered-energy fraction and RMS.

Pre-registered protocol (`experiments/pred_target_screen/protocol.md`, sha256
`e03332c38ac4bc375ea0fe61816133910c4db39e2e8a889c273f18c54838ac6c`) and
script (`examples/pred_target_screen.py`, sha256
`4cc41405c6102e2ffa5febc864f72525fc12d9243ba68e163184ea279c870fcb`) were
committed before running seeds 121–123 (commits `ca63ca5`, `b071545`). Raw
results: `experiments/pred_target_screen/screening.json` (sha256
`baeb73342387ab1fde4bec284ab4f258f09c0de25b6cc2081412bba2b1870b86`,
`screening_only: true`, `formal_results: false`) and `screening.log`; report:
`experiments/pred_target_screen/report.md`.

Result: **`NO_GO` (`predictor_gate_failed`)** — G0 passes (6/6 models, 6/6
value heads, no errors/NaN/timeout, wall `77.1533 s ≤ 900 s`, strict
value-only permission 6/6, 42/42 frozen hashes unchanged, protocol/script
sha256 recorded), G_pred fails (8/20 sub-criteria), and G_plan was not
evaluated because planning is skipped after a G_pred failure. No formal seeds
0–9 were run and no threshold/hyper-parameter/arm was tuned.

Paired seeds 121/122/123, A `ema` vs B `online_stop_grad` (mean ± sample std,
directions in metric names):

| metric | A `ema` | B `online_stop_grad` |
|---|---:|---:|
| `pred_norm_mse_h1 ↓` | `1.0669 ± 0.0865` | `1.0127 ± 0.0415` (3/3 lower, mean diff `0.0541 ≥ 0.05`: pass) |
| `pred_norm_mse_h4 ↓` | `0.9812 ± 0.2873` | `0.9782 ± 0.1605` (only 1/3 lower, mean diff `0.0030 < 0.05`: fail) |
| `action_swap_gap_h1 ↑` | `0.00549 ± 0.00320` | `0.00258 ± 0.00214` (0/3 higher, floor `0.02`: fail) |
| `action_swap_gap_h4 ↑` | `0.00672 ± 0.00852` | `0.00283 ± 0.01602` (2/3 higher: fail) |
| `value_rollout_corr_h1 ↑` | `0.3608 ± 0.0077` | `0.3374 ± 0.0647` (2/3 higher, floor `0.45`: fail) |
| `value_rollout_corr_h4 ↑` | `0.0801 ± 0.0276` | `0.0162 ± 0.0117` (0/3 higher, floor `0.20`: fail) |
| `online_z_effective_rank ↑` | `1.506 ± 0.471` | `1.589 ± 0.374` (floors/retention pass) |
| `online_z_centered_energy_fraction ↑` | `0.7049 ± 0.1256` | `0.3816 ± 0.1669` (B seed 121 `0.1964 < 0.25` and retention 0/3: fail) |
| `ema_z_centered_energy_fraction ↑` | `0.6991 ± 0.1252` | `0.3788 ± 0.1597` (B seed 121 `0.1946 < 0.25`: fail) |

Planning results are absent by protocol (`arms.*.runs = []`,
`planning_failure_counts.skipped_gate_failed = 6`, `G_plan_evaluated =
false`); no `pellets_per_episode ↑` or `mean_distance_px ↓` was measured for
seeds 121–123. `online_stop_grad` improved only h1 normalized prediction
error marginally, with no h4/action-conditioning/value-on-rollout gain and a
centered-energy geometry floor failure at seed 121; do not tune the same
target or expand to formal seeds.

Reproduce screening (deterministic; pure numpy; ~77 s):

```bash
/c/ProgramData/miniforge3/python examples/pred_target_screen.py \
  --out experiments/pred_target_screen/screening.json \
  2>&1 | tee experiments/pred_target_screen/screening.log
```

Tests: `tests/test_pred_target.py` (5 tests),
`tests/test_pred_target_screen.py` (35 tests), plus existing
SADL/model/planning/planner-scoring suites.

### Action-bias residual screen (seeds 124–126; screening **`NO_GO`**, NOT formal results)

Commit `d77d664` added opt-in `action_bias=True` for the residual predictor:
`delta(z, a) = MLP(z, a) + E[a]`, with a zero-initialized `(n_actions,
latent_dim) = (5, 32)` table `E` (`ActionBiasResidualMLP`). The default
`action_bias=False` path is bitwise unchanged (golden hashes tested); only
`action_bias=True` adds `pred.action_bias` (+160 parameters: 219,461 → 219,621,
+0.0729%) and serializes `"action_bias": true` in the checkpoint config.

Pre-registered protocol (`experiments/action_bias_screen/protocol.md`, sha256
`1f79a92b7795afd187c01e363962fff541f09f3e1e858f7be7d30a8953db906d`) and
script (`examples/action_bias_screen.py`, sha256
`bcc9f3a195d280d9c76b49d335d00f90e15fd2138aef64c361372fd67f292e65`) were
committed before running seeds 124–126 (commits `8eb5acb`, `615c869`). Raw
results: `experiments/action_bias_screen/screening.json` (sha256
`c164b25a9f214574a679b12be24decb477a1982fcdf017e95c1941cb27befcd6`,
`screening_only: true`, `formal_results: false`) and `screening.log`; report:
`experiments/action_bias_screen/report.md`.

Result: **`NO_GO` (`predictor_gate_failed`)** — G0 passes (6/6 models, 6/6
value heads, no errors/NaN/timeout, wall `80.7446 s ≤ 900 s`, strict
value-only permission 6/6, 48/48 frozen hashes unchanged, protocol/script
sha256 recorded), G_pred fails (10/20 sub-criteria), and G_plan was not
evaluated because planning is skipped after a G_pred failure. No formal seeds
0–9 were run and no structure/threshold/hyper-parameter/arm was tuned.

Paired seeds 124/125/126, A `action_bias=False` vs B `action_bias=True`
(mean ± sample std, directions in metric names):

| metric | A `no_action_bias` | B `action_bias` |
|---|---:|---:|
| `pred_norm_mse_h1 ↓` | `1.0260 ± 0.0184` | `1.0228 ± 0.0256` (2/3 lower, mean diff `0.0032 < 0.05`: fail) |
| `pred_norm_mse_h4 ↓` | `0.8941 ± 0.0340` | `0.8999 ± 0.0316` (1/3 lower, mean diff `-0.0059`: fail) |
| `action_swap_gap_h1 ↑` | `0.00430 ± 0.00189` | `0.00575 ± 0.00309` (3/3 higher but floor `0.02`: fail) |
| `action_swap_gap_h4 ↑` | `-0.00040 ± 0.01675` | `-0.00310 ± 0.01376` (1/3 higher: fail) |
| `value_rollout_corr_h1 ↑` | `0.3942 ± 0.0333` | `0.3461 ± 0.0427` (0/3 higher, floor `0.45`: fail) |
| `value_rollout_corr_h4 ↑` | `0.0992 ± 0.0194` | `0.0630 ± 0.1031` (1/3 higher, floor `0.20`: fail) |
| `online_z_effective_rank ↑` | `1.777 ± 0.473` | `1.853 ± 0.599` (floors/retention pass) |
| `online_z_centered_energy_fraction ↑` | `0.6271 ± 0.0734` | `0.6328 ± 0.0784` (floors/retention pass) |
| `online_z_rms` ↔ (scale reference) | `1.572 ± 0.183` | `1.552 ± 0.199` (retention pass) |

All geometry floors and retention checks pass (no collapse). In B, the added
table `E` is trained at every seed (5/5 rows non-zero, `total_l2 ↓ =
0.4562 / 0.4454 / 0.4365`, `max_abs ↓ = 0.0804 / 0.0914 / 0.0872`), yet it
does not convert into consistent h1/h4 prediction, action-conditioning or
value-on-rollout gains. Planning results are absent by protocol
(`planning_failure_counts.skipped_gate_failed = 6`, `G_plan_evaluated =
false`); no `pellets_per_episode ↑` or `mean_distance_px ↓` was measured for
seeds 124–126. Per the pre-declared failure branch, stop tuning this structure
and do not expand to formal seeds 0–9.

Reproduce screening (deterministic; pure numpy; ~81 s):

```bash
/c/ProgramData/miniforge3/python examples/action_bias_screen.py \
  --out experiments/action_bias_screen/screening.json \
  2>&1 | tee experiments/action_bias_screen/screening.log
```

Tests: `tests/test_action_bias.py` (6 tests),
`tests/test_action_bias_screen.py` (36 tests), plus existing
SADL/model/planning/planner-scoring/predictor-target suites.

### Post-hoc simplified baseline re-analysis (seeds 0–9; user-requested, NOT pre-registered verdict)

This is a **post-hoc, user-requested simplified reading** of the already frozen
formal 10-seed v1/v2 results (`experiments/sadl_trial/results.json` and
`experiments/sadl_trial_v2/results.json`). No retraining, no re-evaluation,
and no change to frozen JSON, reports or original verdicts (v1 `FAIL`, v2
`ARCHITECTURE_ONLY`). Criterion under this simplified reading: compare the
mean of each arm's two primary metrics against `baseline` only — `0.75`
planning floor, Gate B incremental requirement, p-values and per-seed counts
are background only, not pass thresholds. Improvement-direction mean
difference: `pred_norm_mse ↓` = `baseline_mean − arm_mean`; `latent_value_cem_pellets_per_episode ↑` =
`arm_mean − baseline_mean` (positive = better than baseline).

| Arm | `pred_norm_mse ↓` mean ± std | Δ vs baseline (↑ better) | seeds improved (background) | `pellets/episode ↑` mean ± std | Δ vs baseline (↑ better) | seeds improved (background) | Better on both means? |
|---|---:|---:|---:|---:|---:|---:|---|
| v1 `baseline` | `1.1119 ± 0.0473` | 0 | — | `0.3958 ± 0.1062` | 0 | — | baseline |
| v1 `sadl` | `1.1635 ± 0.0417` | `-0.0517` | `0/10` | `0.4333 ± 0.1834` | `+0.0375` | `6/10` | No (prediction worse, planning better) |
| v2 `baseline` | `1.1119 ± 0.0473` | 0 | — | `0.3958 ± 0.1062` | 0 | — | baseline |
| v2 `residual` (no SADL) | `1.0220 ± 0.0250` | `+0.0899` | `10/10` | `0.4375 ± 0.2267` | `+0.0417` | `6/10` | Yes (architecture control) |
| v2 `sadl_residual` | `1.0266 ± 0.0266` | `+0.0853` | `10/10` | `0.4875 ± 0.1390` | `+0.0917` | `7/10` | Yes |

Under the simplified mean-only criterion, v2 `sadl_residual` is better than
`baseline` on both primary metric means (v1 `sadl` only on planning;
prediction is worse). **Boundary:** this is an overall gain of the added
pipeline relative to baseline, **not SADL-attributable**: v2 `residual`
already improves prediction by `+0.0899` (10/10 seeds), slightly more than
`sadl_residual`'s `+0.0853`, and the frozen Gate B increment `residual → sadl_residual`
is `-0.004627` on `pred_norm_mse ↓` (4/10 seeds improved) and `+0.0500` on
`pellets/episode ↑` (6/10 seeds improved). Later screening runs (seeds ≥103)
have no same-seed `baseline` arm, so the old seeds 0–9 baseline must not be
stitched across seeds for comparison. Full tables, per-seed diffs, source
sha256 and limits: `experiments/simple_baseline_reanalysis/report.md`.

### Seeds 127–129 simplified two-arm planning recheck (user-requested; **`SADL_PLANNING_EFFECTIVE`**)

Post-hoc, user-requested simplified recheck — **not** a re-run or rewrite of
the v2 pre-registered verdict (v1 `FAIL` and v2 `ARCHITECTURE_ONLY` on seeds
0–9 remain frozen and unchanged). Protocol
(`experiments/sadl_planning_recheck/protocol.md`, sha256
`f1f1049ba36570cedc4a656c3bb76e08b93fd007404f24a10e094a25840cf484`), script
(`examples/sadl_planning_recheck.py`, sha256
`40d892bcd4ba1aedcc61104edd684ce87fbe53d23c25bc48af52db38e1300533`) and tests
(`tests/test_sadl_planning_recheck.py`, 8 passed) were committed before running
(`6f6f216`). Only two arms on fresh seeds 127–129 with the frozen v2 config
(600 steps, batch 128, lr 3e-4, same data/held-out/value-head seeds, strict
latent-value CEM planning 24×64, horizon 4 / 64 samples / 16 elite / 3 iters);
no `baseline` arm, no tuning, no cross-seed stitching. Sole criterion: mean
`latent_value_cem_pellets_per_episode ↑` of `sadl_residual` > `residual`
(strict >, tie tolerance `1e-12`); no `0.75` floor, no p-value or per-seed
threshold; `pred_norm_mse ↓` is diagnostic only.

| Arm (seeds 127–129, n=3) | `pellets/episode ↑` mean ± std | Δ vs `residual` (↑ better) | seeds improved (background only) | `pred_norm_mse ↓` mean ± std (diagnostic) |
|---|---:|---:|---:|---:|
| `residual` | `0.2500 ± 0.1443` | 0 | — | `1.0416 ± 0.0423` |
| `sadl_residual` | `0.4722 ± 0.1049` | **`+0.222222`** | `3/3` | `1.0327 ± 0.0357` |

**Decision: `verdict = SADL_PLANNING_EFFECTIVE`, `sadl_planning_effective = true`**
(mean `0.4722 > 0.2500`, mean difference `+0.222222 > 0`): under the
user-requested simplified criterion, SADL is judged effective for planning
on seeds 127–129. Background only: exact one-sided sign-flip p = `0.125`;
both means are below the old `0.75` floor, which is not used here. Diagnostic
`pred_norm_mse ↓` improved by `+0.008910` (2/3 seeds improved) and
`mean_distance_px ↓` by `+0.524653` (2/3 seeds improved). Boundary: 3 fresh
seeds, mean-only simplified criterion, not statistical significance and not a
replacement of the frozen pre-registered verdicts; no data/steps/capacity
extension was run. Raw results: `experiments/sadl_planning_recheck/results.json`
(sha256 `b9d37bf878af6f818dcc97d4258636601e1c4c3aaa1d81a730ef602052b0c1d9`),
log `run.log` (sha256 `1c1ad5c79b456a1d46f0cb6d708e4985f4b7acebd3906eaa2460b970764fd8c4`),
report `experiments/sadl_planning_recheck/report.md`.

### Seeds 130–132 training-budget check (user-requested; **`SADL_ADVANTAGE_MAINTAINED_ALL_BUDGETS`**; longer training did not improve planning)

Post-hoc, user-requested training-budget check on fresh seeds 130–132 — **not**
a rewrite of the frozen v2 verdict (v1 `FAIL` and v2 `ARCHITECTURE_ONLY` remain
unchanged). Protocol (`experiments/sadl_budget_compare/protocol.md`, sha256
`4e23446430770cf5d1983301e51a2dd54ca6ba19b2d596be30fa555f330a96dc`), script
(`examples/sadl_budget_compare.py`, sha256
`b85bc0612654d063a472cf2c5ec99ef39f163c8b140c45c426950cbce89cdf2b`) and tests
(`tests/test_sadl_budget_compare.py`, 7 passed) were committed before running
(`b04a252`). Two arms (`residual`, `sadl_residual`) × 3 seeds × 3 training
budgets (`600, 1200, 2400` steps) = 18 runs; only `steps` varies from the
frozen v2 config (batch 128, lr 3e-4, same data/held-out/value-head seeds,
strict latent-value CEM planning 24×64, `plan_seed=9000`). A separate 2-run
health check (seed 130, `sadl_residual`, 1200/2400) passed and reproduced the
formal seed-130 runs exactly (max metric diff `0.0`). Sole primary metric:
mean `latent_value_cem_pellets_per_episode ↑` per budget and its
600→1200→2400 trend; no `0.75` floor, no p-value or per-seed-count gate;
`pred_norm_mse ↓` and copy baseline are diagnostic only.

| Steps | Arm (n=3) | `pellets/episode ↑` mean ± std | Δ `sadl_residual − residual` (↑ better) | `pred_norm_mse ↓` mean ± std (diagnostic) |
|---:|---|---:|---:|---:|
| 600 | `residual` | `0.3611 ± 0.0481` | 0 | `1.0167 ± 0.0242` |
| 600 | `sadl_residual` | `0.5694 ± 0.1577` | **`+0.208333`** | `1.0212 ± 0.0244` |
| 1200 | `residual` | `0.2917 ± 0.0833` | 0 | `1.0230 ± 0.0413` |
| 1200 | `sadl_residual` | `0.3194 ± 0.0636` | **`+0.027778`** | `1.0134 ± 0.0524` |
| 2400 | `residual` | `0.3056 ± 0.1684` | 0 | `1.2641 ± 0.1186` |
| 2400 | `sadl_residual` | `0.4583 ± 0.2732` | **`+0.152778`** | `1.3638 ± 0.2435` |

**Decision: `SADL_ADVANTAGE_MAINTAINED_ALL_BUDGETS`** — the mean SADL advantage
is positive at all three budgets (`+0.208333`, `+0.027778`, `+0.152778`), though
non-monotonic and smaller at 1200 steps (2/3 seeds improved at 1200 and 2400).
Longer training did **not** improve planning: both arms are non-monotonic and
lower at 2400 than 600 (`residual -0.055556`, `sadl_residual -0.111111`;
`longer_training_improves_planning_600_to_2400_by_arm = false` for both), so
low step count is not supported as the main bottleneck within this grid.
Diagnostically, `pred_norm_mse ↓` means are `>1` at every budget/arm (only
`1/3` seeds `<1` at 600 and 1200, `0/3` at 2400), so the predictor does not beat
the copy baseline on average and the gap worsens at 2400. Raw results:
`experiments/sadl_budget_compare/results.json` (sha256
`22c128c8d0689d3b13a3048ae328956cdba5ef7dd84ff5b2471f8591631451bb`), log
`run.log` (sha256
`37c866b7e751b19f937f9ddb620418b6ee837c46561ebfc2d3ddfc30d1c7565f`), figure
`experiments/sadl_budget_compare/budget_planning_summary.png`, tables
`summary_table.csv` / `per_seed_metrics.csv`, health check
`healthcheck.json` (sha256
`2612bfcf2aae0d7c9036cd1bc9fc721324117ed88a031263d63dbbef04c04558`), report
`experiments/sadl_budget_compare/report.md`. Note: the post-processing script
`make_summary.py` was fixed after the run (a `KeyError` on `value_real_corr`
in its first CSV pass and label layout only; protocol/formal script/results
unchanged; pre-run sha `cefedd2d...` → final sha `8a28d7c7...`).

### Seeds 133–135 data 4× + capacity ~2× check (user-requested; **`EXPANSION_IMPROVES_PLANNING_ONE_ARM`**; SADL advantage not maintained)

Post-hoc, user-requested bounded 2×2 check on fresh seeds 133–135 — **not**
a rewrite of the frozen v2 verdict. Pre-registered protocol
(`experiments/sadl_capacity_compare/protocol.md`, sha256
`7545b20a2ee6106993b8f133ef6375e89178be37242b4b878f64f1add3dfa8b9`),
script (`examples/sadl_capacity_compare.py`, sha256
`7f5cefea7048b2eb6efc56ff01d8b1a4caddce220b2d39d800a840d2e9fe5a2e`) and
summary script (`experiments/sadl_capacity_compare/make_summary.py`, sha256
`9375789aa906c19f1f9e22318ac1197664fe332d8824a627728f1bc64067074f`,
unchanged after run) were committed before any seed-133–135 training
(`c4049cb`; opt-in capacity implementation `dccd1eb`). Four configs × 3 seeds
= 12 runs: original data 64 episodes (2,048 transitions) + default capacity
(219,461 params) vs expanded data 256 episodes (8,192 transitions, 4×) +
expanded capacity (451,973 params, 2.0595×; encoder 1024→256→128→32,
predictor 37→128→32, reward/decoder scaled, value head fixed 64-wide /
6,337 params). `capacity="default"` is bitwise unchanged and checkpoints stay
compatible; everything else follows v2 (600 steps, batch 128, lr 3e-4,
value-head protocol, strict 24×64 CEM planning, `plan_seed=9000`). A
separate 2-run health check (seed 133: `original_residual`,
`expanded_sadl_residual`) passed 10/10 technical checks and reproduced the
formal seed-133 coordinates exactly (max metric diff `0.0`). Sole primary
metric: mean `latent_value_cem_pellets_per_episode ↑`; no `0.75` floor, no
p-value or per-seed-count gate; `pred_norm_mse ↓` and copy baseline are
diagnostic only.

| Config (n=3) | `pellets/episode ↑` mean ± std | Expansion Δ (↑ better) | SADL Δ (↑ better) | `pred_norm_mse ↓` mean ± std (diagnostic) |
|---|---:|---:|---:|---:|
| `original_residual` (64 eps, default) | 0.3333 ± 0.1667 | — | 0 | 1.0133 ± 0.0213 |
| `original_sadl_residual` (64 eps, default) | 0.2639 ± 0.1049 | — | **`-0.069444`** | 0.9982 ± 0.0087 |
| `expanded_residual` (256 eps, expanded) | 0.3611 ± 0.0867 | **`+0.027778`** | 0 | 0.9828 ± 0.0116 |
| `expanded_sadl_residual` (256 eps, expanded) | 0.2500 ± 0.0417 | **`-0.013889`** | **`-0.111111`** | 0.9984 ± 0.0229 |

**Decision: `EXPANSION_IMPROVES_PLANNING_ONE_ARM`** — only the residual arm
showed a small mean gain (`+0.027778`; seed diffs `+0.125, 0, -0.041667`),
while the SADL arm declined (`-0.013889`). **SADL advantage:
`SADL_ADVANTAGE_NOT_MAINTAINED_BOTH_CONFIGS`** — SADL−residual was negative
in both original (`-0.069444`) and expanded (`-0.111111`) configs, and
expansion lowered the SADL effect by a further `-0.041667`. Predictor-vs-copy
diagnostic: after expansion both arm means had `pred_norm_mse ↓ < 1`
(`expanded_residual 0.9828`, 3/3 seeds; `expanded_sadl_residual 0.9984`,
1/3 seeds, marginal), marked
`predictor_beats_copy_expanded_both_arms_diagnostic_only = true`; original
residual was `1.0133` (does not beat copy) and original SADL `0.9982`
(marginal). Expansion roughly doubled
`action_explained_latent_variance_fraction ↑` (0.0071→0.0130/0.0133) and
raised `value_real_corr ↑` (0.522→0.758 / 0.551→0.756) and
`value_imag1_corr ↑` (0.403→0.510 / 0.380→0.527), but effective ranks stayed
low and mean `latent_value_cem_mean_distance_px ↓` slightly worsened. Mean
wall time per run: 11.31 s / 12.97 s / 28.22 s / 50.42 s; formal batch wall
`309.83 s` < 2400 s, 12/12 complete. Frozen integrity intact before/after
(14 key files + 48 historical hashes). Raw results:
`experiments/sadl_capacity_compare/results.json` (sha256
`2713e461c0debf560629b9484323756e26836d34aa073f1fdfd2148108560710`),
log `run.log`, figure `experiments/sadl_capacity_compare/capacity_planning_summary.png`,
tables `summary_table.csv` / `per_seed_metrics.csv`, health check
`healthcheck.json`, report
`experiments/sadl_capacity_compare/report.md`. Full per-seed numbers and
remaining boundaries (data/capacity/value-head real-latent pool bundled at
fixed 600 steps) are in the report.

### Seeds 136–138 Stage 1 2×2 data/capacity decoupling (user-requested; **`NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE`**; best world model = `original`)

Post-hoc, user-requested bounded decoupling on fresh seeds 136–138, residual
only (no SADL), **not** a rewrite of frozen v2 or capacity verdicts.
Pre-registered protocol (`experiments/sadl_decouple_compare/protocol.md`,
sha256 `ef155dcce7626e899a4825e33b29e490baa0ad58823b0e61458ec8f7fd3191d0`),
script (`examples/sadl_decouple_compare.py`, sha256
`4cb6b545e91478c846c1538bd01b6fdc73ecab37b02c1461a54795fc1a27e353`) and
summary script (`experiments/sadl_decouple_compare/make_summary.py`,
pre-registered sha `3ac8bbf6...`, final after post-run figure-only fixes
`70238dc7...`; protocol/formal script/raw results unchanged) were committed
before training (`d898067`). Four configs × 3 seeds = 12 runs, all with
`pred_residual=True`, 600 steps, batch 128, lr 3e-4, `rollout_steps=0`,
value head hidden=64 (6,337 params), strict 24×64 value-only CEM
(`plan_seed=9000`, horizon=4, samples=64, elite=16, iters=3, gamma=1.0):
`original` (64 ep, default, 219,461), `data_only` (256 ep, default),
`capacity_only` (64 ep, expanded, 451,973), `both` (256 ep, expanded).
Sole primary metric: mean `latent_value_cem_pellets_per_episode ↑`; no
`0.75` floor, no p-value or per-seed-count gate; `pred_norm_mse ↓` and all
other metrics are diagnostic only. Separate 2-run health check (seed 136,
`original` and `both`) passed 10/10 technical checks and matched formal
seed-136 exactly (102 numeric fields each, max diff `0.0`); formal wall
`224.30 s` < 2400 s, 12/12 complete, integrity intact (31 frozen files + 48
historical hashes).

| Config (n=3) | `pellets/episode ↑` mean ± std | `mean_distance_px ↓` (diag) | `pred_norm_mse ↓` (diag) | `value_real_corr ↑` (diag) | `value_imag1_corr ↑` (diag) |
|---|---:|---:|---:|---:|---:|
| `original` (64 ep, default) | **`0.5833 ± 0.1102`** | 14.8951 | 1.0466 | 0.5755 | 0.4096 |
| `data_only` (256 ep, default) | `0.2917 ± 0.0417` | 15.9434 | 1.0250 | 0.7003 | 0.4695 |
| `capacity_only` (64 ep, expanded) | `0.3472 ± 0.0241` | 16.1295 | 1.0617 | 0.6021 | 0.4360 |
| `both` (256 ep, expanded) | `0.3472 ± 0.1339` | 15.5791 | 1.0101 | 0.7319 | 0.5355 |

**Decision: `NEITHER_FACTOR_EFFECTIVE_DESCRIPTIVE`** — data main effect
`-0.145833` (data_only−original `-0.291667`, both−capacity_only `0.000000`),
capacity main effect `-0.090278` (capacity_only−original `-0.236111`,
both−data_only `+0.055556`); neither is positive. Single-factor comparison
`CAPACITY_ONLY_BETTER_THAN_DATA_ONLY` (`data_only − capacity_only =
-0.055556`), but both are below `original`. **Best world model per
pre-registered rule: `original`** (`unique_highest_mean_pellets_per_episode`;
rule: highest mean pellets ↑, tie by lower mean `pred_norm_mse ↓`, then
fewer params, then fixed config order). Representation diagnostics improve
with expansion (e.g. `both` z_effective_rank 2.99 vs 1.85, pred_norm 1.0101
vs 1.0466, value_real_corr 0.7319 vs 0.5755) but planning did not improve;
representation health is not planning success. Raw results:
`experiments/sadl_decouple_compare/results.json` (sha256
`a19745fb6596483792468600d4e574943067749a0cfc9e3e751c599dd723acc0`), log
`run.log`, figure `experiments/sadl_decouple_compare/decouple_planning_summary.png`,
tables `summary_table.csv` / `per_seed_metrics.csv`, health check
`healthcheck.json`, parity `healthcheck_parity.json`, report
`experiments/sadl_decouple_compare/report.md`.

### Seeds 139–141 Stage 2 value-head capacity and planning-scoring comparison (user-requested; **`BOTH_VALUE_HEAD_CAPACITY_AND_SCORING_IMPROVE_PLANNING`** label, but effects are scorer-specific/fragile)

Post-hoc, user-requested bounded Stage 2 on fresh seeds 139–141, residual
only (no SADL). Pre-registered and committed before running (`4cd1afc`):
protocol `experiments/sadl_valuehead_planning_compare/protocol.md` (sha256
`088d3cc5...`), script `examples/sadl_valuehead_planning_compare.py` (sha256
`617e5522...`), summary script (pre-registered sha `ac9a7980...`, post-run
figure-layout fix only → `2f5a114d...`; protocol/formal script/raw results
unchanged and disclosed in report). Stage 1 best world model frozen by SHA:
`original` = 64 episodes / 2048 transitions, default 219,461 params,
`pred_residual=True`, 600 steps. Per seed: train **one** world model +
**three** value heads (`hidden=64/128/256`, 6,337 / 20,865 / 74,497 params;
each trained once, reused: `value_only_h{h}` and `reward_plus_value_h{h}`
share the identical head object; 7 options share the world model). 7 options ×
3 seeds = 21/21 planning runs complete, wall `98.74 s` < 1800 s; strict
24×64 CEM (`plan_seed=9000`, horizon=4, samples=64, elite=16, iters=3,
gamma=1.0), pre-action reward `R(z_t,a_t)` and `β=1.0` for
`reward_plus_value`; no 0.75 floor, no p-value/per-seed gate. Health check
(seed 139, all 7 options) passed 13/13 technical checks, 7/7 runs, wall
`33.06 s`; formal seed-139 parity exact (`585` numeric fields, max diff
`0.0`); integrity intact (49 frozen files + 48 historical hashes).

| Option (n=3) | hidden (params) | `planning_pellets_per_episode ↑` | `mean_distance_px ↓` (diag) | `value_real_corr ↑` (diag) | `value_imag1_corr ↑` (diag) |
|---|---:|---:|---:|---:|---:|
| `value_only_h64` | 64 (6,337) | 0.1250 ± 0.0833 | 16.0428 | 0.5358 | 0.3324 |
| `value_only_h128` | 128 (20,865) | 0.2639 ± 0.1049 | 16.2912 | 0.5566 | 0.3539 |
| `value_only_h256` | 256 (74,497) | **0.3333 ± 0.1909** | **15.0912** | **0.5683** | 0.3473 |
| `reward_only` | — | 0.2917 ± 0.1909 | 18.0877 | — | — |
| `reward_plus_value_h64` | 64 (6,337) | **0.3472 ± 0.2774** | 17.5434 | 0.5358 | 0.3324 |
| `reward_plus_value_h128` | 128 (20,865) | 0.3333 ± 0.2205 | 17.1118 | 0.5566 | 0.3539 |
| `reward_plus_value_h256` | 256 (74,497) | 0.2639 ± 0.1735 | 17.2612 | 0.5683 | 0.3473 |

**Pre-registered verdicts**: `BOTH_VALUE_HEAD_CAPACITY_AND_SCORING_IMPROVE_PLANNING`
(rule triggers on any difference `> 1e-12`), with
`VALUE_HEAD_CAPACITY_IMPROVES_ONE_SCORER` and
`NON_VALUE_SCORING_BEATS_BEST_VALUE_ONLY`. Breakdown: value-head capacity
helps only `value_only` (`max(h128,h256)-h64 = +0.2083 ↑`, 9→24 total
pellets/72 episodes) and not `reward_plus_value` (`-0.0139 ↓`; `h64` best);
best `reward_plus_value_h64` beats best `value_only_h256` by only
`+0.0139` (1 pellet across 72 episodes; seed 140 +12 vs seeds 139/141
-3/-8), while `reward_only` is `-0.0417 ↓` below best `value_only`. Thus
neither lever is a robust scorer-independent bottleneck; world-model
predictor action conditioning remains weak (`action_explained_latent_variance_fraction ↑ = 0.0072`,
`predictor_action_to_state_variance_ratio ↑ = 0.0039`,
`pred_norm_mse ↓ = 1.0065`, `pred_mse_1step ↓ ≈ copy_latent_mse_1step ↓`
0.3451 vs 0.3446; reward head held-out `corr ↑ = 0.3196`, `auc ↑ = 0.7769`,
`r2 ↑ = -0.5138`). **Next minimal action** (proposed, not run): read-only
zero-training predictor-oracle decomposition on the fixed `original` models
(seeds 139–141), replacing only predicted one-step latent transitions with
environment true transitions under the same strict CEM and trained heads,
comparing `value_only_h256` vs `reward_plus_value_h64` before any new
training variant; no data/capacity expansion, no β/horizon tuning.

Raw results: `experiments/sadl_valuehead_planning_compare/results.json`
(sha256 `583e6458...`), log `run.log`, figure
`experiments/sadl_valuehead_planning_compare/valuehead_planning_summary.png`,
tables `summary_table.csv` / `per_seed_metrics.csv` /
`value_head_diagnostics.csv` / `reward_head_diagnostics.csv` /
`model_diagnostics.csv`, health check `healthcheck.json` (sha256
`98a06890...`), parity `healthcheck_parity.json`, report
`experiments/sadl_valuehead_planning_compare/report.md`. Stage 1 frozen
files unchanged.

### Seeds 139–141 Stage 3 predictor-oracle planning decomposition (diagnostic only; **`ORACLE_DYNAMICS_IMPROVES_BOTH_SCORERS`**)

Pre-registered and committed before running (`9d2e697`): protocol
`experiments/sadl_predictor_oracle_decomp/protocol.md` (sha256 `70fd16e9...`),
script `examples/sadl_predictor_oracle_decomp.py` (sha256 `e7d929f7...`),
summary script pre-registered `d55ddd5f...` → post-run figure/label-only fix
`9f6f6bd0...` (disclosed in report; protocol/script/raw JSON unchanged).
Stage-2 selected world model `original` residual (64 episodes, 219,461
params) and both selected options were frozen; because Stage 2 persisted JSON
only, each seed's world model + h64/h256 value heads were reconstructed with
the exact Stage-2 config and verified value-by-value before oracle runs
(all seeds exact; learned plans identical to frozen Stage-2). 2 scorers ×
2 dynamics × seeds 139–141 = 12/12 planning runs complete (wall `680.28 s`,
attempt 2; attempt 1 exceeded the 1200 s cap by 8.52 s after finishing all
12 runs and is preserved raw under `attempts/attempt1_wall_exceeded/`; the
two attempts are value-by-value identical outside timings, `19941` fields,
max diff `0.0`). Health check seed 139: 32/32 checks passed, wall `222.58 s`;
formal seed-139 parity exact (`6640` numeric fields, max diff `0.0`);
integrity intact (68 frozen entries + 48 historical hashes). Oracle dynamics
uses real simulator clones + online encoding only as a **DIAGNOSTIC-ONLY,
NOT-deployable** upper bound under the same strict CEM/heads/scoring.

| Option (n=3) | Dynamics | `pellets/episode ↑` | `mean_distance_px ↓` | `oracle−learned` pellets ↑ | action agreement ↔ |
|---|---|---:|---:|---:|---:|
| `value_only_h256` | learned (deployable) | 0.3333 ± 0.1909 | 15.0912 | +0.3889 | — |
| `value_only_h256` | oracle_dynamics (diagnostic only) | **0.7222 ± 0.2369** | **11.1788** | | 0.2598 ± 0.0491 |
| `reward_plus_value_h64` | learned (deployable) | 0.3472 ± 0.2774 | 17.5434 | +0.1528 | — |
| `reward_plus_value_h64` | oracle_dynamics (diagnostic only) | **0.5000 ± 0.1250** | **13.3790** | | 0.2185 ± 0.0574 |

**Pre-registered verdicts**: `ORACLE_DYNAMICS_IMPROVES_BOTH_SCORERS` and
`PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_BOTH_SCORERS` (sole primary
criterion = mean `pellets/episode ↑` and `oracle−learned` difference; no
0.75 floor, no p-value, no per-seed gate). Per-seed oracle−learned pellets:
`value_only_h256` `[+0.625, +0.625, −0.083]`, `reward_plus_value_h64`
`[+0.208, −0.167, +0.417]` (signs mixed; small 3-seed diagnostic). World-model
diagnostics confirm weak predictor action conditioning (`action_explained`
0.60%–0.92%, `action_to_state_variance_ratio` 0.24%–0.49%, `pred_mse_1step ≈
copy_latent_mse_1step`). Oracle and learned action sequences differ strongly
(agreement ≈ 0.22–0.26). **Next minimal action** (proposed in report §8,
NOT implemented or run): fresh seeds 142–144, single-variable restart from
fixed `original` residual adding only `pred_action_swap=True,
action_swap_weight=0.5, action_swap_tau=1.0`, 2 arms × 3 seeds, sole mean
`pellets/episode ↑` criterion on fixed `reward_plus_value_h64`
(`Δ > 1e-12` → improves, else no improvement; no p-value/0.75/per-seed gate).
Raw results: `experiments/sadl_predictor_oracle_decomp/results.json`
(sha256 `78c9635c...`), log `run.log`, figure `predictor_oracle_summary.png`,
tables `summary_table.csv` / `oracle_dynamics_contrasts.csv` /
`per_seed_metrics.csv` / `model_diagnostics.csv`, health check
`healthcheck.json`, parity files `healthcheck_parity.json` /
`attempt1_attempt2_parity.json`, report
`experiments/sadl_predictor_oracle_decomp/report.md`. Stage-1/Stage-2 frozen
results unchanged.

### Seeds 142–144 Stage 4 predictor action-swap intervention (user-requested; **`PREDICTOR_ACTION_SWAP_IMPROVES_MEAN_PLANNING`** on primary scorer, secondary scorer opposite)

Pre-registered before running (`16decb5`; healthcheck bug fixes disclosed in
protocol §12, commits `66d15ec` / `1d46f1f`): protocol
`experiments/sadl_action_swap_compare/protocol.md` (sha256 `5457498e...`),
script `examples/sadl_action_swap_compare.py` (sha256 `53caf4c7...`), summary
script pre-registered `bad79...` → post-run figure-only layout fix `ec6617c0...`
(protocol/script/raw JSON/healthcheck unchanged; disclosed in report).
Fixed world-model base: Stage-1 `original` residual (64 train episodes / 2048
transitions, default 219,461 params, `pred_residual=True`, `rollout_steps=0`,
no SADL, 600 steps, batch 128). Two arms only: A `residual` (no action_swap)
and B `residual_action_swap` (`pred_action_swap=True`,
`action_swap_weight=0.5`, `action_swap_tau=1.0`), all other parameters equal.
Each trained world model read out with both `value_only_h256` (secondary) and
`reward_plus_value_h64` (primary, β=1.0), same CEM settings (24 episodes ×
64 steps, horizon 4, 64 samples, 16 elites, 3 iterations, γ=1.0, sum scoring).
6 world models + 12 planning runs complete (wall `109.836 s`; cap 1200 s).
Health check seed 142: 31/31 checks passed, wall `38.481 s`; parity exact
(`613` numeric fields, max diff `0.0`); old frozen results unchanged (90
frozen entries + 48 historical hashes).

| Scorer (n=3, mean ± std) | A `residual` `pellets/episode ↑` | B `residual_action_swap` `pellets/episode ↑` | B − A ↑ | A `mean_distance_px ↓` | B `mean_distance_px ↓` | B − A ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `reward_plus_value_h64` (**primary**) | 0.2917 ± 0.1502 | **0.4306 ± 0.2295** | **+0.1389** | 15.6574 | 15.1766 | −0.4809 |
| `value_only_h256` (secondary) | 0.3750 ± 0.1502 | 0.2917 ± 0.0417 | −0.0833 | 16.4130 | 16.5708 | +0.1578 |

**Pre-registered primary verdict**: `PREDICTOR_ACTION_SWAP_IMPROVES_MEAN_PLANNING`
(B > A on mean `reward_plus_value_h64` `pellets/episode ↑`; sole criterion, no
0.75 floor, no p-value, no per-seed gate). Per-seed B − A on primary:
`[−0.0417, −0.0417, +0.5000]` (seed 144 only; small 3-seed sample, mixed
signs). Secondary descriptive verdict: `VALUE_ONLY_ACTION_SWAP_MEAN_NOT_BETTER`
(does not enter the decision). Predictor diagnostics moved as intended:
`action_swap_gap ↑` 0.00328 → 0.03890, `action_explained_latent_variance_fraction ↑`
0.00667 → 0.00816, `predictor_action_to_state_variance_ratio ↑` 0.00328 →
0.03229 (≈9.9× / 11.9× swap gap), but `pred_norm_mse ↓` worsened 1.0164 →
1.4719 (3/3 seeds) and reward-head diagnostics also worsened (e.g.
`reward_head_corr ↑` 0.3186 → 0.2374, 3/3 seeds); effective ranks rose
(`z_effective_rank ↔` 2.06 → 2.54, `h_effective_rank ↔` 3.00 → 4.12). Value
imagined-1 corr `↑`: h256 0.3688 → 0.2728, h64 0.3171 → 0.2742. No oracle
dynamics used. Failed healthcheck attempts preserved under
`experiments/sadl_action_swap_compare/attempts/` (`healthcheck_attempt1_keyerror`,
`healthcheck_attempt2_reward_key_check`). Raw results:
`experiments/sadl_action_swap_compare/results.json` (sha256 `32d15cf4...`),
log `run.log`, figure `action_swap_planning_summary.png`, tables
`summary_table.csv` / `action_swap_contrasts.csv` / `per_seed_metrics.csv` /
`model_diagnostics.csv`, health check `healthcheck.json` + parity
`healthcheck_parity.json`, report
`experiments/sadl_action_swap_compare/report.md`, tests
`tests/test_sadl_action_swap_compare.py` and
`tests/test_sadl_action_swap_compare_artifacts.py`. Stage-1/2/3 frozen results
unchanged.

### Seeds 145–149 Stage 5 predictor action-swap replication (user-requested; **`PREDICTOR_ACTION_SWAP_REPLICATED_MEAN_PLANNING`** on primary mean, +0.0083; secondary −0.0083)

Pre-registered before running (`b5c9d9c`): protocol
`experiments/sadl_action_swap_replicate/protocol.md` (sha256 `74b07bfd...`),
script `examples/sadl_action_swap_replicate.py` (sha256 `0619d608...`), summary
script pre-registered `2e4e0c9e...` → post-run figure-only label-position fix
`c23f955c...` (protocol/script/raw JSON/healthcheck unchanged; disclosed in
report). Unchanged design on fresh seeds 145–149: fixed Stage-1 `original`
residual base (64 train episodes / 2048 transitions, default 219,461 params,
`pred_residual=True`, `rollout_steps=0`, no SADL, 600 steps, batch 128); arms
A `residual` and B `residual_action_swap` (`pred_action_swap=True`,
`action_swap_weight=0.5`, `action_swap_tau=1.0`); both reads
`value_only_h256` (secondary) and `reward_plus_value_h64` (primary, β=1.0) with
the same CEM settings. 10 world models + 20 planning runs complete (wall
`184.313 s`; cap 1200 s). Health check seed 145: 31/31 checks passed, wall
`37.518 s`; parity exact (`613` numeric fields, max diff `0.0`); old frozen
results unchanged (111 frozen entries + 48 historical hashes, including all 21
committed Stage-4 files).

| Scorer (n=5, mean ± std) | A `residual` `pellets/episode ↑` | B `residual_action_swap` `pellets/episode ↑` | B − A ↑ | A `mean_distance_px ↓` | B `mean_distance_px ↓` | B − A ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `reward_plus_value_h64` (**primary**) | 0.3750 ± 0.1350 | **0.3833 ± 0.1941** | **+0.0083** | 16.3300 | 17.3819 | +1.0519 |
| `value_only_h256` (secondary) | 0.4417 ± 0.1200 | 0.4333 ± 0.1968 | −0.0083 | 16.0930 | 16.1310 | +0.0379 |

**Pre-registered primary verdict**: `PREDICTOR_ACTION_SWAP_REPLICATED_MEAN_PLANNING`
(strict mean rule B > A on `reward_plus_value_h64` `pellets/episode ↑`; no
0.75 floor, no p-value, no per-seed gate). Per-seed B − A on primary:
`[+0.1667, +0.1250, +0.0417, −0.2500, −0.0417]` (3 positive / 2 negative; tiny
margin vs Stage-4 +0.1389, not robust per-seed). Secondary descriptive verdict:
`VALUE_ONLY_ACTION_SWAP_MEAN_NOT_BETTER` (direction same as Stage 4, magnitude
−0.0083). Predictor action-conditioning strengthened 5/5 (`swap_gap ↑` 0.00506 →
0.04383 ≈8.7×; `action_to_state_variance_ratio ↑` 0.00399 → 0.04025 ≈10.1×;
`action_explained_latent_variance_fraction ↑` +13.0% but only 3/5 seeds up), but
predictor error worsened 5/5 (`pred_norm_mse ↓` 1.0129 → 1.5031), `value_imag1_corr ↑`
worsened (h64 5/5, −0.1098; h256 4/5, −0.0913), reward-head r2/mse worsened 4/5,
and primary distance worsened 4/5 (+1.0519; Stage-4 distance improvement did not
replicate). `reward_head_corr ↑` was flat (−0.0001, 3/5 worse) and
`reward_head_auc ↑` slightly higher (+0.0102, 3/5 better): costs only partially
replicate. No oracle dynamics used; no failed healthcheck attempts. Raw results:
`experiments/sadl_action_swap_replicate/results.json` (sha256 `f4f83412...`),
log `run.log`, figure `action_swap_planning_summary.png`, tables
`summary_table.csv` / `action_swap_contrasts.csv` / `per_seed_metrics.csv` /
`model_diagnostics.csv`, health check `healthcheck.json` + parity
`healthcheck_parity.json`, report
`experiments/sadl_action_swap_replicate/report.md`, tests
`tests/test_sadl_action_swap_replicate.py` and
`tests/test_sadl_action_swap_replicate_artifacts.py`. Stage-1/2/3/4 frozen
results unchanged.

### Seeds 150–152 Stage 6 action-swap weight sweep (user-requested; **`NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE`**; best weight 0.0)

Pre-registered before running (`17916fd`): protocol
`experiments/sadl_action_swap_weight_sweep/protocol.md` (sha256 `3214e405...`),
script `examples/sadl_action_swap_weight_sweep.py` (sha256 `ad8afb49...`),
summary script `experiments/sadl_action_swap_weight_sweep/make_summary.py`
(sha256 `c32dc679...`), unit tests
`tests/test_sadl_action_swap_weight_sweep.py`. No post-registration or
figure-only changes were made. Fixed Stage-1 `original` residual base on fresh
seeds 150–152 (64 train episodes / 2048 transitions, default 219,461 params,
`pred_residual=True`, `rollout_steps=0`, no SADL, 600 steps / batch 128 /
lr 3e-4); four arms change only `action_swap_weight`: `weight_0.0` (baseline),
`weight_0.1`, `weight_0.25`, `weight_0.5`, with `action_swap_tau=1.0` fixed.
The weight=0.0 baseline uses `pred_action_swap=False` with inert
`action_swap_weight=0.0` because `tiny_jepa.train` rejects
`pred_action_swap=True` with weight <= 0; active arms use
`pred_action_swap=True` and differ from each other only in
`action_swap_weight` (disclosed in protocol/script/tests/intervention). Both
reads `value_only_h256` (secondary, descriptive) and `reward_plus_value_h64`
(primary, β=1.0) reuse the same world/reward/value heads per model. 12 world
models + 24 planning runs complete (wall `219.952 s`; cap 1200 s). Health check
seed 150: 31/31 checks passed, 8/8 runs, wall `87.990 s`; parity exact
(`1241` numeric fields, max diff `0.0`); old frozen results unchanged
(129 frozen entries + 48 historical hashes, including all 18 committed Stage-5
files).

| Weight (n=3, mean ± std) | Primary `reward_plus_value_h64` `pellets/episode ↑` | Δ vs weight 0 ↑ (per-seed Δ 150/151/152) | Primary `mean_distance_px ↓` | Secondary `value_only_h256` `pellets/episode ↑` |
|---:|---:|---|---:|---:|
| `0.0` (baseline) | **0.5000 ± 0.2732** | 0.0000 (0.0000 / 0.0000 / 0.0000) | 15.5834 | **0.5139 ± 0.1273** |
| `0.1` | 0.4028 ± 0.2774 | −0.0972 (−0.2083 / −0.0417 / −0.0417) | 17.0942 | 0.4722 ± 0.1463 |
| `0.25` | 0.2917 ± 0.2165 | −0.2083 (−0.1250 / −0.3333 / −0.1667) | 14.9580 | 0.2778 ± 0.1049 |
| `0.5` | 0.2778 ± 0.2055 | −0.2222 (−0.1250 / −0.3750 / −0.1667) | 16.2328 | 0.2917 ± 0.1102 |

**Pre-registered primary verdict**: `NO_ACTION_SWAP_WEIGHT_BEATS_BASELINE`
(Kong simplified mean rule on `reward_plus_value_h64` `pellets/episode ↑`
means; no 0.75 floor, no p-value, no per-seed gate). Best weight is `0.0`
(baseline); no non-zero weight beats weight=0 (all non-zero arms 0/3 seeds
above baseline). Highest non-zero arm is weight `0.1` at 0.4028, still −0.0972
below baseline. Secondary descriptive best weight is also `0.0` (0.5139).
Prediction/reward costs do **not** improve versus weight=0: `pred_norm_mse ↓`
1.0445 → 1.1443 / 1.2611 / 1.5627 (+0.0998 / +0.2166 / +0.5182, all 3/3 seeds
worse); `value_imag1_corr ↑` h64 0.3898 → 0.3259 / 0.3180 / 0.3455 (−0.0639 /
−0.0718 / −0.0443) and h256 0.4149 → 0.3527 / 0.3543 / 0.3253 (−0.0622 /
−0.0605 / −0.0896), all non-zero means below baseline; `reward_head_corr ↑`
0.3386 → 0.3260 / 0.3234 / 0.2709, `reward_head_r2 ↑` −0.4438 → −0.5501 /
−0.5864 / −0.7301, `reward_head_mse ↓` 0.1286 → 0.1380 / 0.1413 / 0.1541,
`reward_head_auc ↑` 0.7682 → 0.7636 / 0.7490 / 0.7152. Lower weight `0.1`
reduces the penalty relative to weight `0.5` (e.g. `pred_norm_mse` +0.0998 vs
+0.5182) but never returns to baseline. Primary `mean_distance_px ↓` is
15.5834 → 17.0942 / 14.9580 / 16.2328; weight `0.25` has slightly lower mean
distance (−0.625) but its pellets fall sharply (0.2917, 0/3 seeds better) and
secondary distance is worst (17.4276 vs 15.4913), so it is not a task gain.
Action diagnostics strengthen with weight while planning worsens:
`predictor_action_swap_mse_gap ↑` 0.00612 → 0.02087 / 0.03142 / 0.04282 (all
3/3 seeds higher, monotonic); `action_explained_latent_variance_fraction ↑`
0.00983 → 0.01284 (+30.6%, 3/3) / 0.01206 (+22.6%, 2/3) / 0.01563 (+58.9%,
3/3); `predictor_action_to_state_variance_ratio ↑` 0.00486 → 0.01476 /
0.02462 / 0.05152 (3.04× / 5.07× / 10.60×, all 3/3 higher); effective ranks
also rise (`z` 2.224 → 2.587 / 2.645 / 3.680; `h` 3.502 → 4.074 / 4.192 /
5.955; `pred_h` 3.319 → 4.140 / 4.903 / 9.157), but representation health does
not translate into planning benefit. `value_real_corr ↑` is mixed (h64 0.5177
→ 0.5012 / 0.5456 / 0.5744; h256 0.5621 → 0.5897 / 0.5755 / 0.6038). No oracle
dynamics used; no SADL; no failed healthcheck attempts; no post-registration
figure fix. Raw results:
`experiments/sadl_action_swap_weight_sweep/results.json` (sha256 `ef3b226a...`),
log `run.log`, figure `action_swap_weight_sweep.png`, tables
`summary_table.csv` / `weight_contrasts.csv` / `per_seed_metrics.csv` /
`model_diagnostics.csv`, health check `healthcheck.json` + parity
`healthcheck_parity.json`, report
`experiments/sadl_action_swap_weight_sweep/report.md`, tests
`tests/test_sadl_action_swap_weight_sweep.py` and
`tests/test_sadl_action_swap_weight_sweep_artifacts.py`. Stage-1/2/3/4/5 frozen
results unchanged.

### Snake main environment — fixed-apple SnakeWorld + Stage 1 SADL comparison (seeds 201–210)

The project's main environment is now `SnakeWorld` (`tiny_jepa/_snake.py`,
pure numpy): 8×8 board rendered to 32×32 float32, 4 absolute actions
(0=up, 1=down, 2=left, 3=right; reversal ignored), initial length 3, and
`n_apples=5` apples generated once at reset on free cells. Apples never
respawn: eating one removes it, and the episode ends when **all generated
apples are eaten** (`done_reason="all_apples"`) or on a wall/self collision
(`"wall"`/`"self"`). `collect_episodes` returns Orby-compatible keys plus
`valid (N,T)` (True only for real transitions), padding (repeated last frame,
action 0, reward 0), and state labels (`head_rc`, `dir_rc`, `length`,
`nearest_apple_rc`, `apples_left`). `train_on_data(..., valid=...)` samples
only valid transitions/windows; `valid=None` keeps the old path bitwise
unchanged.

Pre-registered Stage 1 (`experiments/snake_sadl_stage1/`, 10 seeds 201–210,
600 steps, batch 128, 128×32 train / 32×32 held-out episodes, greedy_prob
0.8, paper Table 7 geometry arms baseline / SIGReg / SIGReg+SADL):
**verdict `SNAKE_SADL_NO_STABLE_PRED_NORM_IMPROVEMENT`**. Integration passed
(17 healthcheck self-checks, healthcheck seed 201 vs formal seed 201 exact
after excluding timing, `tests/test_snake.py`). Bridge precheck: SADL was
active in 9/10 training seeds (mean 42.08% of steps, `sadl_gap` max mean
0.2269 ↑) and still active at eval in 4/10 seeds (203/205/207/208). Primary
`sigreg_sadl` vs `sigreg` on `pred_norm_mse ↓`: 1.1838 → 1.1824 (+0.00137,
5/10 improved, 4/10 worsened, 1 tie, exact one-sided p = 0.1387, not
stable). SADL vs SIGReg moves representation/capacity slightly (`h_effective_rank ↑`
8.0559 → 8.1454, 8/10, p = 0.0039; `k_exc ↑` 0.2798 → 0.2818, 9/10,
p = 0.0020; `z_effective_rank ↑` 3.9622 → 3.9853, 7/10, p = 0.0293) but not
`pred_mse_1step ↓` (0.1617 → 0.1619, 2/10 improved) or planning. SIGReg vs
baseline repairs collapse/capacity (`h_effective_rank ↑` 6.9047 → 8.0559,
10/10; `z_effective_rank ↑` 3.5143 → 3.9622, 9/10; `q ↑` 0.0489 → 0.2642,
10/10; `k_exc ↑` 0.2487 → 0.2798, 10/10; `pred_mse_1step ↓` 0.1817 → 0.1617,
10/10) yet `pred_norm_mse ↓` is slightly worse (1.1668 → 1.1838, 2/10
improved) because `copy_latent_mse_1step ↓` drops more (0.1557 → 0.1362).
Planning is descriptive only and not usable yet: latent-value CEM eats
0.5417/0.5750/0.5417 apples per episode (baseline/SIGReg/SADL, ↑), success
0%, below the fixed random reference 0.6667 and far below privileged greedy
5.0 (all 24 planning episodes; 32-step cap). Linear probes: head row/col
R²≈0.62 on H/Z, direction R²≈0.02, so representation health did not become
downstream task capability. Post-registration fix disclosed: the original
`compute_contrasts` swapped treatment/reference arguments; corrected
contrasts were recomputed from the frozen raw runs by
`experiments/snake_sadl_stage1/make_summary.py` (original block kept as
`contrasts_original_swapped_args`); verdict is unchanged. Raw results
`experiments/snake_sadl_stage1/results.json`, report `report.md`, tests
`tests/test_snake_stage1_artifacts.py`. Next stage should address the
predictor bottleneck (`pred_norm_mse > 1`, action-explained variance ≈4–5%)
before re-testing SADL task effect.

Pre-registered Stage 2 (`experiments/snake_sadl_stage2/`, fresh seeds
301–310, 8 arms, 80 models, same 600-step data/config; pre-registration
`588fc1f`) explores SADL dose-response after opening the demand-supply
bridge with stronger SIGReg (0.03/0.1/0.3, with/without SADL 0.01, plus SADL
0.1 at SIGReg 0.1; exploratory screens on seeds 201–204 disclosed in
`experiments/snake_sadl_explore/`): **verdict
`SNAKE_SADL_BRIDGE_OPEN_NO_STABLE_PRED_NORM_IMPROVEMENT`**. The bridge opens
as designed: mean training bridge-active fraction 0.4660 → 0.8232 → 0.8863
(SIGReg 0.03/0.1/0.3 SADL arms, 10/10 seeds active; eval bridge active 10/10
at 0.1/0.3). SADL then has a stable, dose-dependent effect on representation
geometry and capacity — SADL vs same-level no-SADL: `h_effective_rank ↑`
+0.0594/8-of-10 (p=0.0068), +0.2165/9-of-10 (p=0.0020), +0.3805/10-of-10
(p=0.0010); `z_effective_rank ↑` +0.0086 (ns), +0.0513/10-of-10, +0.0885/
10-of-10; `k_exc ↑` +0.0018, +0.0049, +0.0086 (all stable); SADL 0.1 vs 0.01
at SIGReg 0.1: H rank +1.6916, Z rank +0.3142, `k_exc ↑` +0.0394, `q ↑`
+0.0225 (all 10/10). But primary `sigreg_0p1_sadl` vs `sigreg_0p1` on
`pred_norm_mse ↓` gives 1.2399 → 1.2430 (3/10 improved, 7/10 worsened, mean
−0.00312, p=0.9600, not stable); SIGReg 0.03: 7/10 (p=0.0732); SIGReg 0.3:
6/10 (p=0.6201); SADL 0.1 vs SIGReg 0.1: 0/10 improved (−0.0238, p=1.0).
Probes (head row R²≈0.60, direction R²≈0.02), value correlations (≈0.16–0.20)
and planning (0.43–0.55 apples/episode ↑, success 0%, below random 0.6667)
show no stable gain. Descriptive SIGReg dose: `pred_mse_1step ↓` improves
(0.1826 → 0.1592 → 0.1551 → 0.1605) and `copy_latent_mse_1step ↓` improves
more (0.1520 → 0.1321 → 0.1258 → 0.1231), so `pred_norm_mse ↓` worsens
monotonically (1.2083 → 1.2109 → 1.2399 → 1.3099). Healthcheck 16/16 passed,
seed 301 parity exact; report `experiments/snake_sadl_stage2/report.md`,
tests `tests/test_snake_stage2_artifacts.py`.

Pre-registered Stage 3 (`experiments/snake_sadl_stage3/`, fresh seeds
411–415, 18 fixed configurations × `control`/`sadl` paired arms = 180 runs;
configurations cover predictor residual/action-aux/action-bias, 600 vs 2000
steps, rollout, online target, latent 64, expanded capacity, env grid
4/16, apples 3/8, greedy_prob 0.5 and 2× training episodes; all 18 retained
from the exploratory seed-201 pilot without selection; pre-registration
`8dd371d`) tests whether SADL still helps downstream planning across many
Snake settings: **verdict
`SNAKE_SADL_NO_DOWNSTREAM_GAIN_IN_MAJORITY_OF_CONFIGS`**. On primary
`planning_apples_per_episode ↑` (paired gate `min_improved=5`, seeds
411–415): **1/18 improved (`action_bias_residual_600` 0.4833 → 0.6917,
5/5 seeds, p=0.03125), 0/18 worsened, 17/18 no stable difference**
(`n_no_gain=17/18`); all arms still have `planning_success_rate ↑` 0% and
only 3/18 control configs exceed the deterministic `random_apples_per_episode ↑`
reference, so the no-gain result is bounded by limited planning headroom.
SADL mechanism/representation effects remain broad: `train_bridge_active_fraction ↑`
mean 0.8467 (18/18 configs stable vs 0 control; 90/90 SADL runs active),
`h_effective_rank ↑` 18/18, `k_exc ↑` 18/18, `z_effective_rank ↑` 12/18,
`q ↑` 15/18, `k_tr ↑` 15/18 stable contexts; but prediction/value metrics show
no majority gain (`pred_norm_mse ↓` 0/18 stable, mean 1.1549 → 1.1587;
`pred_mse_1step ↓` 3/18 improved, 2/18 worsened; `action_explained_latent_variance_fraction ↑`
0/18 improved, 5/18 worsened; `value_real_corr ↑` 0/18). All 22 verification
checks passed (180/180 runs complete/finite, config assembly, bridge active,
healthcheck 8 runs vs formal seed 411 parity `max_abs_diff=0.0`, explicit
env grid/n_apples in Stage 3 planner avoiding the frozen `s1` default-arg
env bug; single-thread BLAS documented in protocol). Report
`experiments/snake_sadl_stage3/report.md`, tests
`tests/test_snake_stage3_artifacts.py`.

## Honest limits

32-dim latent, ~200k params, toy 2D world — not a general world model.
Dreams blur with horizon. The greedy planner steers with known kinematics;
the shipped CEM planner does pure imagined-future planning but scores 0.0
because the reward head doesn't transfer to imagined latents (see above).
The architecture is the real JEPA idea end to end, and it's yours to extend:
the imagination-gap value head is the obvious next frontier
(see `challenges/`).

## Citation

```bibtex
@software{tiny_jepa_2026,
  title  = {tiny-jepa: a tiny, hackable, action-conditioned JEPA world model},
  author = {OpenSourceRulesz},
  year   = {2026},
  url    = {https://github.com/OpenSourceRulesz/tiny-jepa}
}
```

MIT licensed.
