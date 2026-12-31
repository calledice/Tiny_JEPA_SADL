# Tiny JEPA + SADL on Snake

A small, reproducible JEPA-style world model for a fixed-apple Snake environment, with a controlled **SADL** (Supply-And-Demand Loss) ablation and PPO control.

> **Scientific model training and evaluation in this branch were carried out on the Zhejiang Lab `zero2xlab` platform** (之江实验室 zero2xlab 平台). The experiments use 5 independent seeds and held-out apple layouts.

---

## TL;DR

- Local SADL matches the upstream `reference_excitation_free_energy` implementation numerically (loss/bridge difference = 0 in the active-bridge test).
- SADL does what it claims at the representation level: under collapse-inducing training, encoder input capacity rises from **0.008 to 0.167** and effective rank from **6.5 to 9.9**.
- Downstream, SADL is **conditional**: it helps in the collapse regime (fine-tuned PPO **13.3% → 27.3%**) but hurts in the healthy regime (**76.7% → 57.3%**).
- Frozen world-model encoders are not sufficient for control (all near 0%); PPO fine-tuning is needed. World-model pretraining mainly provides a better initialization / sample efficiency.
- Best result in this study: **fine-tuned standard world model without SADL, 76.7% held-out success**.

---

## Environment

- 10×10 grid; snake starts at `(5,5)` heading right with body `(5,4),(5,3)`.
- Four apples are fixed at `reset`; they do **not** respawn. The episode ends successfully when all four apples are eaten.
- Collision with a wall or the body terminates the episode as a failure.
- Observation: 7 binary planes (body, head, apple, 4 heading one-hots).
- Actions: up / down / left / right. Maximum 120 steps.

Training uses a random fixed apple set per episode (fixed within the episode) and an apple-count curriculum 1→4. Evaluation uses 30 **held-out fixed layouts** (indices 90–119), 60 episodes per seed.

Baselines on the held-out layouts:

| Policy | Success |
|---|---:|
| Random | 13.7% |
| Shortest-path heuristic | 100% (21.2 steps on average) |

---

## World model

- Encoder: 3-layer CNN (32/64/96 channels) + LayerNorm → 128-d `h`.
- Projector: `Linear-GELU-Linear-BatchNorm` → 128-d `z`.
- Predictor: action embedding + 2-layer MLP + residual, `(z_t, a_t) → ẑ_{t+1}`.
- Reward / done heads on `z`.
- Objective: latent prediction + reward/done + SIGReg + SADL.

SADL uses the upstream `reference_excitation_free_energy` form:

```text
D0    = SIGReg(0)
q     = clip(1 - SIGReg(z)/D0, 0, 1)
c_z   = relative excitation capacity(z)
c_h   = relative excitation capacity(h)
c_hz  = finite-SNR canonical capacity(h -> z)
k     = min(c_h, c_hz)
q_tgt = sqrt(q * c_z)
L_SADL = [log(q_tgt + eps) - log(k + eps)]_+^2
```

Default upstream hyperparameters: `λ_SIG=0.015`, `λ_SADL=0.01`, `ridge=1e-3`, `snr=9`, `demand_alpha=0.5`. Because upstream SIGReg scales with the batch of windows and assumes a global batch of 256, the SIGReg term is multiplied by `256/B` for the small-batch CPU runs. The reference comparison test disables this scaling and then matches the upstream loss and bridge terms exactly.

---

## Results (5 seeds)

### Representation and prediction

| Condition | Pred MSE | h effective rank | Input capacity | 10-step rollout MSE |
|---|---:|---:|---:|---:|
| standard / no SADL | 0.0757 | 25.1 | 0.030 | 0.292 |
| standard / SADL | 0.0952 | 26.7 | **0.373** | 0.407 |
| stress / no SADL | 0.1095 | 6.5 | 0.008 | 0.335 |
| stress / SADL | 0.1248 | **9.9** | **0.167** | 0.472 |

SADL strongly increases encoder supply capacity, especially in the stress regime, but it also increases prediction/rollout error. This is a capacity–prediction trade-off, not a free improvement.

![World-model training](figures/fig_wm_training.png)

![Encoder rank](figures/fig_wm_rank.png)

![Latent rollout error](figures/fig_wm_rollout.png)

### PPO control (held-out layouts)

| Policy | Success (%) | Apples eaten |
|---|---:|---:|
| PPO scratch | 68.0 ± 11.0 | 3.25 ± 0.31 |
| Frozen WM standard, no SADL | 0.0 ± 0.0 | 0.36 ± 0.05 |
| Frozen WM standard, SADL | 0.7 ± 1.5 | 0.61 ± 0.24 |
| Frozen WM stress, no SADL | 0.0 ± 0.0 | 0.25 ± 0.11 |
| Frozen WM stress, SADL | 1.3 ± 1.8 | 0.49 ± 0.22 |
| Fine-tune WM standard, no SADL | **76.7 ± 10.5** | 3.45 ± 0.22 |
| Fine-tune WM standard, SADL | 57.3 ± 18.8 | 2.80 ± 0.56 |
| Fine-tune WM stress, no SADL | 13.3 ± 15.5 | 1.59 ± 0.60 |
| Fine-tune WM stress, SADL | **27.3 ± 8.0** | 1.99 ± 0.24 |

Mean ± SD over 5 seeds (0–4), 60 held-out episodes per seed.

![PPO learning curves](figures/fig_ppo_curves.png)

![Final success](figures/fig_final_bars.png)

### Paired SADL effect (same seed)

| Regime | SADL − no SADL | Per-seed deltas |
|---|---:|---|
| standard, fine-tuned PPO | **−19.3 ± 19.2 pp** | −23.3, −20.0, +13.3, −33.3, −33.3 |
| stress, fine-tuned PPO | **+14.0 ± 16.4 pp** | +6.7, +20.0, +20.0, −10.0, +33.3 |

The standard regime is negative in 4/5 seeds; the stress regime is positive in 4/5 seeds. With only 5 seeds, these are descriptive paired effects, not a strong significance claim.

---

## Conclusions

1. **SADL's supply–demand mechanism is real.** It increases encoder excitation/canonical capacity and effective rank, especially when the encoder is collapsing.
2. **It is not a universal downstream win.** In the healthy regime, the default SADL weight (`0.01`) over-constrains this small 128-d model, reducing success from 76.7% to 57.3%.
3. **It is useful as a collapse repairer.** In the stress regime, SADL raises fine-tuned PPO success from 13.3% to 27.3%, but the absolute level remains far below the healthy baseline.
4. **Frozen world-model features are insufficient for control.** The main value of world-model pretraining here is a better PPO initialization / sample efficiency, not a directly frozen control representation.

A practical takeaway: for small JEPA world models, treat `sadl_weight` as a hyperparameter to validate rather than assuming the default helps.

---

## Reproduce

```bash
python -m pip install -r requirements.txt

# 1. Offline data (random fixed apple set per episode; no respawn)
python src/collect_data.py --out data/train_rand.npz --transitions 220000 --seed 4 \
  --layout-ids 0 --max-steps 120 --epsilon 0.25 --random-episode-prob 0.15 --random-layouts

python src/collect_data.py --out data/eval.npz --transitions 30000 --seed 3 \
  --layout-ids 90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119 \
  --max-steps 120 --epsilon 0.25 --random-episode-prob 0.15

# 2. World models (5 seeds, standard/stress, SADL on/off)
SEEDS="0 1 2 3 4" bash run_final_wm.sh

# 3. PPO (9 variants x 5 seeds)
SEEDS="0 1 2 3 4" bash run_final_ppo.sh

# 4. Post-hoc held-out evaluation and aggregation
for d in runs/final/ppo_*_s*; do
  python src/evaluate_policy.py --checkpoint "$d/final.pt" \
    --out "$d/posthoc_eval.json" --episodes 60 --seed 123
done
python src/summarize.py
python src/plot_results.py
python src/make_demo.py --checkpoint runs/final/ppo_ft_std_nosadl_s0/final.pt \
  --out figures/snake_demo.gif
```

Invariant and SADL-fidelity tests:

```bash
python tests/test_invariants.py
```

The test checks that apples never respawn, that the episode terminates exactly when all apples are eaten, and that the local SADL implementation matches upstream `CanonicalCapacityMatching(mode='reference_excitation_free_energy')` numerically.

---

## Repository layout

```text
src/snake_env.py          Snake environment, fixed apple sets, no respawn
src/collect_data.py       Offline random + heuristic trajectories
src/models.py             Encoder, projector, predictor, SIGReg, SADL port
src/train_world_model.py  World-model training (SADL on/off, standard/stress)
src/analyze_wm.py         Rollout error, effective rank, linear probes
src/ppo.py                PPO, frozen or fine-tuned world-model encoder
src/evaluate_policy.py    Post-hoc deterministic/stochastic evaluation
src/summarize.py          Aggregated result tables
src/plot_results.py       Figures
src/make_demo.py          Snake policy GIF
tests/test_invariants.py  Environment invariants + exact SADL port check
third_party/sadl_reference/  MIT-licensed upstream reference files used by the test
figures/                  Result figures and demo
runs/final/results_tables.md  Aggregated 5-seed tables
REPORT.md                 Full experiment report
```

`data/*.npz`, `runs/*/checkpoints`, and `logs/` are intentionally not committed. They can be regenerated with the commands above.

---

## Limitations

- 10×10 CPU study, not the ViT/LeWM/INTACT scale of the SADL paper.
- 5 seeds and 60 held-out episodes per seed; paired effects are descriptive.
- The encoder is a small CNN; the SIGReg batch normalization is a small-batch adaptation, although the SADL capacity/bridge terms match upstream exactly.
- PPO uses distance shaping and an apple-count curriculum during training; evaluation is unshaped and always uses four apples.
- Frozen-encoder results test whether a representation is sufficient for control; they do not imply that world-model pretraining is useless when fine-tuning is allowed.

## Sources

- SADL official repository: <https://github.com/zju3dv/SADL> (commit `193a50621ddfc47a5a5f07c5a93c700b2b22fefc`, MIT License).
- J. Sun et al., *SADL: On the Demand-Supply Geometry of Representation Collapse*, arXiv:2611.21596, 2026. <https://arxiv.org/abs/2611.21596>
- The `third_party/sadl_reference/` files are included under the upstream MIT license for the numerical fidelity test.

## Demo

![Snake demo](figures/snake_demo.gif)
