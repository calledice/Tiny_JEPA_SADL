# Data

The large `.npz` trajectory files are intentionally not committed.

- `train_rand.json`, `eval.json`, `train.json` are metadata from the runs.
- Regenerate the training data with `src/collect_data.py --random-layouts`.
- Regenerate held-out evaluation data with layout ids `90..119`.
- See the root `README.md` for the exact commands.
