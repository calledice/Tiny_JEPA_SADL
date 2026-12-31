"""Quick timing benchmark for the pure-NumPy CNN trainer on Snake data."""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "examples"))

import snake_sadl_compare as s1
from tiny_jepa.train import train_on_data

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 5
batch = int(sys.argv[2]) if len(sys.argv) > 2 else 32

train_data, heldout = s1.build_datasets()
t0 = time.time()
train_on_data(
    train_data["frames"], train_data["actions"], train_data["shaped"],
    pellet_xy=train_data["pellet"], agent_xy=train_data["agentxy"],
    valid=train_data["valid"], seed=501, log_every=0,
    steps=steps, batch=batch, lr=3e-4, reward_weight=2.0,
    dec_weight=0.25, variance_weight=1.0, rollout_steps=0,
    pred_residual=True, pred_target="ema", capacity="default",
    n_actions=s1.N_ACTIONS, architecture="cnn", encoder_dim=128,
    action_dim=32, pred_hidden=256, jepa_loss="mse",
    smooth_l1_beta=1.0, done_weight=0.5,
)
dt = time.time() - t0
print(f"threads={os.environ.get('OPENBLAS_NUM_THREADS','?')} "
      f"steps={steps} batch={batch} total={dt:.2f}s per_step={dt/steps:.3f}s",
      flush=True)
