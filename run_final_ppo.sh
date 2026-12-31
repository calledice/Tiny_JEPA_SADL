#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON=${PYTHON:-python}
mkdir -p runs/final logs/final
MAX_JOBS=${MAX_JOBS:-6}
PPO_THREADS=${PPO_THREADS:-5}
SEEDS=${SEEDS:-"0 1 2 3 4"}
COMMON="--steps 245760 --n-envs 32 --rollout 256 --eval-every-updates 4 --eval-episodes 120 --eval-layouts 90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119 --shaping 0.2 --lr 5e-4 --ent-coef 0.003 --curriculum --random-layouts --threads ${PPO_THREADS}"

launch() {
  local name="$1"; shift
  echo "[launch] $name"
  TORCH_THREADS=${PPO_THREADS} "${PYTHON}" src/ppo.py --out "runs/final/${name}" --name "$name" "$@" > "logs/final/${name}.log" 2>&1 &
  while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do wait -n; done
}

for seed in ${SEEDS}; do
  launch "ppo_scratch_s${seed}" --seed "$seed" $COMMON

  launch "ppo_frozen_std_nosadl_s${seed}" --seed "$seed" $COMMON \
    --wm-checkpoint "runs/final/wm_std_nosadl_s${seed}/final.pt" --freeze-encoder
  launch "ppo_frozen_std_sadl_s${seed}" --seed "$seed" $COMMON \
    --wm-checkpoint "runs/final/wm_std_sadl_s${seed}/final.pt" --freeze-encoder
  launch "ppo_frozen_stress_nosadl_s${seed}" --seed "$seed" $COMMON \
    --wm-checkpoint "runs/final/wm_stress_nosadl_s${seed}/final.pt" --freeze-encoder
  launch "ppo_frozen_stress_sadl_s${seed}" --seed "$seed" $COMMON \
    --wm-checkpoint "runs/final/wm_stress_sadl_s${seed}/final.pt" --freeze-encoder

  launch "ppo_ft_std_nosadl_s${seed}" --seed "$seed" $COMMON --encoder-lr 1e-4 \
    --wm-checkpoint "runs/final/wm_std_nosadl_s${seed}/final.pt"
  launch "ppo_ft_std_sadl_s${seed}" --seed "$seed" $COMMON --encoder-lr 1e-4 \
    --wm-checkpoint "runs/final/wm_std_sadl_s${seed}/final.pt"
  launch "ppo_ft_stress_nosadl_s${seed}" --seed "$seed" $COMMON --encoder-lr 1e-4 \
    --wm-checkpoint "runs/final/wm_stress_nosadl_s${seed}/final.pt"
  launch "ppo_ft_stress_sadl_s${seed}" --seed "$seed" $COMMON --encoder-lr 1e-4 \
    --wm-checkpoint "runs/final/wm_stress_sadl_s${seed}/final.pt"
done
wait
echo "[done] PPO"
