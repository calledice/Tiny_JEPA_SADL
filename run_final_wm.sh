#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p runs/final logs/final
MAX_JOBS=${MAX_JOBS:-6}
ANALYSIS_JOBS=${ANALYSIS_JOBS:-2}
WM_THREADS=${WM_THREADS:-5}
SEEDS=${SEEDS:-"0 1 2"}

launch() {
  local name="$1"; shift
  local log="$ROOT/logs/final/${name}.log"
  echo "[launch] $name"
  TORCH_THREADS=${WM_THREADS} /home/scientist/.venv/bin/python src/train_world_model.py "$@" > "$log" 2>&1 &
  while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do wait -n; done
}

for seed in ${SEEDS}; do
  launch "wm_std_nosadl_s${seed}" \
    --data data/train_rand.npz --out "runs/final/wm_std_nosadl_s${seed}" \
    --seed "$seed" --steps 1200 --batch-windows 64 --horizon 8 --lr 1e-3 \
    --warmup 100 --eval-every 300 --threads ${WM_THREADS}
  launch "wm_std_sadl_s${seed}" \
    --data data/train_rand.npz --out "runs/final/wm_std_sadl_s${seed}" \
    --seed "$seed" --steps 1200 --batch-windows 64 --horizon 8 --lr 1e-3 \
    --warmup 100 --eval-every 300 --use-sadl --threads ${WM_THREADS}
  launch "wm_stress_nosadl_s${seed}" \
    --data data/train_rand.npz --out "runs/final/wm_stress_nosadl_s${seed}" \
    --seed "$seed" --steps 800 --batch-windows 16 --horizon 8 --lr 3e-3 \
    --warmup 0 --eval-every 200 --threads ${WM_THREADS}
  launch "wm_stress_sadl_s${seed}" \
    --data data/train_rand.npz --out "runs/final/wm_stress_sadl_s${seed}" \
    --seed "$seed" --steps 800 --batch-windows 16 --horizon 8 --lr 3e-3 \
    --warmup 0 --eval-every 200 --use-sadl --threads ${WM_THREADS}
done
wait
echo "[done] world models"

for d in runs/final/wm_*_s*; do
  name=$(basename "$d")
  /home/scientist/.venv/bin/python src/analyze_wm.py \
    --checkpoint "$d/final.pt" --data data/eval.npz \
    --out "$d/analysis.json" --seed 0 > "logs/final/analyze_${name}.log" 2>&1 &
  while [ "$(jobs -rp | wc -l)" -ge "$ANALYSIS_JOBS" ]; do wait -n; done
done
wait
echo "[done] analysis"