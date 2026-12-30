#!/usr/bin/env bash
# CIRCUIT_DYNAMICS_PLAN E2: schedule and DiLoCo-outer-optimisation arms at 131k tokens/step. Waits for the E3 queue.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-gpu/bin/python
D=data/artifacts_local_py20
until grep -q "E3 finished" runs/e3_queue.log 2>/dev/null; do sleep 60; done
evalr() { mkdir -p results/e2/$1; echo "=== $(date -Is) eval $1"
  $PY scripts/eval_track2.py --run-dir runs/$1 --data-dir $D --out-dir results/e2/$1 --device cuda > results/e2/$1/eval.log 2>&1 || echo "EVAL FAILED $1"; }
n=e2-bs131k-cos; mkdir -p runs/$n; echo "=== $(date -Is) train $n"
$PY training/train_local_gpu.py --data-dir $D --run-dir runs/$n --seed 42 --compile --tokens-per-update 131072 \
    --total-tokens 360.4e6 --cosine-total-tokens 360448000 --ckpt-every-tokens 13107200 --keep-resume-at >> runs/$n/train.log 2>&1 && evalr $n
for c in const cos; do n=e2-sim-$c; mkdir -p runs/$n; echo "=== $(date -Is) train $n"
  extra=""; [ $c = cos ] && extra=--cosine
  $PY training/sim_diloco.py --data-dir $D --run-dir runs/$n --seed 42 --rounds 55 --compile $extra >> runs/$n/train.log 2>&1 && evalr $n
done
echo "=== $(date -Is) E2 finished"
