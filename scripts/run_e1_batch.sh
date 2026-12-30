#!/usr/bin/env bash
# CIRCUIT_DYNAMICS_PLAN E1: small batch (dense rerun) vs 8x batch, then Track 2 eval on both.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-gpu/bin/python
train() { local name=$1; shift; mkdir -p runs/$name
  echo "=== $(date -Is) train $name"
  $PY training/train_local_gpu.py --data-dir data/artifacts_local_py20 --run-dir runs/$name --seed 42 --compile \
      --keep-resume-at "$@" >> runs/$name/train.log 2>&1 || { echo "FAILED $name"; return 1; }; }
evalr() { local name=$1; mkdir -p results/e1/$name
  echo "=== $(date -Is) eval $name"
  $PY scripts/eval_track2.py --run-dir runs/$name --data-dir data/artifacts_local_py20 \
      --out-dir results/e1/$name --device cuda > results/e1/$name/eval.log 2>&1 || echo "EVAL FAILED $name"; }
train e1-bs16k-s42  --tokens-per-update 16384  --total-tokens 90e6  --ckpt-every-tokens 2e6 && evalr e1-bs16k-s42
train e1-bs131k-s42 --tokens-per-update 131072 --total-tokens 480e6 --ckpt-every-tokens 16e6 && evalr e1-bs131k-s42
echo "=== $(date -Is) E1 finished"
