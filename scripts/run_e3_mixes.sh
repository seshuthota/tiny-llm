#!/usr/bin/env bash
# CIRCUIT_DYNAMICS_PLAN E3 step 2: four repetition arms (prose-only), 90M tokens each, then Track 2 eval.
# Waits for the E1 queue so two LM trainers never share the 8 GB GPU.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-gpu/bin/python
until grep -q "E1 finished" runs/e1_queue.log 2>/dev/null; do sleep 60; done
for n in 000 008 036 100; do
  name=e3-rep$n; mkdir -p runs/$name results/e3/$name
  echo "=== $(date -Is) train $name"
  $PY training/train_local_gpu.py --data-dir data/artifacts_rep_p$n --run-dir runs/$name --seed 42 --compile \
      --total-tokens 90e6 --ckpt-every-tokens 2e6 --keep-resume-at >> runs/$name/train.log 2>&1 || { echo "FAILED $name"; continue; }
  echo "=== $(date -Is) eval $name"
  $PY scripts/eval_track2.py --run-dir runs/$name --data-dir data/artifacts_rep_p$n \
      --out-dir results/e3/$name --device cuda > results/e3/$name/eval.log 2>&1 || echo "EVAL FAILED $name"
done
echo "=== $(date -Is) E3 finished"
