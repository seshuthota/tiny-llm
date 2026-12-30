#!/usr/bin/env bash
# CIRCUIT_DYNAMICS_PLAN E4: 8 new seeds of fresh-data state tracking with dense checkpoints, then precursor analysis.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=.venv-gpu/bin/python
mkdir -p results_track3/e4
for s in 44 45 46 47 48 49 50 51; do
  [ -f results_track3/e4/train_s$s.json ] && { echo "skip $s"; continue; }
  echo "=== $(date -Is) seed $s"
  $PY scripts/run_track3_fresh_data.py --device cuda --seed $s --steps 20000 --eval-every 1000 \
      --save-every 250 --save-dir checkpoints_track3/e4_s$s --out results_track3/e4/train_s$s.json \
      > results_track3/e4/train_s$s.log 2>&1 || echo "FAILED $s"
done
$PY scripts/e4_precursor.py --seeds 44 45 46 47 48 49 50 51 > results_track3/e4/precursor.log 2>&1
echo "=== $(date -Is) E4 finished"
