#!/usr/bin/env bash
# EXTENSION_PLAN Exp B (2 arms x 2 seeds, 360M tokens, constant LR after warmup) then Exp A (py20-s42 -> 1B tokens).
# Runs sequentially on the local GPU; each run logs to runs/<name>/train.log.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv-gpu/bin/python
run() {  # name data seed [extra args]
  local name=$1 data=$2 seed=$3; shift 3
  mkdir -p runs/$name
  if [ -f runs/$name/DONE_360M ] && [ "$*" = "" ]; then echo "skip $name"; return; fi
  echo "=== $(date -Is) start $name $*"
  if $PY training/train_local_gpu.py --data-dir data/$data --run-dir runs/$name --seed $seed --compile "$@" >> runs/$name/train.log 2>&1; then
    echo "=== $(date -Is) done $name"; return 0
  else
    echo "=== $(date -Is) FAILED $name"; return 1
  fi
}
run local-24m-py20-s42 artifacts_local_py20 42 && touch runs/local-24m-py20-s42/DONE_360M
run local-24m-py0-s42  artifacts_local_py0  42 && touch runs/local-24m-py0-s42/DONE_360M
run local-24m-py20-s43 artifacts_local_py20 43 && touch runs/local-24m-py20-s43/DONE_360M
run local-24m-py0-s43  artifacts_local_py0  43 && touch runs/local-24m-py0-s43/DONE_360M
run local-24m-py20-s42 artifacts_local_py20 42 --resume runs/local-24m-py20-s42/resume_tokens_0359989248.pt \
    --total-tokens 1.0e9 --ckpt-every-tokens 60e6 --keep-resume-at
echo "=== $(date -Is) queue finished"
