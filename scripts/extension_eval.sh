#!/usr/bin/env bash
# Evaluate one local run (EXTENSION_PLAN Exp A/B) with the Track 2 suite, on checkpoints up to MAX_TOKENS.
# usage: scripts/extension_eval.sh <run-name> <data-dir> <max-tokens> <tag> [sweep tokens...]
set -eu
cd "$(dirname "$0")/.."
name=$1 data=$2 maxtok=$3 tag=$4; shift 4
sweep=${*:-"131e6 197e6 262e6 360e6"}
view=runs/_views/${name}_${tag}
rm -rf "$view"; mkdir -p "$view/checkpoints/developmental"
for f in runs/$name/checkpoints/developmental/round_*_tokens_*.safetensors; do
  t=$(basename "$f" | sed -E 's/.*_tokens_0*([0-9]+)\.safetensors/\1/'); t=${t:-0}
  if [ "$t" -le "$maxtok" ]; then ln -s "$(realpath "$f")" "$view/checkpoints/developmental/"; fi
done
out=results/extension/$name/$tag
mkdir -p "$out"
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODE=${MODE:-both}  # eval | followups | both
[ "$MODE" != followups ] && .venv-gpu/bin/python scripts/gpu_capped.py ${GPU_FRAC:-0.42} scripts/eval_track2.py --run-dir "$view" --data-dir data/$data --out-dir "$out" --device cuda > "$out/eval.log" 2>&1
[ "$MODE" != eval ] && .venv-gpu/bin/python scripts/gpu_capped.py ${GPU_FRAC:-0.42} scripts/track2_followups.py --run-dir "$view" --data-dir data/$data --out "$out/followups.json" \
    --device cuda --sweep-tokens $sweep > "$out/followups.log" 2>&1
echo "eval done ($MODE): $name $tag"; exit 0
