# Circuit-formation dynamics: preregistered plan

*Written 2026-12-30, before any run below started. Results are added under each experiment without editing the
predictions.*

Question: what sets *when* a circuit forms? Four experiments, in order.

---

## E1. Is the 6× DiLoCo/AdamW induction gap a batch-size effect?

**Observation (REPORT §6.1).** Prose order gain ≥ 0.3 nats: ≈36M tokens with single-GPU AdamW (16,384 tok/step),
≈229M tokens with DiLoCo (8 workers × 16,384 tok/inner step).

**Re-reading.** Per sequential step these are ≈2,190 steps (AdamW) and ≈1,750 inner steps per worker (DiLoCo).
DiLoCo spends 8× more tokens per step. The token gap may be the critical-batch-size trade-off, not DiLoCo.

**Runs** (same model, `data/artifacts_local_py20`, same data order, seed 42, peak LR 7e-4, constant after 200
warmup steps, `training/train_local_gpu.py`):
- `e1-bs16k-s42`: 16,384 tok/step to 90M tokens, a checkpoint every 2M tokens (122 steps). A dense rerun of
  `local-24m-py20-s42`, whose 30M-token checkpoints make the crossing an interpolation.
- `e1-bs131k-s42`: 131,072 tok/step (8×), to 480M tokens (3,662 steps), a checkpoint every 16M tokens (122 steps).

Metric: prose order gain (mean of cosmopedia and fineweb-edu natural-text order gain, `scripts/eval_track2.py`);
crossing = first linear-interpolated crossing of 0.3 nats.

**Predictions / verdict rules** (r = big-batch tokens-to-0.3 ÷ small-batch tokens-to-0.3):
- **Batch size explains most of the gap** if r ≥ 4 (big batch needs ≥ 4× the tokens; pure step-equivalence is
  r = 8, DiLoCo/AdamW is ≈ 6.4).
- **Batch size does not explain it** if r ≤ 2.
- In between: partial; the remainder goes to E2.
- Secondary: steps-to-0.3 of the two runs within ±30% of each other ("step-equivalent").

Caveat stated in advance: same peak LR at 8× batch is not LR-tuned for the big batch; DiLoCo's inner workers
also used 7e-4, so this matches DiLoCo, not the best big-batch AdamW.

## E2. The residual gap (only if E1 leaves one)

Single-factor swaps from the big-batch run: cosine vs constant LR; DiLoCo's data order; DiLoCo outer Nesterov
(simulated on one GPU: 8 sequential inner trajectories of 50 steps, averaged). Predictions written before E2 starts.

## E3. Why did Python not speed up induction?

Chen, Luo & Pan (ICML 2026, *Mechanistic Data Attribution*) find repetitive structured data (LaTeX, HTML) speeds
up induction heads in Pythia. Our 20% Python did not (REPORT §6.1).

Step 1 (measurement, no training): within-context repetition statistics of each domain's training stream in
256-token windows: fraction of tokens whose preceding bigram/4-gram already occurred earlier in the window, the
distance back, and whether the next token matches the earlier continuation ("induction-predictable tokens").
- **Prediction:** Python has a higher induction-predictable rate than prose, but prose already has a non-trivial
  rate (≥ 3% of tokens), so 20% Python raises the mix rate by a small relative amount (< 30%).
Step 2 (controlled mixes) is designed from step 1's numbers and preregistered then.

## E4. Does the layer-0 precursor predict the state-tracking escape?

REPORT §3.4: on 2 seeds, layer-0 query→queried-variable attention jumps 500–750 steps before depth-0 accuracy
moves. Re-run with 8 seeds, fresh data, checkpoints every 250 steps.

Definitions fixed now:
- precursor step = first checkpoint where that attention ≥ 0.10;
- escape step = first checkpoint where depth-0 accuracy ≥ 0.50.

**Prediction:** precursor precedes escape in ≥ 7/8 seeds, and precursor step predicts escape step across seeds
with Spearman ρ ≥ 0.7. A lead in < 6/8 seeds or ρ < 0.4 counts as a failure to replicate.
