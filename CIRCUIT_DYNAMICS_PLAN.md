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

**Step 1 result** (`scripts/repetition_stats.py` → `results/e3/repetition_stats.json`). Bigram-key induction-
predictable rate (ind2): cosmopedia 2.9%, fineweb-edu 4.6%, Python 14.0% (3–5× prose; median distance back 27
tokens vs 41–53). Training mixes (first 8M tokens): py0 3.42%, py20 4.18%, ratio **1.22**. Both predictions hold:
prose is ≥ 3%, and 20% Python adds only +22%. (The py20 mix rate is below the 0.2/0.8 blend of the val rates,
5.8%; not resolved, but it doesn't change the conclusion.)

**Step 2 design (preregistered 2026-12-30, before data was built).** `data/make_repeat_mix.py` splices a span of a
row's own text (16–64 tokens) later into the same 256-token row, in a fraction p of boundary-free rows of the py0
stream. Calibration on 8M tokens: ind2 ≈ 3.42% + 9.4% × p. Arms, all seed 42, 16,384 tok/step, constant LR, 90M
tokens, a checkpoint every 2M tokens, evaluated on the *unmodified* natural val sets:
- `e3-rep000` p = 0 (py0 dense rerun, base rate 3.4%)
- `e3-rep008` p = 0.08 (≈ 4.2%, matches py20's rate)
- `e3-rep036` p = 0.36 (≈ 6.8%, 2×)
- `e3-rep100` p = 1.0 (≈ 12.8%, 3.7×)

Metric: tokens to prose order gain ≥ 0.3 (as E1). Seed spread in Exp B was 4.7M tokens.
- **Prediction A (Python null explained):** `rep008` crosses within ±5M tokens of `rep000`.
- **Prediction B (repetition speeds up induction, Chen et al. transfers to this scale):** `rep100` crosses ≥ 30%
  earlier (in tokens) than `rep000`, and the crossings are ordered rep000 ≥ rep036 ≥ rep100.
- If B fails (rep100 within ±5M of rep000), within-context repetition is not the bottleneck for induction onset at
  24M / this data; the Python null then is not about repetition rate.
Confound stated in advance: splices also break grammar at two points per modified row, and their distances (median
≈ 80–90) are longer than Python's.

## E4. Does the layer-0 precursor predict the state-tracking escape?

REPORT §3.4: on 2 seeds, layer-0 query→queried-variable attention jumps 500–750 steps before depth-0 accuracy
moves. Re-run with 8 seeds, fresh data, checkpoints every 250 steps.

Definitions fixed now:
- precursor step = first checkpoint where that attention ≥ 0.10;
- escape step = first checkpoint where depth-0 accuracy ≥ 0.50.

**Prediction:** precursor precedes escape in ≥ 7/8 seeds, and precursor step predicts escape step across seeds
with Spearman ρ ≥ 0.7. A lead in < 6/8 seeds or ρ < 0.4 counts as a failure to replicate.

**E4 result (2026-12-30): replicated.** `scripts/run_e4_seeds.sh` → `results_track3/e4/precursor.json`.

| seed | 44 | 45 | 46 | 47 | 48 | 49 | 50 | 51 |
|---|---|---|---|---|---|---|---|---|
| precursor step | 8000 | 5500 | 8000 | 10000 | 12750 | 9000 | 8250 | 10250 |
| escape step | 9750 | 6500 | 8250 | 13500 | 13250 | 9750 | 8750 | 10500 |
| lead | 1750 | 1000 | 250 | 3500 | 500 | 750 | 500 | 250 |

- Precursor strictly first in 8/8 seeds; Spearman ρ = 0.86 (0.86 with tie correction; Pearson 0.89). Both
  preregistered bars (≥ 7/8, ρ ≥ 0.7) pass.
- The lead is short and variable (median 625 steps, range 250–3,500), so the precursor says *that* the escape is
  near, not exactly when. With the 2 earlier seeds (leads 500, 250 under the same definitions) it is 10/10.
