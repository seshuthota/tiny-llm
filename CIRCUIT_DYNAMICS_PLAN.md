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

**E1 result (2026-12-30): partial.** `results/e1/summary.json`, `results/figures/e1_batch.png`.

| run | tokens/step | tokens to 0.3 | steps to 0.3 | prose order gain at end |
|---|---|---|---|---|
| `e1-bs16k-s42` | 16,384 | 35.4M | 2,159 | 1.04 (90M) |
| `e1-bs131k-s42` | 131,072 | 124.9M | 953 | 1.13 (480M); 1.03 at 360M |
| Track 2 DiLoCo | 131,072 | 229.4M | 1,750 | 0.57 (360M) |

- r = 3.53: between the preregistered bars (≥ 4 "explains most", ≤ 2 "does not"), so **partial**. On a log scale
  the 8× batch accounts for ln 3.53 / ln 6.48 ≈ 67% of the DiLoCo/AdamW token gap.
- Not step-equivalent: the big batch needs 0.44× the steps (953 vs 2,159). The 8× batch is ~3.5× less
  token-efficient but ~2.3× more step-efficient, the usual picture below the critical batch size.
- The dense rerun confirms the old interpolated crossing (35.4M vs ≈ 35.9M).
- **Residual:** at the same 131k tokens per sequential step, DiLoCo needs 1.84× the tokens (229M vs 125M). → E2.

## E2. The residual 1.84× (DiLoCo vs big-batch AdamW at equal tokens per step)

*Preregistered 2026-12-30, after E1, before any E2 run.* Remaining differences between Track 2 and `e1-bs131k-s42`:
(i) cosine vs constant inner LR, (ii) DiLoCo's outer optimisation (8 workers × 50 local AdamW steps, averaged
pseudo-gradients, outer Nesterov lr 0.7 / momentum 0.9), (iii) data (Track 2's multidomain shards, one per worker,
vs the local py20 stream), (iv) numerics: Track 2 ran on 8 CPU VMs in plain fp32 (Gloo DDP, no autocast); every
local run uses bf16 autocast + TF32 on the GPU. Hardware itself changes only speed, but (iv) is a real difference
that REPORT §6's "three changes" list omits. Within-GPU comparisons (E1 runs vs each other, E2 arms vs
`e1-bs131k-s42`) share (iii) and (iv), so they are clean; only P3 compares against the CPU run.

Runs (seed 42, `data/artifacts_local_py20`, 131,072 tokens per sequential step, checkpoint every 13.1M tokens):
- `e2-bs131k-cos`: `e1-bs131k-s42` with Track 2's cosine (warmup 200, 7e-4 → 7e-5 over 2,750 steps = 360.4M).
- `e2-sim-const`: DiLoCo simulated on one GPU (`training/sim_diloco.py`, same update rule as `distributed/`),
  constant inner LR; at each sequential step the 8 workers read exactly the tokens `e1-bs131k-s42` read.
- `e2-sim-cos`: the same with the cosine schedule, i.e. Track 2's algorithm on the local data.

Predictions:
- **P1 (schedule is minor):** `e2-bs131k-cos` crosses within ±20% of 124.9M.
- **P2 (outer optimisation is the residual):** `e2-sim-const` crosses at ≥ 187M (≥ 1.5× 124.9M).
- **P3 (simulator reproduces Track 2):** `e2-sim-cos` crosses within ±25% of 229M. If P3 fails, data (iii) or an
  implementation difference matters and P1/P2 are read with that caveat.
- **Conditional (added before E2 started):** if P3 fails, rerun `e2-sim-cos` in fp32 (no autocast, TF32 off) to
  separate numerics (iv) from data (iii).
Attribution rule: a factor "accounts for" the residual if switching it alone moves the crossing ≥ 50% of the way
(log scale) from 124.9M to 229M.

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

**E2 result (2026-12-30): P1, P2, P3 all pass.** Run on Modal (3× L40S in parallel, `scripts/e2_modal.py`, ≈ $3.0
including a cancelled first launch) → `results/e2_modal/<arm>/track2_eval.json`, `results/e2_modal/summary.json`,
`results/figures/e2_residual.png`.

| run (131k tokens per sequential step) | tokens to 0.3 | steps | share of the 125M → 229M log gap |
|---|---|---|---|
| `e1-bs131k-s42` (AdamW, constant) | 124.9M | 953 | 0 |
| `e2-bs131k-cos` (AdamW, cosine) | 129.6M | 989 | 6% |
| `e2-sim-const` (DiLoCo sim, constant) | 207.1M | 1,580 | 83% |
| `e2-sim-cos` (DiLoCo sim, cosine) | 242.9M | 1,853 | 109% |
| Track 2 DiLoCo (CPU, fp32, multidomain shards) | 229.4M | 1,750 | 100% |

- **P1:** cosine alone moves the crossing +4% (within ±20%). The schedule is minor for AdamW.
- **P2:** DiLoCo's outer optimisation alone, on identical tokens per step, delays the crossing to 207M (≥ 187M);
  it accounts for 83% of the residual on a log scale.
- **P3:** the simulator with Track 2's schedule crosses at 243M, +6% from the CPU run (within ±25%). So numerics
  (bf16 GPU vs fp32 CPU) and data (local py20 stream vs Track 2's per-worker shards) matter little; the
  conditional fp32 arm is not needed.
- Not preregistered: cosine costs more under DiLoCo (+17%, 207M → 243M) than under AdamW (+4%). Cosine arms
  also end lower at 360M (prose order gain 0.78 AdamW / 0.51 DiLoCo vs 1.03 / 0.96 constant), as the decayed LR
  slows the late growth of induction.

**E1 + E2 decomposition of the 6.5× token gap (35.4M → 229M), log scale:** 8× batch per step ≈ 67%; DiLoCo's
outer optimisation ≈ 27%; cosine schedule ≈ 3% alone, ≈ 9% more in combination with DiLoCo; hardware, numerics
and data ≈ −3% (the CPU run was slightly *faster* than its GPU simulation).

**E3 step 2 result (2026-12-30): A and B both pass.** `scripts/run_e3_mixes.sh` → `results/e3/<arm>/`,
`results/e3/summary.json`, `results/figures/e3_repetition.png`.

| arm | p | ind2 rate (≈) | tokens to 0.3 | prose order gain at 90M | random-token induction attn | val loss cosmo / fineweb |
|---|---|---|---|---|---|---|
| `e3-rep000` | 0 | 3.4% | 37.3M | 0.85 | 0.43 | 3.274 / 4.379 |
| `e3-rep008` | 0.08 | 4.2% | 38.2M | 1.13 | 0.54 | 3.285 / 4.383 |
| `e3-rep036` | 0.36 | 6.8% | 29.3M | 4.03 | 0.86 | 3.296 / 4.360 |
| `e3-rep100` | 1.0 | 12.8% | 19.2M | 4.49 | 0.91 | 3.348 / 4.399 |

- **A:** raising the repetition rate by as much as 20% Python does (+22%) moves onset by +0.9M tokens (within
  ±5M). This is consistent with the Python null being a dose effect: Python adds too little repetition to a
  prose mix that already has plenty.
- **B:** at 3.7× the base rate, onset comes 49% earlier (19.2M vs 37.3M), and onset is ordered by rate. Chen et
  al.'s "repetitive data is a catalyst" transfers to 24M / 16k-token batches. Roughly, onset ∝ rate^−0.5.
- Not preregistered: repetition changes *how much* the model copies far more than *when* it starts. At 90M
  tokens, order gain on unmodified natural text is 4.0–4.5 nats (vs 0.85): the probe repeats a 100-token passage
  exactly, and these models learned to copy long spans. The cost is small: +0.07 nats on cosmopedia at p = 1,
  where 72% of rows carry a grammar-breaking splice.
- One seed per arm (Exp B's seed spread was 4.7M tokens): the rep036 and rep100 shifts (8M, 18M) exceed it.
