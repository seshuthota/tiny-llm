# Track 3 analyses (NEXT_STEPS_PLAN Workstream 1), 2026-12-29

All runs are local: the sweep on the RTX 5060 (`.venv-gpu`), the Fourier analysis on CPU (`.venv`). Cloud cost $0.

## 1.1 State-tracking depth-vs-hops sweep

`scripts/run_track3_depth_sweep.py` → `depth_sweep.json`, per-run metrics in `depth_sweep/`, figure via `scripts/plot_track3_depth_sweep.py` → `results/figures/track3_depth_vs_hops.png`.

Setup:
- Base config: `configs/track3_state_tracking.yaml` (RoPE+SwiGLU, d=128, 50k training samples).
- 4000 steps, matching the original run; 2 seeds (42, 43).
- Grid: n_layer=4 × n_ops ∈ {2,3,4,6}, and n_ops=6 × n_layer ∈ {2,4,6,8}.
- Control: 4 layers, 6 ops, trained for 12,000 steps (3×).
- Each validation example is also scored by its **dependency depth**: the number of operations on the backward trace from the queried variable (SWAP re-targets the trace, INC adds a hop, SET ends it). Depth 0 means the answer is just the variable's initial value.

| Config | Train acc | Val acc | Val acc by dependency depth d0 / d1 / d2 / d3 |
|---|---|---|---|
| 4L, 2 ops | 0.99 | 0.97–0.99 | 1.00 / 0.97–0.99 / 0.82–0.95 / — |
| 4L, 3 ops | 0.89–0.90 | 0.81–0.84 | 1.00 / 0.85–0.89 / 0.48 / 0.15–0.24 |
| 4L, 4 ops | 0.55–0.64 | 0.40–0.56 | 1.00 / 0.29–0.60 / 0.19–0.23 / 0.18–0.19 |
| 2L / 4L / 6L / 8L, 6 ops | 0.33 → 0.48 | **0.19–0.22 at every depth** | **0.15–0.20** / 0.23–0.28 / 0.16–0.20 / 0.14–0.18 |
| 4L, 6 ops, 12k steps | **0.94** | **0.15–0.17** | 0.16–0.20 / 0.17–0.19 / 0.13–0.17 / 0.12–0.13 |

Chance is 1/16 = 0.0625.

**Verdict: the "serial depth barrier" explanation (n_layer < n_ops) is refuted.**
1. **Adding layers does nothing at 6 ops.** 2, 4, 6 and 8 layers all end at 0.19–0.22 validation accuracy. 8 layers with 6 ops satisfies n_layer ≥ n_ops and still fails.
2. **At 6 ops the model fails even depth-0 questions** (0.15–0.20), where the answer is the variable's initial value and nothing needs composing. With 2–4 ops the same 4-layer model gets depth 0 at 1.00. So at 6 ops it never learns the task's basic retrieval step, let alone composition.
3. **Training longer turns it into memorisation.** Train accuracy goes 0.41 → 0.94 while validation *falls* 0.20 → 0.15. 50k fixed samples are enough to memorise but not to generalise at this sequence length.
4. **Where learning succeeds (2–4 ops), accuracy falls with the number of hops for each example.** For 3 ops: d1 0.87, d2 0.48, d3 0.20. That reflects how hard each extra hop is to learn, and it happens with 4 layers ≥ 3 ops. It's a learning-difficulty slope, not a hard depth cut-off.
5. The ~0.20 plateau at 6 ops is above chance. It's probably a shallow heuristic, for example copying a recently SET value.

**Likely cause:** a data and optimisation problem. Longer chains make the right answer a rarer, noisier signal, and the fixed 50k-sample set lets the model memorise instead. Cheap decisive tests, none run yet:
- **fresh samples every step** (unlimited data);
- a **curriculum** from 2 to 6 ops;
- supervising **intermediate states**.

If any of these solves 6 ops at 4 layers, the barrier is fully ruled out.

## 1.2 Mod-97 grokking: Fourier circuit and causal frequency ablation

`scripts/analyze_track3_fourier.py` → `fourier_ablation.json`, `results/figures/track3_fourier_spectrum.png`.

The embedding `tok_emb.weight[:97]` is projected onto the orthonormal real Fourier basis over Z_97. The final checkpoint is step 10,000; the run stopped around step 10.4k, before the configured 15,000.
- Top-5 frequencies: **k = 11, 19, 22, 36, 18**, holding 61% of the non-DC power.
- 8 frequencies hold 83%: {11, 19, 22, 36, 18, 1, 44, 4}.

| Step | Train acc | Val acc | Power in the 8 key frequencies |
|---|---|---|---|
| 1 | 0.01 | 0.01 | 0.17 (uniform ≈ 8/48 = 0.17) |
| 200 | 1.00 | 0.27 | 0.24 |
| 500 | 1.00 | 0.36 | 0.27 |
| 1000 | 1.00 | **1.00** | 0.40 |
| 2000 | 1.00 | 1.00 | 0.51 |
| 5000 | 1.00 | 1.00 | 0.81 |
| 10000 | 1.00 | 1.00 | 0.83 |

Causal ablations on the final checkpoint (baseline validation accuracy 1.000). "Input only" edits the input embedding alone; "tied" edits the input and the shared unembedding.

| Ablation | Input only | Tied |
|---|---|---|
| Remove the top-5 frequencies (61% of power) | **0.016** | 0.021 |
| Keep **only** the top-5 (+DC) | 0.837 | 0.851 |
| Keep **only** the 8 key frequencies (+DC) | **0.999** | 0.999 |
| Remove 5 random non-key frequencies (20 draws) | 1.000 (min 0.9998) | 1.000 |

**Findings:**
- **The algorithm lives in a sparse set of 5–8 frequencies.** Removing them destroys it; keeping only them preserves it fully.
- Memorisation comes first: train accuracy is 1.00 by step 200 while validation is 0.27. Generalisation arrives between steps 500 and 1000.
- Key-frequency power keeps rising long *after* grokking (0.40 → 0.83 between steps 1k and 5k). This is the "cleanup" phase, where unused frequencies are pruned by weight decay.
- The set of frequencies shifts after grokking: k = 36 and 44 grow late, and k ≈ 47, prominent at step 2000, fades.
- After grokking, train and validation accuracy collapse **together** several times and recover within a few hundred steps: step 3400 (0.50 / 0.46), 6400 (0.94 / 0.93) and 8400 (0.98 / 0.97). Because train accuracy drops too, these are optimisation spikes ("slingshot"-like instabilities, plausible with weight decay 1.0 and no gradient clipping), not a loss of the generalising circuit. Worth noting when quoting a single grokking step.

## 1.1b Fresh-data control (`scripts/run_track3_fresh_data.py` → `fresh_data_s{42,43}.json`)

Same 4-layer / 6-op model, optimiser and validation set as the sweep, but **every training batch is newly generated**: 12,000 steps × 256 = 3.07M unique samples, none identical to a validation sample. Memorisation is impossible.

| Step | s42 val (d0 / d1 / d2) | s43 val (d0 / d1 / d2) |
|---|---|---|
| 5,500 | ~0.25 | 0.25 (0.16 / 0.34 / 0.20) |
| 7,500 | ~0.25 | 0.34 (**1.00** / 0.36 / 0.21) |
| 9,000 | ~0.25 | 0.47 (0.97 / 0.59 / 0.32) |
| 12,000 | **0.25** (0.26 / 0.36 / 0.16) | **0.59** (1.00 / **0.82** / 0.36), still rising |

**Verdict:**
- **6 ops is learnable at 4 layers once memorisation is removed.** Seed 43 escapes the ~0.25 plateau at about step 6k. It learns depth-0 retrieval first (0.16 → 1.00 within ~1.5k steps), then depth 1 (→ 0.82), with depth 2+ starting to rise.
- The fixed-50k-sample failure was memorisation (train 0.94 / val 0.15), **not** a depth barrier.
- Seed 42 is still on the plateau at 12k steps. The time to escape varies a lot by seed, like a sudden **plateau → transition**, not a capacity limit.
- This matches the 2–4-op runs: depth 0 is learned first, and each additional hop is learned later and less completely.
- Not yet shown at 12k steps: whether seed 42 eventually escapes, and the final accuracy on depth ≥ 3. The 30k-step runs below settle both.

**30k-step runs (`fresh_data_30k_s{42,43}.json/.log`, 7.68M unique samples, 0 identical to a val sample):**

| Step | s42 val (d0 / d1 / d2 / d3 / d4) | s43 val (d0 / d1 / d2 / d3 / d4) |
|---|---|---|
| 10,000 | 0.25 (0.21 / 0.34 / 0.19 / 0.16 / 0.14) | 0.48 (0.79 / 0.64 / 0.33 / 0.23 / 0.19) |
| 14,000 | 0.35 (0.80 / 0.44 / 0.21 / 0.18 / 0.14) | 0.74 (1.00 / 0.98 / 0.59 / 0.29 / 0.20) |
| 16,000 | 0.55 (1.00 / 0.76 / 0.33 / 0.25 / 0.17) | 0.91 (1.00 / 1.00 / 0.90 / 0.73 / 0.50) |
| 20,000 | 0.65 (1.00 / 0.87 / 0.47 / 0.28 / 0.17) | 0.98 (1.00 / 0.99 / 0.98 / 0.98 / 0.81) |
| 30,000 | **0.997** (1.00 / 1.00 / 1.00 / 0.99 / 0.97) | **0.995** (1.00 / 1.00 / 1.00 / 1.00 / 0.96) |

- **Seed 42 escapes too**, at about step 13k, against about 7k for s43. Both seeds end at ≥ 0.995 validation accuracy. Depth 5 (14–18 questions) reaches 0.72–0.79.
- Hops are learned strictly in order of depth after the escape.
- **Final verdict:** 4 layers can do 6-op state tracking, including 4–5-hop answers. The original failure was memorisation plus a long, seed-dependent plateau.

## 1.1c Hidden progress during the plateau (`scripts/hidden_progress_analysis.py`, `scripts/plot_hidden_progress.py`)

Question: during the ~0.25 plateau, is the model improving in ways validation accuracy can't see?

Setup:
- Both fresh-data runs repeated for 16k steps, with a checkpoint every 250 steps (`--save-every 250`; checkpoints in `checkpoints_track3/hidden_progress_s{42,43}/`, not in git). Logs: `hidden_progress/train_s{42,43}.{json,log}`.
- The reruns follow the original runs closely (s42 at 16k: val 0.547 against 0.55; s43: 0.94 against 0.91).
- Escape (first checkpoint with depth-0 accuracy > 0.5): s43 at step 6,250, s42 at step 12,500.
- Measured at each checkpoint (`hidden_progress/analysis_s{42,43}.json`, figure `figures/hidden_progress.png`):
  - output behaviour on the validation set;
  - answer loss by dependency depth;
  - linear probes for every variable's current value, at the SEP after ops 0/2/4/6 and at the query position, after each block. The probes are trained on 4,000 fresh examples and tested on 2,000.
  - CKA with the last checkpoint;
  - weight norm;
  - attention from the query position to the tokens that name the queried variable.

| Plateau measure (step 500 → just before the escape) | s42 (500 → 11,250) | s43 (500 → 5,500) |
|---|---|---|
| Val accuracy | 0.242 → 0.252 | 0.246 → 0.252 |
| Val answer loss (nats) | 2.170 → 2.038 | 2.173 → 2.056 |
| Probability on any value currently held by a variable | 0.49 → 0.54 | 0.49 → 0.53 |
| p(correct) / p(held values) | 0.298 → 0.306 | 0.299 → 0.304 |
| Layer-0 attention, query → queried-variable tokens (best head) | **0.007 → 0.028** | 0.008 → 0.031 (step 4k) → 0.017 |
| Weight norm | 38.7 → 47.9 | 38.7 → 41.0 |
| CKA of the query-position residual with the last checkpoint | 0.36 → 0.40 | 0.15 → 0.15 |
| Probe gain over random init, swapped values (any layer or position) | ≤ 0 | ≤ 0 |

Findings:
1. **The plateau is a "pick some value from the context" strategy.**
   - About 78% of predictions are a value that some variable holds, but the model can't tell which variable was asked about. p(correct) / p(held values) stays at 0.30, chance among the ~3.3 distinct held values.
   - That explains the 0.25 accuracy.
   - Even depth-0 questions (variable never touched) score only ~0.22, so during the plateau the model does not look up the queried variable at all.
2. **There is real but small hidden progress.**
   - The loss falls by 0.12–0.13 nats while accuracy stays flat. Almost all of it comes from putting more probability on in-context values (0.49 → 0.54), not from choosing the right one.
   - The weights keep moving: the weight norm grows by 24% in s42 despite weight decay.
3. **The circuit that ends the plateau shows up early, as one attention head.**
   - In layer 0, attention from the query position to the tokens naming the queried variable grows about 4× during s42's plateau (0.007 → 0.028).
   - It then jumps (0.07 at 11.5k, 0.16 at 12k, 0.57 at 12.75k) about 750 steps before depth-0 accuracy moves. In s43 the jump comes about 500 steps before.
   - This "find the queried variable" head is the precursor: once it forms, depth 0 is solved, then depths 1, 2, 3 in order.
   - On its own the slow pre-jump rise is a weak signal: in s43 it rises to 0.03 and falls back to 0.017 before the jump.
4. **No hidden state tracking.**
   - Linear probes find no information about the variables' current values beyond what a random-initialisation model already gives, at any layer or position, at any point in the plateau.
   - Even after the escape, the probes at the SEP positions don't improve, and at the query position they gain only ~0.09 (s43, layer 3).
   - So the model never builds a running state as it reads the ops. It resolves the query backwards from the query position, which matches how depth is learned one hop at a time.
5. **The representation doesn't move toward the solution during the plateau** (CKA with the final checkpoint is flat). It changes only after the escape.

**Verdict:** the plateau is not completely flat underneath. Loss, weight norm and especially the variable-lookup attention head all move before accuracy does. But the progress is small and narrow: one attention pattern forming slowly and then all at once. It is not a hidden solution waiting to show. The lookup head is a usable early-warning signal, about 500–750 steps ahead. Caveat: the probes are linear and target all four variables, so they would miss non-linear or query-specific encodings.
