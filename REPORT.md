# Maritime TinyLM: CPU-Trained Small Language Models and How Their Circuits Form

*DRAFT, 2026-12-29. Tracks 1, 2 and 3 are complete. Track 4 has not been run.*

All numbers below come from files in this repo. Each section names its source. Corrections to earlier claims are recorded in the [appendix](#appendix-corrected-and-negative-results).

---

## 1. Summary

**Track 1: 7 models on TinyStories.** 3M–18M parameters; GPT-2 style vs RoPE+SwiGLU+RMSNorm; 3 seeds at 9M. All trained on CPU, with 15–16 developmental checkpoints each.

**Track 2: one 24M model** (RoPE+SwiGLU+RMSNorm, 16k BPE) on cosmopedia / fineweb-edu / Python, trained with DiLoCo across 8 CPU VMs (360M tokens, §4).

**Track 3: synthetic reasoning,** trained locally on the GPU.

| Model | Params | Tokens | Val loss | Diagnostic acc | Entity tracking | Natural-text order gain (nats) | Random-token copy acc |
|---|---|---|---|---|---|---|---|
| baseline-9m-s42 | 8.94M | 100M | 1.689 | 0.86 | 0.60 | 0.17 | 0.000 |
| t1-3m | 4.64M | 98M | 1.790 | 0.885 | 0.78 | 0.14 | 0.000 |
| t1-9m-s101 | 8.94M | 98M | 1.695 | 0.81 | 0.62 | 0.15 | 0.000 |
| t1-9m-s202 | 8.94M | 98M | 1.699 | 0.93 | 0.80 | 0.16 | 0.0005 |
| t1-9m-modern | 8.99M | 98M | 1.653 | 0.95 | 0.84 | **0.06** | 0.0005 |
| t1-18m | 15.6M | 147M | 1.561 | 0.94 | 0.84 | 0.17 | 0.000 |
| t1-18m-modern | 15.9M | 147M | **1.523** | **0.975** | **0.90** | 0.16 | 0.000 |

Sources: `results/track1_comparison.json`; `results/followups/natural_text_copying.json`, which uses the 18m runs' 125M-token checkpoints.

**Headline findings:**
1. **Learning order:** pronoun resolution first (~6M tokens), then causal continuation (~12M). Behavioural accuracy then plateaus at ~12M tokens while loss keeps falling (baseline: 0.84 → 0.86 accuracy as loss goes 2.48 → 1.69).
2. **Architecture beats seed-to-seed spread:**
   - Modern (RoPE+SwiGLU+RMSNorm) blocks improve loss by about 0.04 nats at both 9M and 18M.
   - Across seeds, 9M loss is stable (1.689–1.699), but entity-tracking accuracy swings 0.60–0.80.
3. **Why entity tracking fails:** in every model, the colour's information reaches the prediction position only in the last 1–2 layers, through a single head (§2.3). The model nudges its logits toward the mentioned colour in 100% of pairs but flips its answer in only 1/50 (baseline).
4. **No backup heads.** Single-head ablations leave accuracy intact because logit margins are large, not because other heads compensate (§2.4).
5. **Induction:**
   - No model learns general random-token copying.
   - All learn a weak, **gradually** emerging, order-dependent copying of *natural* text, about 0.15–0.18 nats (baseline L5H0 reaches 0.146 induction attention on natural text).
   - RoPE at 9M nearly eliminates it (0.06).
   - 18m-modern develops random-token induction *attention* (0.11) without any copying (§2.5).
   - With code and web text (Track 2, 24M), order gain reaches 0.44 / 0.71 / 1.02 nats (cosmopedia / fineweb-edu / Python) and random-token induction attention reaches 0.28 (L8H2). Both grow gradually from about 130M tokens. Random-token copy accuracy is still only 0.004 at 360M tokens (§4).
6. **Grokking (mod-97 addition)** generalises between steps 500 and 1000 using a sparse Fourier code. Ablating the top 5 frequencies drops validation accuracy from 1.00 to 0.016. Keeping only 8 frequencies retains 0.999 (§3.2).
7. **State tracking:** the "serial depth barrier" explanation is refuted.
   - With 50k fixed samples, extra layers don't help, and with 6 ops the model fails even the questions that need no composition.
   - With fresh data every step, the same 4-layer model escapes the plateau in one of two seeds (validation 0.59 and rising) and learns hops in order of depth (§3.1, §3.3).

---

## 2. Track 1: scaling, architecture and circuits on TinyStories

Setup:
- Data: TinyStories, 10k BPE, documents masked from each other.
- Training: fp32 on 16-vCPU Maritime VMs, `OMP_WAIT_POLICY=PASSIVE` with 4 ranks × 3 threads (about 5.4k tok/s for 9M).
- Developmental checkpoints spaced roughly log-uniformly.
- Diagnostics: 200 single-token clean/corrupted pairs in 4 categories (`evaluation/diagnostics_data.json`).

### 2.1 Loss and behaviour over training (baseline 9M)
![loss](results/figures/loss_curve.png)
![diagnostics](results/figures/diagnostic_emergence.png)

| Tokens | 0 | 1M | 4M | 12M | 25M | 50M | 100M |
|---|---|---|---|---|---|---|---|
| Val loss | 9.24 | 5.75 | 3.39 | 2.48 | 2.10 | 1.86 | 1.689 |
| Diagnostic acc | 0.555 | 0.47 | 0.585 | 0.84 | 0.815 | 0.845 | 0.86 |

- Pronoun accuracy reaches 0.96 by 6M tokens; causal continuation reaches 1.00 by 12M; narrative consistency 0.88 by 50M.
- Entity tracking never rises above its starting level (0.58–0.70).
- Logit lens: pronoun information appears suddenly at layer 2. Entity information peaks at layer 6 and the last layer *reduces* it.

### 2.2 Architecture and scale
![track1](results/figures/track1_comparison.png)

**RoPE models form strong previous-token heads early:** 0.40–0.72 by 2–4M tokens (t1-18m-modern L4H7 = 0.72; t1-9m-modern L4H4 = 0.39). GPT-2-style models score only 0.05–0.17 *on the random-token probe*. On real text, though, the GPT-2 baseline also has a 0.31 previous-token head (L3H4, Phase 3). So RoPE's advantage is **content-independent** previous-token attention, which fits relative position encoding. Source: `results/track1_circuits.json`, `results/developmental_eval.jsonl`.

### 2.3 Causal circuits: position-specific patching
Source: `results/followups/README.md` §1 and §3; `scripts/followup_patching.py`.

- Patching was done separately at three places: every position, only the swapped token, and only the final position. It used 165 aligned pairs, plus all 200 pairs for the final position.
- **MLP0** restores 0.83–0.98 *at the swapped token* and only 0.07–0.11 *at the final position*, in all 7 models. It acts as an extended embedding, not a reasoning circuit.
- **Pronouns:** the name's information moves to the final position across the middle layers. In the baseline, final-position restoration goes 0.01 → 0.33 (layer 3) → 0.70 (layer 6) → 0.90. One mid-to-late head does most of the moving, and which head depends on the seed: L5H2 for s101, L5H6 for s202, L2H3/L6H4 for s42.
- **Entity:** the colour's information stays at the colour token until the **last 1–2 layers**, then one head carries it to the final position:

  | Model | Head | Restoration |
  |---|---|---|
  | s42 | L6H3 | 0.64 |
  | s101 | L7H6 | 0.61 |
  | s202 | L7H0 | 0.47 |
  | 18m | L8H0 | 0.64 |
  | 18m-modern | L7H6 | 0.49 |

  Arriving that late leaves little computation after it. The RoPE models move it earlier (9m-modern: ≥0.5 by layer 5 of 8).
- **The same layout appears in every seed, but different heads do the work.**

### 2.4 No backup heads
Source: `results/followups/README.md` §4; `scripts/backup_head_test.py`.

Method: mean-ablate the top head (H1), the second head (H2), and both; measure direct logit attribution exactly through `ln_f`.
- Across all 7 models × 4 categories, the other heads' total direct contribution changes by −0.90 to +0.11 when H1 is removed. The largest single-head rise is +0.17.
- The logit-difference drop is roughly H1's own direct contribution, or larger.
- Pronoun heads combine **sub-additively** (−0.09 to −1.51), and removing H1 *lowers* downstream heads' contributions. That indicates serial composition, the opposite of backup.

### 2.5 Induction: natural text vs random tokens
Source: `results/followups/README.md` §2; `scripts/followup_copying.py`.

Method: 128 held-out TinyStories passages, 100 tokens each, scored on their second appearance under three prefixes: unrelated text, the same tokens shuffled, and the exact passage.
- About two thirds of the benefit from a repeat is plain word priming; the shuffled prefix already gets it.
- The **order-dependent** part is 0.14–0.18 nats in all GPT-2-style models. It grows gradually from about 12M to 65M tokens, with no phase transition.
- 9m-modern: 0.06.
- 18m-modern is the only model whose random-token induction attention rises (0.03 → 0.11, 25–80M tokens), but its random-token copy accuracy stays at 0.000.

---

## 3. Track 3: synthetic reasoning (local GPU, $0)

### 3.1 State tracking: data/optimisation failure, not a depth barrier
![depth sweep](results/figures/track3_depth_vs_hops.png)

Source: `results_track3/README.md`, `results_track3/depth_sweep.json`.

Grid: n_layer=4 × n_ops ∈ {2,3,4,6} and n_ops=6 × n_layer ∈ {2,4,6,8}, 2 seeds each, plus a 3×-longer training control.
- **With 4 layers, validation accuracy falls as ops increase:** 0.98 (2 ops), 0.83 (3), 0.48 (4), 0.20 (6).
- **At 6 ops, every depth from 2 to 8 layers stays at 0.19–0.22.** Depth-0 questions (answer = initial value) are also at 0.15–0.20, against 1.00 with 2–4 ops.
- **Training 3× longer memorises:** train 0.94, validation 0.15.
- **Fresh data every step** (§3.3) makes 6 ops learnable at 4 layers in one of two seeds.

### 3.2 Mod-97 grokking: sparse Fourier circuit, causally verified
![fourier](results/figures/track3_fourier_spectrum.png)

Source: `results_track3/README.md` §1.2, `results_track3/fourier_ablation.json`.

- Train accuracy is 1.00 by step 200 with validation at 0.27. Validation reaches 1.00 between steps 500 and 1000.
- Power in the 8 key frequencies {11, 19, 22, 36, 18, 1, 44, 4} grows from 0.17 (uniform) to 0.40 at grokking and 0.83 by step 5k, the cleanup phase.

| Ablation on the final checkpoint | Val acc |
|---|---|
| None | 1.000 |
| Remove top-5 frequencies (61% of power) | 0.016 |
| Keep only top-5 | 0.84 |
| Keep only the 8 key frequencies | 0.999 |
| Remove 5 random other frequencies (20 draws) | 1.000 |

The results are the same whether the input embedding alone or the tied unembedding is edited too. After grokking there are brief collapses in both train and validation accuracy (step 3400: 0.50 / 0.46), which recover within a few hundred steps. They are optimisation spikes.

### 3.3 Fresh-data control for state tracking
Source: `scripts/run_track3_fresh_data.py`, `results_track3/fresh_data_s{42,43}.json`.

Same 4-layer / 6-op model, but every batch is new: 3.07M unique samples, none matching the validation set.
- **Seed 43** escapes the ~0.25 plateau at about step 6k. It learns depth-0 retrieval first (0.16 → 1.00), then depth 1 (→ 0.82). Validation accuracy is **0.59 at 12k steps and still rising**.
- **Seed 42** is still on the plateau at 12k steps.

So the fixed-data failure was memorisation plus a long, seed-dependent optimisation plateau, not a depth barrier. Hops are learned in order of depth.

---

## 4. Track 2: 24M 3-domain DiLoCo (cosmopedia / fineweb-edu / Python)

Sources: `results/track2/track2_eval.json`, `results/track2/eval.log`, `results/track2/figures/`; training log `runs/tinylm-25m-diloco/results_25m/diloco_metrics.jsonl` (not in git).

Setup:
- Model: 23.99M parameters; 10 layers, d_model 384, 8 heads, d_ff 1024, RoPE + SwiGLU + RMSNorm, tied embeddings, 16k BPE, context 256.
- Data mix: cosmopedia-v2 45%, fineweb-edu 35%, Python (CodeSearchNet) 20%; documents masked from each other.
- DiLoCo: 8 workers × 50 inner steps (16,384 tokens/step) per outer round; outer Nesterov momentum (lr 0.7, momentum 0.9). 55 rounds = 360.4M tokens in 13.6 hours wall-clock. Final average worker loss 3.77.
- Evaluation: 12 checkpoints (every 5 rounds) with the same probes as Track 1. Natural-text induction uses 128 held-out 100-token passages per domain.

### 4.1 Per-domain loss

| Tokens | cosmopedia | fineweb-edu | Python |
|---|---|---|---|
| 33M | 5.47 | 6.11 | 5.68 |
| 98M | 4.08 | 5.11 | 4.68 |
| 197M | 3.53 | 4.68 | 4.12 |
| 360M | **3.25** | **4.40** | **3.63** |

Fineweb-edu, the most varied text, stays hardest. Different tokenizer and data, so these losses are not comparable with Track 1.

### 4.2 Induction: stronger than TinyStories, still gradual, still no random-token copying

| Tokens | Order gain: cosmo / fineweb / Python (nats) | Copy gain, Python | Random-token induction attn (head) | Prev-token attn | Random-token copy acc |
|---|---|---|---|---|---|
| 98M | 0.02 / 0.02 / −0.01 | 0.09 | 0.028 | 0.61 | 0.000 |
| 131M | 0.06 / 0.06 / 0.02 | 0.15 | 0.043 (L8H2) | 0.65 | 0.000 |
| 197M | 0.17 / 0.22 / 0.22 | 0.38 | 0.101 (L8H2) | 0.73 | 0.001 |
| 262M | 0.32 / 0.48 / 0.65 | 0.80 | 0.190 (L8H2) | 0.80 | 0.0015 |
| 360M | **0.44 / 0.71 / 1.02** | 1.15 | **0.277 (L8H2)** | 0.83 | **0.004** |

- Order gain is 3–6× Track 1's 0.14–0.18 nats, and still rising at 360M tokens.
- On Python, nearly all of the copy gain depends on order: 1.02 of 1.15 nats. On prose a larger share is word priming (cosmopedia: 0.44 of 0.76).
- One head, L8H2, is the top induction head on random tokens and on natural text in all three domains (natural-text attention 0.16 / 0.21 / 0.30).
- No phase transition: there is nothing until about 130M tokens, then a steady climb.
- **Answer to the Track 1 question:** code and varied web text do create much more pressure for induction than TinyStories. A dedicated head forms (0.28 random-token attention, against at most 0.11 in Track 1). But within 360M tokens it does not become working random-token copying.

### 4.3 Code vs prose modularity

- MLP neurons with Cohen's d > 1 (Python) or < −1 (prose) appear only in the final layer: L9 has 1.17% Python and 0.39% prose specialists. Layer 5 has 0.1% prose; every other layer has 0%.
- Mean |d| per layer is 0.08–0.12 in layers 0–7 and rises to about 0.29 in L9.
- Strongest neurons: L9N545 (d = +1.25, Python) and L9N711 (d = −1.16, prose).
- So the domains are mostly handled by shared neurons, and separation appears only right before the output.

### 4.4 Generations at 360M tokens

The samples have the shape of each domain but no coherence. "In physics, Newton's second law of motion states that the electrons of a radio emitted by a single cell can be re-certified by a proton…". The Python prompt (`def fibonacci…` plus a docstring) closes the code block after one line and continues as prose.

---

## 5. Track 4: LLM-judge and automated neuron labelling

*Not run. It needs the separate $50 AI-credit pool and the user's approval.*

---

## Appendix: corrected and negative results

| Original claim | Status | Evidence |
|---|---|---|
| "MLP0 restores 0.893 of the logit diff", read as a circuit | **Artefact**: all-positions patching re-inserts the token embedding; also misaligned 35/200 unequal-length pairs | §2.3; `results/followups/README.md` §1 |
| "Attention heads show redundancy/backup behaviour" | **Not supported**: no compensation; accuracy holds because of large margins | §2.4 |
| "100M tokens never forms induction heads" | **Too strong**: only true for random tokens; natural-text induction exists and emerges gradually | §2.5 |
| "TinyStories lacks pressure for general induction" (Track 1 analysis) | **Partly confirmed**: with code and web text (Track 2), random-token induction attention reaches 0.28 and order gain 0.44–1.02 nats, but random-token copying still fails (0.004) | §2.5, §4.2 |
| "Track 3B demonstrates the serial depth barrier" | **Refuted**: extra layers don't help, depth-0 questions fail, longer training memorises; with fresh data, 4 layers learns 6 ops (seed 43: 0.59 and rising) | §3.1, §3.3 |
| "GPT-2 learned positions stay at 0.05–0.12 prev-token" | True on random tokens only; the baseline has a 0.31 prev-token head on real text | §2.2 |

**Methodology rules adopted:**
- Patch at specific positions, on equal-length pairs only.
- Separate random-token from natural-text induction, and report order gain in nats.
- Claim backup heads only after an ablation-and-compensation test.
- Break synthetic-task accuracy down by dependency depth.

**Known gaps:**
- No error bars beyond 2–3 seeds.
- For the 18m runs, loss and diagnostics in the summary table are reported at 147M tokens (end of training), but the checkpoint-based analyses (patching, copying, backup heads) use the last downloaded checkpoint, 125M tokens.
- Narrative pairs also change the final token, so they partly test the last word itself.
- Direct logit attribution covers only the direct path.
- Track 2 is a single seed and a single size, so its comparison with Track 1 also changes the data, tokenizer, size and training method at once.
