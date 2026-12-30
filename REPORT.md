# Maritime TinyLM: CPU-Trained Small Language Models and How Their Circuits Form

*2026-12-30. All four tracks, the extension (§2.6, §5.3–5.5, §6) and the circuit-dynamics experiments (§7) are complete.*

All numbers below come from files in this repo. Each section names its source. Corrections to earlier claims are recorded in the [appendix](#appendix-corrected-and-negative-results).

---

## 1. Summary

**Track 1: 7 models on TinyStories.** 3M–18M parameters; GPT-2 style vs RoPE+SwiGLU+RMSNorm; 3 seeds at 9M. All trained on CPU, with 15–16 developmental checkpoints each.

**Track 2: one 24M model** (RoPE+SwiGLU+RMSNorm, 16k BPE) on cosmopedia / fineweb-edu / Python, trained with DiLoCo across 8 CPU VMs (360M tokens, §4).

**Track 3: synthetic reasoning,** trained locally on the GPU.

**Track 4: LLM judge** (`gpt-6.3-astra`) grading 500 blinded stories, and auto-labelling 40 Track 2 neurons (§5). A second judge, harder distractors on 160 neurons and a causal check follow in §5.3–5.5.

**Extension: the Track 2 model on one GPU** with plain AdamW: 20% vs 0% Python (2 seeds each, 360M tokens), and one run continued to 1B tokens (§6).

**Circuit dynamics (§7):** four preregistered experiments on what sets *when* a circuit forms: batch size, DiLoCo, repetition in the data, and a leading indicator.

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
   - No model copies random tokens *reliably* (top-1 ≤ 0.005 on uniform ids). Measured by loss against a fresh-segment control, though, every model has a weak random-token copying signal: 0.08–0.74 nats in Track 1, 1.1–2.0 nats in Track 2 (§2.5, §4.5). The earlier "0.000 copy accuracy" result hid this.
   - All learn a weak, **gradually** emerging, order-dependent copying of *natural* text, about 0.15–0.18 nats (baseline L5H0 reaches 0.146 induction attention on natural text).
   - RoPE at 9M nearly eliminates it (0.06).
   - 18m-modern develops random-token induction *attention* (0.11) without any copying (§2.5).
   - With code and web text (Track 2, 24M), order gain reaches 0.44 / 0.71 / 1.02 nats (cosmopedia / fineweb-edu / Python) and random-token induction attention reaches 0.28 (L8H2). Both grow gradually from about 130M tokens. Random-token copy accuracy is still only 0.004 at 360M tokens. This slowness belongs to the DiLoCo run: trained on one GPU with AdamW, the same model reaches these levels within 60M tokens (§6).
   - Mean-ablating the top 3 induction heads (L8H2, L9H4, L9H5) removes 70–81% of the natural-text order gain and 88% of the random-token copy gain; random control heads change neither (§4.5).
6. **Grokking (mod-97 addition)** generalises between steps 500 and 1000 using a sparse Fourier code. Ablating the top 5 frequencies drops validation accuracy from 1.00 to 0.016. Keeping only 8 frequencies retains 0.999 (§3.2).
7. **State tracking:** the "serial depth barrier" explanation is refuted.
   - With 50k fixed samples, extra layers don't help, and with 6 ops the model fails even the questions that need no composition.
   - With fresh data every step, the same 4-layer model **solves the task in both seeds**: validation 0.997 and 0.995 at 30k steps, with depths 0–4 at ≥ 0.96. Each seed first sits on a ~0.25 plateau of seed-dependent length (escape at about step 7k and 13k), then learns hops in order of depth (§3.1, §3.3). The plateau hides a little progress: loss falls by about 0.13 nats, and a layer-0 head that finds the queried variable forms slowly, then jumps 500–750 steps before accuracy moves; this replicates on 8 more seeds (§7.4). Linear probes find no hidden running state (§3.4).
8. **LLM-judged story quality** keeps rising from 12M to 100M tokens (2.08 → 3.02 of 5) while diagnostic accuracy is flat. The first judge ranks the 7 final models exactly by validation loss (ρ = −1.0); a second judge (`gpt-5.5`) agrees on the trend but gives ρ = −0.86, so "exactly" depends on the judge (§5.3). 18m-modern is best (3.42; real TinyStories 4.38). Coherence and creativity are the weak axes. Track 2 neuron explanations predict held-out activations with 0.87 accuracy, but against snippets that contain the same token without activating the neuron, accuracy drops to 0.68, near a 0.59 control (§5.4). The best-explained neurons are causal for the tokens they promote (§5.5).
9. **Python data is not needed for induction** (§6.1). With 0% vs 20% Python, prose induction forms at the same time (≈35–39M tokens) and to the same strength (1.34–1.38 vs 1.30–1.38 nats). A model that never saw code still forms strong induction heads (random-token induction attention 0.58–0.66), and 3 heads carry most of the copying in every run. Only the Python arm writes code that parses (23–24% vs 0%).
10. **Track 2's slow induction came from how it was trained.** The same model and data on one GPU with AdamW and a constant learning rate crosses 0.3 nats of prose order gain about 6× sooner than DiLoCo (≈36M vs ≈229M tokens) and copies random tokens (top-1 0.11–0.17 vs 0.004). Continuing to 1B tokens strengthens natural-text induction (prose order gain 1.30 → 1.85) but not code/prose modularity or parseable Python (§6.2).
11. **The 6× gap, explained (§7.1–7.2).** About two-thirds is batch size per sequential step: AdamW at DiLoCo's 131k tokens per step needs 3.5× the tokens (but 0.44× the steps). Most of the rest is DiLoCo's outer optimisation: simulated on one GPU with identical data, it delays onset from 125M to 207M tokens. The cosine schedule adds ~10%, mostly through DiLoCo. Hardware and fp32 vs bf16 don't matter (simulation within 6% of the CPU run).
12. **Repetition in the data speeds induction up; Python just adds too little (§7.3).** Python has 3–5× prose's rate of induction-predictable tokens, but 20% Python raises the mix's rate by only 22%, which moves onset by 0.9M tokens. Raising the rate 3.7× with in-row repeats (no code) brings onset 49% earlier (19M vs 37M tokens) and quintuples late copying.
13. **The state-tracking precursor replicates (§7.4).** On 8 new seeds, with definitions fixed in advance, the layer-0 head forms before the plateau escape in 8/8 seeds (ρ = 0.86), but the lead is short and variable (250–3,500 steps).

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
- The plateau is in the diagnostics only: LLM-judged story quality keeps rising from 12M to 100M tokens (2.08 → 3.02 of 5, §5.1). Loss on rare words and on repeated character names keeps falling too (§2.6).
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

**Random-token copying measured by loss** (`scripts/random_copy_all_models.py` → `results/followups/random_copy_by_loss.json`; final checkpoints, 128 sequences):
- The second copy of a random segment is compared with a *new* random segment after the same prefix: `copy gain = loss(new) − loss(repeat)`. This control matters: on uniform token ids the models are confidently wrong (loss 11–14 nats, above the ln V ≈ 9.2–9.7 of uniform guessing), so "loss dropped from the first copy" alone would be misleading.
- Copy gain on uniform ids at segment length 16 / 32 / 64 (nats):

  | Model | S=16 | S=32 | S=64 | Unigram-sampled ids, S=16 |
  |---|---|---|---|---|
  | baseline-9m-s42 | 0.57 | 0.31 | 0.17 | 1.41 |
  | t1-3m | 0.74 | 0.36 | 0.25 | 1.38 |
  | t1-9m-s101 | 0.61 | 0.38 | 0.19 | 1.33 |
  | t1-9m-s202 | 0.65 | 0.29 | 0.20 | 1.34 |
  | t1-9m-modern | 0.30 | 0.15 | 0.08 | 1.00 |
  | t1-18m | 0.63 | 0.32 | 0.19 | 1.54 |
  | t1-18m-modern | 0.49 | 0.29 | 0.18 | 1.15 |
  | t2-24m-diloco (§4.5) | 2.03 | 1.58 | 1.14 | 2.75 |

- So every TinyStories model raises the probability of the repeated random token. The median rank of the correct token improves from about 5,000 to 3,200–4,700 of 10,000, but it almost never reaches the top (top-1 ≤ 0.002, top-5 ≤ 0.005).
- The gain shrinks as segments get longer, and does not grow with model size. 9m-modern again has the least.
- With ids drawn from real-text token frequencies the effect is larger: top-1 0.03–0.05 vs 0.02 for a new segment.
- **Correction:** "random-token copying stays at 0" was a property of the top-1 accuracy metric, not of the models. The accurate statement is that copying of random tokens is weak and unreliable, not absent.

### 2.6 What improves during the 12M → 100M diagnostic plateau (EXTENSION_PLAN Exp E)

Source: `scripts/tinystories_hidden_progress.py` → `results/followups/tinystories_hidden_progress.json`, `results/figures/tinystories_hidden_progress.png`.

Setup:
- baseline-9m, all 15 developmental checkpoints.
- Data: 12,000 stories (2.2M tokens) from the official TinyStories validation split. Its loss levels are about 0.2 nats higher than §2.1's validation numbers.

![tinystories hidden progress](results/figures/tinystories_hidden_progress.png)

| Loss by token type (nats) | 12M | 100M | Drop | Share of the total drop |
|---|---|---|---|---|
| all tokens | 2.80 | 1.91 | 0.90 | 100% |
| frequency: top-100 / 100–1000 / rarer | 1.68 / 3.84 / 6.93 | 1.22 / 2.64 / 4.17 | 0.47 / 1.20 / **2.76** | 32% / 38% / 30% |
| first occurrence in the story / already seen in the story | 3.40 / 2.20 | 2.50 / 1.31 | 0.90 / 0.90 | 50% / 50% |
| character name, first mention / **later mention** | 4.00 / 3.72 | 3.13 / **1.59** | 0.87 / **2.14** | 1% / 3% |
| position 1–31 / 32–127 / 128–255 | 2.00 / 2.92 / 3.04 | 1.51 / 1.98 / 2.00 | 0.49 / 0.94 / 1.04 | 9% / 54% / 37% |

- **The improvement is broad, not one skill.** It is split evenly between new words and words already used in the story. Per token, the largest gains are on mid-frequency and rare words: vocabulary and content.
- **In-context entity recall improves sharply.** The loss on a character's name when it reappears falls from 3.72 to 1.59 nats, while a first mention improves only 0.87. Most of this happens before ~80M tokens, after which it is flat. The diagnostics' single-token entity pairs (§2.3) don't capture it.
- **Later context is used better:** the drop at positions 32–255 is about twice that at positions 1–31.
- **No hidden entity representation was found.** A linear probe for "which of the 16 commonest names was introduced ≥ 40 tokens earlier", read from the residual stream, reaches only 0.69 at best (majority class 0.40; a random-init model already gives 0.58). It stops rising after ~35M tokens.
- **The representation barely moves after 16M tokens:** CKA between neighbouring checkpoints is ≥ 0.98. The gains come from fine-grained changes, not reorganisation.
- So the "plateau" in §2.1 is in the 200 diagnostic pairs only. Loss keeps falling across the board, entity recall included, and judged quality rises with it (§5.1).

---

## 3. Track 3: synthetic reasoning (local GPU, $0)

### 3.1 State tracking: data/optimisation failure, not a depth barrier
![depth sweep](results/figures/track3_depth_vs_hops.png)

Source: `results_track3/README.md`, `results_track3/depth_sweep.json`.

Grid: n_layer=4 × n_ops ∈ {2,3,4,6} and n_ops=6 × n_layer ∈ {2,4,6,8}, 2 seeds each, plus a 3×-longer training control.
- **With 4 layers, validation accuracy falls as ops increase:** 0.98 (2 ops), 0.83 (3), 0.48 (4), 0.20 (6).
- **At 6 ops, every depth from 2 to 8 layers stays at 0.19–0.22.** Depth-0 questions (answer = initial value) are also at 0.15–0.20, against 1.00 with 2–4 ops.
- **Training 3× longer memorises:** train 0.94, validation 0.15.
- **Fresh data every step** (§3.3) makes 6 ops fully learnable at 4 layers (both seeds ≥ 0.995).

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
Source: `scripts/run_track3_fresh_data.py`, `results_track3/fresh_data_30k_s{42,43}.json` (30k steps). The earlier 12k-step runs are `fresh_data_s{42,43}.json`.

Same 4-layer / 6-op model, but every batch is new: 30,000 steps × 256 = 7.68M unique samples, none matching a validation sample.

| Step | s42 val (d0 / d1 / d2 / d3 / d4) | s43 val (d0 / d1 / d2 / d3 / d4) |
|---|---|---|
| 10,000 | 0.25 (0.21 / 0.34 / 0.19 / 0.16 / 0.14) | 0.48 (0.79 / 0.64 / 0.33 / 0.23 / 0.19) |
| 14,000 | 0.35 (0.80 / 0.44 / 0.21 / 0.18 / 0.14) | 0.74 (1.00 / 0.98 / 0.59 / 0.29 / 0.20) |
| 16,000 | 0.55 (1.00 / 0.76 / 0.33 / 0.25 / 0.17) | 0.91 (1.00 / 1.00 / 0.90 / 0.73 / 0.50) |
| 20,000 | 0.65 (1.00 / 0.87 / 0.47 / 0.28 / 0.17) | 0.98 (1.00 / 0.99 / 0.98 / 0.98 / 0.81) |
| 25,000 | 0.99 (1.00 / 1.00 / 0.98 / 0.97 / 0.91) | 0.99 (1.00 / 1.00 / 1.00 / 0.99 / 0.90) |
| 30,000 | **0.997** (1.00 / 1.00 / 1.00 / 0.99 / 0.97) | **0.995** (1.00 / 1.00 / 1.00 / 1.00 / 0.96) |

- **Both seeds solve 6-op state tracking with 4 layers.** Depth 5 (14–18 validation questions) reaches 0.72–0.79.
- Each seed first sits on a ~0.25 plateau. Its length depends on the seed: the escape comes at about step 7k for s43 and 13k for s42. A 12k-step run had looked like "s42 never learns".
- After escaping, hops are learned strictly in order: depth 0, then 1, then 2, and so on, each a few thousand steps after the previous one.

So the fixed-data failure was memorisation (50k samples, train 0.94 / val 0.15) plus a long, seed-dependent plateau. It was not a depth or capacity limit: 4 layers handle answers that need 4–5 dependency hops.

### 3.4 What happens during the plateau

Sources: `scripts/hidden_progress_analysis.py`, `results_track3/hidden_progress/`, `results_track3/README.md` §1.1c. Both seeds were rerun for 16k steps with a checkpoint every 250 steps.

- **During the plateau the model picks some in-context value without knowing which variable was asked about.** About 78% of predictions are a value that some variable holds. p(correct) / p(held values) stays at chance (0.30), which gives the 0.25 accuracy. Even depth-0 questions score only ~0.22.
- **There is small hidden progress.** Answer loss falls by 0.12–0.13 nats while accuracy is flat, almost entirely from more probability on in-context values. The weight norm grows by 24% (s42).
- **One attention head is the leading indicator.** Layer-0 attention from the query to the queried variable's tokens grows about 4× during s42's plateau (0.007 → 0.028). It then jumps to 0.16–0.57, 500–750 steps before depth-0 accuracy moves, in both seeds (on 8 more seeds with preregistered definitions: first in 8/8, lead 250–3,500 steps, §7.4). After that, depths 0, 1, 2… are solved in order.
- **No hidden running state.** Linear probes for the variables' current values beat a random-initialisation model at no layer or position, before or after the escape. They gain only ~0.09 at the query position once the task is solved. The model appears to resolve the query backwards rather than maintaining a linearly readable running state as it reads (though simple linear probes cannot rule out a nonlinear encoding).
- CKA with the final checkpoint is flat throughout the plateau, so the representation reorganises only after the escape.

![hidden progress](results_track3/figures/hidden_progress.png)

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

![track2 domain scaling](results/track2/figures/track2_domain_scaling.png)

### 4.2 Induction: stronger than TinyStories, still gradual, weak on uniform random tokens (see §4.5)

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
- **Answer to the Track 1 question:** code and varied web text do create much more pressure for induction than TinyStories. A dedicated head forms (0.28 random-token attention, against at most 0.11 in Track 1). But within 360M tokens copying of uniform random tokens stays weak and unreliable: top-1 accuracy is 0.004, though the loss-based copy gain is 1.1–2.0 nats (§4.5).

![track2 natural-text induction](results/track2/figures/track2_natural_text_induction.png)
![track2 induction over training](results/track2/figures/track2_induction_phase_transition.png)

### 4.3 Code vs prose modularity

- MLP neurons with Cohen's d > 1 (Python) or < −1 (prose) appear only in the final layer: L9 has 1.17% Python and 0.39% prose specialists. Layer 5 has 0.1% prose; every other layer has 0%.
- Mean |d| per layer is 0.08–0.12 in layers 0–7 and rises to about 0.29 in L9.
- Strongest neurons: L9N545 (d = +1.25, Python) and L9N711 (d = −1.16, prose).
- So the domains are mostly handled by shared neurons, and separation appears only right before the output.

![track2 modularity](results/track2/figures/track2_code_vs_prose_modularity.png)

### 4.4 Generations at 360M tokens

The samples have the shape of each domain but no coherence. "In physics, Newton's second law of motion states that the electrons of a radio emitted by a single cell can be re-certified by a proton…". The Python prompt (`def fibonacci…` plus a docstring) closes the code block after one line and continues as prose.

---

### 4.5 Follow-ups: which heads do the copying, and how strong is random-token copying?

Sources: `scripts/track2_followups.py` → `results/track2/followups.json`; `scripts/random_copy_all_models.py`.

**Head ablation.** Each head's output (`attn_z`) is replaced by its mean over 96 natural-text sequences from all three domains. Natural-text probes as in §4.2. Random-token copy gain uses 64-token uniform-id segments against a fresh-segment control.

| Ablated heads | Order gain: cosmo / fineweb / Python | Val loss: cosmo / fineweb / Python | Random-token copy gain |
|---|---|---|---|
| none | 0.44 / 0.71 / 1.02 | 3.31 / 4.42 / 3.63 | 1.14 |
| L8H2 (top induction) | 0.31 / 0.46 / 0.62 | 3.32 / 4.45 / 3.73 | 0.66 |
| L8H2 + L9H4 + L9H5 (top 3 induction) | **0.13 / 0.18 / 0.19** | 3.38 / 4.53 / **3.94** | **0.14** |
| L7H0 (top prev-token, 0.82) | 0.36 / 0.55 / 0.82 | 3.33 / 4.44 / 3.66 | 0.78 |
| L7H0 + L5H3 (top 2 prev-token) | 0.34 / 0.51 / 0.75 | 3.36 / 4.47 / 3.69 | 0.74 |
| 8 random single heads (range) | 0.43–0.46 / 0.71–0.72 / 1.02–1.05 | +0.00–0.03 | 1.14–1.21 |
| 3 random heads together | 0.47 / 0.73 / 1.07 | 3.35 / 4.43 / 3.68 | 1.21 |

- **Three late heads (L8H2, L9H4, L9H5) carry most of the in-context copying.** Ablating them removes 70–81% of the natural-text order gain and 88% of the random-token copy gain. Matched random heads do nothing.
- Python is the domain that depends on them most: its validation loss rises by 0.31 nats, against 0.07 for cosmopedia.
- The previous-token heads matter less: removing the top two takes 22–27% of the order gain. Other heads probably share the previous-token role (5 heads have prev-token scores of 0.58–0.82).

**Random-token copying vs segment length, token distribution and training** (fresh-segment control):

| Setting (final checkpoint unless stated) | Copy gain (nats) | Top-1 acc: repeat / new | Median rank of target: repeat / new |
|---|---|---|---|
| Uniform ids, S=8 | 2.24 | 0.004 / 0.000 | 3,204 / 8,268 |
| Uniform ids, S=32 | 1.58 | 0.004 / 0.000 | 4,391 / 8,147 |
| Uniform ids, S=127 | 0.70 | 0.002 / 0.000 | 6,530 / 8,052 |
| Unigram ids, S=16 | 2.75 | 0.095 / 0.014 | 172 / 1,768 |
| Unigram ids, S=16, three copies | 3.20 | 0.126 / 0.014 | 104 / 1,684 |
| Uniform ids, S=32, at round 20 / 30 / 40 / 55 | 0.22 / 0.41 / 0.91 / 1.58 | — | — |

- Random-token copying is real and grows steadily through training, roughly in step with L8H2's attention (0.08 → 0.39 at S=32). There is no jump.
- It is strongest for short segments and fades with distance. A third copy helps a little.
- On tokens drawn from real-text frequencies it reaches 9–13% top-1 accuracy (a new segment gets 1.4%). On uniform ids, top-1 stays below 1%. Rare token ids are hard for the model to produce at all: even with the copy signal, their median rank is in the thousands.
- So the model has a working but weak, distance-limited induction mechanism. The "0.004 copy accuracy" figure understates it.

---

## 5. Track 4: LLM-judge story grading and neuron auto-interpretability

Source: `results/track4/README.md`, `results/track4/summary.json`, `results/figures/track4_llm_judge_scores.png`.

**Judge:** `gpt-6.3-astra` via Maritime's LLM gateway (Maritime AI credits). Requests were stateless and blinded, and the model id was checked on every response. Total LLM cost **$2.21**. A first partial pass on the Codex template's default `gpt-5.5` was discarded.

### 5.1 Story quality (500 blinded stories, 50 fixed prompts × 10 models; 1–5 per axis)

![track4](results/figures/track4_llm_judge_scores.png)

| Model | Grammar | Coherence | Consistency | Creativity | Overall |
|---|---|---|---|---|---|
| baseline-9m @ 4M / 12M / 50M | 1.20 / 3.00 / 3.88 | 1.00 / 1.62 / 2.48 | 1.10 / 2.00 / 2.92 | 1.10 / 1.70 / 2.00 | 1.10 / 2.08 / 2.82 |
| baseline-9m-s42 | 4.34 | 2.50 | 3.00 | 2.22 | 3.02 |
| t1-9m-s101 / s202 | 4.32 / 4.24 | 2.62 / 2.62 | 2.88 / 3.00 | 2.24 / 2.00 | 3.02 / 2.96 |
| t1-3m | 4.06 | 2.38 | 2.74 | 2.02 | 2.80 |
| t1-18m | 4.32 | 2.84 | 3.32 | 2.38 | 3.21 |
| t1-9m-modern | 4.28 | 2.58 | 3.04 | 2.22 | 3.03 |
| t1-18m-modern | **4.58** | **3.14** | **3.56** | **2.40** | **3.42** |
| real TinyStories (reference) | 4.82 | 4.44 | 4.94 | 3.30 | 4.38 |

- **Quality keeps improving after the behavioural plateau.** Diagnostic accuracy is flat from 12M to 100M tokens (0.84 → 0.86), but judged quality rises from 2.08 to 3.02 (p < 0.001, paired by prompt). §2.1's "plateau" is a plateau of the 200 diagnostic pairs, not of story quality.
- **Judged quality tracks validation loss, not diagnostic accuracy.** Across the 7 final models the rank correlation is −1.0 with val loss and 0.68 with diagnostic accuracy. A second judge gives −0.86, so this is a strong correlation, not an exact ordering (§5.3). Seed differences in entity-tracking accuracy (0.60–0.80) do not show up as judged consistency (2.88–3.00).
- **18m-modern is best** (+0.41 over the baseline, p = 0.001); 3m is worst (−0.22, p = 0.016). Modern blocks give no judged gain at 9M (+0.02, p = 0.91). At 18M they give +0.21 (p = 0.09).
- **The weak axes are coherence and creativity** (2.4–3.1 and 2.0–2.4, against 4.4 and 3.3 for real stories). Grammar is nearly at the reference level.
- **Judge reliability:** a blind re-grade of 50 stories matches exactly 78–90% of the time, always within ±1; overall r = 0.95.

### 5.2 Neuron auto-interpretability (Track 2: 20 Python-preferring + 20 prose-preferring MLP neurons)

- The judge explains each neuron from its 15 top-activating snippets. In a separate request, given only that explanation, it picks the 5 top-activating snippets among 10 held-out ones (chance 0.50).
- **Detection accuracy 0.87** (Python 0.82, prose 0.92); 85% of neurons reach ≥ 0.8. Explanations are specific, for example "commas separating arguments in Python function calls" (L9N803) and "'and' linking bounds in 'between X and Y'" (L5N977).
- Several prose-preferring neurons are explained as code tokens, so the code/prose split of §4.3 is a tendency, not a partition. The random half of the held-out set is easy to reject, so 0.87 is lenient.

### 5.3 Second judge (EXTENSION_PLAN D.1)

Sources: `scripts/track4_judge.py --model gpt-5.5 --tag judge2`, `scripts/track4_judge2_analyze.py` → `results/track4/judge2_summary.json`, `results/figures/track4_judge2_agreement.png`.

The same 600 blinded stories (500 model stories, 50 real TinyStories, 50 re-grades) were regraded by **`gpt-5.5`**, using the same rubric and batches.
- The Maritime credit route accepts only OpenAI models (`gpt-6.3-astra`, `gpt-5.5`, `gpt-5.2`, `gpt-5.1`, `gpt-4.1`); Gemini, Claude, Grok, DeepSeek and Llama were rejected. **The two judges are different generations but not independent model families.**
- LLM cost for the second judge: about $2.4.

| | Judge 1 (gpt-6.3-astra) | Judge 2 (gpt-5.5) |
|---|---|---|
| Per-story agreement, overall score | — | Pearson r = **0.94**, Spearman 0.90 (per axis r = 0.77–0.91, within ±1 on 99–100%) |
| baseline-9m @ 4M / 12M / 50M / 100M | 1.10 / 2.08 / 2.82 / 3.02 | 1.20 / 2.09 / 2.79 / 2.93 |
| 12M → 100M climb (paired by prompt) | +0.94, p < 0.001 | **+0.84, p < 0.001** |
| 18m-modern vs baseline | +0.41, p = 0.001 | +0.49, p < 0.001 |
| 18m-modern vs 18m | +0.21, p = 0.09 | +0.27, p = 0.03 |
| 9m-modern vs baseline | +0.02, p = 0.91 | +0.10, p = 0.34 |
| Spearman with val loss, 7 final models | −1.0 | **−0.86** (bootstrap over prompts: −1.0 to −0.54; ρ = −1 in only 4% of resamples) |
| Real TinyStories | 4.38 | 4.35 |
| Test-retest, overall r | 0.95 | 0.90 |

- **The main Track 4 findings replicate:**
  - quality keeps rising through the diagnostic plateau;
  - 18m-modern is best and 3m is worst;
  - modern blocks don't help at 9M;
  - the reference ceiling is the same.
- **The exact −1.0 rank correlation with val loss does not replicate.** It is about −0.9. The two judges agree on the top 3 (18m-modern, 18m, 9m-modern) and the bottom (3m), but the four 9M models in between are within noise of each other. "Judged quality tracks val loss" holds as a strong correlation, not as an exact ordering.

### 5.4 Hard-distractor auto-interpretability on 160 neurons (D.2)

Sources: `scripts/track4_hard_prepare.py`, `scripts/track4_hard_autointerp.py`, `scripts/track4_hard_analyze.py` → `results/track4/hard/{hard_autointerp.json, summary.json}`, `results/figures/track4_hard_autointerp_and_causality.png`.

Setup:
- 16 neurons per layer, L0–L9 of the Track 2 model: 5 most Python-preferring, 5 most prose-preferring, 3 high-variance shared, 3 random.
- Judge: `gpt-6.3-astra`, about $3.8 of LLM credit.
- Explanation from the 15 top snippets. Detection on 10 held-out snippets (5 top + 5 distractors) with three kinds of distractor:
  - random snippets;
  - same-domain snippets where the neuron is inactive;
  - **same-token** snippets: the same token as the top contexts, but the neuron doesn't fire.
- Control: the same-domain set scored with **another neuron's explanation**.

| Detection accuracy (chance 0.5) | All 160 | Python | prose | shared | random |
|---|---|---|---|---|---|
| random distractors | 0.85 | 0.86 | 0.85 | 0.89 | 0.81 |
| same-domain distractors | 0.86 | 0.83 | 0.85 | 0.93 | 0.85 |
| **control: wrong explanation** | **0.59** | 0.55 | 0.62 | 0.63 | 0.57 |
| same-token distractors (95 neurons with a real same-token set) | **0.68** | 0.74 | 0.55 | 0.84 | 0.64 |

- **The real chance level is about 0.59, not 0.5.** The 5 top snippets resemble each other, so the judge can partly pick them without using the explanation. The explanation itself adds 0.27 (95% CI 0.22–0.32) over that control.
- **Same-token distractors are the hard test:** 0.68 overall, and 0.55 for prose-preferring neurons, barely above the wrong-explanation control. Many explanations amount to "fires on token X", and fail once X appears without the neuron firing.
- **65 of the 160 neurons are pure token detectors.** In the held-out data, essentially every occurrence of their top token activates them (for example L4N239 on ` except`), so no same-token distractor exists.
- **Random neurons are about as explainable as the selected specialists** (0.81–0.85 with easy distractors). Explainability isn't specific to code/prose neurons, and Track 4's 0.87 was lenient.

### 5.5 Causal check of the best-explained neurons (D.3)

Source: `scripts/track4_causal_neurons.py` → `results/track4/causal_neuron_verification.json`.

Method:
- For the 20 neurons with the best same-token detection accuracy: mean-ablate the neuron at every position.
- Measure the drop in log-prob of its 5 **promoted tokens**, from direct logit attribution through `fc_out` → final norm gain → `lm_head`, on its 20 top-activating contexts.
- Control: 20 random neurons of the same layer, ablated on the same contexts and scored on the same tokens.

Results:
- **All 20 are causally specific to their promoted tokens:**
  - median drop 0.25 nats, against 0.0003 for random same-layer neurons;
  - every neuron beats all 20 of its controls;
  - 18 of 20 have bootstrap CIs above zero.
- **The effect on the actual next token is small:** +0.018 nats on average, against +0.0005 for controls. These neurons nudge particular tokens rather than carry the prediction.
- **Promoted tokens rarely match the explanation.** The explanations describe what makes a neuron fire, not what it outputs. One exception is L8N596, explained as Python's `in` keyword, which promotes ` getattr`, ` enumerate`, ` hasattr` and ` isinstance`. Early-layer logit attribution ignores indirect paths, so for L0–L5 the promoted tokens are only a rough guide.

---

## 6. Extension: single-GPU runs of the Track 2 model (EXTENSION_PLAN Exp B, Exp A)

Source: `training/train_local_gpu.py`, `scripts/run_extension_queue.sh`, `scripts/extension_eval.sh`, `scripts/extension_analyze.py` → `results/extension/summary.json`, `results/extension/<run>/`, `results/figures/extension_python_ablation.png`.

Setup:
- Same 24M model and tokenizer as Track 2 (§4), 16,384 tokens per update.
- AdamW with warmup then a **constant** learning rate (7e-4), so arms can be compared at any token count and Exp A can continue without re-warming.
- Data is streamed in a fixed order that is the same for both seeds of an arm; the seed changes only the initial weights.
- Every run is evaluated at 13 checkpoints (every 30M tokens) with the Track 2 evaluation (§4.2).

### 6.1 Does Python help induction form? (Exp B: 20% vs 0% Python, 2 seeds each, 360M tokens)

The preregistered tests, written before any run finished:
- **"Python accelerates induction"** if the 20%-Python arm reaches prose order gain ≥ 0.3 nats at least 30M tokens earlier than the 0% arm, in both seeds.
- **"Python strengthens induction"** if the gap between arms in final prose order gain is larger than the spread between seeds within an arm.

| Run | Tokens to prose order gain ≥ 0.3 | Final prose order gain | Random-token induction attention | Random-token copy acc | Val loss cosmo / fineweb / Python | `ast.parse` rate |
|---|---|---|---|---|---|---|
| py20-s42 | 35.9M | 1.30 | 0.75 | 0.119 | 2.985 / 4.111 / 3.394 | 23% |
| py20-s43 | 35.5M | 1.38 | 0.64 | 0.096 | 2.974 / 4.112 / 3.396 | 24% |
| py0-s42 | 34.6M | 1.34 | 0.66 | 0.069 | 2.969 / 4.079 / 4.454 | 0% |
| py0-s43 | 39.3M | 1.38 | 0.58 | 0.056 | 2.963 / 4.077 / 4.488 | 0% |
| Track 2 DiLoCo (§4) | ~229M | 0.57 | 0.28 | 0.004 | 3.25 / 4.40 / 3.63 | 0% |

Prose order gain is the mean of cosmopedia and fineweb-edu. The `ast.parse` rate comes from 100 samples (10 prompts × 10) from `scripts/python_syntax_eval.py`. A sample passes only if the function body ends, contains a real statement, and parses.

**Verdict: both preregistered tests are negative. Python neither accelerates nor strengthens induction on prose.**
- **Timing:** 0%-Python reaches the threshold 1.3M tokens *earlier* (s42) and 3.7M tokens later (s43) than 20%-Python, far below the 30M bar. In all four runs, natural-text order gain rises sharply between 30M and 60M tokens.
- **Strength:** final prose order gain differs by −0.02 nats between arms (20% minus 0%), against 0.08 between seeds of one arm.
- **A 0%-Python model forms strong induction.** Its random-token induction attention reaches 0.58–0.66, and its order gain on held-out Python (2.5–2.7 nats) is higher than the Python-trained arm's (2.1–2.2). The model has never seen code and can't otherwise predict it, so copying earlier tokens of the file pays off more.
- **A weak hint, not preregistered:** the Python arm is slightly ahead on random-token measures in both seeds (induction attention 0.64–0.75 vs 0.58–0.66, copy accuracy 0.10–0.12 vs 0.06–0.07). With two seeds per arm this is suggestive only.
- **Python doesn't hurt prose per prose token.** At equal total tokens, the 0% arm is 0.01–0.03 nats better on prose, because it has seen 25% more prose. At an equal prose budget (288M prose tokens), the 20% arm is slightly *better*: 2.979 / 4.111, against 2.994 / 4.116 for the 0% arm at its 288M-token checkpoint.
- **Only the Python arm writes code that parses** (23–24%; the function body ends in 73–75% of samples). Without Python data, the model ends the function almost every time but never writes a parseable body.

**Compared with Track 2 (§4):** the same model and data mix trained on one GPU with AdamW crosses 0.3 nats of prose order gain about 6× sooner (≈36M vs ≈229M tokens). At 360M tokens it has 2–3× the order gain, 2–2.7× the random-token induction attention, and 0.24–0.29 nats lower loss on every domain. That difference mixes four changes: DiLoCo vs plain AdamW (including 8× more tokens per sequential step), a cosine vs constant learning rate, data order, and CPU fp32 vs GPU bf16. Track 2's slow, gradual induction was mostly a feature of how it was trained, not of the model or the data. §7.1–7.2 separate these: batch per step ≈67%, DiLoCo's outer optimisation ≈27%, schedule ≈10%, hardware/numerics/data ≈0.

![Exp B](results/figures/extension_python_ablation.png)

**Which heads copy, and are they causal?** Source: `results/extension/<run>/b360/followups.json`, same method as §4.5 (mean-ablate the top 3 natural-text induction heads, against 3 random heads).

| Run | Top 3 induction heads | Order gain removed (cosmo / fineweb / Python) | Random 3 heads | Random-token copy gain, S=64 (intact → ablated) | Uniform S=32 copy gain / top-1 |
|---|---|---|---|---|---|
| py20-s42 | L4H2, L4H4, L9H1 | 68% / 77% / 73% | −0.2% to +2% | 5.05 → 0.65 | 6.00 / 0.165 |
| py20-s43 | L7H7, L7H1, L6H5 | 57% / 67% / 72% | −2% to 0% | 5.29 → 1.03 | 6.28 / 0.166 |
| py0-s42 | L4H4, L8H2, L9H4 | 74% / 85% / 91% | 0% to +4% | 3.95 → 0.22 | 5.26 / 0.134 |
| py0-s43 | L7H2, L8H0, L6H2 | 67% / 80% / 89% | −9% to −4% | 4.29 → 0.32 | 5.30 / 0.112 |

- **In every run, 3 heads carry most of the copying,** on natural text and on random tokens, and random heads do nothing. That replicates §4.5.
- **The heads sit in different layers in each seed** (L4 in s42, L6–L7 in s43), but the two arms of one seed, which start from the same initial weights, put them in similar places. The starting weights decide where the circuit forms; Python data does not.
- **Random-token copying works in all four runs.** Copy gain is 4–6 nats and top-1 accuracy on uniform random tokens is 0.11–0.17, against 1.1–2.0 nats and 0.004 for Track 2 (§4.5). The Python arm is about 1 nat ahead on random-token copy gain in both seeds, matching the small edge in the table above.
- **Modularity:** Python- and prose-preferring neurons (|Cohen's d| > 1) are rare and almost all in L9, in both arms: 0–0.9% of L9 neurons, against 1.6% in Track 2. A model that never saw Python has at least as many "Python neurons" as one that did, so this measure picks up surface statistics of the text, not learned code features.

### 6.2 What does more data buy? (Exp A: py20-s42 continued from 360M to 1B tokens)

Source: `results/extension/local-24m-py20-s42/a1b/`, `results/extension/python_syntax_local-24m-py20-s42.json`, `results/figures/extension_1b.png`. The run resumes with its optimizer state and the same constant learning rate, so there is no re-warm and no decay.

![Exp A](results/figures/extension_1b.png)

| Tokens | Val loss cosmo / fineweb / Python | Order gain cosmo / fineweb / Python | Uniform S=32 copy gain / top-1 | `ast.parse` rate (function closed) |
|---|---|---|---|---|
| 360M | 2.985 / 4.111 / 3.394 | 0.98 / 1.62 / 2.13 | 6.00 / 0.165 | 23% (73%) |
| 600M | 2.934 / 4.046 / 3.341 | 1.32 / 2.06 / 2.44 | 7.60 / 0.338 | 8% (92%) |
| 1B | 2.899 / 4.021 / 3.211 | 1.51 / 2.19 / 2.39 | 6.92 / 0.241 | 14% (93%) |

Results against the preregistered tests:
- **Random-token copying "breaks out": passes, but already at 360M.** The bar (top-1 ≥ 0.05 and copy gain ≥ 3 nats on uniform tokens, S=32) was set against Track 2's 0.004. All four Exp B runs already clear it at 360M. From 360M to 1B, top-1 peaks at 0.34 (600M) and ends at 0.24. Copy gain stays at 6–8 nats.
- **Modularity spreads: fails.** No layer from L5 to L8 has any neuron with |d| > 1, at 360M or at 1B. Mean |d| in L9 stays at 0.18. Code/prose specialisation doesn't grow with 2.8× more data.
- **Python gets more coherent: fails on `ast.parse`.** The parse rate goes 23% → 8% → 14% (100 samples each; the difference isn't significant). The function body now ends in 93% of samples, against 73%, but the code inside still rarely parses. The 1B sample for `fibonacci` returns `[n] * len(n)` and then repeats `* len(n)`.
- **Natural-text induction keeps strengthening:** order gain on prose rises from 1.30 to 1.85 nats (cosmopedia 0.98 → 1.51), while loss falls only 0.09 nats on prose and 0.18 on Python. The same three-head ablation still removes 64–78% of order gain at 1B (L4H2, L4H4, L8H2). L8H2 replaced L9H1 in the top 3, and the core heads are unchanged.
- **Learning slows.** Loss falls 0.09 nats on prose over the last 640M tokens, against 0.8–0.9 nats between 30M and 360M. A constant learning rate leaves some loss on the table that a final decay would recover.

---

## 7. What sets when a circuit forms (CIRCUIT_DYNAMICS_PLAN E1–E4)

Source: `CIRCUIT_DYNAMICS_PLAN.md` (preregistered predictions, committed before each run), `results/e1/`, `results/e2_modal/`, `results/e3/`, `results_track3/e4/`, figures `results/figures/e{1,2,3,4}_*.png`.

§6 left one large unexplained result: AdamW on one GPU reaches 0.3 nats of prose order gain at ≈36M tokens, Track 2's DiLoCo at ≈229M. Four experiments followed. All four ran on the local RTX 5060 except E2, which ran on three Modal L40S GPUs in parallel (≈$3).

### 7.1 E1: most of the 6× is batch size per step

Per *sequential step*, the two runs are not far apart: AdamW takes ≈2,190 steps of 16,384 tokens, while DiLoCo takes ≈1,750 inner steps per worker, but each DiLoCo step uses 8 × 16,384 tokens. So we trained the same model with AdamW at an 8× batch (131,072 tokens per step) and reran the small batch with dense checkpoints. Same data order, seed 42, constant LR 7e-4.

| Run | Tokens per step | Tokens to 0.3 | Steps to 0.3 |
|---|---|---|---|
| AdamW, 16k | 16,384 | 35.4M | 2,159 |
| AdamW, 131k | 131,072 | 124.9M | 953 |
| Track 2 DiLoCo | 131,072 | 229.4M | 1,750 |

- The 8× batch needs 3.5× the tokens but only 0.44× the steps. That falls in the preregistered "partial" band (bar: ≥ 4× for "explains most"). On a log scale, batch size per step accounts for ≈67% of the gap.
- The dense rerun confirms the earlier interpolated crossing (35.4M vs ≈35.9M).

![E1](results/figures/e1_batch.png)

### 7.2 E2: the rest is DiLoCo's outer optimisation

At 131k tokens per step, DiLoCo still needed 1.84× the tokens. Three things still differed: the cosine schedule, DiLoCo's outer optimisation (8 workers × 50 local AdamW steps, averaged pseudo-gradients, outer Nesterov with lr 0.7 / momentum 0.9), and hardware, numerics and data (Track 2 ran on CPUs in fp32 on its own shards). `training/sim_diloco.py` runs the same DiLoCo update on one GPU, with the 8 workers together reading exactly the tokens the 131k AdamW run read at each step.

| Run (131k tokens per step) | Tokens to 0.3 | Share of the remaining gap (log) |
|---|---|---|
| AdamW, constant | 124.9M | 0% |
| AdamW, cosine | 129.6M | 6% |
| DiLoCo (simulated), constant | 207.1M | 83% |
| DiLoCo (simulated), cosine | 242.9M | 109% |
| Track 2 DiLoCo (CPU, fp32) | 229.4M | 100% |

All three predictions passed. The schedule alone is minor (+4%). DiLoCo's outer optimisation alone delays onset to 207M. The simulation with Track 2's settings lands within 6% of the CPU run, so hardware, fp32 vs bf16, and the data shards don't matter here. The two DiLoCo curves are identical up to ≈150M tokens: the delay happens early, and the cosine decay matters only later. Cosine costs more under DiLoCo (+17%) than under AdamW (+4%) and leaves less induction at 360M (0.51 vs 0.96 nats for DiLoCo; 0.78 vs 1.03 for AdamW). That interaction was not preregistered.

**The 6.5× gap, decomposed (log scale):** batch per step ≈67%, DiLoCo outer optimisation ≈27%, cosine ≈10% (mostly with DiLoCo), hardware / numerics / data ≈ −3%.

![E2](results/figures/e2_residual.png)

### 7.3 E3: repetition in the data does speed induction up, and Python adds too little of it

[Chen, Luo & Pan (ICML 2026)](https://proceedings.mlr.press/v306/chen26cv.html) report that repetitive structured data (LaTeX, HTML) speeds up induction heads in Pythia, yet in §6.1, 20% Python did not. We first measured, in the trainer's 256-token windows, how many tokens an induction head could predict: tokens whose preceding bigram already occurred earlier in the same document and window, followed by the same token.

- Python: 14.0%; cosmopedia: 2.9%; fineweb-edu: 4.6%.
- The 0%-Python training mix is at 3.4%, the 20%-Python mix at 4.2%: only **+22%**. Prose already supplies most of the repetition.

Then we raised the rate without code. In a fraction p of document-free 256-token rows of the 0%-Python stream, a 16–64-token span of the row's own text is copied later into the same row (`data/make_repeat_mix.py`). All arms were evaluated on unmodified natural text.

| Arm | Induction-predictable rate | Tokens to 0.3 | Prose order gain at 90M | Cosmopedia val loss |
|---|---|---|---|---|
| p = 0 | 3.4% | 37.3M | 0.85 | 3.274 |
| p = 0.08 (Python's increase) | 4.2% | 38.2M | 1.13 | 3.285 |
| p = 0.36 | 6.8% | 29.3M | 4.03 | 3.296 |
| p = 1.0 | 12.8% | 19.2M | 4.49 | 3.348 |

- Both predictions passed. Python's +22% moves onset by +0.9M tokens, which is nothing. At 3.7× the base rate, onset comes 49% earlier, and onset is ordered by rate. Very roughly, onset scales as rate^−0.5.
- So Python's null result (§6.1) is a dose effect, not evidence against Chen et al.'s catalyst effect.
- Repetition changes how much the model copies far more than when it starts: 4.0–4.5 nats of order gain at 90M, against 0.85. The probe repeats a 100-token passage exactly, and these models learned to copy long spans. The cost to ordinary prose is small (+0.07 nats at p = 1).
- One seed per arm; Exp B's seed spread was 4.7M tokens, smaller than the p = 0.36 and p = 1 shifts.

![E3](results/figures/e3_repetition.png)

### 7.4 E4: the state-tracking precursor replicates on 8 new seeds

§3.4 found, on 2 seeds, that a layer-0 attention head (query → mentions of the queried variable) jumps before depth-0 accuracy moves. With definitions fixed in advance (precursor = attention ≥ 0.10; escape = depth-0 accuracy ≥ 0.5; checkpoints every 250 steps), 8 new seeds (44–51):

| Seed | 44 | 45 | 46 | 47 | 48 | 49 | 50 | 51 |
|---|---|---|---|---|---|---|---|---|
| Precursor step | 8,000 | 5,500 | 8,000 | 10,000 | 12,750 | 9,000 | 8,250 | 10,250 |
| Escape step | 9,750 | 6,500 | 8,250 | 13,500 | 13,250 | 9,750 | 8,750 | 10,500 |

- The precursor comes strictly first in 8/8 seeds (10/10 with seeds 42–43). Spearman ρ = 0.86 between precursor and escape steps. Both preregistered bars (≥ 7/8, ρ ≥ 0.7) pass.
- The lead is short and variable (median 625 steps, range 250–3,500), so the head signals that an escape is close, not exactly when. Much of ρ comes from the large seed-to-seed spread in escape time (6,500–13,500).

![E4](results/figures/e4_precursor.png)

---

## Appendix: corrected and negative results

| Original claim | Status | Evidence |
|---|---|---|
| "MLP0 restores 0.893 of the logit diff", read as a circuit | **Artefact**: all-positions patching re-inserts the token embedding; also misaligned 35/200 unequal-length pairs | §2.3; `results/followups/README.md` §1 |
| "Attention heads show redundancy/backup behaviour" | **Not supported**: no compensation; accuracy holds because of large margins | §2.4 |
| "100M tokens never forms induction heads" | **Too strong**: natural-text induction exists and emerges gradually; even on random tokens there is a weak copy signal by loss | §2.5 |
| "Random-token copy accuracy 0.000 → no random-token copying" | **Metric artefact**: by loss against a fresh-segment control, Track 1 models gain 0.08–0.74 nats and Track 2 1.1–2.0 nats; copying is weak and unreliable, not absent | §2.5, §4.5 |
| "TinyStories lacks pressure for general induction" (Track 1 analysis) | **Partly confirmed**: with code and web text (Track 2), random-token induction attention reaches 0.28 and order gain 0.44–1.02 nats, but random-token copying still fails (0.004) | §2.5, §4.2 |
| "Track 3B demonstrates the serial depth barrier" | **Refuted**: extra layers don't help, depth-0 questions fail, longer training memorises; with fresh data, 4 layers learns 6 ops (both seeds ≥ 0.995 at 30k steps, depths 0–4 ≥ 0.96) | §3.1, §3.3 |
| "LLM-judged quality ranks the models exactly by val loss (ρ = −1.0)" | **Judge-dependent**: a second judge gives ρ = −0.86 (bootstrap −1.0 to −0.54); the trend holds | §5.3 |
| "Track 4 neuron explanations reach 0.87 accuracy" | **Lenient**: random distractors; with same-token distractors 0.68 against a 0.59 wrong-explanation control | §5.4 |
| "Code+web text pressure drives Track 2's induction" (§2.5 row above) | **Not the main factor**: 0% Python forms induction at the same time and strength; the training method (DiLoCo vs AdamW, schedule) matters far more | §6.1 |
| "Track 2's slow induction came from DiLoCo" (§6.1) | **Mostly batch size**: ≈67% of the gap is DiLoCo's 8× tokens per sequential step; DiLoCo's outer optimisation is ≈27% | §7.1–7.2 |
| "Python doesn't speed up induction, so data repetition doesn't matter" (implied by §6.1) | **Dose effect**: 20% Python raises the repetition rate only 22%; a 3.7× rate brings onset 49% earlier | §7.3 |
| "GPT-2 learned positions stay at 0.05–0.12 prev-token" | True on random tokens only; the baseline has a 0.31 prev-token head on real text | §2.2 |

**Methodology rules adopted:**
- Patch at specific positions, on equal-length pairs only.
- Separate random-token from natural-text induction, and report order gain in nats.
- Measure copying by loss against a fresh-segment control, not only by top-1 accuracy.
- Claim backup heads only after an ablation-and-compensation test.
- Break synthetic-task accuracy down by dependency depth.
- Compare training runs per sequential step as well as per token, and change one factor at a time.
- Write pass/fail thresholds down before the runs (§6.1, §7).

**Known gaps:**
- Track 4 uses one LLM judge (no human ratings) and 50 prompts per model, so differences of about 0.2 points are at the edge of significance.
- No error bars beyond 2–3 seeds.
- For the 18m runs, loss and diagnostics in the summary table are reported at 147M tokens (end of training), but the checkpoint-based analyses (patching, copying, backup heads) use the last downloaded checkpoint, 125M tokens.
- Narrative pairs also change the final token, so they partly test the last word itself.
- Direct logit attribution covers only the direct path.
- Track 2 is a single seed and a single size, so its comparison with Track 1 also changes the data, tokenizer, size and training method at once.
- The extension's comparison with Track 2 changed the optimiser, schedule, data order and numerics at once (§6.1); §7.1–7.2 now separate them, but with one seed per arm. Exp B has 2 seeds per arm that share their data order, and Exp A is one run with no final learning-rate decay.
- §7: E1–E3 have one seed per arm, and the E1 big-batch run keeps the small batch's learning rate, so it is not the best-tuned big-batch AdamW. E3's in-row splices also break grammar at two points per modified row.
