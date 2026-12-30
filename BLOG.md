# Training Small Language Models from Scratch — and Catching Our Own Interpretability Mistakes

*How we trained dozens of language models (3M–24M parameters) from random initialization, watched their internal circuits assemble from step 0, refuted half of our own initial findings along the way, and then worked out what sets when a circuit forms.*

---

Most mechanistic interpretability studies inspect a frozen pretrained checkpoint. You take a finished model, run a probe or an ablation, and tell a story about what the weights are doing.

We wanted to do something different: **train language models completely from random initialization (custom tokenizer + random weights) and observe how their internal circuits assemble themselves from step 0.**

We ran a research program in four tracks plus two follow-ups — **Maritime TinyLM**:

1. **Track 1 (TinyStories Scaling & Architecture):** 7 models from 3M to 18M parameters (GPT-2 vs RoPE+SwiGLU+RMSNorm, plus 3 random seeds at 9M), each with 15–16 log-spaced developmental checkpoints.
2. **Track 2 (Multi-Domain 24M DiLoCo):** A 24M modern Transformer trained across 8 workers via DiLoCo on 360M tokens of Cosmopedia, FineWeb-Edu, and Python code.
3. **Track 3 (Synthetic Reasoning):** Modular addition (`mod 97`) grokking and 6-operation symbolic state tracking.
4. **Track 4 (LLM Judge & Auto-Interpretability):** 500 blinded story grades (`gpt-6.3-astra`, re-graded by a second judge) and held-out neuron explanation scoring on 40, then 160, Track 2 MLP neurons.
5. **Extension (Do Models Need Code to Learn Induction?):** The Track 2 model retrained with plain AdamW on 20% vs 0% Python (2 seeds each), with one run continued to 1B tokens.
6. **Circuit Dynamics (What Sets *When* a Circuit Forms?):** Four preregistered experiments on batch size, DiLoCo, repetition in the data, and an early-warning signal inside the model.

The most valuable part of the project wasn't the headline scaling curves — it was **the many times a careful control experiment overturned our first interpretation.** Here is the full story, including the mistakes we caught.

---

## 1. Track 1: Watching TinyStories Models Grow (3M → 18M)

We trained 7 models on TinyStories (10k byte-level BPE trained from scratch, document masking enabled) and evaluated every checkpoint on 200 clean/corrupted single-token diagnostic pairs spanning **pronoun resolution, causal continuation, narrative consistency, and entity (color) tracking**.

| Model | Params | Tokens | Val Loss | Diag Acc | Entity Tracking | Natural-Text Order Gain (nats) | Random Copy Gain (S=16, nats) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline-9m-s42` | 8.94M | 100M | 1.689 | 0.860 | 0.60 | 0.17 | 0.57 |
| `t1-3m` | 4.64M | 98M | 1.790 | 0.885 | 0.78 | 0.14 | 0.74 |
| `t1-9m-s101` | 8.94M | 98M | 1.695 | 0.810 | 0.62 | 0.15 | 0.61 |
| `t1-9m-s202` | 8.94M | 98M | 1.699 | 0.930 | 0.80 | 0.16 | 0.65 |
| **`t1-9m-modern`** | **8.99M** | **98M** | **1.653** | **0.950** | **0.84** | **0.06** | **0.30** |
| `t1-18m` | 15.6M | 147M | 1.561 | 0.940 | 0.84 | 0.17 | 0.63 |
| **`t1-18m-modern`** | **15.9M** | **147M** | **1.523** | **0.975** | **0.90** | **0.16** | **0.49** |

![Track 1 Comparison](results/figures/track1_comparison.png)

Three clear patterns emerged immediately:
- **Learning order is stereotyped:** Pronoun resolution hits `0.96` by 6M tokens, causal continuation hits `1.00` by 12M, and diagnostic accuracy then flattens out (`0.84 → 0.86` from 12M to 100M tokens) even while validation loss keeps plummeting (`2.48 → 1.69`).
- **Modern blocks (RoPE + SwiGLU + RMSNorm) beat seed noise:** Across 3 seeds at 9M, validation loss is rock-solid (`1.689–1.699`), while entity-tracking accuracy swings wildly (`0.60–0.80`). Swapping in RoPE + SwiGLU + RMSNorm drops loss by **~0.04 nats at both 9M and 18M** and pushes entity tracking to `0.84` (9M) and `0.90` (18M).
- **RoPE forms content-independent previous-token heads almost instantly:** Within 2M–4M tokens, RoPE models form strong previous-token heads even on random token IDs (`0.40–0.72` attention, peaking at `0.72` on `L4H7` in `18m-modern`), whereas GPT-2's learned positional embeddings stay at `0.05–0.17` on random tokens (even though GPT-2 does form a `0.31` previous-token head on real text).

### Three Interpretability Traps We Fell Into — and Fixed

This is where the real lessons began.

#### Trap 1: "MLP Layer 0 Restores 89% of the Logit Diff!"
Our first activation-patching pass showed **MLP Layer 0 restoring `0.893` of the clean-vs-corrupted logit difference**. It was tempting to call MLP0 the core entity-tracking circuit.

It was an **artefact**. That first pass patched `mlp_post.0` at *every token position* (and accidentally misaligned 35/200 pairs whose clean and corrupted prompts had different token lengths). Patching MLP0 at the swapped color token simply hands the clean color embedding back to the model!

When we re-ran **position-specific patching on the 165 exact-length pairs**:
- **MLP0** restored `0.83–0.98` *at the swapped token*, and only **`0.07–0.11` at the final prediction position** across all 7 models. It's an extended embedding, not a tracking circuit.
- **The real entity-tracking circuit** is much simpler — and explains why entity tracking fails: color information sits at the color token until the **final 1–2 layers**, where **a single late head** moves it to the final position (`L6H3` in `s42`, `L7H6` in `s101`, `L7H0` in `s202`, `L8H0` in `18m`, `L7H6` in `18m-modern`). Arriving that late leaves almost no layers left to act on it. (Pronoun information, by contrast, moves smoothly through layers 3–6.)
- Across seeds, **the same circuit layout emerges every time, just assigned to different head indices.**

#### Trap 2: "Single-Head Ablation Didn't Hurt Accuracy — Must Be Backup Heads!"
Ablating our top entity-mover heads barely budged diagnostic accuracy, so our first draft cited "redundancy/backup behavior."

When we actually tested it — mean-ablating top-1 (`H1`), top-2 (`H2`), and both while measuring exact direct logit attribution through `ln_f` — **there were no backup heads at all.** Across all 7 models × 4 categories, removing `H1` changed other heads' total direct contribution by `-0.90` to `+0.11`. Accuracy stayed high simply because logit margins were large; on pronoun pairs, removing `H1` actually *lowered* downstream heads' contributions (serial composition, the opposite of backup).

#### Trap 3: "0.000 Random-Token Copy Accuracy Means Zero Induction!"
On synthetic `[seg][seg]` random-token sequences, every TinyStories model got **`CopyAcc = 0.000–0.0005`**. We initially concluded that 100M tokens of TinyStories never forms induction heads.

Two follow-up probes showed why that was too strong:
1. **On natural repeated text** (128 held-out 100-token TinyStories passages, comparing `[exact][seg]` vs `[shuffled][seg]` to separate word priming from order-dependent copying): about two-thirds of repetition benefit is plain word priming, while **order-dependent copying gives `0.14–0.18` nats** in GPT-2 models (growing *gradually* from 12M to 65M tokens, with no sharp phase transition; `L5H0` reaches `0.146` induction attention). Strangely, `t1-9m-modern` had the *least* order-dependent copying (`0.06` nats) despite its strong previous-token head.
2. **Even on uniform random tokens, top-1 accuracy hides a real loss signal.** Measuring `copy gain = loss(fresh_seg) − loss(repeat_seg)` revealed that *every* TinyStories model shifts probability mass toward the repeated random token (`0.08–0.74` nats, improving median rank from ~5,000 to ~3,200–4,700 out of 10,000) — just not enough to win argmax.

---

## 2. Track 2: Does Code + Web Text Unlock Real Induction Heads?

Track 1 left an obvious question: **if TinyStories only produces weak, gradual induction, what happens when we train a 24M RoPE+SwiGLU model on real-world web prose and Python code?**

We trained `tinylm-25m-diloco` (23.99M params, 10L/384d/8H, 16k BPE, context 256) on **360.4M tokens** (`45% Cosmopedia-v2 + 35% FineWeb-Edu + 20% CodeSearchNet Python`) across 8 workers using DiLoCo (50 local AdamW steps per outer Nesterov sync, 55 outer rounds), saving 12 developmental checkpoints.

![Track 2 Domain Scaling](results/track2/figures/track2_domain_scaling.png)

By 360M tokens, per-domain validation losses reached **3.25** (Cosmopedia), **4.40** (FineWeb-Edu), and **3.63** (Python).

### The Induction Result: 3–6× Stronger, Causally Verified in 3 Late Heads

![Track 2 Induction](results/track2/figures/track2_induction_phase_transition.png)
![Track 2 Natural Text Induction](results/track2/figures/track2_natural_text_induction.png)

| Tokens | Order Gain: Cosmo / FineWeb / Python (nats) | Random-Token Induct Attn (Head) | Prev-Token Attn | Random Copy Gain (S=32, nats) |
| ---: | :--- | :--- | ---: | ---: |
| 98M | 0.02 / 0.02 / −0.01 | 0.028 | 0.61 | — |
| 131M | 0.06 / 0.06 / 0.02 | 0.043 (`L8H2`) | 0.65 | 0.22 |
| 197M | 0.17 / 0.22 / 0.22 | 0.101 (`L8H2`) | 0.73 | 0.41 |
| 262M | 0.32 / 0.48 / 0.65 | 0.190 (`L8H2`) | 0.80 | 0.91 |
| **360M** | **0.44 / 0.71 / 1.02** | **0.277 (`L8H2`)** | **0.83** | **1.58** |

- **Code creates huge pressure for order-dependent copying:** On Python, **1.02 of 1.15 nats** of repetition gain depends on exact token order (3–6× Track 1's `0.14–0.18` nats). *(Section 5 tests whether code is the cause. It isn't.)*
- **Still gradual, not a sharp phase transition:** Nothing happens until ~130M tokens, then `L8H2` and order gain climb steadily all the way to 360M. *(Section 5: this slowness came from the training method, not the model.)*
- **Unigram vs uniform random tokens:** On uniform random IDs (`S=16`), copy gain is `2.03` nats (still `0.004` top-1 because rare token IDs are hard to emit at all). On **unigram-frequency random IDs**, copy gain hits **`2.75–3.20` nats** and top-1 accuracy jumps to **`9.5%–12.6%`** (vs `1.4%` fresh-segment control).

To prove which heads actually do this copying, we mean-ablated the top induction heads and compared against matched random heads:

| Ablated Heads | Order Gain: Cosmo / FineWeb / Python | Val Loss: Cosmo / FineWeb / Python | Random-Token Copy Gain (S=64) |
| :--- | :--- | :--- | ---: |
| None | 0.44 / 0.71 / 1.02 | 3.31 / 4.42 / 3.63 | 1.14 |
| `L8H2` (top induction) | 0.31 / 0.46 / 0.62 | 3.32 / 4.45 / 3.73 | 0.66 |
| **`L8H2 + L9H4 + L9H5`** | **0.13 / 0.18 / 0.19** | 3.38 / 4.53 / **3.94** | **0.14** |
| 3 random heads | 0.47 / 0.73 / 1.07 | 3.35 / 4.43 / 3.68 | 1.21 |

**Just three late heads (`L8H2`, `L9H4`, `L9H5`) carry 70–81% of natural-text order-dependent copying and 88% of random-token copying.** Ablating them spikes Python validation loss by **`+0.31` nats** (vs `+0.07` for Cosmopedia), while 3 random heads do nothing.

### Code vs Prose Modularity
![Track 2 Modularity](results/track2/figures/track2_code_vs_prose_modularity.png)

We expected distinct "Python layers" and "prose layers." Instead, layers 0–8 share almost all their MLP neurons (`mean |Cohen's d| = 0.08–0.12`, `0%` specialists). Domain-specialized neurons (`|d| > 1.0`) appear **only in the final layer (`L9`)**: `1.17%` Python specialists (`L9N545`, `d = +1.25`) and `0.39%` prose specialists (`L9N711`, `d = −1.16`). Separation happens right before the unembedding. *(Later, a model trained with **no** Python at all had at least as many "Python specialists" by this measure as a Python-trained model with the same setup, so it picks up surface statistics of the text rather than learned code features.)*

---

## 3. Track 3: Grokking — and How We Refuted Our Own "Depth Barrier"

To complement natural-language models with clean ground-truth circuits, we ran two synthetic reasoning benchmarks.

### 3.1 Mod-97 Addition Grokking: Causally Verified Sparse Fourier Circuit
![Track 3 Fourier](results/figures/track3_fourier_spectrum.png)

A 2-layer Transformer on `(a + b) mod 97` (`35%` train split, `weight_decay=1.0`) memorizes by step 200 (`train = 1.00`, `val = 0.27`), then **groks to `1.00` validation accuracy between steps 500 and 1,000**. Power in 8 key DFT frequencies `{11, 19, 22, 36, 18, 1, 44, 4}` rises from `0.17` (uniform) to `0.40` at grokking and `0.83` during cleanup.

Causal frequency ablation on the final checkpoint leaves zero doubt:
- Remove top-5 frequencies (`61%` of power): `val_acc` collapses **`1.000 → 0.016`**.
- Keep *only* the 8 key frequencies: `val_acc` stays **`0.999`**.
- Remove 5 random non-key frequencies (20 draws): `val_acc` stays **`1.000`**.

### 3.2 Symbolic State Tracking: The Biggest Plot Twist of the Project
![Track 3 Depth Sweep](results/figures/track3_depth_vs_hops.png)

Our second synthetic task was 6-operation `SET / SWAP / INC` variable tracking (4 variables, 16 values). When our 4-layer RoPE+SwiGLU model plateaued at **~24% validation accuracy** and overfit (`train 0.41 → val 0.20`), we initially wrote down a clean theoretical story: *"Classic TC⁰ serial depth barrier — 4 layers can't compose 6 sequential ops!"*

Then we ran the controls — and **completely refuted our own story**:
1. **Sweeping depth (`2, 4, 6, 8` layers) at 6 ops changed nothing:** Every single depth stayed at `0.19–0.22` validation accuracy, and even **depth-0 questions** (no hops needed!) failed at `0.15–0.20`.
2. **Training 3× longer on the fixed 50k dataset just memorized:** `train = 0.94`, `val = 0.15`.
3. **Switching to fresh online data every step** (same 4-layer model, 30k steps × 256 = 7.68M unique samples): **both seeds completely solved 6-op state tracking — `0.997` and `0.995` validation accuracy, with depths 0–4 all `≥ 0.96`!**

Even better: watching the per-depth curves revealed *why* fixed data failed. Each seed sits on a ~0.25 plateau for a **seed-dependent length** (escaping around step 7k in seed 43 and step 13k in seed 42 — a 12k-step run would have looked like seed 42 never learns!), and once it escapes, it learns hops **strictly in order: depth 0 → depth 1 → depth 2 → depth 3 → depth 4**, each a few thousand steps after the last.

It was never a depth limit. It was memorization before plateau escape.

#### What Actually Happens Inside the Plateau?
![Track 3 Hidden Progress](results_track3/figures/hidden_progress.png)

Rerunning both seeds with a checkpoint every 250 steps revealed what is — and isn't — hiding under that flat `~0.25` plateau:
- **Why `0.25`?** During the plateau, ~78% of predictions are a currently-held in-context value picked at chance across the 4 variables (`p(correct) / p(held) ≈ 0.30`). Even trivial depth-0 questions sit at ~0.22. The `0.12–0.13` nat loss drop during the plateau is almost entirely the model putting more probability mass on in-context values (`0.49 → 0.54`), not learning which variable was queried.
- **One genuine leading indicator:** A **Layer-0 attention head** linking the query token to mentions of the queried variable grows ~4× during seed 42's plateau (`0.007 → 0.028`, though noisy in seed 43), then **jumps sharply to `0.16–0.57` exactly 500–750 steps *before* depth-0 accuracy moves**, in both seeds. *(Section 6.4 replicates this on 8 more seeds.)*
- **No linearly readable running state:** Linear probes for the variables' current values never beat a random-init baseline at intermediate positions — before *or* after the model hits 99.5%+ accuracy — and CKA with the final checkpoint stays flat throughout the plateau. Rather than tracking a forward world-state register as it reads, the model appears to resolve the dependency chain backwards from the query (with the caveat that linear probes cannot rule out a nonlinear encoding).

---

## 4. Track 4: Solving the "Diagnostic Plateau" Mystery with an LLM Judge

![Track 4 LLM Judge](results/figures/track4_llm_judge_scores.png)

Remember how Track 1's 200-pair diagnostic accuracy plateaued at 12M tokens (`0.84 → 0.86`) while validation loss kept dropping (`2.48 → 1.69`)? Was the model actually getting better at writing stories?

We generated 50 fixed-prompt stories from 10 models (7 final Track 1 models, 3 early baseline checkpoints, plus real TinyStories as a reference) and had `gpt-6.3-astra` grade all **500 blinded stories** on Grammar, Coherence, Consistency, and Creativity (1–5 scale; blind 50-story re-grade reliability `r = 0.95`):

- **Story quality keeps climbing after 12M tokens:** Baseline overall score rises from `1.10` (4M) → `2.08` (12M) → `2.82` (50M) → `3.02` (100M, `p < 0.001`). The "plateau" was an artefact of our 200 diagnostic pairs saturating, not of model learning.
- **Validation loss predicts story quality — almost perfectly:** Across the 7 final models, judged quality correlates at **`ρ = −1.0` with validation loss** (vs `0.68` with diagnostic accuracy). A second judge (`gpt-5.5`, scoring the same 500 stories blind) agrees story by story (`r = 0.94`) and confirms the climb after 12M tokens (`p < 0.001`), but ranks the models at `ρ = −0.86`. "Perfect" was partly a property of the first judge. `t1-18m-modern` wins (`3.42` vs `4.38` for real TinyStories); grammar is nearly solved (`4.58`), while coherence (`3.14`) and creativity (`2.40`) remain the bottlenecks.
- **Auto-interpretability on Track 2 neurons:** Explaining 40 Track 2 MLP neurons (20 Python-preferring, 20 prose-preferring) from their top-15 activating snippets and testing those explanations on held-out snippets achieved **`0.87` detection accuracy** (chance `0.50`) — surfacing crisp features like *"commas separating arguments in Python function calls"* (`L9N803`) and *"'and' linking bounds in 'between X and Y'"* (`L5N977`).

#### The 0.87 Was Too Easy
We then made the test harder on 160 neurons. The first fix was the real chance level: if the judge gets a *wrong* neuron's explanation, it still scores `0.59`, because the top snippets resemble each other. The second was harder distractors: snippets that contain the neuron's favourite token *without* the neuron firing. Accuracy fell from `0.85` to **`0.68`**, and to `0.55` for prose neurons, barely above the wrong-explanation control. Many explanations amount to "fires on token X". Randomly chosen neurons were as explainable as the hand-picked specialists.

The explanations aren't empty, though. Mean-ablating the 20 best-explained neurons drops the log-probability of the tokens each one promotes by a median `0.25` nats, against `0.0003` for random neurons from the same layer, and all 20 beat all of their controls. What a neuron *fires on* and what it *promotes* are different things: an explanation describes the first, not the second.

#### What Improves During the "Plateau"?
If story quality keeps rising while our diagnostics are flat, what exactly is improving? Breaking the 9M model's loss down by token type between 12M and 100M tokens:
- **It's broad, not one skill.** The 0.9-nat drop is split evenly between words new to the story and words already used in it. Per token, the biggest gains are on rare words (`6.93 → 4.17` nats).
- **In-context recall of characters improves sharply.** Loss on a character's name when it *reappears* falls from `3.72` to `1.59`, while a first mention improves only `0.87`. Our single-token entity diagnostics never saw this.
- **Later context gets used better:** positions 32–255 improve about twice as much as positions 1–31.
- **The representation barely reorganises:** neighbouring checkpoints have CKA ≥ 0.98 after 16M tokens. The gains are fine-grained, not a phase change.

---

## 5. Extension: Do Small Models Need Code to Learn Induction?

![Python ablation](results/figures/extension_python_ablation.png)

Track 2's induction was stronger than TinyStories', and a natural guess was that **code** did it: Python is full of exact repetition (variable names, function calls), so it should reward copying. We tested that guess directly, and wrote the pass/fail thresholds down before any run finished.

We retrained the same 24M model with plain AdamW and a constant learning rate on two data mixes: **20% Python** (Track 2's mix) and **0% Python** (prose only), two random seeds each, 360M tokens per run.

**The guess was wrong.**
- **Same timing:** In all four runs, natural-text induction on prose crosses 0.3 nats at about **35–39M tokens**. The arms differ by `−1.3M` and `+3.7M` tokens; our bar for "Python accelerates induction" was 30M.
- **Same strength:** Final prose order gain is `1.30–1.38` nats with Python and `1.34–1.38` without. The difference between arms (`0.02`) is smaller than the difference between seeds (`0.08`).
- **A model that has never seen code forms strong induction heads.** Its random-token induction attention reaches `0.58–0.66`, and it copies *more* on held-out Python than the Python-trained model, because copying is its only way to predict code it doesn't know.
- **Same circuit shape:** In every run, mean-ablating just 3 heads removes `57–91%` of the order gain and most of the random-token copying, while 3 random heads do nothing. Where those heads sit (layer 4 vs layers 6–7) depends on the starting weights, not on the data mix.
- **What Python *does* buy:** only the Python arm writes code that parses (`23–24%` vs `0%`), and it has a small, consistent edge on random-token copying in both seeds. Prose doesn't suffer either: per prose token seen, the Python arm is slightly *better* on prose.

**The bigger surprise was the training method.** On one machine with AdamW, the same model and data reach Track 2's 360M-token induction level within 60M tokens, about **6× faster**, and copy random tokens at `0.11–0.17` top-1 accuracy vs Track 2's `0.004`. Track 2's "slow, gradual" induction was mostly a property of how it was trained, not of the model or the data. *(Section 6 pins down which part of the training: mostly batch size.)*

![1B continuation](results/figures/extension_1b.png)

**What does 2.8× more data buy?** We continued one Python run from 360M to 1B tokens. Natural-text induction keeps strengthening (prose order gain `1.30 → 1.85` nats) through the same heads, while loss drops only `0.09` nats on prose. But two things we expected to grow didn't: code/prose-specialist neurons stay confined to the last layer, and Python that parses doesn't improve (`23% → 14%`, within noise). The model now finishes its functions 93% of the time, but what's inside them is still mostly broken.

---

## 6. What Sets *When* a Circuit Forms? Four Preregistered Experiments

Section 5 left us with a result we couldn't explain: the same model, on the same data, formed induction heads at **≈36M tokens** with plain AdamW and at **≈229M tokens** with DiLoCo. We also had a loose end from Track 3 (a "leading indicator" seen in only 2 seeds) and a published paper that seemed to contradict our Python result. So we designed four experiments and committed every pass/fail threshold to git before the runs started ([`CIRCUIT_DYNAMICS_PLAN.md`](CIRCUIT_DYNAMICS_PLAN.md)).

### 6.1 Most of the 6× gap is just batch size

The comparison in Section 5 was made per token. Per *optimizer step*, the two runs look very different. AdamW took ≈2,190 steps of 16k tokens. DiLoCo's 8 workers each took ≈1,750 steps, so each sequential DiLoCo step consumed **8 × 16k = 131k tokens**. DiLoCo was quietly training with an 8× larger batch.

So we trained plain AdamW at 131k tokens per step on the same data, in the same order:

| Run | Tokens per step | Tokens to 0.3 nats | Steps to 0.3 nats |
| :--- | ---: | ---: | ---: |
| AdamW, 16k batch | 16k | 35.4M | 2,159 |
| AdamW, 131k batch | 131k | **124.9M** | **953** |
| DiLoCo (Track 2) | 131k | 229.4M | 1,750 |

![E1](results/figures/e1_batch.png)

The big batch needs **3.5× more tokens but less than half the steps**: the usual trade-off below the "critical batch size". On a log scale, batch size explains **about two-thirds** of the gap. Our preregistered bar for "explains most of it" was ≥ 4×, so we logged it as *partial* and went after the rest. Our first guess, that DiLoCo and AdamW would match per step, was also wrong: the big batch got there in fewer steps.

### 6.2 The rest is DiLoCo itself, and our simulation reproduces the original run

At the same 131k tokens per step, DiLoCo still needed 1.84× the tokens. Three things still differed: the cosine schedule, DiLoCo's way of merging workers (50 local AdamW steps per worker, average the weight changes, apply them with outer Nesterov momentum), and the hardware. Track 2 ran on CPUs in fp32 on its own data shards; everything since ran on a GPU in bf16.

We wrote a single-GPU DiLoCo simulator ([`training/sim_diloco.py`](training/sim_diloco.py)) with the same update rule as the distributed code. At every step, its 8 workers together read exactly the tokens the big-batch AdamW run read, so only the optimizer differs. We ran the three arms in parallel on Modal (three L40S GPUs, about $3):

| Run (131k tokens per step) | Tokens to 0.3 nats | Share of the remaining gap |
| :--- | ---: | ---: |
| AdamW, constant LR | 124.9M | 0% |
| AdamW, cosine | 129.6M | 6% |
| **DiLoCo (simulated), constant LR** | **207.1M** | **83%** |
| DiLoCo (simulated), cosine | 242.9M | 109% |
| DiLoCo (Track 2, CPU, fp32) | 229.4M | 100% |

![E2](results/figures/e2_residual.png)

All three predictions held:
- **The schedule barely matters on its own** (+4%).
- **DiLoCo's worker merging is the remainder.** With identical data per step, it alone delays onset from 125M to 207M tokens.
- **The simulator reproduces Track 2 within 6%.** CPU vs GPU, fp32 vs bf16, and the data shards made no real difference.

Putting E1 and E2 together, the 6.5× gap breaks down (log scale) as **≈67% batch size per step, ≈27% DiLoCo's outer optimisation, ≈10% the cosine schedule (mostly in combination with DiLoCo), ≈0% hardware and precision.** One pattern we didn't preregister: both DiLoCo curves are identical up to ≈150M tokens, so DiLoCo's delay happens early, and the cosine decay matters only later, where it also leaves less induction at 360M tokens.

### 6.3 Repetition does speed up induction. Python just adds too little of it.

A 2026 ICML paper, [*Mechanistic Data Attribution*](https://proceedings.mlr.press/v306/chen26cv.html) (Chen, Luo & Pan), traced induction heads in Pythia back to their training samples and found that repetitive structured data like LaTeX and HTML acts as a **catalyst**. Python is repetitive and structured, yet in Section 5 it did nothing. Contradiction?

We counted how often an induction head *could* be right: tokens whose preceding two tokens already appeared earlier in the same 256-token window, followed by the same next token.
- **Python:** 14.0% of tokens. **Prose:** 2.9–4.6%.
- **But the training mix** only goes from **3.4%** (0% Python) to **4.2%** (20% Python), a +22% bump. Prose already supplies most of the repetition.

Then we raised the repetition rate *without any code*: in some 256-token rows of the prose-only data, we copied a 16–64-token span of the row's own text to a later position. All models were tested on ordinary, unmodified text.

| Repetition rate in training | Tokens to 0.3 nats | Order gain at 90M tokens |
| :--- | ---: | ---: |
| 3.4% (prose only) | 37.3M | 0.85 |
| 4.2% (= what 20% Python adds) | 38.2M | 1.13 |
| 6.8% | 29.3M | 4.03 |
| 12.8% | **19.2M** | **4.49** |

![E3](results/figures/e3_repetition.png)

- **Python's dose does nothing:** +22% repetition shifts onset by under 1M tokens.
- **A big dose does a lot:** at 3.7× the repetition rate, induction starts **49% earlier**, and onset is ordered by rate.
- So there's no contradiction with the paper. The catalyst effect is real at 24M parameters; our 20% Python was simply too small a dose on top of prose.
- **Repetition changes *how much* a model copies more than *when* it starts.** The high-repetition models end up copying repeated passages with 4–4.5 nats of benefit, against 0.85, at almost no cost to ordinary prose (+0.07 nats of loss).

### 6.4 The state-tracking warning sign is real

Back in Track 3, a layer-0 attention head seemed to "switch on" just before the model escaped its accuracy plateau, but we'd only seen it in 2 seeds. We fixed the definitions in advance (precursor = that head's attention reaches 0.10; escape = depth-0 accuracy reaches 0.5) and trained 8 new seeds.

![E4](results/figures/e4_precursor.png)

- **The head forms first in 8 of 8 seeds** (10 of 10 counting the originals).
- **Earlier precursor, earlier escape:** Spearman ρ = 0.86 across seeds.
- **But the warning is short and variable:** 250 to 3,500 steps (median 625). It tells you an escape is close, not exactly when.

That's an internal mechanism visibly forming before the behaviour it enables shows up in accuracy, and it held up in every seed we tried.

---

## 7. Eight Practical Rules We're Taking Forward

If you're doing mechanistic interpretability on small models, these eight habits saved us from publishing at least eight wrong conclusions:

1. **Always patch at specific positions, on exact same-length pairs.** All-positions patching turns MLP0 into a mirage.
2. **Never claim "backup heads" from single-head ablations.** Measure compensation directly; intact accuracy usually just means wide logit margins.
3. **Don't rely on top-1 accuracy alone for weak circuits.** Measuring loss against a fresh-segment control revealed real, growing induction signals that `0.000` top-1 accuracy completely hid.
4. **Separate natural-text from random-token probes — and control for word priming.** Two-thirds of natural repetition gain in small models is bag-of-words priming, not order-dependent induction.
5. **Before declaring an architectural "depth barrier," test fresh data and break accuracy down by hop depth.** Seed-dependent plateaus + finite-dataset memorization look eerily like capacity limits.
6. **Before crediting the data with a circuit, remove that data — and hold the training method fixed.** Our "code drives induction" story didn't survive a 0%-code control, and the biggest effect turned out to be the training method.
7. **Compare training runs per optimizer step, not only per token.** Our "DiLoCo is 6× slower" was mostly DiLoCo using an 8× larger batch.
8. **A null result for a data source can be a dose effect.** Measure the property you think matters (here, how much repetition the data contains) before concluding it doesn't matter.

---

*Full numbers, JSON artifacts, ablations, and the complete table of corrected/negative results are in [`REPORT.md`](REPORT.md).*
