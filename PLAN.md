# Maritime TinyLM v1 — Finalized Research & Engineering Plan

**Goal:** Train a ~9M-parameter decoder-only Transformer completely from scratch on TinyStories v1 (CPU-only, custom tokenizer, zero pretrained weights), and use its training trajectory as a controlled laboratory to study **when and how internal circuits (attention heads, MLP neurons, and residual-stream representations) emerge**.

Direction chosen: **Direction A (TinyStories linguistic emergence)** as the reproducible baseline. Direction B (synthetic reasoning environments) is deferred until this training + interpretability rig is proven end-to-end.

---

## 1. Summary of Changes & Improvements over `idea.md`

| Area | Original (`idea.md`) | Finalized Plan | Why |
| :--- | :--- | :--- | :--- |
| **Context length** | 512 | **256** | Most TinyStories are ~150–250 tokens. Halving context cuts attention compute & memory bandwidth on CPU with minimal story truncation. |
| **Document boundaries** | Fixed packing (cross-story attention) | **Document-masked causal attention** (no attending across `<\|endoftext\|>`) | Prevents heads from wasting capacity learning to ignore prior stories; makes attention maps much cleaner to interpret. |
| **Data pipeline** | Stream & tokenize during training | **Pre-tokenize once into `uint16` binary memmaps** (`train.bin` ~200 MB) | Eliminates CPU data-loading overhead during training, guarantees 100% deterministic step-level resume. |
| **Learning rate** | `3e-4` (min `3e-5`), 100 warmup | **`1e-3` (min `1e-4`), 200 warmup** | `3e-4` is conservative for a 9M model over ~6k steps; `1e-3` converges significantly faster and reaches lower loss. |
| **Weight decay** | `0.1` everywhere | **`0.1` on 2D+ weight matrices only** (`0.0` on biases, LayerNorms, embeddings) | Standard GPT-2/nanoGPT practice; avoids shrinking LayerNorm scales. |
| **Dropout** | `0.1` | **`0.0`** | 100M tokens is <0.25 epochs of TinyStories (no data repetition). Zero dropout trains faster and removes train/eval discrepancy during interventions. |
| **Precision / CPU speed** | Eager FP32 only | **Benchmark gate in Phase 0**: test `torch.compile`, SDPA, and `bfloat16` (if AVX-512/AMX BF16 is present), fallback to FP32 | 100M tokens is ~7 PFLOPs; eager FP32 on 16 vCPU can take 40–100+ hours. Benchmarking first prevents burning credits blindly. |
| **Checkpoint schedule** | 5 checkpoints (`0, 5M, 25M, 50M, 100M`) | **16 log-dense weights-only checkpoints** (~36 MB each, <600 MB total) + resumable state every 500 steps | Circuit formation (e.g., induction heads) happens sharply in the first 1–20M tokens; 5 checkpoints misses phase transitions. |
| **Diagnostic format** | QA style (*"What does she find?"*) | **Narrative-completion pairs** with verified single-token targets & distractors | TinyStories is prose, not QA. Narrative completions avoid format mismatch and plug directly into activation patching. |
| **Model hooks** | Ad-hoc capture | **Interpretability-native `Transformer`** with built-in activation cache & patch hooks | Cleanly exposes residual stream, per-head attention `z`, attention patterns, and MLP pre/post-GELU without refactoring later. |
| **Automated circuit probes** | Post-hoc only | **Per-checkpoint induction score, previous-token score, and logit lens** | Gives quantitative developmental curves across all 16 checkpoints automatically. |

---

## 2. Frozen Experiment Specification (v1 Baseline)

### Architecture (~8.94M parameters)
- **Type:** Pre-LayerNorm GPT decoder-only Transformer (vanilla baseline; no architectural ablations in v1).
- **Layers (`n_layer`):** 8
- **Hidden size (`d_model`):** 256
- **Attention heads (`n_head`):** 8 (`d_head = 32`)
- **MLP hidden size (`d_ff`):** 1,024 (`4 × d_model`), GELU activation
- **Context length (`seq_len`):** 256
- **Vocabulary (`vocab_size`):** 10,000
- **Positional encoding:** Learned absolute (`256 × 256`)
- **Embeddings:** Tied input/output (`10,000 × 256`)
- **Dropout:** `0.0`
- **Attention:** Causal SDPA with document-boundary masking across `<|endoftext|>`
- **Init:** Standard GPT-2 init (`N(0, 0.02)`, residual output projections `W_O` and MLP `W_down` scaled by `1 / sqrt(2 * n_layer)`).

### Dataset & Tokenizer
- **Dataset:** `roneneldan/TinyStories` (v1, original train & validation splits).
- **Tokenizer:** Custom Byte-level BPE trained from scratch via `tokenizers` on 200,000 deterministically shuffled training stories (`seed = 42`), `vocab_size = 10,000`, special token `<|endoftext|>` (ID `0`).
- **Pre-tokenized artifacts:**
  - `data/artifacts/tokenizer.json`
  - `data/artifacts/train.bin` — 100,000,000 tokens (`uint16` memmap, ~200 MB), stories shuffled with `seed = 42`, separated by `<|endoftext|>`.
  - `data/artifacts/val.bin` — 1,000,000 tokens (`uint16` memmap, ~2 MB) from official validation split.

### Training Recipe
| Hyperparameter | Value |
| :--- | :--- |
| Objective | Next-token cross-entropy (ignore padding if any) |
| Optimizer | AdamW (`betas = (0.9, 0.95)`, `eps = 1e-8`) |
| Peak LR | `1e-3` |
| Min LR | `1e-4` |
| Schedule | Linear warmup (200 steps) → Cosine decay |
| Weight decay | `0.1` (2D+ weight matrices only; `0.0` on biases, LayerNorm, embeddings) |
| Gradient clipping | Global L2 norm `1.0` |
| Effective batch size | 16,384 tokens/update (`64` sequences × `256` tokens, via micro-batch + grad accumulation tuned in Phase 0) |
| Total updates (50M / 100M) | 3,052 updates (50M milestone) / 6,104 updates (100M full target) |
| Precision | FP32 default; BF16 autocast if Phase 0 benchmark shows >1.5× speedup with matching loss curve |
| Seed | `42` (Python, NumPy, PyTorch) |

---

## 3. Checkpointing & Developmental Interpretability

### Checkpoint Schedule
1. **Developmental weights-only checkpoints (`.safetensors`, ~36 MB each):**
   Captured at **16 token milestones**:
   `0, 0.5M, 1M, 2M, 4M, 6M, 8M, 12M, 16M, 25M, 35M, 50M, 65M, 80M, 90M, 100M`
   *(Total storage: ~576 MB — easily fits in RAM, disk, and HF Hub).*
2. **Resumable training checkpoints:**
   Saved every **500 optimizer steps** (`model + optimizer + scheduler + step + rng_state`) and immediately synced to a private Hugging Face Hub repo so ephemeral Maritime VM termination never loses >~1–2 hours of work. Keep only the latest 2 resumable states to save space.

### Interpretability-Native Model Hooks
The `Transformer` forward pass will accept an optional `cache` dict and `hooks` dict so every interpretability experiment uses the exact same model code:
- `resid_pre[l]`, `resid_mid[l]`, `resid_post[l]` — `(B, T, 256)`
- `attn_pattern[l]` — `(B, 8, T, T)` (post-softmax attention weights)
- `attn_z[l]` — `(B, T, 8, 32)` (per-head outputs before `W_O`, ideal for head patching)
- `mlp_pre[l]`, `mlp_post[l]` — `(B, T, 1024)` (pre- and post-GELU neuron activations)

### Automated Per-Checkpoint Measurements
Run automatically (takes <2 minutes on CPU) on each of the 16 developmental checkpoints:
1. **Validation loss & perplexity** on `val.bin`.
2. **Fixed-prompt generations** (10 fixed story starters, greedy + temp=0.8) to qualitatively track fluency.
3. **200-example Narrative Diagnostic Suite** (4 categories × 50 paired prompts):
   - *Entity/object tracking* (e.g., *"Mia has a red ball. She puts it in a box. Later, Mia opens the box and sees the"* → target `" red"` vs distractor `" blue"`).
   - *Pronoun resolution* (e.g., *"Sam gave Lily a book because"* → `" she"` vs `" he"`).
   - *Causal continuation* (e.g., *"The cup fell off the table and"* → `" broke"` vs `" flew"`).
   - *Narrative/attribute consistency* (e.g., *"The tiny mouse was very afraid of the big"* → `" cat"` vs `" ant"`).
   - **Rule:** Every target and distractor is validated against `tokenizer.json` to be a **single token**. Track both accuracy (`logit(target) > logit(distractor)`) and mean `logit_diff`.
4. **Circuit Emergence Probes:**
   - **Previous-token head score:** mean attention weight on `t - 1` per `(layer, head)`.
   - **Induction head score:** mean attention weight on `B` following a repeated `A` in synthetic random-token `[A B ... A]` sequences per `(layer, head)`.
   - **Logit lens:** mean `logit_diff` on the diagnostic suite projected from `resid_post[l]` for `l = 0..7`.

### Post-Training Deep Investigations
- **Experiment A — MLP Neuron Atlas:** Scan 1M validation tokens to collect top-activating contexts per neuron across all 8 × 1,024 = 8,192 neurons; measure dead-neuron fraction and token/semantic selectivity.
- **Experiment B — Attention Head Taxonomy & Emergence:** Cluster the 64 heads by functional scores (previous-token, induction, BOS/EOS sink, entity/pronoun attention) and plot their emergence curves alongside validation loss and diagnostic accuracy.
- **Experiment C — Causal Interventions (Activation Patching & Ablation):**
  - On clean/corrupted prompt pairs from the diagnostic suite, patch `attn_z[l][:, :, h, :]` and `mlp_post[l]` from the clean run into the corrupted run to produce an 8×8 head-importance heatmap and layer-wise MLP-importance curve.
  - Perform targeted zero/mean ablation and activation amplification on the top causal heads/neurons to verify behavioral necessity and sufficiency.

---

## 4. Infrastructure & Cost Control (Maritime)

- **VM:** Maritime xlarge ephemeral CPU VM — **16 vCPUs, 32 GB RAM, 250 GB disk** (~$0.176/hr, ~$4.22 per 24h session).
- **Session safety:** 60-min idle limit, 24h max run limit; automatic HF Hub checkpoint sync every 500 steps + graceful `SIGTERM` handler to save and upload before shutdown.
- **CPU runtime tuning:** Set `OMP_NUM_THREADS=16`, `MKL_NUM_THREADS=16` (or benchmark 8 vs 16 threads in Phase 0, as PyTorch sometimes hits thread-contention above physical core count).

---

## 5. Repository Structure

```plaintext
maritime-tiny-llm/
├── idea.md
├── PLAN.md
├── pyproject.toml
├── configs/
│   └── tinylm_9m.yaml
├── scripts/
│   ├── benchmark_cpu.py         # Phase 0 throughput & precision benchmark
│   └── run_pipeline.sh          # End-to-end orchestration / resume wrapper
├── data/
│   ├── tokenizer.py             # Train & verify 10k Byte-level BPE
│   ├── prepare.py               # Build uint16 train.bin & val.bin memmaps
│   └── dataset.py               # Memmap loader + document-boundary attention masks
├── model/
│   ├── config.py
│   ├── attention.py             # Causal SDPA + hookable attn_pattern / attn_z
│   ├── mlp.py                   # GELU MLP + hookable mlp_pre / mlp_post
│   └── transformer.py           # Full GPT model with cache/patch hook interface
├── training/
│   ├── train.py                 # Main loop, grad accum, SIGTERM handler
│   ├── optimizer.py             # Param-group AdamW + warmup/cosine schedule
│   ├── checkpoint.py            # Safetensors + resumable state + HF Hub sync
│   └── logger.py                # JSONL metrics logger
├── evaluation/
│   ├── perplexity.py
│   ├── generation.py
│   ├── diagnostics_data.json    # 200 curated narrative-completion clean/corrupted pairs
│   └── diagnostics.py           # Token validation, logit_diff, logit lens
├── interpretability/
│   ├── activation_capture.py    # Batched hook runner
│   ├── circuit_probes.py        # Induction head & previous-token head scores
│   ├── attention_analysis.py    # Head taxonomy & developmental plots
│   ├── neuron_analysis.py       # Top-activating examples & dead-neuron audit
│   └── interventions.py         # Activation patching, mean/zero ablation, steering
├── tests/
│   ├── test_model.py            # Param count, causal mask, doc-boundary mask, hooks
│   └── test_training.py         # Overfit 1 batch sanity check, checkpoint round-trip
└── results/
    ├── metrics.jsonl
    ├── developmental_eval.jsonl
    ├── generations/
    └── figures/
```

---

## 6. Execution Phases & Go/No-Go Gates

### Phase 0 — Local Build, Tests & CPU Benchmark (Before spending VM credits)
1. Implement `model/`, `data/`, `training/`, and `tests/`.
2. Run unit tests locally: verify exact parameter count (~8.94M), verify document-boundary masking prevents cross-story leakage, verify single-batch overfit drops loss to ~0, verify checkpoint save/resume produces identical next-step loss.
3. Spin up Maritime 16 vCPU VM and run `scripts/benchmark_cpu.py` (200 steps) comparing:
   - Threads: 8 vs 16
   - Micro-batch size: 8 vs 16 vs 32
   - Mode: eager FP32 vs `torch.compile` FP32 vs `torch.compile` + BF16 (if supported)
4. **Go/No-Go Gate:** Compute projected hours for 50M and 100M tokens.
   - If 100M tokens ≤ 36h: proceed with full 100M target (2 sessions max).
   - If 100M tokens > 48h: lock 50M as primary target (or consider `n_layer=6` / `d_model=256` ~7M only if necessary—avoid changing unless truly prohibitive).

### Phase 1 — Data, Tokenizer & Diagnostic Verification
1. Train 10k Byte-level BPE tokenizer on 200k TinyStories; upload to private HF Hub repo.
2. Tokenize 100M train tokens + 1M val tokens into `train.bin` / `val.bin`.
3. Build and validate `evaluation/diagnostics_data.json` (confirm all 200 target & distractor tokens are single tokens under our tokenizer).

### Phase 2 — Training Run (0 → 50M → 100M tokens)
1. Save `0M` random baseline checkpoint.
2. Train to **50M tokens**, auto-syncing resumable checkpoints every 500 steps and saving all developmental `.safetensors` checkpoints.
3. Run quick mid-flight check at 50M (val loss, sample stories, diagnostic logit_diff). If healthy, resume cleanly from 50M → **100M tokens**.

### Phase 3 — Developmental & Causal Interpretability
1. Run `evaluation/diagnostics.py` and `interpretability/circuit_probes.py` across all 16 checkpoints to generate learning & emergence trajectories.
2. Run Experiments A (Neuron Atlas), B (Attention Taxonomy), and C (Activation Patching + Ablations) on the 100M checkpoint (and compare key circuits back to earlier checkpoints).
3. Produce final deliverables:
   - Trained `TinyLM-9M` weights + custom tokenizer on HF Hub
   - Full training & developmental metrics (`metrics.jsonl`, `developmental_eval.jsonl`)
   - Plots: loss curves, diagnostic emergence curves, induction/prev-token head trajectories, 8×8 activation-patching heatmaps, and neuron atlas examples
   - Short research write-up summarizing what emerged, when it emerged, and what causal interventions proved.
