# Scale-Up Plan: Multi-VM Training & Interpretability Suite (Before Jan 2)

**Available Budget (as of Dec 27):**
- **Compute Credits:** `$98.96` left (expires **Jan 2** → ~555 `xlarge` VM-hours remaining after current 9M run).
- **AI Credits:** `$50.00` left (separate pool for LLM API calls).
- **Target Compute Spend:** `~$55 – $70` (leaves `~$28 – $43` buffer so nothing hits a hard wall unexpectedly).

---

## Architecture Principles for Multi-VM CPU Training on Maritime

1. **Per-VM Compute Recipe (Proven 14× Speedup):**
   - Always run `OMP_WAIT_POLICY=PASSIVE` + local Gloo DDP `4 ranks × 3 threads` (`fp32`, AVX2+FMA).
   - Never run single-process `t=16` (14× slower) or `bf16` (software-emulated on this Xeon).
2. **Cross-VM Coordination: Use DiLoCo, NOT Multi-Node Gloo DDP:**
   - Maritime VMs do not share private RDMA/VPC networking.
   - **DiLoCo (Distributed Low-Communication)** runs `H = 50` local AdamW steps per VM (~10–15 min of compute), then syncs parameter deltas (`Δθ = θ_global - θ_local`) once over plain HTTP to a lightweight Coordinator VM that applies **Outer Nesterov Momentum (`lr=0.7, momentum=0.9`)** and broadcasts updated `θ_global`.
   - **Result:** `<1%` network overhead, `~98%` linear scaling across 8–12 VMs, and **fault-tolerant** (a paused/dead worker never kills the run).
3. **Idle Timer Protection:**
   - A single local orchestrator script (`scripts/fleet_monitor.py`) polls every active VM every 15 minutes (resetting Maritime's 60-minute idle timer), logs throughput/loss, and kills VMs automatically upon completion.
4. **Hard Cost Guardrail:**
   - Every track starts with a 5–10 minute smoke test (`<$0.10`) before scaling up to full VM count.
   - Always verify `maritime billing status` as spend approaches `$20` (confirming `capCents: 2000` is only the unused trial field and does not block Growth credit usage).

---

## Track 1: Developmental Scaling, Multi-Seed & Architecture Sweep
*(Embarrassingly parallel — 0 networking complexity, reuses existing TinyStories 10k BPE + `train.bin`/`val.bin`)*

Launch **6 `xlarge` VMs in parallel**, all saving 16 log-dense developmental `.safetensors` checkpoints:

| VM | Model Config | Tokens | Est. Wall-Clock | Est. Cost | Research Question |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `vm-3m` | 3M (`6L, d=192, 6H, d_ff=768`, GPT-2) | 100M | ~2.5 h | ~$0.45 | Lower scaling bound for induction/entity circuits |
| `vm-9m-s101` | 9M (`seed=101`, identical to v1) | 100M | ~5.5 h | ~$1.00 | Cross-seed circuit universality |
| `vm-9m-s202` | 9M (`seed=202`, identical to v1) | 100M | ~5.5 h | ~$1.00 | Cross-seed circuit universality |
| `vm-9m-modern` | 9M (**RoPE + SwiGLU + RMSNorm**) | 100M | ~5.5 h | ~$1.00 | GPT-2 vs Llama-style circuit cleanliness |
| `vm-18m` | 18M (`10L, d=320, 8H, d_ff=1280`, GPT-2) | 150M | ~14 h | ~$2.50 | Mid-scale emergence shift |
| `vm-18m-modern` | 18M (**RoPE + SwiGLU + RMSNorm**) | 150M | ~14 h | ~$2.50 | Modern architecture scaling comparison |

- **Track 1 Total:** **~$8.50 – $10.00**, all 6 models finished within **~14 hours** wall-clock.

---

## Track 2: Flagship Multi-VM DiLoCo Run — 50M-Parameter LLM on 500M–750M Tokens
*(The big distributed CPU pretraining run)*

- **Model (`tinylm_50m_modern`):**
  - ~50M parameters: `12 layers`, `d_model=512`, `8 heads` (`d_head=64`), `SwiGLU` (`d_ff=1376`), `RoPE`, `RMSNorm`, `seq_len=512`, `vocab_size=16384`, tied embeddings.
- **Dataset (3-Domain Interpretability Mix — all 100% ungated & live-verified on HF Hub):**
  - **45% `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`)** — clean synthetic textbooks & structured explanations (maximizes capability per parameter at 50M scale).
  - **35% `HuggingFaceTB/smollm-corpus` (`fineweb-edu-dedup`)** — deduplicated real-world educational web text.
  - **20% `codeparrot/codeparrot-clean`** — clean deduplicated Python code (enables **code-vs-prose circuit modularity** analysis — testing which attention heads and MLP neurons specialize in Python syntax/scoping vs prose!).
  - Custom 16,384-token Byte-level BPE, pre-tokenized into `K` disjoint `uint16` shards (`train_shard_00.bin` .. `train_shard_07.bin`) + 2M-token domain-balanced `val.bin` (plus per-domain val splits for `cosmopedia`, `fineweb-edu`, and `python` so we track loss per domain separately!).
- **Distributed Topology (DiLoCo):**
  - **1 Coordinator** (small Maritime VM, `small` or `medium` ~$0.04/hr, serving FastAPI/HTTP weight sync + checkpoint archival to HF Hub)
  - **8–12 Worker VMs** (`xlarge`, 16 vCPU each, running local `4×3` DDP)
  - Inner steps `H = 50` (each worker processes `50 × 16,384 = 819,200` tokens per outer round → `~6.5M–9.8M` tokens per global outer step across 8–12 workers!)
  - Outer optimizer: SGD with Nesterov momentum (`lr=0.7, momentum=0.9`), cosine inner LR schedule.
  - Developmental checkpoints saved on Coordinator every outer round (~15–20 checkpoints from 0M → 750M).
- **Execution Steps:**
  1. **Data Prep (1 VM, ~15 min, ~$0.05):** Train 16k BPE tokenizer, tokenize 500M–750M tokens into worker shards, upload shards to HF Hub (so all 8–12 workers download in parallel in ~30 sec).
  2. **2-VM DiLoCo Smoke Test (10 min, ~$0.06):** Verify outer round sync, loss decrease vs single-VM baseline, and worker drop/rejoin recovery.
  3. **Full Launch (8–12 VMs):**
     - **500M tokens:** ~150 VM-hrs → **~15–19 hrs wall-clock** across 8–10 VMs → **~$27 – $30**
     - **750M tokens:** ~225 VM-hrs → **~19 hrs wall-clock** across 12 VMs → **~$40 – $43**

---

## Track 3: Synthetic Reasoning & Grokking Lab (Direction B)
*(4 parallel `xlarge` VMs, ~3–5 hrs, ~$4 – $6 total)*

Dense developmental checkpointing on clean algorithmic tasks:
1. **Modular Arithmetic Grokking (`(a + b) mod 97`):** Track exact Fourier circuit phase transition.
2. **Multi-Hop Variable Binding:** `A=3, B=A, C=B -> C=?` across depth 2–5.
3. **Dyck-k Bracket Tracking:** Stack-depth representation in attention vs MLP.
4. **Synthetic Multi-Step Arithmetic Chains:** Step-by-step state updates.

---

## Track 4: Automated Interpretability (Auto-Interp) & Eval (Uses $50 AI Credits)
*(~$10 – $25 of your $50 AI credits, ~$0 compute)*

1. **MLP Neuron Auto-Interp:**
   - Extract top-10 activating contexts for the top 500–1,000 most selective MLP neurons from our 9M and 50M models.
   - Use Maritime AI credits to generate concise feature hypotheses + score explanation fidelity on held-out activations.
2. **Behavioral Emergence Grading:**
   - Generate 50 stories/completions per checkpoint across all developmental milestones and use LLM-as-a-judge (via AI credits) to score grammar, entity coherence, and causal logic — plotting behavioral curves directly alongside internal circuit emergence curves.

---

## Timeline to Finish Cleanly Before Jan 2

| Day | Milestone | Est. Compute Cost |
| :--- | :--- | ---: |
| **Day 1 (Dec 27, tonight)** | Finish current 9M v1 run + Phase 3 interpretability; download & kill VM | ~$1.05 *(in progress)* |
| **Day 2 (Dec 28)** | Add RoPE/SwiGLU/RMSNorm option + launch **Track 1 (6 parallel VMs)** | ~$8.50 – $10.00 |
| **Day 3 (Dec 29)** | Build & 2-VM smoke-test **DiLoCo**, prep FineWeb-Edu shards, launch **Track 2 (8–12 VMs, 50M model)** | ~$30.00 – $43.00 |
| **Day 4 (Dec 30)** | Track 2 completes; download checkpoints & run interpretability on 50M model; launch **Track 3 (4 VMs, Synthetic Reasoning)** | ~$5.00 – $7.00 |
| **Day 5 (Dec 31)** | Run **Track 4 (Auto-Interp + LLM-Judge using $50 AI credits)**; generate unified figures & final report | ~$0 compute / ~$15–$25 AI |
| **Day 6 (Jan 1)** | Verify all artifacts backed up locally + HF Hub; **kill all Maritime VMs** before Jan 2 cutoff | $0 |
| **Total** | **Full Multi-Scale + 50M DiLoCo + Grokking + Auto-Interp Suite** | **~$45 – $61 compute** *(of $98.96)* + **~$15–$25 AI** *(of $50)* |
