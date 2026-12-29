# Maritime TinyLM — Extension Experiments Plan (Local RTX 5060 GPU + Expiring AI Credits)

*Updated: 2026-12-29 (revised after review) | Repo: `/home/curious/Documents/hermes-projects/maritime-tiny-llm`*

---

## 0. Strategy & Resource Plan

- **Local GPU (`.venv-gpu`, NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB VRAM):**
  - Measured on the exact 23.99M Track 2 model (`bs=32, seq_len=256`): **`70,656 tok/s`** in `bf16` AMP (`3.79 GB` VRAM), so **360M tokens take ~1.42 hours**. That is ~9.6× faster than 8 cloud CPU VMs, costs `$0`, and has no VM or network overhead.
  - **3.79 GB per run on a 7.5 GB card: training runs go one after another, never two at once.**
  - Use the local RTX 5060 for **all training, evaluation, patching, and causal ablation extensions**.
- **Cloud AI Credits (`~$47.79` remaining of `$50.00`, expires Jan 2):**
  - Frontier LLM calls can't be replicated locally, so spend these before **Jan 2** on **Exp D**.
  - **Gateway access:** the LLM gateway only accepts the per-VM key inside a Maritime agent VM. The local API key is rejected (401), and `/models` returns 404. So D.1 and D.2 run through a Codex-template agent (`tinylm-judge2`) via `maritime exec`. The agent's compute is billed at $0; only LLM usage is charged. Delete the agent when Exp D is done.
- **Cloud Compute VMs:** **None needed** (verify `maritime sandboxes list` / `maritime list` before Jan 2).
- **Training data is NOT on this machine.** Only the tokenizer and the three val files are local (`runs/tinylm-25m-diloco/data/artifacts_multidomain/`, 4 MB). Track 2's training shards were streamed on the cloud VMs. Exp A/B first need a local download + tokenize step (**B.0**). Disk is fine (~100 GB free).

| Priority | Experiment | Where It Runs | Est. Wall-Clock | Est. AI Credits | Core Question Answered |
| :---: | :--- | :--- | ---: | ---: | :--- |
| **1 (Urgent before Jan 2)** | **Exp D.1 + D.2: 2nd LLM judge + hard-distractor auto-interp** | Maritime LLM Gateway (agent VM) | ~1–2 h | **~$8 total** (D.1 ≈ $2.4, D.2 ≈ $5) | Does a 2nd judge replicate the Track 4 ranking? Do Track 2 neuron explanations survive hard distractors and a shuffled-explanation control? |
| **1b (in parallel)** | **B.0: download + tokenize training data** | Local CPU | ~1–3 h (download-bound) | $0 | Prerequisite for Exp A/B |
| **2** | **Exp B: Paired 24M code-vs-prose causal control (20%-Python vs 0%-Python), 2 seeds per arm, WSD/constant LR** | Local RTX 5060 (`bf16` AMP) | ~5.6 h total (overnight) | $0 | Does **Python code specifically** speed up or strengthen the 3-head induction circuit, under identical single-node AdamW? |
| **3** | **Exp A: Continue the 20%-Python arm of Exp B to ~1B tokens** | Local RTX 5060 (`bf16` AMP) | ~2.5 h | $0 | Does random-token copying cross a preregistered threshold, does modularity spread below Layer 9, does Python become syntactically valid? |
| **4** | **Exp D.3: Causal verification of labelled neurons** | Local RTX 5060 | <1 h | $0 | Are the D.2 explanations causally faithful? |
| **5** | **Exp E: Hidden progress on the TinyStories plateau** | Local RTX 5060 | <1 h | $0 | What improves during Track 1's 12M→100M "flat diagnostics" window? |

---

## Global Rules & Guardrails

1. **Keep `.venv-gpu` for GPU runs** (`PYTHONPATH=. .venv-gpu/bin/python ...`) and leave `.venv` untouched for CPU test parity (`.venv/bin/pytest -q`). Data prep needs `pyarrow`, which only `.venv` has.
2. **Never commit/print** `DILOCO_TOKEN`, `HF_TOKEN`, or `MARITIME_API_KEY` (nor the agent VM's gateway key).
3. **Never touch** `autosim-weather-big` (`sbx-jfs36mxvksiyrg3r`), nor agents this project didn't create.
4. **Methodological Rigor (from `REPORT.md` Appendix):**
   - Measure random-token copying by **loss gain against a fresh-segment control** (`loss(new) − loss(repeat)`) alongside top-1/top-5 accuracy and median rank.
   - Separate **natural-text order-dependent copying** (`[exact][seg]` vs `[shuffled][seg]`) from plain word priming.
   - Verify circuits **causally**, using mean-ablation against **matched random control heads/neurons**.
   - Check the model ID on every LLM gateway response (prefix match: the gateway returns dated IDs such as `gpt-5.5-2026-04-23`); keep requests stateless and blinded.
   - **Write predictions and thresholds down before running** (Exp A/B), not after looking at results.

---

## Priority 1 — Exp D: Track 4 Deepening (Uses Expiring AI Credits Before Jan 2)

### Step D.1 — Second LLM Judge on Track 1 Stories (~$2.4)
- **Gateway models (probed 2026-12-29):**
  - Accepted with Maritime AI credits: `gpt-6.3-astra` (judge 1), `gpt-5.5`, `gpt-5.2`, `gpt-5.1`, `gpt-4.1`.
  - Rejected ("not available on this route"): Gemini, Claude, Grok, DeepSeek and Llama names.
  - **A different model family is not available.** Judge 2 = **`gpt-5.5`**: the strongest alternative, a different generation, but the same vendor. REPORT must say the two judges are not independent families.
- **Input:** the same 500 blinded stories (`stories_blinded.jsonl`), plus the 100 extra (50 real TinyStories reference stories + 50 blind re-grades) for calibration and self-consistency.
- **Action:** `scripts/track4_judge.py --model gpt-5.5 --tag judge2`. It uses the same rubric and batches of 10, caches to `raw_judge2/`, and writes `story_grades_judge2.json` / `extra_grades_judge2.json`.
- **Outputs (`results/track4/judge2_summary.json`):**
  - inter-judge Pearson `r` and Spearman `ρ`, per story and per model;
  - judge-2 test-retest agreement;
  - whether the `12M → 100M` quality climb replicates;
  - whether judge 2 also ranks the 7 final models in the order of their validation loss. With only 7 models, ρ = −1.0 is a weak statistic; report the rank agreement and bootstrap CIs.

### Step D.2 — Hard-Distractor Auto-Interpretability on 160 Track 2 Neurons (~$5)
- **Why:** Track 4's 0.87 detection accuracy used random snippets as the 5 negatives, which is lenient.
- **Neurons:** 16 per layer, L0–L9 of `tinylm-25m-diloco`:
  - 5 most Python-preferring (highest Cohen's d);
  - 5 most prose-preferring;
  - 3 high-variance shared neurons (|d| < 0.3);
  - **3 random neurons as a baseline.**
  - Layers 0–8 have no |d| > 1 specialists, so expect weaker "Python/prose" neurons there.
- **Detection sets** (5 top held-out + 5 distractors, chance 0.5), scored for every neuron:
  1. `random` (the Track 4 setting);
  2. `same_domain`: same domain, activation < 10% of the 5th-highest;
  3. **`same_token`: the same token as the top contexts, but the neuron doesn't fire** (< 20% of the 5th-highest). This is the real hard test.
     - When fewer than 5 such positions exist, the set is filled from `same_domain` and flagged.
     - Report `same_token` only on unfilled sets. Count how many neurons are pure token detectors, i.e. no inactive same-token positions exist.
- **Shuffled-explanation control:** score each neuron's `same_domain` set using *another* neuron's explanation. This measures the real chance level, which can exceed 0.5 when the 5 top snippets resemble each other and the 5 distractors don't.
- **Scripts:** `scripts/track4_hard_prepare.py` (local) → `results/track4/hard/neuron_contexts_hard.json`; `scripts/track4_hard_autointerp.py` (gateway, `gpt-6.3-astra`) → `results/track4/hard/hard_autointerp.json`.
- **Cost:** about 3 cents per neuron (5 calls), so about $5. All of Track 4 (stories + 40 neurons) cost $2.21.

### Step D.3 — Causal Verification of Labelled Neurons (Local RTX 5060, `$0`)
- **For the top 20 neurons by `same_token` detection accuracy from D.2:**
  1. Mean-ablate each neuron (`mlp_post.{l}[:, :, j] = mean_act`).
  2. **Main metric:** the change in log-prob of the tokens the neuron *promotes*, measured on its top-activating held-out contexts. Overall next-token loss changes too little when one neuron of a 24M model is ablated.
     - The promoted tokens come from direct logit attribution through `fc_out` (SwiGLU: `w_gate`/`w_up`/`fc_out`) → `ln_f` → `lm_head`. This is approximate because of `ln_f`.
  3. **Control = 20 matched random neurons from the same layer**, ablated on the same contexts.
     - Not "inactive contexts": mean-ablation moves an inactive neuron from ~0 up to its mean, so those contexts are perturbed too.
  4. Report bootstrap CIs (resample contexts) and a permutation test against the random-neuron control. No ratios of two small, noisy numbers.
- **Outputs:** `results/track4/causal_neuron_verification.json`, `results/figures/track4_hard_autointerp_and_causality.png`.

---

## Priority 1b — Step B.0: Local Training Data (CPU, download-bound)

- `data/prepare_multidomain.py` now takes `--python-frac`, `--tokenizer` (reuse Track 2's) and `--val-from` (copy Track 2's val files). Prose keeps the 45:35 cosmopedia:fineweb ratio. Same sources and file splits as Track 2, so the val sets stay disjoint.
- **20%-Python:** `data/artifacts_local_py20/`, 14 × 75M = **1.05B tokens** (enough for Exp B and the Exp A extension).
- **0%-Python:** `data/artifacts_local_py0/`, 6 × 75M = **450M tokens** (headroom for comparisons at matched prose tokens).
- **Python repetition caveat:**
  - CodeSearchNet-Python has only 3 training parquet files (~440 MB), and the prep loops over them.
  - The log prints `[repeat] … starting pass N` whenever the Python source restarts.
  - Record how many passes the 360M and 1B budgets need. Repeated code makes copying easier, and this also applies to the original Track 2 run.

---

## Priority 2 — Exp B: Paired 24M Code-vs-Prose Causal Control (Local RTX 5060, ~5.6 h, `$0`)

### Scientific Motivation
Train a `20%`-Python and a `0%`-Python 24M model locally, with identical settings:
- single-node AdamW, `bf16` AMP, `bs=32`, `grad_accum=2` → `16,384` tok/step;
- the same 16k `tokenizer.json`;
- 360M tokens each.

This removes the DiLoCo-vs-AdamW, tokenizer and model-size confounders, and isolates the role of Python code in forming induction heads.

### Preregistered prediction (write before training)
- **Expected:** the 0%-Python arm **still forms induction heads**, because web text alone produces them in real LMs, but **later and/or weaker**. So the question is whether code *accelerates or strengthens* induction, not whether it is *necessary*.
- **Decision thresholds:**
  - "Python accelerates induction": the py20 arm reaches order gain ≥ 0.3 nats (on cosmopedia/fineweb) at least 30M tokens earlier than py0, in both seeds.
  - "Python strengthens induction": the gap in final order gain between arms exceeds the seed-to-seed spread.
  - Optional third arm: **50%-Python**, for a dose–response curve.

### Step B.1 — Fast Local GPU Trainer
1. Add a small dedicated script (`training/train_local_gpu.py`) supporting:
   - `torch.amp.autocast("cuda", dtype=torch.bfloat16)` + `TinyLM` + `AdamW` + `doc_masking=true`;
   - **a warmup-stable-decay (WSD) or constant LR schedule** in place of cosine. With WSD, both arms can be compared at any token count, and the py20 arm can **simply keep going** for Exp A with no LR re-warm confound. Use short decay phases, branched from saved checkpoints, for "final" numbers;
   - checkpoints every 30M tokens (`.safetensors` **plus optimizer state**);
   - clean resume.
2. **Data:** `data/artifacts_local_py20/` and `data/artifacts_local_py0/` (B.0). Evaluate both on the same `val_cosmopedia.bin`, `val_fineweb.bin` and `val_python.bin`.

### Step B.2 — Train 2 Seeds per Arm (~1.4 h each, sequential) & Analyse
1. Runs: `runs/local-24m-py20-s{42,43}/` and `runs/local-24m-py0-s{42,43}/`, 360M tokens each.
2. Run `scripts/eval_track2.py` + `scripts/track2_followups.py` on every checkpoint:
   - **Cosmopedia and FineWeb-Edu val loss at matched total tokens AND at matched prose tokens.** py0 sees 360M prose tokens, py20 only 288M; the 30M-token checkpoints make the matched comparison possible.
   - Natural-text order gain across Cosmopedia, FineWeb-Edu and Python, and the token count at which it emerges.
   - Random-token induction attention plus loss-based copy gain (`S ∈ {8, 16, 32, 64, 127}`, uniform & unigram).
   - Mean-ablate the top-3 induction heads vs 3 random heads in **every** run.
   - Bonus: `local-24m-py20` (single-node AdamW) vs `tinylm-25m-diloco` (8-worker DiLoCo) at 360M tokens, to see whether DiLoCo changes circuit formation. Note the remaining LR-schedule difference.
3. Figure: `results/figures/track2_python_ablation_comparison.png`, showing per-seed lines, not just means.

---

## Priority 3 — Exp A: Continue the 20%-Python Arm to ~1B Tokens (Local RTX 5060, ~2.5 h, `$0`)

### Action
1. **Continue `runs/local-24m-py20-s42/` from its 360M checkpoint** (same optimizer state, same WSD stable LR) for another **+640M tokens**, to ~1.0B. Save checkpoints every 60M tokens.
   - **Do not** resume the DiLoCo cloud checkpoint with AdamW. Its cosine schedule has finished, it has no optimizer state, and an LR re-warm would confound every change.
2. **Preregistered thresholds (write before running):**
   - **Random-token copying "breaks out":** uniform-id top-1 ≥ 0.05 at S=32, and loss-based copy gain ≥ 3 nats (from 0.004 / ~1.6 nats at 360M).
   - **Modularity spreads:** ≥ 0.5% of neurons with |d| > 1 in any of layers 5–8.
   - **Python becomes coherent:** **`ast.parse` success rate** on 100 sampled completions of fixed Python prompts (functions closed by a dedent), compared with the 360M checkpoint. Not judged by eye.
3. Figure: `results/figures/track2_extended_1b.png`.

---

## Priority 5 — Exp E: Hidden Progress on the TinyStories Plateau (Local, `$0`)

- **Data:** `checkpoints/developmental/` (baseline Track 1 model, 0 → 100M tokens). No download needed.
- **Question:** diagnostic accuracy is flat from 12M to 100M tokens while judged quality rises. What improves?
- **Measures per checkpoint:**
  - val loss split by token frequency band, by position in context, and by content vs function words;
  - linear probes for entity / speaker identity;
  - CKA between neighbouring checkpoints.
- Same method as the state-tracking analysis (`scripts/hidden_progress_analysis.py`, REPORT §3.4). That one found the plateau hides small loss progress and one precursor attention head, but no hidden running state.

---

## Final Synthesis & Pre-Jan-2 Audit Checklist

1. Update **`REPORT.md`**, **`BLOG.md`** (pure science, no hardware or budget details) and **`SESSION_STATE.md`**.
2. Run `.venv/bin/pytest -q` (confirm 100% pass, 0 warnings).
3. **Final Cloud Audit (before Jan 2):**
   - [ ] `maritime sandboxes list --json` shows **0 running/paused `tinylm-*` VMs** (`autosim-weather-big` untouched).
   - [ ] `maritime list` shows **no `tinylm-judge2` agent** (delete it after Exp D).
   - [ ] `ps aux | grep fleet_monitor` shows **0 leftover processes**.
   - [ ] Secret scan clean across all `*.md`, `scripts/`, `results/`.
   - [ ] Commit and push final updates to `main`.
