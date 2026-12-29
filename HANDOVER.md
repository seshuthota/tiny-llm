# Agent Handover: Run Maritime TinyLM v1 (100M Tokens + Interpretability)

This document contains everything another agent needs to launch, monitor, recover, and complete the **Maritime TinyLM v1** training run and post-training interpretability analysis without redoing setup or benchmarking.

---

## 1. Current State (Already Completed)

- **Local repository:** `/home/curious/Documents/hermes-projects/maritime-tiny-llm`
- **Maritime CLI:** Installed and authenticated (`curiousechoes27@gmail.com`, Growth plan).
- **Provisioned Maritime VM (ready to train):**
  - **Sandbox ID:** `sbx-746rbg5zlzjlmiyn`
  - **Name:** `maritime-tinylm-v1`
  - **Spec:** 16 vCPU (Intel Xeon @ 3.20 GHz, AVX2+FMA, no AVX-512/BF16), 32 GB RAM, 50 GB disk
  - **Rate:** `$0.176/hr` (billed per second, draws from Growth plan credit)
  - **Lifecycle:** `--idle 60m`, `--on-idle pause`, `--time-limit 24h` (expires `2026-12-28T11:54:02Z`; extend if needed via `maritime sandboxes extend sbx-746rbg5zlzjlmiyn --time-limit 12h`)
  - **Spend so far:** `~$0.07`
- **DO NOT TOUCH** other running sandboxes on this account (`tiny-mech-discovery`, `autosim-weather-big`).
- **Pre-installed on VM (`~/maritime-tiny-llm`):**
  - Python 3.12 virtualenv `.venv` with CPU PyTorch 2.16.0, `tokenizers==0.23.3`, `safetensors`, `datasets`, `huggingface_hub`, `matplotlib`, `pytest` (all 6 unit tests pass).
  - `data/artifacts/tokenizer.json` — custom 10,000-token Byte-level BPE trained on 200k shuffled TinyStories (`seed=42`, `<|endoftext|>` = ID `0`).
  - `data/artifacts/train.bin` — **100,000,000 tokens** (`uint16` memmap, 458,782 stories, 191 MB).
  - `data/artifacts/val.bin` — **1,000,000 tokens** (`uint16` memmap, 5,100 stories, 2.0 MB).
  - `evaluation/diagnostics_data.json` — **200/200 validated single-token** narrative-completion clean/corrupted pairs across 4 categories (entity tracking, pronoun resolution, causal continuation, narrative consistency).
  - Verified with a 5-step end-to-end DDP smoke test (`val_loss=9.2449` → `train_loss=8.9535`, `5,183 tok/s`), then cleaned (`checkpoints/` and `results/` removed) so training starts cleanly at step 0.

---

## 2. Critical Performance & Safety Rules

1. **MUST use `OMP_WAIT_POLICY=PASSIVE` + `--ddp-ranks 4 --threads 3`:**
   - Benchmark-proven peak on this VM: **~5,200–5,476 tok/s** (`micro_bs=16/rank`, `world_size=4`, `grad_accum=1`, effective batch = `64 × 256 = 16,384` tokens/update).
   - **DO NOT** run single-process `--threads 16` (hits OpenMP contention cliff: **391 tok/s**, 14× slower!).
   - **DO NOT** enable `bf16` (this Xeon has no AVX-512/AMX BF16; software emulation drops to **62 tok/s**!).
   - **DO NOT** disable `doc_masking` (costs only 1.5% and keeps attention heads clean across `<|endoftext|>`).
2. **Maritime Idle Timer Gotcha:**
   - This VM pauses after **60 minutes of idle**. Background processes (`nohup ... &`) do **NOT** count as activity on Maritime!
   - **Fix:** Poll the VM every **15–20 minutes** with `maritime sandbox exec sbx-746rbg5zlzjlmiyn -- tail -n 10 ~/maritime-tiny-llm/train.log` (each `exec` resets the idle timer), OR run a local keepalive loop while monitoring.
   - If the VM ever pauses mid-run, any `maritime sandbox exec` resumes it automatically, and re-running `training.train` auto-resumes from the latest `checkpoints/resume/step_*.pt`.
3. **Never print or commit `HF_TOKEN` or `MARITIME_API_KEY`.**

---

## 3. Step-by-Step Execution Instructions

### Step 1 — Verify Sandbox Is Awake & Clean
```bash
maritime sandbox exec sbx-746rbg5zlzjlmiyn -- bash -c '
cd ~/maritime-tiny-llm
ls -lh data/artifacts/ evaluation/diagnostics_data.json
ls -la checkpoints/ results/ 2>/dev/null || echo "Clean start confirmed"
'
```
*(If the VM expired past `2026-12-28T11:54:02Z`, recreate an `xlarge` 16 vCPU / 32 GB / 50 GB disk VM, upload the local repo, install `.venv` with `tokenizers>=0.19,<1.0`, and re-run `data.tokenizer`, `data.prepare`, and `evaluation.build_diagnostics` — takes ~2 minutes total.)*

### Step 2 — Launch the Full 100M-Token Training Run (6,103 steps)

Optional: if the user provides `HF_REPO_ID` and `HF_TOKEN`, export them before launching so every developmental `.safetensors` milestone and 500-step resume checkpoint auto-syncs to Hugging Face Hub.

```bash
maritime sandbox exec sbx-746rbg5zlzjlmiyn --background -- bash -c '
cd ~/maritime-tiny-llm
export OMP_WAIT_POLICY=PASSIVE
# Optional HF Hub backup:
# export HF_REPO_ID="username/maritime-tinylm-v1"
# export HF_TOKEN="hf_..."
nohup .venv/bin/python -u -m training.train \
  --config configs/tinylm_9m.yaml \
  --ddp-ranks 4 \
  --threads 3 \
  > train.log 2>&1 &
echo "Launched PID=$!"
'
```

### Step 3 — Monitor & Keep VM Awake (~5.5 hours total)

Check progress every **15–20 minutes** (this also resets the 60-minute idle timer):
```bash
maritime sandbox exec sbx-746rbg5zlzjlmiyn -- bash -c '
cd ~/maritime-tiny-llm
pgrep -af "training.train" || echo "TRAINING PROCESS NOT RUNNING"
tail -n 15 train.log
ls -lh checkpoints/developmental/ 2>/dev/null | tail -n 10
'
```

**Expected health checks:**
- **Step 0 (`0M`):** `val_loss ≈ 9.24` (`ln(10000) ≈ 9.21`), saves `checkpoints/developmental/tokens_0000000000.safetensors`.
- **Throughput:** Steady **~5,100 – 5,500 tok/s** (~3.0–3.2 s/step).
- **Early loss drop:** Should drop below `~5.0` by ~2–4M tokens and below `~2.5–3.0` by ~25M tokens.
- **50M Milestone (step 3,052, ~2.8 hours):** Check `val_loss` and optionally generate a quick sample story from `tokens_0050003968.safetensors` to confirm coherent TinyStories English.
- **100M Completion (step 6,103, ~5.5 hours):** All **16 developmental `.safetensors` checkpoints** (`0, 0.5M, 1M, 2M, 4M, 6M, 8M, 12M, 16M, 25M, 35M, 50M, 65M, 80M, 90M, 100M`) saved (~560 MB total), plus final resume checkpoint `step_0006103.pt` and `results/metrics.jsonl`.

**If interrupted or crashed:**
Simply re-run the exact Step 2 launch command. `training/train.py` automatically detects the latest `checkpoints/resume/step_*.pt`, restores model + optimizer + RNG state, and resumes cleanly without overwriting earlier developmental checkpoints.

---

## 4. Step 4 — Post-Training Interpretability Suite (~15–25 min on VM)

Once step 6,103 finishes, run the developmental & causal interpretability pipeline on the VM (using `interpretability/circuit_probes.py`, `interpretability/interventions.py`, `evaluation/diagnostics.py`, and `evaluation/diagnostics_data.json`):

1. **Developmental trajectory across all 16 checkpoints (`results/developmental_eval.jsonl`):**
   - Validation loss & perplexity on `val.bin`
   - 200-pair diagnostic accuracy & mean `logit_diff` broken down by the 4 categories (`entity_tracking`, `pronoun_resolution`, `causal_continuation`, `narrative_consistency`)
   - Previous-token head scores (`compute_prev_token_scores`) — `(8, 8)` matrix per checkpoint
   - Induction head scores (`compute_induction_scores`) — `(8, 8)` matrix per checkpoint
   - Logit lens curves (`logit_lens_diffs`) across layers `0..7`
   - Fixed-prompt story generations (e.g., `"Once upon a time, there was a little fox who lived in a forest"`) across checkpoints `0M, 5M/6M, 25M, 50M, 100M`
2. **Deep analyses on the final 100M checkpoint:**
   - **Experiment A (Neuron Atlas):** Scan `val.bin` to find top-activating contexts per MLP neuron (`mlp_post[l]`, 8 × 1,024 neurons) + dead-neuron audit.
   - **Experiment B (Attention Taxonomy):** Plot emergence curves of top induction, previous-token, and entity/pronoun heads alongside validation loss and diagnostic accuracy.
   - **Experiment C (Causal Interventions):** Run `activation_patching_head_grid` on the clean/corrupted pairs from `evaluation/diagnostics_data.json` to generate 8×8 head-importance heatmaps, plus targeted zero/mean ablations (`ablate_attention_head`) on the top causal heads.
3. **Save plots** to `results/figures/` (loss curve, diagnostic emergence, induction/prev-token trajectories, 8×8 patching heatmaps).

---

## 5. Step 5 — Download Deliverables & Clean Up VM

Before killing the VM, pull all deliverables back to the local repo (`/home/curious/Documents/hermes-projects/maritime-tiny-llm/`) or upload them to Hugging Face Hub:
- `data/artifacts/tokenizer.json` and `data/artifacts/meta.json`
- `checkpoints/developmental/*.safetensors` and `*.json` (~560 MB total)
- `results/metrics.jsonl`, `results/developmental_eval.jsonl`, `results/generations/`, `results/figures/`
- `evaluation/diagnostics_data.json`

Then **terminate the VM** so it stops billing:
```bash
maritime sandboxes kill sbx-746rbg5zlzjlmiyn
```

---

## 6. Budget & Timeline Summary

| Phase | Duration | Cost (@ $0.176/hr) |
| :--- | :--- | :--- |
| Setup, benchmark, 10k BPE, 100M memmap (Done) | ~22 min | `$0.066` (spent) |
| 50M-token milestone (3,052 steps) | ~2.7 – 2.9 hr | `~$0.48 – $0.51` |
| Full 100M-token training run (6,103 steps) | ~5.4 – 5.8 hr | `~$0.95 – $1.02` |
| Phase 3 interpretability & plots | ~15 – 25 min | `~$0.05 – $0.07` |
| **Total Remaining** | **~6.0 hours** | **`~$1.00 – $1.10`** |
