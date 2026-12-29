# Maritime TinyLM — Detailed Execution Plan for Remaining Work

*Prepared: 2026-12-28 | Repo: `/home/curious/Documents/hermes-projects/maritime-tiny-llm`*
*Local GPU available: NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM) via `.venv-gpu` (`torch==2.16.0+cu132`).*
*CPU / Maritime parity env: `.venv` (`torch==2.16.0+cpu`, `tokenizers==0.23.3`).*

---

## Global Rules & Methodological Guardrails

1. **Billing & Cloud Hygiene (Credits expire Jan 2):**
   - Remaining compute credits: `~$70.74` (`$29.26` of `$100.00` used; `blocked: false`).
   - Separate AI credit pool: `$50.00` (for Track 4 LLM-judge / auto-interpretability).
   - **Never touch** `autosim-weather-big` (`sbx-jfs36mxvksiyrg3r`).
   - **Never commit/print** `DILOCO_TOKEN`, `HF_TOKEN`, or `MARITIME_API_KEY`.
   - Keep `scripts/fleet_monitor.py --prefix tinylm-t2- --interval 900` alive until Track 2 finishes, then **kill all `tinylm-t2-*` VMs** and verify 0 running/paused project VMs before Jan 2.
   - **Do NOT start new paid cloud runs** unless explicitly approved by the user — run all Track 3 & evaluation/interpretability work locally on `.venv-gpu` (RTX 5060, **$0**).
2. **Mechanistic Rigor Rules (incorporating `results/followups/README.md`):**
   - **Always do position-specific activation patching** (separate `swapped_token` vs `final_token` vs `intermediate` positions) and **filter to exact same-length clean/corrupted pairs** — never interpret all-positions MLP0 patching as a circuit.
   - **Always distinguish random-token `[seg][seg]` induction vs natural-text repeated-segment induction** (measure both attention score AND order-dependent NLL reduction in nats, comparing `[seg][seg]` vs `[shuffled_seg][seg]`).
   - **Never claim "backup heads"** without running actual iterative / multi-head ablation (knocking out top-1, then measuring whether secondary heads increase their causal contribution).

---

## Workstream 1 — Track 3 Mechanistic Deep-Dive (Local RTX 5060, ~$0, ~10–15 min)

Run while Track 2 trains in the cloud.

### 1.1 State-Tracking Depth-vs-Hops Phase Boundary (`n_ops` & `n_layer` Sweep)
- **Hypothesis:** `track3_state_tracking.yaml` (`n_layer=4`, `n_ops=6`) hit a ~24% validation ceiling because 4 layers cannot compose 6 serial `SET/SWAP/INC` hops (TC⁰ depth barrier).
- **Experiment:** Write a small runner `scripts/run_track3_depth_sweep.py` (or temporary YAML configs) running on `.venv-gpu` (`--device cuda`, `total_steps=3000`, ~45s each):
  - Fix `n_layer=4`, sweep `n_ops ∈ {2, 3, 4, 6}`.
  - Fix `n_ops=6`, sweep `n_layer ∈ {4, 6, 8}`.
- **Expected deliverable:**
  - `results_track3/depth_sweep.json`
  - `results/figures/track3_depth_vs_hops.png` (2-panel: val accuracy vs `n_ops` at `4L`, and val accuracy vs `n_layer` at `6-op` chains).
- **Success check:** Confirm whether accuracy jumps sharply toward `~0.90–1.00` when `n_layer >= n_ops` (or quantify the exact transition slope).

### 1.2 Mod-97 Grokking Fourier Circuit & Phase-Transition Visualization
- **Inputs:** Already-saved checkpoints `checkpoints_track3/grokking_mod97/step_{000001,000200,000500,001000,002000,005000,010000}.safetensors`.
- **Experiment:** Write `scripts/analyze_track3_fourier.py` to:
  1. Compute full DFT power spectrum across frequencies `k = 1 .. 48` of `tok_emb.weight[:97]` at each checkpoint.
  2. Identify the exact winning key frequencies `k*` at `step_010000` and plot their individual energy growth vs `val_acc` across training steps.
  3. **Causal frequency ablation:** Zero out the top-5 DFT frequencies in `tok_emb.weight[:97]` (leaving the other 43 frequencies intact) and measure `val_acc` drop; conversely, keep *only* the top-5 frequencies and measure `val_acc` retention!
- **Expected deliverable:**
  - `results_track3/fourier_ablation.json`
  - `results/figures/track3_fourier_spectrum.png`

---

## Workstream 2 — Track 1 Clean-Up & Causal Follow-Ups (Local RTX 5060, ~$0, ~10 min)

### 2.1 Position-Specific Patching & Backup-Head Verification Across All 7 Track 1 Models
- **Goal:** Fix the all-positions MLP0 caveat in `scripts/analyze_track1_circuits.py` and test the "backup heads" hypothesis properly:
  1. Patch `mlp_post.{l}` at `final_token` ONLY vs `swapped_token` ONLY (on exact same-length pairs).
  2. Test **iterative head ablation** on the top entity-mover head (`L6H3` in `baseline-9m-s42`, `L7H6` in `t1-18m-modern`, `L8H0` in `t1-18m`): ablate top-1 head, then re-run head patching/ablation to check if a backup head actually takes over or if accuracy simply collapses.
  3. Extend the **natural-text repeated-segment induction probe** (order-dependent NLL reduction in nats, `[seg][seg]` vs `[shuffled_seg][seg]`) to `scripts/eval_track2.py` so Track 1 and Track 2 are compared on the *exact same* random-token AND natural-text metrics!
- **Expected deliverable:**
  - Updated `scripts/eval_track2.py` (with natural-text repeated-segment induction probe added alongside random-token `[seg][seg]`, plus unit test updated in `tests/test_eval_track2.py`).
  - `results/followups/backup_head_test.json`.

---

## Workstream 3 — Track 2 (`24M` 3-Domain DiLoCo) Monitoring, Download & Evaluation

### 3.1 Monitor Until `round_id == 55` (`done: true`)
Check status periodically:
```bash
curl -s -H "X-DiLoCo-Token: $(cat /tmp/diloco_token.txt)" \
  https://8080-sbx-qevxzhezibgdrhsy.h11.sb.mtm.sh/status
```
- Verify `scripts/fleet_monitor.py --prefix tinylm-t2- --interval 900` stays running.
- If any worker stalls or pauses unexpectedly, inspect its log and restart per `HANDOVER_TRACK2.md` §4 (coordinator holds state and resumes cleanly).

### 3.2 Download Deliverables & Terminate All Track 2 VMs Immediately After Completion
1. Tar & download from coordinator (`sbx-qevxzhezibgdrhsy`):
   - `checkpoints_25m/developmental/round_*_tokens_*.safetensors`
   - `results_25m/` + `coord.log`
   - Save to `runs/tinylm-25m-diloco/`.
2. Download validation data & tokenizer (if not already local in `data/artifacts_multidomain/`):
   - `data/artifacts_multidomain/{tokenizer.json,val_cosmopedia.bin,val_fineweb.bin,val_python.bin}` (small files, ~5–15 MB total).
3. **Verify local files are intact** (count all 12 developmental `.safetensors` files: `round_0000` through `round_0055`), then **terminate ALL 9 Track 2 VMs** (`tinylm-t2-coord` + `tinylm-t2-w00..w07`) and stop `fleet_monitor.py`.
4. Confirm via `maritime sandboxes list --json` that **0 `tinylm-*` VMs** remain running/paused.

### 3.3 Run Full Track 2 Evaluation & Interpretability on Local RTX 5060 GPU
```bash
PYTHONPATH=. .venv-gpu/bin/python scripts/eval_track2.py \
    --run-dir runs/tinylm-25m-diloco \
    --config configs/tinylm_25m_diloco.yaml \
    --data-dir data/artifacts_multidomain \
    --out-dir results/track2 \
    --device cuda \
    --val-batches 32 \
    --batch-size 16
```
- **Core scientific questions answered:**
  1. Per-domain scaling curves (`cosmopedia`, `fineweb`, `python`) across `0 → 360.4M` tokens.
  2. **The Decisive Induction Test:** Does 24M + 3-domain + Python code cross the random-token `[seg][seg]` induction phase transition (`MaxInduct >> 0.1`, `CopyAcc >> 0`) AND natural-text order-dependent copying, proving data diversity/code drives general induction heads?
  3. **Code-vs-Prose Modularity:** Which layers house Python-specialist vs Prose-specialist SwiGLU neurons (`|Cohen's d| > 1.0`) and how does attention entropy shift between Python code and prose?
  4. **3-Domain Generations:** Qualitative inspection of Python, Cosmopedia, and FineWeb completions.

---

## Workstream 4 — Track 4: LLM-Judge Story Grading & Auto-Interpretability (Uses Separate `$50` AI Credits)

*Optional — only run after Workstreams 1–3 or once Track 2 is downloaded.*
1. Generate 50 fixed-prompt TinyStories completions from each of the 7 Track 1 models (`baseline-9m-s42`, `t1-3m`, `t1-9m-s101`, `t1-9m-s202`, `t1-9m-modern`, `t1-18m`, `t1-18m-modern`) locally on `.venv-gpu` (~30s total).
2. Grade completions using an LLM judge (via Maritime's `$50` AI credit pool) on 4 axes: Grammar, Coherence, Entity Consistency, Creativity (1–5 rubric, blinded model IDs).
3. Run automated neuron labeling on the top 20 Python-specialist and top 20 Prose-specialist neurons from Track 2 (top-activating token contexts → LLM-generated feature explanation + holdout activation correlation).
4. Save to `results/track4/` + `results/figures/track4_llm_judge_scores.png`.

---

## Workstream 5 — Unified Research Report & Final Pre-Jan-2 Audit

### 5.1 Write `REPORT.md`
Synthesize all verified results into a single publication-grade report with embedded figures:
1. **Executive Summary & Headline Table** (all models across Baseline, Track 1, Track 2, Track 3).
2. **Track 1 — Scaling, Architecture (GPT-2 vs RoPE+SwiGLU), & Mechanistic Circuits:**
   - Loss & diagnostic scaling (`3M → 9M → 18M`, modern wins `-0.04` nats at both scales).
   - RoPE Stage-1 prev-token heads (`0.40–0.72` by 4M tokens) vs TinyStories random-token induction null (`CopyAcc = 0.000`) & gradual natural-text induction (`0.146` on `L5H0`).
   - Corrected entity-tracking circuit (position-specific patching: MLP0 = embedding, late entity-mover head = actual tracking circuit; plus backup-head test results).
3. **Track 2 — 24M 3-Domain DiLoCo (Cosmopedia + FineWeb-Edu + Python):**
   - Per-domain scaling, induction phase transition comparison vs Track 1, code-vs-prose modularity, sample generations.
4. **Track 3 — Synthetic Reasoning (Grokking vs Depth Barrier):**
   - Mod-97 grokking (`step ~1,000`), DFT spectrum & causal frequency ablation.
   - State-tracking depth-vs-hops phase boundary (`n_layer` vs `n_ops`).
5. **Track 4 — LLM-Judge & Auto-Interpretability** (if run).
6. **Methodology & Negative/Corrected Results Appendix** (explicitly documenting the MLP0 patching artefact and natural-vs-random induction distinction — great scientific rigor).

### 5.2 Final Audit Before Jan 2
- [ ] `.venv/bin/pytest -q` passes 100%.
- [ ] `maritime sandboxes list --json` shows **0 running/paused `tinylm-*` VMs** (and `autosim-weather-big` untouched).
- [ ] `maritime billing status --json` recorded in `SESSION_STATE.md`.
- [ ] `ps aux | grep fleet_monitor` shows 0 leftover monitor processes.
- [ ] No secrets (`DILOCO_TOKEN`, `HF_TOKEN`, `MARITIME_API_KEY`) anywhere in the repo.
