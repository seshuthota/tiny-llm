# Maritime TinyLM — Live Session State & Handoff Snapshot

*Last updated: 2026-12-30 (local repo: `/home/curious/Documents/hermes-projects/maritime-tiny-llm`)*

---

## 1. Billing & Credit Status
- **Account:** Maritime (`growth` plan, `canceling`, credits expire **Jan 2**).
- **Compute Credits (2026-12-30 live read):** **`$48.80` used of `$100.00`** (`~ $51.20` remaining); confirmed **`blocked: false`** past `$20` (`capCents: 2000` is unused trial field only).
- **Local GPU:** **NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM)** available via `.venv-gpu` (`torch==2.16.0+cu132`, CUDA 13.2) — `.venv` remains untouched (`torch==2.16.0+cpu`, `tokenizers==0.23.3`) for Maritime CPU parity.
- **AI Credits:** Separate **$50.00** pool. Used so far: $2.21 (Track 4) + $6.19 (extension D.1 + D.2) ≈ **$8.40**.
- **Mandatory rules:** Always tell the user cost before starting new paid cloud runs; never touch unrelated `autosim-weather-big`; always use `OMP_WAIT_POLICY=PASSIVE` + `--ddp-ranks 4 --threads 3` (fp32, `doc_masking=true`); keep Maritime VMs awake via `scripts/fleet_monitor.py` (60-min idle timer); never commit/print `DILOCO_TOKEN`, `HF_TOKEN`, or `MARITIME_API_KEY`; kill all VMs before Jan 2.

---

## 2. Program Status Across All Tracks

### Run 1 — Baseline 9M (`maritime-tinylm-v1`) — **100% DONE & KILLED**
- **Config:** `configs/tinylm_9m.yaml` (`8.94M` params, 8L/256d/8H GPT-2, 100M TinyStories tokens, seed 42).
- **Results (all local & verified):**
  - Final `val_loss = 1.6893`, `val_perplexity = 5.42`.
  - 16 developmental checkpoints in `checkpoints/developmental/` (`0M → 100M`).
  - Full Phase 3 interpretability in `results/` (`developmental_eval.jsonl`, `activation_patching.json`, `ablations.json`, `attention_taxonomy.json`, `neuron_atlas.json`, `generations/`, 7 PNG figures in `results/figures/`).
  - Final 200-pair diagnostic accuracy: **`0.86` overall** (`entity_tracking 0.60`, `pronoun_resolution 1.00`, `causal_continuation 0.94`, `narrative_consistency 0.90`).
  - **Key scientific findings:**
    1. **MLP Layer 0** restores `0.893` of clean-vs-corrupted logit diff; attention heads (`L5H1 +0.173`, `L6H3 +0.145`, `L0H7 +0.142`) show redundancy/backup behavior on single-head ablation.
    2. **Synthetic `[seg][seg]` induction probe** (`results/synthetic_induction_probe.json`, `results/figures/synthetic_induction_phase_transition.png`): **`MaxInduct = 0.0266` (`L5H0`), `CopyAcc = 0.0000`** across all 16 checkpoints — 100M tokens of TinyStories with learned pos emb **never forms general random-token induction heads**!
  - **⚠️ CORRECTIONS (2026-12-28 follow-ups — details in `results/followups/README.md`):**
    1. *Finding 1 is an artefact.* MLP0 restores 0.94 when patched **only at the swapped token**, but only 0.11 at the final position. It acts as an extended embedding, not a circuit. Phase 3's all-positions patch also misaligns 35/200 pairs whose clean and corrupted prompts have different token lengths. Corrected story: entity (colour) information reaches the final position only in the **last 1–2 layers via one head** (L6H3 / L7H6 / L7H0 across seeds 42/101/202), which explains the entity-tracking failure. Pronoun information moves during layers 3–6. Same layout across seeds, different heads. "Backup heads" remains untested.
    2. *Finding 2 is too strong.* On **natural** repeated text, L5H0 reaches 0.146 induction attention (above the 0.12 threshold), and order-dependent copying gives about 0.17 nats. Both grow **gradually** from 12M to 65M tokens, with no phase transition. Random-token copying stays at 0 in all 7 Track 1 models. 18m-modern gets random-token induction *attention* of 0.11 but copy accuracy 0.000. RoPE at 9m reduces order-dependent copying (0.06).

### Run 2 — Track 1: 6-Model Scaling & Modern-Arch Sweep (`tinylm-t1-*`) — **100% DONE, KILLED & ANALYZED**
- All 6 VMs finished, downloaded to `runs/`, and killed (`0` Track 1 VMs running).
- **Full 7-model comparison (`scripts/compare_track1.py` → `results/track1_comparison.json`, `results/figures/track1_comparison.png`):**
  - `baseline-9m-s42` (`8.94M`): `val_loss = 1.6893`, `diag = 0.86`, `entity = 0.60`, `MaxInduct = 0.024 (L5H0)`, `CopyAcc = 0.0000`.
  - `t1-3m` (`4.64M`): `val_loss = 1.7900`, `diag = 0.89`, `entity = 0.78`, `MaxInduct = 0.030 (L4H1)`, `CopyAcc = 0.0000`.
  - `t1-9m-s101` (`8.94M`): `val_loss = 1.6948`, `diag = 0.81`, `entity = 0.62`, `MaxInduct = 0.022 (L6H2)`, `CopyAcc = 0.0000`.
  - `t1-9m-s202` (`8.94M`): `val_loss = 1.6989`, `diag = 0.93`, `entity = 0.80`, `MaxInduct = 0.023 (L7H0)`, `CopyAcc = 0.0005`.
  - `t1-9m-modern` (`8.99M`, RoPE+SwiGLU+RMSNorm): `val_loss = 1.6526`, `diag = 0.95`, `entity = 0.84`, `MaxInduct = 0.021 (L3H2)`, `CopyAcc = 0.0005`.
  - `t1-18m` (`15.61M`, GPT-2): `val_loss = 1.5605`, `diag = 0.94`, `entity = 0.84`, `MaxInduct = 0.020 (L6H1)`, `CopyAcc = 0.0000`.
  - `t1-18m-modern` (`15.90M`, RoPE+SwiGLU+RMSNorm): `val_loss = 1.5229`, `diag = 0.97`, `entity = 0.90`, `MaxInduct = 0.066 (L6H3)`, `CopyAcc = 0.0000`.
- **Deep-dive developmental & causal circuit analysis (`scripts/analyze_track1_circuits.py` → `results/track1_circuits.json`, `results/figures/track1_developmental_curves.png`, `results/figures/track1_circuit_comparison.png`):**
  1. **RoPE unlocks Stage-1 Previous-Token Heads (`0.40–0.72`) within 2M–4M tokens**, whereas GPT-2 learned pos emb stays at `0.05–0.12` (`t1-18m-modern L4H7 = 0.716`, `t1-9m-modern L4H4 = 0.398` vs `baseline-9m L2H7 = 0.068`, `t1-18m L3H7 = 0.053`).
  2. **Stage-2 Induction-Head Null Result:** Even with a `0.716` prev-token head, TinyStories lacks the distributional pressure to trigger general copy/induction heads (`CopyAcc = 0.0000`).
  3. **Entity-tracking causal circuits:** All 4 models rely on **MLP Layer 0** (`+0.77` to `+0.99` restoration) + a dominant late entity-mover head (`L6H3 +0.65`, `L8H0 +0.64`, `L7H6 +0.50`, or distributed `L7H2 +0.28 / L0H7 +0.25`).
  - **⚠️ Caveat on items 2–3 (see `results/followups/README.md`):**
    - *Item 3, MLP0:* `analyze_track1_circuits.py` (lines 184–189) replaces `mlp_post.0` at **every position**. That hands the swapped colour token back to the model, so it measures embedding restoration, not tracking. Position-specific patching gives MLP0 **0.83–0.95 at the swapped token and only 0.07–0.11 at the final position**. The late entity-mover head is the real finding: it carries the colour to the final position only in the last 1–2 layers.
    - *Item 2, induction:* the null result holds for **random tokens only**. On natural repeated text, baseline L5H0 reaches 0.146 induction attention and order-dependent copying gives ~0.15–0.18 nats in GPT-2-style models. Both grow gradually from 12M to 65M tokens, with no phase transition. Note that 9m-modern, despite its strong prev-token head, shows the *least* order-dependent copying (0.06).

### Run 3 — Track 2: Flagship 24M 3-Domain DiLoCo (`tinylm-t2-*`) — **100% DONE, KILLED & EVALUATED**
- **Training:** finished all **55/55 outer rounds = 360.45M tokens** in 13.6 h (final avg worker loss 3.765). Deliverables are downloaded to `runs/tinylm-25m-diloco/` (`checkpoints_25m/developmental/` 12 checkpoints, `results_25m/diloco_metrics.jsonl`, `coord.log`, `deliverables.tar.gz`; all gitignored).
- **VMs:** confirmed gone on 2026-12-29: `maritime sandboxes list --json` returns **0 sandboxes** on the account (an earlier attempt that day timed out while Maritime was unreachable).
- **Evaluation:** `scripts/eval_track2.py` has run → `results/track2/track2_eval.json`, `eval.log`, 4 figures. Write-up: `REPORT.md` §4 and the site (https://seshuthota.github.io/tiny-llm/#track2).
  - Val loss at 360M: cosmopedia 3.25 / fineweb-edu 4.40 / Python 3.63 (16k BPE; not comparable with Track 1).
  - Natural-text order gain: **0.44 / 0.71 / 1.02 nats**, 3–6× Track 1's 0.14–0.18, and still rising. It grows gradually from about 130M tokens.
  - Random-token induction attention reaches **0.277 (L8H2)**, against at most 0.11 in Track 1. The top prev-token head is at 0.83. But random-token **copy accuracy is only 0.004**, so there is still no working general induction.
  - Code-vs-prose neurons (|d| > 1) appear only in L9 (1.2% Python / 0.4% prose); other layers are about 0%.
  - Generations have the shape of each domain but are incoherent.

### Track 3 — Synthetic Reasoning & Grokking — **100% DONE LOCALLY ON RTX 5060 ($0 CLOUD COST)**
- **Track 3A — Modular Addition mod-97 (`results_track3/grokking_mod97/metrics.jsonl`, `checkpoints_track3/grokking_mod97/`):**
  - Textbook grokking phase transition: memorizes at step 200 (`tr_acc=1.000`, `va_acc=0.268`), **groks at step 1,000–1,200** (`va_acc = 0.998 → 1.000`) as top-5 DFT embedding energy jumps `0.118 → 0.407 → 0.695` peak!
- **Track 3B — 6-Op Symbolic State Tracking (`results_track3/state_tracking/metrics.jsonl`, `checkpoints_track3/state_tracking/`):**
  - 4-layer RoPE+SwiGLU hits a **~24% validation ceiling** (vs `6.25%` chance) and overfits (`tr_acc = 0.414`, `va_acc = 0.198`), cleanly demonstrating the serial depth barrier (`n_ops=6 > n_layer=4`) without scratchpad tokens.
  - **⚠️ Caveat (2026-12-29, `results_track3/README.md`, `results_track3/depth_sweep.json`):** the depth-barrier reading is **refuted** by the depth sweep (2 seeds per configuration).
    - At 6 ops, **2/4/6/8 layers all reach 0.19–0.22 validation accuracy**, so even n_layer ≥ n_ops fails.
    - The model also fails **depth-0** questions (answer = the variable's initial value, nothing to compose): 0.15–0.20, versus 1.00 with 2–4 ops.
    - Training 3× longer memorises: train 0.94, validation 0.15.
    - This points to a data/optimisation failure (50k fixed samples), not a depth limit.
    - With 2–4 ops, accuracy falls with each extra dependency hop (3 ops: 1.00 / 0.87 / 0.48 / 0.20).
    - **Fresh-data control** (`results_track3/fresh_data_s{42,43}.json`, 12k steps; `fresh_data_30k_s{42,43}.json`, 30k steps): with a new batch every step, 4 layers / 6 ops **solves the task in both seeds** (validation 0.997 / 0.995 at 30k, depths 0–4 ≥ 0.96). There is a seed-dependent ~0.25 plateau first, with escape at about step 7k (s43) and 13k (s42); then hops are learned in depth order. So the failure was memorisation plus a plateau, not depth.
- **Figure:** `results/figures/track3_grokking_and_state_tracking.png` (generated via `scripts/plot_track3.py`).
- **Tests:** `.venv/bin/pytest -q` → **14 passed** (2026-12-29).

---

### Extension (EXTENSION_PLAN.md) — **DONE 2026-12-30** (REPORT.md §2.6, §5.3–5.5, §6)
- **D.1 second judge** (`gpt-5.5`, `results/track4/judge2_summary.json`): agrees per story (r = 0.94), confirms the climb after 12M; ranks final models at ρ = −0.86 (judge 1: −1.0).
- **D.2 hard distractors, 160 neurons** (`gpt-6.3-astra`, `results/track4/hard/summary.json`): 0.85 with random distractors, 0.68 with same-token distractors, 0.59 for a wrong-explanation control.
- **D.3 causal check** (`results/track4/causal_neuron_verification.json`): 20/20 best-explained neurons beat all same-layer controls on their promoted tokens (median 0.25 vs 0.0003 nats).
- **Exp E** (`results/followups/tinystories_hidden_progress.json`): plateau gains are broad; name re-mention loss 3.72 → 1.59; CKA ≥ 0.98 after 16M.
- **Exp B, local GPU** (`training/train_local_gpu.py`, `results/extension/summary.json`): 20% vs 0% Python, 2 seeds each, 360M tokens. Both preregistered tests negative: Python neither accelerates nor strengthens prose induction. AdamW reaches 0.3 nats of order gain ≈6× sooner than Track 2 DiLoCo.
- **Exp A:** py20-s42 continued to 1B. Order gain keeps rising (prose 1.30 → 1.85); random copying passes its bar (already at 360M); modularity and `ast.parse` don't improve.
- Checkpoints in `runs/local-24m-*` (gitignored); data in `data/artifacts_local_py{20,0}/` (gitignored).

### Circuit dynamics (CIRCUIT_DYNAMICS_PLAN.md) — **DONE 2026-12-30** (REPORT.md §7, BLOG §6, site §12)
- E1 batch size (local GPU): AdamW at 131k tok/step needs 3.5× the tokens, 0.44× the steps → ≈67% of the 6× DiLoCo gap ("partial").
- E2 residual (Modal, 3× L40S, ≈$3 of Modal credits, $0 billed): DiLoCo outer optimisation ≈27%; schedule minor; one-GPU simulator (`training/sim_diloco.py`) within 6% of the CPU run. Modal volume `tinylm-e2` deleted; no Modal apps running.
- E3 repetition (local): 20% Python adds +22% induction-predictable tokens (no effect); 3.7× repetition → onset 49% earlier.
- E4 precursor (local, 8 seeds): layer-0 head first in 8/8, ρ = 0.86.
- Open (not started): second seeds for E1–E3 arms; a learning-rate-tuned big-batch AdamW arm; E3 with repetition at Python-like distances (~27 tokens) instead of splices; steering experiments (use batch size / repetition deliberately to move circuit formation).

## 3. Exact Next Steps When Resuming
1. ~~Confirm all Track 2 VMs are killed~~ **Done 2026-12-29: 0 sandboxes on the account.** Start no new paid cloud runs without the user's approval.
2. **Track 4 done 2026-12-29** (`results/track4/README.md`, REPORT.md §5): `gpt-6.3-astra` via Maritime LLM gateway (stateless calls from a temporary agent VM, agent `tinylm-judge` deleted afterwards), **$2.21 LLM cost**. 500 blinded stories: judged quality rises 2.08 → 3.02 from 12M to 100M tokens while diagnostics are flat; it ranks models exactly by val loss; 18m-modern best (3.42 of 5; real TinyStories 4.38); test-retest r = 0.95. Neuron auto-interp: 40 Track 2 neurons, held-out detection accuracy 0.87.
3. ~~Optional $0 follow-ups~~ **Done 2026-12-29:** 30k-step fresh-data runs (both seeds solve it, see above); Track 2 head ablation and random-copy sweep (`scripts/track2_followups.py` → `results/track2/followups.json`: top 3 induction heads L8H2/L9H4/L9H5 carry 70–81% of order gain and 88% of random-token copy gain); random-token copying by loss for all models (`scripts/random_copy_all_models.py` → `results/followups/random_copy_by_loss.json`: weak but nonzero in every model, a correction of the "copy acc 0.000" claim). Written up in REPORT.md §2.5, §3.3, §4.5.
4. **Final audit before Jan 2:** 0 running/paused project VMs; no secrets in the repo (git: https://github.com/seshuthota/tiny-llm, public).
