# Track 4: LLM-judge story grading and neuron auto-interpretability

**Judge:** `gpt-6.3-astra` (OpenAI's newest generally available model as of 2026-12-29, per public trackers; the newer GPT-Ada is partner-only) through Maritime's OpenAI-compatible LLM gateway, paid from the account's Maritime AI (LLM) usage. Each request is stateless, sent from inside a temporary Maritime agent VM where the gateway key lives (`maritime exec` + `curl /responses`). The response's `model` field is checked on every call. The agent (`tinylm-judge`) was deleted afterwards.
**Total LLM cost: $2.21** (includes ~$0.40 of setup and tests). Scripts: `scripts/track4_prepare.py` (local, $0), `scripts/track4_extra.py`, `scripts/track4_judge.py`, `scripts/track4_analyze.py`. Raw replies: `raw/` (cached, one file per call).

A first attempt via the Codex agent template ran on its default `gpt-5.5`; those 10 batches are kept in `raw_gpt-5.5_partial/` and are **not** used.

## 1. Story grading (500 stories + 100 calibration)

- 50 fixed TinyStories-style prompts (`track4_prepare.py`), one completion each (nucleus p=0.9, T=0.8, ≤150 new tokens, stop at end-of-text). Models: the 7 Track 1 final checkpoints plus baseline-9m at 4M / 12M / 50M tokens. The 9M/3M runs use their last downloaded checkpoint (90M tokens; baseline 100M); the 18M runs use 125M.
- Blinded: random story ids, shuffled across models, 10 stories per request. Judge scores grammar, coherence, consistency, creativity, 1–5 each. Truncated endings are not penalised.
- Calibration (`extra_*`): 50 real TinyStories validation stories cut to the same length (ceiling), and 50 model stories re-graded in different batches (test-retest).

| Model | Grammar | Coherence | Consistency | Creativity | **Overall** (95% CI) | Val loss | Diag acc |
|---|---|---|---|---|---|---|---|
| baseline-9m @ 4M | 1.20 | 1.00 | 1.10 | 1.10 | 1.10 | 3.39 | 0.585 |
| baseline-9m @ 12M | 3.00 | 1.62 | 2.00 | 1.70 | 2.08 | 2.48 | 0.84 |
| baseline-9m @ 50M | 3.88 | 2.48 | 2.92 | 2.00 | 2.82 | 1.86 | 0.845 |
| baseline-9m-s42 (100M) | 4.34 | 2.50 | 3.00 | 2.22 | 3.02 (2.86–3.17) | 1.689 | 0.86 |
| t1-9m-s101 | 4.32 | 2.62 | 2.88 | 2.24 | 3.02 (2.87–3.17) | 1.695 | 0.81 |
| t1-9m-s202 | 4.24 | 2.62 | 3.00 | 2.00 | 2.96 (2.79–3.15) | 1.699 | 0.93 |
| t1-3m | 4.06 | 2.38 | 2.74 | 2.02 | 2.80 (2.67–2.92) | 1.790 | 0.885 |
| t1-18m | 4.32 | 2.84 | 3.32 | 2.38 | 3.21 (3.02–3.40) | 1.561 | 0.94 |
| t1-9m-modern | 4.28 | 2.58 | 3.04 | 2.22 | 3.03 (2.91–3.17) | 1.653 | 0.95 |
| t1-18m-modern | **4.58** | **3.14** | **3.56** | **2.40** | **3.42** (3.26–3.58) | 1.523 | 0.975 |
| *Real TinyStories (reference)* | 4.82 | 4.44 | 4.94 | 3.30 | 4.38 | — | — |

Paired by prompt (sign-flip permutation test on overall score, n = 50):
- 18m-modern vs baseline: +0.41, p = 0.001. Baseline vs 3m: +0.22, p = 0.016.
- 18m vs baseline: +0.20, p = 0.08. 18m-modern vs 18m: +0.21, p = 0.09. 9m-modern vs baseline: +0.02, p = 0.91.
- Baseline 100M vs 12M: +0.94; 12M vs 4M: +0.98 (both p < 0.001).

Findings:
- **Quality keeps improving after the diagnostics plateau.** Diagnostic accuracy is flat from 12M to 100M tokens (0.84 → 0.86), but judged quality rises from 2.08 to 3.02, mostly grammar and consistency. The 200 diagnostic pairs miss most of what the extra training buys.
- **Judged quality follows validation loss, not diagnostic accuracy.** Across the 7 final models, the overall score is perfectly rank-correlated with val loss (Spearman −1.0, with the two tied 9M seeds), against 0.68 for diagnostic accuracy. The seed differences in entity-tracking accuracy (0.60–0.80) do not show up in judged consistency (2.88–3.00).
- **Architecture vs scale:** at 9M the modern blocks give no judged gain (+0.02), even though loss is 0.04 lower. At 18M the modern model is the clear best, though the gap to 18m (+0.21) is not significant with 50 prompts.
- Coherence (2.4–3.1) and creativity (2.0–2.4) are far below the real stories (4.4 / 3.3). Grammar (4.1–4.6) is close to them (4.8).
- **Judge reliability:** re-grading 50 stories in different batches gives 78–90% identical scores per axis, 100% within ±1, overall Pearson r = 0.95 (mean |Δ| 0.17).

## 2. Neuron auto-interpretability (Track 2, 24M)

- The 20 most Python-preferring and 20 most prose-preferring MLP neurons (Cohen's d on separate data), 36 of them in the last layer.
- **Explain:** the judge sees the 15 top-activating snippets (split B), with the firing token marked, and writes a ≤ 15-word explanation.
- **Score:** in a separate request, given only the explanation, it must pick the 5 top-activating snippets out of 10 held-out snippets (split C; the other 5 are random tokens from the same pool). Chance is 0.50.

| | Detection accuracy | Neurons with acc ≥ 0.8 |
|---|---|---|
| All 40 | **0.87** | 85% |
| Python-preferring | 0.82 | |
| Prose-preferring | 0.92 | |

- Most explanations are specific and transfer to held-out text: for example "commas separating arguments in Python function calls" (L9N803, 1.00), "underscores in snake_case names" (L9N367, 0.80), "'and' linking bounds in 'between X and Y'" (L5N977, 1.00), "conversational prompts inviting readers to imagine scenarios" (L9N869, 1.00).
- "Python-specialist" here means fires *more on code on average*. Several prose-preferring neurons are explained as code-related tokens (L9N113, L9N295, L9N379), so the domain split is a tendency, not a clean partition.
- Caveat: the random half of the held-out set is easy to reject (random positions), so 0.87 is an upper-bound-style score. A harder test would use near-miss snippets.
