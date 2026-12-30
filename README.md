# Tiny LM: small language models, and how their circuits form

We train small transformers (3M–24M parameters) from random weights, save snapshots throughout training, and look
inside them: which circuits form, when, and what decides that. Every claim links to a result file in this repo, and
earlier claims that didn't survive a control are kept, corrected, in the record.

- **Site with interactive charts and explainer videos:** <https://seshuthota.github.io/tiny-llm/>
- **Full report with every number and its source:** [`REPORT.md`](REPORT.md)
- **The story, including our mistakes:** [`BLOG.md`](BLOG.md)
- **Latest preregistered experiments:** [`CIRCUIT_DYNAMICS_PLAN.md`](CIRCUIT_DYNAMICS_PLAN.md)
- **All model weights (1,256 checkpoints, safetensors):** <https://huggingface.co/CuriousDragon/tiny-llm-checkpoints>

## What's in it

| Part | What we did | Main result |
|---|---|---|
| Track 1 | 7 TinyStories models (3M–18M; GPT-2 vs RoPE+SwiGLU+RMSNorm; 3 seeds), 15–16 snapshots each, CPU-trained | Behaviour plateaus at ~12M tokens while loss keeps falling; entity tracking fails because one late head carries the information too late; no backup heads |
| Track 2 | 24M model on web text + Python, DiLoCo across 8 CPU VMs, 360M tokens | Order-dependent copying 3–6× stronger than TinyStories, carried by 3 late heads (70–81%) |
| Track 3 | Mod-97 grokking; 6-op state tracking | Sparse 8-frequency Fourier circuit, causally verified; the "depth barrier" was memorisation plus a long plateau |
| Track 4 | LLM judge on 500 blinded stories; neuron auto-interpretability | Story quality keeps rising through the diagnostic plateau; neuron explanations are weaker than the headline score |
| Extension | Track 2 model on one GPU, 20% vs 0% Python, then to 1B tokens | Python neither speeds up nor strengthens induction; training method matters ~6× |
| Circuit dynamics | 4 preregistered experiments on what sets *when* a circuit forms | See below |

### Latest: what sets when a circuit forms (REPORT §7)

- **The 6× AdamW/DiLoCo gap is mostly batch size.** DiLoCo used 8× more tokens per sequential step. AdamW at that
  batch needs 3.5× the tokens (but 0.44× the steps), about two-thirds of the gap. Most of the rest is DiLoCo's
  outer optimisation (a one-GPU simulation with identical data delays onset 125M → 207M tokens). Hardware and fp32
  vs bf16 don't matter: the simulation lands within 6% of the original CPU run.
- **Repetition in the data speeds induction up; Python just adds too little.** Python has 3–5× prose's rate of
  tokens an induction head can predict, but 20% Python raises the mix's rate by only 22%, which moves onset by
  under 1M tokens. A 3.7× rate, made without code, brings onset 49% earlier.
- **A layer-0 head is an early warning for the state-tracking escape.** It forms first in 8/8 new seeds
  (ρ = 0.86 with the escape step), 250–3,500 steps ahead.

## Layout

```
model/         transformer (GPT-2 style or RoPE+SwiGLU+RMSNorm), document masking
training/      CPU trainer, single-GPU trainer (train_local_gpu.py), DiLoCo simulator (sim_diloco.py)
distributed/   DiLoCo coordinator and workers used for Track 2
data/          tokenizer and dataset preparation, synthetic tasks, repetition mixes
evaluation/    diagnostic pairs and probes
interpretability/  patching, ablation, attention and neuron tools
scripts/       every experiment and analysis entry point (run_*, eval_*, analyze_*, plot_*)
results/       JSON results and figures (results_track3/ for Track 3)
docs/          the GitHub Pages site (docs/data.js is built by scripts/build_site_data.py)
explainers/    narrated explainer videos (Remotion)
```

Checkpoints and training data are not in git.

## Running it

```bash
python -m venv .venv && .venv/bin/pip install -e .          # CPU environment
# a CUDA build of torch in a second venv (.venv-gpu) for the GPU scripts

# circuit-dynamics experiments (local GPU; E2 can also run on Modal)
scripts/run_e1_batch.sh
modal run scripts/e2_modal.py        # or scripts/run_e2.sh
python scripts/repetition_stats.py && scripts/run_e3_mixes.sh
scripts/run_e4_seeds.sh
PYTHONPATH=. python scripts/e1_e3_analyze.py

# rebuild the site's data from results/
python scripts/build_site_data.py
```

Commands for the earlier tracks are in the site's "Reproduce it" section and in `REPORT.md`.

## Caveats

Most settings have 1–3 seeds, so there are no proper error bars. The circuit-dynamics arms are single-seed, except
the 8-seed state-tracking test. Track 4 relies on LLM judges, not human raters. The known gaps are listed at the end
of `REPORT.md`.
