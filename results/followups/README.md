# Run 1 follow-ups (2026-12-28): corrected claims

Two experiments re-test the two headline Run 1 claims. Both run locally on CPU in a few minutes.

| File | Contents |
|---|---|
| `../../scripts/followup_patching.py` | Position-specific activation patching. Writes `patching_position_specific.json`. |
| `../../scripts/followup_copying.py` | In-context copying on natural text across every developmental checkpoint. Writes `natural_text_copying.json`. |
| `tinystories_val_200.json` | 200 held-out `roneneldan/TinyStories` validation stories (entries 2000+, >400 chars) used by the copy test |

Reproduce:
```bash
.venv/bin/python scripts/followup_patching.py results/followups/patching_position_specific.json
.venv/bin/python scripts/followup_copying.py results/followups/tinystories_val_200.json results/followups/natural_text_copying.json
```

## 1. "MLP0 restores 0.893": an artefact of where the patch is applied

Phase 3 patched every position at once. It also misaligned 35/200 pairs: 15 causal and 20 narrative pairs whose clean and corrupted prompts tokenize to different lengths. The follow-up patches three ways:
- every position (aligned pairs only, n=165)
- only the changed token(s) (aligned pairs only)
- only the final position (all 200 pairs)

Restoration is reported as a ratio of means.

| Baseline 9M | All positions | Changed token | Final position |
|---|---|---|---|
| MLP0 | 0.98 | **0.94** | 0.11 |

MLP0's effect sits at the swapped word's own position. It acts as an extended embedding, not a reasoning circuit. All four models tested (s42, s101, s202, 9m-modern) agree: changed-token 0.83–0.95, final-position 0.07–0.11.

Patching the residual stream at each layer shows how information moves to the final position (baseline):
- **Pronoun:** the name's information leaves its own position during layers 3–6 (restoration there falls 0.99 → 0.01). At the final position it rises 0.01 → 0.33 → 0.70 → 0.90.
- **Entity (colour):** the information stays at the colour token through layer 6. It reaches the final position only in the last 1–2 layers (0.15 at layer 5, 0.84 at layer 7), through **one late head**: L6H3 (s42, 0.64), L7H6 (s101, 0.61), L7H0 (s202, 0.47).
  - Arriving that late leaves no later computation to act on it. That fits the behavioural result: the colour shifts the logits in 100% of pairs but flips the answer in only 1/50.
- **Causal:** one late head per seed: L5H1 (0.43), L6H0 (0.62), L7H7 (0.67).
- **Across seeds:** the same layout, different heads.
- **9m-modern** is more spread out. Its heads sum to 1.41 at all positions, and entity information arrives earlier (0.50 by layer 5).
- **Caveat:** narrative pairs also change the *final* token, so they partly test the last word itself.
- **Unchanged from Phase 3:** the "redundancy/backup heads" reading of the single-head ablations is still untested. Distributed computation explains it equally well.

## 2. "Never forms induction heads": too strong

Each of 128 held-out stories is cut to its first 100 tokens. The second copy is scored after three different prefixes:
- `fresh`: an unrelated story
- `bag`: the same tokens, shuffled
- `repeat`: the exact text

`order_gain = loss(bag) - loss(repeat)` is the benefit that needs token order. It is the induction-like part.

| Run (final ckpt) | fresh → repeat | order_gain | Natural-text induction attention | Random-token induction attention |
|---|---|---|---|---|
| 3m | 2.22 → 1.74 | 0.14 | 0.102 (L4H1) | 0.040 |
| 9m baseline | 2.13 → 1.62 | 0.17 | **0.146 (L5H0)** | 0.031 |
| 9m s101 | 2.11 → 1.63 | 0.15 | 0.090 (L6H2) | 0.032 |
| 9m s202 | 2.12 → 1.63 | 0.16 | 0.096 (L7H0) | 0.028 |
| 9m-modern | 1.93 → 1.54 | **0.06** | 0.047 (L7H0) | 0.036 |
| 18m (125M tokens) | 1.98 → 1.46 | 0.17 | 0.080 (L6H6) | 0.032 |
| 18m-modern (125M tokens) | 1.84 → 1.37 | 0.16 | 0.093 (L6H3) | **0.110** |

- About two thirds of the repeat benefit is word priming (`bag` already gets it). The order-dependent part is about 0.15–0.18 nats.
- It grows **gradually** from ~12M to ~65M tokens in every run. There is no sudden phase transition.
- L5H0 in the baseline passes the 0.12 induction threshold on natural text but stays at 0.03 on random tokens. It only works on in-distribution text.
- More scale (18m) does not add order-dependent copying. RoPE at 9m nearly removes it.
- 18m-modern is the only model where random-token induction *attention* rises (0.03 → 0.116, 25–80M tokens). Its random-token copy accuracy is still 0.000, so the attention pattern exists without the copying output. This is the nearest thing to a real induction transition. Worth checking in the Track 2 24M (code-data) run.

**Caveats:**
- n=128 stories and 165–200 pairs; no error bars, but the results agree across seeds.
- The 18m runs' downloads contain checkpoints only up to 125M tokens; the 150M checkpoint is missing.

## 3. Position-specific patching, extended to all 7 Track 1 models (2026-12-29)

`scripts/followup_patching.py` now covers 3m, 18m and 18m-modern too. The 18m runs use their 125M-token checkpoints.

| Model | MLP0 @ changed token | MLP0 @ final | Phase 3 method (all positions) | Entity info reaches final position (resid ≥ 0.5) | Top entity-mover head |
|---|---|---|---|---|---|
| baseline-9m-s42 | 0.94 | 0.11 | 0.89 | before layer 7 of 8 | L6H3 (0.64) |
| t1-9m-s101 | 0.95 | 0.09 | 0.95 | only at the output (after layer 8 of 8) | L7H6 (0.61) |
| t1-9m-s202 | 0.95 | 0.11 | 0.95 | only at the output | L7H0 (0.47) |
| t1-3m | 0.95 | 0.10 | 0.91 | before layer 6 of 6 | L5H1 (0.28) |
| t1-18m | 0.98 | 0.10 | 0.87 | before layer 9 of 10 | L8H0 (0.64) |
| t1-9m-modern | 0.83 | 0.07 | 0.59 | **before layer 5 of 8** | L7H2 (0.27), more distributed |
| t1-18m-modern | 0.95 | 0.07 | 0.87 | before layer 8 of 10 | L7H6 (0.49) |

The MLP0 artefact and the late single-head entity move hold in all 7 models. The two RoPE models move entity information earlier and spread it across more heads. They also have the best entity accuracy (0.84, 0.90), but GPT-2 18m reaches 0.84 with a last-layer move. So arrival depth alone doesn't explain entity accuracy.

## 4. Backup-head test (`scripts/backup_head_test.py` → `backup_head_test.json`)

For each model and category, the top two heads by final-position patching are mean-ablated: H1 alone, H2 alone, then both. Direct logit attribution (DLA) is measured for every head. It is exact through `ln_f`; checked that the summed residual reconstructs the logit difference to 4 decimals.

**Verdict: no backup heads in any of the 7 models.**
- When H1 is removed, the *other* heads' summed DLA changes by −0.90 to +0.11. The largest single-head rise anywhere is +0.17 (baseline pronoun, L6H4). In IOI-style backup, other heads rise enough to replace much of the lost contribution. Nothing like that happens here.
- The logit-diff drop roughly equals, or exceeds, H1's own direct contribution. Examples: baseline entity, DLA +0.27, drop 0.33; s101 causal, +1.05, 0.99. So removing a head costs about its full direct effect.
- Phase 3 saw accuracy barely change under single-head ablation because the **margins are large**, not because of backups. For example, s101 pronoun LD falls 6.63 → 2.42, a 64% cut, and accuracy stays at 1.00. Entity accuracy is dominated by the colour prior, so removing the mover head lowers LD (−0.15 to −0.49) but hardly changes accuracy.
- **Pronoun heads combine sub-additively.** Ablating both H1 and H2 costs less than the sum of the two separate drops (superadditivity −0.09 to −1.51). In 3m, s101 and s202, ablating H1 also *reduces* other heads' DLA (−0.43 to −0.90). That points to **serial composition**: downstream heads read H1's output. It is the opposite of a backup.
- Caveat: DLA only covers the direct path. Compensation through MLPs would show up as LD drop < H1 DLA. That happens only weakly: 18m causal, 0.76 vs 0.92.

## 5. Random-token copying measured by loss (`scripts/random_copy_all_models.py` → `random_copy_by_loss.json`)

The Phase 3 and Track 1 probes report random-token **top-1 copy accuracy**, which is 0.000–0.0005 in every Track 1 model. That metric only counts a hit when the copied token is the model's single best guess. This probe asks instead whether the model raises the probability of the repeated token at all.

Method (final checkpoint of each run, 128 sequences, 2 copies):
- Score the second copy of a random segment.
- Control: a *new* random segment after the same first copy. `copy_gain = loss(new) − loss(repeat)`.
- The control is needed because on uniform random ids the models are confidently wrong: loss is 11–14 nats, above ln V. A drop from the first copy alone would partly be the model "giving up" on its priors.
- Two token distributions: uniform ids (10…V), and ids sampled from real-text token frequencies (TinyStories validation stories for Track 1; the three Track 2 val sets for Track 2).

Results (uniform ids, copy gain in nats; median rank of the target, repeat vs new, at S=16):

| Model | S=16 | S=32 | S=64 | Median rank S=16 | Unigram ids S=16 |
|---|---|---|---|---|---|
| baseline-9m-s42 | 0.57 | 0.31 | 0.17 | 3,453 / 4,844 | 1.41 |
| t1-3m | 0.74 | 0.36 | 0.25 | 3,302 / 5,100 | 1.38 |
| t1-9m-s101 | 0.61 | 0.38 | 0.19 | 3,229 / 4,990 | 1.33 |
| t1-9m-s202 | 0.65 | 0.29 | 0.20 | 3,314 / 4,995 | 1.34 |
| t1-9m-modern | 0.30 | 0.15 | 0.08 | 3,955 / 4,998 | 1.00 |
| t1-18m | 0.63 | 0.32 | 0.19 | 3,329 / 4,986 | 1.54 |
| t1-18m-modern | 0.49 | 0.29 | 0.18 | 3,479 / 5,005 | 1.15 |
| t2-24m-diloco | 2.03 | 1.58 | 1.14 | 3,744 / 8,255 (V=16k) | 2.75 |

- **Correction to §2:** "random-token copying stays at 0" is a property of the top-1 metric. Every model has a weak random-token copy signal. It shrinks with segment length, does not grow with Track 1 model size, and is smallest in 9m-modern (matching its low natural-text order gain).
- Top-1 stays at ≤ 0.002 (uniform ids) for Track 1, and 0.03–0.05 vs ~0.02 for unigram ids. So the copying is real but unreliable.
- Track 2 is 2–4× stronger, and ablating its top 3 induction heads removes 88% of it (`results/track2/followups.json`, REPORT.md §4.5).
